"""A store of finished calculations shared between runs, so a configuration that was calculated before
is not calculated again (`PyironRunner(result_cache=...)`).

A result is found again by its key: a hash of the candidate's initial structure (species, positions, cell,
periodicity), not of its site numbers, so runs that number their sites differently (e.g. another cutoff)
still find the configurations they share. Results are kept per calculation setup: a hash of the stage
functions with their settings (potential, minimization options, LAMMPS command, ...) and of the parser
names a subfolder of the cache, so results of different setups never mix. A path that does not exist yet
starts a new, empty cache.

What the setup hash cannot see -- another machine, an updated model file behind the same path -- the
runner catches by recalculating a few cached results every round and comparing them
(`verify_cached_per_round`).

Layout: `<cache>/<setup hash>/setup.json` describes the setup; every write adds a new pair of files,
`<name>.results.pkl.gz` (key -> parsed results, compressed) and then `<name>.keys.pkl` (its keys; written last, so a
pair is only used once it is complete). Files are never modified, so several runs can share a cache.
"""

import gzip
import hashlib
import json
import os
import pickle
import time
import uuid

import numpy as np

KEYS_SUFFIX = ".keys.pkl"
RESULTS_SUFFIX = ".results.pkl.gz"  # compressed like the results tables


def structure_key(structure):
    """Hash of what defines a calculation's input structure: species, positions and cell (to 1e-6 A),
    periodicity and constraints (e.g. fixed atoms). Identical structures give identical keys whatever object
    type holds them; a structure without constraints has the key it had before constraints were part of it."""
    digest = hashlib.sha256()
    digest.update(np.asarray(structure.numbers, dtype=np.int64).tobytes())
    for array in (structure.positions, np.asarray(structure.cell)):
        # + 0.0 turns -0.0 into 0.0, which would otherwise hash differently
        digest.update((np.round(np.asarray(array, dtype=float), 6) + 0.0).tobytes())
    digest.update(np.asarray(structure.pbc, dtype=bool).tobytes())
    for constraint in getattr(structure, "constraints", None) or []:
        digest.update(json.dumps(_canonical(constraint.todict()), sort_keys=True).encode())
    return digest.hexdigest()


def _canonical(value):
    """A JSON-able, order-independent form of a setting, for hashing."""
    import pandas as pd

    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return {"columns": [str(c) for c in value.columns], "rows": _canonical(value.to_dict("records"))}
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if callable(value):
        return f"{getattr(value, '__module__', '?')}.{getattr(value, '__qualname__', repr(value))}"
    return repr(value)


def describe_setup(stages, chain_stages=True):
    """The calculation setup as plain data: every stage's function and settings, and the parser of the last
    stage, whose result is kept. With several chained stages, each stage's result feeds the next, so that is
    part of the setup too, with every stage's parser. (A single stage, or stages that are not chained, are
    described as they were before stages could be chained, so the results cached for them are still found.)"""
    description = {"stages": [{"function": _canonical(stage.job_function), "settings": _canonical(stage.job_kwargs)}
                              for stage in stages],
                   "parser": _canonical(stages[-1].parse_job)}
    if chain_stages and len(stages) > 1:
        description["chain_stages"] = True
        description["stage_parsers"] = [_canonical(stage.parse_job) for stage in stages]
    return description


def setup_hash(description):
    return hashlib.sha256(json.dumps(description, sort_keys=True, default=repr).encode()).hexdigest()


def _write_atomically(path, data, compress=False):
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    with (gzip.open(tmp, "wb", compresslevel=3) if compress else open(tmp, "wb")) as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


class ResultCache:
    """The results of one calculation setup inside the cache folder `path` (created if needed)."""

    def __init__(self, path, setup_description, log=print):
        self.path = os.path.abspath(str(path))
        self.setup = setup_description
        self.hash = setup_hash(setup_description)
        self.folder = os.path.join(self.path, self.hash[:16])
        self.log = log
        new_cache = not os.path.exists(self.path)
        new_setup = not os.path.exists(self.folder)
        os.makedirs(self.folder, exist_ok=True)
        setup_file = os.path.join(self.folder, "setup.json")
        if new_setup:
            with open(setup_file, "w") as f:
                json.dump({"hash": self.hash, "setup": setup_description}, f, indent=1, sort_keys=True,
                          default=repr)
        else:
            with open(setup_file) as f:
                stored = json.load(f).get("hash")
            if stored != self.hash:  # two setups sharing a 16-character prefix: practically impossible
                raise ValueError(f"the result cache folder {self.folder} belongs to another setup ({stored})")
        self._index = {}       # key -> name of the file pair holding it
        self._loaded = set()   # file pairs whose keys are in the index
        self.refresh()
        if new_cache:
            self.log(f"new result cache at {self.path}")
        elif new_setup:
            self.log(f"result cache at {self.path}: nothing stored yet for this calculation setup "
                     f"(new section {self.hash[:16]})")
        else:
            self.log(f"using result cache at {self.path}: {len(self)} result(s) of this calculation setup")

    def __len__(self):
        return len(self._index)

    def __contains__(self, key):
        return key in self._index

    def refresh(self):
        """Picks up results other runs have added since."""
        for file_name in sorted(os.listdir(self.folder)):
            if not file_name.endswith(KEYS_SUFFIX):
                continue
            name = file_name[:-len(KEYS_SUFFIX)]
            if name in self._loaded:
                continue
            with open(os.path.join(self.folder, file_name), "rb") as f:
                for key in pickle.load(f):
                    self._index.setdefault(key, name)
            self._loaded.add(name)

    def get_many(self, keys):
        """{key: stored results} for the keys that are in the cache."""
        self.refresh()
        by_file = {}
        for key in keys:
            if key in self._index:
                by_file.setdefault(self._index[key], []).append(key)
        found = {}
        for name, wanted in by_file.items():  # each file is read once and released again
            with gzip.open(os.path.join(self.folder, name + RESULTS_SUFFIX), "rb") as f:
                stored = pickle.load(f)
            found.update({key: stored[key] for key in wanted})
        return found

    def add_many(self, results):
        """Stores {key: results}, skipping keys that are already in. Returns how many were added."""
        self.refresh()
        new = {key: value for key, value in results.items() if key not in self._index}
        if not new:
            return 0
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}"
        _write_atomically(os.path.join(self.folder, name + RESULTS_SUFFIX), new, compress=True)
        _write_atomically(os.path.join(self.folder, name + KEYS_SUFFIX), list(new))  # last: marks it complete
        for key in new:
            self._index[key] = name
        self._loaded.add(name)
        return len(new)
