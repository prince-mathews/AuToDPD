"""The results table of a search on disk: one file per round while the search runs, combined into the
single results file (`out_path`) when it ends.

Each round's full table (structures, forces, ...) is written once, to `<name>_rounds/n_solute_<n>.<ext>`
next to `out_path`, and never rewritten, so saving costs the same in every round however long the search
gets. The search itself keeps only the light columns in memory (energies, sites, provenance): the heavy
ones take about 25 kB per configuration, which in a long search fills the memory of the notebook. When the
search ends, the round files are combined into `out_path`, the one table with every column. The round
files stay: they are what a continued search (e.g. a higher n_solute_max) adds to and recombines.

`load_results(out_path)` gives the full table at any time, also while a search runs.
"""

import os
import re

import pandas as pd

from autodpd.odyssey.checkpoint import write_atomically

# columns that hold structures or per-atom arrays: on disk, not in the search's memory
HEAVY_COLUMNS = ("Initial_structure", "Final_structure", "Forces", "Pressure_tensor")

_FILE_EXTENSIONS = {".pkl", ".pickle", ".gz", ".bz2", ".xz", ".zip", ".zst", ".tar"}
_ROUND_FILE = re.compile(r"^n_solute_(\d+)(\..+)?$")


def split_extensions(name):
    """("results", ".pkl.gz") for "results.pkl.gz": the file extensions pandas reads the format from."""
    stem, extension = name, ""
    while os.path.splitext(stem)[1].lower() in _FILE_EXTENSIONS:
        stem, last = os.path.splitext(stem)
        extension = last + extension
    return stem, extension


def rounds_folder(out_path):
    directory, name = os.path.split(str(out_path))
    return os.path.join(directory, split_extensions(name)[0] + "_rounds")


def round_path(out_path, n_solute):
    extension = split_extensions(os.path.basename(str(out_path)))[1] or ".pkl.gz"
    return os.path.join(rounds_folder(out_path), f"n_solute_{n_solute}{extension}")


def diagram_path(out_path, n_solute):
    """The image of the phase diagram with the phases up to `n_solute`. Named after `out_path`, which every run has
    of its own, so runs on the same defect (e.g. with another solute) do not overwrite each other's images."""
    directory, name = os.path.split(str(out_path))
    return os.path.join(directory, f"{split_extensions(name)[0]}_DPD_upto_n{n_solute}.png")


def saved_diagrams(out_path):
    """The images `diagram_path` names that exist, in order of n_solute."""
    directory, name = os.path.split(str(out_path))
    pattern = re.compile(re.escape(split_extensions(name)[0]) + r"_DPD_upto_n(\d+)\.png")
    folder = directory or "."
    found = [pattern.fullmatch(f) for f in os.listdir(folder)] if os.path.isdir(folder) else []
    return [diagram_path(out_path, n) for n in sorted(int(m.group(1)) for m in found if m)]


def light(df):
    """`df` without the heavy columns."""
    return df.drop(columns=[c for c in HEAVY_COLUMNS if c in df.columns])


def saved_rounds(out_path):
    """The n_solute of every round file, in order."""
    folder = rounds_folder(out_path)
    if not os.path.isdir(folder):
        return []
    found = (_ROUND_FILE.match(name) for name in os.listdir(folder))
    return sorted(int(m.group(1)) for m in found if m)


def write_round(out_path, n_solute, round_df):
    """Writes (or replaces) the full table of one round."""
    os.makedirs(rounds_folder(out_path), exist_ok=True)
    write_atomically(round_path(out_path, n_solute), round_df.to_pickle)


def read_round(out_path, n_solute):
    return pd.read_pickle(round_path(out_path, n_solute))


def load_results(out_path, light_only=False):
    """The results table of the search writing to `out_path`: from its round files if there are any (the
    current state, also mid-search), else from the single file itself. `light_only` drops the heavy columns
    round by round, so only one round's structures are in memory at a time. Raises FileNotFoundError if there
    are neither round files nor the results file, e.g. for a path other than the search's `out_path`."""
    rounds = saved_rounds(out_path)
    if rounds:
        read = (lambda n: light(read_round(out_path, n))) if light_only else (lambda n: read_round(out_path, n))
        return pd.concat([read(n) for n in rounds], ignore_index=True)
    if os.path.exists(out_path):
        df = pd.read_pickle(out_path)
        return light(df) if light_only else df
    raise FileNotFoundError(
        f"no results at {os.path.abspath(str(out_path))}: neither round files in "
        f"{os.path.abspath(rounds_folder(out_path))} nor that file. Pass the search's out_path exactly as the search was given it (relative paths are taken "
        f"from the current directory, {os.getcwd()}).")


def combine_rounds(out_path):
    """Writes the single results file `out_path` from the round files. Returns its number of rows."""
    df = load_results(out_path)
    write_atomically(out_path, df.to_pickle)
    return len(df)
