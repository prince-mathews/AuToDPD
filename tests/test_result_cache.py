"""The result cache shared between runs: keys, setups, and the runner using it (fake executor, no pyiron)."""

from concurrent.futures import Future

import pandas as pd
import pytest
from ase.build import bulk

import autodpd.odyssey.pyiron_runner as pb
from autodpd.odyssey.pyiron_runner import Stage
from autodpd.odyssey.result_cache import ResultCache, describe_setup, setup_hash, structure_key


@pytest.fixture(autouse=True)
def _run_in_a_temporary_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _stage(project_path, job_name, structure, cores, potential=None):
    return "finished"


def _parse(job):
    return job


class _Namer:
    """Decorates a 32-atom Ni cell with Nb on the candidate's sites; `shift` moves every atom, i.e.
    another structure with the same site numbering."""

    def __init__(self, shift=0.0):
        self.shift = shift

    def name_for(self, candidate, n_solute):
        return f"job_{n_solute}_{'_'.join(map(str, sorted(candidate)))}", tuple(sorted(candidate))

    def structure_for(self, candidate):
        structure = bulk("Ni", cubic=True).repeat(2)
        structure.positions[:, 0] += self.shift
        for i in candidate:
            structure[i].symbol = "Nb"
        return structure


def _energy(structure, offset=0.0):
    nb = [i for i, s in enumerate(structure.get_chemical_symbols()) if s == "Nb"]
    return -1.0 * len(nb) - 0.01 * sum(nb) + offset


class _CalculatingExecutor:
    """Runs every submitted candidate at once: energy from `_energy`, the job names it calculated in `calculated`."""

    def __init__(self, offset=0.0):
        self.offset, self.calculated = offset, []

    def submit(self, fn, job_function, project_path, tasks, *args, **kwargs):
        outcomes = []
        for job_name, structure, _ in tasks:  # a queue job: several candidates
            self.calculated.append(job_name)
            outcomes.append(("ok", ("finished", {"energy": _energy(structure, self.offset), "initial_structure": structure,
                                                 "final_structure": structure, "n_ionic_steps": 3}), [1.0]))
        future = Future()
        future.set_result(outcomes)
        return future


class _Project:
    path = "/fake/project"


def _runner(cache, potential="grace-A", offset=0.0, namer=None, verify=2, messages=None):
    runner = pb.PyironRunner(project=_Project(), namer=namer or _Namer(),
                               stages=Stage(_stage, job_kwargs={"potential": potential}, parse_job=_parse),
                               result_cache=cache, verify_cached_per_round=verify,
                               log=(messages.append if messages is not None else (lambda m: None)))
    runner.executor = _CalculatingExecutor(offset)
    return runner


def _round(runner, candidates, n_solute=2):
    futures = runner.submit(candidates, n_solute)
    status, names = runner.wait_for_completion(candidates, n_solute, futures, poll_interval=0.01)
    return runner.extract_round_results(candidates, n_solute, status, names, [f"s{i}" for i in range(32)])


PAIRS = [frozenset({a, b}) for a in range(8) for b in range(a + 1, 8)]  # 28 candidates


def test_the_structure_key_depends_on_the_structure_only():
    namer = _Namer()
    a, b = namer.structure_for({1, 2}), namer.structure_for({1, 2})
    assert structure_key(a) == structure_key(b)
    assert structure_key(a) != structure_key(namer.structure_for({1, 3})), "other sites"
    assert structure_key(a) != structure_key(_Namer(shift=0.1).structure_for({1, 2})), "other positions"
    b.positions += 1e-9
    assert structure_key(a) == structure_key(b), "noise far below 1e-6 A does not matter"


def test_the_setup_hash_sees_settings_but_not_their_order():
    first = describe_setup([Stage(_stage, job_kwargs={"potential": "A", "options": {"x": 1, "y": 2}}, parse_job=_parse)])
    same = describe_setup([Stage(_stage, job_kwargs={"options": {"y": 2, "x": 1}, "potential": "A"}, parse_job=_parse)])
    other = describe_setup([Stage(_stage, job_kwargs={"potential": "B", "options": {"x": 1, "y": 2}}, parse_job=_parse)])
    assert setup_hash(first) == setup_hash(same) != setup_hash(other)
    frame = describe_setup([Stage(_stage, job_kwargs={"potential": pd.DataFrame({"Config": [["pair_style x"]]})},
                                  parse_job=_parse)])
    assert setup_hash(frame) != setup_hash(first)


def test_a_single_stage_is_described_as_before_stages_could_be_chained_so_its_cached_results_are_found():
    stage = Stage(_stage, job_kwargs={"potential": "A"}, parse_job=_parse)
    before = {"stages": [{"function": f"{__name__}._stage", "settings": {"potential": "A"}}],
              "parser": f"{__name__}._parse"}  # what describe_setup(stages, parse_job) gave
    assert describe_setup([stage]) == before
    assert describe_setup([stage], chain_stages=False) == before
    assert describe_setup([stage, stage], chain_stages=False) == {**before, "stages": before["stages"] * 2}, \
        "stages that are not chained, as before"


def test_chaining_several_stages_is_another_setup():
    stages = [Stage(_stage, job_kwargs={"potential": "A"}, parse_job=_parse)] * 2
    assert setup_hash(describe_setup(stages)) != setup_hash(describe_setup(stages, chain_stages=False))


def test_a_new_path_starts_a_new_cache_that_the_run_fills(tmp_path):
    messages = []
    runner = _runner(tmp_path / "cache", messages=messages)
    df = _round(runner, PAIRS)

    assert any("new result cache at" in m for m in messages)
    assert len(runner.executor.calculated) == 28 and not df["From_cache"].any()
    assert len(runner.result_cache) == 28


def test_a_second_run_reuses_the_cache_and_only_spot_checks_it(tmp_path):
    first = _round(_runner(tmp_path / "cache"), PAIRS)

    messages = []
    runner = _runner(tmp_path / "cache", messages=messages)
    again = _round(runner, PAIRS + [frozenset({8, 9})])

    assert len(runner.executor.calculated) == 2 + 1, "2 spot checks + the one new candidate"
    assert any("using result cache" in m and "28 result(s)" in m for m in messages)
    assert any("reusing 26, calculating 3 (2 of them again, to check the cache)" in m for m in messages)
    assert again["From_cache"].sum() == 26
    merged = again.merge(first, on="Site_indices", suffixes=("", "_first"))
    assert (merged["Energy"] == merged["Energy_first"]).all(), "identical results"
    assert len(runner.result_cache) == 29, "the new candidate was added"


def test_a_different_setup_in_the_same_folder_reuses_nothing(tmp_path):
    _round(_runner(tmp_path / "cache", potential="grace-A"), PAIRS)
    messages = []
    runner = _runner(tmp_path / "cache", potential="grace-B", messages=messages)
    df = _round(runner, PAIRS)
    assert len(runner.executor.calculated) == 28 and not df["From_cache"].any()
    assert any("nothing stored yet for this calculation setup" in m for m in messages)


def test_another_structure_with_the_same_site_numbers_reuses_nothing(tmp_path):
    _round(_runner(tmp_path / "cache"), PAIRS)
    runner = _runner(tmp_path / "cache", namer=_Namer(shift=0.5))
    _round(runner, PAIRS)
    assert len(runner.executor.calculated) == 28


def test_a_cache_that_does_not_reproduce_stops_the_run(tmp_path):
    _round(_runner(tmp_path / "cache"), PAIRS)
    runner = _runner(tmp_path / "cache", offset=0.01)  # e.g. another machine: 10 meV off
    with pytest.raises(RuntimeError, match="does not reproduce.*another result_cache path"):
        _round(runner, PAIRS)


def test_without_spot_checks_nothing_is_recalculated(tmp_path):
    _round(_runner(tmp_path / "cache"), PAIRS)
    runner = _runner(tmp_path / "cache", verify=0)
    df = _round(runner, PAIRS)
    assert runner.executor.calculated == [] and df["From_cache"].all()


def test_results_of_an_earlier_run_can_be_imported(tmp_path):
    earlier = _round(_runner(None), PAIRS)  # a run without a cache
    runner = _runner(tmp_path / "cache", verify=0)
    assert runner.import_into_result_cache(earlier) == 28
    assert runner.import_into_result_cache(earlier) == 0, "nothing twice"
    df = _round(runner, PAIRS)
    assert runner.executor.calculated == [] and df["From_cache"].all()


def test_two_runs_sharing_a_cache_see_each_others_results(tmp_path):
    reader = _runner(tmp_path / "cache", verify=0)
    _round(_runner(tmp_path / "cache"), PAIRS)  # another run adds its results meanwhile
    _round(reader, PAIRS)
    assert reader.executor.calculated == []


def test_a_resumed_round_saves_cached_results_like_calculated_ones(tmp_path):
    _round(_runner(tmp_path / "cache"), PAIRS)
    runner = _runner(tmp_path / "cache", verify=0)
    saved = []
    futures = runner.submit(PAIRS, 2)
    runner.wait_for_completion(PAIRS, 2, futures, poll_interval=0.01,
                                on_result=lambda c, info: saved.append(runner.result_row(c, 2, info, ["s"] * 32)))
    assert len(saved) == 28 and all(row["From_cache"] for row in saved)


def test_a_negative_number_of_checks_is_refused(tmp_path):
    with pytest.raises(ValueError, match="verify_cached_per_round"):
        _runner(tmp_path / "cache", verify=-1)


def test_the_cache_files_are_never_modified(tmp_path):
    import os

    _round(_runner(tmp_path / "cache"), PAIRS[:10])
    cache = ResultCache(tmp_path / "cache", describe_setup([Stage(_stage, job_kwargs={"potential": "grace-A"},
                                                                  parse_job=_parse)]), log=lambda m: None)
    before = {name: os.path.getmtime(os.path.join(cache.folder, name)) for name in os.listdir(cache.folder)}
    _round(_runner(tmp_path / "cache"), PAIRS)
    after = {name: os.path.getmtime(os.path.join(cache.folder, name)) for name in os.listdir(cache.folder)}
    assert all(after[name] == stamp for name, stamp in before.items())
    assert len(after) == len(before) + 2, "one new pair of files"
