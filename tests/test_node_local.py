"""Node-local jobs (job_directory="node_local"): a candidate's pyiron job runs on the compute node's own disk,
with a stand-in for pyiron's Project that keeps real files in temporary folders."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

import autodpd.odyssey.pyiron_runner as pb
from autodpd.odyssey.pyiron_runner import Stage


@pytest.fixture(autouse=True)
def _run_in_a_temporary_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _Project.records.clear()


class _Project:
    """Like a pyiron Project for what the runner uses: one HDF5 file and one folder per job, and a database
    (class-wide, as pyiron's is shared) of (project path, job name) -> status."""

    records = {}
    next_id = [1]

    def __init__(self, path):
        self.path = os.path.join(str(path), "")
        os.makedirs(self.path, exist_ok=True)
        self.db = SimpleNamespace(delete_item=self._delete_item)

    def _key(self, name):
        return os.path.normpath(self.path), name

    def create(self, name, status="finished", energy=-1.0):
        open(os.path.join(self.path, f"{name}.h5"), "w").write(str(energy))
        os.makedirs(os.path.join(self.path, f"{name}_hdf5", name), exist_ok=True)
        _Project.records[self._key(name)] = {"status": status, "id": _Project.next_id[0], "energy": energy}
        _Project.next_id[0] += 1

    def files_of(self, name):
        return [n for n in (f"{name}.h5", f"{name}_hdf5") if os.path.exists(os.path.join(self.path, n))]

    def inspect(self, name):
        record = _Project.records.get(self._key(name))
        if record is None:
            return None
        project = self

        class _Core:
            status = record["status"]

            def remove(self):
                if not project.files_of(name):
                    raise OSError("Unable to open file (file does not exist)")
                project.remove_job(name)

        return _Core()

    def load(self, name):
        if not self.files_of(name):
            raise OSError(f"Unable to open file {name}.h5")
        project = self

        class _Job(dict):
            def move_to(self, target):
                import shutil
                for n in project.files_of(name):
                    shutil.move(os.path.join(project.path, n), os.path.join(target.path, n))
                _Project.records[target._key(name)] = _Project.records.pop(project._key(name))

        return _Job(energy=_Project.records[self._key(name)]["energy"])

    def get_job_id(self, name):
        record = _Project.records.get(self._key(name))
        return None if record is None else record["id"]

    def _delete_item(self, job_id):
        for key in [k for k, r in _Project.records.items() if r["id"] == job_id]:
            del _Project.records[key]

    def remove_job(self, name):
        import shutil
        for n in self.files_of(name):
            path = os.path.join(self.path, n)
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
        _Project.records.pop(self._key(name), None)

    def job_table(self, recursive=True, columns=None, all_columns=True, **kwargs):
        here = os.path.normpath(self.path)
        return pd.DataFrame({"job": [name for (path, name) in _Project.records if path == here]})


def _calculate(project_path, job_name, structure, cores, fail=False):
    """A stage function like run_lammps_job: reuses a finished job of that name, else creates and runs one."""
    project = _Project(project_path)
    existing = project.inspect(job_name)
    if existing is not None and existing.status == "finished":
        return "finished"
    project.create(job_name, status="aborted" if fail else "finished", energy=-2.0)
    if fail:
        raise RuntimeError("Unable to execute link specific callback (wrong B-tree signature)")
    return "finished"


def _parse(job):
    return {"energy": job["energy"], "initial_structure": None, "final_structure": None}


def _run(tmp_path, keep_jobs=False, fail=False, job_function=_calculate):
    local, final = _Project(tmp_path / "node" / "local"), _Project(tmp_path / "home" / "project")
    with patch("pyiron_base.Project", _Project):
        result = pb._run_stage(job_function, local.path, "job_x", None, 1, {"fail": fail} if fail else {}, None,
                               _parse, None if keep_jobs else ["job_x"], final_project_path=final.path)
    return result, local, final


def test_the_node_local_project_is_the_same_on_every_node_and_one_per_project():
    first = pb.node_local_project_path("/home/someone/projects/S5_310/", root="/tmp")
    assert first == pb.node_local_project_path("/home/someone/projects/S5_310/", root="/tmp")
    assert first != pb.node_local_project_path("/home/someone/projects/S9/", root="/tmp")
    assert first.startswith(os.path.join("/tmp", "autodpd_")) and "S5_310_" in first


def test_with_keep_jobs_false_nothing_of_the_job_leaves_the_node(tmp_path):
    (status, parsed, problem), local, final = _run(tmp_path)
    assert (status, parsed["energy"], problem) == ("finished", -2.0, None)
    assert local.files_of("job_x") == [] and local.inspect("job_x") is None, "deleted on the node"
    assert os.listdir(final.path) == [], "nothing written to the real project"


def test_with_keep_jobs_true_the_finished_job_is_moved_to_the_real_project(tmp_path):
    (status, parsed, _), local, final = _run(tmp_path, keep_jobs=True)
    assert status == "finished" and parsed["energy"] == -2.0
    assert local.files_of("job_x") == []
    assert final.files_of("job_x") == ["job_x.h5", "job_x_hdf5"] and final.inspect("job_x").status == "finished"


def test_with_keep_jobs_true_a_job_already_finished_in_the_real_project_is_reused(tmp_path):
    _Project(tmp_path / "home" / "project").create("job_x", energy=-5.0)

    def must_not_run(*args, **kwargs):
        raise AssertionError("the job was finished already")

    (status, parsed, _), _, _ = _run(tmp_path, keep_jobs=True, job_function=must_not_run)
    assert status == "finished" and parsed["energy"] == -5.0


def test_a_failed_job_is_copied_to_the_real_project_and_removed_from_the_node(tmp_path):
    with pytest.raises(RuntimeError, match="wrong B-tree signature"):
        _run(tmp_path, fail=True)
    local, final = _Project(tmp_path / "node" / "local"), _Project(tmp_path / "home" / "project")
    kept, = os.listdir(os.path.join(final.path, "failed_on_node"))
    assert kept.startswith("job_x_")
    assert sorted(os.listdir(os.path.join(final.path, "failed_on_node", kept))) == ["job_x.h5", "job_x_hdf5"]
    assert local.files_of("job_x") == [] and local.inspect("job_x") is None, "the next attempt starts clean"


def test_an_entry_left_by_an_attempt_on_another_node_does_not_fake_a_finished_job(tmp_path):
    local = _Project(tmp_path / "node" / "local")
    local.create("job_x")  # a finished attempt on another node, whose result was lost ...
    for name in local.files_of("job_x"):  # ... and whose files are on that node, not on this one
        path = os.path.join(local.path, name)
        os.rmdir(os.path.join(path, "job_x")) if os.path.isdir(path) else os.remove(path)
    os.rmdir(os.path.join(local.path, "job_x_hdf5"))

    (status, parsed, _), _, _ = _run(tmp_path)
    assert status == "finished" and parsed["energy"] == -2.0, "calculated again here, not taken from the stale entry"


class _Namer:
    def name_for(self, candidate, n_solute):
        return f"job_{n_solute}_{'_'.join(map(str, sorted(candidate)))}", tuple(sorted(candidate))

    def structure_for(self, candidate):
        return None


def _runner(tmp_path, **kwargs):
    return pb.PyironRunner(project=_Project(tmp_path / "home" / "project"), namer=_Namer(),
                            stages=Stage(_calculate, parse_job=_parse), job_directory="node_local",
                            node_local_root=str(tmp_path / "node"), log=lambda m: None, **kwargs)


def test_workers_get_the_node_local_project_and_the_real_one(tmp_path):
    class _Recording:
        calls = []

        def submit(self, fn, *args, **kwargs):
            self.calls.append((args, kwargs))
            return "future"

    runner = _runner(tmp_path)
    runner.executor = _Recording()
    runner._submit_job([frozenset({0})], 1)
    (args, kwargs), = runner.executor.calls
    assert args[1] == runner.node_local_project_path and args[1].startswith(str(tmp_path / "node"))
    assert kwargs["final_project_path"] == runner.project.path


def test_the_end_of_search_check_cleans_database_entries_of_node_local_jobs(tmp_path):
    runner = _runner(tmp_path, keep_jobs=False)
    on_a_node = _Project(runner.node_local_project_path)
    on_a_node.create("job_1_0")  # a worker could not delete it; its files are on a compute node, not here
    for name in on_a_node.files_of("job_1_0"):
        import shutil
        path = os.path.join(on_a_node.path, name)
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    results = pd.DataFrame({"Site_indices": [(0,)], "n_solute": [1]})
    assert runner.final_cleanup(results) == 1
    assert on_a_node.inspect("job_1_0") is None


@pytest.mark.parametrize("bad", [{"job_directory": "scratch"},
                                 {"job_directory": "node_local", "stages": [Stage(_calculate, parse_job=_parse), Stage(_calculate, parse_job=_parse)]}])
def test_bad_job_directory_settings_are_refused(tmp_path, bad):
    settings = {"stages": Stage(_calculate, parse_job=_parse), **bad}
    with pytest.raises(ValueError, match="job_directory"):
        pb.PyironRunner(project=_Project(tmp_path / "p"), namer=_Namer(), log=lambda m: None,
                         **settings)
