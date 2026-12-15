"""Exercises the engine-agnostic PyironRunner with fake stage functions and a fake
project, so no pyiron, LAMMPS or executorlib execution is involved. The fake stages double
as a contract test: a new engine only has to supply a stage function and a reader."""

import os
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk

import autodpd.odyssey.pyiron_runner as pb
from autodpd.odyssey.pyiron_runner import Stage


@pytest.fixture(autouse=True)
def _run_in_a_temporary_directory(tmp_path, monkeypatch):
    """Entering a runner now deletes ./executorlib_cache, so never run next to real files."""
    monkeypatch.chdir(tmp_path)


def _stage_one(project_path, job_name, structure, cores, setting=None):
    return "finished"


def _stage_two(project_path, job_name, structure, cores):
    return "finished"


def _parse_job(job):
    structure = bulk("Ni", cubic=True)
    return {"energy": job["energy"], "initial_structure": structure, "final_structure": structure}


class _FakeJobs:
    """Stands in for a pyiron Project: a dict of finished 'jobs'."""

    path = "/fake/project"

    def __init__(self, **energies):
        self.jobs = {name: {"energy": e} for name, e in energies.items()}

    def load(self, name):
        return self.jobs[name]

    def list_nodes(self):
        return list(self.jobs)

    def job_table(self, recursive=True, columns=None, all_columns=True, **kwargs):
        import pandas as pd
        return pd.DataFrame({"job": list(self.jobs)})

    def remove_job(self, name):
        self.jobs.pop(name, None)  # like pyiron: removing a job that is not there is no error


class _FakeNamer:
    def name_for(self, candidate, n_solute):
        return f"job_{n_solute}_{'_'.join(map(str, sorted(candidate)))}", tuple(sorted(candidate))

    def structure_for(self, candidate):
        return bulk("Ni", cubic=True)


class _RecordingExecutor:
    """Records each submit; returns a fresh marker standing in for the Future."""

    def __init__(self):
        self.calls = []

    def submit(self, fn, *args, **kwargs):
        self.calls.append((fn, args, kwargs))
        return f"future_{len(self.calls)}"


def _with_parser(stage):
    """The test stages all read their jobs with `_parse_job`, unless they bring their own."""
    import dataclasses

    return stage if stage.parse_job is not None else dataclasses.replace(stage, parse_job=_parse_job)


def _runner(stages, project=None, **kwargs):
    stages = [_with_parser(s) for s in stages] if isinstance(stages, list) else _with_parser(stages)
    return pb.PyironRunner(project=project or _FakeJobs(), namer=_FakeNamer(), stages=stages, **kwargs)


def test_at_least_one_stage_is_required():
    with pytest.raises(ValueError):
        _runner([])


def test_a_single_stage_may_be_given_without_a_list():
    assert len(_runner(Stage(_stage_one)).stages) == 1


def test_stage_job_names():
    assert pb.stage_job_names("base", 1) == ["base"], "one stage keeps the plain name"
    assert pb.stage_job_names("base", 3) == ["base_s1", "base_s2", "base_s3"]


def test_single_stage_submit_runs_the_stage_function_with_its_kwargs():
    runner = _runner(Stage(_stage_one, job_kwargs={"setting": "x"}), resource_dict={"cores": 3})
    runner.executor = _RecordingExecutor()

    assert runner._submit_job([frozenset({1, 0})], 2).future == "future_1"

    (fn, args, kwargs), = runner.executor.calls
    assert fn is pb._run_stage_batch
    steps, project_path, tasks, cores, previous = args
    (stage_fn, job_kwargs, parse_job, chained), = steps
    assert (stage_fn, project_path, cores) == (_stage_one, "/fake/project", 3)
    (job_names, _structure, delete_names), = tasks
    assert job_names == ["job_2_0_1"]
    assert job_kwargs == {"setting": "x"} and previous is None and not chained
    assert parse_job is _parse_job, "the stage parses its job on the worker"
    assert delete_names is None, "keep_jobs=True: the worker deletes nothing"
    assert kwargs["resource_dict"] == {"cache_key": "job_2_0_1"}, \
        "a stage without its own resources only names its call"
    assert kwargs["progress_file"] == os.path.join(runner.progress_directory, "job_2_0_1.progress")


def test_stages_with_other_resources_are_calls_of_their_own_and_the_last_calls_future_is_returned():
    runner = _runner([Stage(_stage_one, resource_dict={"cores": 1}), Stage(_stage_two, resource_dict={"cores": 2})])
    runner.executor = _RecordingExecutor()

    assert runner._submit_job([frozenset({0})], 1).future == "future_2"

    first, second = runner.executor.calls
    assert first[1][2][0][0] == ["job_1_0_s1"] and first[1][4] is None
    assert second[1][2][0][0] == ["job_1_0_s2"] and second[1][4] == "future_1", "stage 2 waits on stage 1"
    assert first[1][0][0][2] is _parse_job and second[1][0][0][2] is _parse_job, "every stage parses its own job"
    assert not first[1][0][0][3] and second[1][0][0][3], "the second stage starts from the structure the first relaxed"


def test_consecutive_stages_with_the_same_resources_run_in_one_call():
    runner = _runner([Stage(_stage_one), Stage(_stage_two), Stage(_stage_one, resource_dict={"cores": 8})])
    runner.executor = _RecordingExecutor()

    job = runner._submit_job([frozenset({0})], 1)

    assert runner._stage_groups() == [[0, 1], [2]]
    first, second = runner.executor.calls
    assert [step[0] for step in first[1][0]] == [_stage_one, _stage_two]
    assert [step[3] for step in first[1][0]] == [False, True], "chained inside the call too"
    assert first[1][2][0][0] == ["job_1_0_s1", "job_1_0_s2"] and first[1][3] == 1
    assert first[2]["resource_dict"]["cache_key"] == "job_1_0_s2", "a call is named after its last stage"
    assert second[1][2][0][0] == ["job_1_0_s3"] and second[1][3] == 8 and second[1][4] == "future_1"
    assert job.keys == ["job_1_0_s2", "job_1_0_s3"] and len(job.progress_files) == 2


def test_a_stage_can_use_its_own_resources():
    runner = _runner(
        [Stage(_stage_one, resource_dict={"partition": "gpu", "cores": 2}),
         Stage(_stage_two, resource_dict={"partition": "cpu", "cores": 32, "run_time_max": 7200})],
        resource_dict={"cores": 1, "partition": "gpu", "run_time_max": 600},
    )
    runner.executor = _RecordingExecutor()
    runner._submit_job([frozenset({0})], 1)

    first, second = runner.executor.calls
    assert first[2]["resource_dict"] == {"partition": "gpu", "cores": 2, "cache_key": "job_1_0_s1"}
    assert first[1][3] == 2
    assert second[2]["resource_dict"] == {"partition": "cpu", "cores": 32, "run_time_max": 7200,
                                          "cache_key": "job_1_0_s2"}
    assert second[1][3] == 32


def test_local_runs_drop_queue_only_keys_from_a_stage_resource_dict():
    runner = _runner(Stage(_stage_one, resource_dict={"cores": 4, "run_time_max": 60}),
                       resource_dict={"cores": 1, "partition": None})
    assert runner.executor_cls is pb.SingleNodeExecutor
    runner.executor = _RecordingExecutor()
    runner._submit_job([frozenset({0})], 1)
    assert runner.executor.calls[0][2]["resource_dict"] == {"cores": 4, "cache_key": "job_1_0"}


def test_a_partition_named_by_a_stage_only_submits_to_slurm():
    runner = _runner(Stage(_stage_one, resource_dict={"partition": "cpu", "cores": 4}),
                       resource_dict={"cores": 1, "run_time_max": 60})
    assert runner.executor_cls is pb.SlurmClusterExecutor
    runner.executor = _RecordingExecutor()
    runner._submit_job([frozenset({0})], 1)
    assert runner.executor.calls[0][2]["resource_dict"] == {"partition": "cpu", "cores": 4, "cache_key": "job_1_0"}


def test_without_a_partition_candidates_run_locally_and_the_log_says_why():
    messages = []
    runner = _runner(Stage(_stage_one), log=messages.append)
    assert runner.executor_cls is pb.SingleNodeExecutor
    assert any("no partition is given" in m for m in messages)

    messages.clear()
    _runner(Stage(_stage_one), resource_dict={"cores": 1, "partition": "cpu"}, log=messages.append,
            executor_cls=pb.SingleNodeExecutor)
    assert any("locally" in m for m in messages) and not any("no partition" in m for m in messages)


def test_a_failed_earlier_stage_skips_the_later_one_and_reports_the_failure():
    ran = []

    def job_function(*args, **kwargs):
        ran.append(1)
        return "finished"

    assert pb._run_stage(job_function, "p", "j", None, 1, {}, previous_result=("aborted", None)) == ("aborted", None, None)
    assert ran == []
    assert pb._run_stage(job_function, "p", "j", None, 1, {}, previous_result=("finished", None)) == ("finished", None, None)
    assert pb._run_stage(job_function, "p", "j", None, 1, {}) == ("finished", None, None)
    assert len(ran) == 2


def test_the_last_stage_parses_its_job_on_the_worker_and_returns_the_result():
    from unittest.mock import patch

    loaded = []

    class _FakeProject:
        def __init__(self, path):
            self.path = path

        def load(self, name):
            loaded.append((self.path, name))
            return {"energy": -7.0}

    with patch("pyiron_base.Project", _FakeProject):
        status, parsed, problem = pb._run_stage(lambda *a, **k: "finished", "/proj", "job_x", None, 1, {},
                                                parse_job=lambda job: {"energy": job["energy"]})
        crashed = pb._run_stage(lambda *a, **k: "aborted", "/proj", "job_y", None, 1, {},
                                parse_job=lambda job: 1 / 0)

    assert parsed.pop("stage_energies") == [-7.0]
    assert (status, parsed.pop("run_seconds") >= 0, parsed, problem) == ("finished", True, {"energy": -7.0}, None) and loaded == [("/proj", "job_x")]
    assert crashed == ("aborted", None, None), "a job that did not finish is never parsed"


def test_a_bare_status_string_from_an_old_cache_entry_is_still_understood():
    assert pb._split_result("finished") == ("finished", None, None)
    assert pb._split_result(("finished", {"energy": 1})) == ("finished", {"energy": 1}, None)
    assert pb._split_result(("finished", {"energy": 1}, "boom")) == ("finished", {"energy": 1}, "boom")


def _futures_with(results):
    from concurrent.futures import Future

    futures = {}
    for candidate, result in results.items():
        future = Future()
        if isinstance(result, Exception):
            future.set_exception(result)
        else:
            future.set_result(result)
        futures[candidate] = future
    return futures


def test_results_parsed_on_the_workers_are_used_without_loading_any_job():
    class _ProjectThatMustNotBeRead(_FakeJobs):
        def load(self, name):
            raise AssertionError("extraction should not touch the pyiron project")

    done = frozenset({0})
    info = {"energy": -9.0, "initial_structure": "in", "final_structure": "out", "forces": "f"}
    messages = []
    runner = _runner(Stage(_stage_one), project=_ProjectThatMustNotBeRead(), log=messages.append)

    status_by_name, job_name_map = runner.wait_for_completion(
        [done], 1, _futures_with({done: ("finished", info)}), poll_interval=0.01)
    df = runner.extract_round_results([done], 1, status_by_name, job_name_map, ["s0"])

    row = df.iloc[0]
    assert row["Energy"] == -9.0 and row["Forces"] == "f" and row["Job_name"] == "job_1_0"
    assert any("1 parsed on the workers, 0 loaded here" in m for m in messages)


def test_a_job_without_a_worker_result_is_loaded_in_the_notebook_instead():
    done = frozenset({0})
    messages = []
    runner = _runner(Stage(_stage_one), project=_FakeJobs(job_1_0=-3.0), log=messages.append)

    status_by_name, job_name_map = runner.wait_for_completion(
        [done], 1, _futures_with({done: "finished"}), poll_interval=0.01)
    df = runner.extract_round_results([done], 1, status_by_name, job_name_map, ["s0"])

    assert df.iloc[0]["Energy"] == -3.0
    assert any("0 parsed on the workers, 1 loaded here" in m for m in messages)


def test_a_worker_error_is_logged_and_the_candidate_counts_as_aborted():
    candidate = frozenset({0})
    messages = []
    runner = _runner(Stage(_stage_one), log=messages.append)

    status_by_name, _ = runner.wait_for_completion(
        [candidate], 1, _futures_with({candidate: KeyError("forces")}), poll_interval=0.01, max_restarts=0)

    assert status_by_name == {"job_1_0": "aborted"}
    assert any("job_1_0: KeyError" in m for m in messages)


def test_extract_round_results_reads_the_last_stages_job():
    project = _FakeJobs(job_1_0_s1=-1.0, job_1_0_s2=-5.0, job_1_1_s1=-2.0)
    runner = _runner([Stage(_stage_one), Stage(_stage_two)], project=project)
    done, failed = frozenset({0}), frozenset({1})

    df = runner.extract_round_results(
        candidates=[done, failed], n_solute=1,
        status_by_name={"job_1_0": "finished", "job_1_1": "aborted"},
        job_name_map={done: "job_1_0", failed: "job_1_1"}, sites=["s0", "s1"],
    )

    assert len(df) == 1, "only finished candidates are read"
    row = df.iloc[0]
    assert row["Energy"] == -5.0, "the second stage's result is the one reported"
    assert (row["Energy_s1"], row["Energy_s2"]) == (-1.0, -5.0), "every stage's energy is kept"
    assert row["Job_name"] == "job_1_0_s2" and row["Site_labels"] == "s0"
    assert row["Site_indices"] == (0,) and row["n_solute"] == 1
    assert row["Forces"] is None and row["Pressure_tensor"] is None and row["n_ionic_steps"] is None


def test_cleanup_round_keeps_jobs_by_default():
    project = _FakeJobs(job_a=1.0, job_a_s1=1.0)
    candidate = frozenset({0})
    runner = _runner(Stage(_stage_one), project=project)
    runner.cleanup_round([candidate], {"job_a": "finished"}, {candidate: "job_a"})
    assert sorted(project.list_nodes()) == ["job_a", "job_a_s1"]


def test_with_keep_jobs_false_the_last_stage_is_told_to_delete_every_stage_job():
    runner = _runner([Stage(_stage_one, resource_dict={"cores": 1}), Stage(_stage_two, resource_dict={"cores": 2})], keep_jobs=False)
    runner.executor = _RecordingExecutor()
    runner._submit_job([frozenset({0})], 1)

    first, second = runner.executor.calls
    assert first[1][2][0][2] is None, "earlier stages delete nothing"
    assert second[1][2][0][2] == ["job_1_0_s1", "job_1_0_s2"], "the last stage deletes all stages' jobs"


class _ProjectRemovingJobs:
    """Stands in for the worker's Project: loads a job, and fails to remove some."""

    def __init__(self, path):
        self.path = path
        self.removed, self.attempts = [], {}

    def load(self, name):
        return {"energy": -7.0}

    def remove_job(self, name):
        self.attempts[name] = self.attempts.get(name, 0) + 1
        if name == "locked_once" and self.attempts[name] == 1:
            raise RuntimeError("(sqlite3.OperationalError) database is locked")
        if name == "broken":
            raise ValueError("cannot remove")
        self.removed.append(name)


def _run_last_stage_deleting(names, parse_job, monkeypatch, project):
    from unittest.mock import patch

    monkeypatch.setattr(pb.time, "sleep", lambda seconds: None)
    with patch("pyiron_base.Project", lambda path: project):
        return pb._run_stage(lambda *a, **k: "finished", "/proj", "job_x", None, 1, {},
                             parse_job=parse_job, delete_job_names=names)


def test_the_worker_deletes_its_jobs_only_after_parsing_them(monkeypatch):
    project = _ProjectRemovingJobs("/proj")
    order = []

    def parse(job):
        order.append(list(project.removed))
        return {"energy": job["energy"]}

    status, parsed, problem = _run_last_stage_deleting(["job_s1", "job_s2"], parse, monkeypatch, project)

    assert parsed.pop("stage_energies") == [-7.0]
    assert (status, parsed.pop("run_seconds") >= 0, parsed, problem) == ("finished", True, {"energy": -7.0}, None)
    assert order == [[]], "nothing had been removed when the job was parsed"
    assert project.removed == ["job_s1", "job_s2"]


def test_nothing_is_deleted_if_parsing_fails(monkeypatch):
    project = _ProjectRemovingJobs("/proj")
    with pytest.raises(ZeroDivisionError):
        _run_last_stage_deleting(["job_s1"], lambda job: 1 / 0, monkeypatch, project)
    assert project.removed == []


def test_nothing_is_deleted_if_the_result_cannot_be_sent_back(monkeypatch):
    project = _ProjectRemovingJobs("/proj")
    with pytest.raises(Exception):
        _run_last_stage_deleting(["job_s1"], lambda job: {"energy": (i for i in "unpicklable")}, monkeypatch,
                                 project)
    assert project.removed == []


def test_a_locked_database_is_retried_and_a_broken_job_is_reported_not_raised(monkeypatch):
    project = _ProjectRemovingJobs("/proj")

    _, _, problem = _run_last_stage_deleting(["locked_once", "broken", "fine"], lambda job: {"energy": 1.0},
                                             monkeypatch, project)

    assert project.attempts["locked_once"] == 2 and "locked_once" in project.removed
    assert "fine" in project.removed, "one failure does not stop the others"
    assert problem == "broken: ValueError: cannot remove"


def test_nothing_is_deleted_when_the_job_did_not_finish():
    from unittest.mock import patch

    project = _ProjectRemovingJobs("/proj")
    with patch("pyiron_base.Project", lambda path: project):
        result = pb._run_stage(lambda *a, **k: "aborted", "/proj", "job_x", None, 1, {},
                               parse_job=lambda job: {}, delete_job_names=["job_x"])
    assert result == ("aborted", None, None) and project.removed == []


def test_each_finished_candidates_results_are_handed_over_as_soon_as_they_arrive():
    done, failed = frozenset({0}), frozenset({1})
    info = {"energy": -9.0, "initial_structure": "in", "final_structure": "out"}
    runner = _runner(Stage(_stage_one))
    received = []

    runner.wait_for_completion(
        [done, failed], 1, _futures_with({done: ("finished", info, None), failed: ("aborted", None, None)}),
        poll_interval=0.01, max_restarts=0, on_result=lambda c, parsed: received.append((c, parsed)))

    assert received == [(done, info)], "only a finished candidate with parsed results is reported"
    row = runner.result_row(done, 1, info, ["s0", "s1"], base_name="job_1_0")
    assert row["Energy"] == -9.0 and row["Job_name"] == "job_1_0" and row["Site_indices"] == (0,)


def _no_output_error():
    return RuntimeError("executorlib: queue job 5982310 for task abc terminated without producing output "
                        "(timeout, out-of-memory, node failure or cancellation).")


def test_a_no_output_error_is_restarted_only_after_the_grace_period():
    import time

    candidate = frozenset({0})
    info = {"energy": -9.0, "initial_structure": "in", "final_structure": "out"}
    messages, restarted_at = [], []
    runner = _runner(Stage(_stage_one), log=messages.append)

    def restart(c, n_solute):
        restarted_at.append(time.monotonic())
        return _futures_with({c: ("finished", info, None)})[c]

    runner.restart = restart
    started = time.monotonic()
    status_by_name, _ = runner.wait_for_completion(
        [candidate], 1, _futures_with({candidate: _no_output_error()}), poll_interval=0.01, no_output_grace=0.3)

    assert status_by_name == {"job_1_0": "finished"}
    assert len(restarted_at) == 1 and restarted_at[0] - started >= 0.3
    assert any("waiting 0.3 s before restarting" in m for m in messages)


def test_a_no_output_error_still_counts_towards_max_restarts():
    candidate = frozenset({0})
    messages, restarts = [], []
    runner = _runner(Stage(_stage_one), log=messages.append)

    def restart(c, n_solute):
        restarts.append(c)
        return _futures_with({c: _no_output_error()})[c]

    runner.restart = restart
    status_by_name, _ = runner.wait_for_completion(
        [candidate], 1, _futures_with({candidate: _no_output_error()}), poll_interval=0.01, max_restarts=2,
        no_output_grace=0.01)

    assert len(restarts) == 2 and status_by_name == {"job_1_0": "aborted"}
    assert any("exceeded max_restarts" in m for m in messages)


def test_other_errors_are_restarted_without_a_pause():
    import time

    candidate = frozenset({0})
    info = {"energy": -9.0, "initial_structure": "in", "final_structure": "out"}
    runner = _runner(Stage(_stage_one))
    runner.restart = lambda c, n: _futures_with({c: ("finished", info, None)})[c]

    started = time.monotonic()
    status_by_name, _ = runner.wait_for_completion(
        [candidate], 1, _futures_with({candidate: KeyError("forces")}), poll_interval=0.01, no_output_grace=5)

    assert status_by_name == {"job_1_0": "finished"} and time.monotonic() - started < 2


def test_a_deletion_problem_on_a_worker_is_logged_and_left_to_cleanup_round():
    done = frozenset({0})
    info = {"energy": -9.0, "initial_structure": "in", "final_structure": "out"}
    messages = []
    runner = _runner(Stage(_stage_one), keep_jobs=False, log=messages.append)

    status_by_name, job_name_map = runner.wait_for_completion(
        [done], 1, _futures_with({done: ("finished", info, "job_1_0: ValueError: cannot remove")}),
        poll_interval=0.01)
    runner.extract_round_results([done], 1, status_by_name, job_name_map, ["s0"])

    assert any("workers could not delete the jobs of 1 candidate(s)" in m and "cannot remove" in m
               for m in messages)


def test_a_finished_candidate_whose_result_and_job_are_both_gone_is_reported_and_skipped():
    class _NothingLeft(_FakeJobs):
        def load(self, name):
            return None

    done = frozenset({0})
    messages = []
    runner = _runner(Stage(_stage_one), project=_NothingLeft(), keep_jobs=False, log=messages.append)
    status_by_name, job_name_map = runner.wait_for_completion(
        [done], 1, _futures_with({done: "finished"}), poll_interval=0.01)
    df = runner.extract_round_results([done], 1, status_by_name, job_name_map, ["s0"])

    assert len(df) == 0 and any("result was lost and its job is already deleted" in m for m in messages)


class _ProjectThatMustNotBeListed(_FakeJobs):
    def list_nodes(self):
        raise AssertionError("cleanup must not list the whole project")


def _finish(runner, n_solute, results):
    """Runs candidates through wait_for_completion + extract_round_results, as one batch of a round."""
    futures = _futures_with(results)
    runner._parsed, runner._delete_problems = {}, {}
    status_by_name, job_name_map = runner.wait_for_completion(list(futures), n_solute, futures, poll_interval=0.01)
    runner.extract_round_results(list(futures), n_solute, status_by_name, job_name_map, ["s0", "s1", "s2"])
    return status_by_name, job_name_map


_INFO = {"energy": -1.0, "initial_structure": "in", "final_structure": "out"}


def test_cleanup_round_removes_every_stage_of_a_leftover_candidate_and_nothing_else():
    project = _ProjectThatMustNotBeListed(job_1_0_s1=1.0, job_1_0_s2=2.0, job_1_01_s1=3.0, job_1_1_s1=5.0,
                                          job_1_1_s2=6.0, other=4.0)
    runner = _runner([Stage(_stage_one), Stage(_stage_two)], project=project, keep_jobs=False, log=lambda m: None)
    left, deleted = frozenset({0}), frozenset({1})
    status, names = _finish(runner, 1, {left: ("finished", _INFO, "job_1_0_s2: locked"),
                                         deleted: ("finished", _INFO, None)})
    project.jobs.pop("job_1_1_s1"), project.jobs.pop("job_1_1_s2")  # what the worker of `deleted` did

    runner.cleanup_round([left, deleted], status, names)

    assert sorted(project.jobs) == ["job_1_01_s1", "other"]


def test_cleanup_round_does_nothing_when_the_workers_deleted_everything():
    project = _ProjectThatMustNotBeListed(other=4.0)
    messages = []
    runner = _runner(Stage(_stage_one), project=project, keep_jobs=False, log=messages.append)
    status, names = _finish(runner, 1, {frozenset({0}): ("finished", _INFO, None)})
    runner.cleanup_round([frozenset({0})], status, names)
    assert any("workers already deleted" in m for m in messages) and list(project.jobs) == ["other"]


def test_leftovers_of_every_batch_of_a_round_are_cleaned_up():
    # a genetic round submits several batches; submit() starts each one afresh
    project = _ProjectThatMustNotBeListed(job_2_0_1=1.0, job_2_1_2=2.0, job_2_0_2=3.0)
    runner = _runner(Stage(_stage_one), project=project, keep_jobs=False, log=lambda m: None)
    first, second, third = frozenset({0, 1}), frozenset({1, 2}), frozenset({0, 2})
    status, names = {}, {}
    for batch in ({first: ("finished", _INFO, "locked")}, {second: "finished"}, {third: ("finished", _INFO, None)}):
        runner.submit = lambda candidates, n_solute: None  # no executor needed
        s_, n_ = _finish(runner, 2, batch)
        status.update(s_), names.update(n_)
    project.jobs.pop("job_2_0_2")  # the worker of `third` deleted its own job

    runner.cleanup_round([first, second, third], status, names)

    assert project.jobs == {}  # `first`: deletion failed on the worker; `second`: loaded here


def test_cleanup_round_never_removes_aborted_candidates():
    project = _FakeJobs(job_a_s1=1.0, job_a_s2=2.0)
    candidate = frozenset({0})
    runner = _runner([Stage(_stage_one), Stage(_stage_two)], project=project, keep_jobs=False)
    runner.cleanup_round([candidate], {"job_a": "aborted"}, {candidate: "job_a"})
    assert sorted(project.list_nodes()) == ["job_a_s1", "job_a_s2"]


class _ProjectWithJobs:
    def __init__(self, existing):
        self.existing, self.removed = existing, []

    def list_nodes(self):
        return list(self.existing)

    def job_table(self, recursive=True, columns=None, all_columns=True, **kwargs):
        import pandas as pd
        return pd.DataFrame({"job": list(self.existing)})

    def inspect(self, name):
        if name not in self.existing:
            return None

        project = self

        class _Job:  # like pyiron's inspected job: `status` is the plain database string
            status = self.existing[name]

            def remove(self):
                project.remove_job(name)

        return _Job()

    def remove_job(self, name):
        self.removed.append(name)
        del self.existing[name]


def test_reuse_or_clear_existing_job():
    pr = _ProjectWithJobs({"done": "finished", "broken": "aborted"})

    assert pb.reuse_or_clear_existing_job(pr, "done") is True
    assert pb.reuse_or_clear_existing_job(pr, "broken") is False
    assert pr.removed == ["broken"], "an aborted leftover must be removed so it genuinely reruns"
    assert pb.reuse_or_clear_existing_job(pr, "never_existed") is False


def test_partition_none_runs_locally_and_drops_queue_only_keys():
    from executorlib import SingleNodeExecutor

    given = {"cores": 2, "run_time_max": 600, "partition": None}
    executor_cls, resource_dict = pb._resolve_executor(given)
    assert executor_cls is SingleNodeExecutor
    assert resource_dict == {"cores": 2}
    assert given == {"cores": 2, "run_time_max": 600, "partition": None}, "input must not be modified"


def test_a_partition_name_uses_slurm_and_no_partition_runs_locally():
    given = {"cores": 1, "partition": "gpu"}
    executor_cls, resource_dict = pb._resolve_executor(given)
    assert executor_cls is pb.SlurmClusterExecutor and resource_dict == given

    executor_cls, resource_dict = pb._resolve_executor({"cores": 1, "run_time_max": 600})
    assert executor_cls is pb.SingleNodeExecutor and resource_dict == {"cores": 1}


def test_explicit_executor_cls_wins_over_partition():
    from executorlib import SingleNodeExecutor

    executor_cls, resource_dict = pb._resolve_executor({"cores": 1, "partition": "gpu"}, SingleNodeExecutor)
    assert executor_cls is SingleNodeExecutor and resource_dict == {"cores": 1}


def test_none_partition_is_never_sent_to_slurm():
    executor_cls, resource_dict = pb._resolve_executor(
        {"cores": 1, "partition": None}, pb.SlurmClusterExecutor)
    assert executor_cls is pb.SlurmClusterExecutor and resource_dict == {"cores": 1}


class _FakeExecutor:
    """Records the kwargs it was constructed with and acts as a trivial
    context manager, standing in for executorlib's real executor classes."""

    last_kwargs = None

    def __init__(self, **kwargs):
        _FakeExecutor.last_kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_enter_passes_pysqa_config_directory_only_for_slurm_cluster_executor():
    runner = _runner(Stage(_stage_one), pysqa_config_directory="/some/config/dir",
                       executor_cls=_FakeExecutor)
    with runner:
        pass
    assert "pysqa_config_directory" not in _FakeExecutor.last_kwargs

    runner = _runner(Stage(_stage_one), pysqa_config_directory="/some/config/dir",
                     resource_dict={"cores": 1, "partition": "cpu"})
    assert runner.executor_cls is pb.SlurmClusterExecutor


class _InstantExecutor:
    """Stands in for the Slurm executor: every submitted call is already finished."""

    last_kwargs = None
    calls = []

    def __init__(self, **kwargs):
        type(self).last_kwargs = kwargs
        type(self).calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args, **kwargs):
        from concurrent.futures import Future

        tasks = args[2]
        type(self).calls.append([task[0] for task in tasks])  # the job names of the queue job
        future = Future()
        future.set_result([("ok", ("finished", None), [1.0]) for _ in tasks])
        return future


def test_slurm_executor_is_not_given_max_cores():
    from unittest.mock import patch

    with patch.object(pb, "SlurmClusterExecutor", _InstantExecutor):
        runner = _runner(Stage(_stage_one), executor_cls=_InstantExecutor, max_cores=7,
                           pysqa_config_directory="/cfg")
        with runner:
            pass
    assert "max_cores" not in _InstantExecutor.last_kwargs, "executorlib's pysqa executor rejects it"
    assert _InstantExecutor.last_kwargs["pysqa_config_directory"] == "/cfg"


def test_other_executors_still_receive_max_cores():
    runner = _runner(Stage(_stage_one), executor_cls=_FakeExecutor, max_cores=7)
    with runner:
        pass
    assert _FakeExecutor.last_kwargs["max_cores"] == 7


def test_max_in_flight_uses_the_most_demanding_stage():
    runner = _runner([Stage(_stage_one, resource_dict={"cores": 1}),
                        Stage(_stage_two, resource_dict={"cores": 4})], max_cores=10)
    assert runner._max_in_flight() == 2
    assert _runner(Stage(_stage_one), max_cores=100)._max_in_flight() == 100
    assert _runner(Stage(_stage_one, resource_dict={"cores": 8}), max_cores=4)._max_in_flight() == 1


def test_slurm_submissions_are_throttled_and_the_rest_follow_as_jobs_finish():
    from unittest.mock import patch

    candidates = [frozenset({i}) for i in range(5)]
    with patch.object(pb, "SlurmClusterExecutor", _InstantExecutor):
        runner = _runner(Stage(_stage_one), executor_cls=_InstantExecutor, max_cores=2,
                           resource_dict={"cores": 1}, candidates_per_job=1)
        with runner:
            futures = runner.submit(candidates, 1)
            assert len(futures) == 5 and len(_InstantExecutor.calls) == 2, "only max_cores worth of jobs at first"

            status_by_name, _ = runner.wait_for_completion(candidates, 1, futures, poll_interval=0.01)

    assert len(_InstantExecutor.calls) == 5, "the backlog is submitted as earlier jobs finish"
    assert sorted(status_by_name) == [f"job_1_{i}" for i in range(5)]
    assert set(status_by_name.values()) == {"finished"}


def test_no_throttling_without_a_max_cores_limit():
    from unittest.mock import patch

    candidates = [frozenset({i}) for i in range(5)]
    with patch.object(pb, "SlurmClusterExecutor", _InstantExecutor):
        runner = _runner(Stage(_stage_one), executor_cls=_InstantExecutor, max_cores=None)
        with runner:
            assert len(runner.submit(candidates, 1)) == 5
            assert sum(len(names) for names in _InstantExecutor.calls) == 5, "every candidate is submitted at once"


def _make_cache(path):
    (path / "some_call" / "nested").mkdir(parents=True)
    (path / "some_call" / "nested" / "failed_o.h5").write_text("stale failure")
    (path / "stray.txt").write_text("x")


def test_entering_deletes_an_existing_executorlib_cache_and_points_the_executor_at_it(tmp_path):
    _make_cache(tmp_path / "executorlib_cache")
    messages = []
    runner = _runner(Stage(_stage_one), executor_cls=_FakeExecutor, log=messages.append)

    with runner:
        assert not (tmp_path / "executorlib_cache").exists()

    assert _FakeExecutor.last_kwargs["cache_directory"] == str(tmp_path / "executorlib_cache")
    assert any("deleted the executorlib cache" in m for m in messages)


def test_a_missing_cache_is_fine_and_nothing_is_reported(tmp_path):
    messages = []
    with _runner(Stage(_stage_one), executor_cls=_FakeExecutor, log=messages.append):
        pass
    assert not (tmp_path / "executorlib_cache").exists()
    assert not any("executorlib cache" in m for m in messages)


def test_the_cache_is_kept_when_deletion_is_switched_off(tmp_path):
    _make_cache(tmp_path / "executorlib_cache")
    with _runner(Stage(_stage_one), executor_cls=_FakeExecutor, delete_executor_cache_on_start=False):
        pass
    assert (tmp_path / "executorlib_cache" / "some_call" / "nested" / "failed_o.h5").exists()


def test_a_custom_cache_directory_is_the_one_deleted(tmp_path):
    _make_cache(tmp_path / "my_cache")
    _make_cache(tmp_path / "executorlib_cache")
    with _runner(Stage(_stage_one), executor_cls=_FakeExecutor, executor_cache_directory="my_cache"):
        pass
    assert not (tmp_path / "my_cache").exists()
    assert (tmp_path / "executorlib_cache").exists(), "only the configured folder is touched"


def test_an_unsafe_cache_path_is_rejected_before_anything_is_deleted(tmp_path):
    (tmp_path / "precious.txt").write_text("keep")
    project = _FakeJobs()
    project.path = str(tmp_path / "pyiron_project")

    for unsafe in (".", str(tmp_path), str(tmp_path.parent), str(tmp_path / "pyiron_project")):
        with pytest.raises(ValueError):
            _runner(Stage(_stage_one), project=project, executor_cache_directory=unsafe)

    assert (tmp_path / "precious.txt").exists()
    # the same paths are fine when deletion is off, since nothing will be deleted
    _runner(Stage(_stage_one), project=project, executor_cache_directory=".",
             delete_executor_cache_on_start=False)


def test_a_cache_that_cannot_be_deleted_is_reported_but_does_not_stop_the_run(tmp_path):
    from unittest.mock import patch

    _make_cache(tmp_path / "executorlib_cache")
    messages = []
    with patch.object(pb.shutil, "rmtree", side_effect=OSError("permission denied")):
        with _runner(Stage(_stage_one), executor_cls=_FakeExecutor, log=messages.append):
            pass
    assert any("WARNING: could not delete the executorlib cache" in m for m in messages)


def _other_kernels_lock(path):
    import json
    import time

    with open(path, "w") as f:
        json.dump({"host": "another-machine", "pid": 4242, "token": "x", "started": "earlier"}, f)


def test_a_second_kernel_cannot_start_on_a_cache_the_first_is_using_and_deletes_nothing(tmp_path):
    from autodpd.odyssey.run_lock import RunLockedError

    _make_cache(tmp_path / "executorlib_cache")
    _other_kernels_lock(str(tmp_path / "executorlib_cache.lock"))

    with pytest.raises(RunLockedError, match="executorlib cache"):
        with _runner(Stage(_stage_one), executor_cls=_FakeExecutor):
            pytest.fail("must not start")

    assert (tmp_path / "executorlib_cache" / "some_call" / "nested" / "failed_o.h5").exists()


def test_the_cache_lock_is_held_while_the_runner_runs_and_released_after(tmp_path):
    lock_file = tmp_path / "executorlib_cache.lock"
    with _runner(Stage(_stage_one), executor_cls=_FakeExecutor):
        assert lock_file.exists()
    assert not lock_file.exists()


def _results_table(*candidates, n_solute=1):
    import pandas as pd

    return pd.DataFrame({"Site_indices": [tuple(sorted(c)) for c in candidates], "n_solute": n_solute})


def _job_on_disk(folder, name):
    (folder / f"{name}.h5").write_text("hdf5")
    (folder / f"{name}_hdf5" / name).mkdir(parents=True)
    (folder / f"{name}_hdf5" / name / "lmp.in").write_text("run")


def test_the_end_of_search_check_removes_job_files_left_behind_by_finished_candidates(tmp_path):
    project = _FakeJobs()
    project.path = str(tmp_path)
    for name in ("job_1_0_s1", "job_1_0_s2", "job_1_1_s2", "job_1_2_s1"):
        _job_on_disk(tmp_path, name)
    messages = []
    runner = _runner([Stage(_stage_one), Stage(_stage_two)], project=project, keep_jobs=False,
                       log=messages.append)

    # (0,) and (1,) finished (they are in the table); (2,) aborted, so its files must stay
    cleaned = runner.final_cleanup(_results_table(frozenset({0}), frozenset({1})))

    assert cleaned == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["job_1_2_s1.h5", "job_1_2_s1_hdf5"]
    assert any("found 3 job(s)" in m for m in messages)


def test_the_end_of_search_check_also_drops_a_database_entry_that_was_left(tmp_path):
    project = _ProjectWithJobs({"job_1_0": "finished"})
    project.path = str(tmp_path)
    runner = _runner(Stage(_stage_one), project=project, keep_jobs=False, log=lambda m: None)
    assert runner.final_cleanup(_results_table(frozenset({0}))) == 1
    assert project.removed == ["job_1_0"]


def test_the_end_of_search_check_does_nothing_when_jobs_are_kept(tmp_path):
    project = _FakeJobs()
    project.path = str(tmp_path)
    _job_on_disk(tmp_path, "job_1_0")
    runner = _runner(Stage(_stage_one), project=project, keep_jobs=True)
    assert runner.final_cleanup(_results_table(frozenset({0}))) == 0
    assert (tmp_path / "job_1_0.h5").exists()


# -- progress display ---------------------------------------------------------------------------------

class _RecordingBar:
    def __init__(self, total):
        self.total, self.n, self.postfix, self.closed = total, 0, {}, False

    def update(self, k):
        self.n += k

    def set_postfix(self, refresh=True, **values):
        self.postfix = values

    def close(self):
        self.closed = True


def test_the_progress_bar_counts_finished_and_given_up_candidates(monkeypatch):
    bars = []
    monkeypatch.setattr(pb.PyironRunner, "_progress_bar",
                        staticmethod(lambda total, n_solute, poll: bars.append(_RecordingBar(total)) or bars[-1]))
    runner = _runner(Stage(_stage_one), log=lambda m: None)
    done, failed = frozenset({0}), frozenset({1})
    runner.wait_for_completion([done, failed], 1,
                                _futures_with({done: ("finished", _INFO), failed: KeyError("x")}),
                                poll_interval=0.01, max_restarts=0)
    bar = bars[0]
    assert bar.total == 2 and bar.n == 2 and bar.closed
    assert bar.postfix == {"aborted": 1, "gave_up": 1, "pending": 0}


def test_status_lines_go_to_the_log_file_only_and_errors_are_still_shown_at_once(tmp_path, capsys):
    from autodpd.odyssey.logging_utils import Logger

    log = Logger(str(tmp_path / "search.log"))
    runner = _runner(Stage(_stage_one), log=log)
    results = {frozenset({i}): ("finished", _INFO) for i in range(20)}
    results[frozenset({99})] = KeyError("forces")
    # a long poll_interval: no periodic status line within this round, only the final one
    runner.wait_for_completion(list(results), 1, _futures_with(results), poll_interval=1000, max_restarts=0)

    file_lines = (tmp_path / "search.log").read_text().splitlines()
    status_lines = [line for line in file_lines if "finished: " in line]
    assert len(status_lines) == 1 and "finished: 20   aborted: 1   pending: 0   total: 21" in status_lines[0]
    printed = capsys.readouterr().out
    assert "finished: " not in printed, "the progress bar shows the counts on screen"
    assert "job_1_99: KeyError" in printed and any("job_1_99: KeyError" in line for line in file_lines)


def test_the_end_of_search_check_asks_the_database_once_not_once_per_job(tmp_path):
    # pyiron's `inspect` logs a WARNING for every job that is not in the database; with keep_jobs=False
    # that is every finished job, so the check must not inspect them one by one
    project = _ProjectWithJobs({})
    project.path = str(tmp_path)
    queries = []
    project.inspect = lambda name: queries.append(name)
    table = project.job_table
    project.job_table = lambda **kwargs: queries.append("job_table") or table(**kwargs)
    runner = _runner(Stage(_stage_one), project=project, keep_jobs=False, log=lambda m: None)
    assert runner.final_cleanup(_results_table(*[frozenset({i}) for i in range(50)])) == 0
    assert queries == ["job_table"]


_H5PY_MISSING_GROUP = KeyError("Unable to open object (object 'input' doesn't exist)")


class _ProjectWithDamagedJob:
    """A pyiron-like project in a real folder. The HDF5 file of job `damaged` cannot be read: pyiron's
    removal raises h5py's KeyError before it reaches the database row (`inspect_fails`: already the
    lookup does). Other jobs are removed normally."""

    def __init__(self, folder, inspect_fails=False):
        self.folder = folder
        self.path = str(folder) + os.sep
        self.rows = {"damaged": 7, "fine": 8, "aborted": 9}  # job name -> database id
        self.inspect_fails = inspect_fails
        self.db = SimpleNamespace(delete_item=self._delete_row)
        for name in self.rows:
            (folder / f"{name}.h5").write_bytes(b"not really HDF5")
            (folder / f"{name}_hdf5" / name).mkdir(parents=True)

    def _delete_row(self, job_id):
        self.rows = {name: i for name, i in self.rows.items() if i != job_id}

    def get_job_id(self, name):
        return self.rows.get(name)

    def on_disk(self, name):
        return (self.folder / f"{name}.h5").exists() or (self.folder / f"{name}_hdf5").exists()

    def inspect(self, name):
        if name not in self.rows:
            return None
        if self.inspect_fails and name == "damaged":
            raise _H5PY_MISSING_GROUP
        project = self

        class _Job:
            status = "aborted"

            def remove(self):
                project.remove_job(name)

        return _Job()

    def remove_job(self, name):
        if name == "damaged":
            raise _H5PY_MISSING_GROUP
        if name in self.rows:
            import shutil
            shutil.rmtree(self.folder / f"{name}_hdf5")
            (self.folder / f"{name}.h5").unlink()
            del self.rows[name]


@pytest.mark.parametrize("inspect_fails", [False, True])
def test_a_damaged_leftover_does_not_block_its_own_rerun(tmp_path, inspect_fails, capsys):
    project = _ProjectWithDamagedJob(tmp_path, inspect_fails=inspect_fails)

    assert pb.reuse_or_clear_existing_job(project, "damaged") is False, "the job runs again"
    assert "damaged" not in project.rows and not project.on_disk("damaged")
    assert project.on_disk("fine") and "fine" in project.rows, "nothing else is touched"
    assert "deleted its files and database entry directly" in capsys.readouterr().out


def test_the_worker_deletes_a_damaged_job_directly_and_reports_no_problem(tmp_path):
    project = _ProjectWithDamagedJob(tmp_path)
    assert pb._remove_jobs(project, ["damaged", "fine"], sleep=lambda s: None) is None
    assert project.rows == {"aborted": 9}
    assert not project.on_disk("damaged") and not project.on_disk("fine")


def test_a_locked_database_is_still_retried_not_deleted_directly(tmp_path):
    project = _ProjectWithDamagedJob(tmp_path)
    attempts = []
    original = project.remove_job

    def locked_once(name):
        attempts.append(name)
        if len(attempts) == 1:
            raise OSError("(sqlite3.OperationalError) database is locked")
        original(name)

    project.remove_job = locked_once
    assert pb._remove_jobs(project, ["fine"], sleep=lambda s: None) is None
    assert attempts == ["fine", "fine"] and "fine" not in project.rows


def test_other_removal_errors_are_still_reported_not_deleted_directly(tmp_path):
    project = _ProjectWithDamagedJob(tmp_path)
    project.remove_job = lambda name: (_ for _ in ()).throw(ValueError("Child jobs are protected"))
    problem = pb._remove_jobs(project, ["fine"], sleep=lambda s: None)
    assert "ValueError" in problem and project.on_disk("fine") and "fine" in project.rows


@pytest.mark.parametrize("inspect_fails", [False, True])
def test_cleanup_removes_a_damaged_leftover_and_goes_on(tmp_path, inspect_fails):
    project = _ProjectWithDamagedJob(tmp_path, inspect_fails=inspect_fails)
    messages = []
    runner = _runner(Stage(_stage_one), project=project, keep_jobs=False, log=messages.append)
    damaged, fine = frozenset({0}), frozenset({1})
    runner._leftovers = {"damaged", "fine"}
    runner.cleanup_round([damaged, fine], {"damaged": "finished", "fine": "finished"},
                          {damaged: "damaged", fine: "fine"})

    assert project.rows == {"aborted": 9}
    assert not project.on_disk("damaged") and not project.on_disk("fine")
    assert any("WARNING: job damaged" in m and "deleted its files and database entry directly" in m
               for m in messages)


def test_a_database_row_whose_hdf5_file_is_gone_is_dropped_without_a_warning(tmp_path):
    project = _ProjectWithDamagedJob(tmp_path)
    (tmp_path / "damaged.h5").unlink()
    (tmp_path / "damaged_hdf5" / "damaged").rmdir()
    (tmp_path / "damaged_hdf5").rmdir()
    project.remove_job = lambda name: (_ for _ in ()).throw(OSError("Unable to open file (file does not exist)"))
    messages = []
    runner = _runner(Stage(_stage_one), project=project, keep_jobs=False, log=messages.append)
    runner._remove_one("damaged")
    assert "damaged" not in project.rows
    assert not any("WARNING" in m for m in messages)


class _CountingExecutor:
    """Stands in for an executorlib executor class: counts how many were opened and closed."""

    opened, closed = 0, 0

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        _CountingExecutor.opened += 1
        return self

    def __exit__(self, *exc):
        _CountingExecutor.closed += 1
        return False


def test_every_round_ends_with_a_fresh_executor_and_an_empty_executorlib_cache(tmp_path):
    _CountingExecutor.opened = _CountingExecutor.closed = 0
    cache = tmp_path / "executorlib_cache"
    messages = []
    runner = _runner(Stage(_stage_one), executor_cls=_CountingExecutor, executor_cache_directory=str(cache),
                       keep_jobs=False, log=messages.append)
    with runner:
        first = runner.executor
        cache.mkdir(exist_ok=True)
        (cache / "task_123.h5").write_text("a finished call")
        runner._parsed = {"job_1_0": {"energy": -1.0}}
        runner.cleanup_round([], {}, {})
        assert runner.executor is not first and (_CountingExecutor.opened, _CountingExecutor.closed) == (2, 1)
        assert not cache.exists(), "the cache of the finished round is gone"
        assert runner._parsed == {}, "nothing of the round is kept"
    assert _CountingExecutor.closed == 2


def test_a_runner_used_without_entering_it_is_left_alone_at_the_end_of_a_round():
    runner = _runner(Stage(_stage_one))
    runner.executor = _RecordingExecutor()
    runner.cleanup_round([], {}, {})
    assert isinstance(runner.executor, _RecordingExecutor)


def test_the_worker_reports_how_long_the_calculation_took(monkeypatch):
    from unittest.mock import patch

    class _Project:
        def __init__(self, path):
            pass

        def load(self, name):
            return {"energy": -1.0}

    def slow_stage(*args, **kwargs):
        import time
        time.sleep(0.05)
        return "finished"

    with patch("pyiron_base.Project", _Project):
        status, parsed, _ = pb._run_stage(slow_stage, "/proj", "job_x", None, 1, {},
                                          parse_job=lambda job: {"energy": job["energy"]})
    assert status == "finished" and parsed["energy"] == -1.0 and parsed["run_seconds"] >= 0.05


def test_rows_carry_the_run_and_turnaround_times_and_the_round_logs_the_worker_median():
    done = frozenset({0})
    info = {"energy": -9.0, "initial_structure": "in", "final_structure": "out", "run_seconds": 6.0}
    messages = []
    runner = _runner(Stage(_stage_one), log=messages.append)
    runner._submitted_at[done] = 0.0  # submitted long ago (time.monotonic() counts from boot)

    status_by_name, job_name_map = runner.wait_for_completion(
        [done], 1, _futures_with({done: ("finished", info)}), poll_interval=0.01)
    row = runner.extract_round_results([done], 1, status_by_name, job_name_map, ["s0"]).iloc[0]

    assert row["Run_seconds"] == 6.0 and row["Turnaround_seconds"] > 6.0
    assert any("time per candidate (median of 1): 6.0 s on the worker" in m for m in messages)
    assert not any("outside the calculation" in m for m in messages), \
        "the turnaround holds the wait behind the job's other candidates: it is no measure of overhead"


def test_the_round_logs_how_busy_the_places_were_and_the_queue_wait_per_job(monkeypatch):
    messages = []
    runner = _runner(Stage(_stage_one), max_cores=4, resource_dict={"cores": 1}, log=messages.append)
    now = 1000.0
    monkeypatch.setattr(pb.time, "monotonic", lambda: now)
    runner._round_started = now - 100.0  # 4 places for 100 s: 400 place-seconds
    # (candidates, worker seconds per stage, submission to done): 300 s calculating, waits of 10, 20 and 300 s
    runner._job_summary = [(3, [90.0], 100.0), (3, [90.0], 110.0), (4, [120.0], 420.0)]
    runner._log_jobs(1)

    line = next(m for m in messages if "places busy" in m)
    assert "places busy calculating 75 % of the round's 100 s (4 place(s))" in line
    assert "waiting in the queue and starting up: median 20 s per job, longest 5.0 min" in line
    assert runner._job_summary == [] and runner._round_started is None, "consumed: the next round starts afresh"


def test_without_max_cores_only_the_queue_wait_is_logged():
    messages = []
    runner = _runner(Stage(_stage_one), max_cores=None, log=messages.append)
    runner._round_started = 0.0
    runner._job_summary = [(1, [5.0], 7.0)]
    runner._log_jobs(1)
    assert any("waiting in the queue and starting up: median 2 s per job" in m for m in messages)
    assert not any("places busy" in m for m in messages), "how many places there are is not known"



def _task_files(cache, name):
    """What executorlib leaves for one call: input/output file and the queue job's working directory."""
    cache.mkdir(exist_ok=True)
    (cache / f"{name}_i.h5").write_text("input")
    (cache / f"{name}_o.h5").write_text("output")
    (cache / name).mkdir()
    (cache / name / "slurm.out").write_text("log")


class _JobExecutor:
    """Stands in for executorlib: every call is a queue job that is done at once. `outcome(job_name, attempt)`
    gives each candidate's outcome; the executorlib names of the calls are in `keys`."""

    def __init__(self, outcome=None):
        self.outcome = outcome or (lambda name, attempt: ("ok", ("finished", {"energy": -1.0}), [1.0]))
        self.keys, self.attempts, self.sizes = [], {}, []

    def submit(self, fn, *args, resource_dict=None, progress_file=None, **kwargs):
        self.keys.append(resource_dict["cache_key"])
        self.sizes.append(len(args[2]))
        outcomes = []
        for names, _, _ in args[2]:
            name = names[-1]
            self.attempts[name] = self.attempts.get(name, -1) + 1
            outcomes.append(self.outcome(name, self.attempts[name]))
        future = Future()
        future.set_result(outcomes)
        return future


def test_a_finished_queue_job_leaves_nothing_in_the_executorlib_cache(tmp_path):
    cache = tmp_path / "executorlib_cache"
    done = frozenset({0})
    for name in ("job_1_0", "job_1_1"):
        _task_files(cache, name)
    runner = _runner(Stage(_stage_one), executor_cache_directory=str(cache))
    runner.executor = _JobExecutor()
    runner.wait_for_completion([done], 1, runner.submit([done], 1), poll_interval=0.01)

    assert sorted(os.listdir(cache)) == ["job_1_1", "job_1_1_i.h5", "job_1_1_o.h5"], "only the other call's files"


def test_a_failed_candidate_loses_its_stored_failure_before_it_is_restarted(tmp_path):
    cache = tmp_path / "executorlib_cache"
    candidate = frozenset({0})
    _task_files(cache, "job_1_0")
    runner = _runner(Stage(_stage_one), executor_cache_directory=str(cache))
    seen_at_restart = []

    def outcome(name, attempt):
        if attempt == 0:
            return "error", RuntimeError("crashed"), [1.0]
        seen_at_restart.append(sorted(os.listdir(cache)))
        return "ok", ("finished", {"energy": -1.0}), [1.0]

    runner.executor = _JobExecutor(outcome)
    status, _ = runner.wait_for_completion([candidate], 1, runner.submit([candidate], 1),
                                            poll_interval=0.01, max_restarts=1)
    assert seen_at_restart == [[]], "executorlib would have returned the stored failure instead of running it"
    assert status == {"job_1_0": "finished"}
    kept, = os.listdir(tmp_path / "executorlib_cache_failed")
    assert kept.startswith("job_1_0_")
    assert sorted(os.listdir(tmp_path / "executorlib_cache_failed" / kept)) == ["job_1_0", "job_1_0_i.h5", "job_1_0_o.h5"]
    assert os.listdir(tmp_path / "executorlib_cache_failed" / kept / "job_1_0") == ["slurm.out"], \
        "the Slurm output of the failure is kept"


def test_with_several_stages_every_stage_is_cleaned_once_the_last_is_done(tmp_path):
    cache = tmp_path / "executorlib_cache"
    candidate = frozenset({0})
    for name in ("job_1_0_s1", "job_1_0_s2"):
        _task_files(cache, name)
    runner = _runner([Stage(_stage_one, resource_dict={"cores": 1}), Stage(_stage_two, resource_dict={"cores": 2})], executor_cache_directory=str(cache))
    runner.executor = _JobExecutor()
    runner.wait_for_completion([candidate], 1, runner.submit([candidate], 1), poll_interval=0.01)
    assert os.listdir(cache) == []



def test_a_worker_error_keeps_its_type_and_carries_the_worker_traceback():
    import cloudpickle

    def stage(project_path, job_name, structure, cores):
        open_damaged_file()

    def open_damaged_file():
        raise RuntimeError("Unable to execute link specific callback (wrong B-tree signature)")

    with pytest.raises(RuntimeError) as raised:
        pb._run_stage(stage, "/proj", "job_x", None, 1, {})
    sent_back = cloudpickle.loads(cloudpickle.dumps(raised.value))  # as executorlib returns it
    assert type(sent_back) is RuntimeError and "wrong B-tree signature" in str(sent_back)
    assert "open_damaged_file" in sent_back.worker_traceback, "the traceback says where it failed"


def test_the_worker_traceback_is_logged_once_per_distinct_error():
    def failure(message):
        error = RuntimeError(message)
        error.worker_traceback = f"Traceback (most recent call last):\n  File x, in run\nRuntimeError: {message}"
        return error

    candidates = [frozenset({i}) for i in range(3)]
    errors = {candidates[0]: failure("bad B-tree"), candidates[1]: failure("bad B-tree"),
              candidates[2]: failure("other")}
    messages = []
    runner = _runner(Stage(_stage_one), log=messages.append)
    runner.wait_for_completion(candidates, 1, _futures_with(errors), poll_interval=0.01, max_restarts=0)

    tracebacks = [m for m in messages if "traceback on the worker" in m]
    assert len(tracebacks) == 2, "one per distinct error"
    assert any("RuntimeError: bad B-tree" in m for m in tracebacks)
    assert sum("job_1_" in m and "RuntimeError" in m and "traceback" not in m for m in messages) == 3, \
        "every failure still has its own line"



class _ExecutorlibLikeExecutor:
    """Behaves like executorlib for names: a call submitted under the name of one it already ran is taken as
    a duplicate of it and never runs (its future never completes). Fails the first attempt of `failing`."""

    def __init__(self, failing=()):
        self.failing, self.names = set(failing), []

    def submit(self, fn, *args, resource_dict=None, **kwargs):
        name = resource_dict["cache_key"]
        if name in self.names:
            raise AssertionError(f"{name} was submitted twice: executorlib would wait for it forever")
        self.names.append(name)
        (job_names, _, _), = args[2]
        job_name = job_names[-1]
        future = Future()
        if job_name in self.failing and not name.endswith(tuple(f"_r{i}" for i in range(1, 10))):
            future.set_exception(RuntimeError("wrong B-tree signature"))
        else:
            future.set_result([("ok", ("finished", {"energy": -1.0}), [1.0])])
        return future


def test_a_restart_gets_its_own_executorlib_name_so_it_really_runs():
    candidates = [frozenset({0}), frozenset({1})]
    runner = _runner(Stage(_stage_one))
    runner.executor = _ExecutorlibLikeExecutor(failing={"job_1_0"})
    futures = runner.submit(candidates, 1)
    status, _ = runner.wait_for_completion(candidates, 1, futures, poll_interval=0.01, max_restarts=2)

    assert status == {"job_1_0": "finished", "job_1_1": "finished"}
    assert runner.executor.names == ["job_1_0", "job_1_1", "job_1_0_r1"]


def test_every_attempt_of_every_stage_is_named_apart():
    runner = _runner([Stage(_stage_one, resource_dict={"cores": 1}), Stage(_stage_two, resource_dict={"cores": 2})])
    runner.executor = _RecordingExecutor()
    candidate = frozenset({0})
    runner._submit_job([candidate], 1)
    runner._submit_job([candidate], 1)
    keys = [call[2]["resource_dict"]["cache_key"] for call in runner.executor.calls]
    assert keys == ["job_1_0_s1", "job_1_0_s2", "job_1_0_s1_r1", "job_1_0_s2_r1"]
    assert [call[1][2][0][0] for call in runner.executor.calls] == [["job_1_0_s1"], ["job_1_0_s2"]] * 2, \
        "the pyiron jobs keep their names"


def test_the_files_of_a_restarted_attempt_are_cleaned_under_its_own_name(tmp_path):
    cache = tmp_path / "executorlib_cache"
    _task_files(cache, "job_1_0_r1")
    runner = _runner(Stage(_stage_one), executor_cache_directory=str(cache))
    runner.executor = _RecordingExecutor()
    candidate = frozenset({0})
    runner._submit_job([candidate], 1)
    restart = runner._submit_job([candidate], 1)  # the restart, named job_1_0_r1
    assert restart.keys == ["job_1_0_r1"]
    runner._delete_task_files(restart.keys)
    assert os.listdir(cache) == []


# -- queue jobs of several candidates -------------------------------------------------------------------

def _worker_project():
    """pyiron's Project on the worker, as a stand-in whose jobs all have energy -7."""
    from unittest.mock import patch

    class _Project:
        def __init__(self, path):
            self.path = path

        def load(self, name):
            return {"energy": -7.0}

    return patch("pyiron_base.Project", _Project)


def test_a_queue_job_runs_its_candidates_in_order_and_one_failure_does_not_stop_the_others(tmp_path):
    ran = []

    def stage(project_path, job_name, structure, cores):
        ran.append(job_name)
        if job_name == "b":
            raise ValueError("lost atoms")
        return "finished"

    progress = str(tmp_path / "job.progress")
    with _worker_project():
        outcomes = pb._run_stage_batch([(stage, {}, lambda job: {"energy": job["energy"]}, False)], "/proj",
                                       [(["a"], None, None), (["b"], None, None), (["c"], None, None)], 1,
                                       progress_file=progress)

    assert ran == ["a", "b", "c"]
    assert [o[0] for o in outcomes] == ["ok", "error", "ok"]
    assert outcomes[0][1][0] == "finished" and outcomes[0][1][1]["energy"] == -7.0
    assert isinstance(outcomes[1][1], ValueError) and "lost atoms" in outcomes[1][1].worker_traceback
    assert all(len(o[2]) == 1 and o[2][0] >= 0 for o in outcomes), "each candidate's time in this stage"
    records, offset = pb.read_progress_records(progress)
    assert [r[:2] for r in records] == [("start", 0), ("done", 0), ("start", 1), ("done", 1), ("start", 2), ("done", 2)]
    assert offset == os.path.getsize(progress)


def test_a_later_stage_passes_on_an_earlier_failure_and_runs_the_rest():
    ran = []
    previous = [("error", KeyError("x"), [2.0]), ("ok", ("finished", None, None), [3.0])]
    outcomes = pb._run_stage_batch([(lambda p, name, s, c: ran.append(name) or "finished", {}, None, False)],
                                   "/proj", [(["a_s2"], None, None), (["b_s2"], None, None)], 1, previous=previous)
    assert ran == ["b_s2"] and outcomes[0] is previous[0]
    assert outcomes[1][0] == "ok" and outcomes[1][2][0] == 3.0 and len(outcomes[1][2]) == 2, \
        "both stages' times are kept"


def test_a_result_that_cannot_be_sent_back_fails_only_its_own_candidate():
    from unittest.mock import patch

    import cloudpickle

    class _Project:
        def __init__(self, path):
            pass

        def load(self, name):
            return name

    def parse(job):
        return {"energy": (i for i in "x")} if job == "bad" else {"energy": -1.0}

    with patch("pyiron_base.Project", _Project):
        outcomes = pb._run_stage_batch([(lambda *a: "finished", {}, parse, False)], "/proj",
                                       [(["bad"], None, None), (["good"], None, None)], 1)
    assert outcomes[0][0] == "error" and "cannot be sent back" in str(outcomes[0][1])
    assert outcomes[1][0] == "ok"
    cloudpickle.dumps(outcomes)  # the job's return value travels


def test_a_record_still_being_written_is_left_for_the_next_read(tmp_path):
    import cloudpickle

    path = str(tmp_path / "job.progress")
    pb._append_record(path, cloudpickle.dumps(("start", 0)))
    whole = os.path.getsize(path)
    with open(path, "ab") as f:
        f.write((100).to_bytes(8, "big") + b"partial")  # a record the worker is still writing
    records, offset = pb.read_progress_records(path)
    assert records == [("start", 0)] and offset == whole
    assert pb.read_progress_records(str(tmp_path / "missing.progress")) == ([], 0)


def test_candidates_per_job_fixes_the_job_size():
    runner = _runner(Stage(_stage_one), candidates_per_job=7)
    runner._backlog = list(range(100))
    assert runner._job_size() == 7


def test_the_job_size_starts_small_then_follows_the_measured_times():
    runner = _runner(Stage(_stage_one), max_cores=None, job_minutes=1, initial_candidates_per_job=4,
                       resource_dict={"cores": 1})
    runner._backlog = list(range(1000))
    assert runner._job_size() == 4, "nothing timed yet"
    runner._stage_seconds[0].extend([2.0, 2.0, 3.0])
    assert runner._job_size() == 30, "one minute of 2 s candidates"


def test_a_job_takes_at_most_half_of_run_time_max():
    runner = _runner(Stage(_stage_one), max_cores=None, job_minutes=60,
                       resource_dict={"cores": 1, "run_time_max": 600, "partition": "p"})
    runner._backlog = list(range(1000))
    runner._stage_seconds[0].extend([10.0])
    assert runner._job_size() == 30, "300 s of 10 s candidates, not an hour's worth"


def test_the_end_of_a_round_is_spread_over_every_place():
    runner = _runner(Stage(_stage_one), max_cores=10, job_minutes=60, resource_dict={"cores": 1})
    runner._stage_seconds[0].extend([1.0])
    runner._backlog = list(range(25))
    assert runner._job_size() == 3, "25 candidates over 10 places, not one job of 25"


def test_bad_job_sizes_are_rejected():
    for bad in ({"candidates_per_job": 0}, {"candidates_per_job": 2.5}, {"initial_candidates_per_job": 0},
                {"job_minutes": 0}):
        with pytest.raises(ValueError):
            _runner(Stage(_stage_one), **bad)


def test_a_round_is_calculated_in_queue_jobs_of_the_given_size():
    candidates = [frozenset({i}) for i in range(25)]
    messages = []
    runner = _runner(Stage(_stage_one), candidates_per_job=10, log=messages.append)
    runner.executor = _JobExecutor()
    status, _ = runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=0.01)

    assert runner.executor.sizes == [10, 10, 5]
    assert set(status.values()) == {"finished"} and len(status) == 25
    assert any("3 queue job(s) of 5-10 candidate(s) (candidates_per_job=10)" in m for m in messages)
    assert any("waiting in the queue and starting up" in m for m in messages)


def test_results_arrive_from_the_progress_file_before_the_job_is_done():
    import threading

    import cloudpickle

    candidates = [frozenset({0}), frozenset({1})]
    info = {"energy": -1.0, "initial_structure": "in", "final_structure": "out"}
    job_futures, seen = [], []

    class _SlowJob:
        def submit(self, fn, *args, resource_dict=None, progress_file=None, **kwargs):
            outcome = ("ok", ("finished", info), [1.0])
            pb._append_record(progress_file, cloudpickle.dumps(("done", 0, outcome)))  # the first is done
            future = Future()
            job_futures.append(future)
            threading.Timer(0.5, lambda: future.set_result([outcome, outcome])).start()
            return future

    runner = _runner(Stage(_stage_one), candidates_per_job=2, log=lambda m: None)
    runner.executor = _SlowJob()
    status, _ = runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=0.01,
                                            on_result=lambda c, parsed: seen.append((c, job_futures[0].done())))

    assert seen[0] == (candidates[0], False), "handed over while its job was still running"
    assert [c for c, _ in seen] == candidates, "each candidate once"
    assert set(status.values()) == {"finished"}


def _job_ending_early(records):
    """An executor whose first queue job ends with a time limit after writing `records`; later jobs succeed."""
    import cloudpickle

    class _Executor(_JobExecutor):
        def submit(self, fn, *args, resource_dict=None, progress_file=None, **kwargs):
            if self.keys:
                return super().submit(fn, *args, resource_dict=resource_dict, **kwargs)
            self.keys.append(resource_dict["cache_key"])
            for record in records:
                pb._append_record(progress_file, cloudpickle.dumps(record))
            future = Future()
            future.set_exception(_no_output_error())
            return future

    return _Executor()


def test_a_job_that_ends_early_keeps_what_it_finished_and_only_counts_the_candidate_it_was_running():
    candidates = [frozenset({i}) for i in range(3)]
    finished = ("ok", ("finished", {"energy": -2.0, "initial_structure": "in", "final_structure": "out"}), [1.0])
    messages = []
    runner = _runner(Stage(_stage_one), candidates_per_job=3, log=messages.append)
    runner.executor = _job_ending_early([("start", 0), ("done", 0, finished), ("start", 1)])

    status, _ = runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=0.01,
                                            max_restarts=1, no_output_grace=0.01)

    assert status == {"job_1_0": "finished", "job_1_1": "finished", "job_1_2": "finished"}
    assert runner._parsed["job_1_0"]["energy"] == -2.0, "kept from the progress file, not calculated again"
    # only the other two were submitted again, each in a job of its own: the one never started at once, the one
    # that was running after the grace pause of its "terminated without producing output" error
    assert runner.executor.sizes == [1, 1]
    assert list(runner.executor.attempts) == ["job_1_2", "job_1_1"]
    assert any("1 candidate(s) it was running count as failed, 1 it had not started are submitted again" in m
               for m in messages)
    assert any("job_1_1: waiting" in m for m in messages) and not any("job_1_2:" in m for m in messages)


def test_without_progress_records_every_unfinished_candidate_of_a_failed_job_counts():
    candidates = [frozenset({i}) for i in range(2)]
    runner = _runner(Stage(_stage_one), candidates_per_job=2, log=lambda m: None)
    runner.executor = _job_ending_early([])
    status, _ = runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=0.01,
                                            max_restarts=0, no_output_grace=0.01)
    assert status == {"job_1_0": "aborted", "job_1_1": "aborted"}


def test_a_job_taking_more_than_half_of_run_time_max_is_warned_about():
    candidates = [frozenset({i}) for i in range(2)]
    messages = []
    runner = _runner(Stage(_stage_one), candidates_per_job=2, log=messages.append,
                       resource_dict={"cores": 1, "run_time_max": 100, "partition": "p"})
    runner.executor = _JobExecutor(lambda name, attempt: ("ok", ("finished", {"energy": -1.0}), [30.0]))
    runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=0.01)
    assert any("longest on the worker 1.0 min of run_time_max=2 min" in m for m in messages)
    assert any("WARNING: a queue job took more than half of run_time_max" in m for m in messages)


# ---- one attempt at a time, for callers that count the attempts themselves (DftVerifier) -------------------

def test_an_attempt_gets_its_own_executorlib_name_and_is_left_to_the_caller():
    runner = _runner(Stage(_stage_one))
    runner.executor = _JobExecutor()
    first = runner.submit_attempt(frozenset({0}), 1, 0)
    third = runner.submit_attempt(frozenset({0}), 1, 2)

    assert runner.executor.keys == ["job_1_0", "job_1_0_r2"], "the same attempt always gets the same name"
    assert runner.executor.sizes == [1, 1], "every attempt is a queue job of its own"
    assert runner._jobs == {} and runner._job_of == {}, "wait_for_completion does not watch them"
    assert runner.attempt_outcome(first) == ("finished", {"energy": -1.0})
    assert runner.attempt_outcome(third)[0] == "finished"


def test_the_outcome_of_a_failed_attempt_is_raised():
    runner = _runner(Stage(_stage_one))
    runner.executor = _JobExecutor(lambda name, attempt: ("error", ValueError("lost atoms"), [1.0]))
    with pytest.raises(ValueError, match="lost atoms"):
        runner.attempt_outcome(runner.submit_attempt(frozenset({0}), 1, 0))


def test_an_attempt_whose_queue_job_died_raises_that_error():
    runner = _runner(Stage(_stage_one))
    runner.executor = _JobExecutor()
    job = runner.submit_attempt(frozenset({0}), 1, 0)
    job.future = Future()
    job.future.set_exception(RuntimeError("terminated without producing output"))
    with pytest.raises(RuntimeError, match="without producing output"):
        runner.attempt_outcome(job)


def test_columns_only_one_engine_has_reach_the_results_row():
    runner = _runner(Stage(_stage_one))
    structure = bulk("Ni", cubic=True)
    row = runner.result_row(frozenset({1}), 1, {"energy": -1.0, "initial_structure": structure,
                                                 "final_structure": structure,
                                                 "extras": {"Magnetic_moments": [0.6], "n_attempts": 2}},
                             sites=["a", "b"])
    assert row["Magnetic_moments"] == [0.6] and row["n_attempts"] == 2 and row["Energy"] == -1.0


# ---- chained stages ------------------------------------------------------------------------------------------

def _relaxed(structure, shift):
    """What a stage hands on: the structure with its atoms moved and its cell stretched."""
    final = structure.copy()
    final.set_cell(structure.cell * 1.01, scale_atoms=False)
    final.positions = structure.positions + shift
    return final


def _run_chained_stage(previous_parsed, chain_stages):
    from unittest.mock import patch

    constructed = bulk("Ni", cubic=True)
    constructed.set_initial_magnetic_moments([0.6] * len(constructed))
    given = []

    def job_function(project_path, job_name, structure, cores):
        given.append(structure)
        return "finished"

    with patch("pyiron_base.Project", lambda path: SimpleNamespace(path=path, load=lambda name: {"energy": -2.0})):
        result = pb._run_stage(job_function, "/proj", "job_s2", constructed, 1, {},
                               previous_result=("finished", previous_parsed, None),
                               parse_job=lambda job: {"energy": job["energy"], "initial_structure": given[0],
                                                      "final_structure": given[0]},
                               chain_stages=chain_stages)
    return constructed, given[0], result


def test_a_chained_stage_starts_from_the_structure_the_stage_before_relaxed():
    constructed = bulk("Ni", cubic=True)
    earlier = {"energy": -1.0, "final_structure": _relaxed(constructed, 0.05), "stage_energies": [-1.0]}

    constructed, started_from, (status, parsed, _) = _run_chained_stage(earlier, chain_stages=True)

    np.testing.assert_allclose(started_from.positions, earlier["final_structure"].positions)
    np.testing.assert_allclose(started_from.cell, earlier["final_structure"].cell)
    np.testing.assert_allclose(started_from.get_initial_magnetic_moments(), [0.6] * len(constructed),
                               err_msg="what the constructed structure carries (e.g. magnetic moments) is kept")
    assert parsed["initial_structure"] is constructed, "the result keeps the constructed structure as its start"
    assert status == "finished" and parsed["stage_energies"] == [-1.0, -2.0]


def test_without_chaining_every_stage_starts_from_the_constructed_structure():
    constructed = bulk("Ni", cubic=True)
    earlier = {"energy": -1.0, "final_structure": _relaxed(constructed, 0.05), "stage_energies": [-1.0]}

    constructed, started_from, (_, parsed, _) = _run_chained_stage(earlier, chain_stages=False)

    assert started_from is constructed
    assert parsed["stage_energies"] == [-1.0, -2.0], "each stage's energy is kept either way"


@pytest.mark.parametrize("previous, message", [
    ({"energy": -1.0}, "no final_structure"),
    ({"energy": -1.0, "final_structure": bulk("Cu", cubic=True)}, "same order"),
])
def test_a_stage_that_cannot_be_continued_from_says_why(previous, message):
    with pytest.raises(ValueError, match=message):
        pb.continue_from(bulk("Ni", cubic=True), previous)


def test_with_chain_stages_false_no_stage_is_told_to_continue():
    for stages in ([Stage(_stage_one), Stage(_stage_two)], [Stage(_stage_one, resource_dict={"cores": 1}), Stage(_stage_two, resource_dict={"cores": 2})]):
        runner = _runner(stages, chain_stages=False)
        runner.executor = _RecordingExecutor()
        runner._submit_job([frozenset({0})], 1)
        assert not any(step[3] for _, args, _ in runner.executor.calls for step in args[0])


def test_every_stage_needs_its_own_parser():
    with pytest.raises(ValueError, match="stage 2 has no parse_job"):
        pb.PyironRunner(project=_FakeJobs(), namer=_FakeNamer(),
                        stages=[Stage(_stage_one, parse_job=_parse_job), Stage(_stage_two)])


def test_each_stages_energy_becomes_a_column_and_comes_back_from_a_row():
    runner = _runner([Stage(_stage_one), Stage(_stage_two)])
    info = {"energy": -5.0, "initial_structure": "in", "final_structure": "out", "stage_energies": [-1.0, -5.0]}
    row = runner.result_row(frozenset({0}), 1, info, ["s0"])
    assert (row["Energy_s1"], row["Energy_s2"]) == (-1.0, -5.0)
    assert runner.info_from_row(row)["stage_energies"] == [-1.0, -5.0]
    assert "Energy_s1" not in _runner(Stage(_stage_one)).result_row(frozenset({0}), 1, info, ["s0"]), \
        "a single stage adds no columns"
    old = runner.result_row(frozenset({0}), 1, {k: v for k, v in info.items() if k != "stage_energies"}, ["s0"])
    assert (old["Energy_s1"], old["Energy_s2"]) == (None, None), "unknown (e.g. an older cached result)"


def test_a_call_with_several_stages_runs_them_in_order_for_each_candidate_and_hands_on_the_structure(tmp_path):
    from unittest.mock import patch

    ran, deleted = [], []
    constructed = bulk("Ni", cubic=True)

    def stage(project_path, job_name, structure, cores):
        ran.append((job_name, structure.positions[0, 0]))
        if job_name == "b_s1":
            raise ValueError("lost atoms")
        return "finished"

    class _Project:
        def __init__(self, path):
            pass

        def load(self, name):  # stage 1 moves every atom by 0.1 A
            return {"energy": -1.0 if name.endswith("s1") else -2.0, "shift": 0.1 if name.endswith("s1") else 0.0}

        def remove_job(self, name):
            deleted.append(name)

    def parse(job):
        final = constructed.copy()
        final.positions = constructed.positions + job["shift"]
        return {"energy": job["energy"], "initial_structure": constructed, "final_structure": final}

    progress = str(tmp_path / "job.progress")
    with patch("pyiron_base.Project", _Project):
        outcomes = pb._run_stage_batch(
            [(stage, {}, parse, False), (stage, {}, parse, True)], "/proj",
            [(["a_s1", "a_s2"], constructed, ["a_s1", "a_s2"]), (["b_s1", "b_s2"], constructed, ["b_s1", "b_s2"])],
            1, progress_file=progress)

    assert ran == [("a_s1", 0.0), ("a_s2", 0.1), ("b_s1", 0.0)], \
        "a's second stage starts where its first ended; b stops at its failure"
    assert outcomes[0][0] == "ok" and outcomes[0][1][1]["stage_energies"] == [-1.0, -2.0]
    assert len(outcomes[0][2]) == 2, "each stage's time is kept"
    assert outcomes[1][0] == "error" and isinstance(outcomes[1][1], ValueError) and len(outcomes[1][2]) == 1
    assert deleted == ["a_s1", "a_s2"], "jobs are deleted once, after the last stage"
    records, _ = pb.read_progress_records(progress)
    assert [r[:2] for r in records] == [("start", 0), ("done", 0), ("start", 1), ("done", 1)], \
        "one start and one done per candidate, whatever the number of stages"


def test_stages_in_one_call_are_timed_together_when_sizing_the_jobs():
    runner = _runner([Stage(_stage_one), Stage(_stage_two)], job_minutes=10,
                     resource_dict={"cores": 1, "run_time_max": 24 * 3600})
    runner._stage_seconds[0].extend([120.0] * 5)
    runner._stage_seconds[1].extend([120.0] * 5)
    assert runner._timed_job_size() == 2, "10 min of work at 2 + 2 min per candidate in the one call"
    separate = _runner([Stage(_stage_one, resource_dict={"cores": 1}), Stage(_stage_two, resource_dict={"cores": 2})],
                       job_minutes=10, resource_dict={"cores": 1, "run_time_max": 24 * 3600})
    separate._stage_seconds[0].extend([120.0] * 5)
    separate._stage_seconds[1].extend([120.0] * 5)
    assert separate._timed_job_size() == 5, "a call per stage: 10 min of work at 2 min per candidate"


def test_a_round_with_stages_in_one_call_finishes():
    candidates = [frozenset({i}) for i in range(3)]
    runner = _runner([Stage(_stage_one), Stage(_stage_two)], candidates_per_job=2)
    runner.executor = _JobExecutor(lambda name, attempt: ("ok", ("finished", {"energy": -1.0}), [1.0, 2.0]))
    status, _ = runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=0.01)
    assert status == {"job_1_0": "finished", "job_1_1": "finished", "job_1_2": "finished"}
    assert runner.executor.keys[0].startswith("job_1_0_s2_and1_") and len(runner.executor.keys) == 2, \
        "one call per queue job"


# -- the Slurm queue's job limit ------------------------------------------------------------------------------

SBATCH_REFUSAL = ("sbatch: error: QOSMaxSubmitJobPerUserLimit\n"
                  "sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, "
                  "user's size and/or time limits)\n")


def _refused():
    """What executorlib hands back for a call sbatch refused: the CalledProcessError of the submission."""
    import subprocess

    return subprocess.CalledProcessError(1, ["sbatch", "run_queue.sh"], output=SBATCH_REFUSAL)


class _FakeQueue:
    """Stands in for SlurmQueue: a job limit, and the user's jobs in the queue as squeue would count them."""

    def __init__(self, limit, counts=(0,), source="QOS normal"):
        self.limit, self.source, self.counts, self.asked = limit, source, list(counts), 0

    def jobs_in_queue(self):
        self.asked += 1
        return self.counts[min(self.asked, len(self.counts)) - 1]


class _RefusingExecutor(_JobExecutor):
    """A _JobExecutor whose first `n_refused` calls are refused by sbatch; the submission times are recorded."""

    def __init__(self, n_refused):
        super().__init__()
        self.n_refused, self.times = n_refused, []

    def submit(self, fn, *args, resource_dict=None, progress_file=None, **kwargs):
        import time

        self.times.append(time.monotonic())
        if len(self.times) > self.n_refused:
            return super().submit(fn, *args, resource_dict=resource_dict, **kwargs)
        self.keys.append(resource_dict["cache_key"])
        future = Future()
        future.set_exception(_refused())
        return future


def test_a_job_refused_for_the_job_limit_is_submitted_again_after_a_pause_without_counting_as_a_restart(monkeypatch):
    monkeypatch.setattr(pb, "REFUSAL_FIRST_WAIT", 0.2)
    candidates = [frozenset({0}), frozenset({1})]
    messages = []
    runner = _runner(Stage(_stage_one), candidates_per_job=2, log=messages.append)
    runner.executor = _RefusingExecutor(n_refused=2)
    status, _ = runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=5,
                                            max_restarts=0)

    assert status == {"job_1_0": "finished", "job_1_1": "finished"}, "no restart was used up"
    times = runner.executor.times
    assert len(times) == 3 and times[1] - times[0] >= 0.2 and times[2] - times[1] >= 0.4, "waits 0.2 s, then 0.4 s"
    assert sum("Slurm refused a queue job because of a job limit (QOSMaxSubmitJobPerUserLimit): its 2 "
               "candidate(s) go back in line" in m for m in messages) == 2
    assert not any("aborted" in m or "restarting" in m for m in messages)
    assert runner._refusal_wait == 0.2, "a job got through: the next refusal waits the first pause again"


def test_slurm_refusing_every_job_for_a_long_time_stops_the_run_with_what_to_do(monkeypatch):
    monkeypatch.setattr(pb, "REFUSAL_FIRST_WAIT", 0.01)
    monkeypatch.setattr(pb, "REFUSAL_GIVE_UP_SECONDS", 0.05)
    runner = _runner(Stage(_stage_one), candidates_per_job=1, log=lambda m: None)
    runner.slurm_queue = _FakeQueue(limit=None)
    runner.executor = _RefusingExecutor(n_refused=1000)
    candidates = [frozenset({0})]
    with pytest.raises(RuntimeError, match=r"refused every job for .*QOSMaxSubmitJobPerUserLimit.*resume"):
        runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=5)


def test_a_job_whose_later_call_was_refused_waits_for_its_earlier_call_before_it_is_queued_again(monkeypatch):
    monkeypatch.setattr(pb, "REFUSAL_FIRST_WAIT", 60)
    first_call = Future()

    class _Executor:
        def __init__(self):
            self.n = 0

        def submit(self, fn, *args, **kwargs):
            self.n += 1
            if self.n == 1:
                return first_call  # queued in Slurm, not done yet
            refused = Future()
            refused.set_exception(_refused())
            return refused

    candidate = frozenset({0})
    runner = _runner([Stage(_stage_one), Stage(_stage_two, resource_dict={"cores": 4})], log=lambda m: None)
    runner.executor = _Executor()
    runner.submit([candidate], 1)
    runner._collect_job_results(poll_interval=60)
    assert runner._backlog == [] and len(runner._refused) == 1, "not queued while its first call may still run"

    first_call.set_result([("ok", ("finished", None), [1.0])])
    runner._collect_job_results(poll_interval=60)
    assert runner._backlog == [candidate] and runner._refused == []
    assert not runner._children[candidate].done(), "no error: it does not count as failed"
    runner._fill_jobs(1)
    assert runner.executor.n == 2, "nothing is submitted while waiting after the refusal"


def test_jobs_are_submitted_only_while_the_queue_limit_leaves_room_with_every_job_of_the_user_counted():
    candidates = [frozenset({i}) for i in range(10)]
    messages = []
    runner = _runner(Stage(_stage_one), candidates_per_job=1, max_cores=100, log=messages.append)
    runner.slurm_queue = _FakeQueue(limit=5, counts=[3])  # 3 jobs of other work already in the queue
    runner.executor = _RecordingExecutor()
    runner.submit(candidates, 1)

    assert len(runner.executor.calls) == 2
    assert runner.slurm_queue.asked == 1, "counted once, the jobs submitted since are added"
    assert any("the Slurm queue holds 5 of your jobs, its limit is 5: waiting for room" in m for m in messages)


def test_the_queue_is_counted_again_after_a_while_and_its_free_room_filled():
    candidates = [frozenset({i}) for i in range(10)]
    runner = _runner(Stage(_stage_one), candidates_per_job=1, log=lambda m: None)
    runner.slurm_queue = _FakeQueue(limit=4, counts=[4, 4, 1])  # the 4 jobs are other work
    runner.executor = _RecordingExecutor()
    runner.submit(candidates, 1)
    runner._fill_jobs(1)
    assert len(runner.executor.calls) == 0 and runner.slurm_queue.asked == 1, "not counted again so soon"
    for expected in (0, 3):
        runner._queue_counted_at -= pb.QUEUE_COUNT_SECONDS  # the count is old: taken again
        runner._fill_jobs(1)
        assert len(runner.executor.calls) == expected
    assert runner.slurm_queue.asked == 3, "3 of the other jobs left the queue: 3 places filled, no count per job"


def test_without_squeue_only_max_cores_limits_the_jobs_and_the_log_says_so_once():
    candidates = [frozenset({i}) for i in range(6)]
    messages = []
    runner = _runner(Stage(_stage_one), candidates_per_job=1, log=messages.append)
    runner.slurm_queue = _FakeQueue(limit=2, counts=[None])
    runner.executor = _RecordingExecutor()
    runner.submit(candidates, 1)
    assert len(runner.executor.calls) == 6
    assert sum("squeue could not be run" in m for m in messages) == 1


def test_the_queue_limit_is_read_for_the_runs_partitions_and_logged():
    seen, messages = {}, []

    def make_queue(partitions):
        seen["partitions"] = partitions
        return _FakeQueue(limit=100)

    runner = _runner(Stage(_stage_one, resource_dict={"partition": "big", "cores": 1}), max_cores=150,
                     resource_dict={"cores": 1, "partition": "cpu"}, log=messages.append)
    runner._read_queue_limit(make_queue)
    assert seen["partitions"] == ["cpu", "big"]
    assert any("Slurm job limit: 100 jobs per user in the queue (QOS normal)" in m
               and "fewer than the 150 queue jobs max_cores would" in m for m in messages)

    messages.clear()
    runner._read_queue_limit(lambda partitions: _FakeQueue(limit=None, source="none is set"))
    assert any("Slurm job limit per user: none is set; only max_cores limits" in m for m in messages)
