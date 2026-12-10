"""Exercises LammpsRunner's job-reuse/restart/extraction logic against a real
pyiron_base Project, with lammps_file_interface_function mocked out so no
actual LAMMPS executable is required. Submission/concurrency (executorlib)
isn't exercised here -- these tests call autodpd.odyssey.lammps_runner's internals
directly."""

import os
import uuid
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from ase.build import bulk

import autodpd.odyssey.lammps_runner as lb


def _fake_lammps_run(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal"):
    return (
        "shell output",
        {
            "generic": {
                "positions": np.array([structure.get_positions()]),
                "cells": np.array([structure.cell[:]]),
                "energy_tot": np.array([-123.456]),
            }
        },
        False,
    )


def _fake_lammps_crash(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal"):
    raise RuntimeError("simulated LAMMPS crash")


@pytest.fixture
def project_path(tmp_path):
    """A project folder of its own for every test. pyiron records each job in its database, which
    can be one file shared by all your projects (e.g. ~/pyiron.db), and that file outlives the
    temporary folder. A name that repeats between runs (pytest numbers its temp folders again
    after a cleanup) would find an old entry whose files are gone, so the name is unique and the
    project, including its database entries, is removed afterwards."""
    from pyiron_base import Project

    path = str(tmp_path / f"pyiron_project_{uuid.uuid4().hex[:8]}")
    yield path
    try:
        Project(path).remove(enable=True, enforce=True)
    except Exception:  # cleanup must never turn a passing test into a failing one
        pass


def test_fresh_job_runs_and_finishes(project_path):
    structure = bulk("Ni", cubic=True)
    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", _fake_lammps_run):
        status = lb.run_lammps_job(project_path, "candidate_a", structure, cores=1, potential="fake-potential")
    assert status == "finished"


def test_rerunning_a_finished_job_does_not_recompute(project_path):
    structure = bulk("Ni", cubic=True)
    calls = []

    # Mirrors _fake_lammps_run's exact named-parameter signature -- pyiron's
    # wrap_python_function binds inputs by inspecting this signature, so a
    # generic (*args, **kwargs) wrapper here would collapse every argument
    # into one literal "kwargs" entry instead of the real named parameters.
    def counting_fake(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal"):
        calls.append(1)
        return _fake_lammps_run(working_directory, structure, potential, calc_mode, calc_kwargs, units)

    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", counting_fake):
        lb.run_lammps_job(project_path, "candidate_a", structure, cores=1, potential="fake-potential")
        status = lb.run_lammps_job(project_path, "candidate_a", structure, cores=1, potential="fake-potential")

    assert status == "finished"
    assert len(calls) == 1, "a job already finished under this name should not be recomputed"


def test_crashed_job_is_marked_aborted_not_raised(project_path):
    structure = bulk("Ni", cubic=True)
    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", _fake_lammps_crash):
        status = lb.run_lammps_job(project_path, "candidate_b", structure, cores=1, potential="fake-potential")
    assert status == "aborted"


def test_restarting_an_aborted_job_actually_reruns_it(project_path):
    structure = bulk("Ni", cubic=True)
    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", _fake_lammps_crash):
        lb.run_lammps_job(project_path, "candidate_b", structure, cores=1, potential="fake-potential")

    calls = []

    def counting_fake(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal"):
        calls.append(1)
        return _fake_lammps_run(working_directory, structure, potential, calc_mode, calc_kwargs, units)

    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", counting_fake):
        status = lb.run_lammps_job(project_path, "candidate_b", structure, cores=1, potential="fake-potential")

    assert status == "finished"
    assert len(calls) == 1, "restarting an aborted job must genuinely re-execute, not silently reuse it"


def test_minimization_options_reach_the_lammps_function(project_path):
    structure = bulk("Ni", cubic=True)
    captured = {}

    def capturing_fake(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal"):
        captured["calc_kwargs"] = calc_kwargs
        return _fake_lammps_run(working_directory, structure, potential, calc_mode, calc_kwargs, units)

    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", capturing_fake):
        lb.run_lammps_job(
            project_path, "candidate_c", structure, cores=1, potential="fake-potential",
            minimization_options={"pressure": [0, 0, 0]},
        )

    assert captured["calc_kwargs"] == {"pressure": [0, 0, 0]}


def test_default_run_never_hands_lammps_an_empty_list_as_calc_kwargs(project_path):
    # pyiron turns an empty dict input into an empty list, and lammpsparser then fails on
    # calc_kwargs.get(...). With no minimization options the argument must simply be absent.
    structure = bulk("Ni", cubic=True)
    captured = []

    def capturing_fake(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal"):
        captured.append(calc_kwargs)
        return _fake_lammps_run(working_directory, structure, potential, calc_mode, calc_kwargs, units)

    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", capturing_fake):
        lb.run_lammps_job(project_path, "candidate_d1", structure, cores=1, potential="fake-potential")
        lb.run_lammps_job(project_path, "candidate_d2", structure, cores=1, potential="fake-potential",
                          minimization_options={})
        lb.run_lammps_job(project_path, "candidate_d3", structure, cores=1, potential="fake-potential",
                          minimization_options={"pressure": 0.0})

    assert captured[0] is None and captured[1] is None
    assert captured[2] == {"pressure": 0.0} and hasattr(captured[2], "get")


def test_lmp_command_reaches_the_lammps_function_only_when_given(project_path):
    structure = bulk("Ni", cubic=True)
    captured = []

    def capturing_fake(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal",
                       lmp_command=None):
        captured.append(lmp_command)
        return _fake_lammps_run(working_directory, structure, potential, calc_mode, calc_kwargs, units)

    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", capturing_fake):
        lb.run_lammps_job(project_path, "candidate_l1", structure, cores=1, potential="fake-potential",
                           lmp_command="/path/to/lmp -in lmp.in")
        lb.run_lammps_job(project_path, "candidate_l2", structure, cores=1, potential="fake-potential")

    assert captured == ["/path/to/lmp -in lmp.in", None]


def test_extra_lammps_commands_become_one_non_replacing_input_control_entry():
    entry = lb._as_input_control_file(["compute a all pe/atom", " compute b all stress/atom NULL "])
    assert list(entry) == ["#"], "must not use a real command word, or it replaces an existing line"
    assert entry["#"].splitlines()[1:] == ["compute a all pe/atom", "compute b all stress/atom NULL"]


def test_bad_extra_lammps_commands_are_rejected():
    for bad in ([""], ["compute a all pe/atom", 3]):
        with pytest.raises(ValueError):
            lb._as_input_control_file(bad)


def test_extra_lammps_commands_reach_the_lammps_function_only_when_given(project_path):
    structure = bulk("Ni", cubic=True)
    captured = []

    def capturing_fake(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal",
                       input_control_file=None):
        captured.append(input_control_file)
        return _fake_lammps_run(working_directory, structure, potential, calc_mode, calc_kwargs, units)

    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", capturing_fake):
        lb.run_lammps_job(project_path, "candidate_x1", structure, cores=1, potential="fake-potential",
                           extra_lammps_commands=["compute a all pe/atom"])
        lb.run_lammps_job(project_path, "candidate_x2", structure, cores=1, potential="fake-potential")

    assert captured[0] == lb._as_input_control_file(["compute a all pe/atom"])
    assert captured[1] is None


def test_lammps_runner_hands_its_settings_to_the_worker_function():
    runner = lb.LammpsRunner(
        project=None, potential="pot", namer=None, minimization_options={"pressure": 0.0},
        lmp_command="/x/lmp -in lmp.in", extra_lammps_commands=["compute a all pe/atom"],
    )
    (stage,) = runner.stages
    assert stage.job_function is lb.run_lammps_job
    assert stage.job_kwargs == {
        "potential": "pot", "minimization_options": {"pressure": 0.0}, "lmp_command": "/x/lmp -in lmp.in",
        "extra_lammps_commands": ["compute a all pe/atom"],
    }
    assert runner.parse_job is lb.parse_lammps_job


def test_parse_job_rebuilds_the_final_structure_and_reports_final_frame_values():
    structure = bulk("Ni", cubic=True)
    n = len(structure)
    moved = structure.get_positions() + 0.1
    parsed = {"generic": {
        "positions": np.array([structure.get_positions(), moved]),
        "cells": np.array([structure.cell[:], structure.cell[:]]),
        "energy_tot": np.array([-1.0, -2.0]),
        "forces": np.array([np.ones((n, 3)), np.full((n, 3), 0.5)]),
    }}

    class _Job:
        output = {"result": ("shell", parsed, False)}
        input = {"structure": structure}

    info = lb.parse_lammps_job(_Job())

    assert info["energy"] == -2.0 and info["n_ionic_steps"] == 2
    assert np.allclose(info["final_structure"].get_positions(), moved)
    assert info["initial_structure"] is structure
    assert (info["forces"] == 0.5).all()
    assert info["pressures"] is None, "a quantity the parser didn't report comes back as None"


def test_lammps_runner_rejects_bad_extra_commands_at_construction():
    with pytest.raises(ValueError):
        lb.LammpsRunner(project=None, potential="pot", namer=None, extra_lammps_commands=[""])


def test_extract_round_results_reconstructs_final_structure(project_path):
    from pyiron_base import Project

    structure = bulk("Ni", cubic=True)
    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", _fake_lammps_run):
        lb.run_lammps_job(project_path, "candidate_a", structure, cores=1, potential="fake-potential")

    pr = Project(project_path)
    runner = lb.LammpsRunner(project=pr, potential="fake-potential", namer=None)

    candidate = frozenset({0})
    df = runner.extract_round_results(
        candidates=[candidate],
        n_solute=1,
        status_by_name={"candidate_a": "finished"},
        job_name_map={candidate: "candidate_a"},
        sites=["0-0-0"],
    )

    assert len(df) == 1
    row = df.iloc[0]
    assert row["Energy"] == -123.456
    assert row["Site_labels"] == "0-0-0"
    assert row["Site_indices"] == (0,)
    assert (row["Final_structure"].positions == row["Initial_structure"].positions).all()
    assert row["Final_structure"].get_chemical_symbols() == row["Initial_structure"].get_chemical_symbols()


def _fake_lammps_run_with_forces(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal"):
    shell, parsed, crashed = _fake_lammps_run(working_directory, structure, potential, calc_mode, calc_kwargs, units)
    n = len(structure)
    parsed["generic"]["forces"] = np.array([np.ones((n, 3)), np.full((n, 3), 0.5)])
    parsed["generic"]["pressures"] = np.array([np.eye(3), 2 * np.eye(3)])
    parsed["generic"]["energy_tot"] = np.array([-1.0, -123.456])
    return shell, parsed, crashed


def _run_and_extract(project_path, keep_jobs, fake=_fake_lammps_run_with_forces):
    from pyiron_base import Project

    structure = bulk("Ni", cubic=True)
    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", fake):
        lb.run_lammps_job(project_path, "candidate_a", structure, cores=1, potential="fake-potential")
    pr = Project(project_path)
    runner = lb.LammpsRunner(project=pr, potential="fake-potential", namer=None, keep_jobs=keep_jobs)
    candidate = frozenset({0})
    args = dict(candidates=[candidate], status_by_name={"candidate_a": "finished"},
                job_name_map={candidate: "candidate_a"})
    df = runner.extract_round_results(n_solute=1, sites=["0-0-0"], **args)
    return pr, runner, df, args


def test_extract_round_results_records_final_forces_pressure_and_steps(project_path):
    _, _, df, _ = _run_and_extract(project_path, keep_jobs=True)
    row = df.iloc[0]
    assert (row["Forces"] == 0.5).all() and row["Forces"].shape == (4, 3)
    assert (row["Pressure_tensor"] == 2 * np.eye(3)).all()
    assert row["n_ionic_steps"] == 2
    assert row["Job_name"] == "candidate_a"


def test_a_real_job_is_parsed_on_the_worker_and_the_result_survives_the_trip_back(project_path):
    import cloudpickle  # what executorlib uses to ship results from the worker

    import autodpd.odyssey.pyiron_runner as pb

    structure = bulk("Ni", cubic=True)
    with patch("lammpsparser.compatibility.file.lammps_file_interface_function",
               _fake_lammps_run_with_forces):
        status, parsed, problem = pb._run_stage(
            lb.run_lammps_job, project_path, "candidate_w", structure, 1, {"potential": "fake-potential"},
            parse_job=lb.parse_lammps_job)

    assert status == "finished" and problem is None
    returned = cloudpickle.loads(cloudpickle.dumps((status, parsed)))[1]
    assert returned["energy"] == -123.456 and returned["n_ionic_steps"] == 2
    assert (returned["forces"] == 0.5).all() and returned["final_structure"] == parsed["final_structure"]


def test_a_real_job_is_parsed_then_deleted_by_the_worker_and_the_result_is_complete(project_path):
    import cloudpickle
    from pyiron_base import Project

    import autodpd.odyssey.pyiron_runner as pb

    structure = bulk("Ni", cubic=True)
    with patch("lammpsparser.compatibility.file.lammps_file_interface_function",
               _fake_lammps_run_with_forces):
        status, parsed, problem = pb._run_stage(
            lb.run_lammps_job, project_path, "candidate_d", structure, 1, {"potential": "fake-potential"},
            parse_job=lb.parse_lammps_job, delete_job_names=["candidate_d"])

    assert (status, problem) == ("finished", None)
    assert "candidate_d" not in Project(project_path).list_nodes(), "the worker deleted the job"
    returned = cloudpickle.loads(cloudpickle.dumps(parsed))  # what reaches the notebook
    assert returned["energy"] == -123.456 and returned["n_ionic_steps"] == 2
    assert (returned["forces"] == 0.5).all() and returned["final_structure"] == parsed["final_structure"]


def test_missing_forces_and_pressures_are_recorded_as_none(project_path):
    _, _, df, _ = _run_and_extract(project_path, keep_jobs=True, fake=_fake_lammps_run)
    assert df.iloc[0]["Forces"] is None and df.iloc[0]["Pressure_tensor"] is None


def test_cleanup_round_keeps_jobs_by_default(project_path):
    pr, runner, _, args = _run_and_extract(project_path, keep_jobs=True)
    runner.cleanup_round(**args)
    assert "candidate_a" in pr.list_nodes()


def test_cleanup_round_removes_finished_jobs_when_keep_jobs_is_false(project_path):
    pr, runner, df, args = _run_and_extract(project_path, keep_jobs=False)
    runner.cleanup_round(**args)
    assert "candidate_a" not in pr.list_nodes()
    assert df.iloc[0]["Energy"] == -123.456  # results were extracted before deletion


def test_cleanup_round_never_removes_aborted_jobs(project_path):
    pr, runner, _, args = _run_and_extract(project_path, keep_jobs=False)
    args["status_by_name"] = {"candidate_a": "aborted"}
    runner.cleanup_round(**args)
    assert "candidate_a" in pr.list_nodes()


# Node-local mode with keep_jobs=False: the worker records its job in a database of its own on the node, so the
# shared pyiron database is not written to (with many workers, SQLite locks it: "database is locked").

def _node_local_paths(tmp_path):
    return (str(tmp_path / "node" / "autodpd_user" / f"project_{uuid.uuid4().hex[:8]}") + "/",
            str(tmp_path / "home" / f"project_{uuid.uuid4().hex[:8]}") + "/")


def _node_local_task(tmp_path, job_name, fake=_fake_lammps_run_with_forces, paths=None, stage=lb.run_lammps_job):
    import autodpd.odyssey.pyiron_runner as pb

    local, final = paths or _node_local_paths(tmp_path)
    with patch("lammpsparser.compatibility.file.lammps_file_interface_function", fake):
        result = pb._run_stage(stage, local, job_name, bulk("Ni", cubic=True), 1,
                               {"potential": "fake-potential"}, parse_job=lb.parse_lammps_job,
                               delete_job_names=[job_name], final_project_path=final)
    return result, local, final


def _jobs_in_the_shared_database(project_path):
    from pyiron_base import Project, state

    assert state.database.database is not None and not state.database.using_local_database, \
        "pyiron is connected to its configured database again"
    return list(Project(project_path).job_table(recursive=False)["job"]) if Project(project_path).job_table(
        recursive=False).shape[0] else []


def test_a_node_local_job_is_never_written_to_the_shared_database(tmp_path):
    from pyiron_base import state

    shared = state.database.sql_connection_string
    in_use = []

    def recording_stage(*args, **kwargs):  # which database the job is recorded in while it runs
        in_use.append(str(state.database.database.conn.engine.url))
        return lb.run_lammps_job(*args, **kwargs)

    (status, parsed, problem), local, final = _node_local_task(tmp_path, "candidate_p", stage=recording_stage)
    used, = in_use
    assert used != shared and used.endswith(".db") and "databases" in used, used
    assert (status, problem) == ("finished", None) and parsed["energy"] == -123.456
    assert _jobs_in_the_shared_database(local) == [] and _jobs_in_the_shared_database(final) == []
    databases = os.path.join(os.path.dirname(local.rstrip("/")), "databases")
    assert os.listdir(databases) == [], "the task's own database is deleted with it"
    assert not os.path.exists(os.path.join(local, "candidate_p.h5")), "the job is deleted on the node"


def test_tasks_one_after_another_in_one_process_each_get_a_database_of_their_own(tmp_path):
    for name in ("candidate_q", "candidate_r"):
        (status, parsed, _), local, _ = _node_local_task(tmp_path, name)
        assert status == "finished" and parsed["energy"] == -123.456
        assert _jobs_in_the_shared_database(local) == []


def test_files_left_on_the_node_by_a_killed_attempt_are_cleared_and_the_job_calculated_again(tmp_path):
    local, final = _node_local_paths(tmp_path)
    os.makedirs(os.path.join(local, "candidate_s_hdf5", "candidate_s"))  # what a killed attempt leaves behind:
    open(os.path.join(local, "candidate_s.h5"), "w").write("not an HDF5 file")  # files, but no database entry
    (status, parsed, _), _, _ = _node_local_task(tmp_path, "candidate_s", paths=(local, final))
    assert status == "finished" and parsed["energy"] == -123.456
    assert not os.path.exists(os.path.join(local, "candidate_s.h5"))


def test_a_failed_reconnection_after_a_finished_node_local_task_keeps_its_result(tmp_path, capsys):
    from pyiron_base import state

    real_update = state.database.update
    with patch.object(type(state.database), "update", side_effect=RuntimeError("database is locked")):
        (status, parsed, _), _, _ = _node_local_task(tmp_path, "candidate_t")
    real_update()
    assert status == "finished" and parsed["energy"] == -123.456
    assert "could not reconnect to pyiron's database after candidate_t" in capsys.readouterr().out


# ---- LammpsStage ---------------------------------------------------------------------------------------------

def test_without_stages_the_runner_has_the_one_stage_it_always_had():
    """Same job settings as before stages existed, so the result cache finds the results stored for them."""
    runner = lb.LammpsRunner(project=None, potential="pot", namer=None)
    (stage,) = runner.stages
    assert stage.job_kwargs == {"potential": "pot", "minimization_options": None, "lmp_command": None,
                                "extra_lammps_commands": None}
    assert stage.resource_dict is None and stage.parse_job is lb.parse_lammps_job


def test_lammps_stages_take_the_runners_settings_for_what_they_leave_out():
    runner = lb.LammpsRunner(
        project=None, potential="pot", namer=None, minimization_options={"ionic_force_tolerance": 1e-3},
        lmp_command="lmp -in lmp.in",
        stages=[lb.LammpsStage(minimization_options={"style": "fire"}),
                lb.LammpsStage(minimization_options={"style": "cg", "ionic_force_tolerance": 1e-5},
                               potential="other", resource_dict={"cores": 4})])
    first, second = runner.stages
    assert first.job_kwargs == {"potential": "pot", "lmp_command": "lmp -in lmp.in", "extra_lammps_commands": None,
                                "minimization_options": {"ionic_force_tolerance": 1e-3, "style": "fire"}}
    assert second.job_kwargs["potential"] == "other"
    assert second.job_kwargs["minimization_options"] == {"ionic_force_tolerance": 1e-5, "style": "cg"}, \
        "the stage's own options win"
    assert second.resource_dict == {"cores": 4} and runner.chain_stages
    assert [s.parse_job for s in runner.stages] == [lb.parse_lammps_job] * 2


def test_a_lammps_stage_without_any_potential_is_refused():
    with pytest.raises(ValueError, match="no potential"):
        lb.LammpsStage().to_stage()


def test_a_lammps_stage_given_as_plain_data_is_read_and_anything_else_refused():
    potential = {"Name": ["P"], "Species": [["Ni"]]}
    stage = lb.lammps_stage_from({"potential": potential, "minimization_options": {"style": "fire"}})
    assert stage == lb.LammpsStage(potential=potential, minimization_options={"style": "fire"})
    assert stage.to_stage().job_kwargs["potential"].equals(pd.DataFrame(potential))
    with pytest.raises(TypeError, match="LammpsStage"):
        lb.lammps_stage_from("fire")
