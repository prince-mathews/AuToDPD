"""The VASP stage (`run_vasp_job`), its reader and `VaspRunner`, against a real pyiron_base Project. vaspparser's
`vasp_file_interface_function` is replaced by a fake that does what the test plans for each attempt (converge, run
out of steps, crash after some steps, crash at once) and writes a CONTCAR in VASP's species order; its convergence
check and its parser for a dead attempt's folder are replaced to read what the fake left. Restart structures,
CONTCAR reading and the atom order go through vaspparser's real functions."""

import os
import pickle
import uuid
from unittest.mock import patch

import numpy as np
import pytest
from ase.build import bulk

import autodpd.odyssey.vasp_runner as vb

pytest.importorskip("vaspparser.compatibility.file")

PLAN = []    # what each next attempt does: dicts, see _fake_vasp
CALLS = []   # what each attempt was given


def _parsed(structure, steps, magmoms=None, converged=True):
    n = len(structure)
    return {
        "generic": {
            "energy_tot": np.array([-10.0 - k for k in range(steps)]),
            "positions": np.array([structure.positions + 0.01 * (k + 1) for k in range(steps)]),
            "cells": np.array([structure.cell[:] for _ in range(steps)]),
            "forces": np.full((steps, n, 3), 0.1),
            "dft": {"final_magmoms": [] if magmoms is None else magmoms},
        },
        "converged": converged,
    }


def _fake_vasp(working_directory, structure, *, job_name="vasp_job", plane_wave_cutoff=None, calc_mode="static",
               calc_kwargs=None, incar_file=None, kpoints_kwargs=None, vasp_command=None, accept_crash=False):
    """One attempt. PLAN entry: {"do": "converge" | "not_converged" | "crash" | "raise", "steps": k,
    "magmoms": per-step moments, "contcar": shift of atom 0 for a CONTCAR (in VASP's order) or "empty"}."""
    from vaspparser.vasp.structure import write_poscar

    os.makedirs(working_directory, exist_ok=True)
    CALLS.append({"job_name": job_name, "structure": structure.copy(), "incar_file": incar_file,
                  "vasp_command": vasp_command, "accept_crash": accept_crash, "calc_kwargs": calc_kwargs})
    plan = PLAN.pop(0)
    if plan["do"] == "raise":
        raise RuntimeError("no POTCAR for Nb")
    parsed = _parsed(structure, plan.get("steps", 1), plan.get("magmoms"), converged=plan["do"] == "converge")
    contcar = plan.get("contcar")
    if contcar == "empty":
        open(os.path.join(working_directory, "CONTCAR"), "w").close()
    elif contcar is not None:
        moved = structure.copy()
        moved.positions[0] += contcar
        write_poscar(moved, os.path.join(working_directory, "CONTCAR"))
    if plan["do"] == "crash":
        if plan.get("steps", 1) > 0:  # what a dead VASP left in its folder
            with open(os.path.join(working_directory, "partial.pkl"), "wb") as f:
                pickle.dump(parsed, f)
        return "VASP died", None, True
    return "fake vasp", parsed, False


def _fake_parse_folder(working_directory, structure=None, sorted_indices=None):
    path = os.path.join(working_directory, "partial.pkl")
    if not os.path.exists(path):
        raise OSError("no OUTCAR or vasprun.xml")
    with open(path, "rb") as f:
        return pickle.load(f)


@pytest.fixture(autouse=True)
def _fake_vaspparser():
    PLAN.clear()
    CALLS.clear()
    with patch("vaspparser.compatibility.file.vasp_file_interface_function", _fake_vasp), \
            patch("vaspparser.compatibility.output.check_convergence", lambda wd, parsed, incar=None: parsed["converged"]), \
            patch("vaspparser.vasp.output.parse_vasp_output", _fake_parse_folder):
        yield


@pytest.fixture
def project(tmp_path):
    from pyiron_base import Project

    pr = Project(str(tmp_path / f"pyiron_project_{uuid.uuid4().hex[:8]}"))
    yield pr
    try:
        pr.remove(enable=True, enforce=True)
    except Exception:
        pass


def _structure(moments=None):
    """Ni with one Nb, which VASP writes first (species in alphabetical order), so the atom order matters."""
    structure = bulk("Ni", cubic=True)
    structure.symbols[2] = "Nb"
    structure.set_initial_magnetic_moments(moments)  # ase.build gives Ni moments; None means non-magnetic
    return structure


INPUT = {"plane_wave_cutoff": 520, "calc_mode": "minimize", "calc_kwargs": {"ionic_steps": 100},
         "kpoints_kwargs": {"mesh": [4, 4, 1]}}


def _run(project, plan, structure=None, vasp_input=None, name="cand", **kwargs):
    PLAN.extend(plan if isinstance(plan, list) else [plan])
    return vb.run_vasp_job(project.path, name, structure if structure is not None else _structure(), 8,
                           vasp_input or INPUT, "srun -n {cores} vasp_std", **kwargs)


# ---- one attempt -------------------------------------------------------------------------------------------

def test_a_new_candidate_runs_with_the_input_given_and_finishes(project):
    assert _run(project, {"do": "converge"}) == "finished"
    call = CALLS[0]
    assert call["job_name"] == "cand" and call["vasp_command"] == "srun -n 8 vasp_std" and call["accept_crash"]
    assert call["calc_kwargs"] == {"ionic_steps": 100}
    assert project.load("cand").input["plane_wave_cutoff"] == 520, "the input is stored with the job"


def test_an_empty_dict_in_the_input_is_left_out(project):
    _run(project, {"do": "converge"}, vasp_input={**INPUT, "calc_kwargs": {}})
    assert CALLS[0]["calc_kwargs"] is None, "vaspparser's own default, not pyiron's empty list"


@pytest.mark.parametrize("plan, status", [({"do": "not_converged"}, "not_converged"),
                                          ({"do": "crash"}, "aborted"),
                                          ({"do": "raise"}, "aborted")])
def test_an_attempt_that_did_not_converge_or_crashed_says_so(project, plan, status):
    assert _run(project, plan) == status


def test_a_finished_converged_candidate_is_reused_not_rerun(project):
    _run(project, {"do": "converge"})
    assert _run(project, []) == "finished" and len(CALLS) == 1


# ---- where a restart starts ----------------------------------------------------------------------------------

def test_without_moments_a_restart_starts_from_the_contcar_with_the_atoms_in_their_own_order(project):
    structure = _structure()
    _run(project, {"do": "crash", "steps": 2, "contcar": [0.3, 0.0, 0.0]}, structure)
    assert _run(project, {"do": "converge"}, structure) == "finished"

    started = CALLS[1]["structure"]
    assert CALLS[1]["job_name"] == "cand_r1"
    assert started.get_chemical_symbols() == structure.get_chemical_symbols()
    np.testing.assert_allclose(started.positions[0], structure.positions[0] + [0.3, 0, 0], atol=1e-8)
    np.testing.assert_allclose(started.positions[1:], structure.positions[1:], atol=1e-8)
    assert vb._read_note(project.load("cand").working_directory)["restart_from"] == "CONTCAR"


@pytest.mark.parametrize("contcar", [None, "empty"])
def test_without_a_usable_contcar_the_last_ionic_step_is_used(project, contcar):
    structure = _structure()
    _run(project, {"do": "crash", "steps": 3, "contcar": contcar}, structure)
    _run(project, {"do": "converge"}, structure)
    np.testing.assert_allclose(CALLS[1]["structure"].positions, structure.positions + 0.03, atol=1e-8)
    assert vb._read_note(project.load("cand").working_directory)["restart_from"] == "step2"


def test_with_nothing_to_go_on_the_constructed_structure_is_used(project):
    structure = _structure()
    _run(project, {"do": "crash", "steps": 0}, structure)
    _run(project, {"do": "converge"}, structure)
    np.testing.assert_allclose(CALLS[1]["structure"].positions, structure.positions)


def test_a_candidate_out_of_ionic_steps_is_continued_from_where_it_got_to(project):
    _run(project, {"do": "not_converged", "steps": 2, "contcar": [0.2, 0, 0]})
    assert _run(project, {"do": "converge"}) == "finished"
    assert vb._read_note(project.load("cand").working_directory) == {
        "next_job": "cand_r1", "restart_from": "CONTCAR", "steps_done": 2}


def test_with_moments_on_the_structure_the_last_step_with_moments_is_used_with_those_moments(project):
    structure = _structure([1.0, 0.6, 0.0, 0.6])
    moments = [[0.5, 0.5, 0.1, 0.5], [0.7, 0.6, 0.1, 0.6], None]  # the last step has none
    _run(project, {"do": "crash", "steps": 3, "magmoms": moments, "contcar": [0.3, 0, 0]}, structure)
    _run(project, {"do": "converge"}, structure)

    started = CALLS[1]["structure"]
    np.testing.assert_allclose(started.positions, structure.positions + 0.02, atol=1e-8)  # step 1, not the CONTCAR
    np.testing.assert_allclose(started.get_initial_magnetic_moments(), [0.7, 0.6, 0.1, 0.6])
    assert vb._read_note(project.load("cand").working_directory)["restart_from"] == "step1"


@pytest.mark.parametrize("incar", [{"MAGMOM": "4*1.0", "ISPIN": 2}, "MAGMOM = 4*1.0\nISPIN = 2",
                                   ["MAGMOM = 4*1.0", "ISPIN = 2"]])
def test_magmom_in_the_incar_counts_as_moments_and_is_left_out_when_a_steps_moments_are_used(project, incar):
    vasp_input = {**INPUT, "incar_file": incar}
    _run(project, {"do": "crash", "steps": 1, "magmoms": [[0.2, 0.3, 0.0, 0.3]]}, vasp_input=vasp_input)
    _run(project, {"do": "converge"}, vasp_input=vasp_input)

    assert not vb._has_magmom(CALLS[1]["incar_file"]), "the step's moments are the ones written"
    assert "ISPIN" in str(CALLS[1]["incar_file"]), "everything else in the INCAR is kept"
    np.testing.assert_allclose(CALLS[1]["structure"].get_initial_magnetic_moments(), [0.2, 0.3, 0.0, 0.3])


def test_ispin_alone_is_not_moments_so_the_contcar_is_used(project):
    vasp_input = {**INPUT, "incar_file": {"ISPIN": 2}}
    _run(project, {"do": "crash", "steps": 1, "contcar": [0.3, 0, 0]}, vasp_input=vasp_input)
    _run(project, {"do": "converge"}, vasp_input=vasp_input)
    assert vb._read_note(project.load("cand").working_directory)["restart_from"] == "CONTCAR"


def test_a_magnetic_candidate_with_no_moments_in_any_step_starts_again_from_the_constructed_structure(project):
    structure = _structure([1.0, 0.6, 0.0, 0.6])
    _run(project, {"do": "crash", "steps": 2, "contcar": [0.3, 0, 0]}, structure)
    _run(project, {"do": "converge"}, structure)
    np.testing.assert_allclose(CALLS[1]["structure"].positions, structure.positions)
    assert vb._read_note(project.load("cand").working_directory)["restart_from"] == "start"


def test_an_attempt_killed_while_running_is_marked_aborted_and_continued(project):
    _run(project, {"do": "crash", "steps": 1, "contcar": [0.3, 0, 0]})
    project.load("cand").status.running = True  # what a job killed by Slurm leaves in the database
    assert _run(project, {"do": "converge"}) == "finished"
    assert project.inspect("cand").status == "aborted"


def test_restarts_chain_up_as_r1_r2(project):
    _run(project, [{"do": "crash", "steps": 1}])
    _run(project, [{"do": "crash", "steps": 1}])
    _run(project, [{"do": "converge"}])
    assert vb.attempt_names(project, "cand") == ["cand", "cand_r1", "cand_r2"]


# ---- when restarting cannot help -----------------------------------------------------------------------------

def test_attempts_that_die_before_any_ionic_step_twice_in_a_row_are_not_retried(project):
    assert _run(project, {"do": "crash", "steps": 0}) == "aborted"
    assert _run(project, {"do": "crash", "steps": 0}) == "aborted"
    assert _run(project, []) == "failed" and len(CALLS) == 2


def test_one_attempt_without_progress_is_still_retried(project):
    _run(project, {"do": "raise"})
    assert _run(project, {"do": "converge"}) == "finished"


def test_an_attempt_that_got_further_resets_the_stalled_count(project):
    _run(project, {"do": "crash", "steps": 0})
    _run(project, {"do": "crash", "steps": 2})
    _run(project, {"do": "crash", "steps": 0})
    assert _run(project, {"do": "converge"}) == "finished"


def test_the_stalled_limit_is_the_one_given(project):
    _run(project, {"do": "crash", "steps": 0}, max_stalled_attempts=1)
    assert _run(project, [], max_stalled_attempts=1) == "failed"


def test_the_user_can_say_retry_to_a_candidate_that_stalled(project):
    _run(project, [{"do": "crash", "steps": 0}])
    _run(project, [{"do": "crash", "steps": 0}])
    vb.write_user_action(project.load("cand_r1").working_directory, "retry")
    assert _run(project, {"do": "converge"}) == "finished"
    assert _run(project, []) == "finished", "the decision was used once"


def test_the_user_can_say_start_over_even_though_a_contcar_exists(project):
    structure = _structure()
    _run(project, {"do": "crash", "steps": 2, "contcar": [0.3, 0, 0]}, structure)
    vb.write_user_action(project.load("cand").working_directory, "start_over")
    _run(project, {"do": "converge"}, structure)
    np.testing.assert_allclose(CALLS[1]["structure"].positions, structure.positions)


def test_an_unknown_user_action_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="retry"):
        vb.write_user_action(str(tmp_path), "ignore")


@pytest.mark.parametrize("n_structures, moments, expected", [
    (3, [[1.0], [1.1], [1.2]], 2),
    (3, [[1.0], [1.1], None], 1),
    (3, [[1.0], [], []], 0),
    (2, [[1.0], [1.1], [1.2]], 1),
    (3, None, None),
    (0, [[1.0]], None),
])
def test_choose_restart_step(n_structures, moments, expected):
    assert vb.choose_restart_step(n_structures, moments) == expected


def test_attempt_names_stop_at_the_first_gap():
    existing = {"a", "a_r1", "a_r3"}

    class Project:
        def get_job_id(self, name):
            return 1 if name in existing else None

    assert vb.attempt_names(Project(), "a") == ["a", "a_r1"]


# ---- reading the result ----------------------------------------------------------------------------------------

def test_the_reader_takes_the_result_from_the_last_attempt_and_the_structure_from_the_first(project):
    structure = _structure([1.0, 0.6, 0.0, 0.6])
    _run(project, {"do": "crash", "steps": 2, "magmoms": [[0.5] * 4, [0.6] * 4]}, structure)
    _run(project, {"do": "converge", "steps": 3, "magmoms": [[0.7] * 4] * 3}, structure)

    info = vb.parse_vasp_job(project.load("cand"))
    assert info["energy"] == -12.0 and info["n_ionic_steps"] == 5
    np.testing.assert_allclose(info["initial_structure"].positions, structure.positions)
    assert info["final_structure"].get_chemical_symbols() == structure.get_chemical_symbols()
    assert np.shape(info["forces"]) == (4, 3) and info["pressures"] is None
    assert info["extras"]["n_attempts"] == 2 and info["extras"]["restart_from"] == ["step1"]
    np.testing.assert_allclose(info["extras"]["Magnetic_moments"], [0.7] * 4)


# ---- VaspRunner ----------------------------------------------------------------------------------------------

def _namer():
    return type("Namer", (), {"name_for": lambda self, c, n: ("x", None), "structure_for": lambda self, c: None})()


def test_the_runner_runs_one_candidate_per_job_keeps_its_cache_and_its_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = vb.VaspRunner(object(), _namer(), vb.VaspStage(INPUT, "srun vasp_std", {"cores": 32, "partition": "cpu"}))
    assert runner.candidates_per_job == 1 and runner.keep_jobs and not runner.delete_executor_cache_on_start
    assert runner.executor_cache_directory.endswith("executorlib_cache_dft")
    assert runner.stages[0].job_kwargs == {"vasp_input": INPUT, "vasp_command": "srun vasp_std",
                                            "max_stalled_attempts": 2}


@pytest.mark.parametrize("kwargs, message", [
    ({"keep_jobs": False}, "keep_jobs"),
    ({"job_directory": "node_local"}, "keep_jobs"),
    ({"result_cache": "cache"}, "result_cache"),
])
def test_the_runner_refuses_settings_that_would_lose_a_restarts_files(tmp_path, monkeypatch, kwargs, message):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=message):
        vb.VaspRunner(object(), _namer(), vb.VaspStage(INPUT, "srun vasp_std", {"cores": 32}), **kwargs)


@pytest.mark.parametrize("vasp_input, error, message", [
    ({"plane_wave_cutoff": 520, "structure": None}, ValueError, "structure"),
    ({"encut": 520}, ValueError, "encut"),
    ([("plane_wave_cutoff", 520)], TypeError, "dict"),
])
def test_an_input_vaspparser_would_not_take_is_refused_at_once(vasp_input, error, message):
    with pytest.raises(error, match=message):
        vb.check_vasp_input(vasp_input)


def test_a_vasp_command_is_required(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="vasp_command"):
        vb.VaspRunner(object(), _namer(), vb.VaspStage(INPUT, " ", {"cores": 32}))


def test_a_relaxation_with_a_potential_can_come_before_vasp(tmp_path, monkeypatch):
    from autodpd.odyssey.lammps_runner import LammpsStage, parse_lammps_job

    monkeypatch.chdir(tmp_path)
    vasp = vb.VaspStage(INPUT, "srun vasp_std", {"cores": 32, "partition": "cpu", "run_time_max": 86400})
    runner = vb.VaspRunner(object(), _namer(),
                           [LammpsStage(potential="pot", resource_dict={"cores": 4}), vasp])
    first, second = runner.stages
    assert first.parse_job is parse_lammps_job and second.parse_job is vb.parse_vasp_job
    assert runner.resource_dict == {"cores": 32, "partition": "cpu", "run_time_max": 86400} and \
        second.resource_dict is None, "VASP's resources are the runner's, as with VASP alone"
    assert runner._stage_resources(first)[1]["cores"] == 4, "the stage before keeps its own"
    assert runner.chain_stages and runner.final_job_name("x") == "x_s2"


@pytest.mark.parametrize("stages, message", [
    (lambda v: [], "must be a VaspStage"),
    (lambda v: [v, "not a stage"], "must be a VaspStage"),
    (lambda v: [v, v], "only the last stage"),
])
def test_vasp_must_be_the_last_stage_and_the_only_vasp_one(tmp_path, monkeypatch, stages, message):
    monkeypatch.chdir(tmp_path)
    vasp = vb.VaspStage(INPUT, "srun vasp_std", {"cores": 32})
    with pytest.raises(ValueError, match=message):
        vb.VaspRunner(object(), _namer(), stages(vasp))


def test_vasp_resources_belong_to_the_vasp_stage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="resource_dict"):
        vb.VaspRunner(object(), _namer(), vb.VaspStage(INPUT, "srun vasp_std", {"cores": 32}),
                      resource_dict={"cores": 1})
    with pytest.raises(ValueError, match="needs a resource_dict"):
        vb.VaspRunner(object(), _namer(), vb.VaspStage(INPUT, "srun vasp_std", {}))
