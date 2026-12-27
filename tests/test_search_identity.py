"""Old results are used only for the calculation, and the search, they belong to."""

import numpy as np
import pandas as pd
import pytest
from ase.build import bulk
from ase.constraints import FixAtoms

import autodpd.odyssey.lammps_runner as lb
from autodpd.odyssey.pyiron_runner import Stage
from autodpd.odyssey.search_identity import (DifferentCalculationError, comparable_settings,
                                             difference_between_searches, difference_between_settings,
                                             difference_between_structures, search_identity, structure_record)


def _potential(filename="/models/a.yace", citation=float("nan")):
    return pd.DataFrame({"Name": ["p"], "Filename": [[filename]], "Model": ["PACE"], "Species": [["Ni", "Nb"]],
                         "Config": [["pair_style pace\n", f"pair_coeff * * {filename} Ni Nb\n"]],
                         "Citations": [citation]})


def _runner(potential=None, options=None, n_stages=1, **kwargs):
    class Runner:
        stages = [lb.LammpsStage(potential=_potential() if potential is None else potential,
                                 minimization_options=options, **kwargs).to_stage() for _ in range(n_stages)]
        chain_stages = True
    return Runner()


def _difference(old, new):
    return difference_between_structures(structure_record(old), structure_record(new))


# -- structures and settings ------------------------------------------------------------------------

def test_a_structure_relaxed_twice_is_the_same_and_a_moved_atom_is_not():
    a = bulk("Ni", cubic=True)
    noisy = a.copy()
    noisy.positions += 1e-4
    assert _difference(a, noisy) is None
    moved = a.copy()
    moved.positions[2, 0] += 0.3
    assert "positions of the atoms (by up to 0.30 A)" in _difference(a, moved)


def test_an_atom_wrapped_into_the_next_cell_is_the_same_atom():
    a = bulk("Ni").repeat((2, 2, 2))  # not orthogonal: the periodic images need the full cell
    wrapped = a.copy()
    wrapped.positions[3] += a.cell[0] - 2 * a.cell[2]
    assert _difference(a, wrapped) is None


@pytest.mark.parametrize("change, message", [
    (lambda s: s.symbols.__setitem__(0, "Nb"), "elements"),
    (lambda s: s.set_cell(s.cell[:] * 1.02), "cell"),
    (lambda s: s.pop(), "number of atoms"),
    (lambda s: s.set_constraint(FixAtoms([0])), "fixed atoms"),
])
def test_what_differs_between_structures_is_named(change, message):
    a, b = bulk("Ni", cubic=True), bulk("Ni", cubic=True)
    change(b)
    assert message in _difference(a, b)


def test_a_moved_potential_file_another_command_and_unset_options_change_nothing():
    old = comparable_settings({"potential": _potential("/old/a.yace"), "lmp_command": "lmp", "extra": None})
    new = comparable_settings({"potential": _potential("/new/place/a.yace"), "lmp_command": "/opt/lmp", "extra": {}})
    assert difference_between_settings(old, new) is None


def test_another_potential_file_or_option_is_a_difference():
    old = comparable_settings({"potential": _potential(), "minimization_options": {"style": "cg"}})
    new = comparable_settings({"potential": _potential("/models/b.yace"), "minimization_options": {"style": "fire"}})
    assert difference_between_settings(old, new) == "minimization_options, potential"


def test_a_lammps_style_with_a_slash_is_not_taken_for_a_path():
    old, new = (comparable_settings({"extra_lammps_commands": [f"fix 1 all {style}"]})
                for style in ("move/atom", "adapt/atom"))
    assert difference_between_settings(old, new) == "extra_lammps_commands"


def test_the_identity_of_a_search_names_everything_that_differs():
    a = bulk("Ni", cubic=True)
    old = search_identity("Nb", a, _runner())
    assert difference_between_searches(old, search_identity("Nb", a.copy(), _runner())) is None
    difference = difference_between_searches(old, search_identity("Mo", a, _runner(_potential("/models/b.yace"))))
    assert "the solute (Nb, now Mo)" in difference and "potential" in difference
    assert "stage 2" in difference_between_searches(old, search_identity("Nb", a, _runner(n_stages=2)))


def test_a_runner_without_stages_is_compared_by_solute_and_structure_only():
    a = bulk("Ni", cubic=True)
    own = search_identity("Nb", a, object())
    assert difference_between_searches(search_identity("Nb", a, _runner()), own) is None
    assert difference_between_searches(search_identity("Mo", a, _runner()), own) is not None


# -- finished jobs in the project -------------------------------------------------------------------

@pytest.fixture
def lammps(tmp_path, monkeypatch):
    """run(...) with a LAMMPS whose energy tells which potential it used, in a project of its own."""
    import uuid

    from pyiron_base import Project

    calls = []

    def fake(working_directory, structure, potential, calc_mode, calc_kwargs=None, units="metal",
             input_control_file=None, lmp_command=None):
        calls.append(potential["Filename"][0][0])
        return "", {"generic": {"positions": np.array([structure.positions]), "cells": np.array([structure.cell[:]]),
                                "energy_tot": np.array([-1.0 if calls[-1].endswith("a.yace") else -2.0])}}, False

    monkeypatch.setattr("lammpsparser.compatibility.file.lammps_file_interface_function", fake)
    path = str(tmp_path / f"pr_{uuid.uuid4().hex[:8]}")

    def run(structure=None, potential=None, **kwargs):
        structure = bulk("Ni", cubic=True) if structure is None else structure
        return lb.run_lammps_job(path, "job", structure, 1, _potential() if potential is None else potential, **kwargs)

    run.calls, run.path = calls, path
    yield run
    Project(path).remove_jobs(recursive=True, silently=True)


def test_the_same_calculation_is_reused(lammps):
    assert lammps(minimization_options={"style": "fire"}, extra_lammps_commands=["compute 1 all pe/atom"]) == "finished"
    assert lammps(minimization_options={"style": "fire"}, extra_lammps_commands=["compute 1 all pe/atom"],
                  potential=_potential("/moved/a.yace"), lmp_command="other/lmp") == "finished"
    assert len(lammps.calls) == 1


@pytest.mark.parametrize("change, message", [
    (dict(potential=_potential("/models/b.yace")), "potential"),
    (dict(minimization_options={"style": "fire"}), "minimization_options"),
    (dict(extra_lammps_commands=["compute 1 all pe/atom"]), "extra_lammps_commands"),
    (dict(structure=bulk("Ni", a=3.7, cubic=True)), "the cell"),
])
def test_a_finished_job_of_another_calculation_is_refused_and_kept(lammps, change, message):
    from pyiron_base import Project

    lammps()
    with pytest.raises(DifferentCalculationError, match=message):
        lammps(**change)
    assert len(lammps.calls) == 1
    assert Project(lammps.path).load("job").output["result"][1]["generic"]["energy_tot"][-1] == -1.0


def test_a_node_local_run_checks_the_finished_job_in_the_project_too(lammps, tmp_path):
    from autodpd.odyssey.pyiron_runner import _run_stage

    lammps()
    args = (lb.run_lammps_job, str(tmp_path / "node"), "job", bulk("Ni", cubic=True), 1)
    status, parsed, _ = _run_stage(*args, {"potential": _potential()}, parse_job=lb.parse_lammps_job,
                                   final_project_path=lammps.path)
    assert status == "finished" and parsed["energy"] == -1.0
    with pytest.raises(DifferentCalculationError):
        _run_stage(*args, {"potential": _potential("/models/b.yace")}, parse_job=lb.parse_lammps_job,
                   final_project_path=lammps.path)


def test_the_run_stops_at_once_instead_of_restarting_every_candidate(tmp_path):
    from executorlib import SingleNodeExecutor

    from autodpd.odyssey.pyiron_runner import PyironRunner

    def job_of_another_calculation(project_path, job_name, structure, cores):  # defined here: sent by value
        from autodpd.odyssey.search_identity import DifferentCalculationError

        raise DifferentCalculationError(f"{job_name} is another calculation")

    class Namer:
        def name_for(self, candidate, n_solute):
            return f"job_{min(candidate)}", tuple(candidate)

        def structure_for(self, candidate):
            return bulk("Ni")

    class Project:
        path = str(tmp_path / "pr")

    messages = []
    runner = PyironRunner(Project(), Namer(), Stage(job_of_another_calculation, parse_job=dict), max_cores=1,
                          executor_cls=SingleNodeExecutor, log=messages.append,
                          executor_cache_directory=str(tmp_path / "cache"))
    candidates = [frozenset([i]) for i in range(3)]
    with runner, pytest.raises(DifferentCalculationError, match="another calculation"):
        runner.wait_for_completion(candidates, 1, runner.submit(candidates, 1), poll_interval=1)
    assert not any("restarting" in m for m in messages)
