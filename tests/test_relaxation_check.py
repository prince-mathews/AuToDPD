"""Fixing the grain interiors, on the Mg Sigma 7 cell (interfaces at x = 0 and 41.5 A, the normal along x)."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase.constraints import FixAtoms
from ase.io import read

from autodpd.odyssey.relaxation_check import grain_interior_constraint
from autodpd.odyssey.result_cache import structure_key
from autodpd.odyssey.run import run_search
from autodpd.odyssey.settings import SearchSettings, ThermoReferences
from autodpd.odyssey.site_identification import identify_defect_sites
from autodpd.odyssey.strategies import BeamSearchSettings

POSCAR = Path(__file__).parent / "data" / "Mg_S7.POSCAR"
PLANES = (0.0, 41.5432004)  # interface 0 (left pure here) and interface 1 (decorated)
LENGTH = 83.0864008


@pytest.fixture(scope="module")
def cell():
    structure = read(POSCAR, format="vasp")
    _, _, geometry = identify_defect_sites(coords=structure.positions, lattice=np.array(structure.cell),
                                           return_geometry=True)
    return structure, geometry


def _moved(structure, shift, where):
    """A copy of `structure` with the atoms for which `where(x)` holds moved by `shift` [A]."""
    moved = structure.copy()
    x = structure.positions[:, 0] % LENGTH
    moved.positions[where(x)] += np.asarray(shift, dtype=float)
    return moved


def _upper_grain(x):
    return (x > PLANES[1]) & (x < LENGTH)


# -- fixing the grain interiors -------------------------------------------------------------------------------

def test_the_atoms_far_from_every_interface_are_fixed_in_every_grain(cell):
    structure, geometry = cell
    constraint, lines = grain_interior_constraint(structure, geometry, 12.0)
    fixed = constraint.get_indices()
    x = structure.positions[:, 0] % LENGTH
    distance = np.minimum(np.minimum(x, LENGTH - x), np.abs(x - PLANES[1]))
    assert set(fixed) == set(np.flatnonzero(distance > 12.0))
    assert (x[fixed] < PLANES[1]).any() and (x[fixed] > PLANES[1]).any()  # both grains
    assert len(lines) == 2 and all("atoms fixed" in line for line in lines)


@pytest.mark.parametrize("distance, message", [(25.0, "largest distance that fixes atoms"), (0.0, "positive")])
def test_a_distance_that_fixes_no_atom_of_a_grain_or_is_not_positive_is_refused(cell, distance, message):
    structure, geometry = cell
    with pytest.raises(ValueError, match=message):
        grain_interior_constraint(structure, geometry, distance)


def test_fixed_atoms_change_the_cache_key_and_a_structure_without_constraints_keeps_its_key(cell):
    structure, _ = cell
    digest = hashlib.sha256()  # the key as it was before constraints were part of it
    digest.update(np.asarray(structure.numbers, dtype=np.int64).tobytes())
    for array in (structure.positions, np.asarray(structure.cell)):
        digest.update((np.round(np.asarray(array, dtype=float), 6) + 0.0).tobytes())
    digest.update(np.asarray(structure.pbc, dtype=bool).tobytes())
    assert structure_key(structure) == digest.hexdigest()
    fixed = structure.copy()
    fixed.set_constraint(FixAtoms(indices=[0, 1, 2]))
    other = structure.copy()
    other.set_constraint(FixAtoms(indices=[0, 1, 3]))
    assert len({structure_key(structure), structure_key(fixed), structure_key(other)}) == 3


# -- in a search ----------------------------------------------------------------------------------------------

class SlidingRunner:
    """Relaxes nothing, except that every configuration holding site 0 lets the upper grain slide by 1 A, and
    those are the lowest in energy."""

    def __init__(self, namer):
        self.namer = namer

    def submit(self, candidates, n_solute):
        return {c: None for c in candidates}

    def wait_for_completion(self, candidates, n_solute, futures, poll_interval=60, max_restarts=3, on_result=None):
        names = {c: f"n{n_solute}_{tuple(sorted(c))}" for c in candidates}
        return {name: "finished" for name in names.values()}, names

    def result_row(self, candidate, n_solute, info, sites):
        site_tuple = tuple(sorted(candidate))
        initial = self.namer.structure_for(candidate)
        slides = 0 in site_tuple
        final = _moved(initial, [0.0, 1.0, 0.0], _upper_grain) if slides else initial.copy()
        return {"Energy": -1.0 * n_solute - (0.5 if slides else 0.0) - 0.01 * sum(site_tuple),
                "Site_labels": "_".join(sites[i] for i in site_tuple), "Site_indices": site_tuple,
                "n_solute": n_solute, "Initial_structure": initial, "Final_structure": final}

    def extract_round_results(self, candidates, n_solute, status_by_name, job_name_map, sites):
        return pd.DataFrame([self.result_row(c, n_solute, None, sites) for c in candidates])

    def cleanup_round(self, candidates, status_by_name, job_name_map):
        pass


def _search(tmp_path, make_runner=SlidingRunner, n_solute_max=2, **kwargs):
    logged, seen = [], {}

    def factory(namer):
        seen["namer"] = namer
        return make_runner(namer)

    result = run_search(
        read(POSCAR, format="vasp"), "Ga", "S7_test", factory,
        settings=SearchSettings(max_calculations_per_round=400, n_solute_max=n_solute_max),
        strategy=BeamSearchSettings(exploration_fraction=0.0),
        references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=158, mu_host=0.0, mu_solute_bulk=0.0),
        out_path=str(tmp_path / "results.pkl.gz"), checkpoint_path=str(tmp_path / "checkpoint.pkl"),
        interface="1", log=logged.append, **kwargs)
    return result, logged, seen


def test_fixed_grain_interiors_reach_every_candidate_and_are_logged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, logged, seen = _search(tmp_path, n_solute_max=1, fix_grain_interiors=12.0)
    structure = seen["namer"].structure_for(frozenset([3]))
    (constraint,) = structure.constraints
    assert isinstance(constraint, FixAtoms) and len(constraint.get_indices()) == 68
    assert any("68 atoms farther than 12.0 A" in line for line in logged)


def test_dft_relaxes_freely_when_the_grain_interiors_are_fixed(tmp_path, monkeypatch):
    seen = {}

    class Verifier:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def step(self):
            pass

        def add_round(self, round_df, n_solute):
            pass

        out_path = "dft.pkl"

    def make_verifier(namer, sites):
        seen["structure"] = namer.structure_for(frozenset([3]))
        return Verifier()

    monkeypatch.chdir(tmp_path)
    _search(tmp_path, n_solute_max=1, fix_grain_interiors=12.0, dft=make_verifier)
    assert len(seen["structure"].constraints) == 0


def test_fixed_atoms_with_cell_relaxation_or_a_stage_that_is_not_lammps_are_refused(tmp_path, monkeypatch):
    from autodpd.odyssey.lammps_runner import LammpsSpec
    from autodpd.odyssey.pyiron_runner import Stage

    monkeypatch.chdir(tmp_path)
    spec = LammpsSpec(project_path=str(tmp_path / "pr"), potential="pot", minimization_options={"pressure": 0.0})
    with pytest.raises(ValueError, match="relaxing the cell"):
        run_search(read(POSCAR, format="vasp"), "Ga", "S7_test", spec,
                   settings=SearchSettings(max_calculations_per_round=10, n_solute_max=1),
                   strategy=BeamSearchSettings(), interface="1", fix_grain_interiors=12.0, log=lambda m: None,
                   references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=158, mu_host=0.0,
                                               mu_solute_bulk=0.0),
                   out_path=str(tmp_path / "r.pkl.gz"), checkpoint_path=str(tmp_path / "c.pkl"))

    class OtherEngine(SlidingRunner):
        stages = [Stage(job_function=print)]

    with pytest.raises(ValueError, match="LAMMPS stages only"):
        _search(tmp_path, make_runner=OtherEngine, n_solute_max=1, fix_grain_interiors=12.0)
