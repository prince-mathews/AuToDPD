"""Fixing the grain interiors, and the check of every relaxation for grains sliding and changes at the undecorated
interface, on the Mg Sigma 7 cell (interfaces at x = 0 and 41.5 A, the normal along x)."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase.constraints import FixAtoms
from ase.io import read

from autodpd.odyssey.relaxation_check import RelaxationCheck, grain_interior_constraint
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


def _near_pure_interface(x):
    return np.minimum(x, LENGTH - x) < 3.0


def _near_decorated_interface(x):
    return np.abs(x - PLANES[1]) < 3.0


# -- the check ------------------------------------------------------------------------------------------------

def test_nothing_moving_and_the_whole_cell_moving_rigidly_are_not_flagged(cell):
    structure, geometry = cell
    check = RelaxationCheck(geometry, "1", 5.0, tolerance=0.3)
    assert check.measure(structure, structure) == pytest.approx((0.0, 0.0), abs=1e-9)
    rigid = _moved(structure, [0.7, 1.3, -0.4], lambda x: np.ones_like(x, dtype=bool))
    assert check.measure(structure, rigid) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_a_grain_sliding_rigidly_is_measured_as_a_slide_and_the_pure_interface_moves_with_its_grains(cell):
    structure, geometry = cell
    check = RelaxationCheck(geometry, "1", 5.0, tolerance=0.3)
    slide, change = check.measure(structure, _moved(structure, [0.0, 1.0, 0.0], _upper_grain))
    assert slide == pytest.approx(1.0, abs=1e-6)
    assert change == pytest.approx(0.0, abs=1e-6)  # every atom moved with its own grain


def test_only_the_in_plane_part_of_a_shift_between_the_grains_counts_as_a_slide(cell):
    structure, geometry = cell
    check = RelaxationCheck(geometry, "1", 5.0)
    slide, _ = check.measure(structure, _moved(structure, [0.8, 0.0, 0.6], _upper_grain))  # x is the normal
    assert slide == pytest.approx(0.6, abs=1e-6)


def test_a_change_at_the_pure_interface_is_measured_and_one_at_the_decorated_interface_is_not(cell):
    structure, geometry = cell
    check = RelaxationCheck(geometry, "1", 5.0, tolerance=0.3)
    slide, change = check.measure(structure, _moved(structure, [0.0, 0.0, 0.8], _near_pure_interface))
    assert slide == pytest.approx(0.0, abs=1e-6) and change == pytest.approx(0.8, abs=1e-6)
    slide, change = check.measure(structure, _moved(structure, [0.0, 0.0, 0.8], _near_decorated_interface))
    assert slide == pytest.approx(0.0, abs=1e-6) and change == pytest.approx(0.0, abs=1e-6)


def test_the_columns_flag_relaxations_above_the_tolerance_and_skip_rows_without_structures(cell):
    structure, geometry = cell
    check = RelaxationCheck(geometry, "1", 5.0, tolerance=0.3)
    df = pd.DataFrame({"Initial_structure": [structure, structure, structure, None],
                       "Final_structure": [structure, _moved(structure, [0, 0.2, 0], _upper_grain),
                                           _moved(structure, [0, 0.5, 0], _upper_grain), structure]})
    out = check.add_columns(df)
    assert list(out["Flagged_relaxation"]) == [False, False, True, False]
    assert out["Grain_slide"].iloc[:3].tolist() == pytest.approx([0.0, 0.2, 0.5], abs=1e-6)
    assert np.isnan(out["Grain_slide"].iloc[3]) and "Flagged_relaxation" not in df.columns  # df is not changed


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
        settings=SearchSettings(max_calculations_per_round=400, n_solute_max=n_solute_max,
                                exclude_sliding=kwargs.pop("exclude_sliding", False)),
        strategy=BeamSearchSettings(exploration_fraction=0.0),
        references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=158, mu_host=0.0, mu_solute_bulk=0.0),
        out_path=str(tmp_path / "results.pkl.gz"), checkpoint_path=str(tmp_path / "checkpoint.pkl"),
        interface="1", log=logged.append, **kwargs)
    return result, logged, seen


def test_sliding_relaxations_are_flagged_and_reported_but_stay_in_the_search_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, logged, _ = _search(tmp_path)
    df = result.results
    assert (df["Flagged_relaxation"] == df["Site_indices"].map(lambda t: 0 in t)).all()
    assert not df["Excluded"].any()
    best = df[df["n_solute"] == 1].sort_values("Energy").iloc[0]
    assert 0 in best["Site_indices"]  # the lowest energy is a sliding one, and it is the phase of n=1
    assert result.dpd.phases[1]["e_alloy"] == pytest.approx(best["Energy"])
    assert any("the grains slid" in line and "the lowest energy is one of them" in line for line in logged)
    assert any("fix_grain_interiors" in line for line in logged)


def test_excluded_relaxations_are_kept_in_the_results_but_left_out_of_the_diagram(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, logged, _ = _search(tmp_path, exclude_sliding=True)
    df = result.results
    assert (df["Excluded"] == df["Flagged_relaxation"]).all() and df["Excluded"].any()
    for n in (1, 2):
        kept = df[(df["n_solute"] == n) & ~df["Excluded"]]
        assert result.dpd.phases[n]["e_alloy"] == pytest.approx(kept["Energy"].min())
    assert not df[df["n_solute"] == 2]["parent"].map(lambda p: p is not None and 0 in p).any()  # not grown on
    table = result.dpd_structures()  # agrees with the diagram: the excluded ones are skipped there too
    assert not table["Site_indices"].map(lambda t: 0 in t).any()
    assert any("left out of the selection" in line for line in logged)


def test_a_round_whose_relaxations_are_all_excluded_ends_the_search(tmp_path, monkeypatch):
    class AllSlide(SlidingRunner):
        def result_row(self, candidate, n_solute, info, sites):
            row = super().result_row(candidate, n_solute, info, sites)
            row["Final_structure"] = _moved(row["Initial_structure"], [0.0, 1.0, 0.0], _upper_grain)
            return row

    monkeypatch.chdir(tmp_path)
    result, logged, _ = _search(tmp_path, make_runner=AllSlide, exclude_sliding=True)
    assert set(result.results["n_solute"]) == {1} and len(result.dpd.phases) == 1  # the clean defect only
    assert any("every configuration of n_solute=1 was excluded" in line for line in logged)


def test_rows_without_a_value_for_excluded_are_not_excluded():
    from autodpd.odyssey.provenance import best_per_n
    from autodpd.odyssey.strategies.base import eligible

    old = pd.DataFrame({"n_solute": [1, 1], "Energy": [-2.0, -1.0], "Site_indices": [(0,), (1,)],
                        "Site_labels": ["a", "b"]})  # a round saved without the check
    new = pd.DataFrame({"n_solute": [2, 2], "Energy": [-4.0, -3.0], "Site_indices": [(0, 1), (0, 2)],
                        "Site_labels": ["a_b", "a_c"], "Excluded": [True, False]})
    mixed = pd.concat([old, new], ignore_index=True)
    assert eligible(mixed)["Energy"].tolist() == [-2.0, -1.0, -3.0]
    assert best_per_n(mixed)["Energy"].tolist() == [-2.0, -3.0]


def _drop_check_columns(tmp_path, n_solute):
    """Rewrites a round file as a version without the relaxation check would have saved it."""
    from autodpd.odyssey import results_store

    out_path = str(tmp_path / "results.pkl.gz")
    df = results_store.read_round(out_path, n_solute)
    df = df.drop(columns=["Grain_slide", "Pure_interface_change", "Flagged_relaxation", "Excluded"])
    results_store.write_round(out_path, n_solute, df)
    os_path = Path(out_path)
    if os_path.exists():
        os_path.unlink()  # the combined file is rebuilt from the round files


def test_a_resumed_search_measures_rounds_saved_without_the_check(tmp_path, monkeypatch):
    from autodpd.odyssey import results_store

    monkeypatch.chdir(tmp_path)
    _search(tmp_path, n_solute_max=1)
    _drop_check_columns(tmp_path, 1)
    result, logged, _ = _search(tmp_path, n_solute_max=2, exclude_sliding=True)
    assert any("n_solute=1 was saved without the relaxation check: measured now" in line for line in logged)
    saved = results_store.read_round(str(tmp_path / "results.pkl.gz"), 1)
    assert (saved["Excluded"] == saved["Site_indices"].map(lambda t: 0 in t)).all()
    df = result.results
    for n in (1, 2):  # both rounds are in the diagram, each without its sliding relaxations
        kept = df[(df["n_solute"] == n) & ~df["Excluded"]]
        assert result.dpd.phases[n]["e_alloy"] == pytest.approx(kept["Energy"].min())
    assert sorted(result.dpd_structures()["n_solute"]) == [1, 2]


def test_a_resumed_search_sets_excluded_again_from_the_current_setting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _search(tmp_path, n_solute_max=1, exclude_sliding=True)
    result, logged, _ = _search(tmp_path, n_solute_max=2, exclude_sliding=False)
    assert any("n_solute=1: Excluded set again for exclude_sliding=False" in line for line in logged)
    df = result.results
    assert not df["Excluded"].any()
    n1 = df[df["n_solute"] == 1]
    assert result.dpd.phases[1]["e_alloy"] == pytest.approx(n1["Energy"].min())  # the sliding one is back


def test_results_without_structures_are_left_unchecked_with_one_warning(tmp_path, monkeypatch):
    class NoStructures(SlidingRunner):
        def extract_round_results(self, candidates, n_solute, status_by_name, job_name_map, sites):
            return super().extract_round_results(candidates, n_solute, status_by_name, job_name_map,
                                                 sites).drop(columns=["Final_structure"])

    monkeypatch.chdir(tmp_path)
    result, logged, _ = _search(tmp_path, make_runner=NoStructures)
    assert "Flagged_relaxation" not in result.results.columns and set(result.results["n_solute"]) == {1, 2}
    assert sum("relaxation check cannot measure them" in line for line in logged) == 1


def test_fixed_grain_interiors_reach_every_candidate_and_are_logged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, logged, seen = _search(tmp_path, n_solute_max=1, fix_grain_interiors=12.0)
    structure = seen["namer"].structure_for(frozenset([3]))
    (constraint,) = structure.constraints
    assert isinstance(constraint, FixAtoms) and len(constraint.get_indices()) == 68
    assert any("68 atoms farther than 12.0 A" in line for line in logged)
    assert not result.results["Flagged_relaxation"][~result.results["Site_indices"].map(lambda t: 0 in t)].any()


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
