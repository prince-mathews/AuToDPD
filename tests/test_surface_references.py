"""The clean formation energy of the decorated interface for cells with surfaces or stacked copies, with a
runner whose energies follow a model: eps per atom, plus gamma_s per area for every face of a vacuum gap."""

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, surface
from ase.io import read
from ase.neighborlist import neighbor_list

from autodpd.odyssey.defect_cell_reduction import defect_area
from autodpd.odyssey.settings import ThermoReferences
from autodpd.odyssey.site_identification import identify_defect_sites, vacuum_gaps
from autodpd.odyssey.surface_references import clean_formation_energy, reference_slab
from autodpd.odyssey.grain_bulk import find_grain_bulk_cells

DATA_DIR = Path(__file__).parent / "data"
EPS, GAMMA_S, GAMMA_GB = -4.45, 0.12, 0.05   # eV/atom, eV/A^2, eV/A^2


def model_energy(structure):
    """eps per atom + GAMMA_S x area for every face of a vacuum gap along the third cell vector's normal."""
    cell = np.array(structure.cell)
    normal = np.cross(cell[0], cell[1])
    area = np.linalg.norm(normal)
    normal /= area
    period = abs(cell[2] @ normal)
    u = (structure.positions @ normal) % period
    faces = 2 * len(vacuum_gaps(u, period, 5.0))
    return len(structure) * EPS + GAMMA_S * area * faces


class ModelRunner:
    def __init__(self, namer):
        self.namer = namer

    def submit(self, candidates, n_solute):
        return {c: None for c in candidates}

    def wait_for_completion(self, candidates, n_solute, futures, poll_interval=60, max_restarts=3, on_result=None):
        names = {c: self.namer.name_for(c, n_solute)[0] for c in candidates}
        return {name: "finished" for name in names.values()}, names

    def extract_round_results(self, candidates, n_solute, status_by_name, job_name_map, sites):
        import pandas as pd
        return pd.DataFrame([{"Energy": model_energy(self.namer.structure_for(c)), "Site_indices": tuple(sorted(c)),
                              "n_solute": n_solute} for c in candidates])

    def cleanup_round(self, candidates, status_by_name, job_name_map):
        pass


class ModelSpec:
    def __init__(self):
        self.structures = []

    def build(self, namer, log):
        self.structures += [namer.structure_for(frozenset({i})) for i in range(len(namer.names))]
        return ModelRunner(namer)


def _slab(atoms, cut, vacuum=25.0):
    slab = atoms.copy()
    length = slab.cell[0, 0]
    slab.positions[:, 0] = (slab.positions[:, 0] - cut) % length + vacuum / 2
    slab.cell[0, 0] = length + vacuum
    return slab


def _s5():
    return read(DATA_DIR / "Ni_S5_310.POSCAR", format="vasp")


def _clean(structure, interface_kind, tmp_path, energy_clean, spec=None, given=None, interface=None, log=None):
    labels, _, geometry = identify_defect_sites(coords=structure.positions, lattice=np.array(structure.cell),
                                                return_geometry=True)
    if interface is None:
        interface = next(k for k, info in geometry["interfaces"].items() if info["kind"] == interface_kind)
    references = ThermoReferences(energy_clean_defect=energy_clean, n_atoms_cell=len(structure), mu_host=EPS,
                                  mu_solute_bulk=-7.0, clean_defect_formation_energy=given)
    area = defect_area(structure.cell, geometry)
    value = clean_formation_energy(structure, geometry, interface, references, area, spec or ModelSpec(), "S5",
                                   defect_site_distance_cutoff=5.0, poll_interval=0, max_restarts=0,
                                   references_path=str(tmp_path / "S5_surface_references.json"),
                                   log=log if log is not None else (lambda msg: None))
    return value, area


def test_a_slab_with_a_defect_gives_the_defect_energy_alone(tmp_path):
    slab = _slab(_s5(), cut=0.0)                       # one GB, a free surface on either side
    area = defect_area(slab.cell, identify_defect_sites(coords=slab.positions, lattice=np.array(slab.cell),
                                                        return_geometry=True)[2])
    energy_clean = len(slab) * EPS + 2 * GAMMA_S * area + GAMMA_GB * area
    spec = ModelSpec()
    value, _ = _clean(slab, "defect", tmp_path, energy_clean, spec=spec)
    assert value == pytest.approx(GAMMA_GB, abs=1e-9)
    assert len(spec.structures) == 4                   # a bulk cell and a slab for each of the two grains


def test_a_decorated_surface_gets_its_own_surface_energy(tmp_path):
    slab = _slab(_s5(), cut=0.0)
    value, area = _clean(slab, "surface", tmp_path, energy_clean=0.0)
    assert value == pytest.approx(GAMMA_S, abs=1e-9)


def test_the_reference_energies_are_reused_when_the_run_starts_again(tmp_path):
    slab = _slab(_s5(), cut=0.0)
    first, second = ModelSpec(), ModelSpec()
    _clean(slab, "defect", tmp_path, 0.0, spec=first)
    messages = []
    _clean(slab, "defect", tmp_path, 0.0, spec=second, log=messages.append)
    assert first.structures and not second.structures
    assert any("reusing the energies" in m for m in messages)


def test_a_given_value_is_used_and_nothing_is_calculated(tmp_path):
    spec = ModelSpec()
    value, _ = _clean(_slab(_s5(), cut=0.0), "defect", tmp_path, 0.0, spec=spec, given=0.031)
    assert value == 0.031 and not spec.structures


def test_the_reference_slab_has_the_cell_s_vacuum_and_surface(tmp_path):
    slab = _slab(_s5(), cut=0.0)
    _, _, geometry = identify_defect_sites(coords=slab.positions, lattice=np.array(slab.cell), return_geometry=True)
    grains = find_grain_bulk_cells(slab, geometry=geometry, log=lambda msg: None)
    n_hat = np.asarray(geometry["n_hat"])
    for grain in grains:
        thickness = (grain.region[1] - grain.region[0]) % geometry["period"]
        reference, m = reference_slab(grain, thickness, 25.0, n_hat)
        assert len(reference) == m * len(grain.bulk_cell)
        assert m * np.linalg.norm(grain.repeat_vector) >= thickness
        u = reference.positions @ n_hat
        assert np.array(reference.cell)[2] @ n_hat - (u.max() - u.min()) == pytest.approx(25.0, abs=1e-6)
        # same termination: the atoms within 3 A of a face have the coordinations of the cell's surface atoms
        cutoff = 1.2 * 3.52 / np.sqrt(2)
        cn = np.bincount(neighbor_list("i", reference, cutoff), minlength=len(reference))
        cn_cell = np.bincount(neighbor_list("i", slab, cutoff), minlength=len(slab))
        x = slab.positions[:, 0]
        assert sorted(cn[u - u.min() < 3.0]) == sorted(cn_cell[x - x.min() < 3.0])


def test_a_slab_without_a_defect_needs_no_calculation(tmp_path):
    slab = surface(bulk("Ni", "fcc", a=3.52, cubic=True), (3, 1, 0), 30, vacuum=12.5, periodic=True)
    _, _, geometry = identify_defect_sites(coords=slab.positions, lattice=np.array(slab.cell), return_geometry=True)
    area = defect_area(slab.cell, geometry)
    spec = ModelSpec()
    value, _ = _clean(slab, "surface", tmp_path, len(slab) * EPS + 2 * GAMMA_S * area, spec=spec)
    assert value == pytest.approx(GAMMA_S, abs=1e-9) and not spec.structures


def test_a_crystal_with_several_atoms_in_its_primitive_cell_asks_for_the_value(tmp_path):
    slab = surface(bulk("NiAl", "cesiumchloride", a=2.88), (3, 1, 0), 24, vacuum=12.5, periodic=True)
    with pytest.raises(ValueError, match="more than one atom in the primitive cell"):
        _clean(slab, "surface", tmp_path, 0.0)


def test_stacked_copies_divide_by_the_number_of_interfaces(tmp_path):
    stacked = _s5().repeat((2, 1, 1))
    _, _, geometry = identify_defect_sites(coords=stacked.positions, lattice=np.array(stacked.cell),
                                           return_geometry=True)
    area = defect_area(stacked.cell, geometry)
    value, _ = _clean(stacked, "defect", tmp_path, len(stacked) * EPS + 4 * GAMMA_GB * area)
    assert value == pytest.approx(GAMMA_GB, abs=1e-9)


def test_two_equivalent_interfaces_keep_the_phase_diagram_s_own_formula(tmp_path):
    assert _clean(_s5(), "defect", tmp_path, -500.0)[0] is None


def test_a_given_value_that_contradicts_a_cell_without_vacuum_is_refused(tmp_path):
    with pytest.raises(ValueError, match="has no vacuum"):
        _clean(_s5(), "defect", tmp_path, len(_s5()) * EPS, given=0.5)
