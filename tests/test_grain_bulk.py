from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, surface
from ase.io import read
from ase.neighborlist import neighbor_list

from autodpd.odyssey.grain_bulk import find_grain_bulk_cells

DATA_DIR = Path(__file__).parent / "data"
A_NI = 3.52


def _stock(fname):
    return read(DATA_DIR / fname, format="vasp")


def _slab(atoms, cut, vacuum=25.0):
    """The bicrystal cut open at x = cut (normal along x), with vacuum added there."""
    slab = atoms.copy()
    length = slab.cell[0, 0]
    slab.positions[:, 0] = (slab.positions[:, 0] - cut) % length + vacuum / 2
    slab.cell[0, 0] = length + vacuum
    return slab


def _quiet(lines=None):
    return (lambda msg: None) if lines is None else lines.append


def _coordination(atoms, cutoff):
    i = neighbor_list("i", atoms, cutoff)
    return np.bincount(i, minlength=len(atoms))


@pytest.mark.parametrize("fname, n_layers", [("Ni_S5_310.POSCAR", 10), ("Ni_S9_-11-4.POSCAR", 18)])
def test_each_grain_of_a_bicrystal_gives_the_fcc_bulk_and_its_stacking_repeat(fname, n_layers):
    grains = find_grain_bulk_cells(_stock(fname), log=_quiet())
    assert len(grains) == 2
    for grain in grains:
        assert abs(abs(np.linalg.det(grain.primitive_cell)) - A_NI ** 3 / 4) < 0.05
        assert grain.motif_symbols == ("Ni",)
        assert np.issubdtype(grain.inplane_in_primitive.dtype, np.integer)
        assert grain.layers_per_repeat == n_layers
        assert grain.repeat_tilt < 0.01
        assert abs(grain.layers_per_repeat * grain.layer_spacing - np.linalg.norm(grain.repeat_vector)) < 0.01
        assert len(grain.bulk_cell) == n_layers * grain.lattice_points_per_layer
        # a perfect fcc crystal: 12 neighbours for every atom
        assert np.all(_coordination(grain.bulk_cell, 1.2 * A_NI / np.sqrt(2)) == 12)


def test_the_bulk_cell_keeps_the_in_plane_cell_of_the_structure():
    stock = _stock("Ni_S5_310.POSCAR")
    single = find_grain_bulk_cells(stock, log=_quiet())[0]
    double = find_grain_bulk_cells(stock.repeat((1, 2, 1)), log=_quiet())[0]
    assert double.lattice_points_per_layer == 2 * single.lattice_points_per_layer
    assert len(double.bulk_cell) == 2 * len(single.bulk_cell)
    assert double.layers_per_repeat == single.layers_per_repeat
    area = np.linalg.norm(np.cross(*double.inplane_vectors))
    assert abs(area - np.linalg.norm(np.cross(*np.array(double.bulk_cell.cell)[:2]))) < 1e-6


def test_a_slab_with_one_defect_gives_both_grains_and_no_line_for_the_vacuum():
    lines = []
    grains = find_grain_bulk_cells(_slab(_stock("Ni_S5_310.POSCAR"), cut=0.0), log=_quiet(lines))
    assert [g.layers_per_repeat for g in grains] == [10, 10]
    assert not any("skipped" in line for line in lines)


def test_a_slab_cut_through_a_grain_gives_its_three_grains():
    grains = find_grain_bulk_cells(_slab(_stock("Ni_S5_310.POSCAR"), cut=16.5), log=_quiet())
    assert [g.layers_per_repeat for g in grains] == [10, 10, 10]


def test_a_crystal_with_two_atoms_in_the_primitive_cell():
    slab = surface(bulk("NiAl", "cesiumchloride", a=2.88), (3, 1, 0), 24, vacuum=12.5, periodic=True)
    (grain,) = find_grain_bulk_cells(slab, log=_quiet())
    assert sorted(grain.motif_symbols) == ["Al", "Ni"]
    assert abs(abs(np.linalg.det(grain.primitive_cell)) - 2.88 ** 3) < 1e-3
    assert abs(grain.layer_spacing - 2.88 / np.sqrt(10)) < 1e-3
    assert grain.bulk_cell.get_chemical_formula() == "Al10Ni10"
    # B2: every atom has 8 nearest neighbours of the other species
    cell = grain.bulk_cell
    i, j = neighbor_list("ij", cell, 1.1 * 2.88 * np.sqrt(3) / 2)
    symbols = np.array(cell.get_chemical_symbols())
    assert np.all(np.bincount(i, minlength=len(cell)) == 8)
    assert np.all(symbols[i] != symbols[j])


def test_grains_without_crystal_interior_raise_a_clear_error():
    slab = _slab(_stock("Ni_S5_310.POSCAR"), cut=0.0)
    with pytest.raises(RuntimeError, match="no grain has a crystal interior"):
        find_grain_bulk_cells(slab, defect_site_distance_cutoff=17.0, log=_quiet())
