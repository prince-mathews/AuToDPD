from pathlib import Path

import numpy as np
import pytest
from ase.io import read

from autodpd.odyssey.defect_cell_reduction import defect_area, reduce_defect_cell
from autodpd.odyssey.defect_symmetry import PeriodicMatcher
from autodpd.odyssey.site_identification import identify_defect_sites

DATA_DIR = Path(__file__).parent / "data"
STOCK = ["Ni_S5_310.POSCAR", "Ni_S9_-11-4.POSCAR"]


def _stock(fname):
    return read(DATA_DIR / fname, format="vasp")


def _geometry(atoms):
    _, _, geometry = identify_defect_sites(coords=atoms.positions, lattice=np.array(atoms.cell), return_geometry=True)
    return geometry


def _same_structure(a, b, tol=1e-3):
    """Every atom of `a` sits on an atom of `b` with the same symbol, one to one (same cell)."""
    assert len(a) == len(b)
    matched = PeriodicMatcher(b.positions, np.array(b.cell), tol).match(a.positions)
    assert np.all(matched >= 0) and len(set(matched.tolist())) == len(a)
    assert np.array(b.get_chemical_symbols())[matched].tolist() == a.get_chemical_symbols()


def _quiet(**kwargs):
    return dict(log=lambda msg: None, **kwargs)


@pytest.mark.parametrize("fname", STOCK)
@pytest.mark.parametrize("rep", [(1, 2, 2), (2, 2, 2), (1, 3, 1), (1, 1, 5)])
def test_a_repeated_cell_reduces_to_the_stock_cell(fname, rep):
    stock = _stock(fname)
    reduced = reduce_defect_cell(stock.repeat(rep), **_quiet())
    assert np.allclose(np.array(reduced.cell), np.array(stock.cell), atol=1e-6)
    _same_structure(reduced, stock)
    info = reduced.info["cell_reduction"]
    assert info["copies"] == np.prod(rep)
    assert info["copies_in_plane"] == rep[1] * rep[2] and info["copies_along_normal"] == rep[0]
    assert info["normal_axis"] == 0


def test_more_than_twelve_repeats_are_found():
    stock = _stock("Ni_S5_310.POSCAR")
    reduced = reduce_defect_cell(stock.repeat((1, 16, 1)), **_quiet())
    assert len(reduced) == len(stock) and reduced.info["cell_reduction"]["copies"] == 16


def test_the_stock_cell_is_already_the_smallest():
    stock = _stock("Ni_S9_-11-4.POSCAR")
    messages = []
    reduced = reduce_defect_cell(stock, log=messages.append)
    assert np.allclose(np.array(reduced.cell), np.array(stock.cell))
    _same_structure(reduced, stock)
    assert any("already the smallest cell" in m for m in messages)


def test_a_sheared_noisy_cell_gives_back_a_cell_with_the_interface_on_a_face():
    stock = _stock("Ni_S5_310.POSCAR")
    atoms = stock.repeat((1, 2, 2))
    atoms.rattle(0.01, seed=1)
    cell = np.array(atoms.cell)
    cell[0] = cell[0] + cell[1]  # same lattice, the normal axis tilted into the plane
    atoms.set_cell(cell, scale_atoms=False)
    atoms.wrap()
    reduced = reduce_defect_cell(atoms, tol=0.1, **_quiet())
    assert len(reduced) == len(stock)
    assert np.allclose(np.array(reduced.cell), np.array(stock.cell), atol=1e-6)
    _same_structure(reduced, stock, tol=0.1)


def test_a_cell_with_only_one_vector_in_the_interface_plane_is_reduced_onto_a_face():
    stock = _stock("Ni_S5_310.POSCAR")
    atoms = stock.repeat((1, 2, 1))
    cell = np.array(atoms.cell)
    cell[1] = cell[1] + cell[0]  # only a3 lies in the interface plane now; same lattice
    atoms.set_cell(cell, scale_atoms=False)
    atoms.wrap()
    reduced = reduce_defect_cell(atoms, **_quiet())
    assert len(reduced) == len(stock)
    n_hat = np.array([1.0, 0.0, 0.0])
    rows = np.array(reduced.cell)
    assert np.sum(np.abs(rows @ n_hat) < 1e-6) == 2  # two cell vectors in the interface plane
    assert np.isclose(reduced.info["cell_reduction"]["defect_area"], defect_area(stock.cell, _geometry(stock)))


def test_normal_axis_given_gives_the_same_cell():
    stock = _stock("Ni_S5_310.POSCAR")
    found = reduce_defect_cell(stock.repeat((1, 2, 2)), **_quiet())
    given = reduce_defect_cell(stock.repeat((1, 2, 2)), normal_axis="x", **_quiet())
    assert np.allclose(np.array(found.cell), np.array(given.cell))
    with pytest.raises(ValueError, match="normal_axis"):
        reduce_defect_cell(stock, normal_axis="w", **_quiet())


def test_species_count():
    stock = _stock("Ni_S9_-11-4.POSCAR")
    stock[7].symbol = "Nb"
    reduced = reduce_defect_cell(stock.repeat((1, 2, 1)), **_quiet())
    assert reduced.get_chemical_symbols().count("Nb") == 1
    _same_structure(reduced, stock)

    # one solute in only one of the copies: the copies differ, so nothing can be removed
    atoms = _stock("Ni_S9_-11-4.POSCAR").repeat((1, 2, 1))
    atoms[7].symbol = "Nb"
    reduced = reduce_defect_cell(atoms, **_quiet())
    assert len(reduced) == len(atoms) and reduced.info["cell_reduction"]["copies"] == 1


@pytest.mark.parametrize("fname", STOCK)
def test_defect_area_is_one_interface_plane_of_the_cell(fname):
    stock = _stock(fname)
    area = defect_area(stock.cell, _geometry(stock))
    assert np.isclose(area, stock.cell[1, 1] * stock.cell[2, 2])  # orthogonal cell, normal along x
    repeated = stock.repeat((2, 2, 3))
    assert np.isclose(defect_area(repeated.cell, _geometry(repeated)), 6 * area)  # 2 x 3 in the plane


def test_defect_area_does_not_depend_on_how_the_cell_vectors_are_chosen():
    stock = _stock("Ni_S5_310.POSCAR")
    atoms = stock.copy()
    cell = np.array(atoms.cell)
    cell[0] = cell[0] + cell[1] + cell[2]  # tilted normal axis, same lattice
    atoms.set_cell(cell, scale_atoms=False)
    atoms.wrap()
    assert np.isclose(defect_area(atoms.cell, _geometry(atoms)), stock.cell[1, 1] * stock.cell[2, 2])


def test_defect_area_needs_the_geometry():
    with pytest.raises(ValueError, match="geometry"):
        defect_area(np.eye(3), None)


@pytest.mark.parametrize("fname, n_reduced, normal_axis", [
    ("S5_310_gb_code.POSCAR", 120, 0), ("S17.POSCAR", 476, 1),
    ("S5_310_reduced.POSCAR", 120, 0), ("Ni_S5_210_minimal.POSCAR", 80, 0),
])
def test_user_cells_reduce_with_the_normal_kept_on_its_axis(fname, n_reduced, normal_axis):
    atoms = _stock(fname)
    reduced = reduce_defect_cell(atoms, **_quiet())
    assert len(reduced) == n_reduced and reduced.info["cell_reduction"]["normal_axis"] == normal_axis
    # the area of one interface plane is the same before and after: only in-plane repeats were removed here
    copies_in_plane = reduced.info["cell_reduction"]["copies_in_plane"]
    assert np.isclose(defect_area(atoms.cell, _geometry(atoms)), copies_in_plane * reduced.info["cell_reduction"]["defect_area"])


def test_the_gb_code_cell_reduces_to_the_hand_reduced_cell():
    reduced = reduce_defect_cell(_stock("S5_310_gb_code.POSCAR"), **_quiet())
    expected = _stock("S5_310_reduced.POSCAR")
    assert np.allclose(np.array(reduced.cell), np.array(expected.cell), atol=1e-6)
    _same_structure(reduced, expected)


@pytest.mark.parametrize("fname", ["Ni_S5_310.POSCAR", "Ni_S9_-11-4.POSCAR", "S17.POSCAR", "Ni_S5_210_minimal.POSCAR"])
def test_defect_area_equals_the_cross_product_of_the_in_plane_cell_vectors(fname):
    atoms = _stock(fname)
    geometry = _geometry(atoms)
    cell, n_hat = np.array(atoms.cell), np.array(geometry["n_hat"])
    inplane = [v for v in cell if abs(v @ n_hat) < 1e-6 * np.linalg.norm(v)]
    assert len(inplane) == 2
    assert np.isclose(defect_area(cell, geometry), np.linalg.norm(np.cross(*inplane)))
