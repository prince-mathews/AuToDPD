"""Symmetry operations of an interface, on small hand-built point sets whose symmetry is known."""

import numpy as np
import pytest

from autodpd.odyssey.defect_symmetry import (PeriodicMatcher, describe_repeats, find_operations, find_translations,
                                          inplane_lattice_basis, translations_from_repeats)

CELL = np.diag([20.0, 4.0, 4.0])  # normal along x; in-plane period 4 x 4
N_HAT = np.array([1.0, 0.0, 0.0])


def _operations(points):
    coords = np.array(points, dtype=float)
    matcher = PeriodicMatcher(coords, CELL, 0.05)
    basis = inplane_lattice_basis(CELL, N_HAT)
    dx = (coords[:, 0] + 10) % 20 - 10  # signed distance from the plane x = 0
    translations = find_translations(matcher, coords, N_HAT, basis)
    return find_operations(matcher, coords, list(range(len(coords))), dx, N_HAT, basis, translations)


def _twin(points):
    return next((name for name, swaps, _ in _operations(points) if swaps), None)


# one side (x > 0) of a little "bicrystal"; the other side is made from it in each test
SIDE = [(1.0, 0.0, 0.0), (2.0, 1.0, 1.3)]


def test_a_pure_mirror_is_found():
    points = SIDE + [(-x, y, z) for x, y, z in SIDE]
    assert _twin(points) == "mirror"


def test_a_mirror_followed_by_an_in_plane_shift_is_found_and_reported_with_its_shift():
    # the other side is the mirror image shifted by half the in-plane period along y (a glide);
    # applying it twice is a shift by a whole period, so it is a symmetry
    points = SIDE + [(-x, y + 2.0, z) for x, y, z in SIDE]
    twin = _twin(points)
    assert twin.startswith("mirror + in-plane shift")
    assert "2.000" in twin


def test_an_asymmetric_interface_has_no_twin_operation():
    points = SIDE + [(-1.0, 0.5, 2.0), (-2.5, 3.0, 0.7)]
    assert _twin(points) is None


def test_every_operation_maps_the_atoms_one_to_one():
    points = SIDE + [(-x, y, z) for x, y, z in SIDE]
    for _, _, atom_map in _operations(points):
        assert sorted(atom_map.values()) == sorted(atom_map)


def _repeated(n1, n2):
    """A structure of n1 x n2 copies of one unit along y and z."""
    unit = SIDE + [(-x, y, z) for x, y, z in SIDE]
    cell = np.diag([20.0, 4.0 * n1, 4.0 * n2])
    coords = np.array([(x, y + 4.0 * i, z + 4.0 * j) for i in range(n1) for j in range(n2) for x, y, z in unit])
    return coords, cell


@pytest.mark.parametrize("n1, n2", [(1, 1), (2, 1), (1, 3), (2, 3)])
def test_the_repeats_of_the_unit_are_found(n1, n2):
    coords, cell = _repeated(n1, n2)
    matcher = PeriodicMatcher(coords, cell, 0.05)
    basis = inplane_lattice_basis(cell, N_HAT)
    translations = find_translations(matcher, coords, N_HAT, basis)
    assert len(translations) == n1 * n2 and np.allclose(translations[0], 0)
    grid, _ = describe_repeats(translations, basis)
    lengths = [np.linalg.norm(b) for b in basis]
    counts = {round(lengths[0], 3): grid[0], round(lengths[1], 3): grid[1]}
    assert counts[round(4.0 * n1, 3)] * counts[round(4.0 * n2, 3)] == n1 * n2


def test_given_repeats_are_checked_and_a_wrong_one_is_named():
    coords, cell = _repeated(2, 1)
    matcher = PeriodicMatcher(coords, cell, 0.05)
    basis = inplane_lattice_basis(cell, N_HAT)
    along_y = 0 if abs(basis[0][1]) > 1e-9 else 1
    right = [1, 1]
    right[along_y] = 2
    assert len(translations_from_repeats(matcher, coords, basis, tuple(right))) == 2
    wrong = [1, 1]
    wrong[1 - along_y] = 2  # there is no repeat along z
    with pytest.raises(ValueError, match="does not map the structure onto itself"):
        translations_from_repeats(matcher, coords, basis, tuple(wrong))


def test_matching_works_through_the_boundaries_of_a_sheared_cell():
    cell = np.array([[10.0, 0, 0], [3.0, 10.0, 0], [0, 0, 10.0]])
    coords = np.array([[0.1, 0.1, 0.1], [5.0, 5.0, 5.0]])
    matcher = PeriodicMatcher(coords, cell, 0.05)
    shifted = coords + cell[1] - cell[0]  # the same atoms, one cell over
    assert matcher.match(shifted).tolist() == [0, 1]
    assert matcher.match(coords + [0.5, 0, 0]).tolist() == [-1, -1]
