from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

from autodpd.odyssey.site_identification import identify_defect_sites

DATA_DIR = Path(__file__).parent / "data"

KNOWN_INDICES_CASES = [
    ("Ni_S9_-11-4.POSCAR", {66, 37, 104, 74, 64, 90, 99, 78, 58, 85, 41, 25, 1, 39, 45, 14, 7, 27}),
    ("Ni_S5_310.POSCAR", {60, 17, 63, 75, 106, 89, 103, 83, 66, 80}),
]


def _atoms_near_the_middle_plane(fname, cutoff):
    """The atoms within `cutoff` of the interface in the middle of these cells (at x = Lx / 2), from the file."""
    structure = read(DATA_DIR / fname)
    x = structure.positions[:, 0] % structure.cell[0, 0]
    return set(np.flatnonzero(np.abs(x - structure.cell[0, 0] / 2) <= cutoff).tolist())


def test_identify_defect_sites_matches_known_interface_indices():
    for fname, known_indices in KNOWN_INDICES_CASES:
        labels, planes = identify_defect_sites(
            path=str(DATA_DIR / fname), defect_site_distance_cutoff=5.0, interface_order="descending"
        )
        interface0 = {v for k, v in labels.items() if k.startswith("0-")}
        assert interface0 >= known_indices, (
            f"{fname}: interface 0 {sorted(interface0)} does not contain known indices "
            f"{sorted(known_indices)} (planes={[round(p, 3) for p in planes]})"
        )
        assert interface0 == _atoms_near_the_middle_plane(fname, 5.0), f"{fname}: and no atom farther away"


@pytest.mark.parametrize("normal_axis", [0, 1, 2])
def test_identify_defect_sites_finds_the_interface_along_any_axis(normal_axis):
    """The fixture's real interface normal is along x (axis 0). Permuting the
    coordinate/lattice axes so the interface normal instead lies along y or z must
    not change which atoms get detected -- auto-detection has to
    actually search, not just assume x."""
    fname = "Ni_S9_-11-4.POSCAR"
    _, known_indices = next(c for c in KNOWN_INDICES_CASES if c[0] == fname)

    lines = (DATA_DIR / fname).read_text().splitlines()
    lattice = np.array([[float(v) for v in lines[i].split()] for i in range(2, 5)])
    natoms = int(lines[6].split()[0])
    coords = np.array([[float(v) for v in l.split()] for l in lines[8 : 8 + natoms]])

    # swap axis 0 (the real interface normal) with `normal_axis`, moving the interface normal there
    perm = [0, 1, 2]
    perm[0], perm[normal_axis] = perm[normal_axis], perm[0]
    coords_perm = coords[:, perm]
    lattice_perm = lattice[np.ix_(perm, perm)]

    labels, planes = identify_defect_sites(
        coords=coords_perm, lattice=lattice_perm, defect_site_distance_cutoff=5.0, interface_order="descending",
    )
    assert len(planes) == 2
    interface0 = {v for k, v in labels.items() if k.startswith("0-")}
    assert interface0 >= known_indices, (
        f"normal_axis={normal_axis}: interface 0 {sorted(interface0)} does not contain known indices "
        f"{sorted(known_indices)} (planes={[round(p, 3) for p in planes]})"
    )
    assert interface0 == _atoms_near_the_middle_plane(fname, 5.0)


SHEAR_CASES = [
    # rows: new cell vectors as integer combinations of the original ones (det = 1,
    # so the periodic lattice -- hence the physical structure -- is unchanged)
    [[1, 0, 0], [1, 1, 0], [0, 0, 1]],
    [[1, 0, 0], [0, 1, 0], [1, 0, 1]],
    [[1, 0, 0], [1, 1, 0], [1, 1, 1]],
    [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
]


@pytest.mark.parametrize("T", SHEAR_CASES)
@pytest.mark.parametrize("fname", [c[0] for c in KNOWN_INDICES_CASES])
def test_identify_defect_sites_is_independent_of_cell_shear(fname, T):
    """Re-describing the same crystal with a sheared (non-orthogonal) supercell
    leaves the atoms where they are, so the detected sites must be identical."""
    _, known_indices = next(c for c in KNOWN_INDICES_CASES if c[0] == fname)
    lines = (DATA_DIR / fname).read_text().splitlines()
    lattice = np.array([[float(v) for v in lines[i].split()] for i in range(2, 5)])
    natoms = int(lines[6].split()[0])
    coords = np.array([[float(v) for v in l.split()] for l in lines[8 : 8 + natoms]])

    ref_labels, ref_planes = identify_defect_sites(
        coords=coords, lattice=lattice, defect_site_distance_cutoff=5.0, interface_order="descending"
    )
    labels, planes = identify_defect_sites(
        coords=coords, lattice=np.array(T) @ lattice, defect_site_distance_cutoff=5.0, interface_order="descending"
    )
    assert len(planes) == len(ref_planes)
    assert labels == ref_labels
    assert {v for k, v in labels.items() if k.startswith("0-")} >= known_indices


def test_identify_defect_sites_explicit_normal_matches_search():
    fname = "Ni_S9_-11-4.POSCAR"
    ref = identify_defect_sites(path=str(DATA_DIR / fname), interface_order="descending")
    assert identify_defect_sites(path=str(DATA_DIR / fname), interface_order="descending", normal=(1, 0, 0)) == ref


def test_identify_defect_sites_vacuum_safe():
    """Inserting vacuum at one of a symmetric bicrystal's two periodic GB
    planes turns it into two free surfaces, leaving only the other, real
    internal GB -- which must still be detected, at its shifted position,
    and the introduced free surfaces must be reported as surfaces, not as a GB."""
    import numpy as np

    labels, planes = identify_defect_sites(
        path=str(DATA_DIR / "Ni_S9_-11-4.POSCAR"), defect_site_distance_cutoff=5.0, interface_order="descending"
    )
    assert len(planes) == 2  # the two periodic interface planes of the bicrystal, confirmed ~Lx/2 apart

    lines = (DATA_DIR / "Ni_S9_-11-4.POSCAR").read_text().splitlines()
    lattice = np.array([[float(v) for v in lines[i].split()] for i in range(2, 5)])
    natoms = int(lines[6].split()[0])
    coords = np.array([[float(v) for v in l.split()] for l in lines[8 : 8 + natoms]])

    # Vacuum is opened at the x=0 (mod Lx) plane: translating every atom by
    # +vacuum/2 while only growing the cell by `vacuum` leaves a `vacuum`-wide
    # empty gap spanning the old wraparound point, i.e. exactly at that plane.
    vacuum = 20.0
    lattice_vac = lattice.copy()
    lattice_vac[0, 0] += vacuum
    coords_vac = coords.copy()
    coords_vac[:, 0] += vacuum / 2

    labels_vac, planes_vac, geometry = identify_defect_sites(
        coords=coords_vac, lattice=lattice_vac, defect_site_distance_cutoff=5.0, interface_order="descending",
        return_geometry=True)
    kinds = {key: info["kind"] for key, info in geometry["interfaces"].items()}
    defects = [geometry["interfaces"][key]["plane"] for key, kind in kinds.items() if kind == "defect"]
    assert len(defects) == 1, (
        "vacuum should remove exactly the plane it was inserted at, leaving only the other, "
        f"real internal GB (got {len(defects)} defect planes: {defects})"
    )
    surviving_plane_before_vacuum = min(p for p in planes if p > 0)  # the plane NOT at x=0
    assert defects[0] == pytest.approx(surviving_plane_before_vacuum + vacuum / 2, abs=0.01)
    # the two faces of the vacuum are surfaces, on the outermost atomic layers
    surfaces = sorted(geometry["interfaces"][key]["plane"] for key, kind in kinds.items() if kind == "surface")
    assert len(surfaces) == 2 and len(geometry["vacuum"]) == 1
    x = coords_vac[:, 0]
    assert surfaces == pytest.approx([x.min(), x.max()], abs=1e-6)
    assert geometry["vacuum"][0]["width"] == pytest.approx(lattice_vac[0, 0] - (x.max() - x.min()), abs=1e-6)


# -- labels, repeats and symmetry ----------------------------------------------------------------------

import hashlib  # noqa: E402
import itertools  # noqa: E402

from ase.io import read  # noqa: E402

from autodpd.odyssey.sites import canonicalize, symmetry_permutations  # noqa: E402

# Fingerprints of the labels of the two test GBs (label -> atom index). A checkpoint stores site
# positions, so these labels must not change; they are the ones the code gave before repeated cells
# and the symmetry search were handled.
STOCK_LABELS = {"Ni_S5_310.POSCAR": "91b18b14ebba357c06c1629916f5815e",
                "Ni_S9_-11-4.POSCAR": "fe717c2a8c1f2292cdf9ea507611983b"}


@pytest.mark.parametrize("fname", sorted(STOCK_LABELS))
def test_the_labels_of_a_single_interface_unit_are_unchanged(fname):
    labels, _, geometry = identify_defect_sites(path=str(DATA_DIR / fname), return_geometry=True)
    assert hashlib.md5(repr(sorted(labels.items())).encode()).hexdigest() == STOCK_LABELS[fname]
    assert geometry["repeats"] == (1, 1) and len(geometry["translations"]) == 1
    assert all(b["twin_operation"] == "mirror" for b in geometry["interfaces"].values())
    assert geometry["detection"] == "mirror"


def _interface0(fname, rep, **kwargs):
    structure = read(DATA_DIR / fname, format="vasp").repeat(rep)
    labels, _, geometry = identify_defect_sites(coords=structure.positions, lattice=np.array(structure.cell),
                                                return_geometry=True, **kwargs)
    sites = [label for label in labels if label.startswith("0-")]
    return structure, labels, sites, geometry


@pytest.mark.parametrize("fname", sorted(STOCK_LABELS))
@pytest.mark.parametrize("rep", [(1, 2, 1), (1, 1, 2), (1, 2, 2)])
def test_a_repeated_cell_keeps_every_atom_and_counts_each_configuration_once(fname, rep):
    _, _, base_sites, base_geometry = _interface0(fname, (1, 1, 1))
    _, labels, sites, geometry = _interface0(fname, rep)
    n_copies = rep[1] * rep[2]

    assert len(sites) == n_copies * len(base_sites), "every atom near the interface is a site"
    assert len(geometry["translations"]) == n_copies
    assert sorted(geometry["repeats"]) == sorted(rep[1:])
    assert all(":" in label for label in sites)
    assert {label.split(":")[0] for label in sites} == set(base_sites), "one site type per site of the interface unit"

    perms = symmetry_permutations(sites, geometry)
    base_perms = symmetry_permutations(base_sites, base_geometry)
    for n in (1, 2):
        kept = {canonicalize(frozenset(c), perms) for c in itertools.combinations(range(len(sites)), n)}
        assert all(len(c) == n for c in kept), "a configuration never changes size"
        if n == 1:  # one site of each type, and as many as the interface unit itself has
            base_kept = {canonicalize(frozenset(c), base_perms) for c in itertools.combinations(range(len(base_sites)), 1)}
            assert len(kept) == len(base_kept)


def test_only_configurations_with_the_same_geometry_are_counted_as_one():
    """Soundness: configurations the symmetry makes equivalent have the same distances to the plane and
    between their solutes (what the energy of an equivalent arrangement must share)."""
    structure, labels, sites, geometry = _interface0("Ni_S5_310.POSCAR", (1, 1, 2))
    perms = symmetry_permutations(sites, geometry)
    cell = np.array(structure.cell)
    inverse = np.linalg.inv(cell)
    n_hat, period = np.array(geometry["n_hat"]), geometry["period"]
    plane = geometry["interfaces"]["0"]["plane"]
    positions = structure.positions[[labels[s] for s in sites]]
    distance_to_plane = np.abs(((positions @ n_hat) % period - plane + period / 2) % period - period / 2)

    def shape(c):
        i, j = sorted(c)
        d = (positions[i] - positions[j]) @ inverse
        d -= np.round(d)
        return (tuple(sorted((round(distance_to_plane[i], 2), round(distance_to_plane[j], 2)))),
                round(float(np.linalg.norm(d @ cell)), 2))

    shape_of = {}
    for c in itertools.combinations(range(len(sites)), 2):
        assert shape_of.setdefault(canonicalize(frozenset(c), perms), shape(c)) == shape(c)


def test_given_repeats_must_be_symmetries_of_the_structure():
    _, _, sites, geometry = _interface0("Ni_S5_310.POSCAR", (1, 1, 2))
    # the cell was doubled along z (3.518 A -> 7.036 A): that in-plane cell vector holds the 2 repeats
    right = tuple(2 if abs(np.linalg.norm(v) - 7.036) < 0.01 else 1 for v in geometry["cell_inplane_vectors"])
    assert sorted(right) == [1, 2]
    _, _, same_sites, same_geometry = _interface0("Ni_S5_310.POSCAR", (1, 1, 2), repeats=right)
    assert same_sites == sites and len(same_geometry["translations"]) == 2
    with pytest.raises(ValueError, match="does not map the structure onto itself"):
        _interface0("Ni_S5_310.POSCAR", (1, 1, 2), repeats=right[::-1])


# -- interfaces without a mirror relation ---------------------------------------------------------------

def asymmetric_bicrystal(a=3.52):
    """A (100)-oriented and a (110)-oriented Ni grain stacked along x (grain B strained ~6 % along y to
    fit): two asymmetric interfaces, with no mirror relation between the two sides of either.
    Returns the structure and, per interface, the positions (along x) of the last layer of one grain and
    the first of the other."""
    from ase import Atoms
    from ase.lattice.cubic import FaceCenteredCubic

    grain_a = FaceCenteredCubic(directions=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], size=(6, 3, 1), symbol="Ni",
                                latticeconstant=a)
    grain_b = FaceCenteredCubic(directions=[[1, 1, 0], [-1, 1, 0], [0, 0, 1]], size=(8, 4, 1), symbol="Ni",
                                latticeconstant=a)
    length_a, length_b = grain_a.cell[0, 0], grain_b.cell[0, 0]
    gap = 0.5 * (a / 2 + a / (2 * np.sqrt(2)))
    positions_b = grain_b.positions * [1, grain_a.cell[1, 1] / grain_b.cell[1, 1], 1] + [length_a + gap, 0, 0]
    cell = np.diag([length_a + length_b + 2 * gap, grain_a.cell[1, 1], grain_a.cell[2, 2]])
    structure = Atoms("Ni" * (len(grain_a) + len(grain_b)), positions=np.vstack([grain_a.positions, positions_b]),
                      cell=cell, pbc=True)
    xa, xb = grain_a.positions[:, 0], positions_b[:, 0]
    return structure, [(xa.max(), xb.min()), (xb.max(), cell[0, 0] + xa.min())]


def test_an_asymmetric_interface_is_not_found_by_mirror_symmetry():
    structure, _ = asymmetric_bicrystal()
    labels, planes = identify_defect_sites(coords=structure.positions, lattice=np.array(structure.cell), detection="mirror")
    assert labels == {} and planes == []


@pytest.mark.parametrize("detection", ["auto", "anomaly"])
def test_an_asymmetric_interface_is_found_by_its_coordination_anomaly(detection):
    structure, interfaces = asymmetric_bicrystal()
    cell = np.array(structure.cell)
    labels, planes, geometry = identify_defect_sites(coords=structure.positions, lattice=cell, detection=detection,
                                                     return_geometry=True)
    assert geometry["detection"] == "anomaly" and geometry["normal_hkl"] == (1, 0, 0)
    assert len(planes) == 2, "one plane per interface"
    for low, high in interfaces:  # each plane lies between the two grains of its interface
        assert any(low < p < high or low < p + cell[0, 0] < high for p in planes)
    for interface in geometry["interfaces"].values():
        assert interface["twin_operation"] is None, "nothing swaps two different grains"


def test_detection_must_be_a_known_mode():
    with pytest.raises(ValueError, match="detection"):
        identify_defect_sites(path=str(DATA_DIR / "Ni_S5_310.POSCAR"), detection="symmetric")


# Structures with wide interfaces (several anomalous layers) in a crystal whose layer profile is
# mirror-symmetric at every layer: each interface must still be found once, not as 3-4 planes.
WIDE_INTERFACES = [  # file, normal (hkl), plane positions [A], repeats in the plane, sites per interface
    ("S5_310_reduced.POSCAR", (1, 0, 0), [0.0, 33.375], (1, 1), 17),
    ("S5_310_gb_code.POSCAR", (1, 0, 0), [0.0, 33.375], (1, 2), 34),
    ("S17.POSCAR", (0, 1, 0), [0.0, 101.536], (1, 2), 46),
    ("Ni_S5_210_minimal.POSCAR", (1, 0, 0), [0.0, 31.859], (1, 1), 13),
    ("Mg_S7.POSCAR", (1, 0, 0), [0.0, 41.543], (1, 1), 19),
]


@pytest.mark.parametrize("fname, hkl, expected_planes, repeats, per_interface", WIDE_INTERFACES)
def test_a_wide_interface_is_found_once(fname, hkl, expected_planes, repeats, per_interface):
    structure = read(DATA_DIR / fname, format="vasp")
    labels, planes, geometry = identify_defect_sites(coords=structure.positions, lattice=np.array(structure.cell),
                                                     return_geometry=True)
    assert tuple(geometry["normal_hkl"]) == hkl
    assert np.allclose(sorted(planes), expected_planes, atol=1e-3)
    assert tuple(geometry["repeats"]) == repeats
    assert len(set(labels.values())) == len(labels)  # no atom is a site of two interfaces
    per = Counter(label.split("-")[0] for label in labels)
    assert per == {"0": per_interface, "1": per_interface}
    assert all(b["twin_operation"] == "mirror" for b in geometry["interfaces"].values())


@pytest.mark.parametrize("detection", ["auto", "mirror", "anomaly"])
def test_a_short_period_direction_whose_windows_hold_most_atoms_is_not_taken_for_the_normal(detection):
    # Mg Sigma 7: along (0, 1, 0) the period is 8.4 A, so the plane windows hold 72 % of the atoms and with them
    # every anomalous atom; along the true normal (1, 0, 0) they hold 4 %, with a share of the anomalous atoms
    # (the interface is wider than the window). The second localizes them, the first does not.
    labels, planes, geometry = identify_defect_sites(path=str(DATA_DIR / "Mg_S7.POSCAR"), detection=detection,
                                                     return_geometry=True)
    assert tuple(geometry["normal_hkl"]) == (1, 0, 0)
    assert np.allclose(sorted(planes), [0.0, 41.543], atol=1e-3)
