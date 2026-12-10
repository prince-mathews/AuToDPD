"""The smallest cell of a planar-defect supercell, and the defect area of a cell.

`reduce_defect_cell(structure)` finds every pure translation that maps the structure onto itself
(repeats of the interface unit in the plane, and repeats along the normal when the cell holds more
than one pair of interfaces) and returns the smallest cell of the same defect. The interface normal is
found from the atoms (`identify_defect_sites`), and the reduced cell is built so that the interface lies on
a cell face: two cell vectors in the interface plane and the third out of it, on the same axis as the
input cell vector that is most out of the plane (e.g. x stays the normal axis). Nothing is
assumed about the cell shape. The result is checked by rebuilding the original cell from it.

    from autodpd.odyssey.defect_cell_reduction import reduce_defect_cell
    reduced = reduce_defect_cell(structure)                # ase.Atoms, pyiron Atoms or pymatgen Structure
    reduced = reduce_defect_cell(structure, normal_axis="x")   # interface plane = the plane of the other two vectors

The reduced cell is a different simulation cell: relax the clean defect on it (and repeat it as
wanted) before using it in a search, so the clean-defect reference energy belongs to the same cell.

`defect_area(cell, geometry)` is the area of one interface plane in a cell [A^2]: the cell volume divided by
the spacing of the interface planes along the normal. It holds for any cell shape and orientation; for a
cell with two vectors in the plane it equals the area spanned by those two vectors.
"""

from fractions import Fraction
from itertools import product

import numpy as np

from .defect_symmetry import PeriodicMatcher, inplane_lattice_basis
from .site_identification import identify_defect_sites

_AXES = {"x": 0, "y": 1, "z": 2, "a": 0, "b": 1, "c": 2, 0: 0, 1: 1, 2: 2}


def defect_area(cell, geometry):
    """Area of one interface plane in `cell` [A^2], from the geometry returned by
    `identify_defect_sites(..., return_geometry=True)` for that cell: cell volume / spacing of the
    interface planes along the normal ("period"). One interface, not the sum of the two in a periodic
    bicrystal."""
    if not geometry or "period" not in geometry:
        raise ValueError("defect_area needs the geometry from identify_defect_sites(..., return_geometry=True) "
                                                                                    "of this cell")
    return float(abs(np.linalg.det(np.asarray(cell, dtype=float))) / geometry["period"])


def _read_structure(structure):
    """cell, Cartesian positions and chemical symbols of an ase/pyiron Atoms or pymatgen Structure."""
    if hasattr(structure, "get_scaled_positions"):  # ase, pyiron
        cell = np.array(structure.get_cell(), dtype=float)
        frac = np.array(structure.get_scaled_positions(wrap=True), dtype=float)
        symbols = np.array(structure.get_chemical_symbols())
    elif hasattr(structure, "lattice") and hasattr(structure, "frac_coords"):  # pymatgen
        cell = np.array(structure.lattice.matrix, dtype=float)
        frac = np.array(structure.frac_coords, dtype=float) % 1.0
        symbols = np.array([site.specie.symbol for site in structure])
    else:
        raise TypeError(f"expected an ase/pyiron Atoms or a pymatgen Structure, got {type(structure).__name__}")
    if len(symbols) == 0:
        raise ValueError("the structure has no atoms")
    return cell, frac @ cell, symbols


def _unit_vector_with_one(hkl):
    """Integer uvw with hkl . uvw = 1 (extended Euclid); hkl must have gcd 1."""
    def ext_gcd(a, b):
        if b == 0:
            return (abs(a), (1 if a >= 0 else -1), 0)
        g, x, y = ext_gcd(b, a % b)
        return g, y, x - (a // b) * y

    h, k, l = (int(v) for v in hkl)
    g1, x1, y1 = ext_gcd(h, k)                # x1 h + y1 k = g1
    g, x2, y2 = ext_gcd(g1, l)                # x2 g1 + y2 l = g
    if g != 1:
        raise ValueError(f"interface plane indices {tuple(hkl)} are not coprime")
    return np.array([x2 * x1, x2 * y1, y2])


def _plane(cell, structure_coords, normal_axis, defect_site_distance_cutoff, site_kwargs):
    """(hkl of the interface plane in the cell's lattice, unit normal, how it was found)."""
    if normal_axis is not None:
        if normal_axis not in _AXES:
            raise ValueError(f"normal_axis must be one of 'x', 'y', 'z' (or 0, 1, 2); got {normal_axis!r}")
        axis = _AXES[normal_axis]
        others = [i for i in range(3) if i != axis]
        n = np.cross(cell[others[0]], cell[others[1]])
        hkl = np.zeros(3, dtype=int)
        hkl[axis] = 1
        return hkl, n / np.linalg.norm(n), f"given: the plane of cell vectors a{others[0] + 1} and a{others[1] + 1}"
    labels, _, geometry = identify_defect_sites(coords=structure_coords, lattice=cell,
                                                defect_site_distance_cutoff=defect_site_distance_cutoff,
                                                return_geometry=True, **(site_kwargs or {}))
    if not labels:
        raise ValueError("no interface was found in the structure, so the interface plane is unknown; pass "
                         "normal_axis='x' (or 'y', 'z') for the cell vector out of the interface plane, or the "
                         "normal via site_kwargs={'normal': (h, k, l)}")
    hkl = np.array(geometry["normal_hkl"], dtype=int)
    return hkl, np.array(geometry["n_hat"], dtype=float), f"found ({geometry['detection']}), (hkl) = {tuple(hkl.tolist())}"


def _translations(coords, symbols, cell, tol):
    """Every pure translation (mod the cell's lattice) mapping each atom onto an atom of the same
    species, with the image of every atom under it. The zero translation comes first."""
    matcher = PeriodicMatcher(coords, cell, tol)
    species, counts = np.unique(symbols, return_counts=True)
    ref_species = species[np.argmin(counts)]          # fewest atoms -> fewest candidate shifts
    candidates = np.flatnonzero(symbols == ref_species)
    ref = candidates[0]
    rng = np.random.default_rng(0)
    sample = rng.choice(len(coords), size=min(16, len(coords)), replace=False)
    found = [(np.zeros(3), np.arange(len(coords)))]
    for j in candidates[1:]:
        shift = matcher.minimum_image(coords[j] - coords[ref])
        quick = matcher.match(coords[sample] + shift)   # most shifts fail on a few atoms already
        if np.any(quick < 0) or np.any(symbols[quick] != symbols[sample]):
            continue
        images = matcher.match(coords + shift)
        if np.any(images < 0) or np.any(symbols[images] != symbols) or len(np.unique(images)) != len(coords):
            continue
        found.append((shift, images))
    return found


def _snap(shifts, basis, n, tol):
    """Coordinates of the translations in `basis`, made exact: in a group of n translations each
    coordinate is a multiple of 1/n. Raises if a translation is not close to such a value."""
    coords = np.asarray(shifts) @ np.linalg.inv(basis)
    exact = np.round(coords * n) / n
    error = np.linalg.norm((coords - exact) @ basis, axis=1).max()
    if error > tol:
        raise RuntimeError(f"the {n} translations found do not form a lattice (off by {error:.3f} A); "
                           f"try a smaller tol")
    return np.mod(exact, 1.0)


def _primitive_inplane(inplane_fracs, b1, b2):
    """Two short vectors spanning the in-plane lattice generated by b1, b2 and the in-plane
    translations (given as fractions of b1, b2)."""
    n = len(inplane_fracs)
    target = np.linalg.norm(np.cross(b1, b2)) / n
    vectors = []
    for f in inplane_fracs:
        for i, j in product(range(-2, 3), repeat=2):
            v = (f[0] + i) * b1 + (f[1] + j) * b2
            if np.linalg.norm(v) > 1e-9:
                vectors.append(v)
    vectors.sort(key=lambda v: (round(float(np.linalg.norm(v)), 9), tuple(np.round(-v, 9))))
    p1 = vectors[0]
    p2 = next((v for v in vectors if abs(np.linalg.norm(np.cross(p1, v)) - target) < 1e-6 * target), None)
    if p2 is None:
        raise RuntimeError("could not build the in-plane cell from the translations found")
    while True:  # Lagrange-Gauss reduction: as short and as close to perpendicular as possible
        k = round(float(p2 @ p1 / (p1 @ p1)))
        if k == 0:
            break
        p2 = p2 - k * p1
        if np.linalg.norm(p2) < np.linalg.norm(p1):
            p1, p2 = p2, p1
    return p1, p2


def _orient(cell, p1, p2, p3, n_hat, normal_axis):
    """The new cell rows: p3 on the normal axis, p1/p2 on the other two axes, each assigned and
    signed to follow the input cell vectors, with the input cell's handedness."""
    axis = (int(np.argmax(np.abs(cell @ n_hat) / np.linalg.norm(cell, axis=1)))
            if normal_axis is None else _AXES[normal_axis])
    others = [i for i in range(3) if i != axis]
    unit = cell / np.linalg.norm(cell, axis=1)[:, None]

    def alignment(order):
        return sum(abs(unit[o] @ p) / np.linalg.norm(p) for o, p in zip(others, order))

    first, second = max([(p1, p2), (p2, p1)], key=alignment)
    rows = np.zeros((3, 3))
    for o, p in zip(others, (first, second)):
        rows[o] = p if unit[o] @ p >= 0 else -p
    rows[axis] = p3 if (p3 @ n_hat) * (cell[axis] @ n_hat) >= 0 else -p3
    if np.sign(np.linalg.det(rows)) != np.sign(np.linalg.det(cell)):
        weaker = min(others, key=lambda o: abs(unit[o] @ rows[o]) / np.linalg.norm(rows[o]))
        rows[weaker] = -rows[weaker]
    return rows, axis


def reduce_defect_cell(structure, tol=0.05, normal_axis=None, defect_site_distance_cutoff=5.0,
                       site_kwargs=None, log=print):
    """The smallest cell of the defect supercell `structure`, with the interface on a cell face.

    structure : ase.Atoms, pyiron Atoms or pymatgen Structure (not modified).
    tol : largest atom mismatch [A] for a shift to count as a symmetry (~1e-3 for ideal
        structures, 0.05-0.3 for relaxed ones).
    normal_axis : None finds the interface plane from the atoms, and the cell vector most out of it
        stays the normal axis. 'x'/'y'/'z' (or 0/1/2) instead says the interface plane is the plane of
        the other two cell vectors.
    defect_site_distance_cutoff, site_kwargs : passed to `identify_defect_sites` to find the interface plane
        (e.g. site_kwargs={'normal': (1, 1, 4)}).
    log : function receiving the summary lines (print by default).

    Returns an ase.Atoms (pyiron: `ase_to_pyiron`). `atoms.info["cell_reduction"]` holds the
    number of copies in the plane and along the normal, the normal axis and the defect area.
    Raises a RuntimeError if the reduced cell does not rebuild the original one.
    """
    from ase import Atoms
    from ase.build import make_supercell

    if tol <= 0:
        raise ValueError(f"tol must be positive; got {tol!r}")
    cell, coords, symbols = _read_structure(structure)
    hkl, n_hat, how = _plane(cell, coords, normal_axis, defect_site_distance_cutoff, site_kwargs)

    # the cell's own lattice in a basis with the interface on a face: b1, b2 in the plane, c3 one
    # plane spacing out of it
    b1, b2 = inplane_lattice_basis(cell, n_hat)
    c3 = _unit_vector_with_one(hkl).astype(float) @ cell
    c3 = c3 - np.round(np.linalg.lstsq(np.array([b1, b2]).T, c3 - (c3 @ n_hat) * n_hat, rcond=None)[0]) @ np.array([b1, b2])
    basis = np.array([b1, b2, c3])
    if abs(abs(np.linalg.det(basis)) - abs(np.linalg.det(cell))) > 1e-6 * abs(np.linalg.det(cell)):
        raise RuntimeError("could not express the cell's lattice with two vectors in the interface plane")

    found = _translations(coords, symbols, cell, tol)
    n = len(found)
    fracs = _snap([shift for shift, _ in found], basis, n, tol)

    # along the normal: copies of the pair of interfaces stacked in the cell
    heights = [Fraction(f[2]).limit_denominator(n) for f in fracs]
    k = max(h.denominator for h in heights)
    inplane = [f for f, h in zip(fracs, heights) if h == 0]
    if len(inplane) * k != n:
        raise RuntimeError(f"{n} translations found, but {len(inplane)} in the plane x {k} along the normal")
    p1, p2 = _primitive_inplane(inplane, b1, b2)
    step = next(f for f, h in zip(fracs, heights) if h == Fraction(1, k)) if k > 1 else np.array([0.0, 0.0, 1.0])
    p3 = step @ basis
    p3 = p3 - np.round(np.linalg.lstsq(np.array([p1, p2]).T, p3 - (p3 @ n_hat) * n_hat, rcond=None)[0]) @ np.array([p1, p2])
    new_cell, axis = _orient(cell, p1, p2, p3, n_hat, normal_axis)
    if abs(abs(np.linalg.det(new_cell)) * n - abs(np.linalg.det(cell))) > 1e-6 * abs(np.linalg.det(cell)):
        raise RuntimeError("the reduced cell does not have 1/n of the volume")

    # one atom per orbit of the translations, placed at the orbit's average (evens out
    # relaxation noise between the copies)
    orbit = np.array([images for _, images in found])                  # (n, N): image of atom i under t
    representative = orbit.min(axis=0)
    keep = np.flatnonzero(representative == np.arange(len(coords)))
    if len(keep) * n != len(coords):
        raise RuntimeError(f"{len(coords)} atoms do not split into {n} identical copies; check tol")
    shifts = np.array([shift for shift, _ in found])
    inverse_cell = np.linalg.inv(cell)
    positions = []
    for i in keep:
        copies = coords[orbit[:, i]] - shifts - coords[i]                # back onto atom i, up to a cell vector
        frac = copies @ inverse_cell
        positions.append(coords[i] + ((frac - np.round(frac)) @ cell).mean(axis=0))
    reduced = Atoms(symbols=list(symbols[keep]), positions=np.array(positions), cell=new_cell, pbc=True)
    reduced.wrap()

    # check: the reduced cell, repeated, must give back the original structure
    repeat = cell @ np.linalg.inv(new_cell)
    if np.abs(repeat - np.round(repeat)).max() > 1e-6:
        raise RuntimeError("the original cell is not a whole-number multiple of the reduced cell")
    rebuilt = make_supercell(reduced, np.round(repeat).astype(int), wrap=True)
    matcher = PeriodicMatcher(rebuilt.positions, cell, tol)
    matched = matcher.match(coords)
    mismatch = np.inf
    if np.all(matched >= 0) and len(np.unique(matched)) == len(coords):
        rebuilt_symbols = np.array(rebuilt.get_chemical_symbols())
        if np.all(rebuilt_symbols[matched] == symbols):
            diff = (coords - rebuilt.positions[matched]) @ inverse_cell
            mismatch = float(np.linalg.norm((diff - np.round(diff)) @ cell, axis=1).max())
    if not mismatch <= tol:
        raise RuntimeError("the reduced cell does not rebuild the original structure; check tol")

    area = float(abs(np.linalg.det(new_cell)) / abs(new_cell[axis] @ n_hat))
    names = "xyz"
    log(f"Interface plane {how}; normal along cell vector a{axis + 1} ({names[axis]})")
    if n == 1:
        log(f"The cell is already the smallest cell of this defect ({len(coords)} atoms)")
    else:
        log(f"Reduced {len(coords)} -> {len(keep)} atoms ({n} copies: {len(inplane)} in the interface plane x {k} "
            f"along the normal)")
    for i in range(3):
        log(f"  a{i + 1} = [{', '.join(f'{c:.3f}' for c in new_cell[i])}] A"
            + ("  (out of the interface plane)" if i == axis else ""))
    log(f"  Defect area {area:.3f} A^2; largest atom mismatch {mismatch:.1e} A "
        f"(checked by rebuilding the original cell)")
    reduced.info["cell_reduction"] = {"copies": n, "copies_in_plane": len(inplane), "copies_along_normal": k,
                                      "normal_axis": axis, "defect_area": area, "max_mismatch": mismatch}
    return reduced
