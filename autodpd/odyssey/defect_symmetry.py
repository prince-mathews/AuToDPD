"""Symmetry of a planar-defect supercell, found from the atom positions.

Two kinds of operations make solute configurations exactly degenerate:

* in-plane translations: a supercell built from several repeats of the interface unit is unchanged by a
  shift of one repeat, so a configuration and its shifted copy have the same energy;
* the twin operation of the interface: the operation that swaps the two sides, e.g. a mirror
  through the interface plane, a mirror followed by an in-plane shift, a 2-fold rotation about an axis in
  the plane, or an inversion through a point on it. An asymmetric interface has none.

Every operation is accepted only if it sends every atom it is checked on onto an atom (within a
tolerance, through the periodic boundaries of any cell shape), so nothing is assumed about the
interface. See `autodpd.odyssey.site_identification.identify_defect_sites(..., return_geometry=True)`.
"""

from itertools import product

import numpy as np
from scipy.spatial import cKDTree


class PeriodicMatcher:
    """Finds, for points, the atom at the same position through the periodic boundaries of the
    (possibly sheared) cell `lattice`, or -1 if no atom is within `tolerance` [A]."""

    def __init__(self, coords, lattice, tolerance):
        self.lattice = np.asarray(lattice, dtype=float)
        self.inverse = np.linalg.inv(self.lattice)
        self.tolerance = tolerance
        self.frac = self._wrap(np.asarray(coords, dtype=float) @ self.inverse)
        self.tree = cKDTree(self.frac, boxsize=1.0)

    @staticmethod
    def _wrap(frac):
        frac = np.mod(frac, 1.0)
        frac[frac >= 1.0] = 0.0  # np.mod can return exactly 1.0 for tiny negative inputs
        return frac

    def match(self, points):
        frac = self._wrap(np.atleast_2d(points) @ self.inverse)
        # a few nearest in fractional space, then the Cartesian minimum-image distance decides
        k = min(4, len(self.frac))
        _, idx = self.tree.query(frac, k=k)
        idx = np.atleast_2d(idx).reshape(len(frac), k)
        diff = frac[:, None, :] - self.frac[idx]
        diff -= np.round(diff)
        dist = np.linalg.norm(diff @ self.lattice, axis=2)
        best = np.argmin(dist, axis=1)
        found = idx[np.arange(len(frac)), best]
        return np.where(dist[np.arange(len(frac)), best] < self.tolerance, found, -1)

    def minimum_image(self, vector):
        frac = np.asarray(vector, dtype=float) @ self.inverse
        return (frac - np.round(frac)) @ self.lattice


def inplane_lattice_basis(lattice, n_hat):
    """Two short, independent lattice vectors of the supercell that lie in the plane with normal
    `n_hat` (the cell's in-plane periodicity), reduced so the first is the shortest."""
    lattice = np.asarray(lattice, dtype=float)
    # integer combinations up to +-4 of the cell vectors: enough for normals with indices up to 4
    vectors = []
    for uvw in product(range(-4, 5), repeat=3):
        if uvw == (0, 0, 0):
            continue
        v = np.array(uvw, dtype=float) @ lattice
        if abs(v @ n_hat) < 1e-6 * max(1.0, np.linalg.norm(v)):
            vectors.append(v)
    vectors.sort(key=lambda v: (round(float(np.linalg.norm(v)), 6), tuple(np.round(-v, 6))))
    b1 = vectors[0]
    b2 = next(v for v in vectors[1:] if np.linalg.norm(np.cross(b1, v)) > 1e-6 * np.linalg.norm(v))
    # Lagrange-Gauss reduction, so b2 is as short (and as close to perpendicular) as possible
    while True:
        k = round(float(b2 @ b1 / (b1 @ b1)))
        if k == 0:
            break
        b2 = b2 - k * b1
        if np.linalg.norm(b2) < np.linalg.norm(b1):
            b1, b2 = b2, b1
    return b1, b2


def _reduce_inplane(vector, translations, basis):
    """The shortest of `vector` + any symmetry translation + small multiples of the in-plane cell vectors."""
    best = np.asarray(vector, dtype=float)
    for t in translations:
        for i, j in product(range(-2, 3), repeat=2):
            v = vector + t + i * basis[0] + j * basis[1]
            if np.linalg.norm(v) < np.linalg.norm(best) - 1e-9:
                best = v
    return best


def _order_translations(translations):
    return sorted(translations, key=lambda t: (round(float(np.linalg.norm(t)), 3), tuple(np.round(-t, 3))))


def find_translations(matcher, coords, n_hat, basis):
    """All in-plane shifts that map the structure onto itself, one per repeat of the interface unit
    (the zero shift first). A shift equal to a cell vector is the same as none, so each repeat is
    counted once."""
    coords = np.asarray(coords, dtype=float)
    ref = coords[0]
    sample = np.random.default_rng(0).choice(len(coords), size=min(16, len(coords)), replace=False)
    found = []
    for j in range(len(coords)):
        shift = matcher.minimum_image(coords[j] - ref)
        if abs(shift @ n_hat) > matcher.tolerance:
            continue  # only shifts within the plane: the other interface is a different one
        if np.any(matcher.match(coords[sample] + shift) < 0):
            continue  # fails on a few atoms already (only saves time: failing on some = failing on all)
        if np.all(matcher.match(coords + shift) >= 0):
            found.append(shift)
    # several atoms can give the same shift up to a cell vector; keep one of each
    unique = []
    for shift in found:
        if not any(np.linalg.norm(matcher.minimum_image(shift - u)) < matcher.tolerance for u in unique):
            unique.append(_reduce_inplane(shift, [np.zeros(3)], basis))
    return _order_translations(unique)


def translations_from_repeats(matcher, coords, basis, repeats):
    """The shifts of a cell made of repeats[0] x repeats[1] interface units along the two in-plane cell
    vectors `basis`, each checked to be a symmetry; a ValueError names one that is not."""
    n1, n2 = (int(r) for r in repeats)
    if n1 < 1 or n2 < 1:
        raise ValueError(f"repeats must be two positive integers; got {repeats!r}")
    coords = np.asarray(coords, dtype=float)
    shifts = []
    for i, j in product(range(n1), range(n2)):
        shift = i / n1 * basis[0] + j / n2 * basis[1]
        if np.any(matcher.match(coords + shift) < 0):
            raise ValueError(f"repeats={tuple(repeats)}: the shift {np.round(shift, 3).tolist()} A ({i}/{n1} a1 + {j}/{n2} "
                             f"a2) does not map the structure onto itself, so the cell is not {n1} x {n2} repeats "
                             f"of one interface unit")
        shifts.append(shift)
    return _order_translations(shifts)


def describe_repeats(translations, basis):
    """(n1, n2): repeats along each in-plane cell vector when the translations are a plain n1 x n2
    grid of them, else None (e.g. a centred arrangement); and two primitive vectors of the interface unit."""
    def count_along(b):
        return sum(1 for t in translations if np.linalg.norm(np.cross(t, b)) < 1e-3 * np.linalg.norm(b))

    n1, n2 = count_along(basis[0]), count_along(basis[1])
    grid = (n1, n2) if n1 * n2 == len(translations) else None
    candidates = [t + i * basis[0] + j * basis[1] for t in translations for i, j in product(range(-1, 2), repeat=2)]
    candidates = sorted((v for v in candidates if np.linalg.norm(v) > 1e-6), key=np.linalg.norm)
    area = np.linalg.norm(np.cross(basis[0], basis[1])) / len(translations)
    p1 = candidates[0]
    independent = [v for v in candidates if np.linalg.norm(np.cross(p1, v)) > 1e-6]
    p2 = next((v for v in independent if abs(np.linalg.norm(np.cross(p1, v)) - area) < 1e-3 * area), independent[0])
    return grid, (p1, p2)


def _vec(v):
    return "[" + ", ".join(f"{c:.3f}" for c in v) + "]"


def _rotation(axis, angle):
    """Rotation by `angle` (radians) about the unit vector `axis`."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _candidate_operations(n_hat, basis):
    """Point operations (name, 3x3 matrix) that keep the plane's orientation: rotations about the
    normal (2-, 3-, 4-, 6-fold), mirrors whose normal lies in the plane, 2-fold rotations about axes
    in the plane, and each of these combined with the mirror through the plane. The ones that send
    the normal to minus itself swap the two sides (the twin operations: mirror through the plane,
    2-fold rotations about in-plane axes, inversion, ...). The identity is left out: pure shifts are
    the translations."""
    mirror_plane = np.eye(3) - 2 * np.outer(n_hat, n_hat)
    axes = []
    for v in (basis[0], basis[1], basis[0] + basis[1], basis[0] - basis[1],
              np.cross(n_hat, basis[0]), np.cross(n_hat, basis[1]),
              np.cross(n_hat, basis[0] + basis[1]), np.cross(n_hat, basis[0] - basis[1])):
        e = v / np.linalg.norm(v)
        if not any(abs(abs(e @ a) - 1) < 1e-6 for a in axes):
            axes.append(e)
    base = [("identity", np.eye(3))]
    for degrees in (180, 90, 270, 120, 240, 60, 300):
        base.append((f"{360 // np.gcd(degrees, 360)}-fold rotation about the normal ({degrees} deg)",
                     _rotation(n_hat, np.radians(degrees))))
    for e in axes:
        base.append((f"2-fold rotation about {_vec(e)}", 2 * np.outer(e, e) - np.eye(3)))
        base.append((f"mirror with normal {_vec(e)}", np.eye(3) - 2 * np.outer(e, e)))
    seen = []
    for name, matrix in base:
        for combined_name, combined in ((name, matrix), (f"mirror through the plane x {name}", mirror_plane @ matrix)):
            if combined_name == "mirror through the plane x identity":
                combined_name = "mirror"
            elif combined_name == "mirror through the plane x 2-fold rotation about the normal (180 deg)":
                combined_name = "inversion"
            if np.allclose(combined, np.eye(3)) or any(np.allclose(combined, m) for m in seen):
                continue
            seen.append(combined)
            yield combined_name, combined


def find_operations(matcher, coords, region, dx, n_hat, basis, translations):
    """The point symmetry of one interface: every candidate operation (see `_candidate_operations`),
    each combined with some shift, that maps EVERY atom of the cell onto an atom -- so configurations
    related by it are exactly degenerate -- and the interface's atoms `region` onto themselves.

    Returns a list of (description, swaps_sides, {atom: image atom} over `region`). The first one
    that swaps the sides is the twin operation; an asymmetric interface has none."""
    coords = np.asarray(coords, dtype=float)
    region = np.asarray(region)
    region_set = set(int(i) for i in region)
    tol = matcher.tolerance
    ref = min(region, key=lambda i: (abs(dx[i]), i))
    partners = [j for j in region if abs(abs(dx[j]) - abs(dx[ref])) < tol]
    # a few atoms first: most (operation, shift) pairs already fail on them, and failing on
    # some atoms means failing on all, so this only saves time
    sample = np.random.default_rng(0).choice(len(coords), size=min(16, len(coords)), replace=False)
    found = []
    for name, matrix in _candidate_operations(n_hat, basis):
        swaps = bool((matrix @ n_hat) @ n_hat < 0)
        for j in partners:
            shift = coords[j] - matrix @ coords[ref]
            if np.any(matcher.match(coords[sample] @ matrix.T + shift) < 0):
                continue
            images = matcher.match(coords @ matrix.T + shift)
            if np.any(images < 0) or len(set(images.tolist())) != len(coords):
                continue  # not a symmetry of the whole cell
            region_images = images[region]
            if not set(int(i) for i in region_images) <= region_set:
                continue  # moves the interface's atoms elsewhere (e.g. onto the other interface)
            description = name
            inplane = _reduce_inplane(shift - (shift @ n_hat) * n_hat, translations, basis)
            if name == "mirror" and np.linalg.norm(inplane) > tol:
                description = f"mirror + in-plane shift {_vec(inplane)} A"
            found.append((description, swaps, {int(a): int(b) for a, b in zip(region, region_images)}))
            break
    return found
