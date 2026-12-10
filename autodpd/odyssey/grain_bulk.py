"""The bulk crystal of each grain of a planar-defect cell, read from the atoms far from every interface
and surface.

The reference bulk cells and slabs that remove the surface energies of a cell with vacuum are built from
it (`autodpd.odyssey.surface_references`).

    from autodpd.odyssey.grain_bulk import find_grain_bulk_cells
    for grain in find_grain_bulk_cells(structure):          # ase.Atoms, pyiron Atoms or pymatgen Structure
        grain.bulk_cell                                     # ase.Atoms, or None if no stacking repeat was found

For each grain it finds the primitive cell and its atoms, writes the cell's two in-plane vectors as whole
multiples of the primitive vectors, and finds the layer spacing along the interface normal and the
stacking repeat: the shortest lattice vector along the normal and the number of layers it spans.
`bulk_cell` is the bulk cell of the grain with the cell's two in-plane vectors and the stacking repeat as
cell vectors, its atoms at the grain's own positions; repeating it along the normal and adding vacuum
gives a slab of the grain without the defect. Which layer ends a surface is not decided here.

Grains are the regions between the interfaces found by `identify_defect_sites`, defects and surfaces
(the faces of vacuum gaps) alike. Only atoms farther than `defect_site_distance_cutoff` from both ends of
a grain count as its crystal interior; a grain too thin to have one is skipped with a log line.
"""

from dataclasses import dataclass
from itertools import combinations, product
from math import gcd
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from .defect_cell_reduction import _read_structure
from .defect_symmetry import PeriodicMatcher, inplane_lattice_basis
from .site_identification import identify_defect_sites


@dataclass(frozen=True)
class GrainBulkCell:
    """The bulk crystal of one grain (see the module docstring). Lengths in A, positions Cartesian."""
    region: tuple                       # (start, end) of the grain along the normal, in [0, period) of the cell
    ends: tuple                         # ids of the interfaces at its start and end (see identify_defect_sites)
    n_interior_atoms: int               # atoms the crystal was read from
    primitive_cell: np.ndarray          # (3, 3), rows are the primitive vectors
    motif_symbols: tuple                # atoms of the primitive cell ...
    motif_fractional: np.ndarray        # ... at these fractional coordinates of primitive_cell, (n_motif, 3)
    inplane_vectors: np.ndarray         # (2, 3) the cell's in-plane lattice vectors
    inplane_in_primitive: np.ndarray    # (2, 3) integers: inplane_vectors in units of the primitive vectors
    plane_indices: tuple                # Miller indices of the interface plane in the primitive lattice
    layer_spacing: float                # distance between neighbouring lattice planes along the normal
    lattice_points_per_layer: int       # lattice points in one layer of the in-plane cell
    layers_per_repeat: Optional[int]    # layers in the stacking repeat; None if none within max_layers
    repeat_vector: Optional[np.ndarray]  # the stacking repeat, a lattice vector along the normal
    repeat_tilt: Optional[float]        # in-plane component of repeat_vector (0 for an exact normal)
    bulk_cell: object                   # ase.Atoms of the oriented bulk cell, or None


def find_grain_bulk_cells(structure, defect_site_distance_cutoff=5.0, tol=0.1, max_layers=200, site_kwargs=None,
                          geometry=None, log=print):
    """The bulk crystal of every grain of `structure` (see the module docstring).

    structure : ase.Atoms, pyiron Atoms or pymatgen Structure (not modified).
    defect_site_distance_cutoff : atoms closer than this [A] to an interface or surface are not used; also
        passed to `identify_defect_sites`.
    tol : largest atom mismatch [A] for a vector to count as a lattice vector of a grain, and the largest
        in-plane component of the stacking repeat (relaxed structures may need more than the default).
    max_layers : longest stacking repeat looked for, in layers.
    site_kwargs : passed to `identify_defect_sites` (e.g. {'normal': (1, 1, 4)}).
    geometry : the geometry `identify_defect_sites(..., return_geometry=True)` returned for this structure,
        if already at hand (then neither it nor site_kwargs is computed again).
    log : function receiving the summary lines (print by default).

    Returns a list of `GrainBulkCell`, in the order of the grains along the normal. Raises a ValueError if
    no interface or surface is found, and a RuntimeError if no grain has a crystal interior.
    """
    if tol <= 0:
        raise ValueError(f"tol must be positive; got {tol!r}")
    cell, coords, symbols = _read_structure(structure)
    if geometry is None:
        labels, _, geometry = identify_defect_sites(coords=coords, lattice=cell,
                                                    defect_site_distance_cutoff=defect_site_distance_cutoff,
                                                    return_geometry=True, **(site_kwargs or {}))
        if not labels:
            raise ValueError("no interface or surface was found in the structure, so the normal is unknown; pass "
                             "the normal via site_kwargs={'normal': (h, k, l)}")
    n_hat = np.asarray(geometry["n_hat"], dtype=float)
    period = float(geometry["period"])
    hkl = np.asarray(geometry["normal_hkl"], dtype=float)
    u = ((coords @ np.linalg.inv(cell) @ hkl) % 1.0) * period        # position along the normal
    bounds = sorted((float(info["plane"]) % period, key) for key, info in geometry["interfaces"].items())

    nn = _nearest_neighbour_distance(coords, cell)
    matcher = PeriodicMatcher(coords, cell, tol)
    b1, b2 = inplane_lattice_basis(cell, n_hat)
    grains = []
    for (lo, lo_id), (hi, hi_id) in zip(bounds, bounds[1:] + [(bounds[0][0] + period, bounds[0][1])]):
        depth = (u - lo) % period
        width = (hi - lo) % period or period
        if not np.any((depth > 1e-6) & (depth < width - 1e-6)):
            continue                                                  # a vacuum gap: atoms only at its faces
        where = f"from {lo:.2f} to {hi % period:.2f} A along the normal, between interfaces {lo_id} and {hi_id}"
        interior = np.flatnonzero((depth > defect_site_distance_cutoff) & (depth < width - defect_site_distance_cutoff))
        try:
            grain = _grain(coords, symbols, matcher, interior, depth, width, n_hat, b1, b2, nn, tol, max_layers,
                           defect_site_distance_cutoff, region=(float(lo), float(hi % period)), ends=(lo_id, hi_id))
        except _TooThin as e:
            log(f"Grain {where}: skipped, {e}")
            continue
        grains.append(grain)
        _log_grain(log, len(grains), where, grain)
    if not grains:
        raise RuntimeError("no grain has a crystal interior: every atom is within defect_site_distance_cutoff = "
                           f"{defect_site_distance_cutoff} A of an interface or surface; use thicker grains or a "
                           "smaller cutoff")
    return grains


class _TooThin(Exception):
    """A grain without enough crystal interior to read its lattice from."""


def _grain(coords, symbols, matcher, interior, depth, width, n_hat, b1, b2, nn, tol, max_layers, cutoff, region,
           ends):
    if len(interior) < 2:
        raise _TooThin(f"{len(interior)} atom(s) farther than {cutoff} A from both ends")
    # reference atom in the middle of the interior; lattice vectors are tested on the interior atoms
    # whose image stays in the interior
    middle = 0.5 * (depth[interior].min() + depth[interior].max())
    ref = int(interior[np.argmin(np.abs(depth[interior] - middle))])
    accepted = []
    for v in _candidate_vectors(coords, symbols, matcher, ref, b1, b2, 3.0 * nn):
        shifted = depth[interior] + v @ n_hat
        test = interior[(shifted > cutoff) & (shifted < width - cutoff)]
        if len(test) < 2:
            continue
        images = matcher.match(coords[test] + v)
        if np.all(images >= 0) and np.all(symbols[images] == symbols[test]):
            accepted.append(v)
    accepted = np.array(accepted + [b1, b2])     # the cell's in-plane vectors are lattice vectors of every grain
    primitive, coef = _lattice_basis(accepted, tol)
    # refine on all vectors found (averages out relaxation noise)
    primitive = np.linalg.lstsq(coef, accepted, rcond=None)[0]

    k = np.array([b1, b2]) @ np.linalg.inv(primitive)
    if np.abs(k - np.round(k)).max() > 0.05:
        raise RuntimeError("the cell's in-plane vectors are not lattice vectors of the grain found; increase tol")
    k1, k2 = np.round(k).astype(int)
    m = np.cross(k1, k2)
    per_layer = gcd(gcd(abs(int(m[0])), abs(int(m[1]))), abs(int(m[2])))
    m = m // per_layer
    if (m @ np.linalg.inv(primitive).T) @ n_hat < 0:
        m = -m
    volume = abs(np.linalg.det(primitive))
    area = np.linalg.norm(np.cross(b1, b2))
    spacing = volume * per_layer / area

    motif_symbols, motif = _motif(coords, symbols, matcher, interior, ref, primitive, tol)

    # stacking repeat: the first number of layers with a lattice vector within tol of the normal
    repeat = layers = tilt = bulk = None
    inverse = np.linalg.inv(primitive)
    for n_layers in range(1, max_layers + 1):
        ijk = np.round((n_layers * spacing * n_hat) @ inverse).astype(int)
        if int(m @ ijk) != n_layers:
            continue
        v = ijk @ primitive
        off = float(np.linalg.norm(v - (v @ n_hat) * n_hat))
        if off <= tol:
            repeat, layers, tilt = v, n_layers, off
            bulk = _bulk_cell(coords[ref], primitive, motif_symbols, motif, b1, b2, k1, k2, ijk)
            _check_bulk_cell(bulk, coords[interior], symbols[interior], tol)
            break
    return GrainBulkCell(region=region, ends=ends, n_interior_atoms=len(interior), primitive_cell=primitive,
                         motif_symbols=motif_symbols, motif_fractional=motif,
                         inplane_vectors=np.array([b1, b2]), inplane_in_primitive=np.array([k1, k2]),
                         plane_indices=tuple(int(x) for x in m), layer_spacing=float(spacing),
                         lattice_points_per_layer=per_layer, layers_per_repeat=layers, repeat_vector=repeat,
                         repeat_tilt=tilt, bulk_cell=bulk)


def _nearest_neighbour_distance(coords, cell):
    """Median nearest-neighbour distance, with periodic images of any cell shape."""
    heights = 1.0 / np.linalg.norm(np.linalg.inv(cell).T, axis=1)
    n_img = np.maximum(1, np.ceil(6.0 / heights).astype(int))
    shifts = np.array(list(product(*[range(-n, n + 1) for n in n_img])))
    frac = (coords @ np.linalg.inv(cell)) % 1.0
    wrapped = frac @ cell
    tiled = (wrapped[None] + (shifts @ cell)[:, None]).reshape(-1, 3)
    return float(np.median(cKDTree(tiled).query(wrapped, k=2)[0][:, 1]))


def _candidate_vectors(coords, symbols, matcher, ref, b1, b2, r_search):
    """Vectors shorter than r_search from the reference atom to atoms of the same species, through the
    periodic boundaries (images along the in-plane vectors included, for thin cells)."""
    same = np.flatnonzero(symbols == symbols[ref])
    nearest = matcher.minimum_image(coords[same] - coords[ref])
    shifts = np.array([i * b1 + j * b2 for i, j in product(range(-2, 3), repeat=2)])
    vectors = (nearest[:, None, :] + shifts[None]).reshape(-1, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    vectors = vectors[(lengths > 1e-6) & (lengths < r_search)]
    unique = {tuple(np.round(v, 4)): v for v in vectors}
    return sorted(unique.values(), key=lambda v: (round(float(np.linalg.norm(v)), 6), tuple(np.round(-v, 6))))


def _lattice_basis(vectors, tol):
    """The shortest basis of the lattice the vectors generate, and their (integer) coordinates in it."""
    given = np.asarray(vectors, dtype=float)
    vectors = np.array(sorted(given, key=lambda v: (round(float(np.linalg.norm(v)), 6), tuple(np.round(-v, 6)))))
    basis = None
    for i, j, k in combinations(range(len(vectors)), 3):
        trial = vectors[[i, j, k]]
        if abs(np.linalg.det(trial)) > 0.1 * np.prod(np.linalg.norm(trial, axis=1)):
            basis = trial
            break
    if basis is None:
        raise _TooThin("the lattice vectors found do not span three dimensions")
    # make it a basis of the whole lattice: a vector with fractional coordinates shrinks the cell
    for _ in range(64):
        coef = vectors @ np.linalg.inv(basis)
        frac = coef - np.round(coef)
        worst = int(np.argmax(np.abs(frac).max(axis=1)))
        if np.abs(frac[worst]).max() * np.linalg.norm(basis, axis=1).max() <= tol:
            break
        reduced = frac[worst] @ basis
        basis[int(np.argmax(np.abs(frac[worst])))] = reduced
    else:
        raise RuntimeError("the vectors found do not form a lattice; increase tol")
    # the shortest basis of the same cell volume
    volume = abs(np.linalg.det(basis))
    for i, j, k in combinations(range(len(vectors)), 3):
        trial = vectors[[i, j, k]]
        if abs(abs(np.linalg.det(trial)) - volume) < 1e-3 * volume:
            basis = trial
            break
    if np.linalg.det(basis) < 0:
        basis = basis[[1, 0, 2]]
    coef = given @ np.linalg.inv(basis)
    error = np.linalg.norm((coef - np.round(coef)) @ basis, axis=1).max()
    if error > tol:
        raise RuntimeError(f"the vectors found do not form a lattice (off by {error:.3f} A); increase tol")
    return basis, np.round(coef)


def _motif(coords, symbols, matcher, interior, ref, primitive, tol):
    """Atoms of the primitive cell: the interior atoms folded into it (reference atom at the origin)."""
    rel = matcher.minimum_image(coords[interior] - coords[ref]) @ np.linalg.inv(primitive)
    sites = []                                        # [symbol, fractional position, members]
    for sym, f in zip(symbols[interior], rel):
        for site in sites:
            d = f - site[1]
            d -= np.round(d)
            if site[0] == sym and np.linalg.norm(d @ primitive) < tol:
                site[2].append(site[1] + d)
                break
        else:
            sites.append([sym, f - np.floor(f), [f - np.floor(f)]])
    sites.sort(key=lambda s: (np.linalg.norm(((s[1] + 0.5) % 1.0 - 0.5) @ primitive), s[0]))
    fractional = np.array([np.mean(s[2], axis=0) % 1.0 for s in sites])
    return tuple(s[0] for s in sites), fractional


def _bulk_cell(origin, primitive, motif_symbols, motif, b1, b2, k1, k2, ijk):
    """ase.Atoms with cell vectors b1, b2 and the stacking repeat, filled with the grain's crystal."""
    from ase import Atoms

    integer_cell = np.array([k1, k2, ijk])
    corners = np.array(list(product([0, 1], repeat=3))) @ integer_cell
    box = [range(int(corners[:, i].min()) - 1, int(corners[:, i].max()) + 2) for i in range(3)]
    points = np.array(list(product(*box)))
    frac = points @ np.linalg.inv(integer_cell)
    inside = np.all((frac > -1e-9) & (frac < 1 - 1e-9), axis=1)
    points = points[inside]
    n_points = int(round(abs(np.linalg.det(integer_cell))))
    if len(points) != n_points:
        raise RuntimeError(f"found {len(points)} lattice points in the bulk cell, expected {n_points}")
    positions = [origin + (p + f) @ primitive for p in points for f in motif]
    symbols = [s for _ in points for s in motif_symbols]
    atoms = Atoms(symbols=symbols, positions=positions, cell=[b1, b2, ijk @ primitive], pbc=True)
    atoms.wrap()
    return atoms


def _check_bulk_cell(bulk, interior_coords, interior_symbols, tol):
    """Every interior atom of the grain must sit on an atom of the same species of the bulk cell."""
    matched = PeriodicMatcher(bulk.positions, np.array(bulk.cell), tol).match(interior_coords)
    if np.any(matched < 0) or np.any(np.array(bulk.get_chemical_symbols())[matched] != interior_symbols):
        raise RuntimeError("the bulk cell built does not reproduce the grain's interior atoms; increase tol")


def _log_grain(log, number, where, grain):
    lengths = ", ".join(f"{x:.3f}" for x in np.linalg.norm(grain.primitive_cell, axis=1))
    n_motif = len(grain.motif_symbols)
    log(f"Grain {number} ({where}; {grain.n_interior_atoms} atoms in the crystal interior):")
    log(f"  primitive cell: {n_motif} atom{'s' if n_motif > 1 else ''}, "
        f"{abs(np.linalg.det(grain.primitive_cell)):.3f} A^3, vectors {lengths} A")
    log(f"  interface plane = ({' '.join(map(str, grain.plane_indices))}) of the primitive lattice: layers "
        f"{grain.layer_spacing:.3f} A apart, {grain.lattice_points_per_layer} lattice point(s) per layer of the "
        "in-plane cell")
    if grain.bulk_cell is None:
        log("  no stacking repeat along the normal found (max_layers); bulk_cell is None")
    else:
        log(f"  stacking repeat: {grain.layers_per_repeat} layers, {np.linalg.norm(grain.repeat_vector):.3f} A "
            f"(in-plane component {grain.repeat_tilt:.3f} A) -> bulk cell of {len(grain.bulk_cell)} atoms")
