"""Site identification at planar defects. Detects the interface plane(s) --
via mirror symmetry + coordination-number anomaly, or, for interfaces
without a mirror relation, via the anomaly alone -- then labels atoms
within a physical distance cutoff with a purely numeric identifier
'<interface>-<shell>-<sub>':
  - interface : which interface plane (0, 1, ...)
  - shell    : signed integer rank -- 0 = on-plane, positive = one
               side (1, 2, 3... moving outward), negative = the other
               side (-1, -2, -3... outward). Sign encodes the side, no
               separate +/- symbol needed.
  - sub      : sub-index within a shell, to tell apart atoms in the
               same layer that sit at different in-plane positions.

Repeated supercells: every atom near the interface is a site, so a search
can decorate any of them. When the cell holds several repeats of the
interface unit (found from the atom positions, see
`autodpd.odyssey.defect_symmetry`), the copies of one site share its label
and get a copy suffix, '<interface>-<shell>-<sub>:<copy>' (copy 0 is the
one nearest the origin). A cell that is a single interface unit keeps the
plain labels.

With `return_geometry=True` the symmetry is returned as well -- the
in-plane translations and, per interface, the twin operation -- from which
`autodpd.odyssey.sites.symmetry_permutations` makes the site permutations
that let a search calculate each distinct configuration only once.

No assumption is made about the cell shape. A planar defect that is
periodic in a supercell must have its normal along a reciprocal-lattice
vector (h, k, l) of that cell, so the search runs over those directions
instead of over the x/y/z axes: distances along the normal come from
the full lattice matrix, and an orthogonal, sheared or triclinic cell
describing the same crystal gives the same sites."""

from collections import Counter
from math import gcd

import numpy as np
from scipy.spatial import cKDTree

from autodpd.odyssey.defect_symmetry import (PeriodicMatcher, describe_repeats, find_operations, find_translations,
                                          inplane_lattice_basis, translations_from_repeats)

_DETECTION_MODES = {"auto": ("mirror", "anomaly"), "mirror": ("mirror",), "anomaly": ("anomaly",)}


def identify_defect_sites(coords=None, lattice=None, path=None, plane_tolerance=0.05,
                          defect_site_distance_cutoff=5.0, interface_order='ascending', coord_factor=1.2,
                          defect_window=1.5,
                          defect_thresh=0.15, n_scan=2000, mirror_thresh=0.95,
                          normal=None, max_index=2, min_selectivity=0.1, detection="auto", repeats=None,
                          symmetry_tolerance=0.1, return_geometry=False):
    """
    Detect the interface plane(s) of a planar defect and label atoms within
    `defect_site_distance_cutoff` (A) of each with a numeric '<interface>-<shell>-<sub>'
    identifier ('...:<copy>' in a repeated cell).

    Pass either `path` to a Cartesian POSCAR, or `coords`/`lattice`
    directly (e.g. np.array(structure.positions), np.array(structure.cell)
    from a pyiron/ASE structure). `lattice` rows are the cell vectors.

    defect_site_distance_cutoff : float (Angstrom)
        Only atoms within this distance of an interface plane get labeled.
    interface_order : 'ascending' (plane 0 = smallest coordinate along the
        normal) or 'descending' (plane 0 = largest) -- flip to match
        your own numbering.
    normal : (h, k, l) or None
        Interface normal, as integer indices on the reciprocal-lattice vectors
        of the supplied cell (n = h*b1 + k*b2 + l*b3). If None (default),
        every primitive (h, k, l) with |index| <= `max_index` is tried
        and the direction that best localizes the coordination-anomalous
        atoms into planes is used: the one whose plane windows hold the most
        anomalous atoms relative to all atoms (enrichment). Pass it explicitly to skip the search.
    max_index : int
        Largest |h|, |k|, |l| tried by the automatic search.
    min_selectivity : float
        Minimum excess of anomalous atoms over all atoms inside the
        detected plane windows for an automatically found direction to be
        accepted (rejects directions whose periods are so short that any
        window covers most of the cell).
    detection : "auto" (default), "mirror" or "anomaly"
        How an interface plane is recognized. "mirror": the atomic layers are
        mirror-symmetric about it and coordination-anomalous atoms are
        concentrated there (symmetric interfaces). "anomaly": the anomalous
        atoms alone, for interfaces without a mirror relation (e.g.
        asymmetric ones). "auto": mirror first, anomaly if mirror finds no
        plane along any normal.
    repeats : (n1, n2) or None
        How many interface units the cell holds along its two in-plane cell
        vectors. None (default) finds them from the atom positions; given
        values are checked to really be symmetries of the structure.
    symmetry_tolerance : float (Angstrom)
        How close an atom must land to an atom for a translation or the
        twin operation to count as a symmetry.
    return_geometry : bool
        Also return the geometry and symmetry (see Returns).

    Returns
    -------
    dict {site_id: atom_index}, list of detected plane positions
    (Angstrom, along the normal, in [0, period)), and with
    return_geometry=True a dict with: detection (the mode that found the
    planes), normal_hkl, n_hat, period, cell_inplane_vectors, translations
    (the in-plane symmetry shifts, zero first), repeats ((n1, n2) or None
    when the repeats are not a plain grid), primitive_inplane_vectors,
    vacuum (the vacuum gaps along the normal, see below: start, end,
    width), and "interfaces", per interface id: plane, kind ("defect", or
    "surface" for a face of a vacuum gap), twin_operation (a description,
    None if there is none), twin_map ({label: image label}), operations
    (every point operation found: name, swaps_sides, map) and
    translation_maps. None when no interface is found.

    Vacuum: a gap along the normal wider than the bonding distance
    (`coord_factor` x the nearest-neighbour distance) and than
    `defect_site_distance_cutoff` is vacuum. Each of its
    faces is an interface of kind "surface", its plane on the outermost
    atomic layer; a detected plane in the gap or next to a face is that
    surface. A cell without vacuum is labelled exactly as before.
    """
    if detection not in _DETECTION_MODES:
        raise ValueError(f"detection must be 'auto', 'mirror' or 'anomaly'; got {detection!r}")
    if path is not None:
        lines = open(path).readlines()
        lattice = np.array([[float(v) for v in lines[i].split()] for i in range(2, 5)])
        natoms = int(lines[6].split()[0])
        coords = np.array([[float(v) for v in l.split()] for l in lines[8:8 + natoms]])
    elif coords is None or lattice is None:
        raise ValueError("Pass either `path`, or both `coords` and `lattice`.")

    coords = np.asarray(coords, dtype=float)
    lattice = np.asarray(lattice, dtype=float)
    inv_lattice = np.linalg.inv(lattice)
    recip = inv_lattice.T                      # rows b_i, with a_i . b_j = delta_ij
    frac = coords @ inv_lattice

    anomalous, nn_distance = _coordination_anomaly(frac, lattice, recip, coord_factor)
    settings =(plane_tolerance, interface_order, defect_window, defect_thresh, n_scan, mirror_thresh)

    found = None
    for mode in _DETECTION_MODES[detection]:
        if normal is not None:
            hkl = _primitive_hkl(normal)
            planes = _find_planes(frac, recip, anomalous, hkl, *settings, skip_short_periods=False, detection=mode)
            found = (hkl, planes, mode) if planes else None
        else:
            found = None
            for hkl in _candidate_normals(max_index):
                planes = _find_planes(frac, recip, anomalous, hkl, *settings, skip_short_periods=True, detection=mode)
                if planes is None or planes[1] < min_selectivity:
                    continue
                # ranked by enrichment, not selectivity: along a direction with a short period the
                # windows hold most of the cell, so they hold all anomalous atoms and score a high
                # selectivity without localizing anything. Candidates are ordered simplest-first, so
                # strict '>' keeps the lowest-index direction among ties
                if found is None or planes[4] > found[1][4] + 1e-9:
                    found = (hkl, planes, mode)
        if found:
            break
    if not found:
        return ({}, [], None) if return_geometry else ({}, [])

    hkl, (planes, _, period, u, _), mode = found
    # vacuum: no bond crosses it, and it is wider than the site cutoff, so the two faces never share sites
    # (a narrower gap is taken as part of an interface, e.g. of an unrelaxed one)
    gaps = vacuum_gaps(u, period, max(coord_factor * nn_distance, defect_site_distance_cutoff))
    planes, kinds = _with_surfaces(planes, gaps, period, 2 * defect_window, interface_order)
    labels, geometry = _label_and_find_symmetry(coords, lattice, hkl, recip, planes, period, u, plane_tolerance,
                                                defect_site_distance_cutoff, symmetry_tolerance, repeats, kinds)
    geometry["detection"] = mode
    geometry["vacuum"] = [{"start": float(lo), "end": float((lo + width) % period), "width": float(width)}
                          for lo, width in gaps]
    return (labels, planes, geometry) if return_geometry else (labels, planes)


def vacuum_gaps(u, period, bond):
    """Gaps along the normal that no bond crosses (wider than `bond`), as (start, width): start is the
    position of the last atom before the gap, start + width that of the first after it (modulo `period`).
    `u` : the atoms' positions along the normal, in [0, period)."""
    us = np.sort(np.asarray(u, dtype=float))
    if len(us) == 0:
        return []
    widths = np.diff(np.concatenate([us, [us[0] + period]]))
    return [(float(us[i]), float(widths[i])) for i in np.flatnonzero(widths > bond)]


def _with_surfaces(planes, gaps, period, merge_distance, interface_order):
    """The interface planes with the faces of the vacuum gaps added as surfaces, and the kind of each
    ("defect" or "surface"). A plane inside a gap, or within `merge_distance` of a face, is that surface
    (the coordination anomaly finds surfaces too) and is replaced by the face, which sits on the
    outermost atomic layer. Without vacuum the planes are returned unchanged."""
    if not gaps:
        return list(planes), ["defect"] * len(planes)
    faces = [f % period for lo, width in gaps for f in (lo, lo + width)]

    def in_gap(p):
        return any(0 < (p - lo) % period < width for lo, width in gaps)

    kept = [float(p) for p in planes
            if not in_gap(p) and all(_circular_distance(p, f, period) > merge_distance for f in faces)]
    entries = sorted([(p, "defect") for p in kept] + [(f, "surface") for f in faces],
                     reverse=(interface_order == 'descending'))
    return [p for p, _ in entries], [kind for _, kind in entries]


def _primitive_hkl(hkl):
    hkl = [int(v) for v in hkl]
    g = gcd(gcd(abs(hkl[0]), abs(hkl[1])), abs(hkl[2]))
    if g == 0:
        raise ValueError("`normal` must not be (0, 0, 0).")
    hkl = [v // g for v in hkl]
    first = next(v for v in hkl if v != 0)
    return tuple(hkl) if first > 0 else tuple(-v for v in hkl)


def _candidate_normals(max_index):
    rng = range(-max_index, max_index + 1)
    cands = {_primitive_hkl((h, k, l)) for h in rng for k in rng for l in rng if (h, k, l) != (0, 0, 0)}
    return sorted(cands, key=lambda c: (sum(abs(v) for v in c), c))


def _coordination_anomaly(frac, lattice, recip, coord_factor, r_search=6.0):
    """(mask, median nearest-neighbour distance). The mask marks atoms whose local environment differs from the most
    common one: either the coordination number differs, or the common-
    neighbour signature (CNA: per bond, number of shared neighbours, bonds
    among them, longest bond chain among them) differs. The CNA part catches
    interfaces with unchanged coordination, e.g. a coherent fcc twin where
    the twin-plane atoms are hcp-like (422 bonds instead of 421) but still
    have 12 neighbours. Periodic images come from the full lattice matrix,
    so shear is handled; the number of image shells follows the cell
    heights."""
    heights = 1.0 / np.linalg.norm(recip, axis=1)
    n_img = np.maximum(1, np.ceil(r_search / heights).astype(int))
    rngs = [range(-n, n + 1) for n in n_img]
    shifts = np.array([[i, j, k] for i in rngs[0] for j in rngs[1] for k in rngs[2]])

    wrapped = (frac % 1.0) @ lattice
    tiled = (wrapped[None] + (shifts @ lattice)[:, None]).reshape(-1, 3)
    tree = cKDTree(tiled)
    nn_dist = float(np.median(tree.query(wrapped, k=13)[0][:, 1]))
    r_cut = coord_factor * nn_dist
    counts = tree.query_ball_point(wrapped, r=r_cut, return_length=True) - 1
    anomalous = counts != Counter(counts).most_common(1)[0][0]

    # CNA signature per atom; neighbour lists of neighbours are cached lazily
    nbr_cache = {}

    def nbrs(i):
        if i not in nbr_cache:
            nbr_cache[i] = frozenset(tree.query_ball_point(tiled[i], r=r_cut)) - {i}
        return nbr_cache[i]

    def chain_len(common, bonds):
        # bonds in the largest connected cluster of bonds among the common neighbours (the CNA
        # "longest chain" as in Honeycutt-Andersen / OVITO). Same value as the longest path for
        # the usual signatures (421, 422, 444, 555, 666), but linear in the number of bonds: a
        # search over all paths grows exponentially for the dense neighbourhoods some defect atoms have
        parent = {a: a for a in common}

        def root(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in bonds:
            parent[root(a)] = root(b)
        size = Counter(root(a) for a, _ in bonds)
        return max(size.values(), default=0)

    def signature(i):
        sig = []
        for j in nbrs(i):
            common = nbrs(i) & nbrs(j)
            bonds = [(a, b) for a in common for b in nbrs(a) & common if a < b]
            sig.append((len(common), len(bonds), chain_len(common, bonds)))
        return tuple(sorted(sig))

    # the central-cell copy of atom k is the tiled point at the zero shift
    zero = int(np.where((shifts == 0).all(axis=1))[0][0])
    sigs = [signature(zero * len(wrapped) + k) for k in range(len(wrapped))]
    ref = Counter(sigs).most_common(1)[0][0]
    return anomalous | np.array([sg != ref for sg in sigs]), nn_dist


def _layers(u, period, plane_tolerance):
    """Merge positions on a circle of length `period` into layers within
    `plane_tolerance`; returns (centres, atom counts)."""
    us = np.sort(u)
    breaks = np.where(np.diff(us) > plane_tolerance)[0] + 1
    groups = np.split(us, breaks)
    if len(groups) > 1 and (us[0] + period - us[-1]) <= plane_tolerance:
        groups[0] = np.concatenate([groups[-1] - period, groups[0]])
        groups.pop()
    return np.array([g.mean() % period for g in groups]), np.array([len(g) for g in groups])


def _mirror_scores(x0s, centres, weights, period, plane_tolerance):
    """Weighted fraction of layers that land on a layer (within `plane_tolerance`) when reflected
    through each position in `x0s`. The nearest layer of a reflected one is found by a binary
    search on the sorted layer positions, padded by one period on both sides for the wrap-around,
    so the cost grows as M log M in the number of layers M rather than M^2."""
    sorted_centres = np.sort(centres)
    padded = np.concatenate([sorted_centres - period, sorted_centres, sorted_centres + period])
    target = (2 * np.asarray(x0s)[:, None] - centres[None]) % period                  # (S, M)
    right = np.searchsorted(padded, target)
    nearest = np.minimum(np.abs(target - padded[right - 1]), np.abs(padded[right] - target))
    matched = nearest < plane_tolerance
    return (matched * weights[None]).sum(axis=1) / weights.sum()


def _anomaly_scores(x0s, u, anomalous, period, defect_window):
    """Fraction of coordination-anomalous atoms within `defect_window` of each position in `x0s`
    (positions on a circle of length `period`), by binary search on the sorted positions."""
    order = np.argsort(u)
    us, an = u[order], anomalous[order].astype(float)
    padded = np.concatenate([us - period, us, us + period])
    cumulative = np.concatenate([[0.0], np.cumsum(np.concatenate([an, an, an]))])
    lo = np.searchsorted(padded, np.asarray(x0s) - defect_window, side="left")
    hi = np.searchsorted(padded, np.asarray(x0s) + defect_window, side="left")
    return (cumulative[hi] - cumulative[lo]) / np.maximum(hi - lo, 1)


def _circular_mean(values, period):
    ang = np.asarray(values) / period * 2 * np.pi
    return np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) % (2 * np.pi) / (2 * np.pi) * period


def _find_planes(frac, recip, anomalous, hkl, plane_tolerance, interface_order, defect_window, defect_thresh,
                 n_scan, mirror_thresh, skip_short_periods, detection):
    """Interface plane positions along the normal n = hkl @ recip, or None if there are none.

    detection="mirror": positions where the atomic layers are mirror-symmetric (score above
    `mirror_thresh`) AND coordination-anomalous atoms are concentrated. detection="anomaly": only
    the concentration of anomalous atoms (for interfaces without a mirror relation, e.g. asymmetric
    ones); a plane sits at the mean position of the anomalous atoms around it.

    Returns (planes, selectivity, period, u, enrichment) with u the atoms' positions along the normal.
    selectivity: share of the anomalous atoms inside the plane windows minus share of all atoms there;
    enrichment: the first share divided by the second."""
    n_vec = np.asarray(hkl, dtype=float) @ recip
    period = 1.0 / np.linalg.norm(n_vec)       # spacing of the periodic plane family

    if skip_short_periods and period <= 4 * defect_window:
        return None

    u = ((frac @ np.asarray(hkl, dtype=float)) % 1.0) * period    # distance along the normal

    xs = np.linspace(0, period, n_scan, endpoint=False)
    if detection == "mirror":
        centres, weights = _layers(u, period, plane_tolerance)
        hits = sorted(xs[_mirror_scores(xs, centres, weights, period, plane_tolerance) > mirror_thresh])
    else:
        hits = sorted(xs[_anomaly_scores(xs, u, anomalous, period, defect_window) > defect_thresh])
    if not hits:
        return None

    # Neighbouring hits belong to one plane. Mirror hits of one interface are contiguous; anomaly hits of
    # one interface can show a small gap when its anomalous layers on the two sides are a little more
    # than two windows apart, so for those, gaps under one window are bridged.
    groups, merge_tol = [], plane_tolerance * 5 if detection == "mirror" else defect_window
    for p in hits:
        if groups and (p - groups[-1][-1]) < merge_tol:
            groups[-1].append(p)
        else:
            groups.append([p])
    if len(groups) > 1 and (hits[0] + period - groups[-1][-1]) < merge_tol:
        groups[0] = groups[-1] + groups[0]
        groups.pop()

    candidates = []
    for g in groups:
        centre = _circular_mean(g, period)
        if detection == "anomaly":  # the plane sits at the mean of the anomalous atoms of this group
            to_group = np.abs((u[:, None] - np.asarray(g)[None] + period / 2) % period - period / 2).min(axis=1)
            near = anomalous & (to_group <= defect_window)
            if near.any():
                centre = _circular_mean(u[near], period)
        candidates.append(centre)

    # rank candidates by anomalous fraction in their window, then keep them
    # greedily, dropping any within a window of an already accepted plane
    # (a layered crystal has mirror planes at every layer and mid-layer, so
    # several candidates can straddle one real interface)
    ranked = []
    for x0 in candidates:
        dx = np.abs((u - x0 + period / 2) % period - period / 2)
        nearby = dx < defect_window
        if nearby.any() and anomalous[nearby].mean() > defect_thresh:
            ranked.append((-anomalous[nearby].mean(), float(x0) % period, nearby))
    ranked.sort(key=lambda r: (r[0], r[1]))

    planes, in_window = [], np.zeros(len(u), dtype=bool)
    for _, x0, nearby in ranked:
        if all(abs((x0 - p + period / 2) % period - period / 2) >= defect_window for p in planes):
            planes.append(x0)
            in_window |= nearby
    if not planes:
        return None

    captured = anomalous[in_window].sum() / max(anomalous.sum(), 1)
    selectivity = captured - in_window.mean()
    enrichment = captured / in_window.mean()  # in_window is not empty: every plane has atoms nearby
    planes = _one_plane_per_interface(planes, u, anomalous, period, defect_window, plane_tolerance, detection)
    planes = sorted(planes, reverse=(interface_order == 'descending'))
    return planes, float(selectivity), period, u, float(enrichment)


def _circular_distance(a, b, period):
    return np.abs((np.asarray(a) - b + period / 2) % period - period / 2)


def _anomalous_regions(u, anomalous, period, gap):
    """The anomalous atoms' positions along the normal, split into connected regions (neighbours
    closer than `gap`, through the periodic boundary). None if they fill the whole period."""
    ua = np.sort(u[anomalous])
    if len(ua) == 0:
        return []
    breaks = np.where(np.diff(ua) > gap)[0] + 1
    regions = np.split(ua, breaks)
    if ua[0] + period - ua[-1] <= gap:
        if len(regions) == 1:
            return None
        regions[0] = np.concatenate([regions[-1] - period, regions[0]])
        regions.pop()
    return regions


def _one_plane_per_interface(planes, u, anomalous, period, defect_window, plane_tolerance, detection):
    """Planes that sit in one connected region of anomalous atoms are one interface: a wide
    interface (several anomalous layers) in a crystal whose layer profile is mirror-symmetric at
    many positions (e.g. evenly spaced single-atom layers) otherwise gives several planes for it.
    Of such planes, the position with the best mirror score is kept (mirror detection), ties going
    to the one nearest the region's centre, which is itself a candidate; with anomaly detection,
    the region's centre. An interface found as one plane is left as it is."""
    regions = _anomalous_regions(u, anomalous, period, defect_window)
    if not regions or len(planes) < 2:
        return planes
    by_region = {}
    for p in planes:
        dist = [_circular_distance(r, p, period).min() for r in regions]
        r = int(np.argmin(dist))
        by_region.setdefault(r if dist[r] <= defect_window else ("alone", p), []).append(p)
    merged = []
    for key, group in by_region.items():
        if len(group) == 1 or isinstance(key, tuple):
            merged.extend(group)
            continue
        centre = _circular_mean(regions[key], period)
        if detection == "mirror":
            options = np.array(group + [centre])
            centres, weights = _layers(u, period, plane_tolerance)
            scores = np.round(_mirror_scores(options, centres, weights, period, plane_tolerance), 9)
            best = min(range(len(options)),
                       key=lambda i: (-scores[i], round(float(_circular_distance(options[i], centre, period)), 9)))
            merged.append(float(options[best]) % period)
        else:
            merged.append(float(centre) % period)
    return merged


def _label_shell(labels, label_of_atom, prefix, atoms, copies, inplane_r2, sub_coord, on_plane):
    """Labels the atoms of one shell (one side of one distance from the plane).

    Atoms that are copies of each other under the in-plane translations (`copies[i, k]`: the atom
    that translation k sends atom i to) are one site TYPE '<prefix>-<sub>'; in a cell with more
    than one repeat, copy k of it is '<prefix>-<sub>:<k>', the type's representative (copy 0, the
    copy nearest the origin) shifted by translation k. Types are ordered by in-plane distance from
    the origin; on the plane, by position along the in-plane helper direction."""
    n_copies = copies.shape[1]
    representatives = {}
    for i in atoms:
        orbit = int(min(copies[i]))
        current = representatives.get(orbit)
        if current is None or (inplane_r2[i], sub_coord[i], i) < (inplane_r2[current], sub_coord[current], current):
            representatives[orbit] = i
    if on_plane:
        def key(i):
            return round(float(sub_coord[i]), 3), inplane_r2[i]
    else:
        def key(i):
            return inplane_r2[i], sub_coord[i]
    for sub, rep in enumerate(sorted(representatives.values(), key=key)):
        for k in range(n_copies):
            label = f"{prefix}-{sub}" if n_copies == 1 else f"{prefix}-{sub}:{k}"
            atom = int(copies[rep, k])
            labels[label] = atom
            label_of_atom[atom] = label


def _label_and_find_symmetry(coords, lattice, hkl, recip, planes, period, u, plane_tolerance,
                             defect_site_distance_cutoff, symmetry_tolerance, repeats, kinds):
    """Labels every atom within the cutoff of each plane and finds the symmetry that makes
    configurations equivalent: the in-plane translations (repeats of the interface unit) and, per
    interface, the twin operation. `kinds`: "defect" or "surface" per plane. Returns (labels, geometry)."""
    n_hat = (np.asarray(hkl, dtype=float) @ recip) * period
    matcher = PeriodicMatcher(coords, lattice, symmetry_tolerance)
    basis = inplane_lattice_basis(lattice, n_hat)
    if repeats is None:
        translations = find_translations(matcher, coords, n_hat, basis)
    else:
        translations = translations_from_repeats(matcher, coords, basis, repeats)
    copies = np.stack([matcher.match(coords + t) for t in translations], axis=1)  # (N, K): atom -> its copy
    copies[:, 0] = np.arange(len(coords))

    # in-plane helpers: deterministic representative among periodic copies, and a
    # direction to tell apart sites within one shell
    along = coords @ n_hat
    inplane_r2 = np.einsum("ij,ij->i", coords, coords) - along ** 2
    best_a = max(range(3), key=lambda a: (round(1 - n_hat[a] ** 2, 9), a))
    e = np.zeros(3)
    e[best_a] = 1.0
    e_hat = e - n_hat[best_a] * n_hat
    e_hat /= np.linalg.norm(e_hat)
    sub_coord = coords @ e_hat

    labels, interfaces = {}, {}
    for b, plane_x in enumerate(planes):
        dx = (u - plane_x + period / 2) % period - period / 2
        absdx = np.abs(dx)
        within = np.where(absdx <= defect_site_distance_cutoff)[0]
        order = within[np.argsort(absdx[within], kind="stable")]

        shells = []
        for i in order:
            match = next((s for s in shells if abs(absdx[i] - absdx[s[0]]) < plane_tolerance), None)
            (shells.append([i]) if match is None else match.append(i))

        label_of_atom = {}
        pos_rank, neg_rank = 0, 0
        for shell in shells:
            if np.all(absdx[shell] < plane_tolerance):
                _label_shell(labels, label_of_atom, f"{b}-0", shell, copies, inplane_r2, sub_coord, on_plane=True)
                continue
            plus = [i for i in shell if dx[i] > 0]
            minus = [i for i in shell if dx[i] < 0]
            if plus:
                pos_rank += 1
                _label_shell(labels, label_of_atom, f"{b}-{pos_rank}", plus, copies, inplane_r2, sub_coord, False)
            if minus:
                neg_rank -= 1
                _label_shell(labels, label_of_atom, f"{b}-{neg_rank}", minus, copies, inplane_r2, sub_coord, False)

        region = sorted(label_of_atom)
        translation_maps = []
        for k in range(len(translations)):
            image = {label_of_atom[i]: label_of_atom.get(int(copies[i, k])) for i in region}
            translation_maps.append(image if None not in image.values() else None)
        operations = [{"name": name, "swaps_sides": swaps,
                       "map": {label_of_atom[a]: label_of_atom[i] for a, i in atom_map.items()}}
                      for name, swaps, atom_map in find_operations(matcher, coords, region, dx, n_hat, basis,
                                                                    translations)]
        twin = next((op for op in operations if op["swaps_sides"]), None)
        interfaces[str(b)] = {
            "plane": float(plane_x),
            "kind": kinds[b],
            "twin_operation": twin["name"] if twin else None,
            "twin_map": twin["map"] if twin else None,
            "operations": operations,
            "translation_maps": translation_maps,
        }

    grid, primitive = describe_repeats(translations, basis)
    geometry = {
        "normal_hkl": tuple(int(v) for v in hkl),
        "n_hat": n_hat.tolist(),
        "period": float(period),
        "cell_inplane_vectors": [basis[0].tolist(), basis[1].tolist()],
        "translations": [t.tolist() for t in translations],
        "repeats": grid,
        "primitive_inplane_vectors": [primitive[0].tolist(), primitive[1].tolist()],
        "interfaces": interfaces,
    }
    return labels, geometry
