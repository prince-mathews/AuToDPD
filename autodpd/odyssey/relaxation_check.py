"""The grains of a cell with planar defects, and fixing their interiors.

A cell with interfaces is periodic along their normal, so it holds the grains between neighbouring interface
planes. Segregation at one interface should change that interface only. Some interatomic potentials resist the
grains sliding past each other far less than DFT does: a relaxation then slides one grain rigidly against the
other, and in a periodic cell that also rearranges the other, undecorated interface.

`grain_interior_constraint` fixes the atoms far from every interface (ASE `FixAtoms`), so the grains keep their
relative position while both interfaces relax freely (`run_search(..., fix_grain_interiors=...)`). The structure
must be the clean defect relaxed with the same potential: the fixed atoms then sit where they are in equilibrium,
and the clean defect's energy is the same with and without them.
"""

import numpy as np
from ase.constraints import FixAtoms

def _planes(geometry):
    """(sorted plane positions along the normal, their interface ids, n_hat, period)."""
    items = sorted(geometry["interfaces"].items(), key=lambda item: item[1]["plane"])
    planes = np.array([float(info["plane"]) for _, info in items])
    return planes, [key for key, _ in items], np.asarray(geometry["n_hat"], dtype=float), float(geometry["period"])


def _grains(positions, geometry):
    """For each atom: its grain (the index of the plane below it, cyclic), its distance to the plane below and
    to the plane above, and the thickness of that grain [A]."""
    planes, _, n_hat, period = _planes(geometry)
    u = (np.asarray(positions, dtype=float) @ n_hat) % period
    below = (np.searchsorted(planes, u, side="right") - 1) % len(planes)
    above = (below + 1) % len(planes)
    thickness = (planes[above] - planes[below]) % period
    thickness[thickness == 0] = period  # a single plane: one grain, the whole period
    to_below = (u - planes[below]) % period
    return below, to_below, thickness - to_below, thickness


def grain_interior_constraint(structure, geometry, distance):
    """`FixAtoms` on every atom farther than `distance` [A] from every interface plane, and a description of
    them per grain for the log. Raises ValueError if a grain holding atoms has none that far, since its position
    would then not be fixed: the message says how thick the grain is and the largest distance that works."""
    if not distance > 0:
        raise ValueError(f"fix_grain_interiors must be a positive distance in Angstrom; got {distance!r}")
    planes, ids, _, period = _planes(geometry)
    grain, to_below, to_above, thickness = _grains(structure.positions, geometry)
    clearance = np.minimum(to_below, to_above)
    fixed = clearance > distance
    lines = []
    for g in sorted(set(grain)):
        members = grain == g
        lower, upper = ids[g], ids[(g + 1) % len(ids)]
        span = f"the grain between interfaces {lower} and {upper} ({thickness[members][0]:.1f} A thick)"
        if not fixed[members].any():
            raise ValueError(
                f"fix_grain_interiors={distance}: {span} has no atom farther than {distance} A from both interfaces, "
                f"so its position would not be fixed. The largest distance that fixes atoms in it is "
                f"{clearance[members].max():.2f} A; give less than that, or a thicker cell.")
        lines.append(f"  {span}: {int(fixed[members].sum())} of {int(members.sum())} atoms fixed")
    return FixAtoms(indices=np.flatnonzero(fixed)), lines
