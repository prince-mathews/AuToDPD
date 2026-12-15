"""The grains of a cell with planar defects: fixing their interiors, and checking relaxations for grains that slid.

A cell with interfaces is periodic along their normal, so it holds the grains between neighbouring interface
planes. Segregation at one interface should change that interface only. Some interatomic potentials resist the
grains sliding past each other far less than DFT does: a relaxation then slides one grain rigidly against the
other, and in a periodic cell that also rearranges the other, undecorated interface. Two tools deal with it:

- `grain_interior_constraint`: fixes the atoms far from every interface (ASE `FixAtoms`), so the grains keep their
  relative position while both interfaces relax freely (`run_search(..., fix_grain_interiors=...)`). The
  structure must be the clean defect relaxed with the same potential: the fixed atoms then sit where they are
  in equilibrium, and the clean defect's energy is the same with and without them.
- `RelaxationCheck`: measures, for every relaxed configuration, how far the grains slid against each other
  (`Grain_slide`) and how much the undecorated interfaces changed relative to their grains
  (`Pure_interface_change`), and flags those above a tolerance (`Flagged_relaxation`).

Every grain's rigid motion is the median displacement of the atoms in its middle third along the normal, which
the interfaces do not reach.
"""

from dataclasses import dataclass

import numpy as np
from ase.constraints import FixAtoms

INTERIOR_SHARE = 1 / 3  # the middle third of a grain gives its rigid motion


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


def displacements(initial, final):
    """Displacement of every atom from `initial` to `final` [A], by the minimum image in `initial`'s cell."""
    d = np.asarray(final.get_scaled_positions(wrap=False)) - np.asarray(initial.get_scaled_positions(wrap=False))
    d -= np.round(d)
    return d @ np.asarray(initial.cell)


@dataclass
class RelaxationCheck:
    """Measures every relaxation for grains sliding against each other and changes at undecorated interfaces.

    geometry : from `identify_defect_sites(..., return_geometry=True)`.
    decorated : id of the decorated interface.
    interface_cutoff : atoms within this distance of an undecorated interface (of kind "defect") count as
        that interface's [A] (the site cutoff).
    tolerance : a relaxation is flagged when the grains slid, or an undecorated interface changed, by more than
        this [A].
    """

    geometry: dict
    decorated: str
    interface_cutoff: float
    tolerance: float = 0.3

    def measure(self, initial, final):
        """(Grain_slide, Pure_interface_change) [A]: the largest in-plane rigid shift between the grains on the two
        sides of any interface, and the largest displacement of an atom near an undecorated interface relative to
        its own grain. NaN where it cannot be measured (no grain interior, no undecorated interface)."""
        planes, ids, n_hat, _ = _planes(self.geometry)
        d = displacements(initial, final)
        grain, to_below, to_above, thickness = _grains(initial.positions, self.geometry)
        interior = np.minimum(to_below, to_above) >= INTERIOR_SHARE * thickness
        shift = {g: np.median(d[(grain == g) & interior], axis=0)
                 for g in set(grain) if ((grain == g) & interior).any()}

        slides = []
        for k in range(len(planes)):  # interface k lies between grain k - 1 (below) and grain k (above)
            below, above = (k - 1) % len(planes), k
            if below in shift and above in shift and below != above:
                v = shift[above] - shift[below]
                slides.append(np.linalg.norm(v - (v @ n_hat) * n_hat))
        slide = max(slides) if slides else float("nan")

        changes = []
        for k, key in enumerate(ids):
            if key == self.decorated or self.geometry["interfaces"][key].get("kind", "defect") != "defect":
                continue
            near = ((grain == k) & (to_below <= self.interface_cutoff)) | \
                   ((grain == (k - 1) % len(planes)) & (to_above <= self.interface_cutoff))
            for g in set(grain[near]):
                members = near & (grain == g)
                if g in shift:
                    changes.append(np.linalg.norm(d[members] - shift[g], axis=1).max())
        change = max(changes) if changes else float("nan")
        return float(slide), float(change)

    def add_columns(self, df):
        """`df` (with Initial_structure and Final_structure) with the columns Grain_slide, Pure_interface_change
        [A] and Flagged_relaxation (either above the tolerance). Rows without both structures get NaN and are not
        flagged."""
        values = [self.measure(a, b) if a is not None and b is not None else (float("nan"), float("nan"))
                  for a, b in zip(df["Initial_structure"], df["Final_structure"])]
        df = df.copy()
        df["Grain_slide"] = [v[0] for v in values]
        df["Pure_interface_change"] = [v[1] for v in values]
        df["Flagged_relaxation"] = [bool(v[0] > self.tolerance or v[1] > self.tolerance) for v in values]
        return df
