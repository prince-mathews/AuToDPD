"""The clean formation energy of the decorated interface, for cells that are not two equivalent interfaces.

The phase diagram measures every phase from the clean interface's formation energy per area. For a cell
of two equivalent interfaces that is (E_clean - N mu_host) / (2 A), and nothing more is needed. Otherwise
`run_search` works it out here (`clean_formation_energy`):

- copies stacked along the normal, no vacuum: (E_clean - N mu_host) / (n A) with n the number of defect
  interfaces in the cell, all taken as equivalent;
- surfaces only (a slab without a defect): the same with n the number of surfaces, which must be
  equivalent (checked: the slab's crystal must have one atom in its primitive cell);
- surfaces and defects: the surface energies are calculated and taken off. For each grain next to a
  surface, its bulk cell (`grain_bulk`) and a slab of it, at least as thick as the grain in the cell and
  with the same vacuum, are calculated with the search's own runner (same potential and settings):
  gamma_surface = (E_slab - m E_bulk_cell) / (2 A), m the bulk cells in the slab. Then
  gamma_defect = (E_clean - N mu_host - A * sum of the surfaces' gamma) / (n_defects A), and when a
  surface is the decorated interface, its own gamma_surface.

This is a fixed rule, to be replaced by one that checks the surface structure (e.g. a reconstruction of
the cell's surface, or which layer ends it): the reference slab is ideal bulk, relaxed, and both its faces
are equivalent only for a crystal with one atom in its primitive cell (fcc, bcc); for other crystals it
stops and asks for `ThermoReferences(clean_defect_formation_energy=...)`. A value given there is always used
instead. The reference energies are saved next to the results and reused when the run is started again.
"""

import contextlib
import json
import math
import os

import numpy as np

from autodpd.odyssey.grain_bulk import find_grain_bulk_cells
from autodpd.odyssey.result_cache import structure_key

EV_PER_A2_TO_J_PER_M2 = 16.021766


def clean_formation_energy(defect_structure, geometry, interface, references, area, runner, defect_name, *,
                           defect_site_distance_cutoff, poll_interval, max_restarts, references_path, log):
    """The clean formation energy per area [eV/A^2] of the decorated `interface` for `references`, or None
    for a cell of two equivalent interfaces (the phase diagram's own formula then gives it). See the module
    docstring. `area` is the defect area of the cell [A^2]; `runner` as given to run_search; `references_path`
    the JSON file the reference energies are kept in."""
    kinds = {key: info.get("kind", "defect") for key, info in geometry["interfaces"].items()}
    defects = [key for key, kind in kinds.items() if kind == "defect"]
    surfaces = [key for key, kind in kinds.items() if kind == "surface"]
    excess = references.energy_clean_defect - references.n_atoms_cell * references.mu_host
    given = references.clean_defect_formation_energy

    if not surfaces:
        value = excess / (len(defects) * area)
        if given is not None and not math.isclose(given, value, rel_tol=1e-3, abs_tol=1e-6):
            raise ValueError(f"references.clean_defect_formation_energy = {given} eV/A^2, but this cell has no vacuum "
                             f"and its {len(defects)} defect interfaces give (E_clean - N mu_host) / "
                             f"({len(defects)} A) = {value:.6f} eV/A^2; leave it out and it is computed")
        if len(defects) == 2:
            return None
        log(f"The cell holds {len(defects)} defect interfaces (taken as equivalent): clean formation energy "
            f"(E_clean - N mu_host) / ({len(defects)} A) = {_both_units(value)}")
        return value

    log(f"The cell has {len(surfaces)} surface(s) (interface(s) {', '.join(surfaces)}) and {len(defects)} defect "
        f"interface(s)" + (f" ({', '.join(defects)})" if defects else ""))
    if given is not None:
        log(f"Clean formation energy of interface {interface}: {_both_units(given)}, as given "
            f"(references.clean_defect_formation_energy)")
        return given

    grains = find_grain_bulk_cells(defect_structure, defect_site_distance_cutoff=defect_site_distance_cutoff,
                                   geometry=geometry, log=log)
    grain_of = {}
    for surface in surfaces:
        grain = next((g for g in grains if surface in g.ends), None)
        if grain is None:
            raise ValueError(f"the grain next to surface {surface} has no crystal interior to read its bulk from, "
                             f"so its surface energy cannot be calculated; use a thicker grain, or pass "
                             f"ThermoReferences(clean_defect_formation_energy=...)")
        if len(grain.motif_symbols) != 1 or grain.bulk_cell is None:
            why = ("its crystal has more than one atom in the primitive cell, so the two faces of a reference "
                   "slab need not be equivalent" if len(grain.motif_symbols) != 1
                   else "no stacking repeat along the normal was found")
            raise ValueError(f"the surface energy of surface {surface} is not calculated: {why}. Pass "
                             f"ThermoReferences(clean_defect_formation_energy=...) [eV/A^2]")
        grain_of[surface] = grain

    if not defects:
        value = excess / (len(surfaces) * area)
        log(f"No defect interface: the {len(surfaces)} surfaces (one atom in the primitive cell, so equivalent) give "
            f"the clean formation energy (E_clean - N mu_host) / ({len(surfaces)} A) = {_both_units(value)}")
        return value

    unique = []
    for grain in grain_of.values():
        if not any(grain is g for g in unique):
            unique.append(grain)
    n_hat = np.asarray(geometry["n_hat"], dtype=float)
    period = float(geometry["period"])
    names, structures, repeats = [], [], []
    for number, grain in enumerate(unique, start=1):
        thickness = (grain.region[1] - grain.region[0]) % period
        vacuum = _vacuum_next_to(grain, geometry, period)
        slab, m = reference_slab(grain, thickness, vacuum, n_hat)
        base = _job_safe(f"{defect_name}_surfref{number}")
        names += [f"{base}_bulk", f"{base}_slab"]
        structures += [grain.bulk_cell, slab]
        repeats.append(m)
        cell_area = float(np.linalg.norm(np.cross(*grain.inplane_vectors)))
        if not math.isclose(cell_area, area, rel_tol=1e-6):
            raise RuntimeError(f"the reference cells' in-plane area ({cell_area:.4f} A^2) is not the defect area "
                               f"({area:.4f} A^2)")
        log(f"Surface reference {number}: grain between interfaces {grain.ends[0]} and {grain.ends[1]}; bulk cell of "
            f"{len(grain.bulk_cell)} atoms, slab of {m} bulk cell(s) ({len(slab)} atoms, "
            f"{m * np.linalg.norm(grain.repeat_vector):.2f} A thick) with {vacuum:.2f} A of vacuum")

    energies = _calculate_or_reuse(runner, names, structures, references_path, poll_interval, max_restarts, log)
    gamma = {}
    for number, (grain, m) in enumerate(zip(unique, repeats), start=1):
        base = _job_safe(f"{defect_name}_surfref{number}")
        e_bulk, e_slab = energies[f"{base}_bulk"], energies[f"{base}_slab"]
        gamma[id(grain)] = (e_slab - m * e_bulk) / (2 * area)
        per_atom = e_bulk / len(grain.bulk_cell)
        log(f"Surface reference {number}: E_bulk = {e_bulk:.6f} eV ({per_atom:.6f} eV/atom; mu_host = "
            f"{references.mu_host:.6f} eV), E_slab = {e_slab:.6f} eV -> surface energy "
            f"{_both_units(gamma[id(grain)])}")
        if abs(per_atom - references.mu_host) > 1e-3:
            log(f"WARNING: the bulk energy per atom of surface reference {number} differs from mu_host by "
                f"{1000 * (per_atom - references.mu_host):.1f} meV/atom; mu_host should come from the same potential "
                f"and settings, or the difference ends up in the formation energies")

    if interface in surfaces:
        value = gamma[id(grain_of[interface])]
        log(f"Clean formation energy of interface {interface} (a surface): its surface energy, {_both_units(value)}")
        return value
    surface_total = sum(gamma[id(grain_of[s])] for s in surfaces)
    value = (excess - area * surface_total) / (len(defects) * area)
    log(f"Clean formation energy of interface {interface}: (E_clean - N mu_host - A x {len(surfaces)} surface "
        f"energies) / ({len(defects)} A) = {_both_units(value)}"
        + (f" (the {len(defects)} defect interfaces taken as equivalent)" if len(defects) > 1 else ""))
    return value


def reference_slab(grain, thickness, vacuum, n_hat):
    """A slab of `grain`'s bulk cell repeated along the normal to at least `thickness` [A], with a vacuum gap of
    `vacuum` [A] between its outermost atoms through the periodic boundary (measured as the cell's vacuum is).
    Returns (ase.Atoms, number of bulk cells in it)."""
    n_hat = np.asarray(n_hat, dtype=float)
    length = float(np.linalg.norm(grain.repeat_vector))
    m = max(1, math.ceil(thickness / length - 1e-9))
    slab = grain.bulk_cell.repeat((1, 1, m))
    u = slab.positions @ n_hat
    stack = m * np.asarray(grain.repeat_vector)
    cell = np.array(slab.cell)
    cell[2] = stack + ((u.max() - u.min()) + vacuum - stack @ n_hat) * n_hat
    slab.set_cell(cell, scale_atoms=False)
    return slab, m


def calculate_structures(runner, names, structures, *, poll_interval, max_restarts, log):
    """Energies {name: E} of the structures, calculated with a runner made from `runner` (as given to
    run_search: a description with build(namer, log), or a factory) in one round of its own."""
    namer = _FixedStructures(names, structures)
    built = runner.build(namer, log) if hasattr(runner, "build") else runner(namer)
    candidates = [frozenset({i}) for i in range(len(names))]
    with contextlib.ExitStack() as stack:
        if hasattr(built, "__enter__"):
            built = stack.enter_context(built)
        futures = built.submit(candidates, 0)
        status, job_names = built.wait_for_completion(candidates, 0, futures, poll_interval=poll_interval,
                                                      max_restarts=max_restarts)
        table = built.extract_round_results(candidates, 0, status, job_names, np.array(names))
        built.cleanup_round(candidates, status, job_names)
    energies = {names[row["Site_indices"][0]]: float(row["Energy"]) for _, row in table.iterrows()}
    missing = [name for name in names if name not in energies]
    if missing:
        raise RuntimeError(f"the reference calculation(s) {missing} did not finish; see the log above")
    return energies


class _FixedStructures:
    """A namer (see JobNamer) for a fixed list of structures: candidate {i} is structure i, named names[i]."""

    def __init__(self, names, structures):
        self.names = list(names)
        self.structures = list(structures)

    def name_for(self, candidate, n_solute):
        (i,) = tuple(candidate)
        return self.names[i], (i,)

    def structure_for(self, candidate):
        (i,) = tuple(candidate)
        return self.structures[i].copy()


def _calculate_or_reuse(runner, names, structures, path, poll_interval, max_restarts, log):
    keys = {name: structure_key(structure) for name, structure in zip(names, structures)}
    if os.path.exists(path):
        with open(path) as handle:
            saved = json.load(handle)
        if saved.get("structures") == keys:
            log(f"Surface references: reusing the energies in {path}")
            return {name: float(e) for name, e in saved["energies"].items()}
        log(f"Surface references: {path} belongs to other structures; calculating again")
    log(f"Surface references: calculating {len(names)} structure(s) with the search's runner")
    energies = calculate_structures(runner, names, structures, poll_interval=poll_interval,
                                    max_restarts=max_restarts, log=log)
    with open(path, "w") as handle:
        json.dump({"structures": keys, "energies": energies}, handle, indent=1)
    return energies


def _vacuum_next_to(grain, geometry, period):
    """Width of the vacuum gap at a surface end of `grain`."""
    for end in grain.ends:
        info = geometry["interfaces"][end]
        if info.get("kind") != "surface":
            continue
        for gap in geometry["vacuum"]:
            if min(_circular(info["plane"], gap["start"], period), _circular(info["plane"], gap["end"], period)) < 1e-6:
                return float(gap["width"])
    raise RuntimeError(f"no vacuum gap found next to the grain between interfaces {grain.ends}")


def _circular(a, b, period):
    return abs((a - b + period / 2) % period - period / 2)


def _job_safe(name):
    """Sanitized as pyiron does (and JobNamer)."""
    return name.replace("-", "m").replace(".", "d")


def _both_units(value):
    return f"{1000 * value:.3f} meV/A^2 ({value * EV_PER_A2_TO_J_PER_M2:.4f} J/m^2)"
