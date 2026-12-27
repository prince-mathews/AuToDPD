"""What makes two calculations, or two searches, the same: the solute, the structure and how energies are calculated.

Two places need it. A finished pyiron job is found by its name alone, and a checkpoint by its path, so with another
potential, solute or structure behind the same name or path, old energies would silently be used as new ones. Both
are compared with what is asked for now (`difference_between_structures`, `difference_between_settings`), and a
difference is refused with a message that says what differs.
"""

import os

import numpy as np

from autodpd.odyssey.result_cache import _canonical, describe_setup

POSITION_TOLERANCE = 0.01  # [A] the same structure relaxed or stored twice differs by less than this
# not part of the identity: the command (another path to LAMMPS or launcher) does not say what is calculated
IGNORED_SETTINGS = ("lmp_command",)


class DifferentCalculationError(RuntimeError):
    """A finished job has the name of the calculation asked for, but was calculated with another structure or other
    settings. Restarting cannot help, so the run stops (`PyironRunner.wait_for_completion`)."""


def _without_folders(value):
    """`value` with every path in it cut to its file name, so a moved potential file is still the same one. Only
    words that start like a path are cut: LAMMPS styles have a slash too (`eam/alloy`, `pe/atom`)."""
    if isinstance(value, dict):
        return {k: _without_folders(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_folders(v) for v in value]
    if isinstance(value, str):
        return " ".join(os.path.basename(word) or word if word.startswith(("/", "./", "../", "~")) else word
                        for word in value.split())
    if isinstance(value, float) and np.isnan(value):
        return "nan"  # an empty cell of the potential table; nan is not equal to itself
    return value


def comparable_settings(settings):
    """A stage's settings as plain data to compare: without the ones that are not set (None or empty) and
    those that do not change the result, and without the folders of files."""
    plain = _without_folders(_canonical(settings))
    return {k: v for k, v in plain.items() if k not in IGNORED_SETTINGS and v not in (None, {}, [], "")}


def difference_between_settings(old, new):
    """The names of the settings that differ between two `comparable_settings`, or None."""
    names = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    return ", ".join(names) or None


def structure_record(structure):
    """What identifies a structure, as plain data."""
    fixed = set()
    for constraint in getattr(structure, "constraints", None) or []:
        if hasattr(constraint, "get_indices"):
            fixed.update(int(i) for i in constraint.get_indices())
    return {"symbols": list(structure.get_chemical_symbols()), "positions": np.array(structure.positions, dtype=float),
            "cell": np.array(structure.cell, dtype=float), "fixed_atoms": sorted(fixed)}


def difference_between_structures(old, new):
    """What differs between two `structure_record`s, in words, or None. Positions are compared to
    `POSITION_TOLERANCE`, across the periodic boundaries."""
    if len(old["symbols"]) != len(new["symbols"]):
        return f"the number of atoms ({len(old['symbols'])}, now {len(new['symbols'])})"
    if old["symbols"] != new["symbols"]:
        return "the elements of the atoms"
    if np.abs(old["cell"] - new["cell"]).max() > POSITION_TOLERANCE:
        return "the cell"
    shift = np.linalg.solve(new["cell"].T, (new["positions"] - old["positions"]).T).T
    distance = np.linalg.norm((shift - np.round(shift)) @ new["cell"], axis=1).max()
    if distance > POSITION_TOLERANCE:
        return f"the positions of the atoms (by up to {distance:.2f} A)"
    if old["fixed_atoms"] != new["fixed_atoms"]:
        return f"the fixed atoms ({len(old['fixed_atoms'])}, now {len(new['fixed_atoms'])})"
    return None


def search_identity(solute, structure, runner):
    """What a checkpoint belongs to: the solute, the clean structure of the search (with its fixed atoms) and
    every stage's settings. A runner without `stages` (one of your own) has no settings to compare."""
    stages = getattr(runner, "stages", None)
    calculation = None
    if stages:
        description = describe_setup(stages, getattr(runner, "chain_stages", True))
        calculation = {f"stage {i} {name}" if len(stages) > 1 else name: value
                       for i, stage in enumerate(description["stages"], start=1)
                       for name, value in {"job_function": stage["function"],
                                           **comparable_settings(stage["settings"])}.items()}
        if len(stages) > 1:
            calculation["chain_stages"] = bool(description.get("chain_stages", False))
    return {"solute": str(solute), "structure": structure_record(structure), "calculation": calculation}


def difference_between_searches(old, new):
    """What differs between two `search_identity`s, in words, or None."""
    differences = []
    if old["solute"] != new["solute"]:
        differences.append(f"the solute ({old['solute']}, now {new['solute']})")
    structure = difference_between_structures(old["structure"], new["structure"])
    if structure:
        differences.append(structure)
    if old["calculation"] is not None and new["calculation"] is not None:
        settings = difference_between_settings(old["calculation"], new["calculation"])
        if settings:
            differences.append(f"the calculation settings ({settings})")
    return "; ".join(differences) or None
