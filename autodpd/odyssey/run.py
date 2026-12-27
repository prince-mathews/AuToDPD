"""One-call entry point: defect structure in, search results out.

`run_search` does the whole set-up (site identification, interface choice, the symmetry of the
sites, job namer, phase diagram seeded with the clean baseline, search) and returns a
`SearchResult`. Nothing here depends on a workflow framework, so it is
equally usable from a script, a notebook or as the body of a workflow node.
"""

import contextlib
import dataclasses
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from ase.data import chemical_symbols

from autodpd.dpd import AutoRange, DefectPhaseDiagram
from autodpd.odyssey.defect_cell_reduction import _read_structure, _translations, defect_area
from autodpd.odyssey.logging_utils import Logger
from autodpd.odyssey.naming import JobNamer
from autodpd.odyssey.relaxation_check import RelaxationCheck, grain_interior_constraint
from autodpd.odyssey.search import Search
from autodpd.odyssey.search_identity import search_identity
from autodpd.odyssey.settings import SearchSettings, ThermoReferences
from autodpd.odyssey.site_identification import identify_defect_sites
from autodpd.odyssey.sites import choose_interface, describe_symmetry, list_interface_ids, symmetry_permutations
from autodpd.odyssey.strategies import strategy_from
from autodpd.odyssey.surface_references import clean_formation_energy


@dataclass
class SearchResult:
    """What a finished search hands back.

    results : every evaluated configuration, without the structure columns (the full table, with
        them, is in `out_path`: `autodpd.odyssey.results_store.load_results(out_path)`).
    dpd : the DefectPhaseDiagram with one phase per completed n_solute.
    mu_history : mu* per n_solute.
    sites, interface : the labels of the candidate sites and the id of the decorated interface.
    dft : with `run_search(..., dft=...)`, the `DftVerifier`, no longer watching its jobs; None without DFT.
        `dft.results` and `dft.report()` give the DFT results finished so far, `dft.pending()` and `dft.answer()`
        the configurations waiting for your decision, and `with result.dft as dft: dft.wait()` carries on.
    out_path : the results file of the search.
    """

    results: pd.DataFrame
    dpd: DefectPhaseDiagram
    mu_history: dict
    sites: np.ndarray
    interface: str
    dft: Optional[object] = None
    out_path: Optional[str] = None

    def dpd_structures(self, temperature=0, stable_only=False):
        """The configurations in the phase diagram, with their initial and relaxed structures and where each
        is stable (see `autodpd.odyssey.provenance.dpd_structures`)."""
        from autodpd.odyssey.provenance import dpd_structures
        return dpd_structures(self.out_path, dpd=self.dpd, temperature=temperature, stable_only=stable_only)


def _check_inputs(defect_structure, solute, mu_range, defect_site_distance_cutoff):
    """Fails early, with a message that says what to change, instead of deep inside the search."""
    for attribute in ("positions", "cell"):
        if not hasattr(defect_structure, attribute):
            raise TypeError(f"defect_structure must be a structure with `positions` and `cell` (an ASE or pyiron "
                            f"structure); got {type(defect_structure).__name__}")
    if solute not in chemical_symbols[1:]:
        raise ValueError(f"solute {solute!r} is not a chemical symbol (e.g. 'Nb')")
    if isinstance(mu_range, str):
        if mu_range != "auto":
            raise ValueError(f"mu_range must be \"auto\", an AutoRange or (low, high); got {mu_range!r}")
    elif not isinstance(mu_range, AutoRange) and (len(mu_range) != 2 or not mu_range[0] < mu_range[1]):
        raise ValueError(f"mu_range must be \"auto\", an AutoRange or (low, high) with low < high; got {mu_range!r}")
    if not defect_site_distance_cutoff > 0:
        raise ValueError(f"defect_site_distance_cutoff must be positive (Angstrom); "
                         f"got {defect_site_distance_cutoff!r}")


def _interface_chooser(interface_ids, interface):
    """What `choose_interface` calls to pick the interface: the given one (which must exist), or an
    interactive question when none was given and there is more than one."""
    if interface is not None:
        interface = str(interface)
        if interface not in interface_ids:
            raise ValueError(f"interface {interface!r} was not detected; the detected interfaces are {interface_ids}")
        return lambda _prompt: interface

    def ask(prompt):
        try:
            return input(prompt)
        except (EOFError, OSError):
            raise ValueError(f"{len(interface_ids)} interfaces were detected ({interface_ids}) and there is no "
                             f"terminal to ask which to decorate; pass interface=<id>") from None

    return ask


def _warn_about_copies_along_the_normal(structure, geometry, log, tol=0.05):
    """A warning when the cell is several copies of a smaller cell stacked along the normal: every
    calculation is then larger than needed (the results stay right)."""
    cell, coords, symbols = _read_structure(structure)
    n_hat = np.asarray(geometry["n_hat"], dtype=float)
    found = [shift for shift, _ in _translations(coords, symbols, cell, tol)]
    along = [t for t in found if abs(t @ n_hat) > tol]
    if not along:
        return
    copies = len(found) // max(1, len(found) - len(along))
    shift = min(along, key=lambda t: abs(t @ n_hat))
    log(f"WARNING: the cell is {copies} copies of a smaller cell stacked along the interface normal (a shift of "
        f"[{', '.join(f'{c:.2f}' for c in shift)}] A maps every atom onto an atom of the same element), so every "
        f"calculation is {copies} times larger than needed; reduce_defect_cell(structure) in "
        f"autodpd.odyssey.defect_cell_reduction gives the smallest cell")


def _check_runner_for_fixed_atoms(runner):
    """Fixed atoms (`fix_grain_interiors`) work in LAMMPS stages with a fixed cell only: refuses the rest before
    anything is calculated, with what to change. A runner without `stages` (one of your own) is not checked."""
    from autodpd.odyssey.lammps_runner import run_lammps_job

    for i, stage in enumerate(getattr(runner, "stages", None) or [], start=1):
        if stage.job_function is not run_lammps_job:
            raise ValueError(f"fix_grain_interiors fixes atoms in LAMMPS stages only, but stage {i} runs "
                             f"{getattr(stage.job_function, '__name__', stage.job_function)}; check the best "
                             f"configurations with DFT through dft=DftSpec(...), which relaxes them freely")
        options = stage.job_kwargs.get("minimization_options") or {}
        if options.get("pressure") is not None:
            raise ValueError(f"fix_grain_interiors cannot be combined with relaxing the cell (stage {i} has "
                             f"minimization_options pressure={options['pressure']!r}): the box would be scaled "
                             f"while the fixed atoms stay put, which strains the grains. Relax the cell of the "
                             f"clean defect beforehand and search at fixed cell")


def run_search(defect_structure, solute, defect_name, runner, *,
               settings: SearchSettings, references: ThermoReferences, strategy, out_path, checkpoint_path,
               log=None, log_path=None, mu_range="auto",
               defect_site_distance_cutoff=5.0,
               site_kwargs: Optional[dict] = None, interface: Optional[str] = None, dft=None,
               fix_grain_interiors: Optional[float] = None):
    """Find the defect sites of `defect_structure`, search for the best solute arrangements and
    return a `SearchResult`.

    defect_structure : ASE/pyiron structure of the (already repeated) simulation cell with
        the planar defect (symmetric or not), possibly several repeats of the interface unit in the plane.
        Not modified.
    solute : chemical symbol of the solute.
    defect_name : used in job names, plot and log file names.
    runner : what to calculate with. Either plain data with a `build(namer, log)` method, such as
        `autodpd.odyssey.lammps_runner.LammpsSpec`, or a function `make_runner(namer) -> runner`.
        The runner needs the namer, which is built from the identified sites, hence a description
        or a factory instead of a ready runner. A runner that is a context manager (as
        `PyironRunner` is) is entered and exited here.
    settings, references : see SearchSettings and ThermoReferences. `references` supply the
        clean-defect baseline of the phase diagram and mu*. The defect area is computed from the cell
        (`defect_cell_reduction.defect_area`). For a cell that
        is not two equivalent interfaces (surfaces next to vacuum, or copies stacked along the normal), the
        clean interface's formation energy is worked out first (`autodpd.odyssey.surface_references`; with
        surfaces and a defect, by calculating reference bulk cells and slabs with `runner`), unless
        `references.clean_defect_formation_energy` is given.
    log, log_path : a function taking a message, or a file to write the progress log to (and print);
        with neither, messages are only printed.
    out_path, checkpoint_path : result pickle and checkpoint; an existing checkpoint is resumed.
    strategy : how configurations are chosen (required): plain settings (`BeamSearchSettings`,
        `GeneticSettings`) or a ready `Strategy` object.
    mu_range : "auto" (default), an `autodpd.dpd.AutoRange`, or (low, high): the solute chemical potential
        range of the phase diagram, relative to the solute's bulk [eV]. The automatic range is worked out from
        the chemical potentials at which the stable phase changes, with a border and rounded ends, and is
        recomputed every round, so it follows the phases the search finds. `AutoRange(upper=..., margin=...,
        margin_fraction=..., round_to=...)` changes its settings; (low, high) fixes the range shown, while the
        stable phases are still found over the automatic range widened to include it.
    defect_site_distance_cutoff, site_kwargs : passed to `identify_defect_sites` (site_kwargs for
        anything else, e.g. {"normal": (1, 1, 4)}, {"repeats": (2, 3)} or {"detection": "anomaly"}).
        The repeats and symmetry operations found are logged before anything is calculated.
    interface : id of the interface to decorate ("0", "1", ...). Needed when more than one is
        detected and there is no terminal to ask on; None asks at the prompt in that case.
    dft : optional DFT verification of every round's best configurations, as plain data
        (`autodpd.odyssey.dft_stage.DftSpec`) or a function `make_verifier(namer, sites) -> DftVerifier`.
        The DFT jobs run alongside the search and never hold it up; they are left running at the end unless
        `DftSpec.wait_at_end` is set.
    fix_grain_interiors : None (default), or a distance [A]: every atom farther than this from all interface
        planes is fixed in the LAMMPS relaxations (ASE `FixAtoms`, LAMMPS `fix setforce 0 0 0`), so the grains
        cannot slide against each other while both interfaces relax freely (see
        `autodpd.odyssey.relaxation_check`). `defect_structure` must be the clean defect relaxed with the same
        potential, so the fixed atoms sit in equilibrium and `references.energy_clean_defect` holds as it is.
        DFT verification relaxes the structures freely. The atoms fixed per grain are logged; a distance that
        fixes no atom of some grain is refused.
    Every relaxation is checked for grains sliding and changes at the undecorated interface, and flagged above
    `settings.sliding_tolerance` (see `SearchSettings.exclude_sliding`).
    """
    _check_inputs(defect_structure, solute, mu_range, defect_site_distance_cutoff)
    hosts = set(defect_structure.get_chemical_symbols()) - {solute}
    intermetallics = [(i.name, i.solute_chemical_potential(solute, hosts, references.mu_host))
                      for i in references.intermetallics]  # a wrong formula fails here, before any set-up
    strategy = strategy_from(strategy)  # fails here, before any set-up, if none or a wrong one is given
    for path in (out_path, checkpoint_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if log is None:
        log = Logger(log_path) if log_path else print

    labels_all, planes, geometry = identify_defect_sites(
        coords=np.array(defect_structure.positions), lattice=np.array(defect_structure.cell),
        defect_site_distance_cutoff=defect_site_distance_cutoff, return_geometry=True, **(site_kwargs or {}))
    if not labels_all:
        raise ValueError("no defect sites were found in the structure (neither by mirror symmetry nor by "
                         "the coordination anomaly alone); check the cell, or pass the interface normal via "
                         "site_kwargs={'normal': (h, k, l)}")

    chooser = _interface_chooser(list_interface_ids(labels_all), interface)
    site_labels, chosen_interface = choose_interface(labels_all, planes, defect_site_distance_cutoff, chooser=chooser,
                                                     geometry=geometry)
    sites = np.array(list(site_labels.keys()))
    indices = np.array(list(site_labels.values()))
    # what was found, shown before anything runs so the user can check it
    for line in describe_symmetry(geometry, chosen_interface, len(sites)):
        log(line)
    site_permutations = symmetry_permutations(sites, geometry)
    log(f"{len(sites)} sites; configurations related by any of the {len(site_permutations)} symmetry "
        f"operations are calculated once")

    relaxation_check = RelaxationCheck(geometry, chosen_interface, defect_site_distance_cutoff,
                                       settings.sliding_tolerance)
    search_structure = defect_structure
    if fix_grain_interiors is not None:
        fixed, lines = grain_interior_constraint(defect_structure, geometry, fix_grain_interiors)
        search_structure = defect_structure.copy()
        search_structure.set_constraint(list(defect_structure.constraints) + [fixed])
        log(f"Fixed in the LAMMPS relaxations: the {len(fixed.get_indices())} atoms farther than "
            f"{fix_grain_interiors} A from every interface (fix_grain_interiors)")
        for line in lines:
            log(line)

    area = defect_area(defect_structure.cell, geometry)  # one interface plane of this cell, for any cell shape
    log(f"Defect area {area:.3f} A^2 (one interface plane of the cell)")
    _warn_about_copies_along_the_normal(defect_structure, geometry, log)

    # the clean interface's formation energy, for a cell that is not two equivalent interfaces (surfaces next to
    # vacuum, or copies stacked along the normal); None keeps the phase diagram's two-interface formula
    references_path = os.path.join(os.path.dirname(os.path.abspath(out_path)), f"{defect_name}_surface_references.json")
    clean = clean_formation_energy(defect_structure, geometry, chosen_interface, references, area, runner,
                                   defect_name,
                                   defect_site_distance_cutoff=defect_site_distance_cutoff,
                                   poll_interval=settings.poll_interval, max_restarts=settings.max_restarts,
                                   references_path=references_path, log=log)
    references = dataclasses.replace(references, clean_defect_formation_energy=clean)

    dpd = DefectPhaseDiagram(solute_element=solute, mu_solute=mu_range if isinstance(mu_range, (str, AutoRange)) else list(mu_range),
                             mu_host=references.mu_host,
                             mu_solute_bulk=references.mu_solute_bulk, temperatures=0)
    dpd.add_phase("clean defect", n_solute=0, n_total=references.n_atoms_cell, e_alloy=references.energy_clean_defect,
                  e_pure=references.energy_clean_defect, area=area,
                  clean_formation_energy=references.clean_defect_formation_energy)

    for name, mu_solute in intermetallics:
        dpd.add_intermetallic(name, mu_solute)
        mu = mu_solute - references.mu_solute_bulk
        log(f"Intermetallic {name}: forms at a solute chemical potential of {mu:+.3f} eV relative to bulk {solute}; "
            + ("defect phases stable only above it are metastable against it" if mu <= 0 else
               f"above bulk {solute} itself, so it is not stable with these energies (check them)"))

    namer = JobNamer(search_structure, indices, sites, solute, defect_name)
    runner = runner.build(namer, log) if hasattr(runner, "build") else runner(namer)
    if fix_grain_interiors is not None:
        _check_runner_for_fixed_atoms(runner)

    verifier = None
    if dft is not None:
        dft_namer = namer if fix_grain_interiors is None else \
            JobNamer(defect_structure, indices, sites, solute, defect_name)  # DFT relaxes freely
        verifier = dft.build(dft_namer, list(sites), log) if hasattr(dft, "build") else dft(dft_namer, list(sites))

    def search_with(runner, verifier):
        search = Search(sites=sites, site_permutations=site_permutations, runner=runner, dpd=dpd,
                        defect_name=defect_name, settings=settings, references=references, defect_area=area, log=log,
                        out_path=out_path, checkpoint_path=checkpoint_path, strategy=strategy, dft=verifier,
                        dft_wait_at_end=getattr(dft, "wait_at_end", False), relaxation_check=relaxation_check,
                        identity=search_identity(solute, search_structure, runner))
        search.resume_or_init()
        results = search.run()
        return SearchResult(results=results, dpd=dpd, mu_history=dict(search.mu_history),
                            sites=sites, interface=chosen_interface,
                            dft=verifier, out_path=out_path)

    with contextlib.ExitStack() as stack:
        if hasattr(runner, "__enter__"):
            runner = stack.enter_context(runner)
        if verifier is not None:
            stack.enter_context(verifier)  # on leaving: stops watching, the DFT jobs keep running
        return search_with(runner, verifier)
