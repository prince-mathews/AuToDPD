"""Search orchestrator: grows `n_solute` from 1, one solute site at a
time, submitting/waiting/extracting each round via a runner, and stopping based on
thermodynamic accessibility rather than an arbitrary cutoff.

HOW configurations are chosen is up to a pluggable strategy (`autodpd.odyssey.strategies`):
`BeamSearch` or `Genetic`, or one of your own. It is always chosen explicitly (`strategy=`). The strategy plans each batch of
candidates and selects what is carried into the next round; this module does everything else --
the runner calls, checkpoints, provenance columns, mu* and the phase diagram.

See the module docstrings of `autodpd.odyssey.candidates`, `autodpd.odyssey.sites`,
`autodpd.odyssey.stopping` and `autodpd.odyssey.checkpoint` for the reasoning behind
exploration, momentum slots, counting symmetry-equivalent configurations once, and the
stopping criterion -- this module just wires them together into the round-by-round loop.

`n_solute_max` lets the user pin an explicit upper bound on the range of
concentrations they actually care about, instead of relying solely on the
mu* stopping criterion. Growth always still starts from n_solute=1 regardless
-- each round's candidates are built from the previous round's
survivors, so there's no way to jump straight to a higher
n_solute without that lineage. When `n_solute_max` is set, it REPLACES mu*-based
early stopping entirely (by explicit design choice): the search always runs
the full range up to `n_solute_max` (or the structural ceiling `n_sites`,
whichever is smaller), even if mu* would otherwise have called a stop
sooner. mu* is still computed, logged, and plotted every round regardless
-- it just does not end the search early when a range is given.
"""

import gc
import os
import time

import matplotlib.pyplot as plt
import pandas as pd

from autodpd.dpd import effective_chemical_potential
from autodpd.odyssey import results_store
from autodpd.odyssey.checkpoint import load_checkpoint, save_checkpoint
from autodpd.odyssey.round_state import RoundState
from autodpd.odyssey.rounds import conclude_round, record_selection
from autodpd.odyssey.run_lock import RunLock
from autodpd.odyssey.search_identity import difference_between_searches
from autodpd.odyssey.settings import SearchSettings, ThermoReferences
from autodpd.odyssey.sites import canonicalize, check_permutations
from autodpd.odyssey.stopping import has_stopped, update_progress_plot
from autodpd.odyssey.strategies import Plan, SearchContext, strategy_from
from autodpd.odyssey.strategies.base import eligible


class Search:
    def __init__(self, *, sites, site_permutations=None, runner, dpd, defect_name,
                 settings: SearchSettings, references: ThermoReferences, defect_area,
                 log, out_path, checkpoint_path, strategy, dft=None, dft_wait_at_end=False, relaxation_check=None,
                 identity=None):
        """The round loop that `autodpd.odyssey.run.run_search` sets up and runs; call `run_search`, which
        prepares everything given here from the defect structure.

        sites : labels of the candidate solute sites (n_sites is len(sites)).
        site_permutations : the symmetry of the sites, as permutations of their positions (a group,
            identity included); configurations related by one are exactly degenerate and calculated
            once. From `sites.symmetry_permutations(sites, geometry)`; `[tuple(range(n_sites))]`
            for no symmetry.
        settings : tunable search parameters (see SearchSettings).
        references : reference energies and cell quantities (see ThermoReferences).
        defect_area : area of one interface plane of the cell [A^2] (`defect_cell_reduction.defect_area`).
        strategy : how configurations are chosen (see `autodpd.odyssey.strategies`): plain settings
            (`BeamSearchSettings`, `GeneticSettings`) or a ready `Strategy`. Required.
        dft : optional `autodpd.odyssey.dft_stage.DftVerifier`. After every round it is given that round's
            best configurations and asked to move its DFT jobs along (it never blocks the search); with
            `dft_wait_at_end` the search also waits for all DFT jobs once the last round is done.
        relaxation_check : optional `autodpd.odyssey.relaxation_check.RelaxationCheck`. Every result is measured
            for grains sliding and changes at the undecorated interface as it arrives (columns Grain_slide,
            Pure_interface_change, Flagged_relaxation, Excluded); with `settings.exclude_sliding` the flagged
            ones are left out of the search (see `SearchSettings`). On resume, saved rounds without these
            columns are measured, and Excluded is set again from the current `exclude_sliding`.
        identity : what the search calculates (`autodpd.odyssey.search_identity.search_identity`), stored with the
            checkpoint; a checkpoint of a search that differs is not resumed. None: not checked.
        """
        if site_permutations is None:
            raise TypeError("Search needs site_permutations (the symmetry of the sites): "
                            "symmetry_permutations(sites, geometry), or [tuple(range(len(sites)))] for none")
        n_sites = len(sites)

        self.sites = sites
        self.n_sites = n_sites
        self.site_permutations = check_permutations(site_permutations, n_sites)
        self.runner = runner
        self.dpd = dpd
        self.defect_name = defect_name

        self.strategy = strategy_from(strategy)
        self.strategy.bind(SearchContext(sites=sites, site_permutations=self.site_permutations,
                                         canonicalize=self._canonicalize,
                                         max_calculations_per_round=settings.max_calculations_per_round))

        self.max_calculations_per_round = settings.max_calculations_per_round
        self.stop_after_n_positive_mu_star = settings.stop_after_n_positive_mu_star

        # n_solute_min is accepted for clarity/validation only -- growth always starts from
        # n_solute=1 regardless (see module docstring), so it currently has no other effect.
        self.n_solute_min = settings.n_solute_min
        self.n_solute_max = settings.n_solute_max
        self.n_solute_ceiling = min(n_sites, settings.n_solute_max) if settings.n_solute_max is not None else n_sites

        self.energy_clean_defect = references.energy_clean_defect
        self.n_atoms_cell = references.n_atoms_cell
        self.defect_area = defect_area
        self.mu_host = references.mu_host
        self.mu_solute_bulk = references.mu_solute_bulk
        self.clean_defect_formation_energy = references.clean_defect_formation_energy

        self.log = log
        self.out_path = out_path
        self.checkpoint_path = checkpoint_path
        self.round_state = RoundState(checkpoint_path)
        self.lock = RunLock(f"{checkpoint_path}.lock", what=f"the search with checkpoint {checkpoint_path}")
        self.poll_interval = settings.poll_interval
        self.max_restarts = settings.max_restarts
        self.resume_interrupted_round = settings.resume_interrupted_round
        self.dft = dft
        self.dft_wait_at_end = dft_wait_at_end
        self.relaxation_check = relaxation_check
        self.exclude_sliding = settings.exclude_sliding
        self.identity = identity
        self._warned_unchecked = False  # the warning that results cannot be checked is logged once
        if self.exclude_sliding and relaxation_check is None:
            raise ValueError("settings.exclude_sliding needs a relaxation_check to find the configurations to exclude")

        self.mu_history = {}
        # the light columns of every round (see autodpd.odyssey.results_store); the full tables are on disk
        self.all_round_dfs = []
        self.rounds_written = False  # whether this run wrote round files, so the single file needs rebuilding
        self.start_n_solute = 1
        self.resumed_from_checkpoint = False

    def _canonicalize(self, candidate):
        return canonicalize(candidate, self.site_permutations)

    def resume_or_init(self):
        """Load a checkpoint if one exists and rebuild in-memory + DPD state
        to match; otherwise start fresh from n_solute=1. Takes the run lock first: only one
        kernel may work on the files of a run (see `autodpd.odyssey.run_lock`)."""
        self.lock.acquire()
        checkpoint = load_checkpoint(self.checkpoint_path)
        if checkpoint is None:
            return  # a new search; `run` moves an existing results file out of its way

        if checkpoint["strategy"] != self.strategy.name:
            raise ValueError(
                f"the checkpoint {self.checkpoint_path} was written by the '{checkpoint['strategy']}' strategy, "
                f"but this search uses '{self.strategy.name}'. Resume with the same strategy, or move the "
                f"checkpoint and result files away to start a new run.")
        saved_sites = checkpoint.get("sites") or []
        if saved_sites != [str(label) for label in self.sites]:
            raise ValueError(
                f"the checkpoint {self.checkpoint_path} was written for other sites ({len(saved_sites)} sites, e.g. "
                f"{saved_sites[:3]}) than this search has ({len(self.sites)}, e.g. {[str(s) for s in self.sites[:3]]}); "
                f"its configurations would mean different atoms. This happens when the structure or the cutoff "
                f"changed. Move the checkpoint and result files away to start a new run.")
        self._check_same_search(checkpoint.get("identity"))
        self.strategy.load_state_dict(checkpoint["strategy_state"])
        self.mu_history = checkpoint["mu_history"]
        self.start_n_solute = checkpoint["last_completed_n_solute"] + 1
        self.resumed_from_checkpoint = True

        try:
            prior_df = self._load_prior_results()
        except FileNotFoundError:
            prior_df = pd.DataFrame()  # the error below says what is missing and what to do
        completed_rounds = set(range(1, self.start_n_solute))
        missing = sorted(completed_rounds - (set(prior_df["n_solute"]) if len(prior_df) else set()))
        if missing:
            found = ("are missing" if not len(prior_df) else f"have no results of n_solute={missing}")
            raise ValueError(
                f"the checkpoint {self.checkpoint_path} records completed rounds up to n_solute="
                f"{self.start_n_solute - 1}, but the results of this run ({results_store.rounds_folder(self.out_path)}"
                f" or {self.out_path}) {found}. The phase diagram and the strategy are rebuilt from those results, "
                f"so put the results file of this run back at out_path, or move the checkpoint away to start a "
                f"new search.")
        self.all_round_dfs = [prior_df] if len(prior_df) else []
        completed = prior_df[prior_df["n_solute"] < self.start_n_solute] if len(prior_df) else prior_df
        self.strategy.restore_from_results(eligible(completed))
        self._update_mu_history(eligible(completed))

        last_added = None
        for n_prev in range(1, self.start_n_solute):
            prev_round = eligible(prior_df[prior_df["n_solute"] == n_prev]).sort_values("Energy")
            if len(prev_round) == 0:
                continue
            best_row = prev_round.iloc[0]
            self.dpd.add_phase(f"n={n_prev}", n_solute=n_prev, n_total=self.n_atoms_cell,
                                e_alloy=best_row["Energy"], e_pure=self.energy_clean_defect, area=self.defect_area,
                                clean_formation_energy=self.clean_defect_formation_energy)
            last_added = n_prev
        if last_added is not None:
            self._plot_dpd(last_added, save=False)  # earlier runs already saved every round's figure

        self.log(f"Resuming from checkpoint: last completed n_solute={checkpoint['last_completed_n_solute']}, "
                 f"continuing from n_solute={self.start_n_solute}")

    def _check_same_search(self, saved):
        """Refuses to resume a checkpoint of another search: its results would be mixed with this one's."""
        if self.identity is None:
            return
        if saved is None:
            self.log(f"NOTE: the checkpoint {self.checkpoint_path} was written by an older version, which did not "
                     f"record the solute, structure and calculation settings; make sure they are the same as before")
            return
        difference = difference_between_searches(saved, self.identity)
        if difference:
            raise ValueError(
                f"the checkpoint {self.checkpoint_path} was written by another search. What differs: {difference}. "
                f"Its results cannot be mixed with this search's. Use another checkpoint_path and out_path for "
                f"this search, or move the checkpoint and result files away to start a new one there.")

    def _update_mu_history(self, completed):
        """mu* of the completed rounds from their results and the current reference energies (and the current
        `exclude_sliding`), as the phase diagram is rebuilt from them too."""
        updated = dict(self.mu_history)
        best = completed.groupby("n_solute")["Energy"].min() if len(completed) else {}
        for n_solute, energy in best.items():
            updated[int(n_solute)] = effective_chemical_potential(
                energy, self.energy_clean_defect, int(n_solute), self.mu_host, self.mu_solute_bulk)
        changed = [n for n in updated if abs(updated[n] - self.mu_history.get(n, float("inf"))) > 1e-6]
        self.mu_history = dict(sorted(updated.items()))
        if changed:
            self.log(f"mu* of n_solute={', '.join(map(str, sorted(changed)))} differs from the earlier run's (e.g. "
                     f"other reference energies): using the current ones, e.g. "
                     f"mu*({min(changed)}) = {updated[min(changed)]:+.4f} eV")

    def _plot_dpd(self, n_solute, save=True):
        """Shows (and, with `save`, writes next to the results file, see `results_store.diagram_path`) the
        phase diagram with the phases added so far, i.e. those up to `n_solute`."""
        fig, ax = self.dpd.plot_at_temperature(temperature=0, figsize=(10, 5), plot_intersections=True)
        ax.axvline(x=0, color="k", ls="--", lw=1)
        if save:
            dpd_fig_path = results_store.diagram_path(self.out_path, n_solute)
            fig.savefig(dpd_fig_path, dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)
        if save:
            self.log(f"  saved DPD plot (phases up to n_solute={n_solute}) -> {dpd_fig_path}")
        else:
            self.log(f"  showed the DPD of the last completed round (phases up to n_solute={n_solute})")

    def run(self):
        self.lock.acquire()  # a no-op after resume_or_init; this kernel's own lock is never refused
        try:
            return self._run()
        finally:
            self.lock.release()

    def _move_aside_before_fresh_start(self):
        """A new search (nothing resumed) writes its own results file and checkpoint. Existing ones are
        renamed, not overwritten, and the log says so: they usually belong to a run that was meant to be
        resumed, e.g. when only the results file but not the checkpoint was copied."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        moved = []
        for what, path in (("results file", self.out_path), ("round files", results_store.rounds_folder(self.out_path)),
                           ("checkpoint", self.checkpoint_path),
                           *(("phase diagram", path) for path in results_store.saved_diagrams(self.out_path))):
            if os.path.exists(path):
                target = _aside_name(path, stamp)
                os.replace(path, target)
                moved.append(f"{what} {path} -> {target}")
        if moved:
            self.log(f"No checkpoint was resumed (none at {self.checkpoint_path}, or resume_or_init was not "
                     f"called): starting a NEW search from n_solute=1. Existing files were renamed, not "
                     f"overwritten:")
            for line in moved:
                self.log(f"  {line}")
            self.log(f"  To continue the earlier run instead, stop this one, put its checkpoint and results file "
                     f"back at {self.checkpoint_path} and {self.out_path}, and call resume_or_init() before run().")

    def _run(self):
        if not self.resumed_from_checkpoint:
            self._move_aside_before_fresh_start()
        already_stopped = (self.resumed_from_checkpoint and self.n_solute_max is None
                           and has_stopped(self.mu_history, self.stop_after_n_positive_mu_star))
        if self.start_n_solute > self.n_solute_ceiling:
            self.log(f"Nothing to run: every round up to n_solute={self.start_n_solute - 1} is already completed "
                     f"and the search goes no further than n_solute={self.n_solute_ceiling}"
                     + (" (n_solute_max). Raise n_solute_max to continue."
                        if self.n_solute_ceiling == self.n_solute_max else " (every site is occupied)."))
        elif already_stopped:
            self.log(f"Nothing to run: mu* was positive for the last {self.stop_after_n_positive_mu_star} completed "
                     f"n_solute levels (up to n_solute={self.start_n_solute - 1}), which ended the search. To "
                     f"continue it, set n_solute_max or a larger stop_after_n_positive_mu_star.")
        elif self.n_solute_max is not None:
            self.log(f"n_solute range given: running through n_solute={self.n_solute_ceiling} regardless of "
                     f"mu* (mu*-based early stopping is disabled while a range is set)")

        if self.dft is not None:
            self.dft.step()  # picks up DFT jobs from before a restart: finished, still running or to resubmit
        n_solute = self.start_n_solute
        while n_solute <= self.n_solute_ceiling and not already_stopped:
            if not self._run_round(n_solute):
                break
            n_solute += 1
        if self.dft is not None:
            if self.dft_wait_at_end:
                self.log("waiting for the DFT jobs to finish")
                self.dft.wait(poll_interval=self.poll_interval)
            else:
                self.dft.step()
            self.log(f"DFT results so far -> {self.dft.out_path} (a DftVerifier on the same files carries on: "
                     f"step(), wait(), pending(), report())")

        df_all = pd.concat(self.all_round_dfs, ignore_index=True) if self.all_round_dfs else pd.DataFrame()
        if hasattr(self.runner, "final_cleanup"):  # optional: one last check for leftover job files
            self.runner.final_cleanup(df_all)
        if self.rounds_written or (results_store.saved_rounds(self.out_path) and not os.path.exists(self.out_path)):
            started = time.perf_counter()
            n_rows = results_store.combine_rounds(self.out_path)
            gc.collect()
            self.log(f"  combined the round files into {self.out_path} ({n_rows} configurations, "
                     f"{time.perf_counter() - started:.0f} s)")
        self.log(f"Search finished: {len(df_all)} total evaluated configurations across all rounds -> "
                 f"{self.out_path} (the full table; this run returns it without the structure columns "
                 f"{', '.join(results_store.HEAVY_COLUMNS)}: load_results(out_path) reads them)")
        return df_all

    def _save_round(self, n_solute, round_df):
        """Writes the round's full table to its own file and keeps only its light columns in memory."""
        if len(round_df):
            results_store.write_round(self.out_path, n_solute, round_df)
            self.rounds_written = True
            self.log(f"  saved the {len(round_df)} configurations of n_solute={n_solute} -> "
                     f"{results_store.round_path(self.out_path, n_solute)}")
        self.all_round_dfs.append(results_store.light(round_df))

    def _plan_round(self, n_solute, batch_index, round_df):
        """The next batch of the round's candidates, as planned by the strategy."""
        return self.strategy.plan_batch(n_solute, batch_index, round_df)

    def _store_batches(self, n_solute, batches):
        """Freezes the batches planned so far (`candidates` lists all of them, for `round_progress`)."""
        self.round_state.update_plan(n_solute, {
            "sites": list(self.sites),
            "identity": self.identity,
            "batches": batches,
            "candidates": [c for batch in batches for c in batch["candidates"]],
        })

    def _continue_interrupted_round(self, n_solute, n_done, n_candidates):
        """Whether to carry on with a round that was interrupted after `n_done` of its
        `n_candidates` candidates had results (the `resume_interrupted_round` setting)."""
        if self.resume_interrupted_round != "ask":
            return bool(self.resume_interrupted_round)
        question = (f"n_solute={n_solute} was interrupted: {n_done} of {n_candidates} candidates already have "
                    f"results. Continue where it stopped? [Y/n] ")
        try:
            answer = input(question)
        except (EOFError, OSError):  # no terminal to ask on (e.g. a batch job)
            self.log(f"  no terminal to ask on: continuing n_solute={n_solute} where it stopped")
            return True
        return answer.strip().lower() not in ("n", "no")

    def _reselect_after_resume(self, last_n_solute):
        """Lets the strategy choose again, with the current settings, what it carries forward from the
        last completed round (`Strategy.reselect`). A new choice is logged and recorded in that round's
        `selected_as` column. Returns True if the choice changed."""
        prior_df = self.all_round_dfs[0] if self.all_round_dfs else pd.DataFrame()
        in_round = prior_df["n_solute"] == last_n_solute if len(prior_df) else pd.Series(dtype=bool)
        if not in_round.any():
            self.log(f"  the results table has no rows of n_solute={last_n_solute}: going on with what the "
                     f"checkpoint carries forward")
            return False
        round_df = prior_df[in_round]
        all_sorted = round_df.sort_values("Energy").reset_index(drop=True)  # as when the round ended
        round_df_sorted = eligible(all_sorted).reset_index(drop=True)
        if len(round_df_sorted) == 0:
            return False
        selection = self.strategy.reselect(round_df_sorted, last_n_solute)
        if selection is None:
            return False
        for message in selection.messages:
            self.log(f"  {message}")
        updated = round_df.copy()
        record_selection(updated, all_sorted, selection.kept, selection.momentum_picks)
        prior_df.loc[in_round, "selected_as"] = updated["selected_as"]
        if last_n_solute in results_store.saved_rounds(self.out_path):  # the round file records the choice too
            full = results_store.read_round(self.out_path, last_n_solute)
            record_selection(full, all_sorted, selection.kept, selection.momentum_picks)
            results_store.write_round(self.out_path, last_n_solute, full)
            self.rounds_written = True
        return True

    def _remember_result(self, n_solute):
        """Callback for the runner: saves each result as it arrives. A failing save is logged,
        not raised -- the run goes on and only loses that bit of resumability."""
        def remember(candidate, info):
            try:
                self.round_state.append(self.runner.result_row(candidate, n_solute, info, self.sites))
            except OSError as error:
                self.log(f"  WARNING: could not save a result mid-round ({error}); it is still kept in memory")
        return remember

    def _checked(self, part):
        """`part` of a round's results with the relaxation check's columns, if there is a check."""
        if self.relaxation_check is None or len(part) == 0:
            return part
        missing = [c for c in ("Initial_structure", "Final_structure") if c not in part.columns]
        if missing:
            if not self._warned_unchecked:
                self.log(f"  WARNING: the results have no {' and no '.join(missing)} column, so the relaxation "
                         f"check cannot measure them: they stay in the search unchecked (no Grain_slide, "
                         f"Flagged_relaxation or Excluded)")
                self._warned_unchecked = True
            return part
        part = self.relaxation_check.add_columns(part)
        part["Excluded"] = part["Flagged_relaxation"] & self.exclude_sliding
        return part

    def _load_prior_results(self):
        """The light columns of the results saved so far, for a resume. With a relaxation check, each round file
        is first brought in line with it (`_brought_up_to_date`); a file is rewritten only if that changed it.
        Raises FileNotFoundError like `results_store.load_results`."""
        rounds = results_store.saved_rounds(self.out_path)
        if self.relaxation_check is None or not rounds:
            return results_store.load_results(self.out_path, light_only=True)
        parts = []
        for n_solute in rounds:
            round_df = results_store.read_round(self.out_path, n_solute)
            updated = self._brought_up_to_date(n_solute, round_df)
            if updated is not round_df:
                results_store.write_round(self.out_path, n_solute, updated)
                self.rounds_written = True  # the combined results file is written again at the end
            parts.append(results_store.light(updated))
        return pd.concat(parts, ignore_index=True)

    def _brought_up_to_date(self, n_solute, round_df):
        """`round_df` as this search would have saved it: measured if it was saved without the relaxation check
        (e.g. by an older version), and Excluded set from the current `exclude_sliding`. The same object if
        nothing changed."""
        if len(round_df) == 0:
            return round_df
        if "Flagged_relaxation" not in round_df.columns:
            checked = self._checked(round_df)
            if "Flagged_relaxation" in checked.columns:
                self.log(f"  n_solute={n_solute} was saved without the relaxation check: measured now, "
                         f"{int(checked['Flagged_relaxation'].sum())} of {len(checked)} relaxations flagged")
            return checked
        excluded = round_df["Flagged_relaxation"].eq(True) & self.exclude_sliding
        if "Excluded" in round_df.columns and round_df["Excluded"].eq(True).equals(excluded):
            return round_df
        updated = round_df.copy()
        updated["Excluded"] = excluded
        self.log(f"  n_solute={n_solute}: Excluded set again for exclude_sliding={self.exclude_sliding} "
                 f"({int(excluded.sum())} of {len(updated)} left out)")
        return updated

    def _report_flagged(self, n_solute, round_df):
        """A log line when relaxations of the round slid or changed the undecorated interface."""
        if "Flagged_relaxation" not in round_df.columns or not round_df["Flagged_relaxation"].any():
            return
        flagged = round_df["Flagged_relaxation"].eq(True)
        best_flagged = bool(flagged.loc[round_df["Energy"].idxmin()])
        tolerance = self.relaxation_check.tolerance
        self.log(f"  {int(flagged.sum())} of {len(round_df)} relaxations: the grains slid, or the undecorated "
                 f"interface changed, by more than {tolerance} A (largest slide {round_df['Grain_slide'].max():.2f} A, "
                 f"largest change {round_df['Pure_interface_change'].max():.2f} A)"
                 + ("; the lowest energy is one of them" if best_flagged else ""))
        if self.exclude_sliding:
            self.log(f"  they are left out of the selection, the phase diagram and DFT (exclude_sliding)")
        else:
            self.log(f"  they stay in the search; run_search(..., fix_grain_interiors=...) stops the grains from "
                     f"sliding, SearchSettings(exclude_sliding=True) leaves such relaxations out")

    def _run_round(self, n_solute):
        """Runs one round of the search: the strategy's batches one after another, then selection.
        Returns False if the search should stop after this round, True otherwise."""
        self.lock.ensure_held()  # stop if another kernel took over the run while this one was away
        if self.dft is not None:
            self.dft.step()  # collect finished DFT jobs and resubmit failed ones while the MLIP rounds go on
        frozen = self.round_state.load_plan(n_solute)
        if frozen is not None and frozen.get("sites") != list(self.sites):
            frozen = None  # left over from a different structure
        if frozen is not None and self.identity is not None and frozen.get("identity") is not None:
            difference = difference_between_searches(frozen["identity"], self.identity)
            if difference:  # only before the first checkpoint: later ones are refused by resume_or_init
                self.log(f"  n_solute={n_solute} was interrupted in another search (what differs: {difference}): "
                         f"starting it over")
                frozen = None
        restored, batches = [], []
        if frozen is not None:
            restored = self.round_state.load_rows(n_solute)
            if restored and not self._continue_interrupted_round(n_solute, len(restored), len(frozen["candidates"])):
                self.log(f"  starting n_solute={n_solute} over: discarding the {len(restored)} saved result(s) "
                         f"and the frozen candidate list")
                self.round_state.clear()
                frozen, restored = None, []
            else:
                batches = list(frozen["batches"])
        if self.resumed_from_checkpoint and n_solute == self.start_n_solute and not restored:
            # what the checkpoint carries forward was chosen with the settings of the run that finished
            # the previous round; choose again with the current ones. A round that already has results
            # goes on with the candidates it was planned with instead.
            if self._reselect_after_resume(n_solute - 1) and frozen is not None:
                self.log(f"  discarding the frozen candidate list of n_solute={n_solute}: it was planned from the "
                         f"parents stored in the checkpoint and none of it was calculated yet")
                self.round_state.clear()
                frozen, batches = None, []
        if frozen is None:
            self.round_state.start(n_solute, {"sites": list(self.sites), "identity": self.identity, "batches": [],
                                              "candidates": []})
        n_frozen = len(batches)

        done = {tuple(sorted(row["Site_indices"])) for row in restored}
        parts = [self._checked(pd.DataFrame(restored))] if restored else []
        meta = {}  # candidate -> provenance, over all batches
        submitted, status_by_name, job_name_map = [], {}, {}
        batch_index = 0
        while True:
            if batch_index < n_frozen:
                plan = Plan.thaw(batches[batch_index])
            else:
                round_so_far = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                plan = self._plan_round(n_solute, batch_index, round_so_far)
                batches.append(plan.freeze())
                self._store_batches(n_solute, batches)
            if not plan.candidates:
                break
            meta.update(plan.meta)

            label = f"n_solute={n_solute}" + (f", batch {batch_index + 1}" if batch_index or not plan.last else "")
            self.log(f"=== {label}: {plan.description} ===")
            remaining = [c for c in plan.candidates if tuple(sorted(c)) not in done]
            if batch_index < n_frozen:
                self.log(f"  resuming an interrupted round: {len(plan.candidates) - len(remaining)} of "
                         f"{len(plan.candidates)} candidates already have results, submitting the other "
                         f"{len(remaining)} (to start this round over, delete "
                         f"{self.round_state.plan_path} and {self.round_state.results_path})")
            elif len(remaining) < len(plan.candidates):  # e.g. proposed again after it was excluded
                self.log(f"  {len(plan.candidates) - len(remaining)} of the {len(plan.candidates)} candidates were "
                         f"already calculated in this round; not calculated again")

            if remaining:
                futures = self.runner.submit(remaining, n_solute)
                batch_status, batch_names = self.runner.wait_for_completion(
                    remaining, n_solute, futures, poll_interval=self.poll_interval, max_restarts=self.max_restarts,
                    on_result=self._remember_result(n_solute),
                )
                parts.append(self._checked(self.runner.extract_round_results(remaining, n_solute, batch_status,
                                                                             batch_names, self.sites)))
                done.update(tuple(sorted(c)) for c in remaining)
                submitted += remaining
                status_by_name.update(batch_status)
                job_name_map.update(batch_names)
            batch_index += 1
            if plan.last:
                break

        round_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

        if len(round_df) == 0:
            self._save_round(n_solute, round_df)
            self.log(f"no configurations finished at n_solute={n_solute} -- stopping the search")
            return False
        self._report_flagged(n_solute, round_df)
        if len(eligible(round_df)) == 0:
            self._save_round(n_solute, round_df)
            self.log(f"every configuration of n_solute={n_solute} was excluded (exclude_sliding) -- stopping the "
                     f"search; fix_grain_interiors stops the grains from sliding")
            return False

        conclusion = conclude_round(
            self.strategy, round_df, meta, n_solute, self.mu_history, energy_clean_defect=self.energy_clean_defect,
            mu_host=self.mu_host, mu_solute_bulk=self.mu_solute_bulk,
            stop_after_n_positive_mu_star=self.stop_after_n_positive_mu_star,
            stop_on_mu_star=self.n_solute_max is None, last_round=n_solute >= self.n_solute_ceiling)
        for message in conclusion.messages:
            self.log(message)
        self.mu_history = conclusion.mu_history

        # saved every round -- not just at the end -- so results are on disk (and plottable) as the run
        # progresses, and survive a kernel/process interruption partway through
        self._save_round(n_solute, conclusion.round_df)
        del round_df, parts  # the full tables of this round are on disk now

        # the checkpoint holds this round's mu* too, so a resumed run sees the same history
        save_checkpoint(self.checkpoint_path, self.strategy.name, self.strategy.state_dict(), self.mu_history,
                        n_solute, sites=self.sites, identity=self.identity)  # round is now fully complete -- safe point to resume from later
        self.round_state.clear()  # the checkpoint now covers this round, so the mid-round files are done with
        # results and checkpoint are on disk, so the runner may now delete finished jobs (keep_jobs=False)
        self.runner.cleanup_round(submitted, status_by_name, job_name_map)
        if self.dft is not None:
            self.dft.add_round(eligible(conclusion.round_df), n_solute)
            self.dft.step()

        update_progress_plot(self.mu_history, self.stop_after_n_positive_mu_star, self.defect_name)
        self.log(f"  best E(n_solute={n_solute}) = {conclusion.best_energy:.4f} eV   ->   "
                 f"mu*({n_solute}) = {conclusion.mu_star:+.4f} eV")

        # add this round's best configuration as a new phase and re-plot the accumulating DPD
        self.dpd.add_phase(f"n={n_solute}", n_solute=n_solute, n_total=self.n_atoms_cell,
                           e_alloy=conclusion.best_energy, e_pure=self.energy_clean_defect, area=self.defect_area,
                           clean_formation_energy=self.clean_defect_formation_energy)

        self._plot_dpd(n_solute)

        stop = conclusion.stop
        del conclusion
        gc.collect()  # release this round's tables now, not at some later point
        if stop:
            self.log(f"mu*(n) has been positive (thermodynamically inaccessible) for the last "
                     f"{self.stop_after_n_positive_mu_star} consecutive n_solute levels -- stopping the search")
            return False

        return True




def _aside_name(path, stamp):
    """`path` with `.before_fresh_start_<stamp>` inserted before its file extensions (so a `.pkl.gz` stays
    readable by pandas), made unique if needed."""
    directory, name = os.path.split(path)
    stem, extension = os.path.splitext(name) if name.endswith(".png") else results_store.split_extensions(name)
    candidate = os.path.join(directory, f"{stem}.before_fresh_start_{stamp}{extension}")
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{stem}.before_fresh_start_{stamp}_{counter}{extension}")
        counter += 1
    return candidate
