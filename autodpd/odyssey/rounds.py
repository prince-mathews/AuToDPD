"""What follows from a finished round, as a function of explicit inputs.

`conclude_round` takes the evaluated configurations of one n_solute and works out everything that
does not touch the cluster or the disk: provenance and selection columns, the survivors, the best
energy, mu* and whether the search stops. `autodpd.odyssey.search.Search` runs the round's
calculations, calls this, then saves, plots and logs.
"""

from dataclasses import dataclass, field

from autodpd.dpd import effective_chemical_potential
from autodpd.odyssey.stopping import has_stopped
from autodpd.odyssey.strategies.base import Selection, eligible


def add_provenance(round_df, meta):
    """Where each configuration came from, as recorded by the strategy's plans: `origin` (e.g.
    'seed', 'beam', 'exploration') and, for children, the lowest-energy parent that produced it
    (`parent`, `parent_energy`, `delta_vs_parent`), plus any other keys the strategy recorded."""
    keys = round_df["Site_indices"].map(frozenset)
    round_df["origin"] = keys.map(lambda k: meta[k]["origin"])
    round_df["parent"] = keys.map(lambda k: meta[k].get("parent"))
    round_df["parent_energy"] = keys.map(lambda k: meta[k].get("parent_energy", float("nan")))
    round_df["delta_vs_parent"] = round_df["Energy"] - round_df["parent_energy"]
    for extra in sorted({key for m in meta.values() for key in m} - {"origin", "parent", "parent_energy"}):
        round_df[extra] = keys.map(lambda k: meta[k].get(extra))


def record_selection(round_df, round_df_sorted, kept_df, momentum_picks):
    """How each configuration fared as a survivor: `selected_as` is 'energy',
    'momentum', 'all' (no filtering yet) or None; `round_rank` is its
    1-based energy rank within the round."""
    kept = set(kept_df["Site_indices"])
    momentum = set(momentum_picks["Site_indices"]) if momentum_picks is not None else set()
    filtering = momentum_picks is not None

    def how(t):
        if t in momentum:
            return "momentum"
        if t in kept:
            return "energy" if filtering else "all"
        return None

    rank = {t: i + 1 for i, t in enumerate(round_df_sorted["Site_indices"])}
    round_df["selected_as"] = round_df["Site_indices"].map(how)
    round_df["round_rank"] = round_df["Site_indices"].map(rank)


@dataclass
class RoundConclusion:
    """round_df : the round's results with provenance and selection columns, in the input order.
    round_df_sorted : the same without the excluded rows, sorted by energy.
    selection : what the strategy kept.
    best_energy, mu_star : lowest energy of the round and the mu* it gives.
    mu_history : mu* per n_solute including this round (a new dict).
    stop : True if the search ends after this round.
    messages : lines for the log, in order.
    """

    round_df: object
    round_df_sorted: object
    selection: object
    best_energy: float
    mu_star: float
    mu_history: dict
    stop: bool
    messages: list = field(default_factory=list)


def conclude_round(strategy, round_df, meta, n_solute, mu_history, *, energy_clean_defect, mu_host, mu_solute_bulk,
                   stop_after_n_positive_mu_star, stop_on_mu_star=True, last_round=False):
    """Everything that follows from the finished (non-empty) round `round_df`.

    meta : provenance of each candidate, from the strategy's plans.
    mu_history : mu* of the earlier rounds (not modified).
    stop_on_mu_star : False when an n_solute range is pinned, which replaces mu*-based stopping.
    last_round : True for the last round the search runs (n_solute_max reached). Neither then nor when
        mu* stops the search are parents chosen for a next round: a run continued from here chooses them
        from the results instead (`Strategy.reselect`).

    Rows marked `Excluded` (see `SearchSettings.exclude_sliding`) stay in the round's table but are left out of
    everything else: the best energy, mu*, the selection and the strategy's state. The round must have at least
    one row that is not excluded.

    Updates the strategy's own state (`strategy.end_round`), as the checkpoint has to store it.
    """
    round_df = round_df.copy()
    add_provenance(round_df, meta)

    all_sorted = round_df.sort_values("Energy").reset_index(drop=True)
    round_df_sorted = eligible(all_sorted).reset_index(drop=True)
    if len(round_df_sorted) == 0:
        raise ValueError(f"every configuration of n_solute={n_solute} is excluded; nothing is left to conclude from")
    best_energy = round_df_sorted["Energy"].iloc[0]
    mu_star = effective_chemical_potential(best_energy, energy_clean_defect, n_solute, mu_host, mu_solute_bulk)
    new_history = {**mu_history, n_solute: mu_star}
    stop = stop_on_mu_star and has_stopped(new_history, stop_after_n_positive_mu_star)

    if last_round or stop:  # no round follows, so there is nothing to choose parents for
        selection = Selection(round_df_sorted.iloc[:0], None, [
            f"evaluated {len(round_df_sorted)}; the search ends with this round, so no parents are chosen for "
            f"n_solute={n_solute + 1} (a run continued from here chooses them from these results)"])
    else:
        selection = strategy.select(round_df_sorted, n_solute)
    messages = [f"  {message}" for message in selection.messages]

    record_selection(round_df, all_sorted, selection.kept, selection.momentum_picks)
    best_row = round_df_sorted.iloc[0]
    messages.append(f"  provenance: {round_df['origin'].value_counts().to_dict()}; best configuration "
                    f"{best_row['Site_indices']} came from parent {best_row['parent']}")

    strategy.end_round(eligible(round_df), selection, n_solute)

    return RoundConclusion(round_df=round_df, round_df_sorted=round_df_sorted, selection=selection,
                           best_energy=best_energy, mu_star=mu_star, mu_history=new_history, stop=stop,
                           messages=messages)
