"""The contract between the search loop and a configuration-search strategy.

`autodpd.odyssey.search.Search` owns everything that does not depend on HOW configurations are
chosen: the n_solute loop, the runner calls, checkpoints, mu*, stopping and the phase diagram.
A strategy decides which configurations to calculate and which to carry forward. To add your own,
subclass `Strategy` and implement the four methods below.

A round (one n_solute) is a sequence of batches. For each batch the search asks the strategy for a
`Plan`, runs it through the runner and hands the results back for the next plan. Beam search
needs one batch per round; a genetic algorithm uses one per generation.

A result can be marked `Excluded` (`SearchSettings.exclude_sliding`): it was calculated, but must not be built
on. `select`, `end_round`, `reselect` and `restore_from_results` never see such rows; `plan_batch` does, so it
knows what was calculated already, and builds only on `eligible(round_df)`.
"""

from dataclasses import dataclass, field


def eligible(df):
    """`df` without the rows left out of the search (`Excluded` column, see `SearchSettings.exclude_sliding`).
    Only rows marked True are left out: a row without a value (a round saved without the check, combined with
    later ones) is not excluded."""
    return df[~df["Excluded"].eq(True)] if "Excluded" in df.columns and len(df) else df


@dataclass
class SearchContext:
    """What a strategy may rely on; given once, through `Strategy.bind`.

    sites : labels of the candidate solute sites.
    site_permutations : the symmetry of the sites, as permutations of their positions (a group).
    canonicalize : `canonicalize(candidate)` -> the representative of a candidate among its
        symmetry-equivalent images.
    max_calculations_per_round : the compute budget of a round.
    """

    sites: list
    site_permutations: list
    canonicalize: object
    max_calculations_per_round: int

    @property
    def n_sites(self):
        return len(self.sites)


@dataclass
class Plan:
    """One batch of candidates to calculate.

    candidates : frozensets of site indices, in a fixed order, already canonicalized.
    meta : per candidate (same keys), plain data about where it came from: `origin` (str), `parent`
        (sorted tuple of site indices, or None) and `parent_energy` (float, nan if unknown). Any other
        keys (say `parent2`) become columns of the results table as well.
    description : one line for the log.
    last : True if no further batch follows in this round.
    """

    candidates: list
    meta: dict = field(default_factory=dict)
    description: str = ""
    last: bool = True

    def freeze(self):
        """Plain data (tuples instead of frozensets), for `RoundState`."""
        return {
            "candidates": [tuple(sorted(c)) for c in self.candidates],
            "meta": {tuple(sorted(c)): dict(m) for c, m in self.meta.items()},
            "description": self.description,
            "last": self.last,
        }

    @classmethod
    def thaw(cls, frozen):
        return cls(
            candidates=[frozenset(t) for t in frozen["candidates"]],
            meta={frozenset(t): dict(m) for t, m in frozen["meta"].items()},
            description=frozen["description"],
            last=frozen["last"],
        )


@dataclass
class Selection:
    """Which configurations of a finished round are carried forward.

    kept : DataFrame with the kept rows of the round's results.
    momentum_picks : the part of `kept` chosen by trend instead of by energy, or None when
        nothing was filtered (everything is kept).
    messages : lines for the log.
    """

    kept: object
    momentum_picks: object = None
    messages: list = field(default_factory=list)


class Strategy:
    """Base class of the search strategies. `name` identifies the strategy in checkpoints."""

    name = "strategy"

    def bind(self, context: SearchContext):
        """Called once by the search before anything else."""
        self.context = context

    def plan_batch(self, n_solute, batch_index, round_df) -> Plan:
        """The next batch of the round. `round_df` holds the results of the round's earlier batches
        (empty for the first), excluded ones included. Must not return configurations already in `round_df`;
        builds only on `eligible(round_df)`."""
        raise NotImplementedError

    def select(self, round_df, n_solute) -> Selection:
        """Which of the round's configurations to carry forward. `round_df` is the finished round,
        sorted by energy, with the provenance columns (`origin`, `parent`, `parent_energy`, ...)."""
        raise NotImplementedError

    def end_round(self, round_df, selection, n_solute):
        """Called after `select`, to update whatever the strategy remembers across rounds."""

    def restore_from_results(self, results_df):
        """Called on resume, after `load_state_dict`, with the results table of the completed rounds.
        A strategy whose state can be derived from the results rebuilds it here."""

    def reselect(self, round_df, n_solute):
        """Called on resume, before the first new round is planned, with the last completed round
        (sorted by energy, with the provenance columns). A strategy whose choice of what to carry
        forward follows from the results alone chooses again with its current settings, so settings
        changed between runs apply from the next round on. Returns the new `Selection` if it differs
        from what the checkpoint stored, else None. The default keeps the checkpoint's choice."""
        return None

    def state_dict(self):
        """Plain data stored in the checkpoint after each round."""
        return {}

    def load_state_dict(self, state):
        """Restores what `state_dict` returned."""
