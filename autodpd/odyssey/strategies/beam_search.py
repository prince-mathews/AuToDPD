"""Beam search with UCB-guided exploration: the default strategy.

Each round grows the previous round's survivors by one site (the beam). Once the budget forces
filtering, a share of each round's candidates comes from UCB-weighted sampling instead, so sites the
beam has not tried much still get a chance. See `autodpd.odyssey.candidates` for the exploration and
survivor-selection mechanics.

The strategy is written as plain functions of explicit inputs (`plan_beam`, `select_beam`,
`update_beam`) with the settings in `BeamSearchSettings` and what is remembered between rounds in
`BeamState`. `BeamSearch` is the `Strategy` object that holds the two and calls the functions.
The exploration draws of each round come from their own random generator, seeded by
(seed, n_solute), so a run is reproducible.
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from autodpd.odyssey.candidates import SiteStats, exploration_count, select_survivors
from autodpd.odyssey.sites import derive_filter_start_n_solute, equivalent_configurations
from autodpd.odyssey.strategies.base import Plan, Selection, Strategy


@dataclass
class BeamSearchSettings:
    """
    exploration_fraction : share of each filtered round's configurations that come from
        UCB-guided exploration instead of from growing survivors, e.g. 0.1 = one in ten.
        0 turns exploration off. It is taken out of max_calculations_per_round: the beam keeps the
        most parents whose distinct children fit in the other (1 - exploration_fraction) of it, and
        the exploration count follows from the number of beam-derived candidates, so a round
        fills the budget but never exceeds it.
    improvement_fraction : share of the survivor places that go to the biggest round-over-round
        improvers ("momentum") instead of to the lowest energies, e.g. 0.2 = one in five. Whenever
        at least two configurations are kept, at least one place goes to each. 0 turns momentum off.
    exploration_floor : uniform share of the site probabilities of the exploration draws, e.g.
        0.1 = a tenth of the drawing weight is spread evenly over all sites, so every site keeps at
        least exploration_floor / n_sites. Without it the lowest-scoring site is never drawn.
        0 turns it off.
    seed : seeds the exploration draws, so a run is reproducible.
    """

    exploration_fraction: float = 0.1
    improvement_fraction: float = 0.2
    exploration_floor: float = 0.1
    seed: int = 0

    def __post_init__(self):
        if not 0 <= self.exploration_fraction < 1:
            raise ValueError(f"exploration_fraction ({self.exploration_fraction}) must be in [0, 1)")
        if not 0 <= self.improvement_fraction < 1:
            raise ValueError(f"improvement_fraction ({self.improvement_fraction}) must be in [0, 1)")
        if not 0 <= self.exploration_floor <= 1:
            raise ValueError(f"exploration_floor ({self.exploration_floor}) must be in [0, 1]")
        if self.seed < 0:
            raise ValueError(f"seed ({self.seed}) must not be negative")


@dataclass
class BeamState:
    """What the strategy remembers between rounds (this is what the checkpoint stores).

    survivors : configurations carried into the next round (None before round 1).
    survivor_energy : their energies.
    site_visits, site_rank_sum : per site, how many evaluated configurations contained it and
        the sum of their places within their round (the statistics behind the UCB score, see
        `autodpd.odyssey.candidates.SiteStats`).
    """

    survivors: Optional[list] = None
    survivor_energy: dict = field(default_factory=dict)
    site_visits: dict = field(default_factory=dict)
    site_rank_sum: dict = field(default_factory=dict)

    def to_dict(self):
        return {"survivors": self.survivors, "survivor_energy": self.survivor_energy,
                "site_visits": self.site_visits, "site_rank_sum": self.site_rank_sum}

    @classmethod
    def from_dict(cls, state):
        return cls(survivors=state["survivors"], survivor_energy=state["survivor_energy"],
                   site_visits=state["site_visits"], site_rank_sum=state["site_rank_sum"])


def beam_budget(settings, max_calculations_per_round):
    """The part of a filtered round's budget that goes to growing parents; the rest
    (`exploration_fraction` of it) goes to exploration, so the round never exceeds the budget."""
    return math.floor((1 - settings.exploration_fraction) * max_calculations_per_round + 1e-9)


def check_budget(settings, context):
    """Raises if `max_calculations_per_round` cannot hold one filtered round: the beam keeps at least one
    parent, which grows by every free site, and exploration comes on top. The first filtered round has the
    most free sites, so a budget that holds it holds every later one."""
    start = filter_start_n_solute(context)
    if start > context.n_sites:
        return  # every round is calculated in full
    children = context.n_sites - (start - 1)
    budget = context.max_calculations_per_round
    if beam_budget(settings, budget) >= children:
        return
    needed = children
    while beam_budget(settings, needed) < children:
        needed += 1
    raise ValueError(
        f"max_calculations_per_round={budget} is too small for beam search on {context.n_sites} sites: filtering "
        f"starts at n_solute={start}, where even a single parent has {children} children"
        + (f", and exploration_fraction={settings.exploration_fraction} of the budget is kept for exploration"
           if settings.exploration_fraction > 0 else "")
        + f". Use max_calculations_per_round >= {needed}.")


def filter_start_n_solute(context):
    """The n_solute from which the budget forces filtering: every round before it calculates all its
    distinct configurations."""
    return derive_filter_start_n_solute(context.site_permutations, context.max_calculations_per_round)


def plan_beam(settings, state, context, n_solute):
    """Beam children of the survivors, plus UCB exploration candidates once filtering has started."""
    is_seed_round = state.survivors is None
    parent_of = {}  # child -> (parent energy, sorted parent tuple) of its lowest-energy surviving parent
    if is_seed_round:  # one of each set of symmetry-equivalent single sites
        candidates = set(context.canonicalize(frozenset([i])) for i in range(context.n_sites))
    else:
        candidates = set()
        for parent in state.survivors:
            parent_e = state.survivor_energy[parent]
            parent_key = tuple(sorted(parent))
            for i in range(context.n_sites):
                if i not in parent:
                    child = context.canonicalize(frozenset(parent | {i}))
                    candidates.add(child)
                    current = parent_of.get(child)
                    if current is None or (parent_e, parent_key) < current:
                        parent_of[child] = (parent_e, parent_key)
    beam_candidates = set(candidates)

    n_beam_derived = len(candidates)
    start = filter_start_n_solute(context)
    exploring = n_solute >= start and settings.exploration_fraction > 0
    if exploring:
        site_stats = SiteStats()
        site_stats.site_visits = state.site_visits
        site_stats.site_rank_sum = state.site_rank_sum
        extra = site_stats.ucb_candidates_for(
            context.n_sites, n_solute, exclude=candidates,
            # the beam was sized to leave this share of the budget free; the cap keeps rounding from exceeding it
            n_random=min(exploration_count(n_beam_derived, settings.exploration_fraction),
                         max(0, context.max_calculations_per_round - n_beam_derived)),
            canonicalize=context.canonicalize,
            rng=np.random.default_rng([settings.seed, n_solute]),
            floor=settings.exploration_floor,
        )
        candidates |= extra

    meta = {}
    for c in candidates:
        if is_seed_round:
            origin = "seed"
        else:
            origin = "beam" if c in beam_candidates else "exploration"
        parent_energy, parent_key = parent_of.get(c, (float("nan"), None))
        meta[c] = {"origin": origin, "parent": parent_key, "parent_energy": parent_energy}

    if exploring:
        description = (f"{n_beam_derived} beam-derived + {len(candidates) - n_beam_derived} exploration = "
                       f"{len(candidates)} candidate(s)")
    elif not is_seed_round and n_solute < start:
        description = (f"{len(candidates)} candidate configuration(s): every distinct one, they fit in "
                       f"max_calculations_per_round={context.max_calculations_per_round}")
    else:
        description = f"{len(candidates)} candidate configuration(s)"
    return Plan(candidates=sorted(candidates, key=lambda c: sorted(c)), meta=meta,
                description=description, last=True)


def select_beam(settings, context, round_df_sorted, n_solute):
    """Which configurations of the finished round become the next round's parents."""
    start = filter_start_n_solute(context)
    # The survivors of this round are the parents of round n_solute + 1, so the budget has to
    # trim them one round before the filter_start_n_solute round, whose full enumeration
    # is the first one that no longer fits.
    if n_solute + 1 < start:
        return Selection(round_df_sorted, None, [
            f"evaluated {len(round_df_sorted)}, kept all as parents for n_solute={n_solute + 1}: its "
            f"distinct configurations fit in max_calculations_per_round={context.max_calculations_per_round} "
            f"(filtering starts at n_solute={start})"])

    # exploration candidates have no parent energy, so they have no entry here
    has_parent = round_df_sorted["parent_energy"].notna()
    parent_energy_of = {frozenset(t): e for t, e in zip(round_df_sorted["Site_indices"][has_parent],
                                                          round_df_sorted["parent_energy"][has_parent])}
    # the next round is filtered: its parents' children get the beam's share of the budget, and
    # exploration the rest (`beam_budget`), so the round stays within max_calculations_per_round
    budget = beam_budget(settings, context.max_calculations_per_round)
    keep_n, (kept_df, momentum_picks), n_children = _fill_beam(
        settings, context, round_df_sorted, n_solute, parent_energy_of, budget)
    n_momentum = len(momentum_picks)
    split = (f"{budget} of max_calculations_per_round={context.max_calculations_per_round}, the rest is for "
             f"exploration" if budget < context.max_calculations_per_round
             else f"max_calculations_per_round={context.max_calculations_per_round}")
    messages = [f"evaluated {len(round_df_sorted)}, kept best {keep_n - n_momentum} by absolute "
                f"energy + {n_momentum} by improvement trend (improvement_fraction={settings.improvement_fraction}) "
                f"as parents for n_solute={n_solute + 1}: the most parents whose {n_children} distinct children "
                f"fit in {split}"]
    if n_momentum:
        picks = [tuple(sorted(t)) for t in momentum_picks["Site_indices"]]
        shown = ", ".join(str(p) for p in picks[:3]) + (", ..." if len(picks) > 3 else "")
        messages.append(f"  momentum picks: {len(picks)}, e.g. {shown} (all of them: selected_as == 'momentum' "
                        f"in the results table)")
    return Selection(kept_df, momentum_picks, messages)


def distinct_children(parents, n_sites, canonicalize, cache=None):
    """The distinct configurations (canonical) that growing `parents` by one free site gives. `cache`
    (parent -> its children) saves recomputing the children of a parent counted before."""
    cache = {} if cache is None else cache
    children = set()
    for parent in parents:
        grown = cache.get(parent)
        if grown is None:
            grown = cache[parent] = frozenset(canonicalize(frozenset(parent | {i}))
                                              for i in range(n_sites) if i not in parent)
        children |= grown
    return children


def _fill_beam(settings, context, round_df_sorted, n_solute, parent_energy_of, budget):
    """(keep_n, selection, number of distinct children): the most parents (picked by `select_survivors`)
    whose distinct children fit in `budget`. Parents share children -- a configuration of n_solute + 1 sites
    has n_solute + 1 subsets of n_solute sites, and symmetry images collapse too -- so counting
    parents x free sites would leave much of the budget unused.

    Binary search over keep_n. The lower end always fits: keep_n parents never have more than
    keep_n x free sites children. The upper end is where they can no longer fit: one child is reached
    from at most (n_solute + 1) x (symmetry operations) parents, so keep_n parents have at least
    keep_n x free sites / that many distinct children."""
    free_sites = max(1, context.n_sites - n_solute)
    n_rows = len(round_df_sorted)
    cache = {}

    def select(keep_n):
        return select_survivors(round_df_sorted, keep_n, parent_energy_of, settings.improvement_fraction)

    def n_children(selection):
        parents = [frozenset(t) for t in selection[0]["Site_indices"]]
        return len(distinct_children(parents, context.n_sites, context.canonicalize, cache))

    low = min(n_rows, max(1, budget // free_sites))
    best = select(low)
    best_children = n_children(best)
    sharing = (n_solute + 1) * len(context.site_permutations)
    high = min(n_rows, budget * sharing // free_sites + 1)
    while low < high:
        middle = (low + high + 1) // 2
        selection = select(middle)
        count = n_children(selection)
        if count <= budget:
            low, best, best_children = middle, selection, count
        else:
            high = middle - 1
    return low, best, best_children


def update_beam(state, round_df, selection, images=None):
    """The state after a round: site statistics extended by the round, the selection as parents.
    `images` (see `SiteStats.update`) credits the symmetry partners of each calculated configuration
    too. `state` itself is left unchanged."""
    site_stats = SiteStats()
    site_stats.site_visits = dict(state.site_visits)
    site_stats.site_rank_sum = dict(state.site_rank_sum)
    site_stats.update(round_df, images)
    kept = selection.kept
    return BeamState(
        survivors=[frozenset(t) for t in kept["Site_indices"]],
        survivor_energy={frozenset(t): e for t, e in zip(kept["Site_indices"], kept["Energy"])},
        site_visits=site_stats.site_visits, site_rank_sum=site_stats.site_rank_sum)


def restore_beam(state, results_df, images=None):
    """`state` with its site statistics rebuilt from `results_df`, the results table of the completed
    rounds (they follow from the results alone, so they agree with what the checkpoint stored)."""
    if len(results_df) == 0:
        return state
    site_stats = SiteStats.from_results(results_df, images)
    return BeamState(survivors=state.survivors, survivor_energy=state.survivor_energy,
                     site_visits=site_stats.site_visits, site_rank_sum=site_stats.site_rank_sum)


def reselect_beam(settings, state, context, round_df_sorted, n_solute):
    """The survivors of the completed round `n_solute` chosen again with the current settings, e.g.
    after `max_calculations_per_round` was changed between runs: (new state, Selection) if they differ
    from those of `state`, else (`state`, None). The choice follows from the round's results alone,
    so with unchanged settings it is the one the checkpoint stored."""
    selection = select_beam(settings, context, round_df_sorted, n_solute)
    kept = selection.kept
    survivors = [frozenset(t) for t in kept["Site_indices"]]
    stored = state.survivors or []
    if set(survivors) == set(stored):
        return state, None
    new_state = BeamState(survivors=survivors,
                          survivor_energy={frozenset(t): e for t, e in zip(kept["Site_indices"], kept["Energy"])},
                          site_visits=state.site_visits, site_rank_sum=state.site_rank_sum)
    settings_text = (f"max_calculations_per_round={context.max_calculations_per_round}, improvement_fraction="
                     f"{settings.improvement_fraction}")
    if stored:
        note = (f"parents for n_solute={n_solute + 1} chosen again with the current settings ({settings_text}): "
                f"{len(survivors)} instead of the {len(stored)} stored in the checkpoint")
    else:
        note = (f"parents for n_solute={n_solute + 1} chosen from the results of n_solute={n_solute}, which ended the "
                f"earlier run ({settings_text}): {len(survivors)}")
    return new_state, Selection(kept, selection.momentum_picks, [note] + selection.messages)


@dataclass
class BeamSearch(BeamSearchSettings, Strategy):
    """Beam search as a `Strategy`: the settings of `BeamSearchSettings` plus the state between
    rounds, delegating to `plan_beam`, `select_beam` and `update_beam`."""

    name = "beam_search"  # identifies the strategy in checkpoints

    def __post_init__(self):
        super().__post_init__()
        self.state = BeamState()

    def bind(self, context):
        super().bind(context)
        check_budget(self, context)  # before anything is calculated

    def plan_batch(self, n_solute, batch_index, round_df):
        return plan_beam(self, self.state, self.context, n_solute)

    def select(self, round_df_sorted, n_solute):
        return select_beam(self, self.context, round_df_sorted, n_solute)

    def end_round(self, round_df, selection, n_solute):
        site_permutations = self.context.site_permutations
        self.state = update_beam(self.state, round_df, selection,
                                 images=lambda c: equivalent_configurations(c, site_permutations))

    def restore_from_results(self, results_df):
        site_permutations = self.context.site_permutations
        self.state = restore_beam(self.state, results_df,
                                  images=lambda c: equivalent_configurations(c, site_permutations))

    def reselect(self, round_df, n_solute):
        self.state, selection = reselect_beam(self, self.state, self.context, round_df, n_solute)
        return selection

    def state_dict(self):
        return self.state.to_dict()

    def load_state_dict(self, state):
        self.state = BeamState.from_dict(state)
