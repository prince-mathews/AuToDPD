"""Genetic algorithm over the site sets of one n_solute.

Every round (one n_solute) runs several generations. All configurations of a round have exactly
n_solute sites, so mu*, the phase diagram, stopping and checkpoints keep their per-n meaning.

Generation 0 is seeded from the previous round: the best configurations found there, each grown by one
site (the same step beam search takes), topped up with random configurations if there are too few.
Every later generation breeds `population_size - elite` new configurations from the best
`population_size` evaluated so far in the round (tournament selection), by crossover of two parents
or by mutation of one. A configuration is never calculated twice: children already evaluated in
the round are discarded. Every configuration is reduced to its canonical form under the symmetry
operations of the defect, so children related by one of them count as one.

Each batch draws from its own random generator, seeded by (seed, n_solute, batch index), so a run is
reproducible and an interrupted round resumes on exactly the same course.

The algorithm is written as plain functions of explicit inputs (`plan_genetic`, `select_genetic`,
`update_genetic`) with the settings in `GeneticSettings` and what is remembered between rounds in
`GeneticState`. `Genetic` is the `Strategy` object that holds the two and calls the functions.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from autodpd.odyssey.strategies.base import Plan, Selection, Strategy, eligible

_ATTEMPTS_PER_CHILD = 50  # safety valve if the pool of unseen configurations is nearly exhausted


@dataclass
class GeneticSettings:
    """
    population_size : configurations in the population, and in generation 0.
    n_generations : generations per round, generation 0 included. The round also ends when
        `max_calculations_per_round` calculations have been used, or no unseen child can be found.
    elite_fraction : share of the population that carries over unchanged to the next generation, so
        each later generation calculates population_size - round(elite_fraction * population_size) children.
    crossover_rate : probability that a child comes from crossover of two parents; otherwise it is a
        mutation of one parent.
    tournament_size : parents are the best of this many random members of the population.
    n_survivors : best configurations of a round that seed the next one.
    seed : makes the run reproducible.
    """

    population_size: int = 50
    n_generations: int = 5
    elite_fraction: float = 0.2
    crossover_rate: float = 0.7
    tournament_size: int = 3
    n_survivors: int = 10
    seed: int = 0

    def __post_init__(self):
        if self.population_size < 2:
            raise ValueError(f"population_size ({self.population_size}) must be at least 2")
        if self.n_generations < 1:
            raise ValueError(f"n_generations ({self.n_generations}) must be at least 1")
        if not 0 <= self.elite_fraction < 1:
            raise ValueError(f"elite_fraction ({self.elite_fraction}) must be in [0, 1)")
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError(f"crossover_rate ({self.crossover_rate}) must be in [0, 1]")
        if self.tournament_size < 1:
            raise ValueError(f"tournament_size ({self.tournament_size}) must be at least 1")
        if self.n_survivors < 1:
            raise ValueError(f"n_survivors ({self.n_survivors}) must be at least 1")
        if self.seed < 0:
            raise ValueError(f"seed ({self.seed}) must not be negative")

    @property
    def children_per_generation(self):
        return max(1, self.population_size - round(self.elite_fraction * self.population_size))


@dataclass
class GeneticState:
    """What the strategy remembers between rounds (this is what the checkpoint stores).

    survivors : best configurations of the previous round, lowest energy first (None before round 1).
    survivor_energy : their energies.
    """

    survivors: Optional[list] = None
    survivor_energy: dict = field(default_factory=dict)


def plan_genetic(settings, state, context, n_solute, batch_index, round_df):
    """The next generation of the round (`round_df`: results of its earlier generations)."""
    rng = np.random.default_rng([settings.seed, n_solute, batch_index])
    used = len(round_df)
    room = context.max_calculations_per_round - used
    size = settings.population_size if batch_index == 0 else settings.children_per_generation
    size = min(size, room)
    if size <= 0:
        return Plan(candidates=[], last=True)

    seen = {frozenset(t) for t in round_df["Site_indices"]} if used else set()
    if batch_index == 0:
        meta = _initial_population(state, context, n_solute, size, seen, rng)
        kind = "initial population"
    else:
        meta = _children(settings, context, round_df, n_solute, size, seen, rng)
        kind = "children"
    candidates = sorted(meta, key=lambda c: sorted(c))
    last = batch_index + 1 >= settings.n_generations or used + len(candidates) >= context.max_calculations_per_round
    return Plan(candidates=candidates, meta=meta,
                description=f"generation {batch_index + 1} of {settings.n_generations}: "
                            f"{len(candidates)} {kind}",
                last=last)


def select_genetic(settings, round_df_sorted, n_solute):
    """The best `n_survivors` configurations of the finished round."""
    kept = round_df_sorted.head(settings.n_survivors)
    return Selection(kept, kept.iloc[:0], [
        f"evaluated {len(round_df_sorted)}, kept the best {len(kept)} as seeds for n_solute={n_solute + 1}"])


def reselect_genetic(settings, state, round_df_sorted, n_solute):
    """The seeds of the completed round `n_solute` chosen again with the current settings: (new state,
    Selection) if they differ from those of `state` (e.g. after the round that ended an earlier run, which
    chose none), else (`state`, None)."""
    selection = select_genetic(settings, round_df_sorted, n_solute)
    survivors = [frozenset(t) for t in selection.kept["Site_indices"]]
    stored = state.survivors or []
    if set(survivors) == set(stored):
        return state, None
    if stored:
        note = (f"seeds for n_solute={n_solute + 1} chosen again with the current settings (n_survivors="
                f"{settings.n_survivors}): {len(survivors)} instead of the {len(stored)} stored in the checkpoint")
    else:
        note = (f"seeds for n_solute={n_solute + 1} chosen from the results of n_solute={n_solute}, which ended the "
                f"earlier run: the best {len(survivors)}")
    return update_genetic(state, selection), Selection(selection.kept, selection.momentum_picks,
                                                       [note] + selection.messages)


def update_genetic(state, selection):
    """The state after a round: the selected configurations become the next round's seeds."""
    kept = selection.kept
    return GeneticState(survivors=[frozenset(t) for t in kept["Site_indices"]],
                        survivor_energy={frozenset(t): e for t, e in zip(kept["Site_indices"], kept["Energy"])})


# -- generation 0 -------------------------------------------------------------------------------

def _initial_population(state, ctx, n_solute, size, seen, rng):
    nan = float("nan")
    meta = {}
    if state.survivors is None:  # first round: single-site configurations
        singles = [ctx.canonicalize(frozenset([i])) for i in range(ctx.n_sites)]
        singles = sorted(set(singles), key=lambda c: sorted(c))
        for index in rng.permutation(len(singles))[:size]:
            meta[singles[index]] = {"origin": "seed", "parent": None, "parent_energy": nan}
        return meta

    # grow the survivors by one site, best parents first, one child per parent per pass;
    # a parent that cannot add a new child drops out of later passes
    active = list(state.survivors)
    while active and len(meta) < size:
        still_active = []
        for parent in active:
            free = [i for i in range(ctx.n_sites) if i not in parent]
            order = rng.permutation(len(free))
            for index in order:
                child = ctx.canonicalize(frozenset(parent | {free[index]}))
                if child not in meta and child not in seen:
                    meta[child] = {"origin": "extension", "parent": tuple(sorted(parent)),
                                   "parent_energy": state.survivor_energy[parent]}
                    still_active.append(parent)
                    break
            if len(meta) >= size:
                break
        active = still_active
    _fill_randomly(ctx, meta, n_solute, size, seen, rng)
    return meta


def _fill_randomly(ctx, meta, n_solute, size, seen, rng):
    attempts = 0
    while len(meta) < size and attempts < _ATTEMPTS_PER_CHILD * size:
        attempts += 1
        sites = rng.choice(ctx.n_sites, size=n_solute, replace=False)
        child = ctx.canonicalize(frozenset(int(i) for i in sites))
        if child not in meta and child not in seen:
            meta[child] = {"origin": "random", "parent": None, "parent_energy": float("nan")}


# -- later generations --------------------------------------------------------------------------

def _children(settings, ctx, round_df, n_solute, size, seen, rng):
    ranked = eligible(round_df).sort_values(["Energy", "Site_indices"]).head(settings.population_size)
    population = [(tuple(t), e) for t, e in zip(ranked["Site_indices"], ranked["Energy"])]
    if not population:  # every configuration so far is excluded: nothing to breed from
        meta = {}
        _fill_randomly(ctx, meta, n_solute, size, seen, rng)
        return meta

    def pick_parent():
        contenders = rng.integers(len(population), size=min(settings.tournament_size, len(population)))
        return population[int(contenders.min())]  # the population is sorted: lowest index is the fittest

    meta = {}
    attempts = 0
    while len(meta) < size and attempts < _ATTEMPTS_PER_CHILD * size:
        attempts += 1
        first, second = pick_parent(), pick_parent()
        if first[0] != second[0] and rng.random() < settings.crossover_rate:
            sites, origin = _crossover(first[0], second[0], n_solute, rng), "crossover"
        else:
            sites, origin = _mutation(first[0], ctx.n_sites, rng), "mutation"
        child = ctx.canonicalize(frozenset(sites))
        if child in meta or child in seen:
            continue
        # a mutated configuration comes from `first` alone, whichever of the two has the lower energy
        better, other = (first, second) if origin == "mutation" or first[1] <= second[1] else (second, first)
        meta[child] = {"origin": origin, "parent": better[0], "parent_energy": better[1],
                       "parent2": other[0] if origin == "crossover" else None}
    return meta


def _crossover(first, second, n_solute, rng):
    """Sites both parents have, then random ones from the sites only one of them has."""
    shared = sorted(set(first) & set(second))
    only_one = sorted(set(first) ^ set(second))
    missing = n_solute - len(shared)
    chosen = [only_one[int(i)] for i in rng.permutation(len(only_one))[:missing]]
    return shared + chosen


def _mutation(parent, n_sites, rng):
    """One solute site moved to a random free site."""
    free = [i for i in range(n_sites) if i not in parent]
    if not free:
        return list(parent)
    kept = list(parent)
    del kept[int(rng.integers(len(kept)))]
    return kept + [free[int(rng.integers(len(free)))]]


@dataclass
class Genetic(GeneticSettings, Strategy):
    """The genetic algorithm as a `Strategy`: the settings of `GeneticSettings` plus the state
    between rounds, delegating to `plan_genetic`, `select_genetic` and `update_genetic`."""

    name = "genetic"

    def __post_init__(self):
        super().__post_init__()
        self.state = GeneticState()

    def plan_batch(self, n_solute, batch_index, round_df):
        return plan_genetic(self, self.state, self.context, n_solute, batch_index, round_df)

    def select(self, round_df_sorted, n_solute):
        return select_genetic(self, round_df_sorted, n_solute)

    def end_round(self, round_df, selection, n_solute):
        self.state = update_genetic(self.state, selection)

    def reselect(self, round_df, n_solute):
        self.state, selection = reselect_genetic(self, self.state, round_df, n_solute)
        return selection

    def state_dict(self):
        return {"survivors": self.state.survivors, "survivor_energy": self.state.survivor_energy}

    def load_state_dict(self, state):
        self.state = GeneticState(survivors=state["survivors"], survivor_energy=state["survivor_energy"])
