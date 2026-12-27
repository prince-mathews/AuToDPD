"""The strategy interface: BeamSearch through it, and how checkpoints and frozen plans are tied to a strategy."""

import pickle

import pytest

from autodpd.odyssey.strategies import BeamSearch, Strategy
from test_search import FakeRunner, _make_search


def test_an_explicit_beam_strategy_behaves_like_the_default_built_from_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    strategy = BeamSearch(exploration_fraction=0.5, improvement_fraction=0.0)
    _make_search(tmp_path, runner, n_sites=8, stop_after_n_positive_mu_star=99, n_solute_max=3,
                 max_calculations_per_round=14, strategy=strategy).run()

    assert runner.n_candidates[2] == 14 and runner.n_candidates[3] == 12  # as with the settings in test_search


def test_beam_strategy_rejects_an_exploration_fraction_of_one():
    with pytest.raises(ValueError):
        BeamSearch(exploration_fraction=1.0)


def test_a_checkpoint_cannot_be_resumed_by_another_strategy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=2).run()

    class Other(BeamSearch):
        name = "other"

    other = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=3,
                         strategy=Other())
    with pytest.raises(ValueError, match="written by the 'beam_search' strategy"):
        other.resume_or_init()


def test_the_base_strategy_leaves_planning_and_selection_to_subclasses():
    with pytest.raises(NotImplementedError):
        Strategy().plan_batch(1, 0, None)
    with pytest.raises(NotImplementedError):
        Strategy().select(None, 1)


# -- the strategies as plain functions of explicit state -------------------------------------------

def _context(n_sites=5, budget=1000):
    from autodpd.odyssey.strategies import SearchContext

    return SearchContext(sites=[f"s{i}" for i in range(n_sites)], site_permutations=[tuple(range(n_sites))],
                         canonicalize=lambda c: c, max_calculations_per_round=budget)


def _round_df(candidates, energies):
    import pandas as pd

    return pd.DataFrame({"Site_indices": [tuple(sorted(c)) for c in candidates], "Energy": energies,
                         "parent_energy": float("nan")})


def test_beam_functions_need_no_strategy_object():
    from autodpd.odyssey.strategies.beam_search import BeamState, BeamSearchSettings, plan_beam, select_beam, update_beam

    settings, ctx, state = BeamSearchSettings(exploration_fraction=0.0), _context(), BeamState()
    plan = plan_beam(settings, state, ctx, n_solute=1)
    assert len(plan.candidates) == 5

    df = _round_df(plan.candidates, [-float(i) for i in range(5)]).sort_values("Energy")
    selection = select_beam(settings, ctx, df, n_solute=1)
    new_state = update_beam(state, df, selection)

    assert state.survivors is None and state.site_visits == {}  # the old state is not modified
    assert len(new_state.survivors) == 5 and set(new_state.site_visits) == set(range(5))
    assert len(plan_beam(settings, new_state, ctx, n_solute=2).candidates) == 10


def test_beam_exploration_is_reproducible_with_a_seed():
    from autodpd.odyssey.strategies.beam_search import BeamState, BeamSearchSettings, plan_beam

    # 12 sites, one survivor, filtering from n_solute=2: round 3 has 10 beam children + exploration
    ctx = _context(n_sites=12, budget=20)
    state = BeamState(survivors=[frozenset({0, 1})], survivor_energy={frozenset({0, 1}): -1.0},
                      site_visits={i: 1 for i in range(12)}, site_rank_sum={i: 0.08 * i for i in range(12)})

    def explored(seed):
        settings = BeamSearchSettings(exploration_fraction=0.5, seed=seed)
        plan = plan_beam(settings, state, ctx, n_solute=3)
        return {c for c in plan.candidates if plan.meta[c]["origin"] == "exploration"}

    assert len(explored(0)) == 10
    assert explored(0) == explored(0)
    assert explored(0) != explored(1)


def test_genetic_functions_need_no_strategy_object():
    from autodpd.odyssey.strategies.genetic import (GeneticSettings, GeneticState, plan_genetic, select_genetic,
                                                    update_genetic)

    settings, ctx, state = GeneticSettings(population_size=4, n_generations=1, n_survivors=2), _context(), GeneticState()
    plan = plan_genetic(settings, state, ctx, 1, 0, _round_df([], []))
    assert len(plan.candidates) == 4

    df = _round_df(plan.candidates, [-float(i) for i in range(4)]).sort_values("Energy")
    new_state = update_genetic(state, select_genetic(settings, df, 1))
    assert state.survivors is None and len(new_state.survivors) == 2
    # the same inputs give the same plan: the generator is seeded from (seed, n_solute, batch_index)
    assert plan_genetic(settings, state, ctx, 1, 0, _round_df([], [])).candidates == plan.candidates


def test_the_strategy_state_survives_a_checkpoint_round_trip():
    from autodpd.odyssey.strategies import BeamSearch

    state = {"survivors": [frozenset({0})], "survivor_energy": {frozenset({0}): -1.0},
             "site_visits": {0: 2}, "site_rank_sum": {0: 0.5}}
    strategy = BeamSearch()
    strategy.load_state_dict(state)
    assert strategy.state_dict() == state


def test_exploration_floor_must_be_a_share():
    with pytest.raises(ValueError, match="exploration_floor"):
        BeamSearch(exploration_floor=1.5)


def test_the_first_beam_round_calculates_one_site_of_each_mirror_pair():
    from autodpd.odyssey.sites import canonicalize
    from symmetry_helpers import permutations_from_mirror_map
    from autodpd.odyssey.strategies import SearchContext
    from autodpd.odyssey.strategies.beam_search import BeamState, BeamSearchSettings, plan_beam

    mirror = permutations_from_mirror_map({0: 0, 1: 2, 2: 1, 3: 4, 4: 3})  # 1<->2 and 3<->4 are twins
    ctx = SearchContext(sites=[f"s{i}" for i in range(5)], site_permutations=mirror,
                        canonicalize=lambda c: canonicalize(c, mirror), max_calculations_per_round=100)
    plan = plan_beam(BeamSearchSettings(), BeamState(), ctx, n_solute=1)
    assert sorted(sorted(c) for c in plan.candidates) == [[0], [1], [3]]


def test_site_statistics_credit_the_mirror_image_of_each_calculated_configuration():
    from autodpd.odyssey.sites import equivalent_configurations
    from symmetry_helpers import permutations_from_mirror_map
    from autodpd.odyssey.strategies import Selection
    from autodpd.odyssey.strategies.beam_search import BeamState, update_beam

    mirror = permutations_from_mirror_map({0: 0, 1: 2, 2: 1})
    df = _round_df([frozenset({0}), frozenset({1})], [-1.0, -2.0])
    state = update_beam(BeamState(), df, Selection(df),
                        images=lambda c: equivalent_configurations(c, mirror))
    assert state.site_visits == {0: 1, 1: 1, 2: 1}  # site 2 was not calculated, but its twin 1 was
    assert state.site_rank_sum == {0: 1.0, 1: 0.0, 2: 0.0}  # (1,) was the better of the two


@pytest.mark.parametrize("budget", [20, 35, 45])
def test_the_beam_keeps_the_most_parents_whose_children_fit_in_the_budget(budget):
    """Parents share children, so far more of them fit than budget / children per parent."""
    import itertools

    from autodpd.odyssey.strategies import BeamSearchSettings
    from autodpd.odyssey.strategies.beam_search import distinct_children, select_beam

    context = _context(n_sites=8, budget=budget)
    pairs = [frozenset(c) for c in itertools.combinations(range(8), 2)]
    df = _round_df(pairs, [float(i) for i in range(len(pairs))])
    kept = select_beam(BeamSearchSettings(exploration_fraction=0, improvement_fraction=0), context, df, 2).kept

    n_children = [len(distinct_children(pairs[:k], 8, lambda c: c)) for k in range(1, len(pairs) + 1)]
    assert len(kept) == sum(n <= budget for n in n_children) > budget // 6


def _second_generation(**settings):
    """(first generation from lowest energy up, meta of the second) for 20 of the triples of 12 sites."""
    import itertools

    from autodpd.odyssey.strategies import GeneticSettings
    from autodpd.odyssey.strategies.genetic import GeneticState, plan_genetic

    triples = [frozenset(c) for c in itertools.combinations(range(12), 3)][::11]
    df = _round_df(triples, [float(i) for i in range(len(triples))])
    settings = GeneticSettings(population_size=len(triples), n_generations=3, elite_fraction=0, **settings)
    return [tuple(sorted(t)) for t in triples], plan_genetic(settings, GeneticState(), _context(12), 3, 1, df).meta


def test_genetic_parents_are_mostly_the_low_energy_ones():
    ranked, meta = _second_generation(tournament_size=5, crossover_rate=0.0)
    ranks = [ranked.index(m["parent"]) for m in meta.values()]
    assert len(ranks) == 20 and sum(ranks) / len(ranks) < len(ranked) / 4, "the best of 5 random ones, on average"


def test_a_mutated_configuration_records_the_parent_it_was_made_from():
    _, meta = _second_generation(tournament_size=2, crossover_rate=0.0)
    for child, m in meta.items():
        assert m["origin"] == "mutation" and len(child & set(m["parent"])) == 2, "one of the 3 sites was moved"
