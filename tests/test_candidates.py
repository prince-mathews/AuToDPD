import pandas as pd

import pytest

import numpy as np

from autodpd.odyssey.candidates import (SiteStats, exploration_count, momentum_count,
                                     random_candidates_for, round_percentiles, select_survivors)
from autodpd.odyssey.sites import canonicalize
from symmetry_helpers import permutations_from_mirror_map


def test_exploration_count_makes_exploration_the_requested_share_of_the_round():
    assert exploration_count(90, 0.1) == 10  # 10 of 100
    assert exploration_count(100, 0.5) == 100
    assert exploration_count(1000, 0.0) == 0
    assert exploration_count(2, 0.01) == 1, "at least one whenever exploration is on"


def _round_df(rows):
    return pd.DataFrame(rows).sort_values("Energy").reset_index(drop=True)


def _ranked(n):
    """n configurations (i,) with energy i (so (0,) is the best), each improved over its parent by
    -i (so the WORST energy is the biggest improver), sorted by energy."""
    df = _round_df([{"Site_indices": (i,), "Energy": float(i)} for i in range(n)])
    parent_energy_of = {frozenset((i,)): 2.0 * i for i in range(n)}  # delta = -i
    return df, parent_energy_of


@pytest.mark.parametrize("keep_n, fraction, n_momentum", [
    (1, 0.2, 0),   # one place: the best by energy
    (2, 0.2, 1),   # two places: one of each
    (4, 0.2, 1),
    (10, 0.2, 2),
    (30, 0.2, 6),
    (4, 0.0, 0),   # momentum off
    (4, 0.9, 3),   # never all places: the best by energy always stays
])
def test_momentum_gets_its_share_but_never_every_place(keep_n, fraction, n_momentum):
    assert momentum_count(keep_n, fraction) == n_momentum


@pytest.mark.parametrize("keep_n, fraction", [(1, 0.2), (2, 0.2), (4, 0.2), (4, 0.9), (10, 0.2)])
def test_the_best_configuration_is_always_kept_even_when_it_improved_least(keep_n, fraction):
    df, parent_energy_of = _ranked(12)
    kept, momentum_picks = select_survivors(df, keep_n, parent_energy_of, fraction)
    assert (0,) in set(kept["Site_indices"])
    assert len(kept) == keep_n and len(momentum_picks) == momentum_count(keep_n, fraction)


def test_momentum_places_go_to_the_biggest_improvers_among_the_rest():
    df, parent_energy_of = _ranked(12)
    kept, momentum_picks = select_survivors(df, keep_n=10, parent_energy_of=parent_energy_of, improvement_fraction=0.2)
    assert set(kept["Site_indices"]) == {(i,) for i in range(8)} | {(11,), (10,)}
    assert list(momentum_picks["Site_indices"]) == [(11,), (10,)]
    assert "delta" not in kept.columns


def test_momentum_places_that_cannot_be_filled_go_to_the_next_lowest_energies():
    df, _ = _ranked(12)
    # nothing has a parent (e.g. all exploration candidates): no momentum pick is possible
    kept, momentum_picks = select_survivors(df, keep_n=10, parent_energy_of={}, improvement_fraction=0.2)
    assert len(momentum_picks) == 0
    assert list(kept["Site_indices"]) == [(i,) for i in range(10)]


def test_keeping_more_than_there_is_keeps_everything():
    df, parent_energy_of = _ranked(3)
    kept, _ = select_survivors(df, keep_n=10, parent_energy_of=parent_energy_of, improvement_fraction=0.2)
    assert sorted(kept["Site_indices"]) == [(0,), (1,), (2,)]


# -- exploration draws ------------------------------------------------------------------------------

_MIRROR = permutations_from_mirror_map({0: 0, 1: 2, 2: 1, 3: 4, 4: 3, 5: 5})  # sites 1<->2 and 3<->4 are twins


def _canonical(c):
    return canonicalize(c, _MIRROR)


def _check_draws(found, n_solute, exclude):
    for c in found:
        assert len(c) == n_solute and all(isinstance(i, int) for i in c)
        assert c == canonicalize(c, _MIRROR), "every draw is the canonical representative"
        assert c not in exclude


def test_random_draws_are_unique_canonical_and_not_excluded():
    exclude = {canonicalize(frozenset({0, 1}), _MIRROR)}
    found = random_candidates_for(6, 2, exclude, 5, _canonical, np.random.default_rng(0))
    assert len(found) == 5
    _check_draws(found, 2, exclude)


def test_random_draws_stop_when_the_pool_runs_out():
    # 6 sites, pairs up to mirror symmetry: fewer than 15; asking for 100 returns all there are
    all_pairs = {canonicalize(frozenset({a, b}), _MIRROR) for a in range(6) for b in range(a + 1, 6)}
    found = random_candidates_for(6, 2, set(), 100, _canonical, np.random.default_rng(0))
    assert found == all_pairs


def test_ucb_draws_are_unique_canonical_not_excluded_and_reproducible():
    stats = SiteStats()
    stats.site_visits = {i: 2 for i in range(6)}
    stats.site_rank_sum = {i: 0.2 * i for i in range(6)}
    exclude = {canonicalize(frozenset({0, 5}), _MIRROR)}

    def draw(seed):
        return stats.ucb_candidates_for(6, 2, exclude, 4, _canonical, np.random.default_rng(seed))

    found = draw(3)
    assert len(found) == 4
    _check_draws(found, 2, exclude)
    assert draw(3) == found


# ── site statistics: places within a round, minimum share ────────────────────

def _rows(n_solute, energies):
    """One round: configuration i holds sites {i, 10} (site 10 is in all of them)."""
    return pd.DataFrame({"Site_indices": [(i, 10)[:n_solute] if n_solute <= 2 else (i, 10, 11)
                                          for i in range(len(energies))],
                         "Energy": energies, "n_solute": n_solute})


def test_round_percentiles_put_the_best_at_0_and_the_worst_at_1():
    assert round_percentiles([-3.0, -1.0, -2.0]).tolist() == [0.0, 1.0, 0.5]
    assert round_percentiles([-1.0, -1.0]).tolist() == [0.5, 0.5]  # ties share their place
    assert round_percentiles([-5.0]).tolist() == [0.5]


def test_site_statistics_do_not_depend_on_the_energy_level_of_a_round():
    # every added solute shifts the total energy by several eV; that shift must not reach the statistics
    rounds = [_rows(1, [-1.0, -2.0, -3.0]), _rows(2, [-10.0, -12.0, -11.0])]
    shifted = [rounds[0], rounds[1].assign(Energy=rounds[1]["Energy"] - 100.0)]
    a = SiteStats.from_results(pd.concat(rounds))
    b = SiteStats.from_results(pd.concat(shifted))
    assert a.site_visits == b.site_visits and a.site_rank_sum == b.site_rank_sum
    assert a.site_rank_sum[2] == 0.0 + 0.5  # best of round 1, middle of round 2


def test_site_statistics_take_one_round_at_a_time():
    with pytest.raises(ValueError, match="one round at a time"):
        SiteStats().update(pd.concat([_rows(1, [-1.0]), _rows(2, [-2.0])]))


def test_from_results_is_the_same_as_updating_round_by_round():
    rounds = [_rows(1, [-1.0, -2.0, -3.0]), _rows(2, [-10.0, -12.0, -11.0])]
    step = SiteStats()
    for r in rounds:
        step.update(r)
    rebuilt = SiteStats.from_results(pd.concat(rounds[::-1]))  # row order of the table does not matter
    assert step.site_visits == rebuilt.site_visits and step.site_rank_sum == rebuilt.site_rank_sum


def test_without_a_floor_the_lowest_scoring_site_is_never_drawn_and_with_one_every_site_can_be():
    stats = SiteStats()
    stats.site_visits = {i: 10 for i in range(6)}
    stats.site_rank_sum = {i: 1.0 * i for i in range(6)}  # site 5 has the worst average place
    assert stats.site_probabilities(6, floor=0.0)[5] < 1e-6
    p = stats.site_probabilities(6, floor=0.1)
    assert p.min() >= 0.1 / 6 - 1e-12 and abs(p.sum() - 1) < 1e-12
    assert np.argmax(p) == 0  # the scores still decide the order
