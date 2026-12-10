"""Candidate generation and survivor selection for the beam search.

Borrows its exploration mechanism from the UCT formula in Kiyohara &
Mizoguchi, J. Chem. Phys. 148, 241741 (2018): `-avg + C*sqrt(2*log(N_tot)/n_i)`
balances "looks good on average" against "hasn't been tried much" in one
principled score, applied here at the site level (not the tree-path level
the paper uses, since we submit real batches of real calculations per round
with no cheap proxy for a partial configuration's value). `avg` is the site's
average place within its rounds (0 = best), not its average energy: total
energies of different n_solute differ by several eV per solute and would bias
the average toward whichever sites the beam used most at high n_solute.
"""

import numpy as np
import pandas as pd


def exploration_count(n_beam_derived, fraction):
    """How many exploration candidates make them `fraction` of the round's total
    (beam-derived + exploration): n_explore / (n_beam_derived + n_explore) = fraction.
    At least 1 whenever exploration is on."""
    if fraction <= 0:
        return 0
    return max(1, round(fraction / (1 - fraction) * n_beam_derived))


def random_candidates_for(n_sites, n_solute, exclude, n_random, canonicalize, rng):
    """`n_random` unique random n_solute-site configs (canonicalized by `canonicalize(c)` --
    symmetry-equivalent draws collapse together), not already in `exclude`. `rng` is a
    `numpy.random.Generator`, so a seeded one makes the draws reproducible."""
    found = set()
    attempts, max_attempts = 0, n_random * 50  # safety valve if the pool is nearly exhausted
    while len(found) < n_random and attempts < max_attempts:
        drawn = rng.choice(n_sites, size=n_solute, replace=False)
        c = canonicalize(frozenset(int(i) for i in drawn))
        if c not in exclude and c not in found:
            found.add(c)
        attempts += 1
    return found


def round_percentiles(energies):
    """Each configuration's place among the configurations of its own round: 0 for the lowest
    energy, 1 for the highest (ties share their average place; a round of one gives 0.5). Comparing
    within a round keeps rounds of different n_solute apart: every added solute shifts the total
    energy by several eV, so raw energies of different rounds can't be averaged together."""
    energies = pd.Series(np.asarray(energies, dtype=float))
    if len(energies) < 2:
        return np.full(len(energies), 0.5)
    return ((energies.rank(method="average") - 1) / (len(energies) - 1)).to_numpy()


class SiteStats:
    """Running per-site statistics over every evaluated configuration so far (not just survivors),
    used to bias exploration toward promising or under-visited sites.

    site_visits : per site, how many evaluated configurations contained it.
    site_rank_sum : per site, the sum of those configurations' places within their round
        (`round_percentiles`, 0 = best of its round, 1 = worst). site_rank_sum / site_visits is
        the site's average place, comparable across sites whatever rounds they were seen in.
    """

    def __init__(self):
        self.site_visits = {}
        self.site_rank_sum = {}

    def update(self, round_df, images=None):
        """Adds one round's configurations (all of the same n_solute). `images(configuration)`, if
        given, returns every configuration that is exactly degenerate with it by symmetry (itself
        included); each of those counts as evaluated, so the symmetric partners of the calculated
        sites don't look untried. Without it, only the calculated configuration counts."""
        if "n_solute" in round_df and round_df["n_solute"].nunique() > 1:
            raise ValueError("SiteStats.update takes one round at a time: the places of configurations are "
                             "compared within their own round")
        for place, site_indices in zip(round_percentiles(round_df["Energy"]), round_df["Site_indices"]):
            for configuration in (images(frozenset(site_indices)) if images else [site_indices]):
                for s in configuration:
                    self.site_visits[s] = self.site_visits.get(s, 0) + 1
                    self.site_rank_sum[s] = self.site_rank_sum.get(s, 0) + place

    @classmethod
    def from_results(cls, results_df, images=None):
        """The statistics of a whole results table, rebuilt round by round (used on resume)."""
        stats = cls()
        for _, round_df in results_df.groupby("n_solute", sort=True):
            stats.update(round_df, images)
        return stats

    def score(self, site, n_tot, c):
        if self.site_visits.get(site, 0) == 0:
            return np.inf  # never-tried sites always get top priority
        avg = self.site_rank_sum[site] / self.site_visits[site]
        return -avg + c * np.sqrt(2 * np.log(max(n_tot, 1)) / self.site_visits[site])

    def site_probabilities(self, n_sites, floor=0.0):
        """The probability of drawing each site: UCB scores shifted to be positive, normalized, then
        mixed with a uniform share `floor`, so every site keeps at least floor / n_sites."""
        n_tot = sum(self.site_visits.values())
        all_avgs = [self.site_rank_sum[s] / self.site_visits[s] for s in self.site_visits]
        c = 0.5 * (max(all_avgs) - min(all_avgs)) if len(all_avgs) > 1 else 0.5

        scores = np.array([self.score(i, n_tot, c) for i in range(n_sites)])
        finite = np.isfinite(scores)
        fill_value = scores[finite].max() if finite.any() else 1.0
        weights = np.where(finite, scores, fill_value)
        weights = weights - weights.min() + 1e-6  # shift positive for sampling
        probs = weights / weights.sum()
        return (1 - floor) * probs + floor / n_sites

    def ucb_candidates_for(self, n_sites, n_solute, exclude, n_random, canonicalize, rng, floor=0.0):
        """`n_random` unique n_solute-site configs, sampled with probability weighted by UCB score
        (not uniform) -- still stochastic, to keep some diversity, just informed by what's already
        been learned this run. `floor` is the uniform share of the site probabilities (see
        `site_probabilities`); without it the lowest-scoring site is never drawn. Falls back to plain
        random sampling before any site statistics exist yet (round 1). `rng` is a
        `numpy.random.Generator`."""
        if not self.site_visits:
            return random_candidates_for(n_sites, n_solute, exclude, n_random, canonicalize, rng)
        probs = self.site_probabilities(n_sites, floor)

        found = set()
        attempts, max_attempts = 0, n_random * 50
        while len(found) < n_random and attempts < max_attempts:
            drawn = rng.choice(n_sites, size=n_solute, replace=False, p=probs)
            c_cand = canonicalize(frozenset(int(i) for i in drawn))
            if c_cand not in exclude and c_cand not in found:
                found.add(c_cand)
            attempts += 1
        return found


def momentum_count(keep_n, improvement_fraction):
    """How many of `keep_n` survivor places go to the biggest round-over-round improvers: about
    `improvement_fraction` of them, but whenever there are at least two places at least one goes to
    the lowest energies and at least one to momentum. 0 turns momentum off; with one place, the
    best by energy is kept."""
    if improvement_fraction <= 0 or keep_n < 2:
        return 0
    return min(keep_n - 1, max(1, int(improvement_fraction * keep_n + 0.5)))


def select_survivors(round_df_sorted, keep_n, parent_energy_of, improvement_fraction):
    """`keep_n` survivors: the lowest energies, plus `momentum_count(keep_n, improvement_fraction)`
    places for the biggest round-over-round improvement (energy - parent_energy) among the rest.
    Candidates with no known parent can't take a momentum place (nothing to compare against) but
    can still be picked by energy. Momentum places that can't be filled go to the next-lowest
    energies, so the beam is never smaller than `keep_n` while candidates are left.

    Returns (kept rows, the momentum picks among them).
    """
    keep_n = min(keep_n, len(round_df_sorted))
    n_momentum = momentum_count(keep_n, improvement_fraction)
    primary = round_df_sorted.iloc[:keep_n - n_momentum]
    remaining = round_df_sorted.iloc[keep_n - n_momentum:]

    momentum_picks = remaining.iloc[:0]
    if n_momentum:
        has_parent = remaining["Site_indices"].map(lambda t: frozenset(t) in parent_energy_of)
        with_parent = remaining[has_parent].copy()
        with_parent["delta"] = [e - parent_energy_of[frozenset(t)]
                                for e, t in zip(with_parent["Energy"], with_parent["Site_indices"])]
        momentum_picks = with_parent.sort_values("delta", kind="stable").iloc[:n_momentum].drop(columns="delta")

    # unfilled momentum places go to the next-lowest energies not already picked
    refill = remaining.drop(index=momentum_picks.index).iloc[:n_momentum - len(momentum_picks)]
    return pd.concat([primary, momentum_picks, refill]), momentum_picks
