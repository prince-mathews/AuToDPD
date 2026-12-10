import pytest

from autodpd.odyssey.sites import (canonicalize, check_permutations, count_distinct_configurations,
                                 derive_filter_start_n_solute, equivalent_configurations, list_interface_ids)
from symmetry_helpers import permutations_from_mirror_map


def test_list_interface_ids():
    labels = {"0-3-0": 1, "0--3-0": 2, "1-1-0": 3, "1--1-0": 4}
    assert list_interface_ids(labels) == ["0", "1"]


def test_canonicalize_collapses_mirror_pair_to_same_representative():
    sites = ["0-0-0", "0-1-0", "0--1-0", "0-2-0", "0--2-0"]
    mirror = permutations_from_mirror_map({0: 0, 1: 2, 2: 1, 3: 4, 4: 3})  # shells +k <-> -k

    a = frozenset({1, 3})  # shells +1, +2
    b = frozenset({2, 4})  # mirror image: shells -1, -2
    assert canonicalize(a, mirror) == canonicalize(b, mirror) == a


def test_canonicalize_uses_every_symmetry_operation():
    # 4 sites on a ring: the translations by 0, 1, 2 and 3 places
    ring = [tuple((i + k) % 4 for i in range(4)) for k in range(4)]
    assert canonicalize(frozenset({2, 3}), ring) == frozenset({0, 1})
    assert canonicalize(frozenset({1, 3}), ring) == frozenset({0, 2})
    assert equivalent_configurations(frozenset({1, 3}), ring) == {frozenset({0, 2}), frozenset({1, 3})}


def test_canonicalize_refuses_to_lose_a_solute():
    merging = [(0, 1, 2), (0, 0, 2)]  # not a permutation: sites 0 and 1 both go to 0
    with pytest.raises(ValueError, match="merged two sites"):
        canonicalize(frozenset({0, 1}), merging)


@pytest.mark.parametrize("perms, message", [
    ([(0, 0, 2)], "not a permutation"),
    ([(1, 0, 2)], "identity"),
    ([(0, 1, 2), (1, 2, 0)], "not closed"),
])
def test_site_permutations_must_be_a_symmetry_group(perms, message):
    with pytest.raises(ValueError, match=message):
        check_permutations(perms, 3)


def _group(generators, n_sites):
    """The permutation group the generators make (closure under composition)."""
    group = {tuple(range(n_sites))}
    frontier = list(group)
    while frontier:
        p = frontier.pop()
        for g in generators:
            q = tuple(g[p[i]] for i in range(n_sites))
            if q not in group:
                group.add(q)
                frontier.append(q)
    return sorted(group)


def _identity(n_sites):
    return [tuple(range(n_sites))]


def test_without_symmetry_the_distinct_count_is_the_binomial():
    from math import comb

    for n_solute in range(0, 12):
        assert count_distinct_configurations(n_solute, _identity(10)) == comb(10, n_solute)


@pytest.mark.parametrize("generators, n_sites", [
    ([tuple(7 - i for i in range(8))], 8),  # a mirror without fixed sites
    ([(0, 1) + tuple(i + 1 if i % 2 == 0 else i - 1 for i in range(2, 10))], 10),  # a mirror with fixed sites
    ([tuple((i + 2) % 8 for i in range(8)), tuple(7 - i for i in range(8))], 8),  # translations x mirror (order 8)
    ([tuple(list(range(3, 9)) + [0, 1, 2]), (1, 0, 2, 4, 3, 5, 7, 6, 8)], 9),  # translations x a swap
])
def test_the_distinct_count_equals_a_brute_force_count_of_symmetry_classes(generators, n_sites):
    from itertools import combinations

    group = _group(generators, n_sites)
    for n_solute in range(0, n_sites + 1):
        brute = {canonicalize(frozenset(c), group) for c in combinations(range(n_sites), n_solute)}
        assert count_distinct_configurations(n_solute, group) == len(brute), n_solute


def test_the_distinct_counts_of_the_s9_interface_match_its_search():
    # 32 sites, mirror fixing sites 0 and 1 and swapping 2k <-> 2k+1: the full rounds of the real
    # S9 run calculated 17, 256 and 2495 configurations, and a full n_solute=4 round is 18040
    mirror = (0, 1) + tuple(i + 1 if i % 2 == 0 else i - 1 for i in range(2, 32))
    group = _group([mirror], 32)
    assert [count_distinct_configurations(n, group) for n in (1, 2, 3, 4)] == [17, 256, 2495, 18040]


def test_filtering_starts_at_the_first_round_whose_distinct_configurations_exceed_the_budget():
    # 10 sites, no symmetry: 45 pairs, 120 triples
    assert derive_filter_start_n_solute(_identity(10), max_calculations_per_round=100) == 3
    assert derive_filter_start_n_solute(_identity(10), max_calculations_per_round=120) == 4
    assert derive_filter_start_n_solute(_identity(10), max_calculations_per_round=1) == 2


def test_filtering_counts_symmetry_equivalent_configurations_once():
    # 8 sites with a mirror: 28 pairs, but only (28 + 4) / 2 = 16 distinct ones
    group = _group([tuple(7 - i for i in range(8))], 8)
    assert derive_filter_start_n_solute(group, max_calculations_per_round=16) == 3
    assert derive_filter_start_n_solute(group, max_calculations_per_round=15) == 2


def test_a_budget_that_covers_every_round_never_filters():
    assert derive_filter_start_n_solute(_identity(5), max_calculations_per_round=1_000_000) == 6


def test_symmetry_permutations_needs_every_site_of_the_interface():
    import numpy as np

    from autodpd.odyssey.site_identification import identify_defect_sites
    from autodpd.odyssey.sites import symmetry_permutations
    from ase.io import read
    from pathlib import Path

    structure = read(Path(__file__).parent / "data" / "Ni_S5_310.POSCAR", format="vasp").repeat((1, 1, 2))
    labels, _, geometry = identify_defect_sites(coords=structure.positions, lattice=np.array(structure.cell),
                                                return_geometry=True)
    sites = [label for label in labels if label.startswith("0-")]
    with pytest.raises(ValueError, match="not all sites of their interface"):
        symmetry_permutations(sites[:-1], geometry)
    with pytest.raises(ValueError, match="one interface"):
        symmetry_permutations(list(labels), geometry)
