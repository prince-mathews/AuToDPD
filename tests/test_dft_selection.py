import pandas as pd
import pytest

from autodpd.odyssey.dft_selection import select_for_dft


def _round(energies):
    return pd.DataFrame({"Site_indices": [(i,) for i in range(len(energies))], "Energy": energies})


def test_the_lowest_energies_come_first_and_the_spread_covers_the_rest():
    df = _round([-5.0, -1.0, -4.0, -3.0, -2.0, -0.5])
    assert select_for_dft(df, n_lowest=2, n_spread=2) == [(0,), (2,), (4,), (5,)]
    # lowest two are -5 and -4; the rest (-3, -2, -1, -0.5) is cut into two slices of two and the
    # second of each is taken: -2 and -0.5


def test_everything_is_selected_when_the_round_is_small():
    df = _round([-3.0, -1.0, -2.0])
    assert select_for_dft(df, n_lowest=25, n_spread=5) == [(0,), (2,), (1,)]


def test_the_spread_is_taken_only_from_within_the_energy_window():
    df = _round([-5.0, -4.9, -4.8, -3.9, 0.0, 5.0])
    picked = select_for_dft(df, n_lowest=1, n_spread=3, energy_window=1.0)
    assert picked == [(0,), (1,), (2,)], "-3.9, 0.0 and 5.0 are more than 1 eV above the best"


def test_configurations_already_sent_are_skipped_and_do_not_count():
    df = _round([-5.0, -4.0, -3.0, -2.0])
    assert select_for_dft(df, n_lowest=2, n_spread=0, already_selected=[(0,)]) == [(1,), (2,)]


def test_site_tuples_are_compared_regardless_of_order():
    df = pd.DataFrame({"Site_indices": [(1, 2), (0, 3)], "Energy": [-2.0, -1.0]})
    assert select_for_dft(df, n_lowest=2, n_spread=0, already_selected=[(2, 1)]) == [(0, 3)]


def test_no_spread_when_not_asked_for_and_an_empty_round_gives_nothing():
    assert select_for_dft(_round([-3.0, -2.0, -1.0]), n_lowest=1, n_spread=0) == [(0,)]
    assert select_for_dft(_round([]), n_lowest=5, n_spread=5) == []


def test_negative_counts_are_rejected():
    with pytest.raises(ValueError):
        select_for_dft(_round([-1.0]), n_lowest=-1)
