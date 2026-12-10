"""conclude_round as a function, and the checkpoint's mu* history."""

import pandas as pd

from autodpd.odyssey.checkpoint import load_checkpoint
from autodpd.odyssey.rounds import conclude_round
from autodpd.odyssey.strategies import BeamSearch, SearchContext

from test_search import FakeRunner, _make_search


def _strategy(n_sites=4):
    strategy = BeamSearch(exploration_fraction=0.0, improvement_fraction=0.0)
    strategy.bind(SearchContext(sites=[f"s{i}" for i in range(n_sites)], site_permutations=[tuple(range(n_sites))],
                                canonicalize=lambda c: c, max_calculations_per_round=1000))
    return strategy


def _round(energies):
    candidates = [frozenset([i]) for i in range(len(energies))]
    df = pd.DataFrame({"Energy": energies, "Site_indices": [(i,) for i in range(len(energies))], "n_solute": 1})
    meta = {c: {"origin": "seed", "parent": None, "parent_energy": float("nan")} for c in candidates}
    return df, meta


def _conclude(energies, mu_history=None, **kwargs):
    df, meta = _round(energies)
    options = dict(energy_clean_defect=0.0, mu_host=0.0, mu_solute_bulk=0.0, stop_after_n_positive_mu_star=1)
    options.update(kwargs)
    return df, conclude_round(_strategy(), df, meta, 1, mu_history or {}, **options)


def test_conclude_round_finds_the_best_energy_and_mu_star():
    _, conclusion = _conclude([-1.0, -3.0, -2.0])
    assert conclusion.best_energy == -3.0 and conclusion.mu_star == -3.0
    assert conclusion.mu_history == {1: -3.0} and not conclusion.stop
    assert list(conclusion.round_df_sorted["Energy"]) == [-3.0, -2.0, -1.0]


def test_conclude_round_adds_provenance_and_selection_columns_without_touching_the_input():
    df, conclusion = _conclude([-1.0, -3.0])
    assert {"origin", "parent_energy", "selected_as", "round_rank"} <= set(conclusion.round_df.columns)
    assert list(conclusion.round_df["round_rank"]) == [2, 1]
    assert "origin" not in df.columns


def test_conclude_round_stops_on_positive_mu_star_unless_a_range_is_pinned():
    assert _conclude([1.0, 2.0])[1].stop
    assert not _conclude([1.0, 2.0], stop_on_mu_star=False)[1].stop


def test_conclude_round_does_not_modify_the_given_history():
    history = {}
    _conclude([-1.0], mu_history=history)
    assert history == {}


def test_the_checkpoint_holds_the_mu_star_of_the_last_completed_round(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    search = _make_search(tmp_path, FakeRunner(energy_by_n_solute={1: -2.0, 2: -3.0}), n_solute_max=2)
    search.run()
    checkpoint = load_checkpoint(search.checkpoint_path)
    assert checkpoint["last_completed_n_solute"] == 2
    assert set(checkpoint["mu_history"]) == {1, 2}
