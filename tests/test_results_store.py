"""Round files of the results table, and the search keeping only light columns in memory."""

import os

import numpy as np
import pandas as pd
import pytest

from autodpd.odyssey import results_store
from test_search import FakeRunner, _make_search


def _table(n_solute, rows=3):
    return pd.DataFrame({"Energy": [-float(i) for i in range(rows)], "n_solute": n_solute,
                         "Site_indices": [tuple(range(i, i + n_solute)) for i in range(rows)],
                         "Final_structure": [np.zeros((50, 3))] * rows, "Forces": [np.ones((50, 3))] * rows})


def test_round_files_sit_next_to_the_results_file_with_its_format(tmp_path):
    out = str(tmp_path / "S9_data.pkl.gz")
    assert results_store.rounds_folder(out) == str(tmp_path / "S9_data_rounds")
    assert results_store.round_path(out, 5) == str(tmp_path / "S9_data_rounds" / "n_solute_5.pkl.gz")
    assert results_store.split_extensions("run.v2.pkl.gz") == ("run.v2", ".pkl.gz")


def test_rounds_are_written_once_and_read_back_full_or_light(tmp_path):
    out = str(tmp_path / "r.pkl.gz")
    for n in (1, 2, 3):
        results_store.write_round(out, n, _table(n))
    assert results_store.saved_rounds(out) == [1, 2, 3]
    full = results_store.load_results(out)
    assert len(full) == 9 and "Forces" in full
    light = results_store.load_results(out, light_only=True)
    assert len(light) == 9 and not set(results_store.HEAVY_COLUMNS) & set(light.columns)


def test_light_loading_drops_each_rounds_structures_before_reading_the_next(tmp_path, monkeypatch):
    out = str(tmp_path / "r.pkl.gz")
    for n in (1, 2, 3):
        results_store.write_round(out, n, _table(n))
    calls = []
    read_round, light = results_store.read_round, results_store.light
    monkeypatch.setattr(results_store, "read_round", lambda path, n: calls.append(f"read {n}") or read_round(path, n))
    monkeypatch.setattr(results_store, "light", lambda df: calls.append("light") or light(df))
    results_store.load_results(out, light_only=True)
    assert calls == ["read 1", "light", "read 2", "light", "read 3", "light"]


def test_combining_builds_the_single_file_with_every_column(tmp_path):
    out = str(tmp_path / "r.pkl.gz")
    for n in (1, 2):
        results_store.write_round(out, n, _table(n))
    assert results_store.combine_rounds(out) == 6
    combined = pd.read_pickle(out)
    assert list(combined["n_solute"]) == [1, 1, 1, 2, 2, 2] and "Final_structure" in combined


class _HeavyRunner(FakeRunner):
    """Rows with structure columns, like a real runner's."""

    def result_row(self, candidate, n_solute, info, sites):
        row = super().result_row(candidate, n_solute, info, sites)
        row["Final_structure"] = np.zeros((100, 3))
        return row

    def extract_round_results(self, candidates, n_solute, status_by_name, job_name_map, sites):
        energy = self.energy_by_n_solute.get(n_solute, self.default_energy)
        return pd.DataFrame([self.result_row(c, n_solute, {"energy": energy}, sites) for c in candidates])


def test_the_search_keeps_light_columns_in_memory_and_every_column_on_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = []
    search = _make_search(tmp_path, _HeavyRunner(energy_by_n_solute={}), n_sites=6, n_solute_max=3,
                          stop_after_n_positive_mu_star=99)
    search.log = messages.append
    returned = search.run()

    assert all("Final_structure" not in part for part in search.all_round_dfs)
    assert "Final_structure" not in returned
    out = str(tmp_path / "results.pkl.gz")
    assert results_store.saved_rounds(out) == [1, 2, 3]
    combined = pd.read_pickle(out)
    assert len(combined) == len(returned) and "Final_structure" in combined
    assert any("combined the round files into" in m for m in messages)


def test_a_continued_run_adds_rounds_and_rebuilds_the_single_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=6, n_solute_max=2,
                 stop_after_n_positive_mu_star=99).run()
    again = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=6, n_solute_max=3,
                         stop_after_n_positive_mu_star=99)
    again.resume_or_init()
    again.run()
    combined = pd.read_pickle(tmp_path / "results.pkl.gz")
    assert sorted(set(combined["n_solute"])) == [1, 2, 3]
    # the re-choice of the n_solute=2 parents is in its round file and in the single file
    assert combined[combined["n_solute"] == 2]["selected_as"].notna().any()


def test_a_fresh_start_also_moves_old_round_files_aside(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=2).run()
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=1).run()
    assert len(list(tmp_path.glob("results_rounds.before_fresh_start_*"))) == 1
    assert results_store.saved_rounds(str(tmp_path / "results.pkl.gz")) == [1]


def test_loading_from_a_path_without_results_says_where_it_looked(tmp_path):
    with pytest.raises(FileNotFoundError, match="results_rounds"):
        results_store.load_results(str(tmp_path / "results.pkl.gz"), light_only=True)


def test_mid_search_the_full_table_so_far_can_be_loaded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = _HeavyRunner(energy_by_n_solute={}, crash_after=2)
    search = _make_search(tmp_path, runner, n_sites=6, n_solute_max=3, stop_after_n_positive_mu_star=99)
    original = runner.wait_for_completion

    def crash_in_round_three(candidates, n_solute, *args, **kwargs):
        runner.crash_after = 2 if n_solute == 3 else None
        return original(candidates, n_solute, *args, **kwargs)

    runner.wait_for_completion = crash_in_round_three
    with pytest.raises(RuntimeError):
        search.run()
    so_far = results_store.load_results(str(tmp_path / "results.pkl.gz"))
    assert sorted(set(so_far["n_solute"])) == [1, 2] and "Final_structure" in so_far
