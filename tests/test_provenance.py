import numpy as np
import pandas as pd
import pytest

from autodpd.odyssey.provenance import (
    best_per_n, evolution_table, lineage, plot_occupancy_map, site_labels, takeover_report,
)


def _row(config, energy, origin="beam", parent=None, selected_as="energy"):
    return {
        "n_solute": len(config), "Site_indices": config,
        "Site_labels": "_".join(f"s{i}" for i in config), "Energy": energy,
        "origin": origin, "parent": parent, "parent_energy": float("nan"),
        "delta_vs_parent": float("nan"), "selected_as": selected_as, "round_rank": 1,
    }


@pytest.fixture
def results():
    """n=2 winner (0,1) grows from the n=1 winner (0,). At n=3 a different
    branch takes over: (0,2,3) via (0,)->(0,2), where (0,2) was only kept through
    a momentum slot. At n=4 an exploration draw with no parent wins."""
    return pd.DataFrame([
        _row((0,), -1.0, origin="seed"),
        _row((1,), -0.5, origin="seed"),
        _row((2,), -0.4, origin="seed"),
        _row((0, 1), -2.0, parent=(0,)),
        _row((0, 2), -1.6, parent=(0,), selected_as="momentum"),
        _row((1, 2), -1.5, parent=(1,)),
        _row((0, 1, 2), -2.5, parent=(0, 1)),
        _row((0, 2, 3), -3.0, parent=(0, 2)),
        _row((0, 1, 2, 3), -3.4, parent=(0, 1, 2)),
        _row((1, 2, 4, 5), -4.0, origin="exploration", selected_as=None),
    ])


def test_best_per_n_picks_the_lowest_energy_at_each_n_solute(results):
    best = best_per_n(results)
    assert list(best["n_solute"]) == [1, 2, 3, 4]
    assert list(best["Site_indices"]) == [(0,), (0, 1), (0, 2, 3), (1, 2, 4, 5)]


def test_lineage_runs_oldest_first_back_to_n_solute_1(results):
    chain = lineage(results, (0, 2, 3))
    assert [step["config"] for step in chain] == [(0,), (0, 2), (0, 2, 3)]
    assert chain[0]["origin"] == "seed"
    assert chain[1]["selected_as"] == "momentum"


def test_lineage_of_an_exploration_draw_is_just_itself(results):
    chain = lineage(results, (1, 2, 4, 5))
    assert [step["config"] for step in chain] == [(1, 2, 4, 5)]
    assert chain[0]["origin"] == "exploration"


def test_lineage_accepts_any_ordering_and_rejects_unknown_configs(results):
    assert lineage(results, frozenset({3, 2, 0}))[-1]["config"] == (0, 2, 3)
    with pytest.raises(KeyError):
        lineage(results, (7, 8))


def test_evolution_table_reports_added_removed_and_descent(results):
    table = evolution_table(results).set_index("n_solute")
    assert table.loc[2, "added"] == ["s1"] and table.loc[2, "removed"] == []
    assert bool(table.loc[2, "descends_from_previous_best"]) is True
    assert table.loc[3, "added"] == ["s2", "s3"] and table.loc[3, "removed"] == ["s1"]
    assert bool(table.loc[3, "descends_from_previous_best"]) is False


def test_takeover_report_finds_fork_point_and_momentum_steps(results):
    report = takeover_report(results).set_index("n_solute")
    row = report.loc[3]
    assert row["previous_winner"] == (0, 1)
    assert row["winner"] == (0, 2, 3)
    assert row["fork_point"] == (0,)
    assert row["momentum_steps"] == [(0, 2)]
    assert bool(row["entered_by_exploration"]) is False
    assert row["winner_lineage"] == [(0,), (0, 2), (0, 2, 3)]


def test_takeover_report_flags_an_exploration_winner_with_no_shared_ancestor(results):
    row = takeover_report(results).set_index("n_solute").loc[4]
    assert bool(row["entered_by_exploration"]) is True
    assert row["fork_point"] is None


def test_no_takeover_when_one_lineage_keeps_winning():
    df = pd.DataFrame([
        _row((0,), -1.0, origin="seed"),
        _row((0, 1), -2.0, parent=(0,)),
        _row((0, 1, 2), -3.0, parent=(0, 1)),
    ])
    assert len(takeover_report(df)) == 0
    assert evolution_table(df)["descends_from_previous_best"].tolist() == [None, True, True]


def test_site_labels_are_recovered_from_the_sites_column(results):
    assert site_labels(results)[3] == "s3"


def test_plot_occupancy_map_marks_best_configuration_and_saves(results, tmp_path):
    out = tmp_path / "occupancy.png"
    fig, ax = plot_occupancy_map(results, path=str(out))
    assert out.exists()
    grid = ax.images[0].get_array()
    assert grid.shape == (4, 6)
    assert list(grid[2]) == [1, 0, 1, 1, 0, 0]  # n_solute=3 winner is (0, 2, 3)


# -- dpd_structures: the configurations in the diagram, with their structures ---------------------------------

def _round_files(tmp_path, results):
    """`results` written as round files, with a structure per configuration (its energy in the cell)."""
    from ase import Atoms

    from autodpd.odyssey.results_store import write_round

    out_path = str(tmp_path / "results.pkl.gz")
    table = results.copy()
    table["Job_name"] = [f"job{i}" for i in range(len(table))]
    table["Initial_structure"] = [Atoms("Ni", cell=[e, 1, 1]) for e in -table["Energy"]]
    table["Final_structure"] = [Atoms("Nb", cell=[e, 1, 1]) for e in -table["Energy"]]
    for n_solute, group in table.groupby("n_solute"):
        write_round(out_path, n_solute, group)
    return out_path


def _diagram(results):
    from autodpd.dpd import DefectPhaseDiagram

    dpd = DefectPhaseDiagram("Nb", [-3.0, 1.0], mu_host=-0.5, mu_solute_bulk=-1.0, temperatures=0)
    dpd.add_phase("clean defect", 0, 20, 0.0, 10.0, e_pure=0.0)
    for row in best_per_n(results).itertuples(index=False):
        dpd.add_phase(f"n_solute={row.n_solute}", row.n_solute, 20, row.Energy, 10.0, e_pure=0.0)
    return dpd


def test_dpd_structures_gives_each_phase_with_its_structures(tmp_path, results):
    from autodpd.odyssey.provenance import dpd_structures

    table = dpd_structures(_round_files(tmp_path, results))
    assert list(table["Phase"]) == ["n_solute=1", "n_solute=2", "n_solute=3", "n_solute=4"]
    assert list(table["Site_indices"]) == list(best_per_n(results)["Site_indices"])
    assert [s.cell[0, 0] for s in table["Final_structure"]] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert all(s.get_chemical_symbols() == ["Ni"] for s in table["Initial_structure"])
    assert "Stable" not in table.columns


def test_dpd_structures_reads_a_single_results_file_too(tmp_path, results):
    from autodpd.odyssey.provenance import dpd_structures
    from autodpd.odyssey.results_store import combine_rounds

    out_path = _round_files(tmp_path, results)
    combine_rounds(out_path)
    import shutil
    shutil.rmtree(tmp_path / "results_rounds")
    assert list(dpd_structures(out_path)["Site_indices"]) == list(best_per_n(results)["Site_indices"])


def test_dpd_structures_with_the_diagram_says_where_each_phase_is_stable(tmp_path, results):
    from autodpd.odyssey.provenance import dpd_structures

    dpd = _diagram(results)
    table = dpd_structures(_round_files(tmp_path, results), dpd=dpd)
    dpd._compute_energies()
    order, mu, _ = dpd.get_stable_phases(dpd._energies[:, 0])
    stable = {dpd.labels[i]: (mu[k], mu[k + 1]) for k, i in enumerate(order)}
    for row in table.itertuples(index=False):
        assert row.Stable == (row.Phase in stable)
        if row.Stable:
            assert (row.Stable_from, row.Stable_to) == pytest.approx(stable[row.Phase])
        else:
            assert np.isnan(row.Stable_from) and np.isnan(row.Stable_to)
    assert not table["Stable"].all() and table["Stable"].any()  # the example has both
    only = dpd_structures(_round_files(tmp_path, results), dpd=dpd, stable_only=True)
    assert list(only["Phase"]) == list(table.loc[table["Stable"], "Phase"])


def test_dpd_structures_refuses_a_diagram_of_another_search(tmp_path, results):
    from autodpd.odyssey.provenance import dpd_structures

    other = results.copy()
    other.loc[other["Site_indices"] == (0, 1), "Energy"] = -2.2
    with pytest.raises(ValueError, match="pass the diagram of this search"):
        dpd_structures(_round_files(tmp_path, results), dpd=_diagram(other))
    with pytest.raises(ValueError, match="stable_only needs the phase diagram"):
        dpd_structures(_round_files(tmp_path, results), stable_only=True)
