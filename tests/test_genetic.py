"""The genetic-algorithm strategy, run through the search against a fake runner with a known energy landscape."""

import pandas as pd
import pytest

from autodpd.odyssey.provenance import best_per_n, lineage, takeover_report
from autodpd.odyssey.strategies import Genetic
from test_search import FakeRunner, _make_search

N_SITES = 12
SITE_ENERGY = [-0.05 * (i % 5) - 0.01 * i for i in range(N_SITES)]  # distinct, so the optimum is unique


def landscape(candidate):
    """Additive site energies plus a pair term, so the best configuration is not simply the best sites."""
    sites = sorted(candidate)
    pair = sum(0.03 for a, b in zip(sites, sites[1:]) if b - a == 1)  # neighbours repel
    return sum(SITE_ENERGY[i] for i in sites) + pair


class LandscapeRunner(FakeRunner):
    """Energies from `landscape`; remembers every batch it was asked to calculate."""

    def __init__(self, crash_after_results=None):
        super().__init__(energy_by_n_solute={})
        self.batches = []
        self.reported = 0
        self.crash_after_results = crash_after_results

    def submit(self, candidates, n_solute):
        self.batches.append((n_solute, list(candidates)))
        return super().submit(candidates, n_solute)

    def wait_for_completion(self, candidates, n_solute, futures, poll_interval=60, max_restarts=3, on_result=None):
        job_name_map = {c: f"n{n_solute}_{tuple(sorted(c))}" for c in candidates}
        for c in candidates:
            if self.crash_after_results is not None and self.reported == self.crash_after_results:
                raise RuntimeError("the kernel died")
            self.reported += 1
            if on_result is not None:
                on_result(c, {"energy": landscape(c)})
        return {jn: "finished" for jn in job_name_map.values()}, job_name_map

    def extract_round_results(self, candidates, n_solute, status_by_name, job_name_map, sites):
        return pd.DataFrame([self.result_row(c, n_solute, {"energy": landscape(c)}, sites) for c in candidates])


def run_genetic(tmp_path, runner=None, strategy=None, n_solute_max=3, max_calculations_per_round=40, resume=False):
    runner = runner if runner is not None else LandscapeRunner()
    strategy = strategy if strategy is not None else Genetic(population_size=10, n_generations=4, seed=1)
    search = _make_search(tmp_path, runner, n_sites=N_SITES, stop_after_n_positive_mu_star=99,
                          n_solute_max=n_solute_max, max_calculations_per_round=max_calculations_per_round,
                          strategy=strategy)
    if resume:
        search.resume_or_init()
    return search.run(), runner


def test_every_configuration_has_n_solute_sites_and_is_calculated_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, runner = run_genetic(tmp_path)

    assert (df["Site_indices"].map(len) == df["n_solute"]).all()
    assert not df.duplicated(["Site_indices"]).any(), "no configuration is calculated twice"
    submitted = [tuple(sorted(c)) for _, batch in runner.batches for c in batch]
    assert len(submitted) == len(set(submitted)) == len(df)


def test_a_round_runs_several_generations_within_the_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, runner = run_genetic(tmp_path, max_calculations_per_round=25)

    batches_of_round_3 = [batch for n, batch in runner.batches if n == 3]
    assert len(batches_of_round_3) >= 2, "generations are separate batches"
    assert len(batches_of_round_3[0]) == 10, "generation 0 is a whole population"
    for n_solute in (2, 3):
        assert len(df[df["n_solute"] == n_solute]) <= 25


def test_the_budget_alone_can_end_a_round(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, runner = run_genetic(tmp_path, strategy=Genetic(population_size=10, n_generations=50, seed=1),
                              n_solute_max=3, max_calculations_per_round=17)

    assert len(df[df["n_solute"] == 3]) == 17


def _fresh_folder(tmp_path, monkeypatch, name):
    folder = tmp_path / name
    folder.mkdir()
    monkeypatch.chdir(folder)  # the search writes its plots to the working directory
    return folder


def test_a_seed_makes_the_run_reproducible(tmp_path, monkeypatch):
    first, _ = run_genetic(_fresh_folder(tmp_path, monkeypatch, "a"))
    second, _ = run_genetic(_fresh_folder(tmp_path, monkeypatch, "b"))
    other, _ = run_genetic(_fresh_folder(tmp_path, monkeypatch, "c"),
                           strategy=Genetic(population_size=10, n_generations=4, seed=2))

    columns = ["n_solute", "Site_indices", "origin", "parent"]
    assert first[columns].equals(second[columns])
    assert not first[columns].equals(other[columns])


def test_an_interrupted_generation_resumes_on_exactly_the_same_course(tmp_path, monkeypatch):
    reference, _ = run_genetic(_fresh_folder(tmp_path, monkeypatch, "reference"))

    interrupted = _fresh_folder(tmp_path, monkeypatch, "interrupted")
    # round 1 holds 12 single-site configurations, round 2 starts with a population of 10, so
    # dying after 27 results is in the middle of round 2's second generation
    with pytest.raises(RuntimeError):
        run_genetic(interrupted, runner=LandscapeRunner(crash_after_results=27))
    resumed, runner = run_genetic(interrupted, resume=True)

    columns = ["n_solute", "Site_indices", "Energy", "origin", "parent"]
    key = ["n_solute", "Site_indices"]
    assert (resumed.sort_values(key).reset_index(drop=True)[columns]
            .equals(reference.sort_values(key).reset_index(drop=True)[columns]))
    assert not [c for _, batch in runner.batches for c in batch if len(c) == 1], "finished rounds are not redone"


def test_provenance_records_crossover_mutation_and_second_parents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, _ = run_genetic(tmp_path, n_solute_max=4)

    assert {"seed", "extension", "crossover", "mutation"} <= set(df["origin"])
    crossed = df[df["origin"] == "crossover"]
    assert crossed["parent2"].map(lambda p: isinstance(p, tuple)).all()
    assert (df[df["origin"] != "crossover"]["parent2"].isna()).all()
    children = df[df["origin"].isin(["crossover", "mutation"])]
    by_config = dict(zip(df["Site_indices"], df["n_solute"]))
    for row in children.itertuples():
        assert by_config[row.parent] == row.n_solute, "a child's parent is a configuration of the same round"


def test_lineage_leads_back_to_n_solute_1_through_generations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, _ = run_genetic(tmp_path, n_solute_max=4)

    chain = lineage(df, best_per_n(df)["Site_indices"].iloc[-1])
    assert chain[0]["n_solute"] == 1 and chain[0]["origin"] == "seed"
    assert chain[-1]["n_solute"] == 4
    report = takeover_report(df)  # works on a table with the genetic origins
    assert set(report["n_solute"]) <= set(df["n_solute"]) and len(report) <= df["n_solute"].nunique()


def test_the_search_finds_the_best_configuration_without_calculating_everything(tmp_path, monkeypatch):
    from itertools import combinations

    n_solute = 4
    optimum = min(landscape(c) for c in combinations(range(N_SITES), n_solute))
    found = 0
    for seed in range(5):
        folder = _fresh_folder(tmp_path, monkeypatch, f"seed{seed}")
        df, _ = run_genetic(folder, strategy=Genetic(population_size=20, n_generations=6, seed=seed),
                            n_solute_max=n_solute, max_calculations_per_round=80)
        round_df = df[df["n_solute"] == n_solute]
        assert len(round_df) <= 80 < len(list(combinations(range(N_SITES), n_solute)))  # 495 configurations
        found += round_df["Energy"].min() <= optimum + 1e-12
    assert found >= 4


@pytest.mark.parametrize("bad", [
    {"population_size": 1}, {"n_generations": 0}, {"elite_fraction": 1.0}, {"elite_fraction": -0.1},
    {"crossover_rate": 1.5}, {"tournament_size": 0}, {"n_survivors": 0}, {"seed": -1},
])
def test_bad_genetic_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        Genetic(**bad)


def test_a_beam_checkpoint_cannot_be_resumed_as_a_genetic_search(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=N_SITES, n_solute_max=2).run()

    with pytest.raises(ValueError, match="written by the 'beam_search' strategy"):
        run_genetic(tmp_path, resume=True)


# -- the beam strategy on the same kind of landscape --------------------------------------------------

MIRROR_SITE_ENERGY = [-0.11, -0.02, -0.07, -0.13, -0.01, -0.09, -0.09, -0.01, -0.13, -0.07, -0.02, -0.11]  # E[i] == E[11-i]


def mirror_landscape(candidate):
    """Site energies plus a repulsion between neighbouring sites; unchanged by the mirror i <-> 11 - i,
    so a configuration and its mirror image are exactly degenerate (as at a symmetric GB)."""
    sites = sorted(candidate)
    return sum(MIRROR_SITE_ENERGY[i] for i in sites) + sum(0.04 for a, b in zip(sites, sites[1:]) if b - a == 1)


class MirrorLandscapeRunner(LandscapeRunner):
    def wait_for_completion(self, candidates, n_solute, futures, poll_interval=60, max_restarts=3, on_result=None):
        job_name_map = {c: f"n{n_solute}_{tuple(sorted(c))}" for c in candidates}
        for c in candidates:
            if on_result is not None:
                on_result(c, {"energy": mirror_landscape(c)})
        return {jn: "finished" for jn in job_name_map.values()}, job_name_map

    def extract_round_results(self, candidates, n_solute, status_by_name, job_name_map, sites):
        return pd.DataFrame([self.result_row(c, n_solute, {"energy": mirror_landscape(c)}, sites) for c in candidates])


def test_beam_search_with_mirror_dedup_and_momentum_finds_the_optimum(tmp_path, monkeypatch):
    from itertools import combinations

    from autodpd.odyssey.search import Search
    from autodpd.odyssey.settings import SearchSettings, ThermoReferences
    from autodpd.odyssey.sites import canonicalize
    from symmetry_helpers import permutations_from_mirror_map
    from autodpd.odyssey.strategies import BeamSearch
    from test_search import FakeDPD

    monkeypatch.chdir(tmp_path)
    mirror = permutations_from_mirror_map({i: 11 - i for i in range(N_SITES)})
    runner = MirrorLandscapeRunner()
    search = Search(
        sites=[f"s{i}" for i in range(N_SITES)], site_permutations=mirror, runner=runner, dpd=FakeDPD(),
        defect_name="beam", settings=SearchSettings(max_calculations_per_round=40, n_solute_max=5,
                                                    stop_after_n_positive_mu_star=99),
        references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=10, mu_host=0.0, mu_solute_bulk=0.0),
        defect_area=1.0,
        log=lambda msg: None, out_path=str(tmp_path / "r.pkl"), checkpoint_path=str(tmp_path / "c.pkl"),
        strategy=BeamSearch(exploration_fraction=0.1, improvement_fraction=0.2))
    df = search.run()

    for n_solute, round_df in df.groupby("n_solute"):
        configurations = [frozenset(t) for t in round_df["Site_indices"]]
        assert all(len(c) == n_solute for c in configurations), "a configuration never changes size"
        assert all(canonicalize(c, mirror) == c for c in configurations), "only one of each mirror pair"
        assert len(set(configurations)) == len(configurations), "nothing is calculated twice"
        every = list(combinations(range(N_SITES), n_solute))
        assert round_df["Energy"].min() == pytest.approx(min(mirror_landscape(c) for c in every))
    assert len(df[df["n_solute"] == 5]) < len(list(combinations(range(N_SITES), 5))) / 2  # far from enumerating
    assert "momentum" in set(df["selected_as"])
