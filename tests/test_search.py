"""Exercises Search.run()'s stopping/range logic against a fake runner
and DPD -- no pyiron or executorlib involved, since Search itself only
needs its runner to expose submit/wait_for_completion/extract_round_results."""

import pandas as pd
import pytest

from autodpd.odyssey.search import Search
from autodpd.odyssey.settings import SearchSettings, ThermoReferences
from autodpd.odyssey.strategies import BeamSearch


class FakeRunner:
    """Every candidate 'finishes' with a fixed energy per n_solute (set via
    `energy_by_n_solute`), independent of which sites are in it -- enough to
    drive select_survivors/the mu* stopping rule without needing anything LAMMPS-shaped."""

    def __init__(self, energy_by_n_solute, default_energy=-1.0, crash_after=None):
        self.energy_by_n_solute = energy_by_n_solute
        self.default_energy = default_energy
        self.crash_after = crash_after  # raise once this many candidates have reported a result
        self.rounds_run = []
        self.n_candidates = {}

    def submit(self, candidates, n_solute):
        self.rounds_run.append(n_solute)
        self.n_candidates[n_solute] = len(candidates)
        return {c: None for c in candidates}

    def wait_for_completion(self, candidates, n_solute, futures, poll_interval=60, max_restarts=3,
                            on_result=None):
        job_name_map = {c: f"n{n_solute}_{tuple(sorted(c))}" for c in candidates}
        for reported, c in enumerate(candidates):
            if self.crash_after is not None and reported == self.crash_after:
                raise RuntimeError("the kernel died")
            if on_result is not None:
                on_result(c, {"energy": self.energy_by_n_solute.get(n_solute, self.default_energy)})
        status_by_name = {jn: "finished" for jn in job_name_map.values()}
        return status_by_name, job_name_map

    def result_row(self, candidate, n_solute, info, sites):
        site_tuple = tuple(sorted(candidate))
        return {
            "Energy": info["energy"],
            "Site_labels": "_".join(sites[i] for i in site_tuple),
            "Site_indices": site_tuple,
            "n_solute": n_solute,
        }

    def cleanup_round(self, candidates, status_by_name, job_name_map):
        pass

    def extract_round_results(self, candidates, n_solute, status_by_name, job_name_map, sites):
        energy = self.energy_by_n_solute.get(n_solute, self.default_energy)
        return pd.DataFrame([self.result_row(c, n_solute, {"energy": energy}, sites) for c in candidates])


class FakeDPD:
    def __init__(self):
        self.phases = []
        self.plots = 0

    def add_phase(self, label, n_solute, n_total, e_alloy, e_pure, area, clean_formation_energy=None):
        self.phases.append(label)

    def plot_at_temperature(self, **kwargs):
        self.plots += 1
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        return fig, ax


def _make_search(tmp_path, runner, n_sites=5, stop_after_n_positive_mu_star=1, n_solute_min=None, n_solute_max=None,
                 max_calculations_per_round=1000, exploration_fraction=0.0, resume_interrupted_round="ask",
                 strategy=None, site_permutations=None, dft=None, dft_wait_at_end=False):
    """A search on `n_sites` sites (without symmetry unless `site_permutations` are given); without
    `strategy`, beam search with the given exploration and no momentum slots."""
    if strategy is None:
        strategy = BeamSearch(exploration_fraction=exploration_fraction, improvement_fraction=0.0)
    return Search(
        sites=[f"s{i}" for i in range(n_sites)],
        site_permutations=site_permutations if site_permutations is not None else [tuple(range(n_sites))],
        runner=runner,
        dpd=FakeDPD(),
        defect_name="test_defect",
        settings=SearchSettings(
            max_calculations_per_round=max_calculations_per_round,
            stop_after_n_positive_mu_star=stop_after_n_positive_mu_star,
            n_solute_min=n_solute_min,
            n_solute_max=n_solute_max,
            resume_interrupted_round=resume_interrupted_round,
        ),
        references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=10, mu_host=0.0, mu_solute_bulk=0.0),
        defect_area=1.0,
        log=lambda msg: None,
        out_path=str(tmp_path / "results.pkl.gz"),
        checkpoint_path=str(tmp_path / "checkpoint.pkl"),
        strategy=strategy,
        dft=dft,
        dft_wait_at_end=dft_wait_at_end,
    )


def test_default_behavior_stops_as_soon_as_mu_star_is_positive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # mu* = e_best/n_solute here (energy_clean_defect=mu_host=mu_solute_bulk=0); a positive energy at
    # n_solute=1 makes mu* positive immediately, so with stop_after_n_positive_mu_star=1 the search
    # should stop right after round 1 without a range in play.
    runner = FakeRunner(energy_by_n_solute={1: 5.0, 2: 5.0, 3: 5.0})
    search = _make_search(tmp_path, runner, stop_after_n_positive_mu_star=1)
    search.run()

    assert runner.rounds_run == [1]
    assert list(search.mu_history.keys()) == [1]


def test_n_solute_max_runs_the_full_range_ignoring_mu_star(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Same mu_star-triggering energies as above at every round -- without a range this
    # would stop after round 1, same as the previous test. With n_solute_max=3, it must
    # run all three rounds regardless.
    runner = FakeRunner(energy_by_n_solute={1: 5.0, 2: 5.0, 3: 5.0})
    search = _make_search(tmp_path, runner, stop_after_n_positive_mu_star=1, n_solute_max=3)
    search.run()

    assert runner.rounds_run == [1, 2, 3]
    assert list(search.mu_history.keys()) == [1, 2, 3]


def test_n_solute_max_never_exceeds_the_structural_ceiling(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # mu* always negative, never stops on its own
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    search = _make_search(tmp_path, runner, n_sites=3, stop_after_n_positive_mu_star=1, n_solute_max=100)
    search.run()

    assert runner.rounds_run == [1, 2, 3]  # capped by n_sites, not by the oversized n_solute_max


def test_exploration_adds_the_requested_share_of_each_filtered_round(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    # filtering starts at n_solute=2; fraction 0.5 leaves half of the budget of 14 to the beam: one
    # survivor per round, so round 2 grows 1 seed into 7 beam-derived pairs and round 3 grows 1 pair
    # into 6 beam-derived triples, and exploration equals the beam part (14 and 12 in total)
    search = _make_search(tmp_path, runner, n_sites=8, stop_after_n_positive_mu_star=99, n_solute_max=3,
                          max_calculations_per_round=14, exploration_fraction=0.5)
    search.run()

    assert runner.n_candidates[2] == 14
    assert runner.n_candidates[3] == 12


def test_every_round_whose_configurations_fit_in_the_budget_is_calculated_in_full(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    # 8 sites, budget 28: all 28 pairs fit and are run, the 56 triples do not, so the pairs'
    # survivors are already trimmed to the most whose distinct triples fit in 28
    search = _make_search(tmp_path, runner, n_sites=8, stop_after_n_positive_mu_star=99, n_solute_max=3,
                          max_calculations_per_round=28)
    df = search.run()

    assert runner.n_candidates[2] == 28
    assert 4 <= df[df["n_solute"] == 2]["selected_as"].notna().sum() < 28
    assert 6 < runner.n_candidates[3] <= 28


@pytest.mark.parametrize("budget", [16, 15])
def test_the_budget_counts_symmetry_equivalent_configurations_once(tmp_path, monkeypatch, budget):
    from symmetry_helpers import permutations_from_mirror_map

    monkeypatch.chdir(tmp_path)
    mirror = permutations_from_mirror_map({i: 7 - i for i in range(8)})
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    _make_search(tmp_path, runner, n_sites=8, stop_after_n_positive_mu_star=99, n_solute_max=2,
                 max_calculations_per_round=budget, site_permutations=mirror).run()

    # 8 sites with a mirror: 4 distinct seeds and 16 distinct pairs (of 28)
    assert runner.n_candidates[1] == 4
    if budget == 16:
        assert runner.n_candidates[2] == 16  # every distinct pair fits
    else:
        # the beam has to filter the pairs: it keeps the most seeds whose distinct pairs fit in 15
        assert runner.n_candidates[2] <= 15


def test_a_search_without_a_strategy_is_rejected(tmp_path):
    with pytest.raises(TypeError, match="BeamSearchSettings.*GeneticSettings"):
        Search(sites=["s0", "s1"], site_permutations=[(0, 1)], runner=FakeRunner({}), dpd=FakeDPD(),
                   defect_name="d", settings=SearchSettings(max_calculations_per_round=10),
                   references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=10, mu_host=0.0,
                                               mu_solute_bulk=0.0), defect_area=1.0,
                   log=lambda msg: None, out_path=str(tmp_path / "r.pkl"),
                   checkpoint_path=str(tmp_path / "c.pkl"), strategy=None)


def test_n_solute_min_greater_than_n_solute_max_is_rejected(tmp_path):
    runner = FakeRunner(energy_by_n_solute={})
    with pytest.raises(ValueError):
        _make_search(tmp_path, runner, n_solute_min=5, n_solute_max=2)


def test_results_record_the_lowest_energy_parent_of_every_beam_child(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    df = _make_search(tmp_path, runner, n_sites=5, stop_after_n_positive_mu_star=99, n_solute_max=3).run()

    seeds = df[df["n_solute"] == 1]
    assert (seeds["origin"] == "seed").all() and seeds["parent"].isna().all()

    children = df[df["n_solute"] > 1]
    assert (children["origin"] == "beam").all()
    by_config = {t: n for t, n in zip(df["Site_indices"], df["n_solute"])}
    for row in children.itertuples():
        assert set(row.parent) <= set(row.Site_indices) and len(row.parent) == row.n_solute - 1
        assert by_config[row.parent] == row.n_solute - 1  # the parent was evaluated in the previous round
        # every energy ties, so the tie-break picks the smallest sorted parent: drop the largest site
        assert row.parent == row.Site_indices[:-1]


def test_results_record_how_each_configuration_fared_as_a_survivor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    # filtering starts at n_solute=2, so the seeds' survivors are already trimmed; with a budget of 4,
    # one seed (4 pairs) and one pair (3 triples) fit, two would not
    search = _make_search(tmp_path, runner, n_sites=5, stop_after_n_positive_mu_star=99, n_solute_max=3,
                          max_calculations_per_round=4)
    df = search.run()

    for n_solute in (1, 2):
        round_df = df[df["n_solute"] == n_solute]
        assert (round_df["selected_as"] == "energy").sum() == 1
        assert round_df["selected_as"].isna().sum() == len(round_df) - 1
    assert df[df["n_solute"] == 3]["selected_as"].isna().all(), "the last round chooses no parents"
    for n_solute in (1, 2, 3):
        round_df = df[df["n_solute"] == n_solute]
        assert sorted(round_df["round_rank"]) == list(range(1, len(round_df) + 1))


def test_lineage_of_the_best_configuration_reaches_n_solute_1(tmp_path, monkeypatch):
    from autodpd.odyssey.provenance import best_per_n, lineage

    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    df = _make_search(tmp_path, runner, n_sites=5, stop_after_n_positive_mu_star=99, n_solute_max=3).run()

    best = best_per_n(df)
    chain = lineage(df, best["Site_indices"].iloc[-1])
    assert [step["n_solute"] for step in chain] == [1, 2, 3]
    assert chain[0]["origin"] == "seed"


def test_an_interrupted_round_resumes_with_only_the_missing_candidates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    crashing = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}, crash_after=3), n_sites=5, n_solute_max=1)
    with pytest.raises(RuntimeError):
        crashing.run()
    assert (tmp_path / "checkpoint.pkl.round_plan").exists() and (tmp_path / "checkpoint.pkl.round_results").exists()

    runner = FakeRunner(energy_by_n_solute={})
    resumed = _make_search(tmp_path, runner, n_sites=5, n_solute_max=1)
    resumed.resume_or_init()
    df = resumed.run()

    assert runner.n_candidates[1] == 2, "5 candidates, 3 already had results"
    assert sorted(df["Site_indices"]) == [(i,) for i in range(5)], "every candidate exactly once"
    assert not (tmp_path / "checkpoint.pkl.round_plan").exists(), "mid-round files go once the round completes"
    assert not (tmp_path / "checkpoint.pkl.round_results").exists()


def test_a_resumed_round_reuses_the_frozen_candidate_list_instead_of_drawing_a_new_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    crashing = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}, crash_after=1), n_sites=5, n_solute_max=1)
    with pytest.raises(RuntimeError):
        crashing.run()

    resumed = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=5, n_solute_max=1)

    def must_not_plan_again(*args, **kwargs):
        raise AssertionError("the round's candidates were frozen when it started")

    resumed._plan_round = must_not_plan_again
    resumed.run()


def test_a_frozen_plan_for_a_different_structure_is_ignored(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    crashing = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}, crash_after=2), n_sites=5, n_solute_max=1)
    with pytest.raises(RuntimeError):
        crashing.run()

    runner = FakeRunner(energy_by_n_solute={})
    other = _make_search(tmp_path, runner, n_sites=4, n_solute_max=1)  # different site labels
    other.run()

    assert runner.n_candidates[1] == 4, "nothing was taken over from the 5-site run"


def test_no_mid_round_or_temporary_files_remain_after_a_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=2).run()
    leftovers = [p.name for p in tmp_path.iterdir() if ".round_" in p.name or p.name.startswith(".tmp")]
    assert leftovers == []


def test_a_failing_mid_round_save_is_logged_and_does_not_stop_the_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = []
    search = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=3, n_solute_max=1)
    search.log = messages.append

    def disk_full(row):
        raise OSError("no space left on device")

    search.round_state.append = disk_full
    df = search.run()

    assert len(df) == 3 and any("could not save a result mid-round" in m for m in messages)


def _interrupt_round_after(tmp_path, n_done):
    crashing = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}, crash_after=n_done), n_sites=5,
                            n_solute_max=1)
    with pytest.raises(RuntimeError):
        crashing.run()


def test_resume_interrupted_round_false_starts_the_round_over(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _interrupt_round_after(tmp_path, 3)
    runner = FakeRunner(energy_by_n_solute={})
    df = _make_search(tmp_path, runner, n_sites=5, n_solute_max=1, resume_interrupted_round=False).run()

    assert runner.n_candidates[1] == 5, "all candidates run again"
    assert len(df) == 5


def test_resume_interrupted_round_true_continues_without_asking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _interrupt_round_after(tmp_path, 3)
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("should not ask"))
    runner = FakeRunner(energy_by_n_solute={})
    _make_search(tmp_path, runner, n_sites=5, n_solute_max=1, resume_interrupted_round=True).run()

    assert runner.n_candidates[1] == 2


@pytest.mark.parametrize("answer, submitted", [("n", 5), ("No", 5), ("", 2), ("y", 2)])
def test_ask_puts_the_question_after_showing_how_far_the_round_got(tmp_path, monkeypatch, answer, submitted):
    monkeypatch.chdir(tmp_path)
    _interrupt_round_after(tmp_path, 3)
    questions = []
    monkeypatch.setattr("builtins.input", lambda prompt="": questions.append(prompt) or answer)
    runner = FakeRunner(energy_by_n_solute={})
    _make_search(tmp_path, runner, n_sites=5, n_solute_max=1, resume_interrupted_round="ask").run()

    assert len(questions) == 1 and "3 of 5 candidates already have results" in questions[0]
    assert runner.n_candidates[1] == submitted


def test_ask_continues_when_there_is_no_terminal_to_ask_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _interrupt_round_after(tmp_path, 3)

    def no_terminal(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_terminal)
    runner = FakeRunner(energy_by_n_solute={})
    _make_search(tmp_path, runner, n_sites=5, n_solute_max=1).run()

    assert runner.n_candidates[1] == 2


def test_a_round_with_no_saved_results_is_not_worth_asking_about(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _interrupt_round_after(tmp_path, 0)
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("should not ask"))
    runner = FakeRunner(energy_by_n_solute={})
    _make_search(tmp_path, runner, n_sites=5, n_solute_max=1).run()

    assert runner.n_candidates[1] == 5


def test_resume_interrupted_round_must_be_true_false_or_ask():
    with pytest.raises(ValueError, match="resume_interrupted_round"):
        SearchSettings(max_calculations_per_round=10, resume_interrupted_round="maybe")


def test_resuming_shows_only_the_last_completed_diagram_and_saves_no_images(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    _make_search(tmp_path, runner, stop_after_n_positive_mu_star=99, n_solute_max=2).run()
    for png in tmp_path.glob("*_DPD_upto_n*.png"):
        png.unlink()

    resumed = _make_search(tmp_path, runner, stop_after_n_positive_mu_star=99, n_solute_max=3)
    resumed.resume_or_init()

    assert list(tmp_path.glob("*_DPD_upto_n*.png")) == []  # earlier runs already saved them
    assert resumed.dpd.plots == 1  # one diagram shown, with both completed phases in it
    assert resumed.dpd.phases == ["n=1", "n=2"]


def test_resuming_with_the_diagram_of_the_first_run_adds_no_duplicate_phases(tmp_path, monkeypatch):
    # A notebook that re-runs only the search cell hands the resumed search the diagram the first
    # run already filled; resuming must not register its phases a second time.
    import matplotlib
    matplotlib.use("Agg")
    from autodpd.dpd import DefectPhaseDiagram
    monkeypatch.chdir(tmp_path)
    dpd = DefectPhaseDiagram("Nb", mu_solute=[-2.0, 1.0], mu_host=0.0, mu_solute_bulk=0.0, temperatures=0)
    dpd.add_phase("clean defect", n_solute=0, n_total=10, e_alloy=0.0, e_pure=0.0, area=1.0)
    runner = FakeRunner(energy_by_n_solute={1: -1.0, 2: -3.0})
    first = _make_search(tmp_path, runner, stop_after_n_positive_mu_star=99, n_solute_max=2)
    first.dpd = dpd
    first.run()
    assert [p["label"] for p in dpd.phases] == ["clean defect", "n=1", "n=2"]

    resumed = _make_search(tmp_path, runner, stop_after_n_positive_mu_star=99, n_solute_max=3)
    resumed.dpd = dpd
    with pytest.warns(UserWarning, match="already exists"):
        resumed.resume_or_init()
    assert [p["label"] for p in dpd.phases] == ["clean defect", "n=1", "n=2"]


def test_a_resumed_beam_search_has_the_same_site_statistics_as_one_run_straight_through(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={1: -1.0, 2: -3.0})
    first = _make_search(tmp_path, runner, n_sites=6, stop_after_n_positive_mu_star=99, n_solute_max=2)
    first.run()

    resumed = _make_search(tmp_path, runner, n_sites=6, stop_after_n_positive_mu_star=99, n_solute_max=3)
    resumed.resume_or_init()
    assert resumed.strategy.state.site_visits == first.strategy.state.site_visits
    assert resumed.strategy.state.site_rank_sum == pytest.approx(first.strategy.state.site_rank_sum)


def test_resuming_a_search_that_already_reached_n_solute_max_says_there_is_nothing_to_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={})
    _make_search(tmp_path, runner, n_sites=5, stop_after_n_positive_mu_star=99, n_solute_max=2).run()

    messages = []
    again = _make_search(tmp_path, runner, n_sites=5, stop_after_n_positive_mu_star=99, n_solute_max=2)
    again.log = messages.append
    again.resume_or_init()
    again.run()
    assert runner.rounds_run == [1, 2]  # nothing new was submitted
    assert any("Nothing to run" in m and "Raise n_solute_max" in m for m in messages)


def test_a_second_kernel_cannot_resume_a_run_another_one_is_working_on(tmp_path, monkeypatch):
    import json

    from autodpd.odyssey.run_lock import RunLockedError

    monkeypatch.chdir(tmp_path)
    with open(tmp_path / "checkpoint.pkl.lock", "w") as f:
        json.dump({"host": "another-machine", "pid": 4242, "token": "x", "started": "earlier"}, f)
    runner = FakeRunner(energy_by_n_solute={})

    with pytest.raises(RunLockedError, match="already being worked on"):
        _make_search(tmp_path, runner, n_sites=3, n_solute_max=1).resume_or_init()
    with pytest.raises(RunLockedError):
        _make_search(tmp_path, runner, n_sites=3, n_solute_max=1).run()

    assert runner.rounds_run == [], "nothing was run"


def test_the_run_lock_is_held_during_the_search_and_released_after_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []

    class Watching(FakeRunner):
        def submit(self, candidates, n_solute):
            seen.append((tmp_path / "checkpoint.pkl.lock").exists())
            return super().submit(candidates, n_solute)

    _make_search(tmp_path, Watching(energy_by_n_solute={}), n_sites=3, n_solute_max=1).run()

    assert seen == [True]
    assert not (tmp_path / "checkpoint.pkl.lock").exists()


def test_the_lock_is_released_when_the_search_crashes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError):
        _make_search(tmp_path, FakeRunner(energy_by_n_solute={}, crash_after=1), n_sites=3, n_solute_max=1).run()
    assert not (tmp_path / "checkpoint.pkl.lock").exists()


def test_a_search_stops_if_another_kernel_takes_its_lock_over_mid_run(tmp_path, monkeypatch):
    import json

    from autodpd.odyssey.run_lock import RunLockedError

    monkeypatch.chdir(tmp_path)

    class TakenOver(FakeRunner):
        def submit(self, candidates, n_solute):
            with open(tmp_path / "checkpoint.pkl.lock", "w") as f:
                json.dump({"host": "another-machine", "pid": 4242, "token": "x", "started": "earlier"}, f)
            return super().submit(candidates, n_solute)

    search = _make_search(tmp_path, TakenOver(energy_by_n_solute={}), n_sites=3, n_solute_max=2)
    with pytest.raises(RunLockedError, match="taken over"):
        search.run()
    assert (tmp_path / "checkpoint.pkl.lock").exists(), "the other kernel's lock is left alone"


def test_a_runner_with_a_final_cleanup_gets_the_whole_results_table_at_the_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class CleaningRunner(FakeRunner):
        def final_cleanup(self, results):
            self.cleaned = results

    runner = CleaningRunner(energy_by_n_solute={}, default_energy=-1.0)
    df = _make_search(tmp_path, runner, n_sites=3, n_solute_max=2).run()
    assert len(runner.cleaned) == len(df) and set(runner.cleaned["n_solute"]) == {1, 2}


def test_resuming_with_other_sites_than_the_checkpoint_was_written_for_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=1).run()

    other = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=5, n_solute_max=2)
    other.sites = [f"x{i}" for i in range(5)]
    with pytest.raises(ValueError, match="written for other sites"):
        other.resume_or_init()
    other.lock.release()


def _run_to(tmp_path, n_solute_max, budget, runner=None, resume=False, log=None, **kwargs):
    runner = runner if runner is not None else FakeRunner(energy_by_n_solute={})
    search = _make_search(tmp_path, runner, n_sites=8, stop_after_n_positive_mu_star=99, n_solute_max=n_solute_max,
                          max_calculations_per_round=budget, **kwargs)
    if log is not None:
        search.log = log
    if resume:
        search.resume_or_init()
    return search.run(), runner


def test_a_lower_budget_on_resume_applies_to_the_next_round(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_to(tmp_path, n_solute_max=2, budget=1000)  # every round fits: all 28 pairs become parents

    messages = []
    df, runner = _run_to(tmp_path, n_solute_max=3, budget=12, resume=True, log=messages.append)

    # 12 // 6 = 2 parents instead of 28, each grown by the 6 other sites
    assert set(runner.n_candidates) == {3} and runner.n_candidates[3] <= 2 * 6
    # the first run ended with n_solute=2 and chose no parents then; the continued run chooses them now
    assert any("parents for n_solute=3 chosen from the results of n_solute=2, which ended the earlier run" in m
               and m.endswith(": 2") for m in messages)
    pairs = pd.read_pickle(tmp_path / "results.pkl.gz").query("n_solute == 2")
    assert pairs["selected_as"].notna().sum() == 2, "the results table records the new choice"


def test_unchanged_settings_on_resume_keep_the_stored_parents(tmp_path, monkeypatch):
    straight_dir, resumed_dir = tmp_path / "straight", tmp_path / "resumed"
    straight_dir.mkdir()
    resumed_dir.mkdir()
    monkeypatch.chdir(straight_dir)
    straight, _ = _run_to(straight_dir, n_solute_max=3, budget=12)
    monkeypatch.chdir(resumed_dir)
    _run_to(resumed_dir, n_solute_max=2, budget=12)
    messages = []
    resumed, _ = _run_to(resumed_dir, n_solute_max=3, budget=12, resume=True, log=messages.append)

    assert not any("chosen again" in m for m in messages)
    assert sorted(resumed["Site_indices"]) == sorted(straight["Site_indices"])
    assert list(resumed["selected_as"].fillna("-")) == list(straight["selected_as"].fillna("-"))


@pytest.mark.parametrize("n_done", [0, 5])
def test_a_round_interrupted_before_the_budget_changed(tmp_path, monkeypatch, n_done):
    monkeypatch.chdir(tmp_path)
    _run_to(tmp_path, n_solute_max=2, budget=1000)
    with pytest.raises(RuntimeError):  # round 3 is planned from all 28 pairs: 56 triples
        _run_to(tmp_path, n_solute_max=3, budget=1000, resume=True,
                runner=FakeRunner(energy_by_n_solute={}, crash_after=n_done))

    messages = []
    _, runner = _run_to(tmp_path, n_solute_max=3, budget=12, resume=True, log=messages.append,
                         resume_interrupted_round=True)
    if n_done:  # results calculated from the old parents: the round goes on with its frozen candidates
        assert runner.n_candidates[3] == 56 - n_done
        assert not any("chosen again" in m for m in messages)
    else:  # nothing calculated yet: planned again from the parents the new budget allows
        assert runner.n_candidates[3] <= 2 * 6
        assert any("discarding the frozen candidate list" in m for m in messages)


def test_a_fresh_start_renames_an_existing_results_file_instead_of_overwriting_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=2).run()
    earlier = pd.read_pickle(tmp_path / "results.pkl.gz")
    (tmp_path / "checkpoint.pkl").unlink()  # e.g. only the results file was copied

    messages = []
    again = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=1)
    again.log = messages.append
    again.resume_or_init()
    again.run()

    kept = list(tmp_path.glob("results.before_fresh_start_*.pkl.gz"))
    assert len(kept) == 1
    pd.testing.assert_frame_equal(pd.read_pickle(kept[0]), earlier)
    assert set(pd.read_pickle(tmp_path / "results.pkl.gz")["n_solute"]) == {1}
    assert any("starting a NEW search from n_solute=1" in m for m in messages)
    assert any(str(kept[0]) in m for m in messages)


def test_run_without_resume_or_init_does_not_overwrite_a_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=2).run()
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=1).run()

    assert len(list(tmp_path.glob("checkpoint.before_fresh_start_*.pkl"))) == 1
    assert len(list(tmp_path.glob("results.before_fresh_start_*.pkl.gz"))) == 1


def test_a_fresh_start_with_nothing_on_disk_renames_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = []
    search = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=1)
    search.log = messages.append
    search.run()
    assert not list(tmp_path.glob("*before_fresh_start*"))
    assert not any("NEW search" in m for m in messages)


@pytest.mark.parametrize("damage", ["missing", "a round missing"])
def test_a_checkpoint_without_its_results_is_refused(tmp_path, monkeypatch, damage):
    monkeypatch.chdir(tmp_path)
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=2).run()
    import shutil

    results, rounds = tmp_path / "results.pkl.gz", tmp_path / "results_rounds"
    if damage == "missing":
        results.unlink()
        shutil.rmtree(rounds)
    else:
        (rounds / "n_solute_2.pkl.gz").unlink()

    again = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=4, n_solute_max=3)
    with pytest.raises(ValueError, match="put the results file of this run back"):
        again.resume_or_init()


def test_the_momentum_log_line_names_a_few_picks_and_where_the_rest_are():
    from autodpd.odyssey.strategies.beam_search import BeamSearchSettings, select_beam

    ctx = _context_for_log(n_sites=12, budget=40)
    configs = [(a, b) for a in range(12) for b in range(a + 1, 12)][:40]
    df = pd.DataFrame({"Site_indices": configs, "Energy": [-0.01 * i for i in range(40)][::-1],
                       "parent_energy": [0.5 * i for i in range(40)]}).sort_values("Energy").reset_index(drop=True)
    selection = select_beam(BeamSearchSettings(improvement_fraction=0.5), ctx, df, n_solute=2)
    line = [m for m in selection.messages if "momentum picks" in m][0]
    assert "e.g." in line and "selected_as == 'momentum'" in line and len(line) < 200


def _context_for_log(n_sites, budget):
    from autodpd.odyssey.strategies import SearchContext

    return SearchContext(sites=[f"s{i}" for i in range(n_sites)], site_permutations=[tuple(range(n_sites))],
                         canonicalize=lambda c: c, max_calculations_per_round=budget)


@pytest.mark.parametrize("budget, fraction", [(50, 0.1), (37, 0.2), (22, 0.5), (60, 0.0)])
def test_no_round_exceeds_max_calculations_per_round(tmp_path, monkeypatch, budget, fraction):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    _make_search(tmp_path, runner, n_sites=12, stop_after_n_positive_mu_star=99, n_solute_max=5,
                 max_calculations_per_round=budget, exploration_fraction=fraction).run()
    assert max(runner.n_candidates.values()) <= budget, runner.n_candidates


def test_a_budget_too_small_for_one_parent_is_refused_before_anything_runs(tmp_path):
    # 8 sites: filtering starts at n_solute=2, where one seed has 7 children; with exploration_fraction=0.5
    # only half of the budget goes to them, so it has to be at least 14
    runner = FakeRunner(energy_by_n_solute={})
    with pytest.raises(ValueError, match="max_calculations_per_round=13 is too small.*>= 14"):
        _make_search(tmp_path, runner, n_sites=8, max_calculations_per_round=13, exploration_fraction=0.5)
    assert runner.rounds_run == []
    _make_search(tmp_path, runner, n_sites=8, max_calculations_per_round=14, exploration_fraction=0.5)


def test_the_selection_log_shows_how_the_budget_is_split():
    from autodpd.odyssey.strategies.beam_search import BeamSearchSettings, select_beam

    ctx = _context_for_log(n_sites=12, budget=100)
    configs = [(a, b) for a in range(12) for b in range(a + 1, 12)][:40]
    df = pd.DataFrame({"Site_indices": configs, "Energy": [-0.01 * i for i in range(40)],
                       "parent_energy": float("nan")}).sort_values("Energy").reset_index(drop=True)
    line = select_beam(BeamSearchSettings(exploration_fraction=0.1), ctx, df, n_solute=2).messages[0]
    # 90 of the 100 go to the beam
    assert "+ 0 by improvement trend" in line  # no parents recorded: no momentum
    assert "distinct children fit in 90 of max_calculations_per_round=100, the rest is for exploration" in line


@pytest.mark.parametrize("fraction, improvement", [(0.1, 0.2), (0.0, 0.0), (0.3, 0.5)])
def test_the_beam_keeps_the_most_parents_whose_distinct_children_fit(fraction, improvement):
    import numpy as np

    from autodpd.odyssey.sites import canonicalize
    from symmetry_helpers import permutations_from_mirror_map
    from autodpd.odyssey.strategies import SearchContext
    from autodpd.odyssey.strategies.beam_search import BeamSearchSettings, beam_budget, distinct_children, select_beam
    from autodpd.odyssey.candidates import select_survivors
    from itertools import combinations

    mirror = permutations_from_mirror_map({i: 11 - i for i in range(12)})
    ctx = SearchContext(sites=[f"s{i}" for i in range(12)], site_permutations=mirror,
                        canonicalize=lambda c: canonicalize(c, mirror), max_calculations_per_round=60)
    pairs = sorted({canonicalize(frozenset(c), mirror) for c in combinations(range(12), 2)}, key=sorted)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"Site_indices": [tuple(sorted(c)) for c in pairs], "Energy": rng.normal(size=len(pairs)),
                       "parent_energy": rng.normal(size=len(pairs))}).sort_values("Energy").reset_index(drop=True)
    settings = BeamSearchSettings(exploration_fraction=fraction, improvement_fraction=improvement)
    budget = beam_budget(settings, 60)

    kept = select_beam(settings, ctx, df, n_solute=2).kept
    parent_energy_of = {frozenset(t): e for t, e in zip(df["Site_indices"], df["parent_energy"])}

    def children_of(keep_n):
        selected = select_survivors(df, keep_n, parent_energy_of, improvement)[0]
        return distinct_children([frozenset(t) for t in selected["Site_indices"]], 12, ctx.canonicalize)

    assert len(children_of(len(kept))) <= budget, "never more than the beam's share"
    assert len(children_of(len(kept) + 1)) > budget, "one more parent would not fit"
    assert len(kept) > budget // 10, "more parents than the old estimate (budget // free sites)"


def test_the_last_round_chooses_no_parents_and_says_so(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = []
    search = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=8, stop_after_n_positive_mu_star=99,
                          n_solute_max=2, max_calculations_per_round=12)
    search.log = messages.append
    df = search.run()

    assert df[df["n_solute"] == 2]["selected_as"].isna().all()
    assert any("the search ends with this round, so no parents are chosen for n_solute=3" in m for m in messages)
    assert not any("as parents for n_solute=3" in m for m in messages)


def test_a_round_stopped_by_mu_star_chooses_no_parents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = []
    # energies far above the clean defect: mu* is positive from the first round, so the search stops after it
    search = _make_search(tmp_path, FakeRunner(energy_by_n_solute={}, default_energy=50.0), n_sites=8,
                          stop_after_n_positive_mu_star=1)
    search.log = messages.append
    df = search.run()

    assert set(df["n_solute"]) == {1} and df["selected_as"].isna().all()
    assert any("no parents are chosen for n_solute=2" in m for m in messages)


@pytest.mark.parametrize("strategy", ["beam", "genetic"])
def test_continuing_a_finished_run_gives_the_same_search_as_one_run_straight_through(tmp_path, monkeypatch,
                                                                                    strategy):
    from autodpd.odyssey.strategies import Genetic

    def make(folder, n_solute_max):
        chosen = (Genetic(population_size=10, n_generations=3, n_survivors=4, seed=1) if strategy == "genetic"
                  else BeamSearch(exploration_fraction=0.1, improvement_fraction=0.2))
        return _make_search(folder, FakeRunner(energy_by_n_solute={}, default_energy=-1.0), n_sites=10,
                            stop_after_n_positive_mu_star=99, n_solute_max=n_solute_max,
                            max_calculations_per_round=40, strategy=chosen)

    straight_dir, continued_dir = tmp_path / "straight", tmp_path / "continued"
    straight_dir.mkdir()
    continued_dir.mkdir()
    monkeypatch.chdir(straight_dir)
    straight = make(straight_dir, 4).run()
    monkeypatch.chdir(continued_dir)
    make(continued_dir, 2).run()  # ends after n_solute=2: no parents chosen
    messages = []
    continued = make(continued_dir, 4)
    continued.log = messages.append
    continued.resume_or_init()
    continued = continued.run()

    for n_solute in (1, 2, 3, 4):
        assert (sorted(continued[continued["n_solute"] == n_solute]["Site_indices"])
                == sorted(straight[straight["n_solute"] == n_solute]["Site_indices"])), n_solute
    assert any("chosen from the results of n_solute=2, which ended the earlier run" in m for m in messages)


class FakeDft:
    out_path = "dft.pkl"

    def __init__(self):
        self.calls = []

    def step(self):
        self.calls.append("step")

    def add_round(self, round_df, n_solute):
        self.calls.append(("add_round", n_solute, len(round_df)))

    def wait(self, poll_interval):
        self.calls.append("wait")


def test_every_round_hands_its_results_to_dft_and_never_waits_for_it_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dft = FakeDft()
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=3, n_solute_max=2, dft=dft).run()

    assert [c for c in dft.calls if c != "step"] == [("add_round", 1, 3), ("add_round", 2, 3)]
    assert dft.calls[0] == "step", "DFT jobs from before a restart are picked up straight away"
    assert dft.calls[-1] == "step" and "wait" not in dft.calls
    after_first = dft.calls.index(("add_round", 1, 3)) + 1
    assert dft.calls[after_first] == "step", "the new picks are submitted at once"


def test_dft_wait_at_end_waits_for_the_dft_jobs_after_the_last_round(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dft = FakeDft()
    _make_search(tmp_path, FakeRunner(energy_by_n_solute={}), n_sites=3, n_solute_max=1, dft=dft,
                 dft_wait_at_end=True).run()
    assert dft.calls[-1] == "wait"


# -- which search a checkpoint belongs to, and runs started again ------------------------------------

def _identity(solute="Nb"):
    from ase.build import bulk

    from autodpd.odyssey.search_identity import search_identity

    return search_identity(solute, bulk("Ni", cubic=True), object())


def _search_for(tmp_path, runner, solute="Nb", **kwargs):
    search = _make_search(tmp_path, runner, **kwargs)
    search.identity = None if solute is None else _identity(solute)
    search.messages = []
    search.log = search.messages.append
    return search


def test_a_checkpoint_of_another_solute_is_refused_and_left_as_it_is(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _search_for(tmp_path, FakeRunner({}), n_solute_max=1).run()
    before = (tmp_path / "checkpoint.pkl").read_bytes()
    other = _search_for(tmp_path, FakeRunner({}), solute="Mo", n_solute_max=2)
    with pytest.raises(ValueError, match=r"the solute \(Nb, now Mo\)"):
        other.resume_or_init()
    other.lock.release()
    assert (tmp_path / "checkpoint.pkl").read_bytes() == before
    same = _search_for(tmp_path, FakeRunner({}), n_solute_max=2)
    same.resume_or_init()
    assert set(same.run()["n_solute"]) == {1, 2}


def test_a_checkpoint_without_an_identity_is_resumed_with_a_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _search_for(tmp_path, FakeRunner({}), solute=None, n_solute_max=1).run()  # as an older version wrote it
    search = _search_for(tmp_path, FakeRunner({}), n_solute_max=2)
    search.resume_or_init()
    search.run()
    assert search.runner.rounds_run == [2]
    assert any("older version" in m for m in search.messages)


@pytest.mark.parametrize("solute, n_submitted", [("Nb", 3), ("Mo", 5)])
def test_an_interrupted_first_round_is_continued_only_by_the_same_search(tmp_path, monkeypatch, solute, n_submitted):
    monkeypatch.chdir(tmp_path)  # there is no checkpoint yet that could refuse it
    with pytest.raises(RuntimeError, match="the kernel died"):
        _search_for(tmp_path, FakeRunner({}, crash_after=2), n_solute_max=1).run()
    runner = FakeRunner({})
    search = _search_for(tmp_path, runner, solute=solute, n_solute_max=1, resume_interrupted_round=True)
    search.resume_or_init()
    search.run()
    assert runner.n_candidates == {1: n_submitted}


def test_running_a_search_again_that_mu_star_stopped_calculates_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = _search_for(tmp_path, FakeRunner({}, default_energy=1.0), stop_after_n_positive_mu_star=2)
    first.run()
    assert first.runner.rounds_run == [1, 2]
    again = _search_for(tmp_path, FakeRunner({}, default_energy=1.0), stop_after_n_positive_mu_star=2)
    again.resume_or_init()
    results = again.run()
    assert again.runner.rounds_run == [] and set(results["n_solute"]) == {1, 2}
    assert any("Nothing to run: mu* was positive" in m for m in again.messages)


@pytest.mark.parametrize("change, rounds", [(dict(n_solute_max=3), [3]), (dict(stop_after_n_positive_mu_star=4), [3, 4])])
def test_a_search_that_mu_star_stopped_can_be_continued(tmp_path, monkeypatch, change, rounds):
    monkeypatch.chdir(tmp_path)
    settings = dict(stop_after_n_positive_mu_star=2)
    _search_for(tmp_path, FakeRunner({}, default_energy=1.0), **settings).run()
    again = _search_for(tmp_path, FakeRunner({}, default_energy=1.0), **{**settings, **change})
    again.resume_or_init()
    again.run()
    assert again.runner.rounds_run == rounds


def test_mu_star_follows_the_reference_energies_of_the_run_that_resumes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _search_for(tmp_path, FakeRunner({1: -2.0, 2: -6.0}), n_solute_max=2).run()
    search = _search_for(tmp_path, FakeRunner({3: -6.0}), n_solute_max=3)
    search.mu_solute_bulk = -5.0
    search.resume_or_init()
    assert search.mu_history == pytest.approx({1: 3.0, 2: 2.0})  # E / n + 5
    assert any("mu* of n_solute=1, 2 differs" in m for m in search.messages)
    search.run()
    assert search.mu_history == pytest.approx({1: 3.0, 2: 2.0, 3: 3.0})


def test_the_diagrams_are_named_after_the_results_file_and_kept_on_a_fresh_start(tmp_path, monkeypatch):
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")  # not written to the current folder
    _search_for(tmp_path, FakeRunner({}), n_solute_max=2).run()
    images = {p.name for p in tmp_path.glob("*.png")}
    assert images == {"results_DPD_upto_n1.png", "results_DPD_upto_n2.png"}
    assert list((tmp_path / "elsewhere").iterdir()) == []
    (tmp_path / "checkpoint.pkl").unlink()
    _search_for(tmp_path, FakeRunner({}), n_solute_max=1).run()
    after = {p.name for p in tmp_path.glob("*.png")}
    assert "results_DPD_upto_n1.png" in after and "results_DPD_upto_n2.png" not in after
    assert len([n for n in after if "before_fresh_start" in n]) == 2
