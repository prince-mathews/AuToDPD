"""DftVerifier against a fake runner whose futures the test completes by hand."""

import types
from concurrent.futures import Future

import pandas as pd
import pytest

from autodpd.odyssey.dft_stage import DftVerifier
from autodpd.odyssey.settings import DftSettings


class FakeRunner:
    def __init__(self, max_in_flight=None, folder=None):
        self.submissions = []   # (n_solute, site tuple) in the order submitted
        self.attempts = []      # the attempt number of each submission
        self.futures = {}       # same key -> the latest Future
        self.executor = None
        self.max_in_flight = max_in_flight
        self.namer = types.SimpleNamespace(name_for=lambda c, n: (f"n{n}_{'_'.join(map(str, sorted(c)))}", None))
        names = lambda: {f"n{n}_{'_'.join(map(str, t))}" for n, t in self.futures}
        self.project = types.SimpleNamespace(
            load=lambda name: types.SimpleNamespace(working_directory=folder),
            get_job_id=lambda name: 1 if name in names() else None)

    def _throttled(self):
        return self.max_in_flight is not None

    def _max_in_flight(self):
        return self.max_in_flight

    def submit_attempt(self, candidate, n_solute, attempt):
        key = (n_solute, tuple(sorted(candidate)))
        future = Future()
        self.submissions.append(key)
        self.attempts.append(attempt)
        self.futures[key] = future
        return types.SimpleNamespace(future=future)

    def attempt_outcome(self, job):
        error = job.future.exception()
        if error is not None:
            raise error
        status, parsed, _ = job.future.result()
        return status, parsed

    def _log_worker_traceback(self, error):
        pass

    def final_job_name(self, base_name):
        return base_name

    def load_result_here(self, candidate, base_name):
        return {"energy": -99.0, "initial_structure": "in", "final_structure": "out"}

    def result_row(self, candidate, n_solute, info, sites, base_name=None):
        t = tuple(sorted(candidate))
        return {"Energy": info["energy"], "Site_indices": t, "n_solute": n_solute, "Job_name": base_name,
                "Site_labels": "_".join(sites[i] for i in t)}

    # helpers for the tests
    def finish(self, key, energy, parsed=True):
        info = {"energy": energy, "initial_structure": "in", "final_structure": "out"} if parsed else None
        self.futures[key].set_result(("finished", info, None))


def _round_df(energies):
    return pd.DataFrame({"Site_indices": [(i,) for i in range(len(energies))], "Energy": energies})


def _verifier(tmp_path, runner=None, **settings):
    runner = runner or FakeRunner()
    settings = {"n_lowest": 2, "n_spread": 1, **settings}
    messages = []
    verifier = DftVerifier(runner, DftSettings(**settings), [f"s{i}" for i in range(10)],
                           str(tmp_path / "dft_state.pkl"), str(tmp_path / "dft.pkl"), log=messages.append)
    verifier.messages = messages
    return verifier, runner


def test_a_round_is_picked_once_and_remembers_the_mlip_energy_and_rank(tmp_path):
    verifier, _ = _verifier(tmp_path)
    df = _round_df([-1.0, -5.0, -3.0, -4.0, -2.0])

    verifier.add_round(df, 2)
    verifier.add_round(df, 2)   # re-running the cell must not pick again

    assert verifier.state["selected"][2] == [(1,), (3,), (4,)]   # two lowest, then one from the rest
    assert verifier.state["mlip"][(2, (1,))] == {"mlip_energy": -5.0, "mlip_rank": 1, "pick": "lowest"}
    assert verifier.state["mlip"][(2, (4,))]["pick"] == "spread"


def test_step_submits_every_pick_and_leaves_running_jobs_alone(tmp_path):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0, -2.0, -1.0]), 1)

    first = verifier.step()
    second = verifier.step()

    assert len(runner.submissions) == 3, "nothing was submitted a second time"
    assert first["running"] == second["running"] == 3


def test_a_finished_job_is_recorded_once_and_never_resubmitted(tmp_path):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0, -2.0, -1.0]), 1)
    verifier.step()
    runner.finish((1, (0,)), -7.5)

    counts = verifier.step()
    verifier.step()

    assert counts["finished"] == 1 and runner.submissions.count((1, (0,))) == 1
    row = verifier.results.iloc[0]
    assert row["Energy"] == -7.5 and row["mlip_rank"] == 1 and row["pick"] == "lowest"
    assert pd.read_pickle(verifier.out_path).iloc[0]["Energy"] == -7.5, "saved to disk"


def test_a_finished_job_whose_result_did_not_travel_back_is_read_by_the_verifier(tmp_path):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0]), 1)
    verifier.step()
    runner.finish((1, (0,)), 0.0, parsed=False)
    verifier.step()
    assert verifier.results.iloc[0]["Energy"] == -99.0


@pytest.mark.parametrize("how", ["error", "aborted", "not_converged"])
def test_a_killed_aborted_or_unconverged_job_is_submitted_again(tmp_path, how):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0]), 1)
    verifier.step()
    future = runner.futures[(1, (0,))]
    if how == "error":
        future.set_exception(RuntimeError("terminated without producing output"))
    else:
        future.set_result((how, None, None))

    verifier.step()

    assert runner.submissions.count((1, (0,))) == 2
    assert verifier.state["attempts"][(1, (0,))] == 1


def test_every_restart_is_a_new_attempt_number_so_it_is_really_run_again(tmp_path):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0]), 1)
    for _ in range(3):
        verifier.step()
        runner.futures[(1, (0,))].set_result(("aborted", None, None))
    verifier.step()
    assert runner.attempts == [0, 1, 2, 3]


def test_the_same_attempt_number_is_used_again_after_a_kernel_restart(tmp_path):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0]), 1)
    verifier.step()
    runner.futures[(1, (0,))].set_result(("aborted", None, None))
    verifier.step()           # attempt 1 is now running

    reborn, runner2 = _verifier(tmp_path)
    reborn.step()
    assert runner2.attempts == [1], "re-attaches to the job already running as attempt 1"


def test_the_default_allows_a_hundred_restarts(tmp_path):
    assert DftSettings().max_restarts == 100


def test_after_max_restarts_the_job_waits_for_a_decision_instead_of_being_given_up_on(tmp_path):
    verifier, runner = _verifier(tmp_path, max_restarts=2)
    verifier.add_round(_round_df([-3.0]), 1)
    for _ in range(3):
        verifier.step()
        runner.futures[(1, (0,))].set_result(("aborted", None, None))
    verifier.step()
    verifier.step()

    assert runner.submissions.count((1, (0,))) == 3, "the first try and two restarts, then no more"
    counts = verifier.counts()
    assert counts["needs_input"] == 1 and counts["failed"] == 0 and verifier.is_complete()
    pending = verifier.pending()
    assert list(pending["sites"]) == [(0,)] and "restarts" in pending.iloc[0]["reason"]
    assert any("needs your decision" in m for m in verifier.messages)


def test_a_failed_status_waits_for_a_decision_and_is_not_retried(tmp_path):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0]), 1)
    verifier.step()
    runner.futures[(1, (0,))].set_result(("failed", None, None))
    verifier.step()
    verifier.step()
    assert runner.submissions.count((1, (0,))) == 1 and verifier.counts()["needs_input"] == 1


def _stuck_verifier(tmp_path, **settings):
    folder = tmp_path / "job_folder"
    folder.mkdir()
    verifier, runner = _verifier(tmp_path, runner=FakeRunner(folder=str(folder)), **settings)
    verifier.add_round(_round_df([-3.0]), 1)
    verifier.step()
    runner.futures[(1, (0,))].set_result(("failed", None, None))
    verifier.step()
    return verifier, runner, folder


@pytest.mark.parametrize("action", ["retry", "start_over"])
def test_answering_retry_or_start_over_passes_the_decision_on_and_submits_a_new_attempt(tmp_path, action):
    verifier, runner, folder = _stuck_verifier(tmp_path)

    verifier.answer(1, (0,), action)
    verifier.step()

    assert (folder / "autodpd_user_action").read_text() == action
    assert runner.submissions.count((1, (0,))) == 2 and runner.attempts == [0, 1]
    assert verifier.pending().empty


def test_the_restart_limit_counts_again_from_the_answer(tmp_path):
    verifier, runner, _ = _stuck_verifier(tmp_path, max_restarts=1)
    verifier.answer(1, (0,), "retry")
    verifier.step()                                    # attempt 1
    runner.futures[(1, (0,))].set_result(("aborted", None, None))
    verifier.step()                                    # restart 1 of 1: attempt 2
    runner.futures[(1, (0,))].set_result(("aborted", None, None))
    verifier.step()
    assert runner.attempts == [0, 1, 2] and verifier.counts()["needs_input"] == 1


def test_giving_up_records_the_configuration_as_failed(tmp_path):
    verifier, runner, folder = _stuck_verifier(tmp_path)
    verifier.answer(1, (0,), "give_up")
    verifier.step()
    assert verifier.counts()["failed"] == 1 and verifier.pending().empty
    assert runner.submissions.count((1, (0,))) == 1
    assert not (folder / "autodpd_user_action").exists()


def test_a_decision_is_kept_with_the_result(tmp_path):
    verifier, runner, _ = _stuck_verifier(tmp_path)
    verifier.answer(1, (0,), "start_over")
    verifier.step()
    runner.finish((1, (0,)), -7.0)
    verifier.step()
    assert verifier.results.iloc[0]["user_actions"] == ["start_over"]


def test_answering_something_that_is_not_waiting_or_with_an_unknown_action_is_an_error(tmp_path):
    verifier, _, _ = _stuck_verifier(tmp_path)
    with pytest.raises(ValueError, match="not waiting"):
        verifier.answer(1, (9,), "retry")
    with pytest.raises(ValueError, match="action"):
        verifier.answer(1, (0,), "improvise")


def test_the_decision_survives_a_kernel_restart(tmp_path):
    verifier, runner, folder = _stuck_verifier(tmp_path)
    reborn, runner2 = _verifier(tmp_path, runner=FakeRunner(folder=str(folder)))
    assert reborn.counts()["needs_input"] == 1
    reborn.step()
    assert runner2.submissions == [], "still waiting for the decision"


def test_no_more_jobs_are_in_flight_than_the_runner_allows(tmp_path):
    verifier, runner = _verifier(tmp_path, runner=FakeRunner(max_in_flight=2), n_lowest=4, n_spread=0)
    verifier.add_round(_round_df([-4.0, -3.0, -2.0, -1.0]), 1)

    verifier.step()
    assert len(runner.submissions) == 2
    runner.finish(runner.submissions[0], -9.0)
    verifier.step()
    assert len(runner.submissions) == 3, "one finished, so one more could start"


def test_a_new_verifier_after_a_crash_carries_on_without_repeating_anything(tmp_path):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0, -2.0, -1.0]), 1)
    verifier.step()
    runner.finish((1, (0,)), -7.0)
    verifier.step()   # records it

    reborn, runner2 = _verifier(tmp_path)   # the kernel died: same files, new objects
    reborn.add_round(_round_df([-3.0, -2.0, -1.0]), 1)   # re-running the cell
    reborn.step()

    assert reborn.results.iloc[0]["Energy"] == -7.0
    assert (1, (0,)) not in runner2.submissions, "already finished"
    assert sorted(runner2.submissions) == [(1, (1,)), (1, (2,))], "the others are submitted again (re-attached by executorlib)"


def test_wait_steps_until_everything_has_finished_or_failed(tmp_path, monkeypatch):
    verifier, runner = _verifier(tmp_path, n_lowest=2, n_spread=0)
    verifier.add_round(_round_df([-3.0, -2.0]), 1)

    def finish_one_per_pause(seconds):
        key = next(k for k, f in runner.futures.items() if not f.done())
        runner.finish(key, -1.0)

    monkeypatch.setattr("autodpd.odyssey.dft_stage.time.sleep", finish_one_per_pause)
    results = verifier.wait(poll_interval=0)
    assert len(results) == 2


def test_the_report_says_where_the_dft_minimum_came_from(tmp_path):
    verifier, runner = _verifier(tmp_path, n_lowest=1, n_spread=1)
    verifier.add_round(_round_df([-3.0, -2.0, -1.0]), 1)   # picks (0,) lowest and (2,) spread
    verifier.step()
    runner.finish((1, (0,)), -10.0)
    runner.finish((1, (2,)), -12.0)   # DFT says the MLIP's worst pick is actually the best
    verifier.step()

    report = verifier.report()

    row = report.iloc[0]
    assert row["dft_best_sites"] == (2,) and row["pick"] == "spread" and row["mlip_rank"] == 3
    assert row["n_finished"] == 2 and row["n_picked"] == 2


def test_closing_stops_watching_without_waiting_for_the_jobs(tmp_path):
    verifier, runner = _verifier(tmp_path)
    calls = []
    runner.executor = types.SimpleNamespace(shutdown=lambda wait, cancel_futures: calls.append((wait, cancel_futures)))
    released = []
    runner.cache_lock = types.SimpleNamespace(release=lambda: released.append(True))
    verifier.close()
    assert calls == [(False, False)], "detached: the Slurm jobs are neither waited for nor cancelled"
    assert released == [True], "another kernel may take the DFT jobs over"
    assert runner.executor is None


def test_negative_settings_are_rejected():
    with pytest.raises(ValueError):
        DftSettings(n_lowest=-1)
    with pytest.raises(ValueError):
        DftSettings(energy_window=-0.1)


def test_after_closing_the_running_attempts_are_reattached_not_counted_as_failed(tmp_path):
    verifier, runner = _verifier(tmp_path)
    verifier.add_round(_round_df([-3.0]), 1)
    verifier.step()
    runner.executor = types.SimpleNamespace(shutdown=lambda wait, cancel_futures: None)
    runner.futures[(1, (0,))].cancel()  # what executorlib does to a detached Future

    verifier.close()
    verifier.step()  # entered again

    assert runner.attempts == [0, 0], "the same attempt again, which executorlib re-attaches to"
    assert verifier.state["attempts"].get((1, (0,)), 0) == 0


def test_with_a_stage_before_vasp_the_decision_goes_to_the_vasp_jobs_folder(tmp_path):
    """With a relaxation before VASP, the VASP jobs are `<name>_s2`, `<name>_s2_r1`, ...: those are where a
    decision is passed on, not the jobs of the stage before."""
    folder = tmp_path / "vasp_folder"
    folder.mkdir()
    runner = FakeRunner()
    runner.final_job_name = lambda base_name: f"{base_name}_s2"
    vasp_jobs = lambda: {f"n{n}_{'_'.join(map(str, t))}_s2" for n, t in runner.futures}
    runner.project = types.SimpleNamespace(
        load=lambda name: types.SimpleNamespace(working_directory=str(folder) if name.endswith("_s2") else None),
        get_job_id=lambda name: 1 if name in vasp_jobs() else None)
    verifier, _ = _verifier(tmp_path, runner=runner)
    verifier.add_round(_round_df([-3.0]), 1)
    verifier.step()
    runner.futures[(1, (0,))].set_result(("failed", None, None))
    verifier.step()

    verifier.answer(1, (0,), "start_over")

    assert (folder / "autodpd_user_action").read_text() == "start_over"
