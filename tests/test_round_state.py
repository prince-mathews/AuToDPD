import os
import pickle

import pytest

from autodpd.odyssey.checkpoint import write_atomically
from autodpd.odyssey.progress import round_progress
from autodpd.odyssey.round_state import RoundState


def _row(sites, energy, n_solute=2):
    return {"Energy": energy, "Site_indices": sites, "n_solute": n_solute}


def test_rows_are_saved_one_at_a_time_and_read_back(tmp_path):
    state = RoundState(str(tmp_path / "ck.pkl"))
    state.append(_row((0, 1), -1.0))
    state.append(_row((0, 2), -2.0))
    assert [r["Energy"] for r in state.load_rows(2)] == [-1.0, -2.0]


def test_a_record_cut_short_by_a_crash_is_dropped_and_the_file_repaired(tmp_path):
    state = RoundState(str(tmp_path / "ck.pkl"))
    state.append(_row((0, 1), -1.0))
    with open(state.results_path, "ab") as f:
        f.write(pickle.dumps(_row((0, 2), -2.0))[:-5])  # the process died mid-write

    assert [r["Site_indices"] for r in state.load_rows(2, repair=False)] == [(0, 1)]
    size_before = os.path.getsize(state.results_path)
    assert [r["Site_indices"] for r in state.load_rows(2)] == [(0, 1)]
    assert os.path.getsize(state.results_path) < size_before, "the torn tail was cut off"

    state.append(_row((0, 3), -3.0))  # later appends stay readable
    assert [r["Site_indices"] for r in state.load_rows(2)] == [(0, 1), (0, 3)]


def test_rows_of_another_round_are_not_taken_over(tmp_path):
    state = RoundState(str(tmp_path / "ck.pkl"))
    state.append(_row((0,), -1.0, n_solute=1))
    assert state.load_rows(2) == []


def test_starting_a_round_drops_results_left_by_another_one(tmp_path):
    state = RoundState(str(tmp_path / "ck.pkl"))
    state.append(_row((0, 1), -1.0))
    state.start(3, {"candidates": [(0, 1, 2)]})
    assert not os.path.exists(state.results_path)
    assert state.load_plan(3)["candidates"] == [(0, 1, 2)]
    assert state.load_plan(2) is None, "a plan only counts for the round it was made for"


def test_an_unreadable_plan_counts_as_no_plan(tmp_path):
    state = RoundState(str(tmp_path / "ck.pkl"))
    with open(state.plan_path, "wb") as f:
        f.write(b"not a pickle")
    assert state.load_plan(2) is None


def test_an_interrupted_save_leaves_the_previous_file_untouched(tmp_path):
    path = str(tmp_path / "data.pkl")

    def write_old(temporary_path):
        with open(temporary_path, "w") as f:
            f.write("old")

    def fails_halfway(temporary_path):
        with open(temporary_path, "w") as f:
            f.write("new, but cut sh")
        raise OSError("disk full")

    write_atomically(path, write_old)
    with pytest.raises(OSError):
        write_atomically(path, fails_halfway)
    with open(path) as f:
        assert f.read() == "old"
    assert os.listdir(tmp_path) == ["data.pkl"], "no temporary file left behind"


def test_round_progress_reports_how_far_the_round_has_got(tmp_path, capsys):
    checkpoint = str(tmp_path / "ck.pkl")
    state = RoundState(checkpoint)
    state.start(2, {"candidates": [(0, 1), (0, 2), (1, 2), (1, 3)]})
    state.append(_row((0, 1), -1.0))
    state.append(_row((0, 2), -2.5))

    progress = round_progress(checkpoint)

    assert (progress["n_solute"], progress["n_candidates"], progress["n_done"]) == (2, 4, 2)
    assert progress["fraction_done"] == 0.5 and progress["best_energy"] == -2.5
    out = capsys.readouterr().out
    assert "n_solute=2: 2 of 4 candidates" in out and "-2.5000 eV" in out


def test_round_progress_without_a_round_in_progress(tmp_path, capsys):
    assert round_progress(str(tmp_path / "ck.pkl")) is None
    assert "has not started" in capsys.readouterr().out
