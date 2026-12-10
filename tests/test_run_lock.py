import json
import os
import subprocess
import sys
import time

import pytest

from autodpd.odyssey.run_lock import RunLock, RunLockedError


def _foreign_lock(path, host="some-other-machine", pid=12345, age=0.0):
    """A lock file left by another process, last touched `age` seconds ago."""
    with open(path, "w") as f:
        json.dump({"host": host, "pid": pid, "token": "someone-else", "started": "2026-11-06 08:00:00"}, f)
    old = time.time() - age
    os.utime(path, (old, old))


def test_the_lock_file_exists_while_held_and_is_removed_on_release(tmp_path):
    lock = RunLock(str(tmp_path / "run.lock"))
    with lock:
        assert (tmp_path / "run.lock").exists()
    assert not (tmp_path / "run.lock").exists()


def test_a_second_process_is_refused_with_a_message_saying_who_holds_it(tmp_path):
    path = str(tmp_path / "run.lock")
    _foreign_lock(path)
    with pytest.raises(RunLockedError) as error:
        RunLock(path, what="the beam search with checkpoint X").acquire()
    message = str(error.value)
    assert "some-other-machine" in message and "12345" in message and "the beam search with checkpoint X" in message
    assert path in message, "says which file to delete if the lock is wrong"


def test_a_lock_that_stopped_being_touched_is_taken_over(tmp_path):
    path = str(tmp_path / "run.lock")
    _foreign_lock(path, age=1000)
    lock = RunLock(path, stale_after=300)
    lock.acquire()
    assert lock.held
    lock.release()


def test_a_freshly_touched_lock_from_another_machine_is_respected(tmp_path):
    path = str(tmp_path / "run.lock")
    _foreign_lock(path, age=10)
    with pytest.raises(RunLockedError):
        RunLock(path, stale_after=300).acquire()


@pytest.mark.skipif(sys.platform == "win32", reason="a dead process can only be recognised on POSIX")
def test_a_lock_of_a_dead_process_on_this_machine_is_taken_over_at_once(tmp_path):
    import socket

    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    path = str(tmp_path / "run.lock")
    _foreign_lock(path, host=socket.gethostname(), pid=gone.pid, age=1)
    lock = RunLock(path, stale_after=300)
    lock.acquire()
    assert lock.held
    lock.release()


def test_this_processs_own_earlier_lock_never_locks_it_out(tmp_path):
    path = str(tmp_path / "run.lock")
    first = RunLock(path)
    first.acquire()                      # e.g. the previous cell's object, never released
    second = RunLock(path)
    second.acquire()                     # the re-run cell
    assert second.held
    second.release()


def test_releasing_does_not_remove_a_lock_someone_else_has_taken_over(tmp_path):
    path = str(tmp_path / "run.lock")
    lock = RunLock(path)
    lock.acquire()
    _foreign_lock(path)
    lock.release()
    assert os.path.exists(path)


def test_acquiring_twice_in_a_row_is_harmless(tmp_path):
    lock = RunLock(str(tmp_path / "run.lock"))
    lock.acquire()
    lock.acquire()
    lock.release()
    assert not (tmp_path / "run.lock").exists()


def test_the_owner_keeps_touching_the_file(tmp_path):
    path = tmp_path / "run.lock"
    with RunLock(str(path), heartbeat=0.05):
        old = time.time() - 1000
        os.utime(path, (old, old))
        time.sleep(0.4)
        assert time.time() - os.path.getmtime(path) < 100


def test_ensure_held_raises_once_another_process_took_the_lock_over(tmp_path):
    path = str(tmp_path / "run.lock")
    lock = RunLock(path)
    lock.acquire()
    lock.ensure_held()
    _foreign_lock(path)
    with pytest.raises(RunLockedError, match="taken over"):
        lock.ensure_held()
    lock.release()
