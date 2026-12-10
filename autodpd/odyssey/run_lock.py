"""A lock so that only one kernel at a time works on the files of a run.

Two searches resuming from the same checkpoint compute the same candidates twice, and the second
one deleting the executorlib cache while the first is still using it makes the first one's jobs fail.
`RunLock` is a small file next to the files it protects. Whoever creates it owns the run; a second
process that finds it gets a `RunLockedError` saying who holds it, instead of starting.

The owner touches the file every `heartbeat` seconds, so a lock left behind by a kernel that died is
recognised: on the same machine because its process no longer exists, anywhere (the files are
usually on a shared filesystem) because the file stopped being touched for `stale_after` seconds.
A lock held by this very process is taken over silently: re-running a notebook cell must not lock
you out of your own run.
"""

import atexit
import json
import os
import socket
import sys
import threading
import time
import uuid


class RunLockedError(RuntimeError):
    """Another process is working on these files."""


def _process_exists(pid):
    """Whether a process with this id exists on this machine; None if that cannot be told here.
    (Not tried on Windows: os.kill there would terminate the process instead of testing for it.)"""
    if sys.platform == "win32":
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunLock:
    def __init__(self, path, what="this run", heartbeat=30.0, stale_after=300.0):
        """
        path : the lock file; put it next to what it protects, not inside a folder that gets deleted.
        what : said in the error message, e.g. "the beam search with checkpoint X".
        heartbeat : seconds between touches of the file while held.
        stale_after : seconds without a touch after which another machine's lock counts as abandoned.
        """
        self.path = path
        self.what = what
        self.heartbeat = heartbeat
        self.stale_after = stale_after
        self.token = uuid.uuid4().hex
        self.held = False
        self.lost = False
        self._stop = threading.Event()
        self._thread = None

    # ---- owner information -----------------------------------------------------------------

    def _owner_record(self):
        return {"host": socket.gethostname(), "pid": os.getpid(), "token": self.token,
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def _read_owner(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def _is_abandoned(self, owner):
        """Whether the lock file's owner is gone: same machine and no such process, or no touch for a while."""
        if owner is not None and owner.get("host") == socket.gethostname():
            if owner.get("pid") == os.getpid():
                return True  # this kernel's own earlier object
            if _process_exists(owner.get("pid")) is False:
                return True
        try:
            return time.time() - os.path.getmtime(self.path) > self.stale_after
        except OSError:
            return True  # vanished meanwhile

    def _describe(self, owner):
        if owner is None:
            return "an unreadable lock file"
        try:
            touched = time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(self.path)))
        except OSError:
            touched = "unknown"
        return (f"process {owner.get('pid')} on {owner.get('host')}, started {owner.get('started')}, "
                f"last sign of life {touched}")

    # ---- acquiring and releasing -----------------------------------------------------------

    def acquire(self):
        """Takes the lock, or raises `RunLockedError` if another live process holds it."""
        if self.held and self._read_owner() and self._read_owner().get("token") == self.token:
            return
        for _ in range(3):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                owner = self._read_owner()
                if not self._is_abandoned(owner):
                    raise RunLockedError(
                        f"{self.what} is already being worked on by {self._describe(owner)}. Running "
                        f"two at once duplicates calculations and the second start deletes files "
                        f"the first is using. Stop the other kernel first. If you are sure nothing "
                        f"else is running, delete {self.path} and start again.") from None
                try:
                    os.remove(self.path)
                except OSError:
                    pass  # someone else removed it first; try to create it again
                continue
            with os.fdopen(fd, "w") as f:
                json.dump(self._owner_record(), f)
            self.held, self.lost = True, False
            self._start_heartbeat()
            atexit.register(self.release)
            return
        raise RunLockedError(f"could not take the lock {self.path}: another process keeps winning the race")

    def release(self):
        """Gives the lock up (only if it is still ours)."""
        self._stop.set()
        if self.held:
            owner = self._read_owner()
            if owner is not None and owner.get("token") == self.token:
                try:
                    os.remove(self.path)
                except OSError:
                    pass
        self.held = False
        atexit.unregister(self.release)

    def ensure_held(self):
        """Raises `RunLockedError` if the lock was taken over while this process was away (for
        example the machine slept for longer than `stale_after`)."""
        owner = self._read_owner()
        if self.held and (self.lost or owner is None or owner.get("token") != self.token):
            self.lost = True
            raise RunLockedError(f"the lock {self.path} on {self.what} was taken over by another process "
                                 f"({self._describe(owner)}); stopping so the two do not overwrite each other")

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()

    # ---- heartbeat -------------------------------------------------------------------------

    def _start_heartbeat(self):
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, args=(self._stop,), daemon=True)
        self._thread.start()

    def _beat(self, stop):
        while not stop.wait(self.heartbeat):
            owner = self._read_owner()
            if owner is None or owner.get("token") != self.token:
                self.lost = True
                return
            try:
                os.utime(self.path)
            except OSError:
                pass
