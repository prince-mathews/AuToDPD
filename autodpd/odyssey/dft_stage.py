"""`DftVerifier`: sends the best configurations of each round to DFT and looks after those jobs while
the search carries on.

After a round `add_round` picks the configurations (see `autodpd.odyssey.dft_selection`) and `step`
moves every one of them along without ever blocking:

    not submitted yet           -> submit it
    queued or running           -> leave it alone
    finished                    -> parse it into the results table (once)
    killed, aborted, unconverged -> submit it again, up to `max_restarts` times
    restarting cannot help       -> stop and wait for your decision (`pending`, `answer`)

Nothing is given up on silently: a configuration that restarting does not get anywhere waits until you
tell the verifier what to do with it (`answer`): run it again, start it over from the structure the VASP
stage was given, or give up on it. The decision is yours; the verifier only reports what happened.

What was picked, how many restarts each configuration has used, which ones wait for you and which
you gave up on live in `state_path`; the finished results are in `out_path`. Both are written atomically, so a kernel
crash loses nothing: a new `DftVerifier` on the same paths carries on, and the runner (which keeps
its executorlib cache) re-attaches to jobs that are still running.
"""

import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from autodpd.odyssey.checkpoint import write_atomically, write_pickle_atomically
from autodpd.odyssey.dft_selection import select_for_dft
from autodpd.odyssey.settings import DftSettings
from autodpd.odyssey.vasp_runner import (NO_RESTART_STATUS, USER_ACTIONS, VaspRunner, VaspStage, attempt_names,
                                         write_user_action)


class DftVerifier:
    def __init__(self, runner, settings, sites, state_path, out_path, log=print):
        """
        runner : a started-on-enter `VaspRunner` (use the verifier as a context manager, or call
            `close`). Its `max_cores` limits how many DFT jobs are queued or running at once.
        settings : `DftSettings`.
        sites : the site labels of the search (what `BeamSearch` was given), for the results table.
        state_path, out_path : files for the bookkeeping and for the finished results.
        """
        self.runner = runner
        self.settings = settings
        self.state_path = state_path
        self.out_path = out_path
        self.log = log
        self.sites = list(sites)
        self._futures = {}  # (n_solute, site tuple) -> queue job of its current attempt (runner.submit_attempt)
        self.state = self._load_state()
        self.results = pd.read_pickle(out_path) if os.path.exists(out_path) else pd.DataFrame()

    def __enter__(self):
        self.runner.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Stops watching without waiting for the DFT jobs: they keep running on the cluster, and a new
        verifier on the same files, or this one entered again, re-attaches to them."""
        # Detached Futures are marked cancelled and would look like failed attempts; forgetting them makes the
        # next step submit the same attempt numbers again, which executorlib re-attaches to the running jobs.
        self._futures = {}
        if self.runner.executor is not None:
            self.runner.executor.shutdown(wait=False, cancel_futures=False)
            self.runner.executor = None
        lock = getattr(self.runner, "cache_lock", None)
        if lock is not None:
            lock.release()

    # ---- bookkeeping -------------------------------------------------------------------------

    def _load_state(self):
        if os.path.exists(self.state_path):
            with open(self.state_path, "rb") as f:
                state = pickle.load(f)
            for key in ("needs_input", "answers", "floor"):
                state.setdefault(key, {})
            return state
        return {"selected": {}, "attempts": {}, "failed": {}, "mlip": {}, "needs_input": {}, "answers": {}, "floor": {}}

    def _save_state(self):
        write_pickle_atomically(self.state, self.state_path)

    def _save_results(self):
        write_atomically(self.out_path, self.results.to_pickle)

    def _done(self):
        if not len(self.results):
            return set()
        return set(zip(self.results["n_solute"], self.results["Site_indices"]))

    # ---- the three calls the search makes ----------------------------------------------------

    def add_round(self, round_df, n_solute):
        """Picks this round's configurations for DFT. Does nothing if the round was picked before,
        so re-running a cell never picks twice."""
        if n_solute in self.state["selected"]:
            return
        picks = select_for_dft(round_df, self.settings.n_lowest, self.settings.n_spread,
                               self.settings.energy_window)
        energy = {tuple(sorted(t)): e for t, e in zip(round_df["Site_indices"], round_df["Energy"])}
        rank = {t: i + 1 for i, t in enumerate(sorted(energy, key=energy.get))}
        self.state["selected"][n_solute] = picks
        for position, t in enumerate(picks):
            self.state["mlip"][(n_solute, t)] = {
                "mlip_energy": energy[t], "mlip_rank": rank[t],
                "pick": "lowest" if position < self.settings.n_lowest else "spread",
            }
        self._save_state()
        n_spread = sum(self.state["mlip"][(n_solute, t)]["pick"] == "spread" for t in picks)
        self.log(f"  DFT: picked {len(picks)} configuration(s) of n_solute={n_solute} "
                 f"({len(picks) - n_spread} lowest MLIP energy + {n_spread} spread)")

    def step(self):
        """Moves every DFT job along one notch without blocking; returns the counts."""
        for key, job in list(self._futures.items()):
            if job.future.done():
                del self._futures[key]
                self._handle_finished_attempt(key, job)
        done = self._done()

        limit = self.runner._max_in_flight() if self.runner._throttled() else float("inf")
        for n_solute, picks in self.state["selected"].items():
            for t in picks:
                key = (n_solute, t)
                if (key in done or key in self.state["failed"] or key in self.state["needs_input"]
                        or key in self._futures):
                    continue
                if len(self._futures) >= limit:
                    break
                attempt = self.state["attempts"].get(key, 0)
                self._futures[key] = self.runner.submit_attempt(frozenset(t), n_solute, attempt)
        counts = self.counts()
        self.log(f"  DFT: {counts['running']} running or queued, {counts['finished']} finished, "
                 f"{counts['needs_input']} waiting for your decision, {counts['failed']} given up, "
                 f"{counts['waiting']} not submitted yet")
        return counts

    def _handle_finished_attempt(self, key, job):
        n_solute, t = key
        name = self.runner.namer.name_for(frozenset(t), n_solute)[0]
        try:
            status, parsed = self.runner.attempt_outcome(job)
        except Exception as error:  # the Slurm job died (time limit, node failure) or the stage raised
            status, parsed = "aborted", None
            self.log(f"  DFT {name}: {type(error).__name__}: {error}")
            self.runner._log_worker_traceback(error)
        if status == "finished":
            self._record_result(key, name, parsed)
        elif status == NO_RESTART_STATUS:
            self._ask_user(key, name, "died before completing any ionic step, more than once in a row")
        else:
            attempts = self.state["attempts"].get(key, 0) + 1
            self.state["attempts"][key] = attempts
            if attempts - self.state["floor"].get(key, 0) > self.settings.max_restarts:
                self._ask_user(key, name, f"still {status} after {self.settings.max_restarts} restarts")
            else:
                self.log(f"  DFT {name}: {status}, restarting (restart {attempts} of {self.settings.max_restarts})")
                self._save_state()

    def _folder_of(self, key):
        """Folder of the latest VASP attempt of a configuration, or None."""
        n_solute, t = key
        try:
            name = self.runner.final_job_name(self.runner.namer.name_for(frozenset(t), n_solute)[0])
            project = self.runner.project
            latest = attempt_names(project, name)[-1]
            return project.load(latest).working_directory
        except Exception:
            return None

    def _ask_user(self, key, name, reason):
        """Stops working on a configuration until the user decides what to do with it."""
        n_solute, t = key
        self.state["needs_input"][key] = {"job": name, "reason": reason, "folder": self._folder_of(key),
                                          "attempts": self.state["attempts"].get(key, 0)}
        self._save_state()
        self.log(f"  DFT {name} needs your decision: {reason}. Look at the files in "
                 f"{self.state['needs_input'][key]['folder']}, then call "
                 f"answer({n_solute}, {t}, action) with action one of {USER_ACTIONS + ('give_up',)}")

    def pending(self):
        """The configurations waiting for your decision, and why."""
        rows = [{"n_solute": n, "sites": t, **info} for (n, t), info in self.state["needs_input"].items()]
        return pd.DataFrame(rows)

    def answer(self, n_solute, sites, action):
        """Your decision for a configuration that is waiting (see `pending`):

        'retry'      submit it again as it is
        'start_over' begin again from the structure the VASP stage was given (the constructed one, or the one
                     a stage before VASP relaxed), with the same vasp_input
        'give_up'    record it as failed

        The decision is kept with the result (`user_actions`)."""
        key = (n_solute, tuple(sorted(sites)))
        if key not in self.state["needs_input"]:
            raise ValueError(f"n_solute={n_solute}, sites={key[1]} is not waiting for a decision")
        if action not in USER_ACTIONS + ("give_up",):
            raise ValueError(f"action must be one of {USER_ACTIONS + ('give_up',)}, not {action!r}")
        info = self.state["needs_input"].pop(key)
        self.state["answers"].setdefault(key, []).append(action)
        if action == "give_up":
            self.state["failed"][key] = f"given up by the user ({info['reason']})"
        else:
            if info["folder"] is None:
                self.state["needs_input"][key] = info
                raise RuntimeError("cannot find the job folder to pass your decision on; check the project path")
            write_user_action(info["folder"], action)
            # a new attempt number, so it is really run (the old number's failed result is cached); the
            # restart limit counts again from here
            self.state["attempts"][key] = self.state["attempts"].get(key, 0) + 1
            self.state["floor"][key] = self.state["attempts"][key]
        self._save_state()
        self.log(f"  DFT {info['job']}: {action}")

    def _record_result(self, key, name, parsed):
        n_solute, t = key
        if parsed is None:  # the result did not travel back: read the finished jobs here
            parsed = self.runner.load_result_here(frozenset(t), name)
            if parsed is None:
                raise RuntimeError(f"DFT {name} finished, but neither its result nor its job can be found in "
                                   f"{self.runner.project.path}")
        row = self.runner.result_row(frozenset(t), n_solute, parsed, self.sites, base_name=name)
        row.update(self.state["mlip"].get(key, {}))
        row["user_actions"] = self.state["answers"].get(key)
        self.results = pd.concat([self.results, pd.DataFrame([row])], ignore_index=True)
        self._save_results()
        self.log(f"  DFT {name}: finished, E = {row['Energy']:.4f} eV")

    # ---- reporting and waiting ---------------------------------------------------------------

    def counts(self):
        done = self._done()
        selected = [(n, t) for n, picks in self.state["selected"].items() for t in picks]
        finished = sum(key in done for key in selected)
        failed = sum(key in self.state["failed"] for key in selected)
        needs_input = sum(key in self.state["needs_input"] for key in selected)
        running = len(self._futures)
        return {"selected": len(selected), "finished": finished, "failed": failed, "running": running,
                "needs_input": needs_input,
                "waiting": len(selected) - finished - failed - needs_input - running}

    def is_complete(self):
        counts = self.counts()
        return counts["running"] == 0 and counts["waiting"] == 0

    def wait(self, poll_interval=60):
        """Calls `step` until nothing is running or waiting to be submitted. Configurations waiting for
        your decision do not hold it up; answer them (see `pending`) and call `wait` again."""
        while True:
            self.step()
            if self.is_complete():
                return self.results
            time.sleep(poll_interval)

    def report(self):
        """For each n_solute: the lowest-energy DFT result, where the MLIP had ranked it, and whether
        it was one of the lowest picks or one of the spread. A best result that came from the spread,
        or sat low in the MLIP ranking, says the MLIP's ordering cannot be trusted at that
        concentration and the window should be widened."""
        rows = []
        for n_solute, group in self.results.groupby("n_solute"):
            best = group.loc[group["Energy"].idxmin()]
            rows.append({
                "n_solute": n_solute, "dft_best_sites": best["Site_indices"],
                "dft_energy": best["Energy"], "mlip_rank": best["mlip_rank"], "pick": best["pick"],
                "n_finished": len(group), "n_picked": len(self.state["selected"].get(n_solute, [])),
            })
        return pd.DataFrame(rows)


@dataclass
class DftSpec:
    """Plain-data description of the DFT verification for `run_search(..., dft=DftSpec(...))`: after every
    round, that round's best configurations go to VASP while the search carries on. `build(namer, sites, log)`
    creates the `DftVerifier` with its `VaspRunner`; see those for what each field means.

    project_path : folder of a pyiron Project of its own for the DFT jobs (they reuse the MLIP jobs' names).
    stages : a `VaspStage`, or a list of stages ending with one, e.g. a relaxation with a potential first:
        [LammpsStage(potential=..., resource_dict={"partition": "cpu", "cores": 4}), VaspStage(...)].
    chain_stages : True (default): each stage starts from the structure the one before relaxed; False: every
        stage starts from the constructed structure.
    state_path, out_path : the verifier's bookkeeping and its results table (see `DftVerifier`).
    settings : `DftSettings` (which configurations, how many restarts).
    max_cores : cores the DFT jobs may use at once, all together (default 320, e.g. 10 jobs of 32 cores).
    wait_at_end : wait for every DFT job once the last round is done (default: leave them running; a new
        verifier on the same files carries on later).
    """

    project_path: str
    stages: list
    state_path: str
    out_path: str
    settings: DftSettings = field(default_factory=DftSettings)
    max_cores: Optional[int] = 320
    wait_at_end: bool = False
    chain_stages: bool = True
    pysqa_config_directory: Optional[str] = None
    executor_cache_directory: str = "executorlib_cache_dft"

    def __post_init__(self):
        from autodpd.odyssey.lammps_runner import LammpsStage

        stages = self.stages if isinstance(self.stages, (list, tuple)) else [self.stages]
        # plain data (e.g. after a JSON round trip): a dict with vasp_input is a VaspStage, any other a LammpsStage
        self.stages = [(VaspStage(**s) if "vasp_input" in s else LammpsStage(**s)) if isinstance(s, dict) else s
                       for s in stages]
        if isinstance(self.settings, dict):
            self.settings = DftSettings(**self.settings)

    def build(self, namer, sites, log=print):
        from pyiron_base import Project

        runner = VaspRunner(Project(self.project_path), namer, self.stages, chain_stages=self.chain_stages,
                            max_cores=self.max_cores, pysqa_config_directory=self.pysqa_config_directory,
                            executor_cache_directory=self.executor_cache_directory, log=log)
        return DftVerifier(runner, self.settings, sites, self.state_path, self.out_path, log=log)
