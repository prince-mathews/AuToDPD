"""Engine-agnostic pyiron/executorlib runner for submitting, polling, restarting,
cleaning up and extracting beam-search candidate calculations.

`PyironRunner` knows nothing about LAMMPS, DFT or any other code. You give it `stages`: one or
more `Stage`s, run one after another for every candidate, possibly on different partitions
(GPU, then CPU). A stage is

  job_function  a top-level, picklable function that runs the calculation, called as
               `fn(project_path, job_name, structure, cores, **job_kwargs)`. It returns the pyiron
               job status string ('finished' or anything else for a failure), and should call
               `reuse_or_clear_existing_job` first so a restart reuses finished work.
  parse_job     a function that turns the stage's FINISHED job into a dict with the keys energy,
               initial_structure, final_structure (required) and forces, pressures, n_ionic_steps
               (optional, None if unavailable), and optionally extras, a dict of further columns
               for the results table (e.g. magnetic moments).

plus its own keyword arguments and, optionally, its own resources. `LammpsStage` and `VaspStage`
(in `lammps_runner` and `vasp_runner`) are ready-made ones.

With `chain_stages=True` (default) each stage starts from the relaxed structure of the stage
before it, e.g. a FIRE minimization and then CG, or a relaxation with a potential before DFT;
with False every stage starts from the constructed structure. Either way the energy of the
candidate is the last stage's, and each stage's energy is kept in the results table
(`Energy_s1`, `Energy_s2`, ...).

`parse_job` runs on the worker, right after its stage finishes, and its small result dict
travels back through the stage's Future (and on to the next stage). Extraction in the notebook
then only collects them, instead of loading every job from the pyiron database and HDF5 files
one at a time (about 0.1 s each on a shared filesystem); a job whose result did not arrive is
loaded there as a fallback.

With keep_jobs=False the worker also deletes the candidate's jobs, but only AFTER `parse_job`
has returned and its result has been checked to serialize, so the data is in hand before any
file goes. Deleting there runs in parallel across the compute nodes instead of one job after
another in the notebook (about 0.2 s each).

See `autodpd.odyssey.lammps_runner` for the ready-made LAMMPS stage function and reader,
and `LammpsRunner`, a convenience wrapper around them.

Job names. With one stage the job is named exactly as `JobNamer` names it. With several,
stage i is named `<base>_s<i>` (deterministic, so resume and restart find the same jobs).
Cleanup (keep_jobs=False) removes every job whose name is the base name or starts with
`<base>_`.

Submission and concurrency are delegated to executorlib
(https://github.com/pyiron/executorlib). With a partition named in a resource_dict that's
`SlurmClusterExecutor`, which submits each call as its own `sbatch` job via `pysqa`. A queue job is a group of candidates
calculated one after another (`_run_stage_batch`), so a round of many short calculations does not
become as many Slurm jobs (see `candidates_per_job`, `job_minutes`). Consecutive stages with the
same resources run in one call, one after another for each candidate, so a candidate does not wait
in the queue again between them; a stage with other resources (e.g. VASP after a relaxation on
another partition) is a call of its own that waits on the one before. That executor cannot limit
concurrency, so this
class keeps at most `max_cores` worth of queue jobs in flight itself.
With no partition named (the default, or `"partition": None`) everything runs locally (in
parallel worker processes on whatever node this is called from, e.g. the cluster's head/login
node) with no Slurm submission; `executor_cls=SingleNodeExecutor` does the same whatever the
resource_dict says. Both executor classes share the same resource_dict/max_cores/
context-manager interface.

Stage functions run WITHOUT setting `job.server.queue`: executorlib already placed that call
onto allocated resources, so `job.run()` executes directly within that allocation instead of
pyiron submitting a second, nested job. That is what lets a plain `concurrent.futures.Future`
represent a stage.

This is the only part of the search that talks to the job scheduler or a simulation code;
everything else (candidate generation, selection, stopping criterion, DPD bookkeeping) is
runner-agnostic. A runner that does not use pyiron needs the methods `Search` calls:
`submit`, `wait_for_completion`, `extract_round_results`, `result_row` and `cleanup_round`, and
optionally `final_cleanup`, called once with the results table when the search ends.
"""

import getpass
import hashlib
import os
import shutil
import socket
import sys
import time
import traceback
from collections import deque
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, Future, InvalidStateError
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field
from typing import Callable, Optional

import pandas as pd
from executorlib import SingleNodeExecutor, SlurmClusterExecutor
from tqdm import tqdm
from tqdm.auto import tqdm as progress_bar

from autodpd.odyssey.logging_utils import Logger
from autodpd.odyssey.result_cache import ResultCache, describe_setup, structure_key
from autodpd.odyssey.run_lock import RunLock
from autodpd.odyssey.search_identity import DifferentCalculationError
from autodpd.odyssey.slurm_queue import SlurmQueue, refusal_reason


def reuse_or_clear_existing_job(pr, job_name):
    """For a stage function to call before creating a job. Returns True if a
    FINISHED job of that name already exists (reuse it, don't recompute). Otherwise
    removes any aborted/incomplete leftover and returns False.

    This guards a sharp edge in pyiron_base's `PythonFunctionContainerJob.save()`: an
    existing job of the given name is loaded and marked `finished` WITHOUT rerunning,
    whether or not it actually finished. A restart of an aborted candidate would
    otherwise silently 'succeed' by reusing its aborted state."""
    # `inspect` looks up just this one job in the database and returns None if there is none. It
    # does not load the job, and unlike `list_nodes` its cost does not grow with the project size.
    try:
        existing = pr.inspect(job_name)
    except DAMAGED_HDF5_ERRORS as error:
        delete_job_directly(pr, job_name)
        print(f"autodpd: {job_name}: could not be read ({type(error).__name__}: {error}); deleted its files and "
              f"database entry directly so it can run again", flush=True)
        return False
    if existing is None:
        return False
    if existing.status == "finished":  # on an inspected job, `status` is the plain database string
        return True
    note = remove_job_even_if_damaged(pr, job_name)
    if note:
        print(f"autodpd: {note}", flush=True)  # lands in the worker's output
    return False


def job_names_in_database(pr):
    """The names of all jobs of project `pr` (not its subprojects) in the pyiron database, from one
    `job_table` query."""
    table = pr.job_table(recursive=False, columns=["job"], all_columns=False)
    return set(table["job"]) if "job" in table else set()


# What h5py raises for a damaged HDF5 file: KeyError for a missing group or dataset (e.g. a job that was
# killed while writing it), OSError for a truncated or unreadable file. pyiron reads a job's HDF5 file
# before it deletes the job's database row, so with a damaged file the row survives the removal and
# blocks every rerun of the job.
DAMAGED_HDF5_ERRORS = (KeyError, OSError)


def delete_job_directly(pr, job_name):
    """Deletes a job without reading it: its HDF5 file `<project>/<job_name>.h5`, its folder
    `<project>/<job_name>_hdf5` (which holds the working directory) and its database row. Every job of
    this runner has its own HDF5 file, so nothing else is in it. Returns the paths that were on disk."""
    project_path = str(pr.path)
    on_disk = []
    for path in (os.path.join(project_path, f"{job_name}_hdf5"), os.path.join(project_path, f"{job_name}.h5")):
        if os.path.isdir(path):
            shutil.rmtree(path)
            on_disk.append(path)
        elif os.path.exists(path):
            os.remove(path)
            on_disk.append(path)
    job_id = pr.get_job_id(job_name)
    if job_id is not None:
        pr.db.delete_item(job_id)
    return on_disk


def remove_job_even_if_damaged(pr, job_name):
    """`pr.remove_job(job_name)`, but a job whose HDF5 file is damaged is deleted directly instead
    (`delete_job_directly`). Returns None, or a note on the damaged job. Other errors, e.g. a locked
    database, are raised as before."""
    try:
        pr.remove_job(job_name)
        return None
    except DAMAGED_HDF5_ERRORS as error:
        if "locked" in str(error).lower():
            raise
        delete_job_directly(pr, job_name)
        return (f"{job_name}: its HDF5 file is damaged ({type(error).__name__}: {error}); deleted its files and "
                f"database entry directly")


@dataclass
class Stage:
    """One calculation step applied to every candidate.

    job_function : top-level, picklable `fn(project_path, job_name, structure, cores,
        **job_kwargs) -> status string`. A function defined in a notebook works too if it
        imports everything it uses inside its own body (it is sent to the worker by value).
        If it has an attribute `check_finished_job(job, structure, **job_kwargs)`, that is called before a
        finished job already in the project is reused, and raises `DifferentCalculationError` if it was another
        calculation (see `run_lammps_job`).
    job_kwargs : keyword arguments handed to job_function unchanged (potential, commands, ...).
    resource_dict : optional per-stage resources (e.g. {"partition": "cpu", "cores": 32,
        "run_time_max": 7200}), layered over the runner's resource_dict for this stage only.
    parse_job : `parse_job(job) -> dict` for this stage's finished job (see the module docstring
        for the keys). Required; it runs on the worker, so like job_function it must be importable
        or defined with its imports inside its body.
    """

    job_function: Callable
    job_kwargs: dict = field(default_factory=dict)
    resource_dict: Optional[dict] = None
    parse_job: Optional[Callable] = None


def as_stage(stage):
    """A `Stage` as it is, or the `Stage` of a ready-made one (`LammpsStage`, `VaspStage`: anything with
    a `to_stage()` method)."""
    if isinstance(stage, Stage):
        return stage
    if hasattr(stage, "to_stage"):
        return stage.to_stage()
    raise TypeError(f"a stage must be a Stage, LammpsStage or VaspStage, not {type(stage).__name__}")


def continue_from(constructed, parsed):
    """The structure a chained stage starts from: the constructed structure (so everything on it, e.g. the
    initial magnetic moments, is kept) with the positions and cell the stage before relaxed it to."""
    final = (parsed or {}).get("final_structure")
    if final is None:
        raise ValueError("the stage before gave no final_structure, so the next stage cannot continue from it "
                         "(its parse_job must return one)")
    if list(final.get_chemical_symbols()) != list(constructed.get_chemical_symbols()):
        raise ValueError("the final structure of the stage before does not have the atoms of the constructed "
                         "structure in the same order, so the next stage cannot continue from it")
    start = constructed.copy()
    start.set_cell(final.cell, scale_atoms=False)
    start.set_positions(final.positions)
    return start


def stage_job_names(base_name, n_stages):
    """Job name of each stage: the plain base name for a single stage, otherwise
    `<base>_s1`, `<base>_s2`, ... -- never shared between stages, since a finished job of
    that name would make `reuse_or_clear_existing_job` think a later stage was already done."""
    if n_stages == 1:
        return [base_name]
    return [f"{base_name}_s{i}" for i in range(1, n_stages + 1)]


def _split_result(result):
    """(status, parsed results or None, deletion problem or None) from a stage Future's result;
    a (status, parsed) pair or a bare status string are read too."""
    if not isinstance(result, tuple):
        return result, None, None
    return (*result, None) if len(result) == 2 else result


def _duration(seconds):
    """A time span for the log: seconds below 2 minutes, minutes below 2 hours, hours above."""
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


NO_OUTPUT_MESSAGE = "terminated without producing output"  # executorlib: queue job ended, no result file seen
NO_OUTPUT_GRACE_SECONDS = 30  # pause before restarting after that message (see wait_for_completion)
DELETE_RETRY_PAUSES = (1, 2, 4, 8, 16)  # seconds waited before each retry of a locked database
TIMING_WINDOW = 200  # how many of the latest candidates' worker times size the queue jobs
QUEUE_COUNT_SECONDS = 10  # the user's jobs in the Slurm queue are counted (squeue) at most this often
REFUSAL_FIRST_WAIT = 30  # seconds nothing is submitted after Slurm refused a job for a job limit ...
REFUSAL_MAX_WAIT = 300  # ... doubling with every refusal in a row, up to this
REFUSAL_GIVE_UP_SECONDS = 1800  # refusals with no queue job finishing in between for this long stop the run


def _remove_jobs(pr, job_names, sleep=time.sleep):
    """Removes the jobs, retrying a few times when SQLite reports "database is locked" (only one
    process can write to it at a time). A job that still cannot be removed does not stop the
    others. Returns None, or a message about the first one that failed."""
    first_problem = None
    for name in job_names:
        for pause in (*DELETE_RETRY_PAUSES, None):
            try:
                note = remove_job_even_if_damaged(pr, name)
                if note:
                    print(f"autodpd: {note}", flush=True)  # lands in the worker's output
                break
            except Exception as error:
                if "locked" in str(error).lower() and pause is not None:
                    sleep(pause)
                    continue
                first_problem = first_problem or f"{name}: {type(error).__name__}: {error}"
                break
    return first_problem


def _run_stage(*args, **kwargs):
    """Worker entry point for one stage of one candidate (see `_run_stage_body`). An exception keeps
    its type, but gets the worker's full traceback attached as `worker_traceback`: executorlib sends
    the exception back to the notebook, and the traceback, which says which call on which file
    failed, would otherwise be lost on the way."""
    try:
        return _run_stage_body(*args, **kwargs)
    except Exception as error:
        try:
            error.worker_traceback = traceback.format_exc()
        except Exception:  # an exception type that takes no attributes: raise it as it is
            pass
        raise


def node_local_project_path(project_path, root="/tmp"):
    """Where the jobs of the pyiron project `project_path` run in node-local mode (`job_directory=
    "node_local"`): a folder on each compute node's own disk, one per user and project. It is the same path
    on every node, so the database entry of an attempt that crashed on one node is found from another."""
    project_path = str(project_path)
    tag = hashlib.md5(project_path.encode()).hexdigest()[:8]
    name = os.path.basename(project_path.rstrip("/\\")) or "project"
    return os.path.join(root, f"autodpd_{getpass.getuser()}", f"{name}_{tag}") + "/"


def _clear_entry_from_another_node(project, job_name):
    """In node-local mode, a database entry of this job whose files are not on this node belongs to an attempt
    that ran (and crashed) on another node: removed, so the job runs again here."""
    if project.inspect(job_name) is not None and not os.path.exists(os.path.join(str(project.path), f"{job_name}.h5")):
        delete_job_directly(project, job_name)


@contextmanager
def _private_database(project_path, job_name):
    """For one node-local task with keep_jobs=False: pyiron's database is, while the task runs, a SQLite file
    of its own on the node's disk (`<node_local_root>/autodpd_<user>/databases/`), deleted at the end.

    Nothing of such a job leaves the node, so the shared database (often one SQLite file on a network
    filesystem, e.g. ~/pyiron.db) never needs to hear of it. Every worker writing its jobs' entries there
    is a lot of traffic for SQLite, which lets one process write at a time: workers fail with "database is
    locked", and a worker that hangs while writing blocks all others until it is gone. Importing pyiron
    still opens the shared database once (pyiron connects on import); after the task, pyiron's connection
    is pointed back at it, so a process that runs further tasks finds pyiron as it was."""
    from pyiron_base import state

    folder = os.path.join(os.path.dirname(str(project_path).rstrip("/\\")), "databases")
    os.makedirs(folder, exist_ok=True)
    database_file = os.path.join(folder, f"{job_name}_{socket.gethostname()}_{os.getpid()}.db")
    manager = state.database
    manager.close_connection()
    manager.open_local_sqlite_connection("sqlite:///" + database_file.replace("\\", "/"))
    try:
        yield database_file
    finally:
        private = manager.database
        manager.close_connection()
        engine = getattr(private, "_engine", None)  # pyiron keeps SQLAlchemy's engine here; closing the
        if engine is not None:                      # connection alone leaves the file open in its pool
            engine.dispose()
        for name in (database_file, database_file + "-journal"):
            try:
                os.remove(name)
            except OSError:  # a leftover file in the node's /tmp does no harm
                pass
        try:
            manager.update()  # back to the configured (shared) database
        except Exception as error:  # the task's result is in hand: a failed reconnection must not undo it
            print(f"autodpd: could not reconnect to pyiron's database after {job_name} "
                  f"({type(error).__name__}: {error})", flush=True)


def _keep_failed_job_aside(local_project_path, job_name, final_project_path):
    """In node-local mode, a failed job would vanish with the node's disk: its files are copied, as plain files
    (a damaged HDF5 file cannot always be read), to <project>/failed_on_node/<job>_<time>_<node>/, and the job is
    removed from the node so the next attempt starts clean. Best effort: the failure itself is what is raised."""
    from pyiron_base import Project

    try:
        target = os.path.join(str(final_project_path), "failed_on_node",
                              f"{job_name}_{time.strftime('%Y%m%d-%H%M%S')}_{socket.gethostname()}")
        os.makedirs(target, exist_ok=True)
        for name in (f"{job_name}.h5", f"{job_name}_hdf5"):
            source = os.path.join(str(local_project_path), name)
            if os.path.isdir(source):
                shutil.copytree(source, os.path.join(target, name))
            elif os.path.exists(source):
                shutil.copy2(source, target)
        delete_job_directly(Project(local_project_path), job_name)
    except Exception:
        pass


def _run_stage_body(job_function, project_path, job_name, structure, cores, job_kwargs,
                    previous_result=None, parse_job=None, delete_job_names=None, final_project_path=None,
                    chain_stages=False):
    """One stage of one candidate; returns `(status, parsed, deletion problem)`.

    `structure` is the constructed structure. With `chain_stages` and an earlier stage, the stage starts from
    that stage's relaxed structure instead (`continue_from`). The parsed result keeps the constructed structure
    as its initial_structure, and lists every stage's energy so far in `stage_energies`.

    `final_project_path` (node-local mode): `project_path` is then a folder on this node's own disk, where the
    job runs and is written, and `final_project_path` the real project. With keep_jobs=False (`delete_job_names`
    given) nothing of the job leaves the node: it is parsed and deleted there, and recorded only in a database of
    its own on the node (`_private_database`). With keep_jobs=True it is moved to the real project once
    finished, and a finished job already there is reused. A failed job is copied aside to the real project and
    removed from the node (`_keep_failed_job_aside`).

    `previous_result` is the earlier stage's result (executorlib waits for that Future before
    running this); if that stage did not finish, this one is skipped and reports the same
    failure. Once the stage has finished, its job is parsed right here on the worker, so the
    many parses run in parallel next to the calculations instead of one after another in the
    notebook afterwards.

    `delete_job_names` (keep_jobs=False, last stage only) are removed from the project once the job
    has been parsed. Nothing is removed unless `parse_job` returned and its result can be serialized
    (it has to travel back to the notebook); a deletion that fails is reported, not raised."""
    start, earlier_energies = structure, []
    if previous_result is not None:
        previous_status, previous_parsed, _ = _split_result(previous_result)
        if previous_status != "finished":
            return previous_status, None, None
        earlier_energies = list((previous_parsed or {}).get("stage_energies") or [])
        if chain_stages:
            start = continue_from(structure, previous_parsed)
    args = (job_function, project_path, job_name, start, cores, job_kwargs, parse_job, delete_job_names,
            final_project_path)
    if final_project_path is not None and delete_job_names:
        with _private_database(project_path, job_name):
            result = _run_stage_here(*args, private_database=True)
    else:
        result = _run_stage_here(*args, private_database=False)
    status, parsed, problem = _split_result(result)
    if isinstance(parsed, dict):
        parsed = {**parsed, "stage_energies": earlier_energies + [parsed.get("energy")]}
        if start is not structure:  # the stage's own job started from the relaxed structure, not the constructed
            parsed["initial_structure"] = structure
    return status, parsed, problem


def _run_stage_here(job_function, project_path, job_name, structure, cores, job_kwargs, parse_job,
                    delete_job_names, final_project_path, private_database):
    """The stage itself, with pyiron's database already chosen (see `_run_stage_body`)."""
    from pyiron_base import Project

    started = time.perf_counter()
    if final_project_path is not None:
        if not delete_job_names and parse_job is not None:  # keep_jobs=True: finished before, in the real project?
            final = Project(final_project_path)
            existing = final.inspect(job_name)
            if existing is not None and existing.status == "finished":
                job = final.load(job_name)
                check = getattr(job_function, "check_finished_job", None)
                if check is not None:
                    check(job, structure, **job_kwargs)
                return "finished", parse_job(job), None
        if private_database:  # the database is new, so files of this job here are from an attempt that crashed
            delete_job_directly(Project(project_path), job_name)
        else:
            _clear_entry_from_another_node(Project(project_path), job_name)
        try:
            status = job_function(project_path, job_name, structure, cores, **job_kwargs)
            parsed = parse_job(Project(project_path).load(job_name)) if (parse_job and status == "finished") else None
        except Exception:
            _keep_failed_job_aside(project_path, job_name, final_project_path)
            raise
        if status != "finished":
            _keep_failed_job_aside(project_path, job_name, final_project_path)
            return status, None, None
        if parse_job is None:
            return status, None, None
        project = Project(project_path)
    else:
        status = job_function(project_path, job_name, structure, cores, **job_kwargs)
        if parse_job is None or status != "finished":
            return status, None, None
        project = Project(project_path)
        parsed = parse_job(project.load(job_name))
    if isinstance(parsed, dict):  # time spent on the worker: the stage function (calculation) and parsing
        parsed = {**parsed, "run_seconds": time.perf_counter() - started}
    if not delete_job_names:
        if final_project_path is not None:  # keep_jobs=True: the finished job goes to the real project, in one piece
            project.load(job_name).move_to(Project(final_project_path))
        return status, parsed, None
    import cloudpickle  # what executorlib uses to ship the result back

    cloudpickle.dumps(parsed)  # raises, before anything is deleted, if the result cannot travel
    return status, parsed, _remove_jobs(project, delete_job_names)


class JobEndedBeforeItStarted(RuntimeError):
    """A candidate whose queue job ended (e.g. at its time limit) before the job got to it. It is submitted again
    without counting as a failure, since another candidate of the job was the one running when the job ended."""


def _sendable(error):
    """The worker's exception as it can travel back to the notebook: unchanged if it pickles, otherwise a
    RuntimeError with the same text (and the worker traceback)."""
    import cloudpickle

    try:
        cloudpickle.dumps(error)
        return error
    except Exception:
        plain = RuntimeError(f"{type(error).__name__}: {error}")
        plain.worker_traceback = getattr(error, "worker_traceback", None)
        return plain


def _append_record(progress_file, payload):
    """Appends one length-prefixed record to the job's progress file. The file is opened and closed for every
    record, so the notebook (on another machine, over a network filesystem) sees each one as soon as it is
    written. Best effort: the job's return value carries every result anyway."""
    if progress_file is None:
        return
    try:
        with open(progress_file, "ab") as f:
            f.write(len(payload).to_bytes(8, "big") + payload)
    except OSError:
        pass


def read_progress_records(progress_file, offset=0):
    """The complete records in a progress file from byte `offset` on, and the offset after the last of them; a
    record still being written is left for the next read."""
    import cloudpickle

    try:
        with open(progress_file, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return [], offset
    records, position = [], 0
    while len(data) - position >= 8:
        size = int.from_bytes(data[position:position + 8], "big")
        if len(data) - position - 8 < size:
            break
        records.append(cloudpickle.loads(data[position + 8:position + 8 + size]))
        position += 8 + size
    return records, offset + position


def _run_stage_batch(steps, project_path, tasks, cores, previous=None, final_project_path=None, progress_file=None):
    """Worker entry point of a queue job: one or more consecutive stages for several candidates, one candidate
    after another in this process, and for each candidate its stages one after another.

    `steps` : one (job_function, job_kwargs, parse_job, chain_stages) per stage of this call, in order
        (`chain_stages`: the stage starts from the structure the stage before relaxed).
    `tasks` : one (job name of each step, constructed structure, job names to delete or None) per candidate.
        The job names to delete are given to the last step only.
    `previous` : the return value of the call before (executorlib waits for it), or None for the first call.

    Returns one outcome per task: ("ok", result of the last step, seconds) or ("error", exception, seconds),
    where seconds lists the time each stage so far took for that candidate. A candidate that fails does not stop
    the others: its exception (with the worker traceback, see `_run_stage`) is its outcome. A candidate that
    failed in an earlier call is passed on as it is.

    With `progress_file`, a ("start", i) record is appended before candidate i and a ("done", i, outcome)
    record after it (`_append_record`). The notebook reads them while the job runs, so finished results
    arrive (and are saved) before the whole job is done, and a job that ends early (time limit, node failure)
    loses only the candidate it was working on."""
    import cloudpickle

    outcomes = []
    for i, (job_names, structure, delete_job_names) in enumerate(tasks):
        before = previous[i] if previous is not None else None
        if before is not None and before[0] == "error":
            outcome = before
        else:
            seconds = list(before[2]) if before is not None else []
            result = before[1] if before is not None else None
            outcome = None
            _append_record(progress_file, cloudpickle.dumps(("start", i)))
            for k, ((job_function, job_kwargs, parse_job, chain_stages), job_name) in enumerate(zip(steps, job_names)):
                started = time.perf_counter()
                try:
                    result = _run_stage(job_function, project_path, job_name, structure, cores, job_kwargs,
                                        previous_result=result, parse_job=parse_job,
                                        delete_job_names=delete_job_names if k == len(steps) - 1 else None,
                                        final_project_path=final_project_path, chain_stages=chain_stages)
                    seconds.append(time.perf_counter() - started)
                except Exception as error:
                    outcome = ("error", _sendable(error), seconds + [time.perf_counter() - started])
                    break
            if outcome is None:
                outcome = ("ok", result, seconds)
        try:
            payload = cloudpickle.dumps(("done", i, outcome))
        except Exception as error:  # a result that cannot travel would take the whole job's return value down
            outcome = ("error", _sendable(RuntimeError(f"the result of {job_names[-1]} cannot be sent back: "
                                                       f"{type(error).__name__}: {error}")), outcome[2])
            payload = cloudpickle.dumps(("done", i, outcome))
        _append_record(progress_file, payload)
        outcomes.append(outcome)
    return outcomes


@dataclass
class _QueueJob:
    """One group of candidates submitted together: one executorlib call (= one Slurm job) per group of
    consecutive stages with the same resources (`PyironRunner._stage_groups`)."""
    candidates: list
    keys: list            # executorlib name of each call
    future: object        # the last call's Future
    progress_files: list  # one per call
    submitted_at: float
    futures: list = field(default_factory=list)  # every call's Future, in order (the last one is `future`)
    offsets: dict = field(default_factory=dict)  # progress file -> bytes read so far
    started: dict = field(default_factory=dict)  # call index -> task indices started
    done: dict = field(default_factory=dict)     # call index -> task indices done


def _refusal_of(job):
    """The error of a call of `job` that Slurm refused for its job limit (see `refusal_reason`), or None. Any call
    can be the refused one: executorlib submits a job's later calls at once, each waiting on the one before it."""
    for future in job.futures or [job.future]:
        if future.done() and not future.cancelled():
            error = future.exception()
            if refusal_reason(error) is not None:
                return error
    return None


def _names_a_partition(*resource_dicts):
    """True if any of the resource dicts names a Slurm partition (a "partition" other than None)."""
    return any((d or {}).get("partition") is not None for d in resource_dicts)


def _resolve_executor(resource_dict, executor_cls=None):
    """Picks the executor class and the resource_dict to hand it. With no explicit
    executor_cls, a named partition means Slurm; no partition (or `"partition": None`)
    means run locally (SingleNodeExecutor). A local executor validates resource_dict
    strictly and has no queue, so "partition"/"run_time_max" are dropped for it; a
    None partition is also dropped for Slurm, since pysqa would render it into the
    submission script as the literal text 'None'. The input dict is not modified."""
    resource_dict = dict(resource_dict)
    if executor_cls is None:
        executor_cls = SlurmClusterExecutor if _names_a_partition(resource_dict) else SingleNodeExecutor
    if executor_cls is SingleNodeExecutor:
        resource_dict.pop("partition", None)
        resource_dict.pop("run_time_max", None)
    elif resource_dict.get("partition", "") is None:
        del resource_dict["partition"]
    return executor_cls, resource_dict


def _check_cache_is_safe_to_delete(cache_path, protected_paths):
    """Refuses a cache path that is, or contains, a directory the run needs (the
    working directory or the pyiron project), so a mistyped `executor_cache_directory`
    such as "." can never wipe real work."""
    cache = os.path.normcase(os.path.abspath(cache_path))
    for protected in protected_paths:
        if protected is None:
            continue
        protected = os.path.normcase(os.path.abspath(str(protected)))
        if protected == cache or protected.startswith(cache + os.sep):
            raise ValueError(
                f"executor_cache_directory ({cache_path!r}) would contain {protected!r}, which "
                f"must not be deleted; use a dedicated folder such as 'executorlib_cache'")


class PyironRunner:
    def __init__(self, project, namer, stages, resource_dict=None, max_cores=100,
                 pysqa_config_directory=None, log=print, executor_cls=None, keep_jobs=True,
                 executor_cache_directory="executorlib_cache", delete_executor_cache_on_start=True,
                 result_cache=None, verify_cached_per_round=10, cache_tolerance=1e-3,
                 job_directory="project", node_local_root="/tmp", candidates_per_job=None, job_minutes=15,
                 initial_candidates_per_job=10, chain_stages=True):
        """
        project : pyiron Project candidates are created/loaded under.
        namer : JobNamer instance -- supplies the job name and decorated
            structure for a given candidate (see autodpd.odyssey.naming.JobNamer).
        stages : a stage or a non-empty list of them, run in order for every candidate: `Stage`s, each
            with its own `parse_job`, or ready-made `LammpsStage`/`VaspStage`s.
        chain_stages : True (default): each stage starts from the relaxed structure of the stage before
            it. False: every stage starts from the constructed structure. Only matters for several stages.
        resource_dict : passed straight through to executorlib's executor_cls --
            for SlurmClusterExecutor, on to pysqa's submit_job, e.g.
            {"cores": 1, "run_time_max": 1800, "partition": "gpu"}. "partition"
            selects the Slurm partition, the same one pyiron's own
            job.server.queue already resolves against. "partition" also decides
            where candidates run (unless executor_cls is given): "partition": "<name>"
            here or in any Stage's resource_dict submits to Slurm, while no partition
            (the default) or "partition": None runs every candidate locally on this
            node (e.g. the login/head node) with no Slurm submission.
            "partition"/"run_time_max" are meaningless without a queue and are dropped
            automatically for local runs, so one dict can be switched just by changing
            the partition. A Stage's own resource_dict overrides these for that stage.
        max_cores : total concurrent cores across all in-flight candidates --
            with cores=1 per candidate this is just "how many run at once". A queue job
            calculates one candidate at a time, so for Slurm the runner keeps at most
            max_cores // (cores of the most demanding stage) queue jobs queued or running
            (executorlib's pysqa-based executor does not accept max_cores); local runs hand
            it to executorlib. None means no limit. With Slurm the queue's own limit on the
            number of jobs per user is read as well (`autodpd.odyssey.slurm_queue`), and jobs are
            submitted only while all of the user's jobs in the queue stay below it; a job Slurm
            refuses for that limit anyway is submitted again a little later, without counting
            as a restart.
        pysqa_config_directory : path to the pysqa config directory pyiron's
            own queue submission already uses, if it isn't the default location.
            Only meaningful for executor_cls=SlurmClusterExecutor.
        log : callable taking a single message string, e.g. autodpd.odyssey.logging_utils.Logger,
            used to report submit/restart/completion progress.
        executor_cls : optional explicit override of the executorlib Executor class.
            Default None picks one from the partitions: one named here or by a Stage ->
            SlurmClusterExecutor (one sbatch job per stage of a queue job), none named ->
            local executorlib.SingleNodeExecutor. executor_cls=SingleNodeExecutor runs
            locally just like no partition does, even when one is named.
        keep_jobs : if True (default), every candidate's pyiron jobs and raw output files
            stay on disk after the run. If False, each finished candidate's jobs (all
            stages) are deleted by its worker right after the results were parsed (nothing is
            deleted before that), and whatever is left is removed once the round's results
            are saved (see cleanup_round) -- the results table already holds the input/output
            structures, final energy, forces and pressure, step count and job name, so only
            the raw files/HDF5 are lost. Aborted jobs are never deleted. Note a deleted job
            can't be reloaded with project.load(job_name) afterwards, and that a kernel
            restart in the middle of a round recomputes that round's already finished
            candidates, since their jobs are gone.
        executor_cache_directory : folder executorlib keeps its per-call files in (relative
            paths are taken from the current working directory). executorlib remembers
            failed calls there, so a job that aborted for an unrelated reason would keep
            aborting on later runs.
        delete_executor_cache_on_start : if True (default), that folder and its contents are
            deleted when the runner is entered, so every run starts clean. Finished
            candidates are not recomputed: they are found again in the pyiron project by
            name. Don't start a second run from the same directory while another is still
            running, or its cache is deleted underneath it.
        result_cache : optional path of a folder shared between runs that keeps every finished
            calculation (see autodpd.odyssey.result_cache). Candidates found there are not calculated
            again: their stored results are used, and the results table marks them in `From_cache`.
            A path that does not exist yet starts a new, empty cache. Results are kept per
            calculation setup (stage functions with their settings, parser), so another potential or
            other minimization options never reuse them. None (default) keeps no cache.
        verify_cached_per_round : how many of a round's cached candidates are calculated again anyway
            and compared with the cache (default 10), which catches what the setup cannot show, e.g.
            another machine or a changed model file. 0 turns the check off.
        cache_tolerance : largest accepted energy difference [eV] between a cached result and its
            recalculation (default 1e-3); a larger one stops the run with an error.
        job_directory : where a candidate's pyiron job is written while it runs. "project" (default): in
            `project`, as always. "node_local": on the compute node's own disk, under `node_local_root`
            (see `node_local_project_path`), because pyiron rewrites a job's HDF5 file while it runs, and on
            a network filesystem (e.g. an NFS /home) that can damage the file. With keep_jobs=False nothing
            of a job then reaches `project`, and each job is recorded in a database of its own on the node
            instead of pyiron's shared one (`_private_database`), so the workers never write to the shared
            one; with keep_jobs=True the finished job is moved to `project`, in the shared database. A failed
            job's files are copied to `<project>/failed_on_node/`. Only for a single stage, since a later
            stage could run on another node than the one holding the earlier stage's job.
        node_local_root : the folder on every compute node that node-local jobs go under (default /tmp).
        candidates_per_job : how many candidates one queue job calculates, one after another. Every queue job
            is a record in Slurm's accounting database, and candidates that take seconds each would otherwise
            send it hundreds of thousands of short jobs. None (default) sizes the jobs by `job_minutes`; a
            number fixes the size.
        job_minutes : with candidates_per_job=None, how long a queue job should take (default 15 minutes). The
            size follows the median time the latest candidates took on the worker, so it adapts as the
            candidates get more expensive, and is capped so a job takes at most half of `run_time_max`. Near
            the end of a round the remaining candidates are spread over all `max_cores` places instead.
        initial_candidates_per_job : the size used until the first candidates have been timed (default 10).
        """
        if candidates_per_job is not None and (not isinstance(candidates_per_job, int) or candidates_per_job < 1):
            raise ValueError(f"candidates_per_job ({candidates_per_job!r}) must be None or a whole number >= 1")
        if not isinstance(initial_candidates_per_job, int) or initial_candidates_per_job < 1:
            raise ValueError(f"initial_candidates_per_job ({initial_candidates_per_job!r}) must be a whole number >= 1")
        if not job_minutes > 0:
            raise ValueError(f"job_minutes ({job_minutes!r}) must be positive")
        self.candidates_per_job = candidates_per_job
        self.job_minutes = job_minutes
        self.initial_candidates_per_job = initial_candidates_per_job
        self.stages = [as_stage(s) for s in (stages if isinstance(stages, (list, tuple)) else [stages])]
        if not self.stages:
            raise ValueError("stages must contain at least one Stage")
        for i, stage in enumerate(self.stages, start=1):
            if not callable(stage.parse_job):
                raise ValueError(f"stage {i} has no parse_job: every Stage needs one, the function that reads its "
                                 f"finished job, e.g. Stage(run_lammps_job, {{...}}, parse_job=parse_lammps_job)")
        self.chain_stages = bool(chain_stages)
        if job_directory not in ("project", "node_local"):
            raise ValueError(f"job_directory ({job_directory!r}) must be 'project' or 'node_local'")
        if job_directory == "node_local" and len(self.stages) > 1:
            raise ValueError(
                f"job_directory='node_local' works with a single stage only: with {len(self.stages)} stages, a later "
                f"stage may run on another node than the one holding the earlier stage's job. Use "
                f"job_directory='project' for several stages")
        self.job_directory = job_directory
        self.node_local_project_path = (node_local_project_path(project.path, node_local_root)
                                        if job_directory == "node_local" else None)
        self._worker_project = None  # the node-local project as seen from here, for cleaning database entries
        self.keep_jobs = keep_jobs
        self.project = project
        self.namer = namer
        self.log = log
        resource_dict = resource_dict or {"cores": 1, "run_time_max": 30 * 60}
        chosen = executor_cls is not None
        if not chosen:
            # a partition named by a stage only (e.g. VASP after a relaxation) also means Slurm
            named = _names_a_partition(resource_dict, *(stage.resource_dict for stage in self.stages))
            executor_cls = SlurmClusterExecutor if named else SingleNodeExecutor
        self.executor_cls, self.resource_dict = _resolve_executor(resource_dict, executor_cls)
        if self.executor_cls is SingleNodeExecutor:
            self.log("running candidates locally on this node (SingleNodeExecutor), no Slurm submission"
                     + ("" if chosen else ": no partition is given; name one in resource_dict to submit to Slurm"))
        self.max_cores = max_cores
        self.pysqa_config_directory = pysqa_config_directory
        self.executor = None
        # the Slurm queue's job limit (a SlurmQueue, read when the runner is entered), and the user's jobs in the
        # queue as last counted plus those submitted since (None: not counted yet, or cannot be)
        self.slurm_queue = None
        self._queue_count, self._queue_counted_at = None, 0.0
        self._queue_warnings = set()  # the warnings about the queue limit given already (once each)
        # after Slurm refused a job for its job limit: nothing is submitted until _hold_until; the next wait; when
        # the refusals without a queue job finishing in between began; refused jobs waiting for their other calls
        self._hold_until, self._refusal_wait, self._refused_since = 0.0, REFUSAL_FIRST_WAIT, None
        self._refused = []
        self._stage_seconds = [deque(maxlen=TIMING_WINDOW) for _ in self.stages]
        self._backlog = []  # candidates of the current round waiting for a queue job
        self._children = {}  # candidate -> its own Future, resolved from its queue job's results
        self._jobs = {}      # last stage's executorlib name -> _QueueJob, for the jobs not yet done
        self._job_of = {}    # candidate -> its latest _QueueJob
        # (candidates, seconds on the worker per stage, seconds from submission to done) of every queue job of the
        # round that completed
        self._job_summary = []
        self._round_started = None  # time.monotonic() of the round's first submission
        self._last_progress_read = 0.0
        self._parsed = {}   # base job name -> results parsed on the worker, until extracted
        self._submitted_at = {}  # candidate -> time.monotonic() of its latest submission
        self._attempts = {}  # candidate -> attempts so far (see _task_key)
        self._task_file_warning_given = False
        self._tracebacks_logged = set()  # (type, message) of the worker errors whose traceback was logged
        self._failed_files_reported = False
        self._delete_problems = {}  # base job name -> why the worker could not delete its jobs
        # base names of finished candidates whose jobs the workers did not delete (deletion failed, or
        # the result was loaded here instead); collected over all batches until cleanup_round
        self._leftovers = set()
        if verify_cached_per_round < 0:
            raise ValueError(f"verify_cached_per_round ({verify_cached_per_round}) must not be negative")
        self.verify_cached_per_round = verify_cached_per_round
        self.cache_tolerance = cache_tolerance
        self.result_cache = (None if result_cache is None
                             else ResultCache(result_cache, describe_setup(self.stages, self.chain_stages), log=log))
        self._cache_keys = {}    # candidate -> cache key, for the candidates of the current round
        self._cache_hits = {}    # candidate -> stored results, used instead of calculating it
        self._cache_checks = {}  # candidate -> stored results, calculated again to compare
        self._from_cache = set()  # base job names whose results came from the cache
        self.executor_cache_directory = os.path.abspath(executor_cache_directory)
        self.delete_executor_cache_on_start = delete_executor_cache_on_start
        if delete_executor_cache_on_start:  # fail fast on an unsafe path
            _check_cache_is_safe_to_delete(
                self.executor_cache_directory, [os.getcwd(), getattr(project, "path", None)])

    def _clear_executor_cache(self):
        path = self.executor_cache_directory
        if not os.path.lexists(path):
            return
        try:
            if os.path.islink(path):
                os.unlink(path)
            else:
                shutil.rmtree(path)
        except OSError as error:
            self.log(f"WARNING: could not delete the executorlib cache {path} ({error}); jobs that "
                     f"failed in an earlier run may fail again")
        else:
            self.log(f"deleted the executorlib cache {path} so earlier failures are not reused")

    def __enter__(self):
        # Only one kernel may use (and, on start, delete) this cache: a second start would pull it out
        # from under the first one's running jobs. Taken before anything is deleted.
        self.cache_lock = RunLock(f"{self.executor_cache_directory}.lock",
                                  what=f"the executorlib cache {self.executor_cache_directory}")
        self.cache_lock.acquire()
        try:
            return self._enter()
        except BaseException:
            self.cache_lock.release()
            raise

    @property
    def progress_directory(self):
        """Where the queue jobs write their progress files (`_run_stage_batch`): next to the executorlib cache,
        not inside it, since executorlib searches the whole cache folder before every submission."""
        return self.executor_cache_directory.rstrip("\\/") + "_progress"

    def _clear_progress_files(self):
        """Removes the progress files of earlier jobs (only those: nothing else in the folder is touched)."""
        folder = self.progress_directory
        if not os.path.isdir(folder):
            return
        for name in os.listdir(folder):
            if name.endswith(".progress"):
                try:
                    os.remove(os.path.join(folder, name))
                except OSError:
                    pass

    def _enter(self):
        if self.delete_executor_cache_on_start:
            self._clear_executor_cache()
        self._clear_progress_files()
        os.makedirs(self.progress_directory, exist_ok=True)
        executor_kwargs = {"resource_dict": self.resource_dict,
                           "cache_directory": self.executor_cache_directory}
        if self.executor_cls is SlurmClusterExecutor:
            # executorlib's pysqa-based executor refuses max_cores ("The number of cores cannot
            # be controlled with the pysqa based backend"), so submit() throttles by itself.
            executor_kwargs["pysqa_config_directory"] = self.pysqa_config_directory
            if self.slurm_queue is None:
                self._read_queue_limit()
        else:
            executor_kwargs["max_cores"] = self.max_cores
        self.executor = self.executor_cls(**executor_kwargs).__enter__()
        self._entered = True
        return self

    def _read_queue_limit(self, make_queue=SlurmQueue):
        """Reads the Slurm queue's job limit for the partitions this runner submits to, and logs it."""
        partitions = [d.get("partition") for d in [self.resource_dict] + [s.resource_dict or {} for s in self.stages]]
        self.slurm_queue = make_queue(partitions)
        limit = self.slurm_queue.limit
        if limit is None:
            self.log(f"Slurm job limit per user: {self.slurm_queue.source}; only max_cores limits the jobs in the queue")
            return
        line = (f"Slurm job limit: {limit} jobs per user in the queue ({self.slurm_queue.source}); jobs are submitted "
                f"only while all your jobs in the queue (squeue) stay below it")
        if self._throttled() and self._max_in_flight() * len(self._stage_groups()) > limit:
            line += f", which allows fewer than the {self._max_in_flight()} queue jobs max_cores would"
        self.log(line)

    def _start_fresh_executor(self):
        """Closes the executor and opens a new one, with its cache folder cleared (if
        delete_executor_cache_on_start). Called between rounds: executorlib keeps files and
        bookkeeping for every call it ran, so an executor kept open for a whole search grows with it
        and slows the driver down. Only once every candidate of the round is done."""
        if not getattr(self, "_entered", False):
            return  # not used as a context manager (e.g. a test driving it directly)
        self.executor.__exit__(None, None, None)
        self.executor = None
        self._enter()

    def _throttled(self):
        return self.executor_cls is SlurmClusterExecutor and self.max_cores is not None

    def _stage_resources(self, stage):
        """(the stage's own resources as they go to executorlib, all resources it runs with)."""
        override = {}
        if stage.resource_dict:
            _, override = _resolve_executor(stage.resource_dict, self.executor_cls)
        return override, {**self.resource_dict, **override}

    def _stage_groups(self):
        """The stages as they go to the queue: consecutive stages that run with the same resources form one
        group, run in one call (one Slurm job), so a candidate does not wait in the queue again between them.
        A list of lists of stage indices, e.g. [[0, 1], [2]] for FIRE and CG on one partition, then DFT."""
        groups = []
        for i, stage in enumerate(self.stages):
            if groups and self._stage_resources(self.stages[groups[-1][-1]])[1] == self._stage_resources(stage)[1]:
                groups[-1].append(i)
            else:
                groups.append([i])
        return groups

    def _max_in_flight(self):
        """How many queue jobs may be queued/running at once so their cores stay within max_cores. A job
        calculates one candidate at a time and needs as many cores as its most demanding stage."""
        per_candidate = max([1] + [self._stage_resources(stage)[1].get("cores", 1) for stage in self.stages])
        return max(1, self.max_cores // per_candidate)

    def _timed_job_size(self):
        """Candidates per job from the latest worker times (`job_minutes` of work in the slowest call, at most
        half of a call's run_time_max; a call's time per candidate is that of all its stages together);
        `initial_candidates_per_job` until every stage has been timed."""
        if any(not times for times in self._stage_seconds):
            return self.initial_candidates_per_job
        limits = []
        for stage_indices in self._stage_groups():
            per_candidate = max(sum(float(pd.Series(list(self._stage_seconds[i])).median())
                                    for i in stage_indices), 1e-3)
            limits.append(self.job_minutes * 60 / per_candidate)
            run_time_max = self._stage_resources(self.stages[stage_indices[0]])[1].get("run_time_max")
            if run_time_max:
                limits.append(0.5 * run_time_max / per_candidate)
        return max(1, int(min(limits)))

    def _job_size(self):
        """How many candidates the next queue job gets: `candidates_per_job` if fixed, otherwise the timed size,
        but no more than spreads the waiting candidates over all max_cores places, so the end of a round does
        not wait on a few big jobs while places stay free."""
        if self.candidates_per_job is not None:
            return self.candidates_per_job
        size = self._timed_job_size()
        if self.max_cores is not None:
            size = min(size, -(-len(self._backlog) // self._max_in_flight()))
        return max(1, size)

    def _fill_jobs(self, n_solute):
        """Submits queue jobs for the waiting candidates, as many as max_cores allows (with Slurm; a local
        executor limits itself) and, with Slurm, as the queue's job limit leaves room for. Nothing while waiting
        after a refusal (`_hold_after_refusal`)."""
        if time.monotonic() < self._hold_until:
            return
        limit = self._max_in_flight() if self._throttled() else None
        per_job = len(self._stage_groups())  # one Slurm job per call of a queue job
        while self._backlog and (limit is None or len(self._jobs) < limit):
            room = self._queue_room()
            if room is not None and room < per_job:
                if "full" not in self._queue_warnings:
                    self._queue_warnings.add("full")
                    self.log(f"  the Slurm queue holds {self._queue_count} of your jobs, its limit is "
                             f"{self.slurm_queue.limit}: waiting for room before submitting more")
                break
            size = self._job_size()
            group, self._backlog = self._backlog[:size], self._backlog[size:]
            self._submit_job(group, n_solute)
            if self._queue_count is not None:
                self._queue_count += per_job

    def _queue_room(self):
        """How many more jobs the Slurm queue's job limit leaves room for now, all of the user's jobs counted (the
        count is taken again at most every QUEUE_COUNT_SECONDS; jobs submitted since are added to it). None if
        there is no known limit or the jobs cannot be counted."""
        if self.slurm_queue is None or self.slurm_queue.limit is None:
            return None
        now = time.monotonic()
        if self._queue_count is None or now - self._queue_counted_at >= QUEUE_COUNT_SECONDS:
            count = self.slurm_queue.jobs_in_queue()
            if count is None:
                if "squeue" not in self._queue_warnings:
                    self._queue_warnings.add("squeue")
                    self.log("  WARNING: squeue could not be run, so your jobs in the queue are not counted; only "
                             "max_cores limits them (a job Slurm refuses is still submitted again later)")
                self._queue_count = None
                return None
            # this run's own jobs count even before squeue shows them (executorlib submits in the background)
            self._queue_count = max(count, len(self._jobs) * len(self._stage_groups()))
            self._queue_counted_at = now
        return self.slurm_queue.limit - self._queue_count

    @staticmethod
    def _job_key(entries):
        """executorlib's name for a stage of a queue job, from its candidates' (job name, attempt). One candidate:
        `_task_key`. Several: the first job name, how many more, and a digest of all names and attempts, so a
        job with other candidates or another attempt never gets the name of an earlier one."""
        if len(entries) == 1:
            return PyironRunner._task_key(*entries[0])
        digest = hashlib.md5("\n".join(f"{name}#{attempt}" for name, attempt in entries).encode()).hexdigest()[:10]
        return f"{entries[0][0]}_and{len(entries) - 1}_{digest}"

    def _submit_job(self, group, n_solute):
        """Submits one queue job for the candidates in `group`: one call of `_run_stage_batch` per group of stages
        with the same resources (`_stage_groups`), each waiting on the one before it. Stages that already
        finished (e.g. on a restart) are reused by their stage function rather than recomputed."""
        now = time.monotonic()
        if self._round_started is None:
            self._round_started = now
        names = {}
        for c in group:
            self._submitted_at[c] = now  # the latest (re)submission
            self._attempts[c] = self._attempts.get(c, -1) + 1
            names[c] = self._stage_names(c, n_solute)
        structures = [self.namer.structure_for(c) for c in group]
        keys, progress_files, futures, future = [], [], [], None
        for stage_indices in self._stage_groups():
            last = stage_indices[-1]
            is_last = last == len(self.stages) - 1
            override, resources = self._stage_resources(self.stages[stage_indices[0]])
            key = self._job_key([(names[c][last], self._attempts[c]) for c in group])
            progress_file = os.path.join(self.progress_directory, f"{key}.progress")
            tasks = [([names[c][i] for i in stage_indices], structure,
                      names[c] if is_last and not self.keep_jobs else None)
                     for c, structure in zip(group, structures)]
            steps = [(self.stages[i].job_function, self.stages[i].job_kwargs, self.stages[i].parse_job,
                      self.chain_stages and i > 0) for i in stage_indices]
            # Every call is named (`cache_key`, a key executorlib validates and accepts in both executors), so
            # its files in the executorlib cache are known and can be deleted as soon as the job is done
            # (`_delete_task_files`); only a stage that sets its own resources adds them here.
            call_kwargs = {"resource_dict": {**override, "cache_key": key}, "progress_file": progress_file}
            if self.job_directory == "node_local":
                call_kwargs["final_project_path"] = self.project.path
            future = self.executor.submit(
                _run_stage_batch, steps, self.worker_project_path, tasks, resources.get("cores", 1), future,
                **call_kwargs)
            keys.append(key)
            progress_files.append(progress_file)
            futures.append(future)
        job = _QueueJob(list(group), keys, future, progress_files, now, futures=futures)
        self._jobs[keys[-1]] = job
        for c in group:
            self._job_of[c] = job
        return job

    def _collect_job_results(self, poll_interval):
        """Resolves the candidates' Futures from their queue jobs: from the return value of every job that is
        done, and, at most once per poll_interval, from the progress files of the jobs still running."""
        read_files = time.monotonic() - self._last_progress_read >= poll_interval
        if read_files:
            self._last_progress_read = time.monotonic()
        for key, job in list(self._jobs.items()):
            if job.future.done():
                del self._jobs[key]
                self._finish_job(job)
            elif read_files:
                self._read_job_progress(job)
        self._requeue_refused()

    def _read_job_progress(self, job):
        last = len(job.progress_files) - 1
        for call, path in enumerate(job.progress_files):
            records, job.offsets[path] = read_progress_records(path, job.offsets.get(path, 0))
            for record in records:
                if record[0] == "start":
                    job.started.setdefault(call, set()).add(record[1])
                else:
                    job.done.setdefault(call, set()).add(record[1])
                    if call == last:
                        self._resolve(job, record[1], record[2])

    def _resolve(self, job, index, outcome):
        """Hands one candidate's outcome to its Future (once; a later copy of it, e.g. from the job's return
        value after the progress file, is ignored), and keeps its worker times for sizing the jobs."""
        candidate = job.candidates[index]
        child = self._children.get(candidate)
        if self._job_of.get(candidate) is not job or child is None or child.done():
            return
        kind, value, seconds = outcome
        if kind == "ok" and _split_result(value)[0] == "finished":
            for times, stage_seconds in zip(self._stage_seconds, seconds):
                times.append(stage_seconds)
        try:
            if kind == "error":
                child.set_exception(value)
            else:
                child.set_result(value)
        except InvalidStateError:
            pass

    def _finish_job(self, job):
        """The job is done: every candidate of it gets its outcome. If the job itself failed (time limit, node
        failure, ...), the candidates it had finished keep their results (from the progress file), the ones it
        was working on get the job's error, and the ones it had not started yet are submitted again without
        counting as failed (`JobEndedBeforeItStarted`). Without any progress record to tell them apart, every
        unfinished candidate gets the error. A job Slurm refused for its job limit never ran: its candidates are
        queued again instead (`_requeue_refused`)."""
        refused = _refusal_of(job)
        if refused is not None:
            self._refused.append((job, refused))
            return
        self._refusal_wait, self._refused_since = REFUSAL_FIRST_WAIT, None  # a job got through: Slurm takes jobs
        error = job.future.exception()
        failed = error is not None
        if error is None:
            outcomes = job.future.result()
            for i, outcome in enumerate(outcomes):
                self._resolve(job, i, outcome)
            failed = any(o[0] != "ok" or _split_result(o[1])[0] != "finished" for o in outcomes)
            totals = [sum(o[2][s] for o in outcomes if len(o[2]) > s) for s in range(len(self.stages))]
            self._job_summary.append((len(job.candidates), totals, time.monotonic() - job.submitted_at))
        else:
            self._read_job_progress(job)
            running = set().union(*[job.started.get(s, set()) - job.done.get(s, set())
                                    for s in range(len(job.keys))])
            unfinished = [i for i, c in enumerate(job.candidates)
                          if self._job_of.get(c) is job and c in self._children and not self._children[c].done()]
            if running and len(unfinished) > len(running & set(unfinished)):
                self.log(f"  queue job {job.keys[-1]} ended early ({type(error).__name__}: {error}): "
                         f"{len(running & set(unfinished))} candidate(s) it was running count as failed, "
                         f"{len(set(unfinished) - running)} it had not started are submitted again")
            for i in unfinished:
                if running and i not in running:
                    reason = JobEndedBeforeItStarted(f"its queue job ended before it started ({error})")
                    self._resolve(job, i, ("error", reason, []))
                else:
                    self._resolve(job, i, ("error", error, []))
        # before any restart, so it really runs again; a failed job's files are kept aside for inspection
        self._delete_task_files(job.keys, keep=failed)
        for path in job.progress_files:
            try:
                os.remove(path)
            except OSError:
                pass

    def _requeue_refused(self):
        """Puts the candidates of every job Slurm refused back at the front of the queue, without an error, so
        they do not count as failed. Only once every call of the job is done: when a later call was refused, an
        earlier one may still be queued or running, and must finish before the candidates are submitted again
        (they then reuse its finished stage jobs instead of running it a second time)."""
        waiting = []
        for job, error in self._refused:
            if not all(f.done() for f in job.futures):
                waiting.append((job, error))
                continue
            candidates = [c for c in job.candidates
                          if self._job_of.get(c) is job and c in self._children and not self._children[c].done()]
            for c in candidates:
                self._job_of.pop(c, None)
            self._backlog[:0] = candidates
            self._delete_task_files(job.keys, keep=False)  # only Slurm's refusal is in them
            for path in job.progress_files:
                try:
                    os.remove(path)
                except OSError:
                    pass
            self._hold_after_refusal(error, len(candidates))
        self._refused = waiting

    def _hold_after_refusal(self, error, n_candidates):
        """After a refusal for the job limit: nothing is submitted for a while, longer with every refusal in a row,
        and the queue is counted again before the next submission. Raises once Slurm has refused jobs for
        REFUSAL_GIVE_UP_SECONDS without any queue job getting through in between."""
        now = time.monotonic()
        reason = refusal_reason(error)
        if self._refused_since is None:
            self._refused_since = now
        elif now - self._refused_since > REFUSAL_GIVE_UP_SECONDS:
            limit = self.slurm_queue.limit if self.slurm_queue is not None else None
            raise RuntimeError(
                f"Slurm has refused every job for {_duration(REFUSAL_GIVE_UP_SECONDS)} because of a job limit "
                f"({reason}; the limit read for this run: {limit if limit is not None else 'unknown'}). Make room "
                f"in the queue (squeue -u $USER shows your jobs) or lower max_cores, then resume the search: the "
                f"results finished so far are kept.")
        self._queue_count = None  # counted again before the next submission
        if now < self._hold_until:
            return  # one of several jobs refused together: already waiting
        self._hold_until = now + self._refusal_wait
        self.log(f"  Slurm refused a queue job because of a job limit ({reason}): its {n_candidates} candidate(s) "
                 f"go back in line, not counted as a restart; nothing is submitted for {self._refusal_wait:g} s")
        self._refusal_wait = min(2 * self._refusal_wait, REFUSAL_MAX_WAIT)

    def _log_jobs(self, n_solute):
        """One log line on the round's queue jobs: how many, their sizes, and the longest time a call of one (its
        stages together) took on the worker against its run_time_max (a warning above half of it: a job that hits
        the limit loses the candidate it was working on), then one line on how well the queue was used
        (`_log_queue_use`)."""
        summary, self._job_summary = self._job_summary, []
        started, self._round_started = self._round_started, None
        if not summary:
            return
        sizes = [n for n, _, _ in summary]
        groups = self._stage_groups()
        limits = [self._stage_resources(self.stages[g[0]])[1].get("run_time_max") for g in groups]
        longest = [max(sum(totals[s] for s in g) for _, totals, _ in summary) for g in groups]
        worst = max(range(len(groups)), key=lambda s: longest[s] / limits[s] if limits[s] else 0)
        mode = (f"candidates_per_job={self.candidates_per_job}" if self.candidates_per_job is not None
                else f"sized for job_minutes={self.job_minutes:g}")
        self.log(f"  n_solute={n_solute}: {len(summary)} queue job(s) of {min(sizes)}-{max(sizes)} candidate(s) "
                 f"({mode}); longest on the worker {longest[worst] / 60:.1f} min"
                 + (f" of run_time_max={limits[worst] / 60:.0f} min" if limits[worst] else ""))
        if limits[worst] and longest[worst] > 0.5 * limits[worst]:
            self.log(f"  WARNING: a queue job took more than half of run_time_max; one that reaches it loses the "
                     f"candidate it is working on. Raise run_time_max"
                     + (" or lower candidates_per_job" if self.candidates_per_job is not None else ""))
        self._log_queue_use(n_solute, summary, started)

    def _log_queue_use(self, n_solute, summary, started):
        """How well the round used the queue, from its completed queue jobs:

        - places busy calculating: their time on the worker against (places x the round's time from its first
          submission until now). A place is one queue job running at a time (`_max_in_flight`); not shown
          without max_cores. Jobs that failed are not counted, so a round with failures reads a little low.
        - waiting in the queue and starting up, per job: its time from submission to done minus its time on
          the worker (every stage). Waiting behind the other candidates of the same job is not in it.
        """
        waits = [max(0.0, elapsed - sum(totals)) for _, totals, elapsed in summary]
        parts = []
        if self.max_cores is not None and started is not None:
            wall = time.monotonic() - started
            places = self._max_in_flight()
            busy = sum(sum(totals) for _, totals, _ in summary)
            if wall > 0:
                parts.append(f"places busy calculating {100 * busy / (places * wall):.0f} % of the round's "
                             f"{_duration(wall)} ({places} place(s))")
        parts.append(f"waiting in the queue and starting up: median {_duration(float(pd.Series(waits).median()))} "
                     f"per job, longest {_duration(max(waits))}")
        self.log(f"  n_solute={n_solute}: " + "; ".join(parts))

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return self.executor.__exit__(exc_type, exc_value, traceback)
        finally:
            self.cache_lock.release()

    def _stage_names(self, candidate, n_solute):
        base_name, _ = self.namer.name_for(candidate, n_solute)
        return stage_job_names(base_name, len(self.stages))

    @property
    def parse_job(self):
        """The reader of the last stage, whose result is the candidate's."""
        return self.stages[-1].parse_job

    def final_job_name(self, base_name):
        """The job of a candidate's last stage: `base_name` itself with one stage, `<base_name>_s<n>` with n."""
        return stage_job_names(base_name, len(self.stages))[-1]

    def load_result_here(self, candidate, base_name):
        """A finished candidate's parsed results, read in the notebook from its jobs (when the result from the
        worker did not arrive), or None if the last stage's job is gone. Matches what the worker returns:
        the constructed structure as initial_structure, and every stage's energy."""
        names = stage_job_names(base_name, len(self.stages))
        job = self.project.load(names[-1])
        if job is None:
            return None
        info = dict(self.parse_job(job))
        if len(self.stages) > 1:
            energies = []
            for stage, name in zip(self.stages[:-1], names[:-1]):
                earlier = self.project.load(name)
                energies.append(None if earlier is None else stage.parse_job(earlier).get("energy"))
            info["stage_energies"] = energies + [info.get("energy")]
            if self.chain_stages:
                info["initial_structure"] = self.namer.structure_for(candidate)
        return info

    TASK_FILE_SUFFIXES = ("_i.h5", "_o.h5", "_r.h5")  # executorlib's input, output and running-output files

    def _log_worker_traceback(self, error):
        """The worker's traceback of a failure (see `_run_stage`), once per distinct error and round."""
        details = getattr(error, "worker_traceback", None)
        key = (type(error).__name__, str(error))
        if not details or key in self._tracebacks_logged:
            return
        self._tracebacks_logged.add(key)
        indented = "\n".join(f"      {line}" for line in details.rstrip().splitlines())
        self.log(f"    traceback on the worker (shown once for this error; later ones only by name):\n{indented}")

    @staticmethod
    def _task_key(job_name, attempt):
        """executorlib's name for one attempt of one stage: the job name, plus `_r<n>` for the n-th restart.
        A restart must never reuse the name of the attempt that just failed: executorlib forgets a finished
        call only at its next internal refresh, and a call submitted under that name before then is taken
        as a duplicate of it and never runs, so the round would wait for it forever. The pyiron job keeps
        its name, so results and reuse are unaffected."""
        return job_name if attempt == 0 else f"{job_name}_r{attempt}"

    def _delete_task_files(self, keys, keep=False):
        """Deletes the executorlib cache files of a queue job that is done (every stage: a later stage reads
        the output file of the one before, so only once the last is done). Two reasons. executorlib checks
        for an existing result before every submission by walking the whole cache folder, so a folder that
        keeps every finished call of a round makes each submission slower than the one before. And it
        returns a stored result instead of running a call again, so a restart after a failure would only
        get the failure back."""
        for name in keys:
            stem = os.path.join(self.executor_cache_directory, name)
            try:
                if keep:  # a failure: moved out of the cache (so a restart runs again), for inspection
                    self._keep_failed_task_files(name, stem)
                    continue
                for suffix in self.TASK_FILE_SUFFIXES:
                    if os.path.exists(stem + suffix):
                        os.remove(stem + suffix)
                if os.path.isdir(stem):  # the queue job's working directory (script, Slurm output)
                    shutil.rmtree(stem)
            except OSError as error:  # a left-over file only costs speed; the folder is cleared every round
                if not self._task_file_warning_given:
                    self.log(f"  WARNING: could not delete the executorlib files of {name} ({error}); they are "
                             f"removed with the cache folder at the end of the round")
                    self._task_file_warning_given = True

    @property
    def failed_task_directory(self):
        """Where the executorlib files of failed tasks are kept: next to the cache, not inside it, since
        executorlib searches the whole cache folder before every submission."""
        return self.executor_cache_directory.rstrip("\\/") + "_failed"

    def _keep_failed_task_files(self, name, stem):
        paths = [stem + suffix for suffix in self.TASK_FILE_SUFFIXES if os.path.exists(stem + suffix)]
        if os.path.isdir(stem):
            paths.append(stem)
        if not paths:
            return
        target = os.path.join(self.failed_task_directory, f"{name}_{time.strftime('%Y%m%d-%H%M%S')}")
        counter = 1
        while os.path.exists(target):
            target = f"{target.rsplit('#', 1)[0]}#{counter}"
            counter += 1
        os.makedirs(target)
        for path in paths:
            shutil.move(path, os.path.join(target, os.path.basename(path)))
        if not self._failed_files_reported:
            self.log(f"  kept the executorlib files of failed task(s) for inspection in {self.failed_task_directory} "
                     f"(Slurm output and input/output files, one folder per failure; delete them when done)")
            self._failed_files_reported = True

    def submit(self, candidates, n_solute):
        """Returns {candidate: Future of its results}. The candidates are calculated in queue jobs of several
        candidates each (see candidates_per_job, job_minutes); with Slurm only as many jobs as max_cores allows
        are submitted now, and wait_for_completion submits the rest as earlier ones finish, so a round never
        floods the queue."""
        candidates = list(candidates)
        self._parsed = {}
        self._delete_problems = {}
        self._attempts = {}
        candidates = self._use_result_cache(candidates, n_solute)
        os.makedirs(self.progress_directory, exist_ok=True)
        self._children = {c: Future() for c in candidates}
        self._job_of = {}
        self._backlog = list(candidates)
        self._queue_warnings.discard("full")  # said again in a round the queue is full in
        if candidates:
            if self.candidates_per_job is not None:
                size = f"{self.candidates_per_job} candidate(s) per queue job (candidates_per_job)"
            elif any(not times for times in self._stage_seconds):
                size = (f"queue jobs of up to {self.initial_candidates_per_job} candidate(s) until the first are "
                        f"timed, then sized for job_minutes={self.job_minutes:g}")
            else:
                size = f"queue jobs of up to {self._timed_job_size()} candidate(s) (sized for job_minutes={self.job_minutes:g})"
            self.log(f"  calculating {len(candidates)} candidate(s) of n_solute={n_solute} in {size}")
        self._fill_jobs(n_solute)
        return dict(self._children)

    def _use_result_cache(self, candidates, n_solute):
        """Looks the candidates up in the result cache. Returns those to calculate: the ones not found,
        plus up to `verify_cached_per_round` found ones that are calculated again as a check."""
        self._cache_keys, self._cache_hits, self._cache_checks, self._from_cache = {}, {}, {}, set()
        if self.result_cache is None or not candidates:
            return candidates
        self._cache_keys = {c: structure_key(self.namer.structure_for(c)) for c in candidates}
        stored = self.result_cache.get_many(self._cache_keys.values())
        found = [c for c in candidates if self._cache_keys[c] in stored]
        checked = sorted(found, key=lambda c: self._cache_keys[c])[:self.verify_cached_per_round]
        self._cache_checks = {c: stored[self._cache_keys[c]] for c in checked}
        self._cache_hits = {c: stored[self._cache_keys[c]] for c in found if c not in self._cache_checks}
        to_calculate = [c for c in candidates if c not in self._cache_hits]
        self.log(f"  result cache: {len(found)} of {len(candidates)} candidate(s) of n_solute={n_solute} already "
                 f"calculated; reusing {len(self._cache_hits)}, calculating {len(to_calculate)}"
                 + (f" ({len(checked)} of them again, to check the cache)" if checked else ""))
        return to_calculate

    def restart(self, candidate, n_solute):
        """Queues the candidate again (ahead of the others waiting) and returns its new Future; it goes into the
        next queue job submitted, together with other candidates."""
        self._children[candidate] = Future()
        self._job_of.pop(candidate, None)
        self._backlog.insert(0, candidate)
        return self._children[candidate]

    def submit_attempt(self, candidate, n_solute, attempt):
        """Submits attempt number `attempt` (0, 1, ...) of one candidate as a queue job of its own and returns it,
        for a caller that counts the attempts itself and keeps that count across kernel restarts
        (`autodpd.odyssey.dft_stage.DftVerifier`). An attempt always gets the same executorlib name
        (`_task_key`), so the same attempt submitted again after a kernel restart, with the executorlib cache
        kept, re-attaches to its Slurm job or its stored result instead of running a second time, and a new
        attempt is really run. The job is not watched by `wait_for_completion`: once `job.future.done()`,
        read it with `attempt_outcome`."""
        os.makedirs(self.progress_directory, exist_ok=True)
        self._attempts[candidate] = attempt - 1  # _submit_job counts it up to `attempt`
        job = self._submit_job([candidate], n_solute)
        del self._jobs[job.keys[-1]]
        self._job_of.pop(candidate, None)
        return job

    def attempt_outcome(self, job):
        """(status, parsed results or None) of a done job from `submit_attempt`; raises the error it ended
        with (the worker traceback attached, see `_run_stage`)."""
        for path in job.progress_files:
            try:
                os.remove(path)
            except OSError:
                pass
        error = job.future.exception()
        if error is None:
            kind, value, _ = job.future.result()[0]
            if kind == "ok":
                status, parsed, _ = _split_result(value)
                return status, parsed
            error = value
        raise error

    def wait_for_completion(self, candidates, n_solute, futures, poll_interval=60, max_restarts=3,
                            on_result=None, no_output_grace=NO_OUTPUT_GRACE_SECONDS):
        """Waits for every candidate, restarting failures. `on_result(candidate, parsed)`, if given,
        is called as soon as a candidate's parsed results arrive, so the caller can save them
        while the rest of the round is still running.

        `no_output_grace` : seconds to wait before restarting a candidate whose queue job executorlib
            reports as "terminated without producing output". That message can be a false alarm: the
            job finished and wrote its result file, but this node does not see the file yet (a network
            filesystem caching a missing file), so a restart right away can hit the same lag again. A
            real timeout, out-of-memory kill or cancellation gives the same message; such a candidate
            is restarted after the pause and counts towards `max_restarts` like any other failure."""
        job_name_map = {c: self.namer.name_for(c, n_solute)[0] for c in candidates}
        pending = dict(futures)
        restart_counts, permanently_failed = {}, set()
        status_by_name = {}
        delayed = {}  # candidate -> time (time.monotonic) from which it may be restarted
        bar = self._progress_bar(len(candidates), n_solute, poll_interval)
        last_status = time.monotonic()
        for c in candidates:  # results taken from the result cache are done already
            info = self._cache_hits.get(c)
            if info is None:
                continue
            info = {**info, "turnaround_seconds": None}  # not run in this round
            jn = job_name_map[c]
            self._parsed[jn] = info
            self._from_cache.add(jn)
            status_by_name[jn] = "finished"
            if on_result is not None:
                on_result(c, info)

        def restart_if_allowed(c):
            jn = job_name_map[c]
            restart_counts[jn] = restart_counts.get(jn, 0) + 1
            if restart_counts[jn] > max_restarts:
                permanently_failed.add(jn)
                self.log(f"  {jn}: exceeded max_restarts ({max_restarts}), giving up on it")
                return
            self.log(f"  restarting {jn} (attempt {restart_counts[jn]})")
            pending[c] = self.restart(c, n_solute)

        try:
            while pending or self._backlog or delayed:
                for c in [c for c, due in delayed.items() if due <= time.monotonic()]:
                    del delayed[c]
                    restart_if_allowed(c)
                if self._backlog:
                    self._fill_jobs(n_solute)
                timeout = poll_interval
                if delayed:
                    timeout = max(0.0, min(timeout, min(delayed.values()) - time.monotonic()))
                if self._backlog and self._hold_until > time.monotonic():  # submit again once the hold ends
                    timeout = max(0.0, min(timeout, self._hold_until - time.monotonic()))
                if any(f.done() for f in pending.values()):
                    timeout = 0.0  # resolved from a progress file: handle it now
                # Return as soon as ANY queue job finishes (not after all of them), so a freed place is filled
                # from the backlog at once instead of up to `poll_interval` later. Refused jobs whose other calls
                # are still running are watched too.
                waitables = ([job.future for job in self._jobs.values()]
                             + [f for job, _ in self._refused for f in job.futures if not f.done()])
                waitables = waitables or list(pending.values())
                if waitables:
                    wait_futures(waitables, timeout=timeout, return_when=FIRST_COMPLETED)
                else:
                    time.sleep(timeout)  # only candidates waiting to be restarted are left
                self._collect_job_results(poll_interval)

                to_restart = []
                for c, fut in list(pending.items()):
                    if not fut.done():
                        continue
                    jn = job_name_map[c]
                    error = fut.exception()
                    if isinstance(error, DifferentCalculationError):  # the same for every restart: stop here
                        raise error
                    if isinstance(error, JobEndedBeforeItStarted):  # not its failure: queued again, not counted
                        pending[c] = self.restart(c, n_solute)
                        continue
                    if error is None:
                        status, parsed, delete_problem = _split_result(fut.result())
                        if isinstance(parsed, dict) and c in self._submitted_at:
                            # submission to result: queueing, start-up and file transfer on top of run_seconds
                            parsed = {**parsed, "turnaround_seconds": time.monotonic() - self._submitted_at[c]}
                        if parsed is not None:
                            self._parsed[jn] = parsed
                            if status == "finished" and on_result is not None:
                                on_result(c, parsed)
                        if delete_problem:
                            self._delete_problems[jn] = delete_problem
                            self._leftovers.add(jn)
                    else:
                        status = "aborted"
                        self.log(f"  {jn}: {type(error).__name__}: {error}")
                        self._log_worker_traceback(error)
                    status_by_name[jn] = status
                    del pending[c]
                    if status != "finished":
                        if jn not in permanently_failed:
                            if error is not None and no_output_grace > 0 and NO_OUTPUT_MESSAGE in str(error):
                                self.log(f"  {jn}: waiting {no_output_grace:g} s before restarting it (its result "
                                         f"file may just not be visible here yet)")
                                delayed[c] = time.monotonic() + no_output_grace
                            else:
                                to_restart.append(c)

                for c in to_restart:
                    restart_if_allowed(c)

                # after the restarts, so a candidate given up on just now is already counted
                n_pending = len(pending) + len(delayed)  # waiting in the backlog included
                self._show_progress(bar, status_by_name, permanently_failed, n_pending)
                if time.monotonic() - last_status >= poll_interval:
                    self._log_status(n_solute, status_by_name, n_pending, len(candidates))
                    last_status = time.monotonic()
        finally:
            bar.close()
        self._log_status(n_solute, status_by_name, 0, len(candidates))
        self._log_jobs(n_solute)
        return status_by_name, job_name_map

    @staticmethod
    def _progress_bar(total, n_solute, poll_interval):
        """A progress bar for one round. In a notebook or terminal it updates in place; without
        either (a batch job writing to a file) it refreshes at most once per poll_interval, so it
        does not add a line per finished candidate."""
        interactive = progress_bar.__module__.startswith("tqdm.notebook") or sys.stderr.isatty()
        return progress_bar(total=total, desc=f"n_solute={n_solute}", unit="cand", leave=True,
                            mininterval=0.1 if interactive else max(poll_interval, 1))

    @staticmethod
    def _show_progress(bar, status_by_name, permanently_failed, n_pending):
        """Moves the bar to the candidates that are done (finished, or given up on) and shows the
        aborted / given-up / pending counts next to it."""
        done = sum(1 for s in status_by_name.values() if s == "finished") + len(permanently_failed)
        if done > bar.n:
            bar.update(done - bar.n)
        aborted = sum(1 for s in status_by_name.values() if s != "finished")
        bar.set_postfix(aborted=aborted, gave_up=len(permanently_failed), pending=n_pending, refresh=False)

    def _log_status(self, n_solute, status_by_name, n_pending, total):
        """The round's counts as one line in the log FILE only (the progress bar shows them on
        screen). A `log` that is not a Logger (e.g. plain print) has no file, so nothing is written."""
        if not isinstance(self.log, Logger):
            return
        finished = sum(1 for s in status_by_name.values() if s == "finished")
        aborted = sum(1 for s in status_by_name.values() if s != "finished")
        self.log(f"n_solute={n_solute}   finished: {finished}   aborted: {aborted}   pending: {n_pending}   "
                 f"total: {total}", echo=False)

    def result_row(self, candidate, n_solute, info, sites, base_name=None):
        """One row of the results table from a candidate's parsed results. `base_name` is the
        candidate's job name (before any stage suffix) when the caller already has it."""
        site_tuple = tuple(sorted(candidate))
        if base_name is None:
            base_name, _ = self.namer.name_for(candidate, n_solute)
        return {
            "Energy": info["energy"],
            "Initial_structure": info["initial_structure"],
            "Final_structure": info["final_structure"],
            # Everything below is kept in the results table (not just in the job) so it
            # survives keep_jobs=False; None where the engine didn't report that quantity.
            "Forces": info.get("forces"),
            "Pressure_tensor": info.get("pressures"),
            "n_ionic_steps": info.get("n_ionic_steps"),
            "Job_name": self.final_job_name(base_name),
            "Site_labels": "_".join(sites[i] for i in site_tuple),
            "Site_indices": site_tuple,
            "n_solute": n_solute,
            "From_cache": base_name in self._from_cache,
            # seconds on the worker (calculation + parsing) and from submission to result (adds queueing,
            # start-up, file transfer and the wait behind the other candidates of its queue job); None where
            # not measured (cached, or loaded in the notebook)
            "Run_seconds": info.get("run_seconds"),
            "Turnaround_seconds": info.get("turnaround_seconds"),
            **self._stage_energy_columns(info),
            **(info.get("extras") or {}),  # columns only this engine has (e.g. VASP's magnetic moments)
        }

    def _stage_energy_columns(self, info):
        """`Energy_s1`, `Energy_s2`, ...: every stage's energy, with several stages (None where unknown, e.g. a
        result from the cache stored before stage energies were kept)."""
        if len(self.stages) == 1:
            return {}
        energies = list(info.get("stage_energies") or [])
        energies += [None] * (len(self.stages) - len(energies))
        return {f"Energy_s{i}": e for i, e in enumerate(energies[:len(self.stages)], start=1)}

    @staticmethod
    def info_from_row(row):
        """The parsed results a row of the results table was made from (the inverse of `result_row`)."""
        info = {"energy": row["Energy"], "initial_structure": row["Initial_structure"],
                "final_structure": row["Final_structure"], "forces": row.get("Forces"),
                "pressures": row.get("Pressure_tensor"), "n_ionic_steps": row.get("n_ionic_steps")}
        stage_columns = sorted((int(k[len("Energy_s"):]), k) for k in row.keys()
                               if k.startswith("Energy_s") and k[len("Energy_s"):].isdigit())
        if stage_columns:
            info["stage_energies"] = [row[k] for _, k in stage_columns]
        return info

    def import_into_result_cache(self, results):
        """Adds the rows of an earlier run's results table to this runner's result cache, e.g. runs made
        before the cache existed. Only import results of the same calculation setup (potential,
        minimization options, machine): the cache files them under this runner's setup. The per-round
        check (`verify_cached_per_round`) catches results that do not reproduce. Returns how many were
        added."""
        if self.result_cache is None:
            raise ValueError("this runner has no result_cache to import into")
        new, skipped = {}, 0
        for _, row in results.iterrows():
            structure = row.get("Initial_structure")
            if structure is None or not hasattr(structure, "positions"):
                skipped += 1
                continue
            new[structure_key(structure)] = self.info_from_row(row)
        added = self.result_cache.add_many(new)
        self.log(f"imported {added} result(s) into the result cache {self.result_cache.path} "
                 f"({len(new) - added} already in it" + (f", {skipped} without an initial structure" if skipped else "")
                 + ")")
        return added

    def extract_round_results(self, candidates, n_solute, status_by_name, job_name_map, sites):
        started = time.perf_counter()
        rows, loaded_here = [], 0
        calculated = {}  # candidate -> parsed results, for the ones calculated in this round
        for c in tqdm(candidates):
            jn = job_name_map[c]
            if status_by_name.get(jn) != "finished":
                continue
            info = self._parsed.pop(jn, None)
            if info is None:  # not parsed on a worker (e.g. its result was lost): load it here
                info = self.load_result_here(c, jn)
                if info is None:  # only possible if a worker deleted it (keep_jobs=False)
                    self.log(f"  WARNING: {jn} finished but its result was lost and its job is "
                             f"already deleted; it is missing from this round")
                    continue
                loaded_here += 1
                self._leftovers.add(jn)  # parsed here, so no worker deleted its jobs
            rows.append(self.result_row(c, n_solute, info, sites, base_name=jn))
            calculated[c] = info
        self.log(f"  extracted {len(rows)} result(s) in {time.perf_counter() - started:.1f} s "
                 f"({len(rows) - loaded_here - len(self._from_cache)} parsed on the workers, {loaded_here} "
                 f"loaded here" + (f", {len(self._from_cache)} from the result cache" if self._from_cache else "")
                 + ")")
        self._store_in_result_cache(calculated, job_name_map)
        self._log_timing(rows)
        if self._delete_problems:
            first = next(iter(self._delete_problems.values()))
            self.log(f"  WARNING: workers could not delete the jobs of {len(self._delete_problems)} "
                     f"candidate(s) (first: {first}); cleanup_round retries them")
        return pd.DataFrame(rows)

    def _log_timing(self, rows):
        """One log line with the median time a calculation took on the worker. (Its time from submission to
        result, `Turnaround_seconds`, also holds the wait behind the other candidates of its queue job, so it is
        not a measure of overhead; `_log_queue_use` logs that per job.)"""
        timed = [r["Run_seconds"] for r in rows if r.get("Run_seconds") is not None]
        if not timed:
            return
        self.log(f"  time per candidate (median of {len(timed)}): {float(pd.Series(timed).median()):.1f} s on "
                 f"the worker")

    def _store_in_result_cache(self, calculated, job_name_map):
        """Compares the candidates calculated again as a check with their cached results (raises if one
        differs by more than `cache_tolerance`), then adds this round's new results to the cache."""
        if self.result_cache is None:
            return
        calculated = {c: info for c, info in calculated.items() if job_name_map[c] not in self._from_cache}
        mismatches = []
        for c, cached in self._cache_checks.items():
            if c in calculated:
                difference = calculated[c]["energy"] - cached["energy"]
                if abs(difference) > self.cache_tolerance:
                    mismatches.append(f"{job_name_map[c]}: cached {cached['energy']:.6f} eV, now "
                                      f"{calculated[c]['energy']:.6f} eV")
        if mismatches:
            raise RuntimeError(
                f"the result cache {self.result_cache.path} does not reproduce: {len(mismatches)} of "
                f"{len(self._cache_checks)} rechecked result(s) differ by more than {self.cache_tolerance} eV "
                f"(first: {mismatches[0]}). Its results come from a different setup than this run, e.g. another "
                f"machine or a changed model file behind the same path. Use another result_cache path for "
                f"this setup. This round's results are saved; resume once the cache path is fixed.")
        if self._cache_checks:
            self.log(f"  result cache check: {sum(c in calculated for c in self._cache_checks)} cached "
                     f"result(s) recalculated, all within {self.cache_tolerance} eV")
        new = {self._cache_keys.get(c) or structure_key(info["initial_structure"]): info
               for c, info in calculated.items() if c not in self._cache_checks}
        added = self.result_cache.add_many(new)
        if added:
            self.log(f"  added {added} result(s) to the result cache ({len(self.result_cache)} in it now)")

    def cleanup_round(self, candidates, status_by_name, job_name_map):
        """The round is over and its results are safely on disk: deletes what is left of its finished
        jobs (`_remove_leftovers`), drops what the runner kept of the round, and starts a fresh
        executor for the next one (`_start_fresh_executor`)."""
        self._remove_leftovers(candidates, status_by_name, job_name_map)
        self._parsed, self._delete_problems, self._backlog, self._submitted_at = {}, {}, [], {}
        self._attempts, self._children, self._jobs, self._job_of, self._job_summary = {}, {}, {}, {}, []
        self._round_started = None
        self._tracebacks_logged, self._failed_files_reported = set(), False
        self._cache_keys, self._cache_hits, self._cache_checks, self._from_cache = {}, {}, {}, set()
        self._start_fresh_executor()

    def _remove_leftovers(self, candidates, status_by_name, job_name_map):
        """Deletes what is left of the finished candidates' jobs (HDF5 + working directory, every
        stage) when keep_jobs=False. Call only once the round's extracted results are safely on disk.

        The workers normally delete their own jobs right after parsing them. The only finished
        candidates whose jobs remain are those whose deletion failed on the worker and those whose
        result had to be loaded here; the runner recorded both, so they are removed by name and the
        project is never listed (which is slow for a large project). Aborted/incomplete candidates
        are always kept, so failures stay inspectable."""
        leftovers, self._leftovers = self._leftovers, set()
        if self.keep_jobs:
            return
        finished = {job_name_map[c] for c in candidates if status_by_name.get(job_name_map[c]) == "finished"}
        leftovers &= finished
        if not leftovers:
            self.log("  keep_jobs=False: the workers already deleted this round's finished jobs "
                     "(results kept in the table)")
            return
        started = time.perf_counter()
        removed = 0
        lookup_seconds = remove_seconds = 0.0
        for base in sorted(leftovers):
            for name in stage_job_names(base, len(self.stages)):
                lookup, remove, found = self._remove_one(name)
                lookup_seconds += lookup
                remove_seconds += remove
                removed += found
        self.log(f"  keep_jobs=False: removed {removed} leftover finished job(s) of {len(leftovers)} candidate(s) "
                 f"here in {time.perf_counter() - started:.1f} s (results kept in the table)")
        if removed:
            self.log(f"  removal timing: database lookup {lookup_seconds:.1f} s ({lookup_seconds / removed:.3f} s/job), "
                     f"file + database removal {remove_seconds:.1f} s ({remove_seconds / removed:.3f} s/job)")

    def final_cleanup(self, results):
        """End-of-search check (keep_jobs=False): for every finished candidate in the results table,
        removes any job folder or HDF5 file still on disk, and its database entry if one is left.
        Catches what the per-round cleanup cannot see, e.g. files that stayed behind although the
        database says the job is gone. Only finished candidates are in the table, so aborted jobs
        are never touched. Returns the number of job names that had something left."""
        if self.keep_jobs or results is None or len(results) == 0:
            return 0
        jobs_project = self._jobs_project()
        project_path = str(jobs_project.path)
        # One query for the whole project instead of one `inspect` per job: `inspect` logs a pyiron
        # WARNING for every name that is not in the database, which with keep_jobs=False is all of them.
        in_database_names = job_names_in_database(jobs_project)
        cleaned = 0
        for site_indices, n_solute in zip(results["Site_indices"], results["n_solute"]):
            base, _ = self.namer.name_for(frozenset(site_indices), n_solute)
            for name in stage_job_names(base, len(self.stages)):
                h5_file = os.path.join(project_path, f"{name}.h5")
                job_folder = os.path.join(project_path, f"{name}_hdf5")
                in_database = name in in_database_names
                if not (in_database or os.path.exists(h5_file) or os.path.exists(job_folder)):
                    continue
                if in_database:
                    self._remove_one(name)
                for path in (job_folder, h5_file):
                    try:
                        if os.path.isdir(path):
                            shutil.rmtree(path)
                        elif os.path.exists(path):
                            os.remove(path)
                    except OSError as error:
                        self.log(f"  WARNING: could not remove {path} ({error})")
                cleaned += 1
        self.log(f"  keep_jobs=False: end-of-search check found {cleaned} job(s) with files or database entries "
                 f"left over" + (", removed them" if cleaned else ""))
        return cleaned

    @property
    def worker_project_path(self):
        """The project path the workers write their jobs to: `project`, or the node-local one."""
        return self.node_local_project_path or self.project.path

    def _jobs_project(self):
        """The project the jobs' database entries belong to: `project`, or in node-local mode the node-local
        project (its files are on the compute nodes, so only database entries can be cleaned from here)."""
        if self.job_directory != "node_local":
            return self.project
        if self._worker_project is None:
            self._worker_project = type(self.project)(self.worker_project_path)
        return self._worker_project

    def _remove_one(self, name):
        """Removes one job the way Project.remove_job does, timing the database lookup apart from
        the removal itself. Returns (lookup seconds, removal seconds, 1 if the job existed else 0)."""
        project = self._jobs_project()
        if not hasattr(project, "inspect"):
            started = time.perf_counter()
            note = remove_job_even_if_damaged(project, name)
            if note:
                self.log(f"  WARNING: {note}")
            return 0.0, time.perf_counter() - started, 1
        started = time.perf_counter()
        damage = None
        try:
            job = project.inspect(name)
        except DAMAGED_HDF5_ERRORS as error:
            job, damage = None, error
        lookup = time.perf_counter() - started
        if job is None and damage is None:
            return lookup, 0.0, 0
        started = time.perf_counter()
        if damage is None:
            try:
                job.remove()
            except DAMAGED_HDF5_ERRORS as error:  # incl. an HDF5 file that is already gone
                damage = error
        if damage is not None:
            on_disk = delete_job_directly(project, name)
            if on_disk:  # a file that is merely gone (the database row outlived it) is no news
                self.log(f"  WARNING: job {name} could not be removed normally, its HDF5 file is damaged "
                         f"({type(damage).__name__}: {damage}); deleted its files and database entry directly")
        return lookup, time.perf_counter() - started, 1
