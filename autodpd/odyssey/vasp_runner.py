"""VASP as another engine for `PyironRunner`: a stage function that runs a VASP relaxation and continues an
unfinished one, a reader for the result, and `VaspRunner` tying them to the generic submit/poll machinery.

Like the LAMMPS stage, every calculation runs through a plain function,
`vaspparser.compatibility.file.vasp_file_interface_function` (no pyiron_atomistics needed), wrapped as a pyiron
job with `Project.wrap_python_function(..., job_name=..., automatically_rename=False)`; the function's
working directory is the job's own. The input is plain data, `vasp_input`: the keyword arguments of that
function (`plane_wave_cutoff`, `kpoints_kwargs`, `calc_mode`, `calc_kwargs`, `incar_file`, `potentials`, ...),
the same for every configuration so the energies are comparable.

A VASP calculation is a chain of attempts. The first is `<job_name>`; every restart is a new pyiron job
`<job_name>_r1`, `<job_name>_r2`, ... so the files of earlier attempts stay inspectable. A restart happens when
an attempt was killed (walltime, node failure: its job is still marked running), crashed, or ended without
converging (e.g. out of ionic steps). Where the next attempt starts from is decided by fixed rules, where
"the starting structure" is the one the VASP stage was given: the constructed structure, or, after a stage
that relaxed it first (`chain_stages`), that stage's relaxed structure:

    magnetic moments given (on the structure, or MAGMOM in `incar_file`)
        -> the last ionic step that has both a structure and moments, with those moments as the starting
           moments; if no step has moments, the starting structure again
    no magnetic moments given
        -> the CONTCAR in the folder of the last attempt (falling back to its last ionic step, then to the
           starting structure)

Restarts use the same `vasp_input`; only the starting structure (and, from a magnetic step, the starting
moments) change. A person can steer a stuck configuration through a small file in the last attempt's folder
(see `write_user_action`); `DftVerifier.answer` writes it.
"""

import inspect
import json
import os
from dataclasses import dataclass

from autodpd.odyssey.pyiron_runner import PyironRunner, Stage

RESTART_NOTE_FILE = "autodpd_restart.json"  # next to an attempt's files: how the next one began
USER_ACTION_FILE = "autodpd_user_action"    # next to an attempt's files: what the user decided
USER_ACTIONS = ("retry", "start_over")
NO_RESTART_STATUS = "failed"  # run_vasp_job's answer when restarting cannot help
SET_BY_THE_STAGE = ("working_directory", "structure", "job_name", "vasp_command", "accept_crash")


def attempt_name(job_name, k):
    return job_name if k == 0 else f"{job_name}_r{k}"


def attempt_names(project, job_name):
    """`job_name`, `job_name_r1`, ... as far as they exist in `project`, in order (stops at the first gap)."""
    names = []
    while project.get_job_id(attempt_name(job_name, len(names))) is not None:  # (inspect logs a warning if not)
        names.append(attempt_name(job_name, len(names)))
    return names


def choose_restart_step(n_structures, magmoms_per_step):
    """The last ionic step of an unfinished magnetic attempt that has both a structure and magnetic
    moments, so the moments the next attempt starts from are real ones and not VASP's default; None
    if no step has moments."""
    magmoms_per_step = [] if magmoms_per_step is None else list(magmoms_per_step)
    for step in range(min(n_structures, len(magmoms_per_step)) - 1, -1, -1):
        moments = magmoms_per_step[step]
        if moments is not None and len(moments) > 0:
            return step
    return None


def write_user_action(working_directory, action):
    """Tells the next attempt of a stuck configuration what the user decided: 'retry' (run again
    as it is) or 'start_over' (begin again from the structure the VASP stage was given)."""
    if action not in USER_ACTIONS:
        raise ValueError(f"action must be one of {USER_ACTIONS}, not {action!r}")
    with open(os.path.join(working_directory, USER_ACTION_FILE), "w") as f:
        f.write(action)


def _take_user_action(working_directory):
    """The user's decision for this configuration, once (the file is removed), or None."""
    path = os.path.join(working_directory, USER_ACTION_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        action = f.read().strip()
    os.remove(path)
    return action if action in USER_ACTIONS else None


def _incar_lines(incar_file):
    if isinstance(incar_file, str):
        return incar_file.splitlines()
    return list(incar_file)


def _has_magmom(incar_file):
    if not incar_file:
        return False
    if isinstance(incar_file, dict):
        return any(key.strip().upper() == "MAGMOM" for key in incar_file)
    return any(line.split("=")[0].strip().upper() == "MAGMOM" for line in _incar_lines(incar_file))


def _without_magmom(incar_file):
    """`incar_file` without its MAGMOM entry, so the moments on the structure are the ones written."""
    if isinstance(incar_file, dict):
        return {key: value for key, value in incar_file.items() if key.strip().upper() != "MAGMOM"}
    lines = [line for line in _incar_lines(incar_file) if line.split("=")[0].strip().upper() != "MAGMOM"]
    return "\n".join(lines) if isinstance(incar_file, str) else lines


def has_provided_moments(structure, vasp_input):
    """Whether magnetic moments were given: on the structure, or as MAGMOM in `vasp_input["incar_file"]`."""
    moments = structure.get_initial_magnetic_moments() if structure.has("initial_magmoms") else []
    return bool(len(moments) and abs(moments).max() > 0) or _has_magmom(vasp_input.get("incar_file"))


def _vasp_order(structure):
    from vaspparser.vasp.structure import vasp_sorter

    return vasp_sorter(structure)


def _attempt_status(job):
    """'finished' (converged), 'not_converged' (ran to the end without converging, e.g. out of ionic steps) or
    'aborted' (crashed, killed, or never ran)."""
    from vaspparser.compatibility.output import check_convergence

    if job.status.string != "finished":
        return "aborted"
    _, parsed, crashed = job.output["result"]
    if crashed or parsed is None:
        return "aborted"
    try:
        return "finished" if check_convergence(job.working_directory, parsed) else "not_converged"
    except (OSError, KeyError, IndexError, ValueError):  # no INCAR or a truncated output: not usable
        return "aborted"


def _parsed_output(job):
    """The parsed output of an attempt: what it returned if it finished, otherwise whatever can be read from
    its folder (a killed attempt), or None."""
    if job.status.string == "finished":
        _, parsed, crashed = job.output["result"]
        if not crashed and parsed is not None:
            return parsed
    from vaspparser.vasp.output import parse_vasp_output

    structure = job.input["structure"]
    try:
        return parse_vasp_output(job.working_directory, structure=structure, sorted_indices=_vasp_order(structure))
    except Exception:  # nothing written yet, or cut off mid-file
        return None


def _steps(parsed):
    try:
        return len(parsed["generic"]["energy_tot"])
    except (TypeError, KeyError):
        return 0


def _read_note(working_directory):
    try:
        with open(os.path.join(working_directory, RESTART_NOTE_FILE)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _steps_done(job):
    """Ionic steps an attempt completed: from the note written when the next attempt began, or its output."""
    note = _read_note(job.working_directory)
    if note is not None and "steps_done" in note:
        return note["steps_done"]
    return _steps(_parsed_output(job))


def _stalled_attempts(project, names, steps_of_last):
    """How many of the latest attempts in a row died before completing a single ionic step."""
    if steps_of_last > 0:
        return 0
    count = 1
    for name in reversed(names[:-1]):
        if _steps_done(project.load(name)) > 0:
            break
        count += 1
    return count


def _structure_from_contcar(job):
    """The structure in the CONTCAR of the attempt's folder, in the input's atom order, or None if the file
    is missing, empty or unreadable (an attempt killed while writing it)."""
    from vaspparser.vasp.output import get_final_structure_from_file

    structure = job.input["structure"]
    try:
        final = get_final_structure_from_file(job.working_directory, "CONTCAR", structure=structure,
                                              sorted_indices=_vasp_order(structure))
    except Exception:
        return None
    return final if final is not None and len(final) == len(structure) else None


def _write_restart_note(working_directory, new_name, restart_from, n_steps):
    try:
        with open(os.path.join(working_directory, RESTART_NOTE_FILE), "w") as f:
            json.dump({"next_job": new_name, "restart_from": restart_from, "steps_done": n_steps}, f)
    except OSError:
        pass  # the note is informational, and an attempt that never wrote its folder has nowhere to put it


def _run_attempt(project, name, structure, cores, vasp_input, vasp_command):
    """Runs one attempt in place (in the Slurm allocation executorlib gave this call) and returns its status."""
    from vaspparser.compatibility.file import vasp_file_interface_function

    job = project.wrap_python_function(vasp_file_interface_function, job_name=name, automatically_rename=False)
    # An empty dict comes back out of pyiron's storage as an empty list, which vaspparser cannot read; left
    # out, vaspparser uses its own default.
    inputs = {key: value for key, value in vasp_input.items() if not (isinstance(value, dict) and not value)}
    job.set_input(working_directory=job.working_directory, structure=structure, job_name=name,
                  vasp_command=vasp_command.replace("{cores}", str(cores)), accept_crash=True, **inputs)
    job.server.cores = cores
    job.run()  # a Python error (e.g. a missing POTCAR) leaves the job aborted instead of raising
    return _attempt_status(job)


def run_vasp_job(project_path, job_name, structure, cores, vasp_input, vasp_command, max_stalled_attempts=2):
    """Stage function: runs one candidate's VASP relaxation, or continues it if an earlier attempt did not
    finish. Returns 'finished', 'not_converged', 'aborted', or 'failed' (the last `max_stalled_attempts`
    attempts all died before completing a single ionic step: a crash that restarting will not fix, so it is
    not restarted and a person has to decide).

    structure : the structure the VASP stage starts from: the constructed configuration, or, after a stage
        that relaxed it (`chain_stages`), that stage's relaxed structure.
    vasp_input : keyword arguments of `vasp_file_interface_function` (see `VaspRunner`).
    vasp_command : shell command that runs VASP in the job's folder; "{cores}" is replaced by the number of
        cores, e.g. "srun -n {cores} vasp_std".
    """
    from pyiron_base import Project
    from vaspparser.compatibility.output import structure_from_parsed_output

    project = Project(project_path)
    names = attempt_names(project, job_name)
    if not names:
        return _run_attempt(project, job_name, structure, cores, vasp_input, vasp_command)

    last = project.load(names[-1])
    if _attempt_status(last) == "finished":
        return "finished"
    if last.status.string not in ("finished", "aborted"):
        last.status.aborted = True  # killed while running: the database still says running
    parsed = _parsed_output(last)
    steps_done = _steps(parsed)
    action = _take_user_action(last.working_directory)
    if action is None and _stalled_attempts(project, names, steps_done) >= max_stalled_attempts:
        return NO_RESTART_STATUS

    started_from = last.input["structure"]
    restart_from, frame, inputs = "start", None, vasp_input
    if action != "start_over":
        if has_provided_moments(structure, vasp_input):
            step = choose_restart_step(steps_done, parsed["generic"]["dft"].get("final_magmoms") if parsed else None)
            if step is not None:
                restart_from = f"step{step}"
                frame = structure_from_parsed_output(started_from, parsed, index=step, magnetic_moments=True)
                if _has_magmom(vasp_input.get("incar_file")):
                    inputs = {**vasp_input, "incar_file": _without_magmom(vasp_input["incar_file"])}
        else:
            frame = _structure_from_contcar(last)
            if frame is not None:
                restart_from = "CONTCAR"
            elif steps_done > 0:
                restart_from = f"step{steps_done - 1}"
                frame = structure_from_parsed_output(started_from, parsed, index=steps_done - 1,
                                                     magnetic_moments=False)
    next_name = attempt_name(job_name, len(names))
    _write_restart_note(last.working_directory, next_name, restart_from, steps_done)
    return _run_attempt(project, next_name, structure if frame is None else frame, cores, inputs, vasp_command)


def parse_vasp_job(job):
    """Reader for a finished `run_vasp_job` chain; `job` is the first attempt, and the result comes from the
    last. Returns the dict PyironRunner expects, plus the VASP-specific columns in `extras`."""
    from vaspparser.compatibility.output import structure_from_parsed_output

    project = job.project
    names = attempt_names(project, job.job_name)
    attempts = [project.load(name) for name in names]
    final = attempts[-1]
    _, parsed, _ = final.output["result"]
    generic = parsed["generic"]

    def last_frame(values):
        return None if values is None or len(values) == 0 else values[-1]

    magmoms = generic.get("dft", {}).get("final_magmoms")
    return {
        "energy": generic["energy_tot"][-1],
        "initial_structure": attempts[0].input["structure"],
        "final_structure": structure_from_parsed_output(final.input["structure"], parsed),
        "forces": last_frame(generic.get("forces")),
        "pressures": last_frame(generic.get("pressures")),
        "n_ionic_steps": sum(_steps_done(a) for a in attempts[:-1]) + _steps(parsed),
        "extras": {
            "Magnetic_moments": last_frame(magmoms),
            "n_attempts": len(names),
            "restart_from": [(_read_note(a.working_directory) or {}).get("restart_from") for a in attempts[:-1]],
        },
    }


def check_vasp_input(vasp_input):
    """Raises a clear error, here rather than in every job on the cluster, for a `vasp_input` that
    `vasp_file_interface_function` would not accept."""
    try:
        from vaspparser.compatibility.file import vasp_file_interface_function
    except ImportError as error:
        raise ImportError("VASP calculations need vaspparser's vasp_file_interface_function, which is not in a "
                          "vaspparser release yet: install vaspparser from its GitHub main branch, then "
                          "pip install -e \".[dft]\" from the AuToDPD folder") from error
    if not isinstance(vasp_input, dict):
        raise TypeError(f"vasp_input must be a dict of vasp_file_interface_function's keyword arguments, "
                        f"not {type(vasp_input).__name__}")
    reserved = sorted(set(vasp_input) & set(SET_BY_THE_STAGE))
    if reserved:
        raise ValueError(f"vasp_input must not contain {reserved}: the stage sets them for every attempt")
    known = set(inspect.signature(vasp_file_interface_function).parameters)
    unknown = sorted(set(vasp_input) - known)
    if unknown:
        raise ValueError(f"vasp_input has keys vasp_file_interface_function does not take: {unknown}")


@dataclass
class VaspStage:
    """A VASP relaxation as a stage of a configuration's calculation (`run_vasp_job`, read by
    `parse_vasp_job`), with its restarts (see the module docstring). It is the last stage of a
    `VaspRunner`/`DftSpec`; stages before it (e.g. a `LammpsStage`) relax the structure first.

    vasp_input : keyword arguments of `vaspparser.compatibility.file.vasp_file_interface_function`, the
        same for every configuration, e.g. {"plane_wave_cutoff": 520, "kpoints_kwargs": {"mesh": [4, 4, 1]},
        "calc_mode": "minimize", "calc_kwargs": {"ionic_steps": 200}, "incar_file": {"ISPIN": 2, "LORBIT":
        10}}. Give plain dicts (not vaspparser's dataclasses), so the input is stored with every job.
        Magnetic moments are best given on the structures (initial magnetic moments): MAGMOM in
        `incar_file` is left out of a restart from a magnetic step, so the moments of that step are used.
    vasp_command : shell command that runs VASP; "{cores}" is replaced by the cores of the job, e.g.
        "srun -n {cores} vasp_std". POTCARs are found through vaspparser (`resource_path` in vasp_input, or
        the VASPPARSER_RESOURCE_PATH environment variable).
    resource_dict : e.g. {"cores": 32, "run_time_max": 86400, "partition": "cpu"}; required, since a VASP
        job's resources differ a lot from an MLIP job's. They are also the defaults of the stages before it,
        so give those their own (e.g. LammpsStage(resource_dict={"partition": "cpu", "cores": 4})).
    max_stalled_attempts : attempts in a row that die before any ionic step is done, after which the
        configuration waits for your decision instead of being submitted again. Such a crash usually
        means a problem with the input, and submitting it again only burns cluster time.
    """

    vasp_input: dict
    vasp_command: str
    resource_dict: dict
    max_stalled_attempts: int = 2

    def to_stage(self):
        check_vasp_input(self.vasp_input)
        if not isinstance(self.vasp_command, str) or not self.vasp_command.strip():
            raise ValueError("vasp_command must be the shell command that runs VASP, e.g. 'srun -n {cores} vasp_std'")
        if not isinstance(self.resource_dict, dict) or not self.resource_dict:
            raise ValueError("a VaspStage needs a resource_dict, e.g. {'cores': 32, 'run_time_max': 86400, "
                             "'partition': 'cpu'}")
        return Stage(run_vasp_job, job_kwargs={"vasp_input": dict(self.vasp_input), "vasp_command": self.vasp_command,
                                               "max_stalled_attempts": self.max_stalled_attempts},
                     resource_dict=self.resource_dict, parse_job=parse_vasp_job)


class VaspRunner(PyironRunner):
    def __init__(self, project, namer, stages, **runner_kwargs):
        """A PyironRunner whose last stage is VASP (`VaspStage`), possibly after other stages that relax the
        structure first, e.g. `stages=[LammpsStage(potential=..., resource_dict=...), VaspStage(...)]`.

        project : give it a pyiron project folder of its own (e.g. `pr.create_group("dft")`): the
            DFT jobs reuse the MLIP jobs' names, which would otherwise collide.
        stages : a `VaspStage`, or a list of stages ending with one (and with no other). The VaspStage's
            resource_dict is the runner's, the default of the stages before it.
        **runner_kwargs : the other PyironRunner settings (`chain_stages` included: by default VASP starts
            from the structure the stage before relaxed). Unlike the MLIP default, the executor cache is
            kept (`delete_executor_cache_on_start=False`) in its own folder: executorlib stores the Slurm job
            id of every call there, and submitting the same attempt again then re-attaches to a job that is
            still running instead of starting a duplicate. Every configuration is a Slurm job of its own
            (`candidates_per_job=1`), and the jobs are kept: a later attempt starts from an earlier one's
            files, so `keep_jobs=False` and `job_directory="node_local"` are not possible.
        """
        stages = list(stages) if isinstance(stages, (list, tuple)) else [stages]
        if not stages or not isinstance(stages[-1], VaspStage):
            raise ValueError("the last stage of a VaspRunner must be a VaspStage: VASP's restarts and your decisions "
                             "on stuck configurations belong to it")
        if any(isinstance(s, VaspStage) for s in stages[:-1]):
            raise ValueError("only the last stage of a VaspRunner can be a VaspStage")
        if "resource_dict" in runner_kwargs:
            raise ValueError("a VaspRunner's resources are those of its VaspStage (VaspStage(resource_dict=...)); "
                             "give the stages before it their own")
        vasp = stages[-1].to_stage()
        # the VASP resources are the runner's, so the stage itself adds none (its calls go out as they always have)
        stages = [*stages[:-1], Stage(vasp.job_function, vasp.job_kwargs, parse_job=vasp.parse_job)]
        if runner_kwargs.get("keep_jobs") is False or runner_kwargs.get("job_directory") == "node_local":
            raise ValueError("VaspRunner keeps every job in the project (keep_jobs=True, job_directory='project'): "
                             "a restart starts from the files of the attempt before it")
        if runner_kwargs.get("result_cache") is not None:
            raise ValueError("VaspRunner does not use a result_cache: the DFT results are kept by DftVerifier")
        runner_kwargs.setdefault("delete_executor_cache_on_start", False)
        runner_kwargs.setdefault("executor_cache_directory", "executorlib_cache_dft")
        runner_kwargs.setdefault("candidates_per_job", 1)
        super().__init__(project, namer, stages=stages, resource_dict=vasp.resource_dict, **runner_kwargs)
