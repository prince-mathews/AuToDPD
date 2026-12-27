"""Ready-made LAMMPS stage function and reader for `autodpd.odyssey.pyiron_runner`.

`run_lammps_job` and `parse_lammps_job` are what `LammpsStage` and `LammpsRunner` use, and you can use them
directly in your own `Stage`s, or copy them into a notebook and edit them there.

Each candidate's calculation runs through
`lammpsparser.compatibility.file.lammps_file_interface_function` (a plain function with no
pyiron_atomistics dependency), wrapped as a pyiron job with
`Project.wrap_python_function(..., job_name=..., automatically_rename=False)`. That keeps the
job name the one `JobNamer` gives (the `pyiron_base.job` decorator would derive its own from a
hash of the inputs), so `pr.load(job_name)` finds a candidate's job, and `JobNamer.name_for_labels`
gives the name for a configuration. The function's `working_directory` is the job's own, so a
candidate's raw LAMMPS files live in one place.
"""

from dataclasses import dataclass
from typing import Any, Optional

from autodpd.odyssey.pyiron_runner import PyironRunner, Stage, reuse_or_clear_existing_job
from autodpd.odyssey.search_identity import (DifferentCalculationError, comparable_settings, difference_between_settings,
                                             difference_between_structures, structure_record)


def _as_input_control_file(commands):
    """Packs a list of full LAMMPS command lines into the one-entry dict that
    lammps_file_interface_function's `input_control_file` takes. That argument
    replaces any existing line starting with the same first word and otherwise
    appends the entry before the final minimize command, one entry per word. Using
    the never-matching key "#" avoids replacing an existing line (e.g. the function's
    own `dump 1 ...`), and newlines in the value give any number of lines."""
    if not all(isinstance(c, str) and c.strip() for c in commands):
        raise ValueError("extra_lammps_commands must be a list of non-empty strings")
    return {"#": "extra commands\n" + "\n".join(c.strip() for c in commands)}


def check_finished_lammps_job(job, structure, potential, minimization_options=None, lmp_command=None,
                              extra_lammps_commands=None):
    """Raises DifferentCalculationError if the finished `job` is not the calculation these arguments ask for: jobs
    are found by name, which says nothing about the potential, the settings or the atom positions."""
    def settings(potential, options, commands):
        return comparable_settings({"potential": potential, "minimization_options": options,
                                    "extra_lammps_commands": commands})

    commands = _as_input_control_file(extra_lammps_commands) if extra_lammps_commands else None
    stored = {name: job.input[name] if name in job.input.keys() else None
              for name in ("structure", "potential", "calc_kwargs", "input_control_file")}
    difference = (difference_between_structures(structure_record(stored["structure"]), structure_record(structure))
                  or difference_between_settings(
                      settings(stored["potential"], stored["calc_kwargs"], stored["input_control_file"]),
                      settings(potential, minimization_options, commands)))
    if difference:
        raise DifferentCalculationError(
            f"the project {job.project.path} already has a finished job {job.job_name}, but it was calculated with "
            f"something else: {difference}. Its energy is not the one asked for, so it is not used. Give this "
            f"calculation another project_path (or another name), or delete the old jobs if you no longer need them.")


def run_lammps_job(project_path, job_name, structure, cores, potential, minimization_options=None,
                   lmp_command=None, extra_lammps_commands=None):
    """Stage function: runs one candidate's LAMMPS minimization to completion and returns
    its final status ('finished' or whatever pyiron reports otherwise). Must be a plain,
    importable, top-level function (not a bound method closing over a live Project) so
    executorlib can pickle and ship it to the allocated compute node.

    potential : pyiron-format potential (LAMMPS pair_style/pair_coeff) DataFrame.
    minimization_options : passed straight through to lammps_file_interface_function's
        calc_mode="minimize" -- e.g. {"pressure": 0.0} to relax the cell isotropically
        to zero pressure instead of the default isochoric (fixed-volume) minimize.
    lmp_command : full shell command that runs LAMMPS in the job's working directory,
        e.g. "/path/to/lmp -in lmp.in" (the input file is always lmp.in). Only passed
        on to lammps_file_interface_function when given, so a lammpsparser version
        without that argument still works with the default. There is no MPI launcher in
        the command unless you add one, so a bare executable runs on a single core.
    extra_lammps_commands : optional list of full LAMMPS command lines added to lmp.in
        before the minimization runs, e.g. ["compute pe_atom all pe/atom",
        "dump 2 all custom 100 peratom.out id c_pe_atom"]. This only writes the commands;
        their output files are not read by AuToDPD and are deleted with the job if
        keep_jobs=False.

    A finished job of this name is reused instead of calculated again, if it is the same calculation
    (`check_finished_lammps_job` raises otherwise)."""
    from pyiron_base import Project

    from lammpsparser.compatibility.file import lammps_file_interface_function

    pr = Project(project_path)
    if reuse_or_clear_existing_job(pr, job_name):
        check_finished_lammps_job(pr.load(job_name), structure, potential, minimization_options, lmp_command,
                                  extra_lammps_commands)
        return "finished"

    job = pr.wrap_python_function(
        lammps_file_interface_function,
        job_name=job_name,
        automatically_rename=False,
    )
    # job.working_directory is pyiron's own, pre-existing per-job storage location
    # (computable from job_name + project alone) -- handing it back to the function
    # as its working_directory keeps one single source of truth for where this
    # candidate's raw LAMMPS files live, instead of inventing a second, parallel path.
    extra_inputs = {} if lmp_command is None else {"lmp_command": lmp_command}
    if extra_lammps_commands:
        extra_inputs["input_control_file"] = _as_input_control_file(extra_lammps_commands)
    if minimization_options:
        # Only handed over when non-empty: pyiron stores inputs in a DataContainer, and an
        # EMPTY dict comes back out as an empty LIST, which then fails on lammpsparser's
        # `calc_kwargs.get(...)`. Leaving it out makes lammpsparser use its own default.
        extra_inputs["calc_kwargs"] = minimization_options
    job.set_input(
        working_directory=job.working_directory,
        structure=structure,
        potential=potential,
        calc_mode="minimize",
        units="metal",
        **extra_inputs,
    )
    job.server.cores = cores
    job.run()  # no job.server.queue set -- runs modally, in-place, inside the
               # Slurm allocation executorlib already submitted this call into
    return job.status.string


# how the runner checks a finished job it reuses itself (node-local jobs moved to the project, see `Stage`)
run_lammps_job.check_finished_job = check_finished_lammps_job


def _last_frame(generic, key):
    """Final-frame value of a per-step array in the parsed output, or None if the
    parser didn't report it."""
    values = generic.get(key)
    return None if values is None or len(values) == 0 else values[-1]


def parse_lammps_job(job):
    """Reader for a finished `run_lammps_job` job; returns the dict PyironRunner expects."""
    from ase import Atoms

    # lammps_file_interface_function's return value, as stored by
    # wrap_python_function: (shell_output, parsed_output, job_crashed).
    # parsed_output["generic"] holds per-step arrays, not a ready-made
    # final structure, so the relaxed structure is rebuilt from the
    # last dump frame's positions/cell against the input structure's
    # (unchanged) species and periodicity.
    _, parsed_output, _ = job.output["result"]
    generic = parsed_output["generic"]
    initial_structure = job.input["structure"]
    final_structure = Atoms(
        symbols=initial_structure.get_chemical_symbols(),
        positions=generic["positions"][-1],
        cell=generic["cells"][-1],
        pbc=initial_structure.pbc,
    )
    return {
        "energy": generic["energy_tot"][-1],
        "initial_structure": initial_structure,
        "final_structure": final_structure,
        "forces": _last_frame(generic, "forces"),
        "pressures": _last_frame(generic, "pressures"),
        "n_ionic_steps": len(generic["energy_tot"]),
    }


@dataclass
class LammpsStage:
    """A LAMMPS minimization as one stage of a candidate's calculation (`run_lammps_job`, read by
    `parse_lammps_job`). Give several to `LammpsSpec`/`LammpsRunner` (`stages=[...]`), e.g. FIRE and then CG:

        stages=[LammpsStage(minimization_options={"style": "fire"}),
                LammpsStage(minimization_options={"style": "cg"})]

    or one, as the relaxation before DFT, to `DftSpec`. A field left at None takes the value of the spec or
    runner it is given to, if it has one: potential, lmp_command and extra_lammps_commands as they are, and
    minimization_options merged with this stage's own on top (so the spec can set the tolerances and each
    stage its `style`).

    potential, minimization_options, lmp_command, extra_lammps_commands : see `run_lammps_job`. The potential
        may also be plain data (a dict of columns, `df.to_dict("list")`).
    resource_dict : resources of this stage only (e.g. {"partition": "cpu", "cores": 4}), layered over those
        of the runner.
    """

    potential: Any = None
    minimization_options: Optional[dict] = None
    lmp_command: Optional[str] = None
    extra_lammps_commands: Optional[list] = None
    resource_dict: Optional[dict] = None

    def to_stage(self, potential=None, minimization_options=None, lmp_command=None, extra_lammps_commands=None):
        """The `Stage` this describes, with the given values for the fields left at None."""
        import pandas as pd

        potential = self.potential if self.potential is not None else potential
        if potential is None:
            raise ValueError("this LammpsStage has no potential: give it one, LammpsStage(potential=...)")
        if isinstance(potential, dict):
            potential = pd.DataFrame(potential)
        if minimization_options is None and self.minimization_options is None:
            options = None
        else:
            options = {**(minimization_options or {}), **(self.minimization_options or {})}
        commands = self.extra_lammps_commands if self.extra_lammps_commands is not None else extra_lammps_commands
        if commands:
            _as_input_control_file(commands)  # fail fast on bad input
        return Stage(run_lammps_job, job_kwargs={
            "potential": potential,
            "minimization_options": options,
            "lmp_command": self.lmp_command if self.lmp_command is not None else lmp_command,
            "extra_lammps_commands": commands,
        }, resource_dict=self.resource_dict, parse_job=parse_lammps_job)


def lammps_stage_from(value):
    """A `LammpsStage`, also from its plain-data form (a dict of its fields, e.g. after a JSON round trip)."""
    if isinstance(value, LammpsStage):
        return value
    if isinstance(value, dict):
        return LammpsStage(**value)
    raise TypeError(f"the stages of a LAMMPS run must be LammpsStages, not {type(value).__name__}")


class LammpsRunner(PyironRunner):
    def __init__(self, project, potential, namer, minimization_options=None, lmp_command=None,
                 extra_lammps_commands=None, stages=None, **runner_kwargs):
        """A PyironRunner with LAMMPS stages (`run_lammps_job`, read by `parse_lammps_job`).

        potential, minimization_options, lmp_command, extra_lammps_commands : see run_lammps_job.
        stages : None (default) for one minimization with the settings above; or a list of `LammpsStage`s,
            run one after another, each taking the settings above for the fields it leaves at None. With
            `chain_stages=True` (default) each starts from the structure the one before relaxed.
        **runner_kwargs : everything else is the engine-independent PyironRunner
            settings: resource_dict, max_cores, pysqa_config_directory, log,
            executor_cls, keep_jobs, result_cache, verify_cached_per_round, job_directory,
            node_local_root, candidates_per_job, job_minutes, initial_candidates_per_job,
            chain_stages (see PyironRunner).

        For another engine, build a PyironRunner with your own `stages=[Stage(...), ...]` instead.
        """
        stages = [LammpsStage()] if stages is None else [lammps_stage_from(s) for s in stages]
        if not stages:
            raise ValueError("stages must contain at least one LammpsStage (or be None for a single one)")
        defaults = {"potential": potential, "minimization_options": minimization_options,
                    "lmp_command": lmp_command, "extra_lammps_commands": extra_lammps_commands}
        super().__init__(project, namer, stages=[s.to_stage(**defaults) for s in stages], **runner_kwargs)


@dataclass
class LammpsSpec:
    """Plain-data description of a `LammpsRunner`, so that a search can be configured with values
    (strings, numbers, a potential table) instead of a function that builds a live runner.
    `build(namer, log)` creates the runner; see `LammpsRunner` for what each field means.

    project_path : folder of the pyiron Project the candidates are created under.
    potential : the potential table: a one-row pandas DataFrame, or the same as plain data
        (a dict of columns, `df.to_dict("list")`), which survives JSON.
    resource_dict : resources of every Slurm job, e.g. {"cores": 1, "run_time_max": 1800, "partition": "cpu"}.
        With no partition named here or by a stage, every candidate runs locally on this node instead
        (see `PyironRunner`).
    max_cores, keep_jobs, pysqa_config_directory, result_cache, verify_cached_per_round,
        cache_tolerance, job_directory, node_local_root, candidates_per_job, job_minutes,
        initial_candidates_per_job, chain_stages, delete_executor_cache_on_start : see `PyironRunner`.
    executor_cache_directory : folder for executorlib's working files (see `PyironRunner`). Only one kernel can
        use it at a time, so two runs started from the same folder need different ones.
    minimization_options, lmp_command, extra_lammps_commands : see `run_lammps_job`.
    stages : None for one minimization, or a list of `LammpsStage`s (see `LammpsRunner`).
    """

    project_path: str
    potential: Any
    resource_dict: Optional[dict] = None
    max_cores: Optional[int] = 100
    keep_jobs: bool = True
    pysqa_config_directory: Optional[str] = None
    minimization_options: Optional[dict] = None
    lmp_command: Optional[str] = None
    extra_lammps_commands: Optional[list] = None
    result_cache: Optional[str] = None
    verify_cached_per_round: int = 10
    cache_tolerance: float = 1e-3
    job_directory: str = "project"
    node_local_root: str = "/tmp"
    candidates_per_job: Optional[int] = None
    job_minutes: float = 15
    initial_candidates_per_job: int = 10
    stages: Optional[list] = None
    chain_stages: bool = True
    executor_cache_directory: str = "executorlib_cache"
    delete_executor_cache_on_start: bool = True

    def __post_init__(self):
        if self.stages is not None:
            self.stages = [lammps_stage_from(s) for s in self.stages]

    def build(self, namer, log=print):
        import pandas as pd
        from pyiron_base import Project

        potential = pd.DataFrame(self.potential) if isinstance(self.potential, dict) else self.potential
        return LammpsRunner(
            Project(self.project_path), potential, namer, minimization_options=self.minimization_options,
            lmp_command=self.lmp_command, extra_lammps_commands=self.extra_lammps_commands, stages=self.stages,
            chain_stages=self.chain_stages,
            resource_dict=self.resource_dict, max_cores=self.max_cores, keep_jobs=self.keep_jobs,
            pysqa_config_directory=self.pysqa_config_directory, result_cache=self.result_cache,
            verify_cached_per_round=self.verify_cached_per_round, cache_tolerance=self.cache_tolerance,
            job_directory=self.job_directory,
            node_local_root=self.node_local_root, candidates_per_job=self.candidates_per_job,
            job_minutes=self.job_minutes, initial_candidates_per_job=self.initial_candidates_per_job,
            executor_cache_directory=self.executor_cache_directory,
            delete_executor_cache_on_start=self.delete_executor_cache_on_start, log=log)
