"""Reading the Slurm queue's job limit and counting the user's jobs, with the Slurm commands replaced by their
output, and recognising sbatch refusing a job for a job limit."""

import subprocess

import pytest

from autodpd.odyssey.slurm_queue import SlurmQueue, refusal_reason

SBATCH_REFUSAL = ("sbatch: error: QOSMaxSubmitJobPerUserLimit\n"
                  "sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, "
                  "user's size and/or time limits)\n")


def _commands(scontrol="PartitionName=cpu AllowGroups=ALL QoS=N/A State=UP", association="|||", qos="",
              squeue="", fail=()):
    """A `run` for SlurmQueue answering each Slurm command with the given output; the commands named in `fail`
    fail as on a cluster that does not allow them. The commands run are recorded in `run.seen`."""
    def run(command):
        run.seen.append(command)
        name = command[0] if command[0] != "sacctmgr" else f"sacctmgr {command[4]}"
        if name in fail:
            raise subprocess.CalledProcessError(1, command, output="permission denied")
        return {"scontrol": scontrol, "sacctmgr association": association, "sacctmgr qos": qos,
                "squeue": squeue}[name]

    run.seen = []
    return run


def test_the_tightest_limit_of_the_partition_qos_the_default_qos_and_the_association_applies():
    run = _commands(scontrol="PartitionName=cpu QoS=part_qos State=UP",
                    association="|200|normal\ngpu|5|gpu_qos\n",  # the gpu row is for another partition
                    qos="normal|100\npart_qos|\n")
    queue = SlurmQueue(["cpu", None], user="me", run=run)
    assert (queue.limit, queue.source) == (100, "QOS normal")
    assert run.seen[-1][5] == "where name=normal,part_qos"


def test_an_association_limit_below_the_qos_one_is_the_limit():
    queue = SlurmQueue(["cpu"], user="me", run=_commands(association="|50|normal", qos="normal|100"))
    assert (queue.limit, queue.source) == (50, "the association of user me")


def test_no_limit_set_or_commands_not_allowed_leave_the_limit_unknown_and_say_why():
    queue = SlurmQueue(["cpu"], user="me", run=_commands(association="|  |normal", qos="normal|"))
    assert (queue.limit, queue.source) == (None, "none is set")
    queue = SlurmQueue(["cpu"], user="me", run=_commands(fail=("sacctmgr association",)))
    assert queue.limit is None and queue.source.startswith("could not be read (CalledProcessError")


def test_every_job_of_the_user_in_the_queue_is_counted():
    queue = SlurmQueue([], user="me", run=_commands(squeue="101\n102\n103_1\n103_2\n\n"))
    assert queue.jobs_in_queue() == 4
    assert SlurmQueue([], user="me", run=_commands(fail=("squeue",))).jobs_in_queue() is None


def test_a_refusal_for_a_job_limit_is_recognised_and_other_errors_are_not():
    refused = subprocess.CalledProcessError(1, ["sbatch", "run.sh"], output=SBATCH_REFUSAL)
    assert refusal_reason(refused) == "QOSMaxSubmitJobPerUserLimit"
    assert refusal_reason(RuntimeError("sbatch: error: AssocMaxSubmitJobLimit")) == "AssocMaxSubmitJobLimit"
    too_long = subprocess.CalledProcessError(1, ["sbatch"], output="sbatch: error: Batch job submission failed: "
                                                                   "Requested time limit is invalid")
    for error in (too_long, RuntimeError("terminated without producing output"), None):
        assert refusal_reason(error) is None


@pytest.mark.parametrize("missing", ["scontrol", "sacctmgr"])
def test_slurm_commands_that_are_not_installed_leave_the_limit_unknown(missing):
    def run(command):
        if command[0] == missing:
            raise FileNotFoundError(f"No such file or directory: '{missing}'")
        return _commands()(command)

    assert SlurmQueue(["cpu"], user="me", run=run).limit is None
