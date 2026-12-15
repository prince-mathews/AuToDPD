"""What the Slurm queue allows one user: how many jobs they may have in it at once (queued, running or still
completing), and how many they have now.

Clusters cap that number with a QOS or association limit ("MaxSubmitJobsPerUser"); a job over it is refused by
sbatch ("QOSMaxSubmitJobPerUserLimit"). The runner (`autodpd.odyssey.pyiron_runner.PyironRunner`) reads the limit
once and counts the user's jobs before it submits, so it stays below the limit with every job of the user counted,
also those of other work and those Slurm still counts for a few seconds after they ended. A refusal that happens
anyway is recognised by `refusal_reason` and the job is submitted again later.
"""

import getpass
import os
import re
import subprocess

COMMAND_TIMEOUT_SECONDS = 60

# sbatch's reasons for refusing a job because the user (or their account) has too many jobs in the queue
_SUBMIT_LIMIT = re.compile(r"(QOS|Assoc)MaxSubmitJob\w*Limit")


def refusal_reason(error):
    """Slurm's reason if `error` is sbatch refusing a job because of a job limit (the job never ran), e.g.
    "QOSMaxSubmitJobPerUserLimit"; None for any other error. sbatch's message is in the error's output (a
    `subprocess.CalledProcessError` from the submission) or in its text. Other refusals (e.g. a time limit above
    the partition's) are not matched: submitting them again would only be refused again."""
    if error is None:
        return None
    text = f"{error} {getattr(error, 'output', '') or ''} {getattr(error, 'stderr', '') or ''}"
    found = _SUBMIT_LIMIT.search(text)
    return found.group(0) if found else None


def _run(command):
    """The command's output; raises (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) if it
    cannot be run or fails."""
    return subprocess.run(command, check=True, capture_output=True, text=True,
                          timeout=COMMAND_TIMEOUT_SECONDS).stdout


def _limit(value):
    """A job limit from sacctmgr's output: a whole number, or None when the field is empty (no limit)."""
    value = value.strip()
    return int(value) if value.isdigit() else None


class SlurmQueue:
    """The job limit of one user on the partitions a run submits to, and their jobs in the queue now.

    partitions : the partitions the run submits to (none: only the user's own limits apply).
    run : runs a command (a list) and returns its output, raising if it fails; replaced in tests.
    """

    def __init__(self, partitions=(), user=None, run=_run):
        self.partitions = sorted({p for p in partitions if p})
        self.user = user or os.environ.get("USER") or getpass.getuser()
        self._run = run
        self.limit, self.source = self._read_limit()

    def _read_limit(self):
        """(the tightest job limit found, where it comes from), or (None, why none was found). A job is held to
        its partition's QOS, its own QOS (the user's default) and the user's association, so the smallest of
        their limits applies."""
        try:
            qos_names = set()
            for partition in self.partitions:
                found = re.search(r"\bQoS=(\S+)", self._run(["scontrol", "show", "partition", partition, "--oneliner"]))
                if found and found.group(1) not in ("N/A", "(null)"):
                    qos_names.add(found.group(1))
            limits = []
            rows = self._run(["sacctmgr", "--noheader", "--parsable2", "show", "association", f"where user={self.user}",
                              "format=Partition,MaxSubmitJobs,DefaultQOS"])
            for row in rows.splitlines():
                fields = row.split("|")
                if len(fields) < 3 or (fields[0] and self.partitions and fields[0] not in self.partitions):
                    continue
                if _limit(fields[1]) is not None:
                    limits.append((_limit(fields[1]), f"the association of user {self.user}"))
                if fields[2].strip():
                    qos_names.add(fields[2].strip())
            if qos_names:
                rows = self._run(["sacctmgr", "--noheader", "--parsable2", "show", "qos",
                                  f"where name={','.join(sorted(qos_names))}", "format=Name,MaxSubmitJobsPerUser"])
                for row in rows.splitlines():
                    fields = row.split("|")
                    if len(fields) >= 2 and _limit(fields[1]) is not None:
                        limits.append((_limit(fields[1]), f"QOS {fields[0]}"))
        except (OSError, subprocess.SubprocessError) as error:
            return None, f"could not be read ({type(error).__name__}: {error})"
        if not limits:
            return None, "none is set"
        return min(limits)

    def jobs_in_queue(self):
        """How many jobs the user has in the queue now, every state counted (each element of a job array is one),
        or None if squeue cannot be run."""
        try:
            output = self._run(["squeue", "--noheader", "--array", f"--user={self.user}", "--format=%i"])
        except (OSError, subprocess.SubprocessError):
            return None
        return sum(1 for line in output.splitlines() if line.strip())
