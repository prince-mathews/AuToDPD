"""Plain-text progress logging alongside whatever's printed live, so long
unattended runs are checkable from outside the notebook/script (e.g.
`tail -f`) and survive a kernel restart."""

from datetime import datetime

from tqdm.auto import tqdm


class Logger:
    def __init__(self, log_path):
        self.log_path = log_path

    def __call__(self, msg, echo=True):
        """Appends `msg` to the log file and, with `echo` (default), prints it. Printing goes through
        `tqdm.write`, so a progress bar on screen stays intact. echo=False writes to the file only,
        e.g. for periodic status lines that a progress bar already shows on screen."""
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        if echo:
            tqdm.write(line)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")
