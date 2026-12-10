"""What is kept on disk WHILE a round runs, so an interrupted round resumes instead of starting over.

The checkpoint (`autodpd.odyssey.checkpoint`) is only written when a round has finished. Two
files next to it cover the round in progress:

`<checkpoint_path>.round_plan`     the candidate list, frozen when the round (or, for strategies
                                   that plan in several batches, each batch) starts. Candidates may
                                   depend on random draws or on the search state, so a resumed round
                                   has to reuse the list instead of drawing a new one. Written atomically.
`<checkpoint_path>.round_results`  one pickled results row per finished candidate, appended as each
                                   result arrives. A record cut short by a crash is dropped on load.

Both are deleted when the round completes. To start an interrupted round over, delete them (along
with the checkpoint if you are starting the whole search over).
"""

import os
import pickle

from autodpd.odyssey.checkpoint import write_pickle_atomically


class RoundState:
    def __init__(self, checkpoint_path):
        self.plan_path = f"{checkpoint_path}.round_plan"
        self.results_path = f"{checkpoint_path}.round_results"

    def start(self, n_solute, plan):
        """Freezes `plan` (a dict of plain data) as the plan of this round and drops any results
        left over from another one."""
        self._remove(self.results_path)
        write_pickle_atomically({**plan, "n_solute": n_solute}, self.plan_path)

    def update_plan(self, n_solute, plan):
        """Replaces the frozen plan of the round in progress, keeping the results saved so far
        (`start` drops them). For rounds that plan their batches one after another."""
        write_pickle_atomically({**plan, "n_solute": n_solute}, self.plan_path)

    def load_plan(self, n_solute=None):
        """The frozen plan of the round in progress, or None. With `n_solute`, only a plan made
        for that round counts."""
        if not os.path.exists(self.plan_path):
            return None
        try:
            with open(self.plan_path, "rb") as f:
                plan = pickle.load(f)
        except Exception:  # unreadable: treat as absent, the round then starts over
            return None
        if n_solute is not None and plan.get("n_solute") != n_solute:
            return None
        return plan

    def append(self, row):
        """Adds one finished candidate's results row."""
        with open(self.results_path, "ab") as f:
            pickle.dump(row, f)
            f.flush()

    def load_rows(self, n_solute, repair=True):
        """Results rows saved for this round, one per candidate. A torn record at the end (the
        process died mid-write) is dropped, and with `repair` cut off the file so later appends
        stay readable."""
        if not os.path.exists(self.results_path):
            return []
        rows, good_end = {}, 0
        with open(self.results_path, "rb") as f:
            while True:
                try:
                    row = pickle.load(f)
                except EOFError:
                    break
                except Exception:  # a record cut short by a crash
                    break
                good_end = f.tell()
                if row.get("n_solute") == n_solute:
                    rows[tuple(row["Site_indices"])] = row
        if repair and good_end < os.path.getsize(self.results_path):
            with open(self.results_path, "r+b") as f:
                f.truncate(good_end)
        return list(rows.values())

    def clear(self):
        self._remove(self.plan_path)
        self._remove(self.results_path)

    @staticmethod
    def _remove(path):
        if os.path.exists(path):
            os.remove(path)
