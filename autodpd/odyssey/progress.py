"""`round_progress`: how far the round in progress has got, read from the files
`autodpd.odyssey.round_state` keeps on disk. It only reads, so it can run from another notebook
or a shell while the search is running."""

import os
import time

from autodpd.odyssey.checkpoint import load_checkpoint
from autodpd.odyssey.round_state import RoundState


def round_progress(checkpoint_path, show=True):
    """Progress of the round that is running (or was interrupted), as a dict with
    n_solute, n_candidates, n_done, fraction_done, best_energy (eV, None before the first result)
    and seconds_since_last_result (None before the first result); None if no round is in progress.
    Prints a one-line summary unless `show` is False."""
    state = RoundState(checkpoint_path)
    plan = state.load_plan()
    if plan is None:
        completed = load_checkpoint(checkpoint_path)
        if show:
            if completed is None:
                print("No round in progress and no checkpoint: the search has not started yet.")
            else:
                print(f"No round in progress; last completed n_solute={completed['last_completed_n_solute']}.")
        return None

    n_solute = plan["n_solute"]
    rows = state.load_rows(n_solute, repair=False)
    n_candidates = len(plan["candidates"])
    energies = [row["Energy"] for row in rows]
    last_write = os.path.getmtime(state.results_path) if rows else None
    progress = {
        "n_solute": n_solute,
        "n_candidates": n_candidates,
        "n_done": len(rows),
        "fraction_done": len(rows) / n_candidates if n_candidates else 1.0,
        "best_energy": min(energies) if energies else None,
        "seconds_since_last_result": time.time() - last_write if last_write else None,
    }
    if show:
        best = f"{progress['best_energy']:.4f} eV" if energies else "none yet"
        ago = (f", last result {progress['seconds_since_last_result'] / 60:.1f} min ago"
               if last_write else "")
        print(f"n_solute={n_solute}: {progress['n_done']} of {n_candidates} candidates have results "
              f"({100 * progress['fraction_done']:.1f} %), best energy so far {best}{ago}")
    return progress
