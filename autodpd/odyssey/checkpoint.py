"""Round-by-round checkpointing so a search can resume after a kernel
restart or interruption without starting over from n_solute=1.

Deliberately stores no job-name strings, only site positions/results, so
it's safe to resume across notebook/script versions (e.g. after the job
naming scheme changes).

Every file is written to a temporary name first and then renamed over the real one, so a crash
in the middle of a save leaves the previous complete file in place instead of a truncated one.

The strategy keeps its own state in the checkpoint (`Strategy.state_dict`), and a checkpoint can
only be resumed with the strategy that wrote it.

The checkpoint also records what the search calculates (`autodpd.odyssey.search_identity`): the solute, the
structure and the calculation settings. A search that differs in one of them cannot resume from it. Other
settings (max_calculations_per_round, the strategy's settings, ...) may change between runs; they apply to the
rounds that have not run yet.
"""

import os
import pickle


def write_atomically(path, write):
    """Calls `write(temporary_path)` and then renames the temporary file to `path`.
    The temporary file keeps `path`'s file name after a prefix, so a writer that picks its
    compression from the extension (pandas' `to_pickle` with ".gz") still does."""
    folder, name = os.path.split(path)
    temporary_path = os.path.join(folder, f".tmp-{os.getpid()}-{name}")
    try:
        write(temporary_path)
        os.replace(temporary_path, path)
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def write_pickle_atomically(obj, path):
    def write(temporary_path):
        with open(temporary_path, "wb") as f:
            pickle.dump(obj, f)
            f.flush()
            os.fsync(f.fileno())  # on disk before the rename makes it the real file

    write_atomically(path, write)


def save_checkpoint(checkpoint_path, strategy_name, strategy_state, mu_history, last_completed_n_solute,
                    sites=None, identity=None):
    """`strategy_state` is whatever the strategy's `state_dict()` returned; the strategy's name is
    stored with it so a checkpoint is never handed to a different strategy. `sites` (the site
    labels, in order) lets a resume check that the site positions in the state still mean the same
    sites, and `identity` (`search_identity`) that it is the same search."""
    write_pickle_atomically({
        "sites": None if sites is None else [str(label) for label in sites],
        "identity": identity,
        "strategy": strategy_name,
        "strategy_state": strategy_state,
        "mu_history": mu_history,
        "last_completed_n_solute": last_completed_n_solute,
    }, checkpoint_path)


def load_checkpoint(checkpoint_path):
    """Returns the checkpoint dict, or None if no checkpoint exists."""
    if not os.path.exists(checkpoint_path):
        return None
    with open(checkpoint_path, "rb") as f:
        return pickle.load(f)
