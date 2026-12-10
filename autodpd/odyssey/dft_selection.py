"""Which configurations of a round go to DFT.

The aim is that the truly lowest-energy configuration is not missed because the machine-learned
potential (MLIP) ranked it too high, not to measure how well the MLIP and DFT agree. So the
selection is the lowest MLIP energies plus a few more spread over the energy range just above them,
where a mis-ranked configuration is most likely to be hiding.
"""

import numpy as np


def select_for_dft(round_df, n_lowest=25, n_spread=5, energy_window=None, already_selected=()):
    """Site tuples (`Site_indices`) of the configurations to verify with DFT, lowest MLIP energy first.

    n_lowest : the configurations with the lowest MLIP energy.
    n_spread : further configurations spaced evenly in energy rank over the rest of the round, or over
        the part of it within `energy_window` eV of the lowest energy when that is given. All of them
        if fewer remain.
    already_selected : site tuples sent to DFT before; they are skipped, not counted.
    """
    if n_lowest < 0 or n_spread < 0:
        raise ValueError(f"n_lowest ({n_lowest}) and n_spread ({n_spread}) must not be negative")
    skip = {tuple(sorted(t)) for t in already_selected}
    ranked = round_df.sort_values("Energy", kind="stable")
    best_energy = ranked["Energy"].iloc[0] if len(ranked) else None
    ranked = ranked[np.array([tuple(sorted(t)) not in skip for t in ranked["Site_indices"]], dtype=bool)]

    lowest = ranked.iloc[:n_lowest]
    rest = ranked.iloc[n_lowest:]
    if energy_window is not None:
        rest = rest[rest["Energy"] <= best_energy + energy_window]
    if len(rest) <= n_spread:
        spread = rest
    else:
        # the middle of each of n_spread equal slices of the remaining ranks, so one pick lands
        # mid-range and five land at 10, 30, 50, 70 and 90 per cent of it
        positions = ((np.arange(n_spread) + 0.5) * len(rest) / n_spread).astype(int)
        spread = rest.iloc[positions]
    return [tuple(sorted(t)) for t in [*lowest["Site_indices"], *spread["Site_indices"]]]
