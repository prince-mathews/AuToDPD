"""Where each configuration came from, and how the lowest-energy configuration
evolves as the solute concentration rises.

Works on the results table the search saves (`Search.run()` return
value / `out_path` pickle). Every row carries `origin`, `parent` (the lowest-energy
parent that produced it, as a sorted site-index tuple; None when it has none),
`parent_energy`, `delta_vs_parent`, `selected_as` and `round_rank`. Only the
lowest-energy parent is recorded, so lineage is a tree: following `parent`
from any configuration leads back to n_solute=1 (or to the round where a
parentless draw entered).

`origin` depends on the strategy. Beam search: 'seed', 'beam' (grown from a survivor) or
'exploration' (a UCB draw, parentless). Genetic algorithm: 'seed', 'extension' (a survivor of the
previous round grown by one site), 'random' (parentless fill of generation 0), 'crossover' (its
`parent2` column holds the other parent) and 'mutation'; a crossover or mutation child's parent is a
configuration of the same round, so its lineage runs through the generations.

A winner that does not descend from the previous winner is reported as a
*possible* rearrangement: it can be real, or the beam can have missed a better
path to it.
"""

import pandas as pd

from autodpd.odyssey.strategies.base import eligible


def _key(config):
    return tuple(sorted(config))


def _rows_by_config(df):
    return {row.Site_indices: row for row in df.itertuples(index=False)}


def site_labels(df):
    """{site index: label}, recovered from the 'Site_labels' column."""
    labels = {}
    for row in df.itertuples(index=False):
        for idx, label in zip(row.Site_indices, row.Site_labels.split("_")):
            labels[idx] = label
    return labels


def best_per_n(df):
    """Lowest-energy configuration at each n_solute -- the phases that go into the
    defect phase diagram. Configurations left out of the search (`Excluded`) are skipped."""
    rows = []
    for n_solute, group in eligible(df).groupby("n_solute"):
        best = min(group.itertuples(index=False), key=lambda r: (r.Energy, r.Site_indices))
        rows.append({"n_solute": n_solute, "Site_indices": best.Site_indices,
                     "Site_labels": best.Site_labels, "Energy": best.Energy})
    return pd.DataFrame(rows, columns=["n_solute", "Site_indices", "Site_labels", "Energy"])


def dpd_structures(out_path, dpd=None, temperature=0, stable_only=False):
    """The configurations in the defect phase diagram, with their structures: the lowest-energy configuration
    of every finished round of the search writing to `out_path`, as the search puts it in the diagram. Works
    after any number of rounds, also while the search runs; one round's structures are read at a time.

    Columns: Phase (its label in the diagram, e.g. 'n=3'), n_solute, Energy, Site_labels, Site_indices,
    Job_name, Initial_structure (as constructed), Final_structure (relaxed). With the diagram `dpd` (e.g.
    `SearchResult.dpd`) also Stable (on the lowest-energy envelope at `temperature` within the diagram's
    chemical potential range) and Stable_from, Stable_to (that range [eV], NaN if not stable);
    `stable_only=True` keeps only the stable ones. The clean defect is not included: it is not in the results.
    Configurations left out of the search (`Excluded`) are skipped, as the search skipped them.
    """
    from autodpd.odyssey.results_store import load_results, read_round, saved_rounds

    if stable_only and dpd is None:
        raise ValueError("stable_only needs the phase diagram: pass dpd=... (e.g. SearchResult.dpd)")
    rounds = saved_rounds(out_path)
    tables = (read_round(out_path, n) for n in rounds) if rounds else [load_results(out_path)]
    rows = []
    for table in tables:
        if table is None or len(table) == 0:
            continue
        for n_solute, group in eligible(table).groupby("n_solute"):
            best = min(group.itertuples(index=False), key=lambda r: (r.Energy, r.Site_indices))._asdict()
            rows.append({"Phase": f"n={n_solute}", "n_solute": n_solute, "Energy": best["Energy"],
                         "Site_labels": best["Site_labels"], "Site_indices": best["Site_indices"],
                         "Job_name": best.get("Job_name"), "Initial_structure": best.get("Initial_structure"),
                         "Final_structure": best.get("Final_structure")})
    columns = ["Phase", "n_solute", "Energy", "Site_labels", "Site_indices", "Job_name", "Initial_structure",
               "Final_structure"]
    result = pd.DataFrame(rows, columns=columns).sort_values("n_solute").reset_index(drop=True)
    if dpd is None:
        return result
    return _with_stability(result, dpd, temperature, stable_only)


def _with_stability(table, dpd, temperature, stable_only):
    """`table` with the Stable, Stable_from and Stable_to columns from the diagram `dpd`."""
    import numpy as np

    if dpd._energies is None:
        dpd._compute_energies()
    index = {label: i for i, label in enumerate(dpd.labels)}
    for row in table.itertuples(index=False):
        if row.Phase not in index:
            raise ValueError(f"phase {row.Phase} of the results is not in the diagram given; pass the diagram of "
                             f"this search (SearchResult.dpd)")
        e_alloy = dpd.phases[index[row.Phase]]["e_alloy"]
        if not np.allclose(e_alloy, row.Energy):
            raise ValueError(f"phase {row.Phase} has the energy {row.Energy} eV in the results but {e_alloy} eV in "
                             f"the diagram given; pass the diagram of this search (SearchResult.dpd)")
    t = int(np.argmin(np.abs(dpd.temperatures - temperature)))
    order, ordered_mu, _ = dpd.get_stable_phases(dpd._energies[:, t])
    window = {phase: (float(ordered_mu[k]), float(ordered_mu[k + 1])) for k, phase in enumerate(order)}
    table = table.copy()
    spans = [window.get(index[phase]) for phase in table["Phase"]]
    table["Stable"] = [span is not None for span in spans]
    table["Stable_from"] = [span[0] if span else float("nan") for span in spans]
    table["Stable_to"] = [span[1] if span else float("nan") for span in spans]
    if stable_only:
        table = table[table["Stable"]].reset_index(drop=True)
    return table


def lineage(df, config, _rows=None):
    """Chain of ancestors of `config`, oldest first, ending with `config`
    itself. Each step is a dict with n_solute, config, Sites, Energy, origin and
    selected_as. The chain starts at n_solute=1 for configurations grown from a seed, or at
    the parentless draw (exploration or random) that entered the search."""
    rows = _rows if _rows is not None else _rows_by_config(df)
    key = _key(config)
    if key not in rows:
        raise KeyError(f"configuration {key} is not in the results table")
    chain = []
    while key is not None and key in rows:
        r = rows[key]
        chain.append({"n_solute": r.n_solute, "config": key, "Site_labels": r.Site_labels, "Energy": r.Energy,
                      "origin": r.origin, "selected_as": r.selected_as})
        key = r.parent if isinstance(r.parent, tuple) else None
    return chain[::-1]


def evolution_table(df):
    """One row per n_solute: the best configuration, the sites added to and removed
    from the previous best, and whether it descends from the previous best
    (continuous growth) or not (possible rearrangement). Added/removed sites
    are given by label."""
    best = best_per_n(df)
    labels = site_labels(df)
    rows_by_config = _rows_by_config(df)
    out, prev = [], None
    for r in best.itertuples(index=False):
        cur = set(r.Site_indices)
        if prev is None:
            added, removed, descends = sorted(cur), [], None
        else:
            added, removed = sorted(cur - set(prev)), sorted(set(prev) - cur)
            chain = lineage(df, r.Site_indices, rows_by_config)
            descends = prev in {step["config"] for step in chain}
        out.append({"n_solute": r.n_solute, "config": r.Site_indices, "Energy": r.Energy,
                    "added": [labels[i] for i in added], "removed": [labels[i] for i in removed],
                    "descends_from_previous_best": descends})
        prev = r.Site_indices
    return pd.DataFrame(out, columns=["n_solute", "config", "Energy", "added", "removed",
                                      "descends_from_previous_best"])


def takeover_report(df):
    """For every n_solute where the lowest-energy configuration does not descend
    from the previous one: the winner's full lineage, the fork point (the
    largest configuration both chains share, None if they share nothing),
    whether the winner entered by exploration, and which of its ancestors were
    kept only through a momentum slot."""
    best = best_per_n(df)
    rows_by_config = _rows_by_config(df)
    out = []
    for prev, cur in zip(best.itertuples(index=False), best.iloc[1:].itertuples(index=False)):
        winner_chain = lineage(df, cur.Site_indices, rows_by_config)
        winner_configs = [step["config"] for step in winner_chain]
        if prev.Site_indices in winner_configs:
            continue
        previous_configs = {step["config"] for step in lineage(df, prev.Site_indices, rows_by_config)}
        common = previous_configs & set(winner_configs)
        out.append({
            "n_solute": cur.n_solute,
            "previous_winner": prev.Site_indices,
            "winner": cur.Site_indices,
            "fork_point": max(common, key=len) if common else None,
            "entered_by_exploration": winner_chain[0]["origin"] in ("exploration", "random"),
            "momentum_steps": [step["config"] for step in winner_chain if step["selected_as"] == "momentum"],
            "winner_lineage": winner_configs,
        })
    return pd.DataFrame(out, columns=["n_solute", "previous_winner", "winner", "fork_point",
                                      "entered_by_exploration", "momentum_steps", "winner_lineage"])


def plot_occupancy_map(df, sites=None, path=None):
    """Which sites the lowest-energy configuration occupies at each n_solute.
    Rows where the winner changed lineage (possible rearrangements) have their
    n_solute label in red. `sites` is the list of site labels in index order
    (defaults to labels recovered from the results table)."""
    import matplotlib.pyplot as plt
    import numpy as np

    best = best_per_n(df)
    labels = site_labels(df)
    n_sites = len(sites) if sites is not None else max(labels) + 1
    names = list(sites) if sites is not None else [labels.get(i, str(i)) for i in range(n_sites)]

    grid = np.zeros((len(best), n_sites))
    for row, cfg in enumerate(best["Site_indices"]):
        grid[row, list(cfg)] = 1.0

    fig, ax = plt.subplots(figsize=(max(6, 0.3 * n_sites), max(3, 0.35 * len(best))))
    ax.imshow(grid, aspect="auto", cmap="Greys", vmin=0, vmax=1, origin="lower")
    ax.set_xticks(range(n_sites))
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(best)))
    ax.set_yticklabels(best["n_solute"].tolist())
    takeovers = set(takeover_report(df)["n_solute"])
    for tick, n_solute in zip(ax.get_yticklabels(), best["n_solute"]):
        if n_solute in takeovers:
            tick.set_color("red")
    ax.set_xlabel("site")
    ax.set_ylabel("n_solute (red = winner changed lineage)")
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, ax
