"""Stopping rule for the beam search and its progress plot. The mu* it tracks is
`autodpd.dpd.effective_chemical_potential`."""

import matplotlib.pyplot as plt
from IPython.display import clear_output


def update_progress_plot(mu_history, stop_after_n_positive_mu_star, defect_name):
    clear_output(wait=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    n_vals = list(mu_history.keys())
    mu_vals = list(mu_history.values())
    about_to_stop = (
        len(mu_vals) >= stop_after_n_positive_mu_star and all(v > 0 for v in mu_vals[-stop_after_n_positive_mu_star:])
    )  # only true with enough points
    colors = [
        "crimson" if about_to_stop and n > max(n_vals, default=0) - stop_after_n_positive_mu_star else
        ("darkorange" if mu > 0 else "steelblue")
        for n, mu in mu_history.items()
    ]
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.plot(n_vals, mu_vals, "-", color="gray", lw=1, zorder=1)
    ax.scatter(n_vals, mu_vals, c=colors, zorder=2, s=50)
    ax.set_xlabel("n_solute")
    ax.set_ylabel("mu*(n)  [eV, relative to bulk solute]")
    ax.set_title(f"{defect_name}: effective chemical potential vs. concentration")
    plt.tight_layout()
    plt.show()
    plt.close(fig)  # a figure left open stays in memory for the rest of the run


def has_stopped(mu_history, stop_after_n_positive_mu_star):
    recent = list(mu_history.values())[-stop_after_n_positive_mu_star:]
    return len(mu_history) >= stop_after_n_positive_mu_star and all(v > 0 for v in recent)
