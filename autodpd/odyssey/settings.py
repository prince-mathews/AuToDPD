"""Parameter groups for `autodpd.odyssey.search.Search`, so its constructor
takes a handful of meaningful objects instead of two dozen loose keyword arguments.

`SearchSettings` holds the knobs a user tunes that do not depend on the search algorithm
(compute spend, stopping, polling, restarts); `ThermoReferences` holds the reference energies and
cell quantities the thermodynamics are computed from. Only `max_calculations_per_round` (and the
five references) must be given -- everything else has a working default.

Settings of the algorithm itself live with the strategy: `BeamSearchSettings` or `GeneticSettings`
(`autodpd.odyssey.strategies`), passed to the search as `strategy=`.
"""

from dataclasses import dataclass
from typing import Optional, Union

@dataclass
class SearchSettings:
    """
    max_calculations_per_round : max real calculations to run per round (e.g. GRACE
        evaluations); no round exceeds it. The beam strategy calculates every distinct
        configuration of a round that fits in it; once a round does not, it splits it between
        growing parents and exploration (`exploration_fraction`).
    stop_after_n_positive_mu_star : consecutive n_solute levels of positive mu* required to stop.
    poll_interval : seconds between status checks while waiting on a round.
    max_restarts : times a failed candidate is resubmitted before giving up on it.
    resume_interrupted_round : what to do when the checkpoint shows a round that was interrupted
        after some candidates already had results. True continues it (only the missing candidates
        are submitted), False starts that round over, "ask" (default) asks at the prompt, and
        continues if there is no terminal to ask on.
    n_solute_min, n_solute_max : optionally pin the range of concentrations of interest.
        n_solute_max REPLACES mu*-based early stopping (the search runs the full range);
        n_solute_min is validated only, since growth always starts from n_solute=1.
    sliding_tolerance : every relaxation is checked for grains sliding against each other and for changes at the
        undecorated interface (`autodpd.odyssey.relaxation_check`); one that slid or changed by more than this
        [A] is flagged (`Flagged_relaxation` column) and counted in the log.
    exclude_sliding : False (default) only reports flagged relaxations. True leaves them out of what is carried
        into the next round, of the round's best energy and mu*, of the phase diagram and of DFT verification;
        they are still calculated and kept in the results (`Excluded` column). The real remedy is usually
        `run_search(..., fix_grain_interiors=...)`, which stops the grains from sliding.
    """

    max_calculations_per_round: int
    stop_after_n_positive_mu_star: int = 3
    poll_interval: int = 60
    max_restarts: int = 3
    resume_interrupted_round: Union[bool, str] = "ask"
    n_solute_min: Optional[int] = None
    n_solute_max: Optional[int] = None
    sliding_tolerance: float = 0.5
    exclude_sliding: bool = False

    def __post_init__(self):
        if not self.sliding_tolerance > 0:
            raise ValueError(f"sliding_tolerance ({self.sliding_tolerance!r}) must be a positive distance in Angstrom")
        if self.resume_interrupted_round not in (True, False, "ask"):
            raise ValueError(f"resume_interrupted_round ({self.resume_interrupted_round!r}) must be True, "
                             f"False or \"ask\"")
        if self.n_solute_min is not None and self.n_solute_max is not None and self.n_solute_min > self.n_solute_max:
            raise ValueError(f"n_solute_min ({self.n_solute_min}) must be <= n_solute_max ({self.n_solute_max})")


@dataclass
class DftSettings:
    """
    Which configurations of each round go to DFT, and how often a failed one is retried
    (see `autodpd.odyssey.dft_selection` and `autodpd.odyssey.dft_stage`).

    n_lowest : configurations with the lowest MLIP energy sent to DFT after every round.
    n_spread : further configurations spread over the energy range above them, so one the MLIP
        ranked too high is still checked.
    energy_window : if given, the spread is taken only from within this many eV of the lowest
        MLIP energy of the round; None uses the whole round.
    max_restarts : times a killed, aborted or unconverged DFT job is submitted again before it waits
        for your decision. DFT calculations have to converge, so this is high (default 100); it
        only stops a configuration that restarting does not get anywhere.
    """

    n_lowest: int = 25
    n_spread: int = 5
    energy_window: Optional[float] = None
    max_restarts: int = 100

    def __post_init__(self):
        if self.n_lowest < 0 or self.n_spread < 0 or self.max_restarts < 0:
            raise ValueError("n_lowest, n_spread and max_restarts must not be negative")
        if self.energy_window is not None and self.energy_window < 0:
            raise ValueError(f"energy_window ({self.energy_window}) must not be negative")


@dataclass
class ThermoReferences:
    """
    energy_clean_defect : energy of the clean (undecorated) defect cell, scaled to the simulated cell.
    n_atoms_cell : atom count of the full simulated cell (never halved).
    mu_host, mu_solute_bulk : per-atom energies of the host and of the solute's bulk phase.
    clean_defect_formation_energy : formation energy per area of the decorated interface when clean [eV/A^2].
        None (default) for a cell of two equivalent interfaces, where it follows from energy_clean_defect.
        `run_search` works it out for other cells (see "Cells with vacuum" in the README) and uses a value
        given instead.

    The defect area is not given: `run_search` computes it from the cell (`defect_cell_reduction.defect_area`).
    """

    energy_clean_defect: float
    n_atoms_cell: int
    mu_host: float
    mu_solute_bulk: float
    clean_defect_formation_energy: Optional[float] = None
