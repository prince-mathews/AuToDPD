from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import warnings

# where the phase boundary labels go: height in axes fraction and vertical alignment
_LABEL_PLACEMENT = {'top': (0.98, 'top'), 'middle': (0.5, 'center'), None: None}

_LABEL_GAP = 4  # [pixels] between boundary labels that would otherwise touch


def _stagger(ax, texts, placement):
    """Moves the phase boundary labels `texts` (left to right, rotated by 90 degrees) to further rows
    where they would overlap a label on their left: down from the top, or alternately below and above
    the middle. A label goes to the first row where it is clear of the labels already there; if no row
    within the axes is clear, to the row whose last label ends furthest to the left."""
    extents = [t.get_window_extent() for t in texts]
    step = (max(e.height for e in extents) + _LABEL_GAP) / ax.bbox.height  # one row, in axes fraction
    start = _LABEL_PLACEMENT[placement][0]
    if placement == 'top':
        offsets = [-k for k in range(int((start - 0.02) / step) + 1)]
    else:
        reach = int((0.5 - 0.02 - 0.5 * step) / step)
        offsets = [0] + [o for k in range(1, reach + 1) for o in (-k, k)]
    right_edge = [-np.inf] * len(offsets)  # where the last label of each row ends [pixels]
    for text, extent in zip(texts, extents):
        clear = [r for r in range(len(offsets)) if extent.x0 > right_edge[r] + _LABEL_GAP]
        row = clear[0] if clear else int(np.argmin(right_edge))
        right_edge[row] = extent.x1
        text.set_y(start + offsets[row] * step)


_DEFAULT_RANGE_WIDTH = 2.0  # [eV] width of the automatic range while no phase boundary exists


@dataclass(frozen=True)
class AutoRange:
    """
    How the chemical potential range of a :class:`DefectPhaseDiagram` follows its phases
    (``mu_solute='auto'`` means ``AutoRange()``).

    The range starts ``margin`` below the lowest chemical potential at which the stable phase
    changes and ends at ``upper``, or ``margin`` above the highest such change if that lies higher.
    The ends are then rounded outwards, so no phase change is ever cut off.

    Parameters
    ----------
    upper : float
        Upper end of the range [eV], unless a phase change lies above ``upper - margin``.
    margin : float
        Smallest distance [eV] between the outermost phase changes and the ends of the range.
    margin_fraction : float
        The distance is at least this fraction of the span between the outermost phase changes,
        so a diagram that covers many eV gets a proportionally wider border.
    round_to : float
        The ends of the range are rounded outwards to multiples of this [eV]; 0 turns it off.
    """

    upper: float = 0.5
    margin: float = 0.5
    margin_fraction: float = 0.1
    round_to: float = 0.1

    def __post_init__(self):
        for name in ("margin", "margin_fraction", "round_to"):
            if getattr(self, name) < 0:
                raise ValueError(f"AutoRange.{name} must not be negative; got {getattr(self, name)!r}")

    def limits(self, boundaries):
        """``(low, high)`` for the chemical potentials ``boundaries`` at which the stable phase changes."""
        if not len(boundaries):  # one phase, or all parallel: nothing changes anywhere
            return self.upper - _DEFAULT_RANGE_WIDTH, self.upper
        lowest, highest = min(boundaries), max(boundaries)
        margin = max(self.margin, self.margin_fraction * (highest - lowest))
        low, high = lowest - margin, max(self.upper, highest + margin)
        if self.round_to:
            step = self.round_to  # the small tolerance keeps a value that is a multiple up to float noise
            low = round(float(np.floor(low / step + 1e-9) * step), 10)
            high = round(float(np.ceil(high / step - 1e-9) * step), 10)
        return float(low), float(high)


def effective_chemical_potential(e_alloy, e_pure, n_solute, mu_host, mu_solute_bulk):
    """
    Effective chemical potential mu* of a configuration: the average energy per
    solute atom at the defect minus the chemical potential of the solute in its
    pure bulk,

    .. code-block:: none

        Δμ* = (E_alloy - E_pure + n·μ_host) / n - μ_bulk

    where the energy per solute atom is taken relative to the clean defect
    (``E_pure``), with the n replaced host atoms returned to the bulk at
    ``μ_host``. Equivalently, it is the solute chemical potential (relative to
    bulk, the ``Delta_mu_solute`` axis of the diagram) at which the decorated
    phase becomes as stable as the clean reference defect, as follows.

    Take the clean defect as the phase added with ``n_solute=0`` and
    ``e_alloy = e_pure = E_clean``, and a decorated phase with ``n_solute=n``,
    ``e_alloy=E_alloy`` and the same ``e_pure = E_clean``, in the same
    supercell (same ``N`` and ``A``). With the one-decorated-interface formation
    energy used by :meth:`DefectPhaseDiagram.add_phase`

    .. code-block:: none

        E_f = [2·E_alloy - E_pure - (N - 2n)·μ_host - 2n·(μ_bulk + Δμ)] / (2·A)

    the clean phase gives ``E_f = (E_clean - N·μ_host) / (2·A)``, a flat line
    that does not depend on Δμ. Setting the two equal, N and A cancel and

    .. code-block:: none

        Δμ* = (E_alloy - E_pure) / n + μ_host - μ_bulk

    Above Δμ* the decorated phase has the lower formation energy (its line
    falls with Δμ, the clean one is flat); below it the clean defect does. A
    positive Δμ* means the solute would have to be richer than the bulk solute
    phase for the decoration to win, i.e. the configuration is thermodynamically
    inaccessible. This is the same crossing that
    :meth:`DefectPhaseDiagram.get_stable_phases` finds numerically for any two
    phases; this closed form is only for a decorated phase against the clean
    reference.

    Parameters
    ----------
    e_alloy : float
        Total energy of the supercell with ``n_solute`` solute atoms [eV].
    e_pure : float
        Total energy of the same supercell without solute [eV].
    n_solute : int
        Number of solute atoms (``n_solute > 0``).
    mu_host : float
        Chemical potential of the host element [eV/atom].
    mu_solute_bulk : float
        Energy per atom of the bulk solute reference [eV/atom].

    Returns
    -------
    float
        Δμ* [eV].
    """
    return (e_alloy - e_pure) / n_solute + mu_host - mu_solute_bulk


def lower_envelope_breakpoints(intercepts, slopes):
    """
    Chemical potentials at which the lowest of the lines ``a + s * mu`` changes from one line to another.

    Walks the lower envelope over the whole real line, starting from the line that is lowest at
    ``mu -> -inf`` (the one with the largest slope). Parallel lines are reduced to the lowest one.

    Parameters
    ----------
    intercepts, slopes : array-like, shape (n_lines,)
        Intercept and slope of each line.

    Returns
    -------
    list of float
        The breakpoints in increasing order; empty if one line is the lowest everywhere.
    """
    a = np.asarray(intercepts, dtype=float)
    s = np.asarray(slopes, dtype=float)
    order = sorted(range(len(a)), key=lambda i: (-s[i], a[i]))
    lines = []
    for i in order:
        if lines and np.isclose(s[i], s[lines[-1]]):
            continue  # parallel to a lower line
        lines.append(i)

    breakpoints = []
    active, current = lines[0], -np.inf
    while True:
        best = None
        for j in lines:
            if s[j] < s[active] and not np.isclose(s[j], s[active]):
                x = (a[j] - a[active]) / (s[active] - s[j])
                if x > current and (best is None or x < best[0] or (x == best[0] and s[j] < s[best[1]])):
                    best = (x, j)
        if best is None:
            return breakpoints
        breakpoints.append(float(best[0]))
        current, active = best


class DefectPhaseDiagram:
    """
    Constructs and plots defect phase diagrams (DPD) for a given chemical
    potential range and defect formation energies.

    The diagram identifies which defect phase is thermodynamically stable
    at each value of the solute chemical potential by finding the lowest
    formation energy envelope and the intersections between competing phases.

    All supercells are assumed to be fully periodic, containing two defects
    (e.g. grain boundaries or stacking faults) by construction. Formation energies are
    normalised per unit area of the defect interface.

    Uses a registry-style API: phases are added one at a time via
    :meth:`add_phase`, and formation energies are computed lazily on the
    first call to a plot method.

    Parameters
    ----------
    solute_element : str
        Symbol of the solute element (used for axis labels, e.g. ``'Al'``).
    mu_solute : array-like, shape (2,) or (N,), ``'auto'`` or :class:`AutoRange`
        Chemical potential range of the solute element [eV]. Only the first
        and last values are used to define the range endpoints. With
        ``'auto'`` (or an :class:`AutoRange` to change its settings) the range
        follows the phases: it is worked out from the chemical potentials at
        which the stable phase changes, with a border and rounded ends (see
        :class:`AutoRange`). It is recomputed whenever phases are added, so it
        moves as the search finds phases that are stable further out.
        A given range is the part shown: the stable phases are always found
        over the automatic range widened to include it, so a range that starts
        or ends on a phase boundary still shows the right phase.
        ``dpd.mu_solute`` gives the current range.
    mu_host : float or array-like
        Chemical potential of the host element [eV]. Supply a scalar for a
        fixed value or an array of length ``len(temperatures)`` for
        temperature-dependent values.
    mu_solute_bulk : float or array-like
        Chemical potential of the solute in its reference bulk phase [eV].
        Same scalar-or-array convention as ``mu_host``.
    temperatures : float or array-like
        Temperatures [K] corresponding to the supplied energies.
    output_energy_units : {'meV', 'eV'}, optional
        Units used on the formation-energy y-axis. Default is ``'meV'``.
    colormap : str or list, optional
        A seaborn colormap name (e.g. ``'mako_r'``) or an explicit list of
        colours, one per phase. Default is ``'mako_r'``.

    Attributes
    ----------
    phases : list of dict
        Registry of phases added via :meth:`add_phase`. Each entry contains
        keys: ``label``, ``n_solute``, ``n_total``, ``e_alloy``, ``e_pure``,
        ``area``.
    labels : list of str
        Phase labels in registration order. Populated after the first call
        to a plot method or :meth:`_compute_energies`.
    palette : list
        Colours assigned to each phase. Populated after the first call to
        a plot method or :meth:`_compute_energies`.

    Examples
    --------
    >>> dpd = DefectPhaseDiagram(
    ...     solute_element='Al',
    ...     mu_solute=[-2.0, 0.0],
    ...     mu_host=-1.5,
    ...     mu_solute_bulk=-3.2,
    ...     temperatures=300,
    ... )
    >>> dpd.add_phase('Phase A', n_solute=1, n_total=96,
    ...               e_alloy=-400.1, e_pure=-398.5, area=120.0)
    >>> dpd.add_phase('Phase B', n_solute=2, n_total=96,
    ...               e_alloy=-401.3, e_pure=-398.5, area=120.0)
    >>> fig, ax = dpd.plot_at_temperature(300)
    >>> plt.show()
    """

    def __init__(
        self,
        solute_element,
        mu_solute,
        mu_host,
        mu_solute_bulk,
        temperatures,
        output_energy_units='meV',
        colormap='mako_r',
    ):
        self.element = solute_element
        if isinstance(mu_solute, str):
            if mu_solute != 'auto':
                raise ValueError(
                    f"mu_solute must be a range, 'auto' or an AutoRange; got {mu_solute!r}"
                )
            mu_solute = AutoRange()
        if isinstance(mu_solute, AutoRange):
            self._auto_range = mu_solute
            self._mu_range = np.array(mu_solute.limits([]))  # until phases are added
        else:
            self._auto_range = None
            self._mu_range = np.array([mu_solute[0], mu_solute[-1]], dtype=float)
        self.temperatures = np.atleast_1d(temperatures)
        self.mu_host = np.atleast_1d(mu_host)
        self.mu_solute_bulk = np.atleast_1d(mu_solute_bulk)
        self.output_energy_units = output_energy_units
        self.colormap = colormap

        # Internal storage
        self.phases = []
        self.intermetallics = []  # bulk phases drawn as vertical lines (add_intermetallic)
        self._energies = None  # Cached: shape (n_phases, n_temps, 2), at the ends of _calc_range
        # the range the stable phases are traced over: the given one until the energies are computed (see
        # _compute_energies)
        self._calc_range = self._mu_range

        # Axis labels and unit scale
        self._unit_scale = 1000 if output_energy_units == "meV" else 1
        self.xlabel = r"$\Delta\mu_{\rm " + str(self.element) + r"}$ [eV]"
        self.ylabel = (
            r"E$_{\rm{f}}$ [" + output_energy_units + r"/$\rm{\AA^2}$]"
        )

    @property
    def mu_solute(self):
        """The chemical potential range ``[low, high]`` [eV]. With ``mu_solute='auto'`` it
        is worked out from the phases added so far."""
        if self._auto_range is not None and self.phases and self._energies is None:
            self._compute_energies()
        return self._mu_range

    @mu_solute.setter
    def mu_solute(self, value):
        """Fixes the range to ``[value[0], value[-1]]`` (switches ``'auto'`` off)."""
        self._auto_range = None
        self._mu_range = np.array([value[0], value[-1]], dtype=float)
        self._calc_range = self._mu_range
        self._energies = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_phase(self, label, n_solute, n_total, e_alloy, area, e_pure=None, clean_formation_energy=None):
        """
        Register a defect phase with the diagram.

        Phases are stored in an internal registry and formation energies are
        recomputed lazily the next time a plot method is called. Calling this
        method invalidates any previously cached energies.

        The supercell contains two equivalent defect interfaces, unless
        ``clean_formation_energy`` is given (see below).
        The ``e_pure`` parameter controls which decoration case applies:

        **One decorated interface** (``e_pure`` provided):
            One interface carries the solute defect; the other is pure.
            Formation energy per interface:

            .. code-block:: none

                E_f = [2·E_alloy - E_pure - (N - 2n)·μ_host
                       - 2n·(μ_bulk + Δμ)] / (2·A)

            which is the clean interface's formation energy,
            (E_pure - N·μ_host) / (2·A), plus the change from the solutes,
            [E_alloy - E_pure + n·μ_host - n·(μ_bulk + Δμ)] / A. For a cell
            that is not two equivalent interfaces (more of them, or surfaces
            next to vacuum), pass the clean interface's formation energy as
            ``clean_formation_energy`` [eV/Å²]; it replaces the first term.

        **Both interfaces decorated** (``e_pure=None``):
            Both interfaces are identically decorated. ``n_solute``,
            ``n_total`` and ``e_alloy`` are per interface, i.e. half the
            supercell's values. Formation energy per interface:

            .. code-block:: none

                E_f = [E_alloy - (N - n)·μ_host - n·(μ_bulk + Δμ)] / A

        Parameters
        ----------
        label : str
            Human-readable name for the phase (used in legends and labels).
        n_solute : int
            Number of solute atoms per defect interface. For the one-decorated
            case this equals the total solute atoms in the supercell; for the
            both-decorated case this is half the supercell total.
        n_total : int
            Total number of atoms per defect interface. Same per-interface
            convention as ``n_solute``.
        e_alloy : float or array-like
            DFT total energy of the decorated supercell [eV]. Supply a scalar
            for a temperature-independent value or an array of length
            ``len(temperatures)`` for temperature-dependent energies (e.g.
            from free-energy corrections). For the both-decorated case this
            is half the supercell's energy, like ``n_total``.
        area : float
            Cross-sectional area of one defect interface [Å²] used for energy
            normalisation.
        e_pure : float, array-like, or None, optional
            DFT total energy of the pure reference supercell [eV]. Same
            scalar-or-array convention as ``e_alloy``. Set to ``None``
            (default) for the both-decorated case, where no pure reference
            is needed.
        clean_formation_energy : float, array-like, or None, optional
            Formation energy per area of the clean (undecorated) interface
            [eV/Å²], one-decorated case only. Same scalar-or-array convention
            as ``e_alloy``. None (default) takes it from ``e_pure`` for a cell
            of two equivalent interfaces.

        Warns
        -----
        UserWarning
            If ``e_alloy`` or ``e_pure`` (when provided) contains any NaN
            values the phase is skipped entirely and a warning is issued.
        UserWarning
            If a phase with the same ``label`` and the same data is already
            registered; the addition is ignored.

        Raises
        ------
        ValueError
            If a phase with the same ``label`` but different data is already
            registered.

        Examples
        --------
        One decorated interface, scalar energies:

        >>> dpd.add_phase('Phase I', n_solute=1, n_total=96,
        ...               e_alloy=-400.1, e_pure=-398.5, area=120.0)

        One decorated interface, temperature-dependent energies:

        >>> dpd.add_phase('Phase II', n_solute=2, n_total=96,
        ...               e_alloy=[-401.1, -401.3, -401.6],
        ...               e_pure=[-398.5, -398.7, -399.0],
        ...               area=120.0)

        Both interfaces decorated (no pure reference needed):

        >>> dpd.add_phase('Phase III', n_solute=1, n_total=48,
        ...               e_alloy=-401.7 / 2, area=120.0)
        """
        e_alloy = np.atleast_1d(e_alloy)

        if np.any(np.isnan(e_alloy)):
            warnings.warn(
                f"Phase '{label}' contains NaN energies and will be excluded.",
                UserWarning,
                stacklevel=2,
            )
            return

        if e_pure is not None:
            e_pure = np.atleast_1d(e_pure)
            if np.any(np.isnan(e_pure)):
                warnings.warn(
                    f"Phase '{label}' contains NaN energies and will be excluded.",
                    UserWarning,
                    stacklevel=2,
                )
                return

        if clean_formation_energy is not None:
            if e_pure is None:
                raise ValueError(
                    "clean_formation_energy belongs to the one-decorated case: pass e_pure as well"
                )
            clean_formation_energy = np.atleast_1d(np.asarray(clean_formation_energy, dtype=float))
            if np.any(np.isnan(clean_formation_energy)):
                raise ValueError(f"Phase '{label}': clean_formation_energy is NaN")

        for phase in self.phases:
            if phase['label'] != label:
                continue
            same = (
                phase['n_solute'] == n_solute
                and phase['n_total'] == n_total
                and np.isclose(phase['area'], area)
                and phase['e_alloy'].shape == e_alloy.shape
                and np.allclose(phase['e_alloy'], e_alloy)
                and (phase['e_pure'] is None) == (e_pure is None)
                and (e_pure is None or (phase['e_pure'].shape == e_pure.shape
                                        and np.allclose(phase['e_pure'], e_pure)))
                and (phase['clean_formation_energy'] is None) == (clean_formation_energy is None)
                and (clean_formation_energy is None
                     or np.allclose(phase['clean_formation_energy'], clean_formation_energy))
            )
            if not same:
                raise ValueError(
                    f"Phase '{label}' is already in the diagram with different data "
                    f"(n_solute, n_total, area or energies). Use a different label, or "
                    f"start from a new DefectPhaseDiagram if this one belongs to another run."
                )
            warnings.warn(
                f"Phase '{label}' already exists in the diagram with the same data; "
                f"this addition is ignored.",
                UserWarning,
                stacklevel=2,
            )
            return

        self.phases.append({
            'label': label,
            'n_solute': n_solute,
            'n_total': n_total,
            'e_alloy': e_alloy,
            'e_pure': e_pure,  # None signals both-decorated case
            'area': area,
            'clean_formation_energy': clean_formation_energy,  # None: from e_pure (two equivalent interfaces)
        })
        self._energies = None  # Invalidate cache

    def add_intermetallic(self, label, mu_solute):
        """
        Mark the chemical potential at which a bulk intermetallic phase takes up the solute.

        Drawn as a vertical line at ``mu_solute - mu_solute_bulk``. A defect phase that is stable only to
        the right of the lowest such line is metastable against that bulk phase: it can still
        form where the bulk phase does not nucleate. The defect phases and their boundaries are
        not changed; with ``mu_solute='auto'`` the range is widened to show the line.

        Parameters
        ----------
        label : str
            Name of the bulk phase, e.g. ``'Ni3Nb'``.
        mu_solute : float or array-like
            Chemical potential of the solute in the bulk phase [eV], on the same energy scale as
            ``mu_solute_bulk``; scalar or one value per temperature. For a compound
            with x host and y solute atoms and total energy E per formula unit, next to
            the bulk host, it is ``(E - x * mu_host) / y``.

        Raises
        ------
        ValueError
            If ``mu_solute`` is not finite, or ``label`` is already used with another value.
        """
        mu_solute = np.atleast_1d(np.asarray(mu_solute, dtype=float))
        if mu_solute.shape not in ((1,), (len(self.temperatures),)) or not np.all(np.isfinite(mu_solute)):
            raise ValueError(f"mu_solute of '{label}' must be a finite number, or one per temperature; got {mu_solute}")
        for known in self.intermetallics:
            if known['label'] == label:
                if known['mu_solute'].shape == mu_solute.shape and np.allclose(known['mu_solute'], mu_solute):
                    return
                raise ValueError(f"the intermetallic '{label}' is already in the diagram with another mu_solute")
        self.intermetallics.append({'label': label, 'mu_solute': mu_solute})
        self._energies = None  # the automatic range may change

    def _intermetallic_positions(self, intermetallic):
        """Δμ_solute [eV] of the intermetallic's line at every temperature."""
        return np.broadcast_to(intermetallic['mu_solute'] - self.mu_solute_bulk, (len(self.temperatures),))

    def get_stable_phases(self, energies_at_t):
        """
        Identify the thermodynamically stable phase at each chemical
        potential by tracing the lowest formation energy envelope.

        The phases are traced over the range the energies were computed for:
        ``mu_solute`` with ``'auto'``; for a given ``mu_solute``, that range
        widened to the automatic one, so it starts left of every phase boundary
        and the phase stable at each point is never ambiguous.
        Starting from its left end, the algorithm selects the phase with
        the lowest formation energy, then advances to the next intersection
        where a different phase becomes more stable, repeating until
        the right end.

        Parameters
        ----------
        energies_at_t : np.ndarray, shape (n_phases, 2)
            Formation energies at the two ends of that range for
            each phase at a single temperature, i.e.
            ``self._energies[:, t_idx, :]``.

        Returns
        -------
        order : list of int
            Phase indices in the order they become stable, from left to right.
        ordered_mu : list of float
            Boundary chemical potentials [eV] delimiting each stability
            window. Always satisfies ``len(ordered_mu) == len(order) + 1``;
            the first and last values are the ends of that range.
        rejected : list of int
            Sorted indices of phases that are never the lowest-energy phase
            anywhere in that range.

        Notes
        -----
        Phases with identical slopes (parallel lines) are handled by
        :meth:`_calculate_intersection`, which returns ``np.inf`` for such
        pairs, effectively excluding them from the envelope tracing.
        """
        n_p = len(self.labels)
        intersections = np.array([
            [
                self._calculate_intersection(
                    energies_at_t[i], energies_at_t[j]
                )
                for j in range(n_p)
            ]
            for i in range(n_p)
        ])

        low, high = self._calc_range
        cur_mu = low
        active = int(np.argmin(energies_at_t[:, 0]))
        order, ordered_mu = [active], [cur_mu]

        while cur_mu < high - 1e-9:
            valid_mask = (
                (intersections[active] > cur_mu + 1e-9)
                & (intersections[active] <= high)
            )
            valid_ints = intersections[active, valid_mask]
            if not len(valid_ints):
                break

            next_mu = np.min(valid_ints)
            # several lines can cross the active one at the same point; the one that is lowest
            # just to the right of it is the one with the smallest slope
            crossing = np.where(
                valid_mask & np.isclose(intersections[active], next_mu)
            )[0]
            slopes = energies_at_t[crossing, 1] - energies_at_t[crossing, 0]
            next_phase = int(crossing[np.argmin(slopes)])
            order.append(next_phase)
            ordered_mu.append(next_mu)
            active, cur_mu = next_phase, next_mu

        ordered_mu.append(high)
        rejected = sorted(set(range(n_p)) - set(order))
        return order, ordered_mu, rejected

    def _stable_windows(self, energies_at_t, low, high):
        """``[(phase index, mu_from, mu_to), ...]``: the stable phases from left to right within
        ``[low, high]``, cut to it; a phase stable only outside it is left out. The range the phases are
        traced over holds every phase boundary, so the first phase is stable all the way to the left and
        the last all the way to the right, also beyond that range."""
        order, ordered_mu, _ = self.get_stable_phases(energies_at_t)
        ordered_mu = [-np.inf] + list(ordered_mu[1:-1]) + [np.inf]
        windows = []
        for i, p_idx in enumerate(order):
            mu_s, mu_e = max(ordered_mu[i], low), min(ordered_mu[i + 1], high)
            if mu_e - mu_s > 1e-9:
                windows.append((p_idx, mu_s, mu_e))
        return windows

    def _energy_at(self, energies_at_t, p_idx, mu):
        """Formation energy [eV/Å²] of phase ``p_idx`` at ``mu`` (``energies_at_t`` as in
        :meth:`get_stable_phases`)."""
        e = energies_at_t[p_idx]
        low, high = self._calc_range
        return e[0] + (e[1] - e[0]) / (high - low) * (mu - low)

    def get_hull(self, temperature):
        """
        Return the convex hull vertices of the defect phase diagram at a
        given temperature.

        The hull is defined by the boundary points of each stability window —
        one energy value per entry in ``ordered_mu`` — connecting the lowest
        formation energy envelope across the full ``mu_solute`` range.

        Parameters
        ----------
        temperature : float
            Target temperature [K]. The nearest value in
            ``self.temperatures`` is selected automatically.

        Returns
        -------
        mu_values : np.ndarray, shape (n_boundaries,)
            Chemical potential [eV] at each hull vertex. Includes
            ``mu_solute[0]``, all phase-boundary intersections, and
            ``mu_solute[-1]``.
        energies : np.ndarray, shape (n_boundaries,)
            Formation energy [eV/Å²] of the stable phase at each
            corresponding ``mu_values`` entry.

        Notes
        -----
        Energies are returned in raw [eV/Å²] — multiply by ``1000`` for
        [meV/Å²] if needed, consistent with ``output_energy_units``.

        Examples
        --------
        >>> mu_hull, e_hull = dpd.get_hull(300)
        >>> plt.plot(mu_hull, 1000 * e_hull, marker='o', ms=7, lw=2)
        """
        if self._energies is None:
            self._compute_energies()

        t_idx = np.argmin(np.abs(self.temperatures - temperature))
        energies_at_t = self._energies[:, t_idx]

        mu_values, energies = [], []
        for p_idx, mu_s, mu_e in self._stable_windows(energies_at_t, *self.mu_solute):
            for mu in [mu_s, mu_e]:
                mu_values.append(mu)
                energies.append(self._energy_at(energies_at_t, p_idx, mu))

        # Deduplicate consecutive identical mu values at phase boundaries
        mu_arr = np.array(mu_values)
        e_arr  = np.array(energies)
        mask   = np.concatenate(([True], ~np.isclose(np.diff(mu_arr), 0)))
        return mu_arr[mask], e_arr[mask]

    def plot_at_temperature(
        self,
        temperature,
        xlim=None,
        ylim=None,
        alpha_fill=1.0,
        linewidth=2,
        figsize=(8, 5),
        fontsize=16,
        plot_intersections=True,
        legend=True,
        intersection_labels='top',
        solute_excess=True,
    ):
        """
        Plot the defect phase diagram at a single temperature.

        Stable phases are rendered as filled regions bounded above by their
        formation energy line and below by the minimum formation energy.
        Unstable phases are shown as faint dashed lines for reference.
        Vertical dotted lines mark the chemical potentials at which the
        stable phase changes, with the μ value annotated. Red vertical lines mark
        the bulk intermetallics added with :meth:`add_intermetallic`.

        Parameters
        ----------
        temperature : float
            Target temperature [K]. The nearest value in
            ``self.temperatures`` is selected automatically.
        xlim : tuple of float, optional
            ``(x_min, x_max)`` chemical potential axis limits [eV]. Defaults
            to the full ``mu_solute`` range.
        ylim : tuple of float, optional
            ``(y_min, y_max)`` formation energy axis limits in
            ``output_energy_units``. Computed automatically if not supplied:
            y_min is the global minimum formation energy; y_max is the
            maximum stable formation energy plus a 50-unit margin.
        alpha_fill : float, optional
            Transparency of the filled stability regions, between 0
            (transparent) and 1 (opaque). Default is ``1.0``.
        linewidth : float, optional
            Line width for the formation energy lines of both stable and
            unstable phases, and for the intersection marker lines.
            Default is ``2``.
        figsize : tuple of float, optional
            Figure dimensions as ``(width, height)`` in inches, without the
            legend: with ``legend=True`` the figure is widened by the
            legend's width, so the plot keeps its size. Default is ``(8, 5)``.
        fontsize : int or float, optional
            Font size for axis labels and tick labels. Tick labels are
            rendered at the same size for consistency. Default is ``16``.
        plot_intersections : bool, optional
            Whether to draw vertical lines and annotate the μ value at each
            phase boundary. Default is ``True``.
        legend : bool, optional
            Whether to display the phase legend outside the right edge of
            the plot. Default is ``True``.
        intersection_labels : {'top', 'middle', None}, optional
            Where the μ values of the phase boundaries are written, inside the
            plot next to each boundary line: at the ``'top'`` (default) or the
            ``'middle'`` of the axes. ``None`` leaves the labels out and keeps
            the lines. Only used with ``plot_intersections=True``.
        solute_excess : bool, optional
            Whether the legend gives each phase's solute excess next to its
            label: Γ = n_solute / area, in solute atoms per nm² of the defect
            interface. Default is ``True``. Only used with ``legend=True``.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object containing the plot.
        ax : matplotlib.axes.Axes
            The axes object for further customisation.

        Raises
        ------
        ValueError
            If no phases have been added before calling this method.

        Examples
        --------
        >>> fig, ax = dpd.plot_at_temperature(
        ...     600, ylim=(-500, 200), figsize=(10, 6), fontsize=14,
        ...     plot_intersections=False,
        ... )
        >>> ax.set_title('DPD at 600 K')
        >>> plt.show()
        """
        if intersection_labels not in _LABEL_PLACEMENT:
            raise ValueError(
                f"intersection_labels must be 'top', 'middle' or None; "
                f"got {intersection_labels!r}"
            )
        if self._energies is None:
            self._compute_energies()

        t_idx = np.argmin(np.abs(self.temperatures - temperature))
        energies_at_t = self._energies[:, t_idx]

        # Resolve axis limits early so intersection labels can be positioned
        x_min = xlim[0] if xlim is not None else float(self.mu_solute[0])
        x_max = xlim[1] if xlim is not None else float(self.mu_solute[1])
        x_range = x_max - x_min
        # the phases stable within the plotted range, and the energies at its ends
        windows = self._stable_windows(energies_at_t, x_min, x_max)
        shown = [p_idx for p_idx, _, _ in windows]
        e_ends = self._unit_scale * np.array(
            [[self._energy_at(energies_at_t, p, mu) for mu in (x_min, x_max)] for p in range(len(self.labels))]
        )

        fig, ax = plt.subplots(figsize=figsize)
        y_floor = float(np.min(e_ends))

        if ylim:
            y_min_lim, y_max_lim = ylim
        else:
            e_stable_max = float(np.max(e_ends[shown]))
            y_min_lim = y_floor
            y_max_lim = e_stable_max + 50

        # All phases — dashed lines across the plotted range drawn first
        # so they are visible in regions where no phase is stable
        for p_idx in range(len(self.labels)):
            if p_idx not in shown:
                ax.plot(
                    [x_min, x_max], e_ends[p_idx],
                    color=self.palette[p_idx],
                    ls='--', alpha=0.3, lw=linewidth,
                    label=self.labels[p_idx],
                )
            else:
                ax.plot(
                    [x_min, x_max], e_ends[p_idx],
                    color=self.palette[p_idx],
                    ls='--', alpha=0.7, lw=linewidth,
                )

        # Stable phases — filled stability windows drawn on top
        boundary_labels = []
        for i, (p_idx, mu_s, mu_e) in enumerate(windows):
            y_s = self._unit_scale * self._energy_at(energies_at_t, p_idx, mu_s)
            y_e = self._unit_scale * self._energy_at(energies_at_t, p_idx, mu_e)

            ax.fill_between(
                [mu_s, mu_e], [y_s, y_e], y_floor,
                color=self.palette[p_idx],
                alpha=alpha_fill,
                label=self.labels[p_idx],
            )

            if i > 0 and plot_intersections:
                ax.axvline(mu_s, color='k', ls='--', lw=1.25, alpha=0.7)
                if intersection_labels is not None:
                    y_axes, v_align = _LABEL_PLACEMENT[intersection_labels]
                    boundary_labels.append(ax.text(
                        mu_s - 0.008 * x_range,
                        y_axes,
                        r'$\mu=${:.3f}'.format(mu_s),
                        transform=ax.get_xaxis_transform(),  # x in data, y in axes fraction
                        fontsize=fontsize - 7,
                        rotation=90,
                        ha='right',
                        va=v_align,
                        bbox=dict(facecolor='white', edgecolor='none',
                                  alpha=0.7, pad=1.5),
                    ))

        # Bulk intermetallics — vertical lines at the chemical potential where each forms
        line_styles = ['-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
        intermetallic_handles = []
        for i, phase in enumerate(self.intermetallics):
            mu = float(self._intermetallic_positions(phase)[t_idx])
            if x_min <= mu <= x_max:
                intermetallic_handles.append(ax.axvline(
                    mu, color='crimson', ls=line_styles[i % len(line_styles)], lw=linewidth,
                    label=f"{phase['label']} (bulk), $\\Delta\\mu$ = {mu:.3f} eV"))

        ax.set_xlabel(self.xlabel, fontsize=fontsize)
        ax.set_ylabel(self.ylabel, fontsize=fontsize)
        ax.tick_params(axis='both', labelsize=fontsize)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min_lim, y_max_lim)

        if legend:
            handles, names = ax.get_legend_handles_labels()
            bulk = {line.get_label() for line in intermetallic_handles}
            handles, names = zip(*[(h, name) for h, name in zip(handles, names) if name not in bulk])
            # in the order the phases were added (by concentration, as a search adds them), not the
            # drawing order, which puts the phases that are never stable first
            entries = sorted(zip(handles, names), key=lambda entry: self.labels.index(entry[1]))
            handles, names = [h for h, _ in entries], [name for _, name in entries]
            if solute_excess:
                names = [self._with_solute_excess(name) for name in names]
            handles += intermetallic_handles  # after the defect phases
            names += [line.get_label() for line in intermetallic_handles]
            ax.legend(handles, names, fontsize=fontsize - 2, loc='upper left',
                      bbox_to_anchor=(1, 1))

        if legend:
            # the legend sits right of the plot: widen the figure by its width, so the plot keeps the
            # width `figsize` gives it without a legend, however long the legend's entries are
            box = ax.get_legend()
            box.set_in_layout(False)
            fig.tight_layout()
            plot_width = ax.get_window_extent().width
            box.set_in_layout(True)
            fig.set_size_inches(figsize[0] + box.get_window_extent().width / fig.dpi, figsize[1])
            fig.tight_layout()
            # the layout's padding around the legend is not known in advance: correct for it once
            # (the plot's width changes one to one with the figure's)
            fig.set_size_inches(fig.get_size_inches()[0] + (plot_width - ax.get_window_extent().width) / fig.dpi,
                                figsize[1])
        fig.tight_layout()
        if boundary_labels:
            _stagger(ax, boundary_labels, intersection_labels)
        return fig, ax

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _with_solute_excess(self, label):
        """`label` with the phase's solute excess n_solute / area [nm⁻²] (100 Å² per nm²)."""
        phase = self.phases[self.labels.index(label)]
        excess = 100.0 * phase['n_solute'] / phase['area']
        return f"{label}, $\\Gamma$ = {excess:.2f} nm$^{{-2}}$"

    def _compute_energies(self):
        """
        Vectorized computation of formation energies for all phases and
        temperatures, caching the result in ``self._energies``.

        Two decoration cases are supported, determined by whether ``e_pure``
        was supplied to :meth:`add_phase`:

        **One decorated interface** (``e_pure`` provided):

        .. math::

            E_f = \\frac{2 E_{\\rm alloy} - E_{\\rm pure}
                         - (N - 2n)\\mu_{\\rm host}
                         - 2n(\\mu_{\\rm bulk} + \\Delta\\mu_{\\rm solute})}
                        {2A}

        **Both interfaces decorated** (``e_pure=None``):

        .. math::

            E_f = \\frac{E_{\\rm alloy}
                         - (N - n)\\mu_{\\rm host}
                         - n(\\mu_{\\rm bulk} + \\Delta\\mu_{\\rm solute})}
                        {A}

        :math:`n` and :math:`A` are per interface in both cases. With both
        interfaces decorated, :math:`N` and :math:`E_{\\rm alloy}` are too, i.e.
        half the supercell's.

        Raises
        ------
        ValueError
            If no phases have been registered via :meth:`add_phase`.

        Notes
        -----
        After this method runs the following attributes are populated:

        - ``self._energies`` : np.ndarray, shape ``(n_phases, n_temps, 2)``
          Formation energies [eV/Å²]. Axis 2 holds
          ``[E_f(low), E_f(high)]`` at the ends of ``self._calc_range``: ``mu_solute``
          for ``'auto'``, otherwise the automatic range widened to include ``mu_solute``.
        - ``self.labels`` : list of str
        - ``self.palette`` : list of colours
        """
        if not self.phases:
            raise ValueError("No phases added. Call add_phase() first.")

        if self._auto_range is not None:
            self._mu_range = self._auto_mu_range(self._auto_range)
            self._calc_range = self._mu_range
        else:
            # a range that starts or ends on a phase boundary would hide which phase is stable inside it,
            # so the stable phases are always found over a range that holds every boundary (and the
            # given range); the given range is the part shown (plot_at_temperature, get_hull)
            auto = self._auto_mu_range(AutoRange())
            self._calc_range = np.array([min(auto[0], self._mu_range[0]), max(auto[1], self._mu_range[1])])
        self._energies = self._formation_energies(self._calc_range)

        self.labels = [phase['label'] for phase in self.phases]
        self.palette = (
            sns.color_palette(self.colormap, n_colors=len(self.labels))
            if isinstance(self.colormap, str)
            else self.colormap
        )

    def _auto_mu_range(self, auto_range):
        """
        The range ``auto_range`` gives for these phases (see :class:`AutoRange`). At every temperature
        the boundaries of the lower envelope over all chemical potentials are collected, and the lines of
        the intermetallics, so the range covers all of them.
        """
        e = self._formation_energies(np.array([0.0, 1.0]))  # two points fix each line
        intercepts, slopes = e[:, :, 0], e[:, :, 1] - e[:, :, 0]
        boundaries = [
            b
            for t in range(e.shape[1])
            for b in lower_envelope_breakpoints(intercepts[:, t], slopes[:, t])
        ]
        boundaries += [float(x) for phase in self.intermetallics for x in self._intermetallic_positions(phase)]
        return np.array(auto_range.limits(boundaries))

    def _formation_energies(self, mu_points):
        """
        Formation energies [eV/Å²] of all phases at the chemical potentials ``mu_points``
        (shape ``(n_phases, n_temps, len(mu_points))``), by the formulas in
        :meth:`_compute_energies`.
        """
        df = pd.DataFrame(self.phases)

        # Shape: (n_phases, n_temps)
        e_alloy = np.array(df['e_alloy'].tolist())

        # Shape: (n_phases, 1) for broadcasting over temperatures
        area     = df['area'].values[:, np.newaxis]
        n_solute = df['n_solute'].values[:, np.newaxis]
        n_total  = df['n_total'].values[:, np.newaxis]

        # Boolean mask: True where e_pure was provided (one-decorated case)
        one_decorated = np.array(
            [p['e_pure'] is not None for p in self.phases], dtype=bool
        )

        # Solute chemical potential endpoints: shape (1, 1, 2) for broadcasting
        d_mu = np.asarray(mu_points, dtype=float)[np.newaxis, np.newaxis, :]

        # Initialise output array: (n_phases, n_temps, 2)
        n_temps = len(self.temperatures)
        raw = np.zeros((len(self.phases), n_temps, d_mu.shape[-1]))

        # --- One-decorated case: E_f = [2·E_alloy - E_pure - ...] / (2·A) ---
        if one_decorated.any():
            e_pure_arr = np.array(
                [p['e_pure'] for p in self.phases if p['e_pure'] is not None]
            )                                                            # (n_one, n_temps)

            host_term_one = (
                (n_total - 2 * n_solute) * self.mu_host[np.newaxis, :]
            )[one_decorated]                                             # (n_one, n_temps)

            solute_term_one = (
                2 * n_solute[:, :, np.newaxis]
                * (self.mu_solute_bulk[np.newaxis, :, np.newaxis] + d_mu)
            )[one_decorated]                                             # (n_one, n_temps, 2)

            raw[one_decorated] = (
                2 * e_alloy[one_decorated, :, np.newaxis]
                - e_pure_arr[:, :, np.newaxis]
                - host_term_one[:, :, np.newaxis]
                - solute_term_one
            )
            # A given clean formation energy replaces (E_pure - N·μ_host) / (2·A): in the numerator
            # (divided by 2·A below) that is 2·A·E_f(clean) in place of E_pure - N·μ_host.
            for i, phase in enumerate(self.phases):
                if phase['clean_formation_energy'] is None:
                    continue
                own = np.broadcast_to(phase['e_pure'], (n_temps,)) - n_total[i] * self.mu_host
                given = 2 * area[i] * np.broadcast_to(phase['clean_formation_energy'], (n_temps,))
                raw[i] += (given - own)[:, np.newaxis]

        # --- Both-decorated case: E_f = [E_alloy - (N-n)·μ_host - n·(...)] / A ---
        both_decorated = ~one_decorated
        if both_decorated.any():
            host_term_both = (
                (n_total - n_solute) * self.mu_host[np.newaxis, :]
            )[both_decorated]                                            # (n_both, n_temps)

            solute_term_both = (
                n_solute[:, :, np.newaxis]
                * (self.mu_solute_bulk[np.newaxis, :, np.newaxis] + d_mu)
            )[both_decorated]                                            # (n_both, n_temps, 2)

            raw[both_decorated] = (
                e_alloy[both_decorated, :, np.newaxis]
                - host_term_both[:, :, np.newaxis]
                - solute_term_both
            )

        # Normalise: one-decorated → 2·A; both-decorated → A
        divisor = np.where(
            one_decorated[:, np.newaxis, np.newaxis],
            2.0 * area[:, :, np.newaxis],
                  area[:, :, np.newaxis],
        )
        return raw / divisor

    def _calculate_intersection(self, e1, e2):
        """
        Find the chemical potential at which two linear E_f(Δμ_solute)
        lines cross.

        Both formation energy curves are lines, given by their values at the
        two ends of the range the energies were computed for (see
        :meth:`get_stable_phases`).

        Parameters
        ----------
        e1 : array-like, shape (2,)
            Formation energies at the two ends for the first phase [eV/Å²].
        e2 : array-like, shape (2,)
            Formation energies at the two ends for the second phase [eV/Å²].

        Returns
        -------
        float
            Chemical potential [eV] at the intersection point, or ``np.inf``
            if the two lines are parallel (slopes differ by less than the
            ``np.isclose`` tolerance).
        """
        low, high = self._calc_range
        slope1 = (e1[1] - e1[0]) / (high - low)
        slope2 = (e2[1] - e2[0]) / (high - low)
        if np.isclose(slope1, slope2):
            return np.inf
        return low + (e2[0] - e1[0]) / (slope1 - slope2)