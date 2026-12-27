import pytest
import numpy as np
import warnings
from autodpd.dpd import AutoRange, DefectPhaseDiagram, effective_chemical_potential


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def base_dpd():
    """Minimal DefectPhaseDiagram with two phases for reuse across tests."""
    dpd = DefectPhaseDiagram(
        solute_element='Al',
        mu_solute=[-2.0, 0.0],
        mu_host=-1.5,
        mu_solute_bulk=-3.2,
        temperatures=300,
        output_energy_units='meV',
    )
    dpd.add_phase('Phase A', n_solute=1, n_total=96,
                  e_alloy=-400.1, e_pure=-398.5, area=120.0)
    dpd.add_phase('Phase B', n_solute=2, n_total=96,
                  e_alloy=-403.5, e_pure=-398.5, area=120.0)
    return dpd


# ── Initialisation ────────────────────────────────────────────────────────────

class TestInit:
    def test_mu_solute_endpoints_stored(self):
        dpd = DefectPhaseDiagram('Al', mu_solute=[-2, -1, 0],
                                 mu_host=-1.5, mu_solute_bulk=-3.2,
                                 temperatures=300)
        assert dpd.mu_solute[0] == -2.0
        assert dpd.mu_solute[1] == 0.0

    def test_unit_scale_meV(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300,
                                 output_energy_units='meV')
        assert dpd._unit_scale == 1000

    def test_unit_scale_eV(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300,
                                 output_energy_units='eV')
        assert dpd._unit_scale == 1

    def test_phases_initially_empty(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300)
        assert dpd.phases == []

    def test_energies_cache_initially_none(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300)
        assert dpd._energies is None


# ── add_phase ─────────────────────────────────────────────────────────────────

class TestAddPhase:
    def test_phase_is_registered(self, base_dpd):
        assert len(base_dpd.phases) == 2

    def test_phase_label_stored(self, base_dpd):
        assert base_dpd.phases[0]['label'] == 'Phase A'

    def test_nan_e_alloy_skipped(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dpd.add_phase('Bad', 1, 96, e_alloy=np.nan, e_pure=-398.5, area=120.0)
            assert len(w) == 1
            assert issubclass(w[0].category, UserWarning)
        assert len(dpd.phases) == 0

    def test_nan_e_pure_skipped(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dpd.add_phase('Bad', 1, 96, e_alloy=-400.0, e_pure=np.nan, area=120.0)
            assert len(w) == 1
        assert len(dpd.phases) == 0

    def test_same_phase_twice_warns_and_is_ignored(self, base_dpd):
        with pytest.warns(UserWarning, match="already exists"):
            base_dpd.add_phase('Phase A', n_solute=1, n_total=96,
                               e_alloy=-400.1, e_pure=-398.5, area=120.0)
        assert len(base_dpd.phases) == 2

    @pytest.mark.parametrize("change", [
        dict(e_alloy=-401.0), dict(e_pure=-398.0), dict(e_pure=None),
        dict(n_solute=2), dict(n_total=95), dict(area=121.0),
    ])
    def test_same_label_with_different_data_raises(self, base_dpd, change):
        kwargs = dict(n_solute=1, n_total=96, e_alloy=-400.1, e_pure=-398.5, area=120.0)
        kwargs.update(change)
        with pytest.raises(ValueError, match="different data"):
            base_dpd.add_phase('Phase A', **kwargs)
        assert len(base_dpd.phases) == 2

    def test_add_phase_invalidates_cache(self, base_dpd):
        base_dpd._compute_energies()
        assert base_dpd._energies is not None
        base_dpd.add_phase('Phase C', 1, 96, e_alloy=-399.0, e_pure=-398.5, area=120.0)
        assert base_dpd._energies is None


# ── _compute_energies ─────────────────────────────────────────────────────────

class TestComputeEnergies:
    def test_output_shape(self, base_dpd):
        base_dpd._compute_energies()
        # (n_phases=2, n_temps=1, 2 endpoints)
        assert base_dpd._energies.shape == (2, 1, 2)

    def test_labels_populated(self, base_dpd):
        base_dpd._compute_energies()
        assert base_dpd.labels == ['Phase A', 'Phase B']

    def test_palette_populated(self, base_dpd):
        base_dpd._compute_energies()
        assert len(base_dpd.palette) == 2

    def test_no_phases_raises(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300)
        with pytest.raises(ValueError, match="No phases added"):
            dpd._compute_energies()

    def test_temperature_dependent_energies(self):
        """Energy arrays should broadcast correctly across temperatures."""
        dpd = DefectPhaseDiagram(
            'Al', [-2, 0],
            mu_host=[-1.5, -1.6, -1.7],
            mu_solute_bulk=[-3.2, -3.3, -3.4],
            temperatures=[300, 400, 500],
        )
        dpd.add_phase('GB', n_solute=1, n_total=96,
                      e_alloy=[-400.1, -400.2, -400.3],
                      e_pure=[-398.5, -398.6, -398.7],
                      area=120.0)
        dpd._compute_energies()
        assert dpd._energies.shape == (1, 3, 2)

    def test_normalised_by_2_area(self):
        """Formation energy should be divided by 2*area for periodic cells."""
        dpd = DefectPhaseDiagram('Al', [0, 0], 0.0, 0.0, 300)
        # With all potentials zero and simple energies, raw = 2*e_alloy - e_pure
        dpd.add_phase('Test', n_solute=0, n_total=0,
                      e_alloy=10.0, e_pure=0.0, area=5.0)
        dpd._compute_energies()
        # raw = 2*10 - 0 = 20, divided by 2*5 = 10 → E_f = 2.0
        assert np.allclose(dpd._energies[0, 0], 2.0)


# ── _calculate_intersection ───────────────────────────────────────────────────

class TestCalculateIntersection:
    def test_known_intersection(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300)
        # e1: constant at 1.0; e2: rises from 0 to 2 → crosses at mu=-1
        e1 = np.array([1.0, 1.0])
        e2 = np.array([0.0, 2.0])
        result = dpd._calculate_intersection(e1, e2)
        assert np.isclose(result, -1.0)

    def test_parallel_lines_return_inf(self):
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300)
        e1 = np.array([1.0, 2.0])
        e2 = np.array([0.5, 1.5])
        assert dpd._calculate_intersection(e1, e2) == np.inf


# ── get_stable_phases ─────────────────────────────────────────────────────────

class TestGetStablePhases:
    def test_returns_three_lists(self, base_dpd):
        base_dpd._compute_energies()
        result = base_dpd.get_stable_phases(base_dpd._energies[:, 0])
        assert len(result) == 3

    def test_ordered_mu_bounds(self, base_dpd):
        base_dpd._compute_energies()
        _, ordered_mu, _ = base_dpd.get_stable_phases(base_dpd._energies[:, 0])
        # traced over the range that holds every boundary and the given range
        assert ordered_mu[0] == base_dpd._calc_range[0] <= base_dpd.mu_solute[0]
        assert ordered_mu[-1] == base_dpd._calc_range[1] >= base_dpd.mu_solute[1]

    def test_rejected_plus_order_covers_all(self, base_dpd):
        base_dpd._compute_energies()
        order, _, rejected = base_dpd.get_stable_phases(base_dpd._energies[:, 0])
        assert sorted(order + rejected) == list(range(len(base_dpd.labels)))

    def test_at_a_point_where_three_lines_meet_the_steepest_one_comes_next(self):
        # clean, n=1 and n=2 all cross at mu=-1; to the right of it n=2 (the steepest) is lowest,
        # even though n=1 was added first -- the same rule lower_envelope_breakpoints uses
        dpd = DefectPhaseDiagram('Nb', [-2.0, 0.0], mu_host=-5.0, mu_solute_bulk=-10.0, temperatures=0)
        dpd.add_phase('clean', n_solute=0, n_total=100, e_alloy=-500.0, e_pure=-500.0, area=100.0)
        _add(dpd, 1, -1.0)
        _add(dpd, 2, -1.0)
        dpd._compute_energies()
        order, ordered_mu, rejected = dpd.get_stable_phases(dpd._energies[:, 0])
        assert [dpd.labels[i] for i in order] == ['clean', 'n=2']
        assert ordered_mu == pytest.approx([dpd._calc_range[0], -1.0, dpd._calc_range[1]])
        assert [dpd.labels[i] for i in rejected] == ['n=1']


# ── plot_at_temperature ───────────────────────────────────────────────────────

class TestPlotAtTemperature:
    def test_returns_fig_and_ax(self, base_dpd):
        import matplotlib.pyplot as plt
        fig, ax = base_dpd.plot_at_temperature(300)
        assert fig is not None
        assert ax is not None
        plt.close(fig)

    def test_triggers_energy_computation(self):
        import matplotlib.pyplot as plt
        dpd = DefectPhaseDiagram('Al', [-2, 0], -1.5, -3.2, 300)
        dpd.add_phase('Phase A', 1, 96, e_alloy=-400.1, e_pure=-398.5, area=120.0)
        assert dpd._energies is None
        fig, _ = dpd.plot_at_temperature(300)
        assert dpd._energies is not None
        plt.close(fig)

    def test_the_legend_gives_the_solute_excess_per_nm2(self, base_dpd):
        import matplotlib.pyplot as plt
        fig, ax = base_dpd.plot_at_temperature(300)  # 1 and 2 solute atoms on 120 A^2 = 1.2 nm^2
        texts = sorted(t.get_text() for t in ax.get_legend().get_texts())
        assert texts == ["Phase A, $\\Gamma$ = 0.83 nm$^{-2}$", "Phase B, $\\Gamma$ = 1.67 nm$^{-2}$"]
        assert sorted(ax.get_legend_handles_labels()[1]) == ["Phase A", "Phase B"]  # the phase labels stay
        plt.close(fig)

    def test_the_legend_lists_the_phases_in_the_order_they_were_added(self):
        import matplotlib.pyplot as plt
        dpd = DefectPhaseDiagram('Nb', [-2.0, 0.0], mu_host=-5.0, mu_solute_bulk=-10.0, temperatures=0)
        dpd.add_phase('clean', n_solute=0, n_total=100, e_alloy=-500.0, e_pure=-500.0, area=100.0)
        _add(dpd, 1, -1.0)
        _add(dpd, 2, -1.0)  # n=1 is never stable, so it is drawn first, as a dashed line
        fig, ax = dpd.plot_at_temperature(0, solute_excess=False)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['clean', 'n=1', 'n=2']
        plt.close(fig)

    def test_the_legend_widens_the_figure_and_leaves_the_plot_its_size(self, base_dpd):
        import matplotlib.pyplot as plt
        widths = {}
        for legend in (True, False):
            fig, ax = base_dpd.plot_at_temperature(300, figsize=(8, 5), legend=legend)
            widths[legend] = (fig.get_size_inches()[0], ax.get_window_extent().width / fig.dpi)
            plt.close(fig)
        assert widths[False][0] == pytest.approx(8.0)
        assert widths[True][0] > 9.0                                       # room for the legend added on the right
        assert widths[True][1] == pytest.approx(widths[False][1], abs=0.02)  # the plot itself keeps its width

    def test_the_solute_excess_can_be_left_out_of_the_legend(self, base_dpd):
        import matplotlib.pyplot as plt
        fig, ax = base_dpd.plot_at_temperature(300, solute_excess=False)
        assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == ["Phase A", "Phase B"]
        plt.close(fig)


class TestEffectiveChemicalPotential:
    def test_uses_clean_defect_as_reference_not_zero(self):
        # An earlier version solved E_f(alloy) = 0 instead of E_f(alloy) = E_f(clean),
        # which flipped the sign at low n_solute. With a nonzero clean energy the
        # result must differ from the naive zero-referenced form.
        e_alloy, e_clean, n = -100.0, -98.0, 1
        mu_host, mu_bulk = -5.0, -8.0
        result = effective_chemical_potential(e_alloy, e_clean, n, mu_host, mu_bulk)
        assert result != pytest.approx(e_alloy / n + mu_host - mu_bulk)
        assert result == pytest.approx((e_alloy - e_clean) / n + mu_host - mu_bulk)

    def test_zero_when_alloy_energy_equals_clean_energy_and_mus_match(self):
        assert effective_chemical_potential(-50.0, -50.0, 3, -5.0, -5.0) == 0.0

    @pytest.mark.parametrize("n_solute, e_alloy", [(1, -641.9), (3, -652.3), (6, -668.4)])
    def test_matches_the_crossing_of_the_diagram_s_own_formation_energy_lines(self, n_solute, e_alloy):
        e_clean, n_total, area = -640.0, 120, 150.0
        mu_host, mu_bulk = -5.4, -6.8
        dpd = DefectPhaseDiagram('Nb', [-12.0, 2.5], mu_host, mu_bulk, 0)
        dpd.add_phase('clean', n_solute=0, n_total=n_total, e_alloy=e_clean, e_pure=e_clean, area=area)
        dpd.add_phase('alloy', n_solute=n_solute, n_total=n_total, e_alloy=e_alloy, e_pure=e_clean, area=area)
        dpd._compute_energies()
        crossing = dpd._calculate_intersection(dpd._energies[0, 0], dpd._energies[1, 0])
        assert crossing == pytest.approx(
            effective_chemical_potential(e_alloy, e_clean, n_solute, mu_host, mu_bulk)
        )


# ── Automatic chemical potential range ───────────────────────────────────────

def _auto_dpd(auto='auto'):
    dpd = DefectPhaseDiagram('Nb', auto, mu_host=-5.0, mu_solute_bulk=-10.0, temperatures=0)
    dpd.add_phase('clean', n_solute=0, n_total=100, e_alloy=-500.0, e_pure=-500.0, area=100.0)
    return dpd


def _add(dpd, n, mu_star):
    """A phase with n solute atoms whose crossing with the clean phase is at `mu_star`."""
    e_alloy = -500.0 + n * (mu_star - (-5.0) + (-10.0))  # inverts effective_chemical_potential
    dpd.add_phase(f'n={n}', n_solute=n, n_total=100, e_alloy=e_alloy, e_pure=-500.0, area=100.0)
    assert effective_chemical_potential(e_alloy, -500.0, n, -5.0, -10.0) == pytest.approx(mu_star)


class TestAutoRange:
    def test_lower_end_is_the_lowest_boundary_minus_the_margin(self):
        dpd = _auto_dpd()
        _add(dpd, 1, -1.0)
        assert dpd.mu_solute[0] == pytest.approx(-1.5)

    def test_upper_end_is_the_default_unless_a_boundary_is_higher(self):
        dpd = _auto_dpd()
        _add(dpd, 1, -1.0)
        assert dpd.mu_solute[1] == pytest.approx(0.5)

        high = _auto_dpd()
        _add(high, 1, 0.8)
        assert high.mu_solute[1] == pytest.approx(1.3)  # 0.8 + margin

    def test_the_range_follows_phases_that_are_stable_further_out(self):
        dpd = _auto_dpd()
        _add(dpd, 1, -1.0)
        assert dpd.mu_solute[0] == pytest.approx(-1.5)
        _add(dpd, 3, -2.0)  # three atoms bind more strongly: takes over from clean at a lower mu
        assert dpd.mu_solute[0] == pytest.approx(-2.5)

    def test_a_phase_that_is_never_stable_does_not_move_the_range(self):
        dpd = _auto_dpd()
        _add(dpd, 1, -1.0)
        before = list(dpd.mu_solute)
        # same number of solute atoms (parallel line) but a higher energy: never the lowest
        dpd.add_phase('worse', n_solute=1, n_total=100, e_alloy=-480.0, e_pure=-500.0, area=100.0)
        assert list(dpd.mu_solute) == before

    def test_a_single_phase_gets_a_default_window(self):
        dpd = _auto_dpd()
        assert list(dpd.mu_solute) == pytest.approx([-1.5, 0.5])

    def test_a_given_range_is_used_unchanged(self):
        dpd = DefectPhaseDiagram('Nb', [-3.0, 1.0], -5.0, -10.0, 0)
        dpd.add_phase('clean', 0, 100, -500.0, 100.0, e_pure=-500.0)
        dpd.add_phase('n=1', 1, 100, -508.0, 100.0, e_pure=-500.0)
        dpd.plot_at_temperature(0)
        assert list(dpd.mu_solute) == [-3.0, 1.0]

    def test_the_diagram_is_identical_to_a_fixed_range_with_the_same_ends(self):
        auto = _auto_dpd()
        _add(auto, 1, -1.0)
        _add(auto, 2, -0.8)
        fixed = DefectPhaseDiagram('Nb', list(auto.mu_solute), -5.0, -10.0, 0)
        for phase in auto.phases:
            fixed.add_phase(phase['label'], phase['n_solute'], phase['n_total'], phase['e_alloy'],
                            phase['area'], e_pure=phase['e_pure'])
        fixed._compute_energies()
        auto._compute_energies()
        assert auto._energies == pytest.approx(fixed._energies)
        assert auto.get_stable_phases(auto._energies[:, 0]) == fixed.get_stable_phases(fixed._energies[:, 0])

    def test_plotting_uses_the_automatic_range(self):
        dpd = _auto_dpd()
        _add(dpd, 1, -1.0)
        fig, ax = dpd.plot_at_temperature(0)
        assert ax.get_xlim() == pytest.approx((-1.5, 0.5))

    def test_the_border_and_the_upper_end_can_be_set(self):
        dpd = _auto_dpd(AutoRange(upper=1.0, margin=0.25, round_to=0))
        _add(dpd, 1, -1.0)
        assert list(dpd.mu_solute) == pytest.approx([-1.25, 1.0])

    def test_the_border_grows_with_the_span_of_the_phase_changes(self):
        dpd = _auto_dpd()
        _add(dpd, 1, -10.0)  # clean -> n=1 at -10
        _add(dpd, 2, -3.0)   # n=1 -> n=2 at 2*(-3) - (-10) = 4
        assert dpd.mu_solute == pytest.approx([-11.4, 5.4])  # 10 % of the span of 14 eV, not the 0.5 eV minimum

    def test_a_small_span_keeps_the_minimum_border(self):
        dpd = _auto_dpd()
        _add(dpd, 1, -1.0)
        _add(dpd, 2, -0.9)  # second change at 2*(-0.9) - (-1.0) = -0.8: span 0.2 eV
        assert dpd.mu_solute == pytest.approx([-1.5, 0.5])

    def test_the_ends_are_rounded_outwards(self):
        low = _auto_dpd()
        _add(low, 1, -1.0919)
        assert list(low.mu_solute) == pytest.approx([-1.6, 0.5])  # -1.5919 rounded down

        high = _auto_dpd()
        _add(high, 1, 0.83)
        assert list(high.mu_solute) == pytest.approx([0.3, 1.4])  # 0.33 rounded down, 1.33 rounded up

    def test_rounding_can_be_turned_off(self):
        dpd = _auto_dpd(AutoRange(round_to=0))
        _add(dpd, 1, -1.0919)
        assert dpd.mu_solute[0] == pytest.approx(-1.5919)

    def test_rounding_never_cuts_off_a_phase_change(self):
        for mu_star in (-3.3333, -0.01, 0.0, 0.07, 1.2345):
            dpd = _auto_dpd()
            _add(dpd, 1, mu_star)
            low, high = dpd.mu_solute
            assert low <= mu_star <= high

    def test_bad_values_are_rejected(self):
        with pytest.raises(ValueError, match="'auto'"):
            DefectPhaseDiagram('Nb', 'wide', -5.0, -10.0, 0)
        for field in ("margin", "margin_fraction", "round_to"):
            with pytest.raises(ValueError, match=field):
                AutoRange(**{field: -1})

    def test_setting_the_range_switches_auto_off(self):
        dpd = _auto_dpd()
        _add(dpd, 1, -1.0)
        dpd.mu_solute = [-4.0, 2.0]
        _add(dpd, 3, -3.0)
        assert list(dpd.mu_solute) == [-4.0, 2.0]


class TestLowerEnvelopeBreakpoints:
    def test_breakpoints_of_three_lines(self):
        from autodpd.dpd import lower_envelope_breakpoints

        # f0 = 0; f1 = -1 - mu crosses f0 at -1; f2 = -1 - 2 mu crosses f1 at 0
        assert lower_envelope_breakpoints([0.0, -1.0, -1.0], [0.0, -1.0, -2.0]) == pytest.approx([-1.0, 0.0])

    def test_a_line_that_is_never_lowest_is_skipped(self):
        from autodpd.dpd import lower_envelope_breakpoints

        assert lower_envelope_breakpoints([0.0, 5.0, -2.0], [0.0, -0.5, -1.0]) == pytest.approx([-2.0])

    def test_parallel_lines_keep_the_lowest(self):
        from autodpd.dpd import lower_envelope_breakpoints

        assert lower_envelope_breakpoints([0.0, 1.0, -1.0], [0.0, 0.0, -1.0]) == pytest.approx([-1.0])

    def test_one_line_has_no_breakpoint(self):
        from autodpd.dpd import lower_envelope_breakpoints

        assert lower_envelope_breakpoints([3.0], [-1.0]) == []


# ── A given range ─────────────────────────────────────────────────────────────

def _given_range_dpd(mu_range):
    dpd = _auto_dpd(mu_range)  # 'clean', then a phase with one solute crossing it at -1.0
    _add(dpd, 1, -1.0)
    return dpd


def _filled(ax):
    return [c.get_label() for c in ax.collections]


class TestGivenRange:
    def test_a_range_that_starts_on_a_phase_boundary_shows_the_phase_stable_inside_it(self):
        # both phases have the same energy at -1.0; to the right of it n=1 is the lower one
        dpd = _given_range_dpd([-1.0, 0.5])
        mu, energies = dpd.get_hull(0)
        assert mu == pytest.approx([-1.0, 0.5])
        e = dpd._energies[:, 0]
        assert energies == pytest.approx([dpd._energy_at(e, 1, m) for m in mu])  # all of it is n=1
        assert dpd._energy_at(e, 1, 0.5) < dpd._energy_at(e, 0, 0.5)
        fig, ax = dpd.plot_at_temperature(0)
        assert _filled(ax) == ['n=1']

    def test_the_given_range_is_what_is_shown(self):
        dpd = _given_range_dpd([-1.0, 0.5])
        assert list(dpd.mu_solute) == [-1.0, 0.5]
        fig, ax = dpd.plot_at_temperature(0)
        assert ax.get_xlim() == pytest.approx((-1.0, 0.5))

    def test_the_stable_phases_are_found_over_a_range_holding_every_boundary(self):
        dpd = _given_range_dpd([-1.0, 0.5])
        dpd._compute_energies()
        order, ordered_mu, rejected = dpd.get_stable_phases(dpd._energies[:, 0])
        assert order == [0, 1] and ordered_mu[1] == pytest.approx(-1.0) and rejected == []
        assert ordered_mu[0] < -1.0

    def test_a_phase_stable_only_outside_the_range_is_drawn_as_not_stable(self):
        dpd = _given_range_dpd([-0.5, 0.5])
        fig, ax = dpd.plot_at_temperature(0)
        assert _filled(ax) == ['n=1']
        assert 'clean' in [line.get_label() for line in ax.lines]  # dashed, in the legend
        assert len(ax.texts) == 0  # the boundary at -1.0 is outside: no label

    def test_xlim_overrides_the_given_range_and_the_phases_fill_it_all(self):
        dpd = _given_range_dpd([-0.5, 0.5])
        fig, ax = dpd.plot_at_temperature(0, xlim=(-20.0, 20.0))  # far beyond the range the phases are traced over
        assert ax.get_xlim() == pytest.approx((-20.0, 20.0))
        fills = {c.get_label(): c.get_paths()[0].vertices[:, 0] for c in ax.collections}
        assert fills['clean'].min() == pytest.approx(-20.0) and fills['n=1'].max() == pytest.approx(20.0)

    def test_a_range_inside_one_window_and_one_across_a_boundary(self):
        across = _given_range_dpd([-2.0, 0.5])
        mu, _ = across.get_hull(0)
        assert mu == pytest.approx([-2.0, -1.0, 0.5])
        fig, ax = across.plot_at_temperature(0)
        assert _filled(ax) == ['clean', 'n=1'] and len(ax.texts) == 1


# ── Phase boundary labels ────────────────────────────────────────────────────

def _diagram_with_two_boundaries():
    dpd = _auto_dpd()
    _add(dpd, 1, -1.0)
    _add(dpd, 3, -2.0)
    _add(dpd, 4, -1.0)  # a third phase change, so that the diagram has several boundaries
    return dpd


class TestIntersectionLabels:
    def _labels(self, **kwargs):
        dpd = _diagram_with_two_boundaries()
        fig, ax = dpd.plot_at_temperature(0, **kwargs)
        order, ordered_mu, _ = dpd.get_stable_phases(dpd._energies[:, 0])
        return ax, ordered_mu[1:-1]

    def test_one_label_per_boundary_inside_the_axes_at_the_top(self):
        ax, boundaries = self._labels()
        assert len(ax.texts) == len(boundaries) >= 1
        for text, mu in zip(ax.texts, boundaries):
            assert text.get_text() == r'$\mu=${:.3f}'.format(mu)
            x, y = text.get_position()
            assert y == pytest.approx(0.98)            # axes fraction: top of the plot
            assert text.get_va() == 'top'
            assert x < mu                               # just left of its line, not on top of it

    def test_the_labels_can_be_put_in_the_middle(self):
        ax, boundaries = self._labels(intersection_labels='middle')
        assert [t.get_position()[1] for t in ax.texts] == pytest.approx([0.5] * len(boundaries))

    def test_the_labels_can_be_left_out_and_the_lines_stay(self):
        ax, boundaries = self._labels(intersection_labels=None)
        assert len(ax.texts) == 0
        assert len([l for l in ax.lines if l.get_xdata()[0] == l.get_xdata()[-1]]) == len(boundaries)

    def test_no_lines_and_no_labels_without_plot_intersections(self):
        ax, _ = self._labels(plot_intersections=False)
        assert len(ax.texts) == 0
        assert [l for l in ax.lines if l.get_xdata()[0] == l.get_xdata()[-1]] == []

    def test_nothing_is_written_below_the_axes(self):
        # the labels used to sit under the plot, on top of the x-axis title
        ax, _ = self._labels()
        assert all(0 <= t.get_position()[1] <= 1 for t in ax.texts)

    @pytest.mark.parametrize("where", ['top', 'middle'])
    def test_labels_of_close_boundaries_go_to_further_rows_and_do_not_overlap(self, where):
        import matplotlib.pyplot as plt
        boundaries = [-1.554, -1.242, -1.149, -1.141, -0.116, 0.212, 0.312]  # two of them 0.008 eV apart
        dpd = DefectPhaseDiagram('Nb', [-2.1, 0.9], 0.0, 0.0, 0)
        dpd.add_phase('clean', 0, 238, 0.0, 70.0, e_pure=0.0)
        for n in range(1, len(boundaries) + 1):  # E_n - E_(n-1) = the boundary between them
            dpd.add_phase(f'n={n}', n, 238, float(np.sum(boundaries[:n])), 70.0, e_pure=0.0)
        fig, ax = dpd.plot_at_temperature(0, figsize=(10, 5), intersection_labels=where)
        assert len(ax.texts) == len(boundaries)
        extents = [t.get_window_extent() for t in ax.texts]
        assert not any(a.overlaps(b) for i, a in enumerate(extents) for b in extents[i + 1:])
        rows = [t.get_position()[1] for t in ax.texts]
        start = 0.98 if where == 'top' else 0.5
        assert any(r != pytest.approx(start) for r in rows[1:4])        # one of the close ones moved off the first row
        assert [rows[0], rows[4]] == pytest.approx([start, start])     # labels with room around them stay
        assert all(0 <= r <= 1 for r in rows)
        plt.close(fig)

    def test_a_wrong_position_is_rejected(self):
        dpd = _diagram_with_two_boundaries()
        with pytest.raises(ValueError, match="intersection_labels"):
            dpd.plot_at_temperature(0, intersection_labels='bottom')


# -- a given clean formation energy (cells that are not two equivalent interfaces) --------------------------

def _two_phases(clean=None):
    dpd = DefectPhaseDiagram('Nb', [-2.0, 1.0], -5.0, -10.0, 0)
    dpd.add_phase('clean', 0, 100, -499.0, 50.0, e_pure=-499.0, clean_formation_energy=clean)
    dpd.add_phase('n=2', 2, 100, -509.0, 50.0, e_pure=-499.0, clean_formation_energy=clean)
    dpd._compute_energies()
    return dpd


def test_the_clean_formation_energy_of_two_equivalent_interfaces_changes_nothing():
    own = (-499.0 - 100 * -5.0) / (2 * 50.0)  # (E_pure - N mu_host) / (2 A)
    assert _two_phases(own)._energies == pytest.approx(_two_phases()._energies)


def test_a_given_clean_formation_energy_shifts_every_phase_by_the_same_amount():
    own = (-499.0 - 100 * -5.0) / (2 * 50.0)
    plain, given = _two_phases(), _two_phases(0.02)
    assert given._energies - plain._energies == pytest.approx(np.full_like(plain._energies, 0.02 - own))
    assert given._energies[0, 0] == pytest.approx([0.02, 0.02])  # the clean phase sits at the given value
    # differences between phases, and so where the stable phase changes, stay the same
    assert given.get_stable_phases(given._energies[:, 0]) == plain.get_stable_phases(plain._energies[:, 0])


def test_a_clean_formation_energy_needs_the_one_decorated_case():
    dpd = DefectPhaseDiagram('Nb', [-2.0, 1.0], -5.0, -10.0, 0)
    with pytest.raises(ValueError, match="pass e_pure"):
        dpd.add_phase('both', 1, 50, -250.0, 50.0, clean_formation_energy=0.01)


# -- bulk intermetallics ------------------------------------------------------------------------------------

def _vertical_lines(ax):
    return {l.get_label(): l.get_xdata()[0] for l in ax.lines if "(bulk)" in str(l.get_label())}


class TestIntermetallics:
    def _dpd(self, mu_range='auto'):
        dpd = _auto_dpd(mu_range)  # mu_host = -5, mu_solute_bulk = -10
        _add(dpd, 1, -1.0)
        return dpd

    def test_the_line_is_drawn_relative_to_the_bulk_solute_and_listed_last(self):
        dpd = self._dpd()
        dpd.add_intermetallic('Ni3Nb', -10.6)
        fig, ax = dpd.plot_at_temperature(0)
        assert list(_vertical_lines(ax).values()) == pytest.approx([-0.6])
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert len(texts) == 3 and texts[-1].startswith('Ni3Nb (bulk)') and '-0.600 eV' in texts[-1]

    def test_the_defect_phases_and_their_boundaries_stay_the_same(self):
        plain, marked = self._dpd([-2.0, 0.5]), self._dpd([-2.0, 0.5])
        marked.add_intermetallic('Ni3Nb', -10.6)
        assert np.array(marked.get_hull(0)) == pytest.approx(np.array(plain.get_hull(0)))

    def test_the_automatic_range_widens_to_show_the_line(self):
        dpd = self._dpd()
        assert dpd.mu_solute[0] == pytest.approx(-1.5)
        dpd.add_intermetallic('Ni3Nb', -13.0)
        assert dpd.mu_solute == pytest.approx([-3.5, 0.5])

    def test_a_line_outside_the_plotted_range_is_left_out(self):
        dpd = self._dpd([-2.0, 0.5])
        dpd.add_intermetallic('Ni3Nb', -13.0)
        fig, ax = dpd.plot_at_temperature(0)
        assert _vertical_lines(ax) == {} and len(ax.get_legend().get_texts()) == 2

    def test_each_temperature_has_its_own_line(self):
        dpd = DefectPhaseDiagram('Nb', [-2.0, 1.0], [-5.0, -5.0], [-10.0, -10.5], [0, 300])
        dpd.add_phase('clean', 0, 100, [-500.0, -500.0], 100.0, e_pure=[-500.0, -500.0])
        dpd.add_intermetallic('Ni3Nb', [-10.6, -10.8])
        for temperature, expected in ((0, -0.6), (300, -0.3)):
            fig, ax = dpd.plot_at_temperature(temperature)
            assert list(_vertical_lines(ax).values()) == pytest.approx([expected])

    def test_wrong_values_and_two_values_for_one_name_are_rejected(self):
        dpd = self._dpd()
        dpd.add_intermetallic('Ni3Nb', -10.6)
        dpd.add_intermetallic('Ni3Nb', -10.6)  # the same again changes nothing
        assert len(dpd.intermetallics) == 1
        with pytest.raises(ValueError, match="another mu_solute"):
            dpd.add_intermetallic('Ni3Nb', -10.7)
        for bad in (float('nan'), [-10.0, -11.0]):
            with pytest.raises(ValueError, match="finite number"):
                dpd.add_intermetallic('x', bad)


# ── formation energies worked out by hand ─────────────────────────────────────

def _formation_energies_at(dpd, mu):
    return dpd._formation_energies(np.array([mu]))[:, 0, 0]


def test_formation_energy_of_one_decorated_interface_by_hand():
    """100 atoms, 2 of them solute at one of the two interfaces of 50 A^2 each; mu_host = -5, mu_bulk = -10.
    The clean cell holds two interfaces: E_pure - N mu_host = -499 + 500 = 1 eV, so 0.5 eV each.
    The solutes add E_alloy - E_pure + 2 mu_host - 2 (mu_bulk + mu) = -10.4 - 10 + 20 - 2 mu = -0.4 - 2 mu.
    One decorated interface: (0.5 - 0.4 - 2 mu) / 50."""
    dpd = DefectPhaseDiagram('Nb', [-1, 1], -5.0, -10.0, 0)
    dpd.add_phase('n=2', 2, 100, -509.4, 50.0, e_pure=-499.0)
    assert _formation_energies_at(dpd, 0.0) == pytest.approx([0.1 / 50])
    assert _formation_energies_at(dpd, 0.3) == pytest.approx([-0.5 / 50])


def test_formation_energy_with_both_interfaces_decorated_by_hand():
    """The same cell with 2 solutes at each interface: 4 in the cell, and twice the energy change. Per interface
    that is the same as one decorated interface, in energy and in solute excess."""
    dpd = DefectPhaseDiagram('Nb', [-1, 1], -5.0, -10.0, 0)
    dpd.add_phase('both', 4, 100, -499.0 + 2 * -10.4, 50.0)
    dpd.add_phase('one', 2, 100, -509.4, 50.0, e_pure=-499.0)
    for mu, expected in ((0.0, 0.1 / 50), (0.3, -0.5 / 50)):
        assert _formation_energies_at(dpd, mu) == pytest.approx([expected, expected])
    dpd._compute_energies()
    for label in ('both', 'one'):
        assert dpd._with_solute_excess(label).endswith("= 4.00 nm$^{-2}$")
