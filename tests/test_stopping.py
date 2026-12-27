from autodpd.odyssey.stopping import has_stopped


def test_has_stopped_requires_full_window_of_consecutive_positive_values():
    # A single positive value at the very start of the run must not trigger
    # a stop before stop_after_n_positive_mu_star points even exist.
    assert not has_stopped({1: 0.5}, stop_after_n_positive_mu_star=3)
    assert not has_stopped({1: 0.5, 2: 0.3}, stop_after_n_positive_mu_star=3)
    assert has_stopped({1: 0.5, 2: 0.3, 3: 0.1}, stop_after_n_positive_mu_star=3)


def test_has_stopped_false_if_any_recent_value_still_negative():
    assert not has_stopped({1: 0.5, 2: -0.1, 3: 0.3}, stop_after_n_positive_mu_star=3)


def test_mu_star_of_exactly_zero_is_still_accessible():
    """At mu* = 0 the decorated defect is in equilibrium with the solute's own bulk: only above it does it count
    towards stopping."""
    assert not has_stopped({1: 0.2, 2: 0.0, 3: 0.1}, stop_after_n_positive_mu_star=3)
    assert has_stopped({1: 0.0, 2: 0.2, 3: 0.1, 4: 0.1}, stop_after_n_positive_mu_star=3)
