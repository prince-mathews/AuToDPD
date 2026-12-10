"""JobNamer against a real ase.Atoms -- no pyiron needed."""

import numpy as np
from ase.build import bulk

from autodpd.odyssey.naming import JobNamer


def _namer():
    structure = bulk("Ni", cubic=True).repeat((2, 1, 1))  # 8 Ni atoms
    indices = np.array([1, 3, 5, 7])
    sites = np.array(["a", "b", "c", "d"])
    return JobNamer(structure, indices, sites, "Nb", "S9-test"), structure


def test_structure_for_decorates_exactly_the_chosen_sites_without_touching_the_original():
    namer, original = _namer()
    decorated = namer.structure_for(frozenset({0, 2}))

    assert [i for i, s in enumerate(decorated.get_chemical_symbols()) if s == "Nb"] == [1, 5]
    assert set(original.get_chemical_symbols()) == {"Ni"}


def test_formula_counts_the_first_n_solute_atoms():
    namer, _ = _namer()
    assert namer.formula(2) == "Nb2Ni6"


def test_job_name_is_deterministic_sanitized_and_independent_of_set_order():
    namer, _ = _namer()
    name, site_tuple = namer.name_for(frozenset({2, 0}), 2)

    assert site_tuple == (0, 2)
    assert name == namer.name_for(frozenset({0, 2}), 2)[0]
    assert "-" not in name and "." not in name
    assert name.startswith("S9mtest_Nb2Ni6_")


def test_name_for_labels_gives_the_job_name_of_that_configuration():
    namer, _ = _namer()
    assert namer.name_for_labels(["c", "a"]) == namer.name_for(frozenset({0, 2}), 2)[0]


def test_name_for_labels_works_with_the_sites_as_a_plain_list():
    namer, _ = _namer()
    namer.sites = list(namer.sites)
    assert namer.name_for_labels(["a", "c"]) == namer.name_for(frozenset({0, 2}), 2)[0]


def test_name_for_labels_names_an_unknown_label():
    import pytest

    namer, _ = _namer()
    with pytest.raises(ValueError, match="unknown site label.*zz"):
        namer.name_for_labels(["a", "zz"])
