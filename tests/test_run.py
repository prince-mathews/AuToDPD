"""run_search with a fake runner: defect structure in, SearchResult out."""

import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from test_search import FakeRunner

from autodpd.odyssey.naming import JobNamer
from autodpd.odyssey.run import SearchResult, run_search
from autodpd.odyssey.settings import SearchSettings, ThermoReferences
from autodpd.odyssey.strategies import BeamSearchSettings

POSCAR = Path(__file__).parent / "data" / "Ni_S9_-11-4.POSCAR"
BEAM = BeamSearchSettings(exploration_fraction=0.0)


class ContextRunner(FakeRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.entered = self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.exited = True


def _run(tmp_path, runner, structure=None, log=lambda msg: None, **kwargs):
    seen = {}

    def make_runner(namer):
        seen["namer"] = namer
        return runner

    result = run_search(
        read(POSCAR) if structure is None else structure, "Nb", "S9_test", make_runner,
        settings=SearchSettings(max_calculations_per_round=50, n_solute_max=2),
        strategy=kwargs.pop("strategy", BEAM),
        references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=100, mu_host=0.0, mu_solute_bulk=0.0),
        out_path=str(tmp_path / "results.pkl.gz"), checkpoint_path=str(tmp_path / "checkpoint.pkl"),
        log=log, **kwargs)
    return result, seen


def test_run_search_returns_the_results_and_runs_the_requested_range(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={}, default_energy=-1.0)
    result, seen = _run(tmp_path, runner, interface="0")

    assert isinstance(result, SearchResult)
    assert runner.rounds_run == [1, 2]
    assert set(result.results["n_solute"]) == {1, 2}
    assert list(result.mu_history) == [1, 2]
    assert result.interface == "0"
    assert len(result.sites) > 2 and all(s.startswith("0-") for s in result.sites)
    assert result.dpd.phases[0]["label"] == "clean defect"


def test_the_runner_factory_gets_a_namer_built_from_the_identified_sites(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, seen = _run(tmp_path, FakeRunner(energy_by_n_solute={}), interface="0")
    namer = seen["namer"]
    assert isinstance(namer, JobNamer)
    assert list(namer.sites) == list(result.sites)
    assert namer.solute == "Nb" and namer.defect_name == "S9_test"


def test_a_runner_that_is_a_context_manager_is_entered_and_exited(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = ContextRunner(energy_by_n_solute={})
    _run(tmp_path, runner, interface="0")
    assert runner.entered and runner.exited


def test_a_structure_without_a_defect_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bulk = Atoms("Ni4", scaled_positions=[[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]],
                 cell=np.eye(3) * 3.52 * 3, pbc=True).repeat((3, 3, 3))
    with pytest.raises(ValueError, match="no defect sites"):
        _run(tmp_path, FakeRunner(energy_by_n_solute={}), structure=bulk)


class SpecRunner:
    """Plain data with a build(namer, log) method, like LammpsSpec."""

    def __init__(self, runner):
        self.runner = runner
        self.built_with = None

    def build(self, namer, log):
        self.built_with = (namer, log)
        return self.runner


def test_a_description_with_a_build_method_is_accepted_in_place_of_a_factory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={})
    spec = SpecRunner(runner)
    messages = []
    run_search_result = run_search(
        read(POSCAR), "Nb", "S9_test", spec,
        settings=SearchSettings(max_calculations_per_round=50, n_solute_max=1),
        strategy=BEAM,
        references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=100, mu_host=0.0, mu_solute_bulk=0.0),
        out_path=str(tmp_path / "r.pkl.gz"), checkpoint_path=str(tmp_path / "c.pkl"),
        log=messages.append, interface="0")
    assert isinstance(spec.built_with[0], JobNamer)
    assert spec.built_with[1] == messages.append
    assert runner.rounds_run == [1] and isinstance(run_search_result, SearchResult)


def test_lammps_spec_builds_a_lammps_runner(tmp_path):
    from autodpd.odyssey.lammps_runner import LammpsRunner, LammpsSpec

    spec = LammpsSpec(project_path=str(tmp_path / "pr"), potential="pot", resource_dict={"cores": 1, "partition": None},
                      max_cores=4, keep_jobs=False, lmp_command="lmp", candidates_per_job=5, job_minutes=20,
                      initial_candidates_per_job=3)
    runner = spec.build(namer="namer", log=print)
    assert isinstance(runner, LammpsRunner)
    assert runner.namer == "namer" and runner.max_cores == 4 and runner.keep_jobs is False
    assert (runner.candidates_per_job, runner.job_minutes, runner.initial_candidates_per_job) == (5, 20, 3)
    assert runner.executor_cache_directory == os.path.abspath("executorlib_cache"), "the default"


def test_a_lammps_spec_sets_the_executorlib_cache_folder(tmp_path):
    from autodpd.odyssey.lammps_runner import LammpsSpec

    cache = str(tmp_path / "run_2" / "executorlib_cache")
    runner = LammpsSpec(project_path=str(tmp_path / "pr"), potential="pot",
                        executor_cache_directory=cache).build(namer="namer")
    assert runner.executor_cache_directory == cache
    assert runner.progress_directory == cache + "_progress", "its progress files follow it"


def test_every_runner_setting_can_be_given_in_a_lammps_spec():
    import dataclasses
    import inspect

    from autodpd.odyssey.lammps_runner import LammpsRunner, LammpsSpec
    from autodpd.odyssey.pyiron_runner import PyironRunner

    taken = set(inspect.signature(PyironRunner.__init__).parameters) | set(
        inspect.signature(LammpsRunner.__init__).parameters)
    # what build() supplies itself, and executor_cls (not plain data; the partition in resource_dict selects it)
    not_settings = {"self", "project", "namer", "log", "runner_kwargs", "executor_cls"}
    assert taken - not_settings <= {f.name for f in dataclasses.fields(LammpsSpec)}


def test_a_lammps_spec_passes_the_cache_settings_on(tmp_path):
    from autodpd.odyssey.lammps_runner import LammpsSpec

    runner = LammpsSpec(project_path=str(tmp_path / "pr"), potential="pot", cache_tolerance=5e-3,
                        delete_executor_cache_on_start=False).build(namer="namer")
    assert runner.cache_tolerance == 5e-3 and runner.delete_executor_cache_on_start is False


def test_strategy_settings_become_the_matching_strategy():
    from autodpd.odyssey.strategies import (BeamSearch, BeamSearchSettings, Genetic, GeneticSettings, strategy_from)

    beam = strategy_from(BeamSearchSettings(exploration_fraction=0.3, improvement_fraction=0.4))
    assert type(beam) is BeamSearch and beam.exploration_fraction == 0.3 and beam.improvement_fraction == 0.4

    genetic = strategy_from(GeneticSettings(population_size=20, seed=7))
    assert type(genetic) is Genetic and genetic.population_size == 20 and genetic.seed == 7

    ready = Genetic(population_size=10)
    assert strategy_from(ready) is ready
    with pytest.raises(TypeError, match="BeamSearchSettings.*GeneticSettings"):
        strategy_from(None)  # no hidden default: the algorithm is always chosen explicitly
    with pytest.raises(TypeError):
        strategy_from("genetic")


def test_run_search_without_a_strategy_fails_before_anything_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={})
    with pytest.raises(TypeError, match="no search strategy"):
        _run(tmp_path, runner, interface="0", strategy=None)
    assert runner.rounds_run == []


def test_the_beam_settings_given_reach_the_strategy_that_runs(tmp_path, monkeypatch):
    from autodpd.odyssey import search as search_module

    monkeypatch.chdir(tmp_path)
    used = []
    original = search_module.Search.__init__

    def spy(self, *args, **kwargs):
        original(self, *args, **kwargs)
        used.append(self.strategy)

    monkeypatch.setattr(search_module.Search, "__init__", spy)
    _run(tmp_path, FakeRunner(energy_by_n_solute={}), interface="0",
         strategy=BeamSearchSettings(exploration_fraction=0.3, exploration_floor=0.25))
    assert used[0].exploration_fraction == 0.3 and used[0].exploration_floor == 0.25


def test_run_search_accepts_strategy_settings(tmp_path, monkeypatch):
    from autodpd.odyssey.strategies import GeneticSettings

    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={})
    _run(tmp_path, runner, interface="0", strategy=GeneticSettings(population_size=6, n_generations=1, n_survivors=2))
    assert runner.rounds_run == [1, 2]
    assert runner.n_candidates[1] <= 6


def test_everything_but_the_structure_survives_a_json_round_trip():
    """A workflow manager stores a node's inputs as data; these must come back unchanged."""
    import dataclasses
    import json

    import pandas as pd

    from autodpd.odyssey.lammps_runner import LammpsSpec
    from autodpd.odyssey.strategies import BeamSearchSettings, GeneticSettings

    potential = pd.DataFrame({"Name": ["P"], "Filename": [["/a/b.pb"]], "Model": ["GRACE"], "Species": [["Nb", "Ni"]],
                              "Config": [["pair_style grace \n", "pair_coeff * * /a Nb Ni \n"]]})
    inputs = [
        (LammpsSpec, LammpsSpec(project_path="p", potential=potential.to_dict("list"),
                                resource_dict={"cores": 1, "partition": None}, extra_lammps_commands=["a"])),
        (SearchSettings, SearchSettings(max_calculations_per_round=100, n_solute_max=3)),
        (ThermoReferences, ThermoReferences(energy_clean_defect=-1.5, n_atoms_cell=10, mu_host=-4.0,
                                            mu_solute_bulk=-7.0)),
        (BeamSearchSettings, BeamSearchSettings(exploration_fraction=0.2)),
        (GeneticSettings, GeneticSettings(population_size=20, seed=3)),
    ]
    for cls, value in inputs:
        restored = cls(**json.loads(json.dumps(dataclasses.asdict(value))))
        assert restored == value, cls.__name__


def test_a_potential_given_as_plain_data_builds_the_same_runner(tmp_path):
    import pandas as pd

    from autodpd.odyssey.lammps_runner import LammpsSpec

    potential = pd.DataFrame({"Name": ["P"], "Species": [["Nb", "Ni"]]})
    runner = LammpsSpec(project_path=str(tmp_path / "pr"), potential=potential.to_dict("list")).build("namer")
    assert runner.stages[0].job_kwargs["potential"].equals(potential)


# -- input validation: clear errors, early ----------------------------------------------------------

def test_an_interface_that_was_not_detected_is_rejected_not_silently_replaced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=r"interface '7' was not detected.*\['0', '1'\]"):
        _run(tmp_path, FakeRunner(energy_by_n_solute={}), interface="7")


def test_without_a_terminal_a_missing_interface_is_an_error_that_names_the_fix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def no_terminal(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_terminal)
    with pytest.raises(ValueError, match="pass interface="):
        _run(tmp_path, FakeRunner(energy_by_n_solute={}))


@pytest.mark.parametrize("change, message", [
    ({"solute": "Xx"}, "not a chemical symbol"),
    ({"mu_range": (2.0, -1.0)}, "low < high"),
    ({"defect_site_distance_cutoff": 0}, "must be positive"),
    ({"structure": "not a structure"}, "must be a structure"),
])
def test_bad_inputs_are_rejected_before_anything_runs(tmp_path, monkeypatch, change, message):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(energy_by_n_solute={})
    kwargs = {"interface": "0"}
    structure = change.pop("structure", None)
    kwargs.update(change)
    solute = kwargs.pop("solute", "Nb")
    with pytest.raises((ValueError, TypeError), match=message):
        run_search(read(POSCAR) if structure is None else structure, solute, "S9_test", lambda namer: runner,
                   settings=SearchSettings(max_calculations_per_round=50, n_solute_max=1), strategy=BEAM,
                   references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=100, mu_host=0.0,
                                               mu_solute_bulk=0.0),
                   out_path=str(tmp_path / "r.pkl.gz"), checkpoint_path=str(tmp_path / "c.pkl"),
                   log=lambda msg: None, **kwargs)
    assert runner.rounds_run == []


def test_the_folders_of_the_output_files_are_created(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kwargs = dict(interface="0")
    run_search(read(POSCAR), "Nb", "S9_test", lambda namer: FakeRunner(energy_by_n_solute={}),
               settings=SearchSettings(max_calculations_per_round=50, n_solute_max=1),
        strategy=BEAM,
               references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=100, mu_host=0.0,
                                           mu_solute_bulk=0.0),
               out_path=str(tmp_path / "new" / "deeper" / "r.pkl.gz"), checkpoint_path=str(tmp_path / "x" / "c.pkl"),
               log=lambda msg: None, **kwargs)
    assert (tmp_path / "new" / "deeper" / "r.pkl.gz").exists() and (tmp_path / "x" / "c.pkl").exists()


def test_the_phase_diagram_range_is_automatic_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, _ = _run(tmp_path, FakeRunner(energy_by_n_solute={1: -2.0, 2: -5.0}), interface="0")
    low, high = result.dpd.mu_solute
    assert high >= 0.5 and low < high
    # the crossings of the phases added are inside the range, with the margin below the lowest
    for n in (1, 2):
        mu_star = result.mu_history[n]
        assert low <= mu_star <= high


def test_a_given_phase_diagram_range_is_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, _ = _run(tmp_path, FakeRunner(energy_by_n_solute={}), interface="0", mu_range=(-3.0, 1.0))
    assert list(result.dpd.mu_solute) == [-3.0, 1.0]


def test_the_phase_diagram_range_options_are_checked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='"auto"'):
        _run(tmp_path, FakeRunner(energy_by_n_solute={}), interface="0", mu_range="wide")


def test_the_automatic_range_settings_are_passed_on(tmp_path, monkeypatch):
    from autodpd.dpd import AutoRange

    monkeypatch.chdir(tmp_path)
    result, _ = _run(tmp_path, FakeRunner(energy_by_n_solute={}), interface="0",
                     mu_range=AutoRange(upper=3.0, margin=0.25, round_to=0))
    assert result.dpd.mu_solute[1] >= 3.0


def test_the_repeats_and_symmetry_found_are_logged_before_anything_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = []
    runner = FakeRunner(energy_by_n_solute={})
    repeated = read(POSCAR).repeat((1, 1, 2))
    result, _ = _run(tmp_path, runner, structure=repeated, log=messages.append, interface="0")
    text = "\n".join(messages)
    assert "Repetitions found: the interface unit is repeated" in text and "(2 copies)" in text
    assert "Interface 0: twin operation mirror" in text
    first_round = next(i for i, m in enumerate(messages) if m.startswith("=== n_solute=1"))
    assert next(i for i, m in enumerate(messages) if m.startswith("Repetitions found")) < first_round
    # one calculation per site type in the first round: the two copies of a site are equivalent
    assert runner.n_candidates[1] < len(result.sites) / 2


def test_a_single_interface_unit_is_reported_as_such(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = []
    _run(tmp_path, FakeRunner(energy_by_n_solute={}), log=messages.append, interface="0")
    assert any(m.startswith("No repetitions found: the cell is one interface unit (1 x 1)") for m in messages)


def test_a_search_runs_on_an_asymmetric_interface(tmp_path, monkeypatch):
    from test_site_identification import asymmetric_bicrystal

    monkeypatch.chdir(tmp_path)
    messages = []
    structure, _ = asymmetric_bicrystal()
    runner = FakeRunner(energy_by_n_solute={})
    result, _ = _run(tmp_path, runner, structure=structure, log=messages.append, interface="0")
    assert runner.rounds_run == [1, 2] and set(result.results["n_solute"]) == {1, 2}
    assert any("found by anomaly detection" in m for m in messages)
    assert any("no twin operation (asymmetric)" in m for m in messages)


def test_the_defect_area_is_computed_from_the_cell(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = []
    _run(tmp_path, FakeRunner(energy_by_n_solute={}), log=messages.append, interface="0")
    cell = read(POSCAR).cell
    assert f"Defect area {cell[1, 1] * cell[2, 2]:.3f} A^2 (one interface plane of the cell)" in messages


class FakeVerifier:
    """Stands in for DftVerifier: records what the search hands it."""
    out_path = "dft.pkl"

    def __init__(self):
        self.rounds, self.entered, self.exited = [], False, False
        import pandas as pd
        self.results = pd.DataFrame({"Energy": [-5.0]})

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.exited = True

    def step(self):
        pass

    def add_round(self, round_df, n_solute):
        self.rounds.append(n_solute)

    def wait(self, poll_interval):
        pass


def test_dft_verification_is_built_with_the_namer_and_sites_and_gets_every_round(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    verifier, seen = FakeVerifier(), {}

    def make_verifier(namer, sites):
        seen["namer"], seen["sites"] = namer, sites
        return verifier

    result, runner_seen = _run(tmp_path, ContextRunner(energy_by_n_solute={}), interface="0", dft=make_verifier)
    assert seen["namer"] is runner_seen["namer"] and seen["sites"] == list(result.sites)
    assert verifier.rounds == [1, 2] and verifier.entered and verifier.exited
    assert result.dft is verifier and list(result.dft.results["Energy"]) == [-5.0]


def test_without_dft_there_is_no_verifier(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, _ = _run(tmp_path, FakeRunner(energy_by_n_solute={}), interface="0")
    assert result.dft is None


def test_dft_spec_builds_a_verifier_with_a_vasp_runner(tmp_path, monkeypatch):
    pytest.importorskip("vaspparser.compatibility.file")
    from autodpd.odyssey.dft_stage import DftSpec, DftVerifier
    from autodpd.odyssey.settings import DftSettings
    from autodpd.odyssey.vasp_runner import VaspRunner, VaspStage

    monkeypatch.chdir(tmp_path)
    spec = DftSpec(project_path=str(tmp_path / "dft"),
                   stages=[VaspStage(vasp_input={"plane_wave_cutoff": 520}, vasp_command="srun vasp_std",
                                     resource_dict={"cores": 32, "partition": "cpu"})],
                   state_path=str(tmp_path / "state.pkl"), out_path=str(tmp_path / "dft.pkl"),
                   settings=DftSettings(n_lowest=3, n_spread=1))
    verifier = spec.build(namer="namer", sites=["a", "b"], log=print)
    assert isinstance(verifier, DftVerifier) and isinstance(verifier.runner, VaspRunner)
    assert verifier.runner.max_cores == 320 and verifier.settings.n_lowest == 3 and verifier.sites == ["a", "b"]


def test_a_dft_spec_can_relax_with_a_potential_before_vasp_and_survives_a_json_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("vaspparser.compatibility.file")
    import dataclasses
    import json

    from autodpd.odyssey.dft_stage import DftSpec
    from autodpd.odyssey.lammps_runner import LammpsStage
    from autodpd.odyssey.vasp_runner import VaspStage

    monkeypatch.chdir(tmp_path)
    spec = DftSpec(project_path=str(tmp_path / "dft"),
                   stages=[LammpsStage(potential={"Name": ["P"]}, resource_dict={"cores": 4}),
                           VaspStage(vasp_input={"plane_wave_cutoff": 520}, vasp_command="srun vasp_std",
                                     resource_dict={"cores": 32, "partition": "cpu"})],
                   state_path=str(tmp_path / "state.pkl"), out_path=str(tmp_path / "dft.pkl"))
    assert DftSpec(**json.loads(json.dumps(dataclasses.asdict(spec)))) == spec
    runner = spec.build(namer="namer", sites=["a"], log=print).runner
    assert len(runner.stages) == 2 and runner.chain_stages and runner.resource_dict["cores"] == 32


def test_a_lammps_spec_with_stages_survives_a_json_round_trip_and_builds_them(tmp_path):
    import dataclasses
    import json

    from autodpd.odyssey.lammps_runner import LammpsSpec, LammpsStage

    spec = LammpsSpec(project_path=str(tmp_path / "pr"), potential={"Name": ["P"]}, chain_stages=False,
                      stages=[LammpsStage(minimization_options={"style": "fire"}),
                              LammpsStage(minimization_options={"style": "cg"})])
    assert LammpsSpec(**json.loads(json.dumps(dataclasses.asdict(spec)))) == spec
    runner = spec.build("namer")
    assert [s.job_kwargs["minimization_options"]["style"] for s in runner.stages] == ["fire", "cg"]
    assert not runner.chain_stages


# -- cells that are not two equivalent interfaces --------------------------------------------------------------

S5 = Path(__file__).parent / "data" / "Ni_S5_310.POSCAR"


def _run_cell(tmp_path, structure, runner, energy_clean, **kwargs):
    messages = []
    result = run_search(
        structure, "Nb", "S5_test", runner,
        settings=SearchSettings(max_calculations_per_round=20, n_solute_max=1), strategy=BEAM,
        references=ThermoReferences(energy_clean_defect=energy_clean, n_atoms_cell=len(structure), mu_host=-4.45,
                                    mu_solute_bulk=-7.0),
        out_path=str(tmp_path / "results.pkl.gz"), checkpoint_path=str(tmp_path / "checkpoint.pkl"),
        log=messages.append, **kwargs)
    return result, messages


def test_a_slab_with_a_defect_gets_the_defect_energy_from_reference_calculations(tmp_path, monkeypatch, capsys):
    from test_surface_references import EPS, GAMMA_GB, GAMMA_S, ModelRunner, _slab

    from autodpd.odyssey.defect_cell_reduction import defect_area
    from autodpd.odyssey.site_identification import identify_defect_sites

    monkeypatch.chdir(tmp_path)
    slab = _slab(read(S5), cut=0.0)
    _, _, geometry = identify_defect_sites(coords=slab.positions, lattice=np.array(slab.cell), return_geometry=True)
    area = defect_area(slab.cell, geometry)
    gb = next(k for k, info in geometry["interfaces"].items() if info["kind"] == "defect")

    class Spec:  # the model runner for the reference structures, the fake one for the search
        def build(self, namer, log):
            return FakeRunner(energy_by_n_solute={}) if isinstance(namer, JobNamer) else ModelRunner(namer)

    result, messages = _run_cell(tmp_path, slab, Spec(), len(slab) * EPS + (2 * GAMMA_S + GAMMA_GB) * area,
                                 interface=gb)
    clean = result.dpd.phases[0]
    assert clean["clean_formation_energy"] == pytest.approx([GAMMA_GB])
    assert any(m.startswith(f"Clean formation energy of interface {gb}:") for m in messages)
    assert (tmp_path / "S5_test_surface_references.json").exists()
    listing = capsys.readouterr().out
    assert listing.count("(surface)") == 2 and listing.count("(defect)") == 1


def test_stacked_copies_are_warned_about_and_counted(tmp_path, monkeypatch):
    from autodpd.odyssey.defect_cell_reduction import defect_area
    from autodpd.odyssey.site_identification import identify_defect_sites

    monkeypatch.chdir(tmp_path)
    stacked = read(S5).repeat((2, 1, 1))
    _, _, geometry = identify_defect_sites(coords=stacked.positions, lattice=np.array(stacked.cell),
                                           return_geometry=True)
    area = defect_area(stacked.cell, geometry)
    result, messages = _run_cell(tmp_path, stacked, lambda namer: FakeRunner(energy_by_n_solute={}),
                                 len(stacked) * -4.45 + 4 * 0.05 * area, interface="0")
    assert any(m.startswith("WARNING: the cell is 2 copies of a smaller cell stacked along the interface normal")
               for m in messages)
    assert result.dpd.phases[0]["clean_formation_energy"] == pytest.approx([0.05])


def test_a_plain_bicrystal_keeps_the_two_interface_formula_and_gets_no_warning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, messages = _run_cell(tmp_path, read(S5), lambda namer: FakeRunner(energy_by_n_solute={}), -500.0,
                                 interface="0")
    assert result.dpd.phases[0]["clean_formation_energy"] is None
    assert not any("stacked along the interface normal" in m for m in messages)


def test_the_result_gives_the_structures_of_the_diagram_s_phases(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, _ = _run(tmp_path, FakeRunner(energy_by_n_solute={1: -2.0, 2: -3.5}), interface="0")
    table = result.dpd_structures()
    assert list(table["Phase"]) == ["n=1", "n=2"]
    assert list(table["Energy"]) == [-2.0, -3.5]
    assert {"Stable", "Stable_from", "Stable_to", "Final_structure"} <= set(table.columns)


# -- bulk intermetallics, and which search the files belong to -----------------------------------------

def test_the_chemical_potential_of_an_intermetallic_follows_from_its_energy():
    from autodpd.odyssey.settings import Intermetallic

    # Ni3Nb: 4 atoms at -7 eV are -28 eV; 3 Ni at -5.5 take -16.5, which leaves -11.5 for Nb
    assert Intermetallic("Ni3Nb", energy_per_atom=-7.0).solute_chemical_potential("Nb", {"Ni"}, -5.5) == \
        pytest.approx(-11.5)
    # a phase without formation energy, 6 Ni at -5.5 and 7 Nb at -10: exactly the bulk solute
    assert Intermetallic("Ni6Nb7", energy_per_atom=(6 * -5.5 + 7 * -10.0) / 13).solute_chemical_potential(
        "Nb", {"Ni"}, -5.5) == pytest.approx(-10.0)
    assert Intermetallic("delta phase", mu_solute=-10.4).solute_chemical_potential("Nb", {"Ni"}, -5.5) == -10.4


@pytest.mark.parametrize("name", ["Ni3Mo", "Nb", "Co3Nb", "Ni2CrNb", "delta phase"])
def test_an_intermetallic_that_is_not_host_and_solute_is_rejected(name):
    from autodpd.odyssey.settings import Intermetallic

    with pytest.raises(ValueError, match="Intermetallic"):
        Intermetallic(name, energy_per_atom=-7.0).solute_chemical_potential("Nb", {"Ni"}, -5.5)


@pytest.mark.parametrize("values", [{}, {"energy_per_atom": -7.0, "mu_solute": -10.0}, {"mu_solute": float("nan")}])
def test_an_intermetallic_needs_exactly_one_finite_value(values):
    from autodpd.odyssey.settings import Intermetallic

    with pytest.raises(ValueError, match="only one"):
        Intermetallic("Ni3Nb", **values)


def _run_with(tmp_path, runner, solute="Nb", log=lambda m: None, intermetallics=None, **settings):
    return run_search(
        read(POSCAR), solute, "S9_test", lambda namer: runner, strategy=BEAM, interface="0", log=log,
        settings=SearchSettings(max_calculations_per_round=50, **settings),
        references=ThermoReferences(energy_clean_defect=0.0, n_atoms_cell=106, mu_host=-5.5, mu_solute_bulk=-10.0,
                                    intermetallics=intermetallics),
        out_path=str(tmp_path / "results.pkl.gz"), checkpoint_path=str(tmp_path / "checkpoint.pkl"))


def test_run_search_marks_the_intermetallics_and_searches_as_without_them(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages, histories = [], []
    for name, intermetallics in (("a", None), ("b", [{"name": "Ni3Nb", "energy_per_atom": -7.0}])):  # plain data
        (tmp_path / name).mkdir()
        runner = FakeRunner({}, default_energy=-4.0)  # mu* = -4 / n + 4.5: positive from the first round on
        result = _run_with(tmp_path / name, runner, log=messages.append, intermetallics=intermetallics)
        histories.append((runner.rounds_run, result.mu_history))
    assert histories[0] == histories[1] and histories[0][0] == [1, 2, 3]
    assert [(i["label"], i["mu_solute"].tolist()) for i in result.dpd.intermetallics] == [("Ni3Nb", [-11.5])]
    assert any("Intermetallic Ni3Nb" in m and "-1.500 eV" in m and "metastable" in m for m in messages)


def test_run_search_refuses_the_files_of_a_run_with_another_solute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_with(tmp_path, FakeRunner({}), n_solute_max=1)
    with pytest.raises(ValueError, match=r"Nb, now Mo"):
        _run_with(tmp_path, FakeRunner({}), solute="Mo", n_solute_max=2)
