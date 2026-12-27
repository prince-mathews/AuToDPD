# AuToDPD

**Automated Toolkit for Defect Phase Diagrams.** From a relaxed defect supercell to a defect phase diagram,
automatically. AuToDPD searches the combinatorial space of solute arrangements at a planar defect, such as a grain
boundary, for the most stable one at every concentration, runs the calculations on a cluster, and builds the defect
phase diagram from the results.

Building a defect phase diagram usually means stitching together separate notebooks for finding sites, generating
configurations, submitting jobs, collecting results and plotting. AuToDPD does all of it in one package, with a
single call to `run_search`. It is made for planar defects and has been tested so far on symmetric tilt grain
boundaries (see [Scope](#scope)).

## What is a defect phase diagram?

A planar defect, such as a grain boundary or a stacking fault, can hold solute atoms in many arrangements, and
which one is most stable depends on the solute's chemical potential. The defect also competes with bulk phases for
the solute: once the chemical potential is high enough for a solute-rich bulk phase to form, that phase takes up
the solute instead, which limits the range of chemical potential the defect can reach. A defect phase diagram
plots the formation energy of each arrangement against that chemical potential. Each arrangement is a line, and the
lowest line at any chemical potential is the stable one, so the crossings mark transitions between segregation
states, with the clean defect at the low end and more heavily decorated ones as the chemical potential rises.

![Defect phase diagram of Nb at the Σ5(310) grain boundary in Ni](docs/images/ni_nb_sigma5_310_defect_phase_diagram.png)

*Nb at the Σ5(310) grain boundary in Ni, up to nine Nb atoms. The shaded regions are the stable segregation states;
the dashed lines are the formation energies of the best configuration at each number of Nb atoms.*

The stable segregation state sets properties such as the defect's energy and cohesion, and the diagram shows
what to expect at a given composition without guessing the arrangement in advance. It is only as good as the
arrangements put into it, which is why AuToDPD searches for the lowest-energy one at every concentration.

## What AuToDPD does

- **Finds the sites** at a planar defect in your supercell (any orientation, any cell shape, several repeats of
  the defect's unit) and the symmetry operations between them, so every distinct configuration is calculated once.
- **Searches** for the lowest-energy configuration at each number of solute atoms, `n_solute = 1, 2, 3, ...`,
  within a budget of calculations per round, by beam search or a genetic algorithm.
- **Stops** when further solute is thermodynamically inaccessible, or at a concentration you set.
- **Builds the defect phase diagram** (`autodpd.dpd`) and records how the best configuration evolves.
- **Runs on a cluster** through Slurm (or locally), survives crashes and resumes where it stopped.

## Installation

```bash
git clone https://github.com/prince-mathews/AuToDPD.git
cd AuToDPD
pip install -e .
```

## Quick start

`run_search` takes a structure and returns the results:

```python
from autodpd.odyssey.lammps_runner import LammpsSpec
from autodpd.odyssey.run import run_search
from autodpd.odyssey.settings import SearchSettings, ThermoReferences
from autodpd.odyssey.strategies import BeamSearchSettings

result = run_search(
    structure, "Nb", "S9_-11-4",                       # the defect supercell, the solute, a name for the run
    LammpsSpec(project_path="my_project", potential=potential, keep_jobs=False, job_directory="node_local",
               resource_dict={"cores": 1, "run_time_max": 1800, "partition": "<your partition>"}),
    settings=SearchSettings(max_calculations_per_round=10000),
    strategy=BeamSearchSettings(),
    references=ThermoReferences(energy_clean_defect=E_clean, n_atoms_cell=len(structure),
                                mu_host=E_host, mu_solute_bulk=E_solute),
    out_path="results.pkl.gz", checkpoint_path="checkpoint.pkl", log_path="search.log",
)
result.results, result.dpd, result.mu_history
```

- `structure` is the relaxed defect supercell (ASE or pyiron), `potential` a pandas DataFrame with the columns
  lammpsparser expects (`Name`, `Filename`, `Model`, `Species`, `Config`; example in
  [examples/run_search.ipynb](examples/run_search.ipynb)), and the references are the energy of the clean defect
  cell and the per-atom energies of host and solute in their bulk phases.
- `interface="0"` chooses the interface to decorate when two are detected (a periodic cell often holds two);
  without it you are asked.
- `defect_site_distance_cutoff` (default 5 Å) sets how far from the interface plane atoms count as sites, and
  `site_kwargs` passes options to the site detection, e.g. `{"normal": (1, 1, 4)}`, `{"repeats": (2, 3)}` or
  `{"detection": "anomaly"}`.
- [examples/run_search.ipynb](examples/run_search.ipynb) is a complete notebook: settings, reference energies,
  the search and its results.

## Running on a cluster

### Recommended settings

```python
runner = LammpsSpec(
    project_path="my_project", potential=potential,
    resource_dict={"cores": 1, "run_time_max": 1800, "partition": "<your partition>"},  # per Slurm job
    max_cores=128,                    # candidates running at once: as many as your queue allows
    job_minutes=15,                   # how long one Slurm job runs; it calculates several candidates
    keep_jobs=False,                  # delete each job once its result is in the results table
    job_directory="node_local",       # write each job on the compute node's own disk (see below)
    result_cache="/path/to/cache",    # optional: never calculate a configuration twice across runs
)
```

- **`job_directory`**: where each job runs. `project_path` is your pyiron project; `job_directory="project"`
  (the default) runs every job inside it, `"node_local"` runs it in `/tmp` on its compute node instead
  (`node_local_root` changes the folder). Use `"node_local"` when `project_path` is on a network filesystem:
  pyiron rewrites a job's HDF5 file while the job runs, which can damage the file there.
  - With `keep_jobs=False`, nothing of a job reaches `project_path` or pyiron's shared database.
  - With `keep_jobs=True`, the finished job is moved to `project_path` and recorded in the shared database.
  - Works with a single stage only.
- **`max_calculations_per_round`** (in `SearchSettings`): the most calculations a round may run. How much is
  enough depends on the defect and the size of the supercell. For small supercells of symmetric tilt CSL grain
  boundaries (up to about 30 sites at the decorated interface), 4 000 to 10 000 per round is a good starting
  point: on those tested so far (see [Scope](#scope)), with 24 (Σ5(310)) and 32 (Σ9) sites within 7 Å of the
  interface plane, larger budgets, up to 30 000, gave the same best configuration, and easier ones needed far less.
  Larger supercells and more geometrically complex defects could require a higher number. To check your own
  defect, repeat the search with a larger budget and see whether the best configurations stay the same.
- **Slurm jobs of several candidates**: each Slurm job calculates several candidates one after another, so the
  queue is not flooded with short jobs. By default, the number per job follows the measured time per candidate,
  so a job runs about `job_minutes` (15), at most half of `run_time_max`; until the first candidates are timed a
  job gets `initial_candidates_per_job` (10). `candidates_per_job=N` fixes the number instead. `run_time_max` is
  the limit for the whole job. Results are saved as each candidate finishes, so a job that ends early loses only
  the candidate it was working on.
- **`"partition"`**: a run goes to Slurm only when a partition is named, in `resource_dict` or in a stage's own.
  Without one (or with `"partition": None`) everything runs on the machine you start it from, as with
  `PyironRunner(executor_cls=SingleNodeExecutor)`.

### What a run writes

| File | What it is |
|---|---|
| `out_path` | the results table (every configuration, structures included), written when the search ends |
| `<out_path name>_rounds/n_solute_<n>.pkl.gz` | the same table, one file per round, written as each round ends |
| `checkpoint_path` | where the search resumes from |
| `<checkpoint_path>.round_plan`, `.round_results` | the round in progress (removed when it ends) |
| `<checkpoint_path>.lock`, `executorlib_cache.lock` | one kernel per run (see below) |
| `log_path` | the progress log |
| `<out_path name>_DPD_upto_n<n>.png` | the phase diagram after each round |
| `executorlib_cache/` | executorlib's working files, cleared automatically (`executor_cache_directory` in `LammpsSpec`) |
| `executorlib_cache_failed/`, `<project>/failed_on_node/` | files of failed calculations, for inspection; delete them when done |

`autodpd.odyssey.results_store.load_results(out_path)` reads the full table at any time, also while a search is
running. The search itself keeps only the light columns (energies, sites, provenance) in memory and returns them.

### Watching a run

Every round logs its candidates, its progress once per `poll_interval`, the best energy, the effective chemical
potential mu* of the best configuration (see [How the search works](#how-the-search-works)), and lines such as

```
n_solute=3: 512 queue job(s) of 8-40 candidate(s) (sized for job_minutes=10); longest on the worker 12.4 min of run_time_max=30 min
n_solute=3: places busy calculating 97 % of the round's 52.3 min (128 place(s)); waiting in the queue and starting up: median 35 s per job, longest 4.1 min
time per candidate (median of 10000): 5.4 s on the worker
```

A place is one queue job running at a time (`max_cores` divided by the cores a candidate needs); the busy share
is the time the places spent calculating, out of the round's time. The wait per job is its time in the queue and
starting up, not the wait of a candidate behind the others of its job.

A failed calculation is restarted (up to `max_restarts` times); the log shows the traceback of the first failure
of each kind. `autodpd.odyssey.progress.round_progress(checkpoint_path)` reports how far the running round has
got, from another notebook.

### Stopping, resuming and continuing

- **Resume:** run the same script again. The search continues from its checkpoint; an interrupted round
  continues where it stopped (`SearchSettings(resume_interrupted_round=...)`: `True`, `False` to start it over,
  or `"ask"`).
- **Continue a finished run:** raise `n_solute_max` and run again. A search that mu* has stopped calculates nothing
  more when run again; set `n_solute_max` or a larger `stop_after_n_positive_mu_star` to continue it.
- **Same search only:** a checkpoint is resumed only with the solute, structure, potential and LAMMPS settings it was
  written with; the message says what differs. Other reference energies are fine: mu* and the phase diagram are worked
  out again from the results. A finished job kept in `project_path` (`keep_jobs=True`) is likewise reused only if it
  is the same calculation; otherwise the run stops, so use another `project_path` for another potential.
- **Change settings between runs:** new settings apply to the rounds that have not run yet; completed rounds are
  kept as they are. E.g. a smaller `max_calculations_per_round` for larger `n_solute`: on resume, the parents of
  the next round are chosen again with the new settings. To recalculate completed rounds, e.g. with a larger
  `max_calculations_per_round`, start over (below); with a `result_cache`, configurations calculated before are
  taken from the cache instead of being calculated again.
- **Start over:** without a checkpoint, the search starts at `n_solute=1`. Result files of an earlier run are
  renamed to `<name>.before_fresh_start_<date-time>`, never overwritten.
- **One kernel per run:** a second notebook pointed at the same files stops with a message saying who holds the
  run. A lock left by a dead kernel is taken over automatically. Two runs started from the same folder need
  different `checkpoint_path`, `out_path` and `executor_cache_directory`.

## How the search works

```mermaid
flowchart TD
    A["Defect supercell<br/>relaxed, without solute"] --> B["Sites and symmetry<br/>interface planes, site labels,<br/>repeats and twin operation"]
    B --> C["Round n<br/>the strategy picks configurations with n solute atoms:<br/>beam search or genetic algorithm"]
    C --> D["Calculations<br/>LAMMPS relaxations through pyiron and executorlib,<br/>on a Slurm cluster or locally"]
    D --> E["Best configuration of the round<br/>added to the defect phase diagram"]
    E --> F{"Stop?<br/>μ* positive for several rounds,<br/>or n_solute_max reached"}
    F -- "no: round n + 1,<br/>grown from the best configurations" --> C
    F -- yes --> G["Results<br/>defect phase diagram, structures, provenance"]
    E -. optional .-> H["DFT check<br/>of the best configurations"]
```

1. **Sites and symmetry.** `identify_defect_sites` finds the interface plane(s) and labels every atom within a
   distance cutoff of a plane `<interface>-<shell>-<sub>` (with `:<copy>` when the cell holds several repeats of the
   interface unit). It works for any cell shape and plane normal. Defects with a mirror relation across the plane
   (e.g. symmetric grain boundaries) are found by it; others, e.g. asymmetric grain boundaries, by their
   coordination anomaly. The symmetry operations of the defect (the repeats, the twin operation, operations that
   keep each side) are found from the atom positions and logged before anything is calculated; configurations
   related by one of them are calculated once.
2. **Rounds.** Round `n` calculates configurations with `n` solute atoms, at most `max_calculations_per_round`
   of them. The strategy decides which:
   - **`BeamSearch`** (beam search) calculates every distinct configuration while a round's configurations fit
     in the budget. After that it keeps the best configurations of each round (by energy, plus a share for the
     biggest improvers over their parent) and grows each by one more solute atom, as many as fit. A share of
     each round (`exploration_fraction`, default 10 %) is drawn at random, weighted towards sites that have done
     well, so configurations the beam cannot reach still get a chance.
   - **`Genetic`** (genetic algorithm) breeds configurations of exactly `n` atoms over several generations,
     seeded from the best of the round before. It is still experimental.
3. **Stopping.** After each round the effective chemical potential mu* of its best configuration is computed:
   the average energy per solute atom at the defect minus the chemical potential of the solute in its pure bulk.
   A positive mu* means the solute is better off in its own bulk phase, so more solute is thermodynamically
   inaccessible. The search stops once mu* has been positive for `stop_after_n_positive_mu_star` rounds in a row,
   or runs up to `n_solute_max` if you set it.
4. **Phase diagram.** The best configuration of every round is added to the defect phase diagram, which is
   plotted after each round.

```python
from autodpd.odyssey.strategies import BeamSearchSettings, GeneticSettings

BeamSearchSettings(exploration_fraction=0.1, improvement_fraction=0.2, seed=0)
GeneticSettings(population_size=100, n_generations=8, n_survivors=10, seed=0)
```

A strategy of your own subclasses `autodpd.odyssey.strategies.Strategy` and implements `plan_batch` and `select`,
and optionally `end_round`, `reselect`, `restore_from_results`, `state_dict` and `load_state_dict`.

## Results and provenance

Every row of the results table is one calculated configuration: its energy, initial and final structure,
forces, `Site_indices` and `Site_labels`, `n_solute`, and where it came from: `origin` (`seed`, `beam`,
`exploration`; for the genetic algorithm `extension`, `random`, `crossover`, `mutation`), `parent` (the
lowest-energy configuration it was grown from), `parent_energy`, `delta_vs_parent`, `selected_as` (`energy`,
`momentum`, `all` or empty), `round_rank`, `From_cache`, and the time it took (`Run_seconds` on the worker,
`Turnaround_seconds` from submission to result, which includes waiting behind the other candidates of its queue
job). `Grain_slide`, `Pure_interface_change`, `Flagged_relaxation` and `Excluded` come from the check of every
relaxation (see [Grains that slide](#grains-that-slide)).

```python
from autodpd.odyssey.provenance import best_per_n, evolution_table, lineage, takeover_report, plot_occupancy_map

result.dpd_structures()  # the phases of the diagram with their initial and relaxed structures, and where each is stable
best_per_n(df)          # lowest-energy configuration at each n_solute (the phases of the diagram)
evolution_table(df)     # sites added/removed against the previous best, and whether it descends from it
takeover_report(df)     # where a new best took over: its lineage and where it branched off
lineage(df, config)     # ancestors of any configuration back to n_solute=1
plot_occupancy_map(df)  # which sites the best configuration occupies at each n_solute
```

While a search runs, `dpd_structures(out_path)` from `autodpd.odyssey.provenance` gives the same table for the rounds
finished so far (`dpd=`, the diagram, adds where each phase is stable; `stable_only=True` keeps only those).

A best configuration that does not descend from the previous best is a *possible* rearrangement: it can be
real, or the search may have missed a better path to it.

## More options

### Result cache shared between runs

`result_cache="path/to/folder"` keeps every finished calculation in that folder; a candidate found there is not
calculated again, and is marked in the `From_cache` column. A run gives the same results with or without the
cache, only faster. A path that does not exist yet starts a new cache.

- A result is found by its initial structure (species, positions, cell), so runs with another site cutoff
  still reuse the configurations they share.
- Results are kept per calculation setup (potential, minimization options, LAMMPS command, parser); another
  setup in the same folder gets its own section.
- `verify_cached_per_round` (default 10) cached results are recalculated each round; one that differs by more
  than `cache_tolerance` (1 meV) stops the run. This catches what the setup cannot show, e.g. another machine:
  energies of the same calculation can differ by several meV per solute atom between machines.
- Several runs can share a cache. `runner.import_into_result_cache(results_df)` adds the results of earlier
  runs of the same setup.

### Several stages per configuration

A configuration can be relaxed in several steps, e.g. with FIRE and then with CG:

```python
from autodpd.odyssey.lammps_runner import LammpsSpec, LammpsStage

runner = LammpsSpec(project_path="my_project", potential=potential, resource_dict=...,
                    stages=[LammpsStage(minimization_options={"style": "fire"}),
                            LammpsStage(minimization_options={"style": "cg"})],
                    chain_stages=True)  # the default
```

- Each stage starts from the structure the stage before relaxed. With `chain_stages=False` in `LammpsSpec` (or
  `DftSpec`), every stage starts from the constructed structure instead.
- A `LammpsStage` takes the spec's settings for what it leaves out: `potential`, `lmp_command` and
  `extra_lammps_commands` as they are, and `minimization_options` merged with its own. It can also have its own
  potential and its own `resource_dict`, e.g. another partition.
- The energy of a configuration is the last stage's. Each stage's energy is kept in the results as `Energy_s1`,
  `Energy_s2`, ...
- Consecutive stages with the same resources run in one Slurm job, one after another for each configuration, so a
  configuration does not queue again between them. A stage with other resources is a Slurm job of its own, which
  starts once the one before has finished.
- Several stages need `job_directory="project"`.

For another simulation code, give `PyironRunner` your own `Stage(job_function, job_kwargs, parse_job=...)`s. The
function is called as `fn(project_path, job_name, structure, cores, **job_kwargs)`, and `parse_job` reads its
finished job (see `autodpd/odyssey/pyiron_runner.py`).

### Checking the best configurations with DFT

After every round, the configurations with the lowest MLIP energy, plus a few spread over the energy range above
them, can be relaxed with VASP while the search carries on, so the true minimum is not missed because the potential
ranked it too high. Each relaxation starts from the constructed structure, with the same input for every
configuration. It runs through vaspparser's `vasp_file_interface_function`, like the LAMMPS stage. That function
is not in a vaspparser release yet: install vaspparser from its GitHub main branch, then `pip install -e ".[dft]"`
from the AuToDPD folder.

```python
from autodpd.odyssey.dft_stage import DftSpec
from autodpd.odyssey.settings import DftSettings
from autodpd.odyssey.vasp_runner import VaspStage

dft = DftSpec(
    project_path="dft_jobs",                     # a pyiron project of its own
    stages=[VaspStage(
        vasp_input={"plane_wave_cutoff": 520, "kpoints_kwargs": {"mesh": [4, 4, 1]}, "calc_mode": "minimize",
                    "calc_kwargs": {"ionic_steps": 200}, "incar_file": {"ISPIN": 2, "LORBIT": 10}},
        vasp_command="srun -n {cores} vasp_std",
        resource_dict={"cores": 32, "run_time_max": 24 * 3600, "partition": "cpu"})],
    state_path="S9_dft_state.pkl", out_path="S9_dft.pkl",
    settings=DftSettings(n_lowest=25, n_spread=5, energy_window=1.0),
)
result = run_search(..., dft=dft)                # result.dft: the DftVerifier (see below)
```

To relax each configuration with a potential before VASP, put a stage before it, e.g.
`stages=[LammpsStage(potential=potential, resource_dict={"partition": "cpu", "cores": 4}), VaspStage(...)]`.
VASP then starts from that relaxed structure. Give the stage before VASP its own `resource_dict`; without one it
runs with VASP's resources, in the same Slurm job as VASP.

`vasp_input` holds the keyword arguments of `vasp_file_interface_function`. POTCARs are found through
`VASPPARSER_RESOURCE_PATH`, or `"resource_path"` in `vasp_input`. Every configuration is a Slurm job of its own,
and the DFT jobs are left running when the search ends (`wait_at_end=True` waits for them).

A killed, crashed or unconverged relaxation is continued as a new attempt (`<name>_r1`, `<name>_r2`, ...), up to
`max_restarts` times (default 100):

- without magnetic moments, from the CONTCAR of the last attempt;
- with moments (on the structure, or MAGMOM in `incar_file`), from the last ionic step that has moments, starting
  with those moments. Structures from `ase.build` already carry moments for Fe, Co and Ni.

A configuration that restarting does not help (it dies before any ionic step, twice in a row, or still has not
converged after `max_restarts`) waits for you. `result.dft.pending()` lists those configurations with the reason
and the job folder, and `result.dft.answer(n_solute, sites, "retry" | "start_over" | "give_up")` takes your
decision. `result.dft.report()` shows, per n_solute, which configuration DFT found lowest and where the potential had
ranked it, and `with result.dft as dft: dft.wait()` carries on with the jobs. After a kernel restart, running
`run_search` again with the same files resumes both the search and the DFT jobs.

### Bulk intermetallics in the phase diagram

A bulk intermetallic phase, e.g. Ni3Nb, can take up the solute at a lower chemical potential than the solute's own
bulk. Give its energy and it is marked in the phase diagram with a vertical line:

```python
from autodpd.odyssey.settings import Intermetallic, ThermoReferences

ThermoReferences(..., intermetallics=[
    Intermetallic("Ni3Nb", energy_per_atom=E_Ni3Nb),    # its formula and energy per atom, same potential as the rest
    Intermetallic("Ni6Nb7", mu_solute=mu_Nb),           # or the solute's chemical potential in it, absolute like
])                                                      # mu_solute_bulk
```

From the energy, the chemical potential is the one at which the phase is in equilibrium with the bulk host:
`mu_solute = (E - x * mu_host) / y` for x host and y solute atoms with total energy E. Defect phases stable only above
the lowest line are metastable against that bulk phase, but can still form where it does not nucleate. The search
itself does not use the lines: it still stops on mu* relative to the pure solute. For a diagram of your own, use
`DefectPhaseDiagram.add_intermetallic(label, mu_solute)`.

### Defect area and cell size

The area of the defect is computed from the cell you search, for any cell shape: `defect_area(cell, geometry)` in
`autodpd.odyssey.defect_cell_reduction` gives the area of one interface plane of that cell. A cell repeated in the
plane has a proportionally larger area, so the search cell can be as large as you want in the in-plane directions.

If your structure is already a repeated supercell, `reduce_defect_cell(structure)` returns the smallest cell of the
same defect. Relax the clean defect on that cell, then repeat it to the size you want to search. Either way, the
clean-defect reference energy must belong to the cell you search. A cell made of copies stacked along the normal
gets a warning, since every calculation is then larger than needed.

### Cells with vacuum

A gap along the normal wider than the bonding distance and than `defect_site_distance_cutoff` is vacuum. Its two
faces are listed as interfaces of kind `surface` next to the defects, and you can decorate either. The formation
energies then need the clean energy of the decorated interface without the surfaces. For a cell with surfaces and a
defect, `run_search` calculates, with your runner, the bulk cell of each grain next to a surface and a slab of it
with the same vacuum, takes the surface energies off, and logs every value. This works for crystals with one atom
in the primitive cell (e.g. fcc, bcc). For other crystals, or to use your own value, pass
`ThermoReferences(clean_defect_formation_energy=...)` in eV/A^2.

### Grains that slide

Some interatomic potentials resist the grains sliding past each other far less than DFT does. A relaxation can
then slide one grain rigidly against the other, and in a periodic cell that also rearranges the undecorated
interface. Every relaxation is checked for this: `Grain_slide` is how far the grains slid against each other in
the plane, `Pure_interface_change` how much the undecorated interface changed relative to its grains (both in A).
Relaxations above `SearchSettings(sliding_tolerance=0.5)` are flagged, and the log counts them every round.

```python
run_search(..., fix_grain_interiors=12.0)    # fix the atoms farther than 12 A from every interface
SearchSettings(..., exclude_sliding=True)    # leave flagged relaxations out of the search
```

- `fix_grain_interiors` fixes the grain interiors in the LAMMPS relaxations, so the grains keep their relative
  position while both interfaces relax freely. The structure you search must be the clean defect relaxed with the
  same potential: the fixed atoms then sit where they are in equilibrium, and the clean-defect energy holds as it
  is. The atoms fixed in each grain are logged. DFT verification relaxes the structures freely.
- `exclude_sliding=True` leaves flagged relaxations out of what is carried into the next round, of the phase
  diagram and of DFT verification. They are still calculated and kept in the results (`Excluded`).

## Package layout

```
autodpd/
    dpd/                         defect phase diagram: formation energies, stable phases, plots
    odyssey/                     the search
        run.py                   run_search: structure in, results out
        site_identification.py   interface planes and site labels
        defect_symmetry.py       repeats and symmetry operations of an interface
        sites.py                 choice of the interface to decorate, symmetry permutations, canonical configurations
        defect_cell_reduction.py defect area and the smallest cell of a defect
        grain_bulk.py            bulk cell of each grain and its stacking repeat
        surface_references.py    clean energy of the decorated interface in cells with vacuum
        search.py                the round loop that run_search runs
        rounds.py                what follows from a finished round (selection, mu*)
        strategies/              BeamSearch, Genetic and the Strategy interface
        candidates.py            beam children, exploration and survivor selection
        stopping.py              mu* stopping rule and its plot
        settings.py              SearchSettings, ThermoReferences, Intermetallic, DftSettings
        pyiron_runner.py         PyironRunner: submission through executorlib, restarts, cleanup
        lammps_runner.py         LammpsRunner, LammpsSpec, LammpsStage and the LAMMPS stage function
        vasp_runner.py           VaspRunner, VaspStage and the VASP stage function with its restart rules
        dft_selection.py         which configurations of a round go to DFT
        dft_stage.py             DftVerifier, DftSpec: DFT jobs alongside the search
        naming.py                job names
        result_cache.py          result cache shared between runs
        results_store.py         results table on disk, one file per round
        checkpoint.py            checkpoints
        round_state.py           the round in progress
        run_lock.py              one kernel per run
        progress.py              round_progress
        relaxation_check.py      fixed grain interiors, and the check for grains that slide
        search_identity.py       whether a job or a checkpoint belongs to the same calculation or search
        provenance.py            lineage and evolution of the best configurations
        logging_utils.py         the progress log
examples/
    run_search.ipynb             complete example notebook
    dpd_example_usage.py         the phase diagram on its own
tests/                           pytest suite
```

## Scope

Tested on two symmetric tilt grain boundaries in Ni with Nb (Σ9 and Σ5(310)), and on cells with several repeats
of the interface unit. Asymmetric grain boundaries are detected by their coordination anomaly and searched without a
twin operation; this has been checked only on a synthetic bicrystal so far. Other planar defects, e.g. stacking
faults, go through the same coordination-anomaly detection but have not been tested, nor have twist grain
boundaries. Point defects are not supported. The DFT verification has been tested with a fake VASP only, not yet on a cluster.
Cells with vacuum have been tested with model energies only, not yet with real calculations.

## Running tests

```bash
pip install -e ".[test]"
pytest tests/
```

## License

MIT
