# Encoding Matters: QAOA-based multi-flow failure restoration

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24272705.svg)](https://doi.org/10.5281/zenodo.24272705)

Code, results and hardware data for the paper

> E. Amponsah, H. A. Goni, G. M. A. Boakye, A. N. Boakye, P. W. Ashiagbor, F. E. B. Owusu, J. Arthur,
> M. A. Vroom, D. M. Fosu, J. O. Agyemang and J. J. Kponyo, "Encoding Matters: Exact Capacity Penalties and Qubit Encodings for
> QAOA-Based Multi-Flow Restoration," manuscript under review, 2026.

When several flows must be rerouted after a link, node or SRLG failure, they compete for the remaining
capacity. We formulate their joint restoration as an unsplittable candidate-path assignment problem for
QAOA.
- **Exact capacity encoding:** capacity is enforced without slack qubits by penalizing inclusion-minimal
  overloading sets.
- **Encodings compared:** one-hot with a penalty, one-hot with an XY mixer, and binary.
- **Baselines:** an exact integer program, greedy CSPF, and simulated annealing.
- **Settings:** noiseless simulation, a calibrated IBM Heron noise model, IBM `ibm_kingston` hardware
  and AQT IBEX Q1 hardware.

The paper makes no claim of quantum advantage: at these sizes, classical solvers are far faster.

## Quick start

Python 3.12; the pinned versions are in `requirements.txt`.

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt       # Windows: .venv\Scripts\python
.venv/bin/python data/fetch_data.py                        # topologies, checksum-verified
.venv/bin/python -m pytest -q                              # encodings, simulator, solvers, ESP
```

Run all scripts from the repository root.

## Check the paper's numbers from the stored results (minutes)

`results/` holds the output of every experiment. Two scripts regenerate everything the paper reports from
those CSV files:
- `experiments/make_numbers.py` writes `paper/numbers.tex`, with every number in the paper as a LaTeX
  macro, and `results/frozen_numbers.csv`, which gives each value with its source file and definition.
- `experiments/make_figures.py` writes Figs. 2–4 to `paper/figures/`.

```
.venv/bin/python experiments/make_numbers.py
.venv/bin/python experiments/make_figures.py
git diff --stat            # no change means the stored results reproduce the paper exactly
```

## Re-run the experiments (hours)

`experiments/run_all.sh` runs everything in order. Approximate times are for a 6–8-core laptop.

Script and result file names use experiment IDs:
- **E1–E10:** the experiments in the table below. E5, the hardware runs, lives in `hardware/`. Table II of
  the paper lists what each experiment covers.
- **P2:** a design study on development instances only, which fixed the capacity encoding before any
  evaluation run.

| Script | Paper | Time |
|---|---|---|
| `e1_hardness.py` (3,600 instances) | Sec. I, IV: how often flows couple; greedy CSPF gap | ~1 min |
| `p2_capacity_encoding_choice.py` | Sec. III: penalty-term growth, slack-qubit cost, unbalanced ground states | ~1 min |
| `e2_train.py`, `e2_benchmark.py` | Fig. 2, Sec. V-A: encodings vs. baselines (192 instances, F = 3–6) | ~2.5 h, plus ~1.5 days for one-hot at F = 6 (24 qubits); resumable |
| `e8_sensitivity.py` | Sec. V-A: robustness to optimization budget, restarts and penalty weights | ~20 min |
| `build_times.py` | Sec. III: time to enumerate minimal sets and expand the Hamiltonian (K = 4, F = 3–6) | ~2 min |
| `e9_objective_sensitivity.py` | Sec. V-A: robustness to the drop-cost factor and the pre-routing order | ~2 min |
| `e10_k8.py all --workers N` | Sec. V-A: the encoding ranking at K = 8 (48 instances, F = 3, 9 vs. 24 qubits) | ~64 CPU-hours (~16 h with 4 workers, ~3 GB RAM each); resumable |
| `e7_unbalanced.py` | Table I, Sec. V-B: exact vs. unbalanced penalty | ~5 min |
| `e3_resources.py` (K = 4 and K = 8, F ≤ 6) | Fig. 3a, Sec. V-C: qubits and compiled two-qubit gates | ~3 h (K = 8, F = 5–6 dominates) |
| `e6_candidate_restriction.py` | Fig. 3b: candidate-restriction loss vs. K | <1 min |
| `e4_noise.py` | Fig. 4, Sec. V-D: Heron noise model (136 circuits) | many hours; resumable (`results/e4_noise_jobs.csv`) |

All randomness uses fixed seeds:
- instance draws;
- shot sampling during angle optimization;
- simulated annealing;
- transpilation;
- noise simulation.

The noiseless P(opt) values are then computed exactly from the state vector.

**Long runs and provenance:**
- **Resuming and splitting:** `e2_benchmark.py --resume` runs only the jobs missing from
  `results/e2_qaoa.csv` and checkpoints each finished job; `--reverse` processes the list from the other end,
  so two machines can share the work.
- **How the one-hot F = 6 jobs were run:** on two Windows machines with the pinned environment (66 and 30
  jobs). Each machine's raw output is kept in `results/e2_f6onehot_laptop_raw.csv` and
  `results/e2_f6onehot_lab_raw.csv`. The 10 jobs computed on both machines agree bit for bit.
- **E10 (K = 8):** `e10_k8.py all` runs a self-test, trains the angles (at F = 2), runs the 144
  (instance, encoding) jobs in parallel and merges them. It skips finished jobs, so an interrupted run
  resumes. The steps also exist as separate modes (`train`, `jobs`, `job N`, `classical`, `merge`), so
  several machines can share the jobs. The stored results were computed on Linux. The self-test reruns a
  published K = 4 job: every deterministic value (transferred angles, simulated annealing) reproduces to
  ~1e-16 across operating systems. After the 50-step COBYLA refinement, last-digit floating-point
  differences can lead the optimizer to a different, equally good point, so refined P(opt) values can
  differ in the third decimal on another platform.
- **K = 8 term cap:** the exact-penalty Hamiltonian is expanded with a cap of 2·10⁵ terms. One binary
  instance at F = 6 exceeds it and is recorded as `exceeded` in `results/e3_resources_cover_k8.csv`.

## Hardware runs (Table III)

`hardware/e5_circuits/` holds everything the hardware results need, so they can be re-scored without an
account:
- **Circuits:** the circuits as submitted (`circuits.qpy`) and as compiled for IBM
  (`ibm_transpiled.qpy`), plus the selection manifest (`manifest.json`).
- **Raw outputs:** the IBM counts (`ibm_counts.json`, job `dbqs4dok09pc73atq16g`), the AQT outputs
  (`aqt_raw/`) and the AQT job records (`aqt_jobs.json`).
- **Simulation:** a noise simulation with the run-day calibration of `ibm_kingston`
  (`ibm_noisy_sim_counts.json`).

| Script | Account needed | What it does |
|---|---|---|
| `e5_prepare.py` | no | selects circuits by size only, before any run |
| `e5_aqt_counts.py` | no | converts AQT outputs and checks their bit order against the noiseless distribution |
| `e5_analyze.py` | no | scores all sources on the true problem (Wilson intervals; binomial test vs. uniform guessing) and writes `results/e5_hardware.csv` |
| `e5_ibm_submit.py`, `e5_ibm_noisy_sim.py` | IBM Quantum (`QiskitRuntimeService.save_account`) | submit the IBM jobs; run the calibrated noise simulation |
| `e5_aqt_submit.py`, `e5_aqt_fetch.py` | Open Quantum (`OPENQUANTUM_CLIENT_ID`, `OPENQUANTUM_CLIENT_SECRET`) | submit and fetch the AQT jobs |

The Open Quantum scripts run in a separate environment with `openquantum-sdk==1.2.1`,
`openquantum-sdk-qiskit==1.1.2` and `qiskit==2.5.2`. `e5_aqt_submit.py` creates jobs only after checking
the plan, price and budget against a quote.

No error mitigation was used on either platform.

## Layout

| Path | Contents |
|---|---|
| `src/restore/` | topology loading, instance generation, exact/greedy solvers, encodings, QAOA simulator, circuit construction, simulated annealing, metrics |
| `experiments/` | one script per experiment, plus `make_numbers.py`, `make_figures.py` and `run_all.sh` |
| `hardware/` | E5 hardware scripts and data |
| `results/` | the CSV output and run log of every experiment |
| `paper/` | generated `numbers.tex` and figures |
| `data/` | topology download script and checksums |
| `tests/` | pytest suite |

## Licence

- **Code:** MIT (`LICENSE`).
- **Results and hardware data** (`results/`, `hardware/e5_circuits/`, `paper/`): CC BY 4.0
  (`LICENSE-DATA`).
- **Topology data:** remains under its own terms (`data/README.md`).

If you use this work, please cite the paper (`CITATION.cff`).
