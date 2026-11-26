#!/usr/bin/env bash
# Regenerates every result in results/ from scratch, in order, with the pinned .venv.
# Usage (from repo root, Git Bash): bash experiments/run_all.sh
set -euo pipefail
PY=".venv/Scripts/python"; [ -x "$PY" ] || PY=".venv/bin/python"
run() { echo "=== $* ($(date +%H:%M:%S))"; "$PY" -u "$@"; }

run experiments/e1_hardness.py --cand-mode pruned  --workers 6                  > results/e1_log.txt 2>&1
run experiments/p2_capacity_encoding_choice.py                                  > results/p2_capacity_log.txt 2>&1
run experiments/e2_train.py                                                     > results/e2_train_log.txt 2>&1
run experiments/e2_benchmark.py --workers 6                                     > results/e2_log.txt 2>&1
run experiments/e3_resources.py --capacity cover --workers 6                    > results/e3_cover_log.txt 2>&1
run experiments/e3_resources.py --capacity unbalanced --workers 6               > results/e3_unbalanced_log.txt 2>&1
run experiments/e3_resources.py --capacity unbalanced --k 8 --max-f 6 --workers 8 > results/e3_unbalanced_k8_log.txt 2>&1
run experiments/e3_resources.py --capacity cover --k 8 --max-f 6 --workers 8   > results/e3_cover_k8_log.txt 2>&1
rm -f results/e4_noise_jobs.csv
run experiments/e4_noise.py --workers 4                                         > results/e4_log.txt 2>&1
run experiments/e6_candidate_restriction.py --workers 8                        > results/e6_log.txt 2>&1
run experiments/e7_unbalanced.py --workers 6                                    > results/e7_log.txt 2>&1
run experiments/e8_sensitivity.py --workers 6                                   > results/e8_log.txt 2>&1
run experiments/build_times.py                                                  > results/build_times_log.txt 2>&1
run experiments/e9_objective_sensitivity.py --workers 6                         > results/e9_log.txt 2>&1
# E10 (K = 8, F = 3): selftest, training, 144 jobs in parallel (~64 CPU-hours), merge; resumable
run experiments/e10_k8.py all --workers 4                                      > results/e10_log.txt 2>&1
run experiments/make_numbers.py                                                 > results/make_numbers_log.txt 2>&1
run experiments/make_figures.py                                                 > results/make_figures_log.txt 2>&1
echo "=== all done ($(date +%H:%M:%S))"
