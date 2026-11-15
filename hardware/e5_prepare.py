"""
E5 step 1 (no submission): build the hardware circuits and a manifest.

Instance selection rule, fixed BEFORE any hardware run and blind to outcomes (uses only
circuit metrics from E4): among the binary F=4 evaluation instances of E4, keep those
whose p=1 circuit has ESP >= 0.5 on FakeFez, sort by p=1 two-qubit gate count and take
the smallest, the median and the largest. Each is run at p in {1, 2}.

For each circuit, the per-instance refined angles are recomputed with exactly the E2/E4
procedure and checked against E4's noiseless P(opt). Outputs (hardware/e5_circuits/):
  circuits.qpy   logical QAOA circuits with measurement (Qiskit QPY, qiskit 2.5.2)
  manifest.json  keys, angles, ideal metrics, uniform-guessing baseline, E4 noisy results,
                 and the optimal / feasible basis states for scoring hardware counts.

Usage (from repo root, main .venv): python hardware/e5_prepare.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import qpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore.circuits import qaoa_circuit                                   # noqa: E402
from restore.classical import milp_candidate                                # noqa: E402
from restore.encodings import build_encoding                                # noqa: E402
from restore.instance_sets import eval_keys, load                           # noqa: E402
from restore.metrics import distribution_metrics, state_table               # noqa: E402
from restore.qaoa import QAOAProblem, optimize                              # noqa: E402

ENC, F, DEPTHS, ESP_MIN = "binary", 4, (1, 2), 0.5
REFINE_ITERS = 50
OUT = ROOT / "hardware" / "e5_circuits"


def select(e4: pd.DataFrame) -> list[tuple]:
    b = e4[(e4.enc == ENC) & (e4.F == F) & (e4.p == 1) & (e4.esp >= ESP_MIN)].sort_values(["twoq", "topo", "ftype"])
    b = b.reset_index(drop=True)
    picks = [0, (len(b) - 1) // 2, len(b) - 1]
    return [tuple(b.loc[j, ["topo", "rho", "ftype", "i", "twoq", "esp"]]) for j in picks]


def main():
    e4 = pd.read_csv(ROOT / "results" / "e4_noise.csv")
    P = json.loads((ROOT / "results" / "e2_params.json").read_text(encoding="utf-8"))
    chosen = select(e4)
    keys = {(k[0], k[1], k[2], k[5]): k for k in eval_keys(F)}
    OUT.mkdir(parents=True, exist_ok=True)
    circuits, manifest = [], dict(rule=__doc__.split("Usage")[0].strip(), enc=ENC, F=F, circuits=[])
    for topo, rho, ftype, i, twoq_fez, esp_fez in chosen:
        key = keys[(topo, rho, ftype, int(i))]
        inst = load(key)
        opt = milp_candidate(inst)["cost"]
        enc = build_encoding(inst, ENC)
        pr = QAOAProblem.from_encoding(enc)
        tab = state_table(enc, opt)
        for p in DEPTHS:
            th, _, _ = optimize([pr], np.array(P["params"][f"{ENC}|{p}"]["theta"]), P["alpha"], REFINE_ITERS)
            ideal = distribution_metrics(tab, pr.probs(th))
            row = e4[(e4.enc == ENC) & (e4.F == F) & (e4.topo == topo) & (e4.rho == rho)
                     & (e4.ftype == ftype) & (e4.i == i) & (e4.p == p)].iloc[0]
            assert abs(ideal["p_opt"] - row.ideal_p_opt) < 1e-12, "angles do not reproduce E4"
            name = f"{topo}_{rho}_{ftype}_{int(i)}_p{p}"
            qc = qaoa_circuit(enc, th, measure=True)
            qc.name = name
            circuits.append(qc)
            manifest["circuits"].append(dict(
                name=name, key=list(key), p=p, n_qubits=enc.n_qubits, theta=list(map(float, th)),
                opt_cost=opt, ideal_p_opt=ideal["p_opt"], ideal_p_feasible=ideal["p_feasible"],
                uniform_p_opt=float(row.uniform_p_opt),
                fakefez_twoq=int(row.twoq), fakefez_esp=float(row.esp),
                e4_noisy_p_opt=float(row.noisy_p_opt), e4_noisy_p_feasible=float(row.noisy_p_feasible),
                optimal_states=[int(z) for z in np.flatnonzero(tab.optimal)],
                feasible_states=[int(z) for z in np.flatnonzero(tab.feasible)]))
            print(f"{name}: {enc.n_qubits} qubits, FakeFez 2q={int(row.twoq)}, ESP={row.esp:.3f}, "
                  f"ideal P(opt)={ideal['p_opt']:.4f} vs uniform {row.uniform_p_opt:.4f}, "
                  f"E4 noisy {row.noisy_p_opt:.4f}")
    with open(OUT / "circuits.qpy", "wb") as fh:
        qpy.dump(circuits, fh)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {len(circuits)} circuits to {OUT}")


if __name__ == "__main__":
    main()
