"""
E5 analysis: score hardware counts on the TRUE restoration problem.

Sources per circuit: noiseless (manifest), E4 FakeFez noisy simulation (manifest),
ibm_kingston-calibrated noisy simulation (ibm_noisy_sim_counts.json), IBM hardware
(fetched once from the job, saved to ibm_counts.json), AQT hardware (aqt_counts.json,
written by e5_aqt_fetch.py). Metrics: P(opt) with a 95% Wilson interval, P(feasible),
amplification over uniform guessing, and a one-sided exact binomial test of
P(opt) > uniform guessing.

Usage (from repo root, main .venv): python hardware/e5_analyze.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hardware" / "e5_circuits"


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def fetch_ibm():
    path = OUT / "ibm_counts.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from qiskit_ibm_runtime import QiskitRuntimeService
    rec = json.loads((OUT / "ibm_job.json").read_text(encoding="utf-8"))
    job = QiskitRuntimeService(instance="open-instance").job(rec["job_id"])
    status = str(job.status())
    if "DONE" not in status.upper():
        print(f"IBM job {rec['job_id']}: {status}")
        return None
    result = job.result()
    out = dict(job_id=rec["job_id"], device=rec["device"],
               counts={c["name"]: result[k].data.meas.get_counts() for k, c in enumerate(rec["circuits"])},
               metrics=dict(usage=str(job.usage()) if hasattr(job, "usage") else None))
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def score(counts, c):
    n = sum(counts.values())
    opt, feas = set(c["optimal_states"]), set(c["feasible_states"])
    k_opt = sum(v for b, v in counts.items() if int(b.replace(" ", ""), 2) in opt)
    k_fea = sum(v for b, v in counts.items() if int(b.replace(" ", ""), 2) in feas)
    lo, hi = wilson(k_opt, n)
    return dict(shots=n, p_opt=k_opt / n, ci_lo=lo, ci_hi=hi, p_feasible=k_fea / n,
                amp=(k_opt / n) / c["uniform_p_opt"],
                p_vs_uniform=binomtest(k_opt, n, c["uniform_p_opt"], alternative="greater").pvalue)


def main():
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    sims = json.loads((OUT / "ibm_noisy_sim_counts.json").read_text(encoding="utf-8"))["counts"]
    ibm = fetch_ibm()
    aqt_path = OUT / "aqt_counts.json"
    aqt = json.loads(aqt_path.read_text(encoding="utf-8"))["counts"] if aqt_path.exists() else {}
    ibm_job = json.loads((OUT / "ibm_job.json").read_text(encoding="utf-8"))
    tq = {c["name"]: c for c in ibm_job["circuits"]}
    aqt_jobs = json.loads((OUT / "aqt_jobs.json").read_text(encoding="utf-8")) if (OUT / "aqt_jobs.json").exists() else {"jobs": []}
    aqt_cx = {j["name"]: j["cx"] for j in aqt_jobs["jobs"]}
    rows = []
    for c in man["circuits"]:
        base = dict(circuit=c["name"], p=c["p"], uniform=c["uniform_p_opt"])
        rows.append(dict(base, source="ideal", p_opt=c["ideal_p_opt"], p_feasible=c["ideal_p_feasible"],
                         amp=c["ideal_p_opt"] / c["uniform_p_opt"]))
        rows.append(dict(base, source="sim FakeFez (E4)", twoq=c["fakefez_twoq"], esp=c["fakefez_esp"],
                         p_opt=c["e4_noisy_p_opt"], p_feasible=c["e4_noisy_p_feasible"],
                         amp=c["e4_noisy_p_opt"] / c["uniform_p_opt"]))
        rows.append(dict(base, source="sim ibm_kingston", twoq=tq[c["name"]]["twoq"], esp=tq[c["name"]]["esp"],
                         **score(sims[c["name"]], c)))
        if ibm:
            rows.append(dict(base, source="HW ibm_kingston", twoq=tq[c["name"]]["twoq"], esp=tq[c["name"]]["esp"],
                             **score(ibm["counts"][c["name"]], c)))
        if c["name"] in aqt:
            rows.append(dict(base, source="HW AQT IBEX Q1", twoq=aqt_cx.get(c["name"]), **score(aqt[c["name"]], c)))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "e5_hardware.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 100)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
