"""
E5 / AQT: turn the raw IBEX Q1 outputs into Qiskit-convention counts (aqt_counts.json).

Bit order. The Open Quantum Qiskit plugin passes these bitstrings unchanged into a Qiskit
Result (oq_backend._counts_bits_to_hex_keys: int(bitstring, 2)), i.e. it treats them as
Qiskit order (qubit 0 = rightmost). We adopt that convention and CHECK it independently of
the scoring metric: for each circuit, the total-variation distance between the hardware
distribution and the noiseless QAOA distribution is computed for the string as given and
for the reversed string. The convention is accepted only if it is closer on every INFORMATIVE circuit (one whose
output is closer to the noiseless distribution than to uniform noise); noise-dominated
circuits cannot discriminate the order and are reported but not used for the check.

Usage (from repo root, main .venv): python hardware/e5_aqt_counts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from restore.encodings import build_encoding           # noqa: E402
from restore.instance_sets import load                 # noqa: E402
from restore.qaoa import QAOAProblem                   # noqa: E402

OUT = ROOT / "hardware" / "e5_circuits"


def tv(counts: dict, probs: np.ndarray, reverse: bool) -> float:
    n = sum(counts.values())
    emp = np.zeros_like(probs)
    for b, c in counts.items():
        s = b.replace(" ", "")
        emp[int(s[::-1] if reverse else s, 2)] += c / n
    return 0.5 * float(np.abs(emp - probs).sum())


def main():
    man = {c["name"]: c for c in json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))["circuits"]}
    jobs = json.loads((OUT / "aqt_jobs.json").read_text(encoding="utf-8"))["jobs"]
    res, checks = {}, {}
    for j in jobs:
        name = j["name"]
        raw = json.loads((OUT / "aqt_raw" / f"{name}.json").read_text(encoding="utf-8"))
        c = man[name]
        enc = build_encoding(load(tuple(c["key"])), "binary")
        probs = QAOAProblem.from_encoding(enc).probs(np.array(c["theta"]))
        assert all(len(b.replace(" ", "")) == enc.n_qubits for b in raw), "unexpected bitstring width"
        d_as_is, d_rev = tv(raw, probs, False), tv(raw, probs, True)
        uniform = tv(raw, np.full_like(probs, 1 / len(probs)), False)
        checks[name] = dict(shots=sum(raw.values()), tv_as_given=d_as_is, tv_reversed=d_rev, tv_to_uniform=uniform)
        print(f"{name}: shots={sum(raw.values())}  TV(as given)={d_as_is:.3f}  TV(reversed)={d_rev:.3f}  "
              f"TV(to uniform)={uniform:.3f}")
        res[name] = raw
    # A circuit can discriminate the bit order only if its output is closer to the noiseless
    # distribution (under some order) than to uniform noise. The order is a property of the
    # device/output format, identical for all jobs, so the informative circuits decide it.
    for v in checks.values():
        v["informative"] = min(v["tv_as_given"], v["tv_reversed"]) < v["tv_to_uniform"]
    inf = {k: v for k, v in checks.items() if v["informative"]}
    ok = len(inf) >= 1 and all(v["tv_as_given"] < v["tv_reversed"] for v in inf.values())
    print(f"informative circuits: {sorted(inf)}")
    if not ok:
        raise SystemExit("bit-order check FAILED on an informative circuit; inspect manually")
    (OUT / "aqt_counts.json").write_text(json.dumps(dict(
        convention="Qiskit (qubit 0 = rightmost), as used by openquantum-sdk-qiskit 1.1.2; verified by TV distance",
        checks=checks, counts=res), indent=1), encoding="utf-8")
    print("bit-order convention verified; wrote aqt_counts.json")


if __name__ == "__main__":
    main()
