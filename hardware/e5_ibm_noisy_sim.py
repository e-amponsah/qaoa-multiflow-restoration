"""
E5 / IBM: noise-model prediction for the exact transpiled circuits submitted to
ibm_kingston, using that device's live calibration (AerSimulator.from_backend; gate,
readout and thermal-relaxation noise; trajectory method; 4096 shots; no mitigation).
Run close to the job's execution time; the calibration timestamp is recorded.

Usage (from repo root, main .venv): python hardware/e5_ibm_noisy_sim.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from qiskit import qpy
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hardware" / "e5_circuits"


def main():
    job = json.loads((OUT / "ibm_job.json").read_text(encoding="utf-8"))
    tqs = qpy.load(open(OUT / "ibm_transpiled.qpy", "rb"))
    backend = QiskitRuntimeService(instance="open-instance").backend(job["device"])
    sim = AerSimulator.from_backend(backend)
    res = dict(device=job["device"], simulated_utc=datetime.now(timezone.utc).isoformat(),
               calibration_last_update=str(backend.properties().last_update_date), counts={})
    for k, tq in enumerate(tqs):
        c = sim.run(tq, shots=job["shots"], seed_simulator=1000 + k, method="statevector").result().get_counts()
        res["counts"][job["circuits"][k]["name"]] = c
        print(job["circuits"][k]["name"], "done", flush=True)
    (OUT / "ibm_noisy_sim_counts.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
