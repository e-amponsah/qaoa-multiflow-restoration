"""
E5 / IBM: submit the 6 E5 circuits to ibm_kingston.

One SamplerV2 job (job mode, Open plan), 4096 shots per circuit, no error mitigation:
dynamical decoupling and twirling are explicitly disabled, so the run is comparable with
the E4 noise model. Circuits are transpiled locally (optimization_level=3, seed 11) to
the live target; the transpiled 2q-gate count, ESP from the live calibration and the
physical layout are recorded. The job ID is written to disk immediately after submission.

Usage (from repo root, main .venv): python hardware/e5_ibm_submit.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from qiskit import qpy, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from restore.circuits import estimated_success_probability   # noqa: E402

DEVICE, SHOTS = "ibm_kingston", 4096
OUT = ROOT / "hardware" / "e5_circuits"


def main():
    rec_path = OUT / "ibm_job.json"
    if rec_path.exists():
        sys.exit(f"{rec_path} exists: a job was already submitted. Not submitting again.")
    qcs = qpy.load(open(OUT / "circuits.qpy", "rb"))
    svc = QiskitRuntimeService(instance="open-instance")
    backend = svc.backend(DEVICE)
    tqs, info = [], []
    for qc in qcs:
        tq = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=11)
        tqs.append(tq)
        info.append(dict(name=qc.name,
                         twoq=int(sum(v for k, v in tq.count_ops().items() if k in ("cz", "cx", "ecr"))),
                         esp=estimated_success_probability(tq, backend), depth=tq.depth(),
                         layout=list(tq.layout.final_index_layout())))
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = SHOTS
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    job = sampler.run(tqs)
    rec = dict(job_id=job.job_id(), device=DEVICE, shots=SHOTS,
               submitted_utc=datetime.now(timezone.utc).isoformat(),
               calibration_last_update=str(backend.properties().last_update_date)
               if backend.properties() else None,
               options=dict(dynamical_decoupling=False, twirling=False, mitigation="none"),
               circuits=info)
    rec_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    with open(OUT / "ibm_transpiled.qpy", "wb") as fh:
        qpy.dump(tqs, fh)
    print(f"submitted job {job.job_id()} to {DEVICE}")
    for c in info:
        print(f"  {c['name']}: 2q={c['twoq']}, ESP={c['esp']:.3f}")


if __name__ == "__main__":
    main()
