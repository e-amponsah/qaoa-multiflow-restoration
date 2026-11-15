"""
E5 / AQT IBEX Q1 via Open Quantum: submit 4 circuits x 500 shots (Public plan, standard
queue; 8 credits per circuit at the time of the runs).

Circuits: the smallest and the largest E5 instance at p=1 and p=2 (the median instance
has too little signal at 500 shots). Each circuit is transpiled for an all-to-all device
to {rz, rx, ry, cx} (optimization_level=3, seed 11; one cx = one native XX gate) and
uploaded as OpenQASM 3. For each circuit the script prepares the job, then REFUSES to
submit unless the quote has exactly the configured plan, priority and price, and unless the
running total stays within the configured budget (PLAN, PRIORITY, PRICE_EACH, BUDGET
below). Job IDs are saved immediately.

Usage (from repo root, .venv-oq, credentials in the environment):
    python hardware/e5_aqt_submit.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENQUANTUM_HIDE_CITATION_NOTICE", "1")

from qiskit import qpy, transpile                                          # noqa: E402
from openquantum_sdk.auth import ClientCredentials, ClientCredentialsAuth  # noqa: E402
from openquantum_sdk.clients import ManagementClient, SchedulerClient      # noqa: E402
from openquantum_sdk.models import JobCreate, JobPreparationCreate         # noqa: E402
from openquantum_sdk_qiskit._qasm import export_circuit_to_qasm             # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hardware" / "e5_circuits"
BACKEND, SUBCATEGORY, SHOTS = "aqt:ibex-q1", "opt:qaoa", 500
CIRCUITS = ["polska_0.7_srlg_1_p1", "polska_0.7_srlg_1_p2", "polska_0.9_srlg_0_p1", "polska_0.9_srlg_0_p2"]
PLAN, PRIORITY, PRICE_EACH, BUDGET = "Public Plan", "Standard Queue", 8, 32
BASIS = ["rz", "rx", "ry", "cx"]


def main():
    creds = ClientCredentials(client_id=os.environ["OPENQUANTUM_CLIENT_ID"],
                              client_secret=os.environ["OPENQUANTUM_CLIENT_SECRET"])
    auth = ClientCredentialsAuth(creds=creds)
    mgmt, sched = ManagementClient(auth=auth), SchedulerClient(auth=auth)
    org = mgmt.list_user_organizations().organizations[0]
    bal = mgmt.get_credit_balance(org.id)
    print("balance before:", bal)
    if bal.spark_credits + bal.full_credits < BUDGET:
        raise SystemExit("not enough credits for the configured budget")

    rec_path = OUT / "aqt_jobs.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else dict(
        backend=BACKEND, shots=SHOTS, plan=PLAN, priority=PRIORITY, basis=BASIS, jobs=[])
    done = {j["name"] for j in rec["jobs"]}
    spent = sum(j["credits"] for j in rec["jobs"])
    qcs = {qc.name: qc for qc in qpy.load(open(OUT / "circuits.qpy", "rb"))}

    for name in CIRCUITS:
        if name in done:
            print(f"{name}: already submitted, skipping")
            continue
        tq = transpile(qcs[name], basis_gates=BASIS, optimization_level=3, seed_transpiler=11)
        ops = {k: int(v) for k, v in tq.count_ops().items()}
        upload_id = sched.upload_job_input(file_content=export_circuit_to_qasm(tq, "qasm3"))
        prep = sched.prepare_job(JobPreparationCreate(
            organization_id=org.id, backend_class_id=BACKEND, name=f"E5 {name}",
            upload_endpoint_id=upload_id, job_subcategory_id=SUBCATEGORY, shots=SHOTS,
            configuration_data={"shots": SHOTS}, submitted_with="sdk", input_format="qasm"))
        res = sched.wait_for_preparation(prep.id, timeout=300, interval=3)
        plan = next((p for p in res.quote if p.name == PLAN), None)
        prio = next((q for q in plan.queue_priorities if q.name == PRIORITY), None) if plan else None
        if plan is None or prio is None:
            raise SystemExit(f"{name}: configured plan/priority not offered; quote = {res.quote}")
        price = plan.price + prio.price_increase
        if price != PRICE_EACH or spent + price > BUDGET:
            raise SystemExit(f"{name}: quote {price} credits (spent {spent}) violates the configured "
                             f"{PRICE_EACH} each / {BUDGET} total. Nothing submitted for this circuit.")
        job = sched.create_job(JobCreate(job_preparation_id=prep.id, execution_plan_id=plan.execution_plan_id,
                                         queue_priority_id=prio.queue_priority_id))
        spent += price
        rec["jobs"].append(dict(name=name, job_id=job.id, preparation_id=prep.id, credits=price,
                                ops=ops, cx=ops.get("cx", 0),
                                submitted_utc=datetime.now(timezone.utc).isoformat()))
        rec_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"{name}: submitted job {job.id} ({price} credits, cx={ops.get('cx', 0)}); total spent {spent}")
    print("balance after:", mgmt.get_credit_balance(org.id))


if __name__ == "__main__":
    main()
