"""
E5 / AQT: download the outputs of the completed IBEX Q1 jobs (read-only; spends nothing).
Raw outputs are saved unchanged to hardware/e5_circuits/aqt_raw/<name>.json; counts are
extracted by hardware/e5_aqt_counts.py once the output format has been inspected.

Usage (from repo root, .venv-oq, credentials in the environment):
    python hardware/e5_aqt_fetch.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENQUANTUM_HIDE_CITATION_NOTICE", "1")

from openquantum_sdk.auth import ClientCredentials, ClientCredentialsAuth  # noqa: E402
from openquantum_sdk.clients import SchedulerClient                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hardware" / "e5_circuits"


def main():
    s = SchedulerClient(auth=ClientCredentialsAuth(creds=ClientCredentials(
        client_id=os.environ["OPENQUANTUM_CLIENT_ID"], client_secret=os.environ["OPENQUANTUM_CLIENT_SECRET"])))
    raw = OUT / "aqt_raw"
    raw.mkdir(exist_ok=True)
    for j in json.loads((OUT / "aqt_jobs.json").read_text(encoding="utf-8"))["jobs"]:
        job = s.get_job(j["job_id"])
        out = s.download_job_output(job)
        (raw / f"{j['name']}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        meta = {k: str(getattr(job, k)) for k in ("status", "created_at", "updated_at", "submitted_at",
                                                  "started_at", "completed_at") if hasattr(job, k)}
        (raw / f"{j['name']}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(j["name"], job.status, type(out).__name__)


if __name__ == "__main__":
    main()
