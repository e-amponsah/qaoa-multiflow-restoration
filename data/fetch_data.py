"""Download the five SNDlib topologies (TopoHub JSON) used in the paper and verify their SHA-256 checksums.

The files are fetched from a pinned TopoHub commit, so they are byte-identical to the ones used for the
paper's results. Usage (from the repository root): python data/fetch_data.py
"""
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

COMMIT = "7a6cc7f6bdddad87ea3e63c4d73dcb3ca14f98cb"
URL = "https://raw.githubusercontent.com/piotrjurkiewicz/topohub/{commit}/data/sndlib/{name}.json"
DIR = Path(__file__).resolve().parent / "sndlib_topohub"


def download(url: str, attempts: int = 5) -> bytes:
    """Fetch url, retrying transient network errors with exponential backoff."""
    for k in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if k == attempts - 1:
                raise
            wait = 2 ** k
            print(f"  {e}; retrying in {wait} s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def main() -> int:
    expected = {}
    for line in (DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        expected[name] = digest
    ok = True
    for fname, digest in expected.items():
        path = DIR / fname
        if not path.exists():
            url = URL.format(commit=COMMIT, name=fname[:-5])
            print(f"downloading {url}")
            path.write_bytes(download(url))
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        status = "ok" if got == digest else "CHECKSUM MISMATCH"
        ok &= got == digest
        print(f"{fname}: {status}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
