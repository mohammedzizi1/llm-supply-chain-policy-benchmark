"""Check the release without overwriting the original logs or tables."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from analysis import guided_audit, operations, paired_diagnostics
from examples.compare import verify

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"


def check_snapshot():
    """Verify each uncompressed file before invoking any historical scripts."""
    digest, name = (ROOT / "archive/SHA256SUMS.txt").read_text().split()
    path = ROOT / "archive" / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Original ZIP checksum mismatch")
    with ZipFile(path) as archive:
        for item in archive.namelist():
            if (EXPERIMENTS / item).read_bytes() != archive.read(item):
                raise ValueError(f"Mismatch in experiments/{item}")
        print(f"Verified {len(archive.namelist())} files against {name}.", flush=True)


def check_results(base):
    verify(base / "study/generation/selection_costs.json")
    for path, result in [
        ("results.json", paired_diagnostics.run(base)),
        ("guided.json", guided_audit.audit(base)),
        ("operations.json", operations.run()),
    ]:
        saved = json.loads((ROOT / "analysis" / path).read_text())
        if json.loads(json.dumps(result)) != saved:
            raise ValueError(f"Could not reproduce analysis/{path}")
        print(f"Reproduced analysis/{path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="also rerun the historical simulations in a temporary copy")
    args = parser.parse_args()
    check_snapshot()
    if args.full:
        if not __debug__:
            raise ValueError("Full verification needs Python assertions enabled")
        with TemporaryDirectory() as tmp:
            base = shutil.copytree(EXPERIMENTS, Path(tmp) / "study-copy")
            subprocess.run([sys.executable, "-B", "reproduce.py"], check=True, cwd=base)
            check_results(base)
    else:
        check_results(EXPERIMENTS)


if __name__ == "__main__":
    main()
