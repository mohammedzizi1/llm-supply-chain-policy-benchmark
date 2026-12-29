"""Re-run the numerical analysis of existing model results without new inference."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent

def run(directory, script, *args):
    subprocess.run([sys.executable, "-B", script, *args],
                   cwd=root / directory, check=True)

if __name__ == "__main__":
    run("guided", "analyze.py")
    run("guided", "diagnostics.py")
    for script, args in [
        ("prepare.py", []), ("ingest.py", ["primary_output.txt"]),
        ("review_prep.py", []), ("codereview.py", []), ("labels.py", []),
        ("sensitivity.py", []), ("uncertainty.py", [])
    ]:
        run("study/generation", script, *args)
    run("study/transfer", "replay.py", "--source", "../../guided")
    run("study/transfer", "groups.py")
    run("study/transfer/confirmation", "confirmation.py")
    run("study", "report.py")
    run("study", "validate.py")
    print("All numerical checks passed.")
