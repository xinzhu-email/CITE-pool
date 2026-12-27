"""Create one case's output tables and compact prediction file."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from . import ROOT, CASES
from .export import export


def score(case, run_root, output_root):
    export(case, run_root, output_root)
    args = [sys.executable, "-B", "-m"]
    if case.startswith("section1/"):
        args += ["_shared.scib_score", "--case", case]
        filename = "scib.csv"
    elif case == "section4":
        args.append("_shared.spatial_score")
        filename = "spatial.csv"
    else:
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
               NUMBA_NUM_THREADS="8", OMP_NUM_THREADS="8", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    subprocess.run([*args, "--run-root", str(run_root), "--output",
                    str(output_root / case / filename)], env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    score(args.case, args.run_root, args.output_root)
