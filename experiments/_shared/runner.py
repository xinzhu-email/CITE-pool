"""Keep process setup, input checks and evaluation out of the training examples."""
import argparse
from dataclasses import asdict
from importlib.util import find_spec
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys

from . import ROOT, DATA, CASES


def inputs(case):
    base = DATA / case
    if case.startswith("section1/"):
        yield base.with_suffix(".h5ad")
        return
    yield base / "rna.h5ad"
    yield base / "protein.h5ad"
    yield base / "taxonomy/tables/cell_taxonomy_assignments.csv"
    yield base / "taxonomy/tables/taxonomy_edges.csv"
    if case.startswith("section2/"):
        yield base / "evaluation.h5ad"
    if case == "section4":
        yield base / "query_annotations.csv.gz"
        yield base / "evaluation/spatial_maps.npz"


def fit(train, case, directory):
    from citepool import __version__
    config = train(*case.split("/")[1:], output=directory)
    settings = {"case": case, "version": __version__, "config": asdict(config)}
    (directory / "run_settings.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")


def execute(module, *args):
    subprocess.run([sys.executable, "-B", "-m", "_shared." + module, *map(str, args)],
                   cwd=ROOT / "experiments", check=True)


def reproduce(sections):
    """Run each dataset in a fresh process, then score the saved predictions."""
    available = [c for c in CASES if c.split("/")[0] in sections]
    p = argparse.ArgumentParser(description=__doc__)
    if len(available) > 1:
        names = {c.split("/", 1)[1] if len(sections) == 1 else c: c for c in available}
        p.add_argument("--case", choices=names, help="Run only this dataset")
    p.add_argument("--check", action="store_true", help="Check inputs and dependencies without training")
    p.add_argument("--run-root", type=Path, default=ROOT / "runs")
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    args = p.parse_args()
    selected = [names[args.case]] if getattr(args, "case", None) else available
    runs = args.run_root.expanduser().resolve()
    outputs = args.output_root.expanduser().resolve()

    missing = [f for case in selected for f in inputs(case) if not f.is_file()]
    if missing:
        p.error(f"Missing {missing[0]} ({len(missing)} missing files). "
                "Use the full data archive or run the GitHub example with "
                "python experiments/section1/run.py --case intersection/expr1")
    dependencies = ["anndata", "scanpy", "scvi", "torch", "numpy", "scipy", "pandas", "matplotlib", "skmisc"]
    if any(c.startswith("section1/") for c in selected):
        dependencies += ["diptest", "igraph", "leidenalg", "scib_metrics"]
    missing_modules = [name for name in dependencies if find_spec(name) is None]
    if missing_modules:
        p.error(f"Missing modules: {', '.join(missing_modules)}. "
                f"Install the environment with {sys.executable} -m pip install -r {ROOT / 'requirements.txt'}")
    if args.check:
        for case in selected:
            print("Inputs found:", case)
        return

    if runs == outputs or runs in outputs.parents or outputs in runs.parents:
        p.error("Choose separate, non-overlapping training and output folders.")
    for case in selected:
        for path in (runs / case, outputs / case):
            if path.exists():
                p.error(f"{path} exists. Choose new --run-root and --output-root paths.")

    os.environ.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                      OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4",
                      MKL_NUM_THREADS="4", NUMBA_NUM_THREADS="4")
    context = multiprocessing.get_context("spawn")
    for case in selected:
        section = case.split("/")[0]
        print("Training", case, flush=True)
        job = context.Process(target=fit, args=(sections[section], case, runs / case))
        job.start()
        job.join()
        if job.exitcode != 0:
            raise SystemExit(f"Training failed for {case} (exit code {job.exitcode}).")
        execute("score", case, "--run-root", runs, "--output-root", outputs)

    if selected == available:
        from . import identity_plots, overview
        section = next(iter(sections)) if len(sections) == 1 else None
        tables = overview.summaries(outputs, section)
        identity_plots.render(outputs, list(sections))
        if not section:
            overview.render(outputs, tables)
    print("Results:", outputs if len(sections) > 1 else outputs / next(iter(sections)))
