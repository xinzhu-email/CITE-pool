"""Redraw the 11 default results on CPU, leaving the source files intact."""
from argparse import ArgumentParser
from pathlib import Path

from _shared import ROOT, identity_plots, overview


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "plots")
    args = parser.parse_args()
    source, out = args.root.resolve(), args.out.resolve()
    if not (source / "section4/spatial.csv").is_file():
        parser.error("Use the full archive or point --root at a complete run.")
    if out == source or source in out.parents:
        parser.error("Select an output folder outside the source results.")
    tables = overview.summaries(source, destination=out)
    overview.render(source, tables, destination=out)
    identity_plots.render(source, destination=out)
    print("Plots and metrics:", out)
