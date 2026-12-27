"""Locations shared by the full archive and the GitHub example."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SOURCE = ROOT / "src" if (ROOT / "src/citepool").is_dir() else ROOT / "citepool_baseline/src"
sys.path.insert(0, str(SOURCE))

CASES = (
    *(f"section1/{panel}/expr{i}" for panel in ("intersection", "full_panel") for i in range(1, 4)),
    "section2/healthy", "section2/patient", "section2/s2p2",
    "section3", "section4",
)

from .runner import reproduce
