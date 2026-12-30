"""Staged, batch-aware linear RNA identity classifiers."""

from ._features import select, transform
from ._model import StagedIdentity
from ._fit import fit_root, local_fit

__all__ = ["StagedIdentity", "fit_root", "local_fit", "select", "transform"]
