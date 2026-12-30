"""CITEpool for CITE-seq and RNA-only transfer."""

__version__ = "4.0.0"

from .api import fit, fit_identity
from ._io import CITEpoolRun, IdentityRun
from .representation import embed
from .transfer import transfer

__all__ = ["CITEpoolRun", "IdentityRun", "fit", "fit_identity", "embed", "transfer"]
