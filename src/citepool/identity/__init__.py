"""Discover protein identities, with partial supervision for ambiguous cells."""

from ..config import ProteinIdentityConfig


def infer_identity(config: ProteinIdentityConfig) -> dict:
    """Align protein configurations and construct taxonomy and resolution tables."""
    from ._engine.api import run_cytofuse

    return run_cytofuse(config)
