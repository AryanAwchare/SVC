"""Seed-VC engine isolation package."""
from .setup_seed_vc import get_seed_vc_environment, setup_seed_vc

__all__ = ["get_seed_vc_environment", "setup_seed_vc", "execute_seed_vc"]


def __getattr__(name: str):
    if name == "execute_seed_vc":
        from .runner import execute_seed_vc
        return execute_seed_vc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

