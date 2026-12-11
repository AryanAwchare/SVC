"""YingMusic-SVC engine isolation package."""
from .setup_yingmusic import get_yingmusic_environment, setup_yingmusic

__all__ = ["get_yingmusic_environment", "setup_yingmusic", "execute_yingmusic"]


def __getattr__(name: str):
    if name == "execute_yingmusic":
        from .runner import execute_yingmusic
        return execute_yingmusic
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

