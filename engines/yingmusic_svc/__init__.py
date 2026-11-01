"""YingMusic-SVC engine isolation package."""
from .setup_yingmusic import get_yingmusic_environment, setup_yingmusic
from .runner import execute_yingmusic

__all__ = ["get_yingmusic_environment", "setup_yingmusic", "execute_yingmusic"]

