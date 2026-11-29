"""Register the local SO-101 scene with Gymnasium and the LeRobot CLIs."""

from gymnasium import register

from .environment import GYM_ID, SO101EnvConfig
from .expert import SO101ExpertConfig

__all__ = ["SO101EnvConfig", "SO101ExpertConfig"]

register(
    id=GYM_ID,
    entry_point="lerobot_env_so101.environment:SO101PickPlace",
)
