"""Gymnasium adapter for the repository's MuJoCo pick-and-place scene."""

import logging
from contextvars import ContextVar
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from lerobot.envs.configs import EnvConfig

from simulations.so101.policy_env import CAMERAS, FPS, IMAGE_SIZE, JOINTS, SPAWN_JITTER, TASK, PolicyEnv

GYM_ID = "lerobot_env_so101/PickPlace-v0"
logger = logging.getLogger(__name__)

# The scripted teleoperator shares the scene of the single local recording robot.
# Evaluation and replay never bind this context.
expert_scene: ContextVar["SO101PickPlace | None"] = ContextVar("so101_expert_scene", default=None)


@EnvConfig.register_subclass("so101_pick_place")
@dataclass
class SO101EnvConfig(EnvConfig):
    task: str = "pick_place"
    fps: int = FPS
    seed: int | None = None
    nominal_start: bool = False
    expert: bool = False

    def sim_settings(self) -> dict:
        if self.fps != FPS:
            raise ValueError(f"SO-101 uses a fixed control rate of {FPS} Hz")
        if self.expert and self.server is not None:
            raise ValueError("The SO-101 scripted expert requires a local simulator")
        return {
            "type": "gym",
            "task": self.task,
            "fps": self.fps,
            "control_mode": "position",
            "semantics": "so101-pick-place-position-radians-v1",
            "state_names": tuple(JOINTS),
            "action_names": tuple(JOINTS),
            "robot_type": "so101_sim",
            "kwargs": {
                "gym_id": GYM_ID,
                "disable_env_checker": self.disable_env_checker,
                "gym_kwargs": {
                    "seed": self.seed,
                    "nominal_start": self.nominal_start,
                    "expert": self.expert,
                },
            },
        }


class SO101PickPlace(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": FPS}
    task_description = TASK

    def __init__(self, seed=None, nominal_start=False, expert=False, render_mode="rgb_array"):
        self.render_mode = render_mode
        self._scene = PolicyEnv()
        self._max_episode_steps = self._scene.horizon
        self._seed = seed
        self._nominal_start = nominal_start
        self._expert = expert
        self._offset = None
        self._steps = 0
        self._commands = None
        self._camera_keys = {key.rsplit(".", 1)[-1]: key for key in CAMERAS}
        self.observation_space = spaces.Dict({
            "agent_pos": spaces.Box(-np.inf, np.inf, (len(JOINTS),), np.float32),
            "pixels": spaces.Dict({
                name: spaces.Box(0, 255, (IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
                for name in self._camera_keys
            }),
        })
        low, high = self._scene.limits.astype(np.float32)
        self.action_space = spaces.Box(low, high)

    def reset(self, *, seed=None, options=None):
        if self._offset is None and seed is None:
            seed = self._seed
        super().reset(seed=seed)
        # SimRobot resets on connect and again before recording the first episode.
        if self._offset is None or seed is not None or self._steps:
            self._offset = (
                np.zeros(2) if self._nominal_start
                else self.np_random.uniform(-SPAWN_JITTER, SPAWN_JITTER, size=2)
            )
        self._scene.reset(self._offset)
        self._steps = 0
        self._commands = None
        if self._expert:
            active = expert_scene.get()
            if active is not None and active is not self:
                raise RuntimeError("The SO-101 expert drives one local recording robot at a time")
            expert_scene.set(self)
        return self._observe(), {}

    def _observe(self):
        observation = self._scene.observe()
        self._pixels = {name: observation[key] for name, key in self._camera_keys.items()}
        return {"agent_pos": observation["observation.state"], "pixels": self._pixels}

    def step(self, action):
        self._scene.step(action)
        self._steps += 1
        done = self._steps >= self._max_episode_steps
        success = False
        info = {}
        if done:
            result = self._scene.result()
            success = result["success"]
            info = {
                "is_success": success,
                "metrics": {
                    "offset_x_mm": result["offset_mm"][0],
                    "offset_y_mm": result["offset_mm"][1],
                    "grasped": float(result["grasped"]),
                    "lift_cm": result["lift_cm"],
                    "final_xy_cm": result["final_xy_cm"],
                    "stable_seconds": result["stable_seconds"],
                },
            }
            if self._expert:
                logger.info("SO-101 expert episode: %s", result)
        return self._observe(), float(success), success, done and not success, info

    def expert_action(self):
        if self._steps >= self._max_episode_steps:
            return dict(zip(JOINTS, map(float, self._scene.data.ctrl[self._scene.motors]), strict=True))
        if self._commands is None:
            self._commands = self._scene.expert_actions()
        command = next(self._commands)
        return dict(zip(JOINTS, map(float, command), strict=True))

    def render(self):
        if self.render_mode == "rgb_array":
            return next(iter(self._pixels.values())).copy()

    def close(self):
        if expert_scene.get() is self:
            expert_scene.set(None)
        self._scene.close()
