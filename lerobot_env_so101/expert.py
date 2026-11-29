"""LeRobot teleoperator that supplies the scene's scripted IK targets."""

from dataclasses import dataclass

from lerobot.teleoperators import Teleoperator, TeleoperatorConfig
from lerobot.utils.decorators import check_if_not_connected

from simulations.so101.policy_env import JOINTS

from .environment import expert_scene


@TeleoperatorConfig.register_subclass("so101_ik")
@dataclass
class SO101ExpertConfig(TeleoperatorConfig):
    pass


class SO101Expert(Teleoperator):
    config_class = SO101ExpertConfig
    name = "so101_ik"

    def __init__(self, config):
        super().__init__(config)
        self._connected = False

    @property
    def action_features(self):
        return dict.fromkeys(JOINTS, float)

    @property
    def feedback_features(self):
        return {}

    @property
    def is_connected(self):
        return self._connected

    @property
    def is_calibrated(self):
        return True

    def connect(self, calibrate=True):
        self._connected = True

    def disconnect(self):
        self._connected = False

    def calibrate(self):
        pass

    def configure(self):
        pass

    def send_feedback(self, feedback):
        pass

    @check_if_not_connected
    def get_action(self):
        scene = expert_scene.get()
        if scene is None:
            raise RuntimeError("so101_ik requires --robot.env.type=so101_pick_place --robot.env.expert=true")
        return scene.expert_action()
