## @file policy_env.py
# @brief 为 SO-101 的示范采集与闭环策略评测提供共同的仿真接口。

"""SO-101 的示范采集和策略闭环共用的仿真接口。"""

from itertools import islice

import mujoco
import numpy as np

if __package__:
    from .run_pick_place import (
        JOINTS, SPAWN_JITTER, PlacementScore, expert_commands, make_simulation, reset_episode,
    )
else:
    from run_pick_place import (
        JOINTS, SPAWN_JITTER, PlacementScore, expert_commands, make_simulation, reset_episode,
    )

## @brief 相机采样和关节目标更新频率，单位为 Hz。
FPS = 25
## @brief 策略相机方形 RGB 图像的边长，单位为像素。
IMAGE_SIZE = 128
## @brief 从 LeRobot 图像字段名到 MuJoCo 相机名的映射。
CAMERAS = {"observation.images.camera1": "overview", "observation.images.camera2": "wrist_cam"}
## @brief 采集示范与策略推理共用的任务指令。
TASK = "Pick up the orange cube and put it on the green tray."
## @brief 示范和闭环评测的单回合时长，单位为秒。
EPISODE_SECONDS = 6.4


## @brief 管理 SO-101 回合、双相机观测、关节控制和物理评分。
class PolicyEnv:
    ## @brief 加载模型并创建执行器索引、控制周期及离屏渲染器。
    # @param self 要初始化的策略环境。
    def __init__(self):
        self.model, self.data = make_simulation()
        # 按 JOINTS 的顺序分别找到控制命令在 ctrl 中的索引和关节位置在 qpos 中的索引。
        self.motors = [self.model.actuator(name).id for name in JOINTS]
        self.positions = [int(self.model.joint(name).qposadr[0]) for name in JOINTS]
        self.limits = self.model.actuator_ctrlrange[self.motors].T
        # 当前场景每个物理步为 2 ms，因此一个 40 ms 控制周期包含 20 个物理步。
        self.substeps = round(1 / FPS / self.model.opt.timestep)
        self.horizon = round(EPISODE_SECONDS * FPS)
        self.renderer = mujoco.Renderer(self.model, width=IMAGE_SIZE, height=IMAGE_SIZE)

    ## @brief 进入环境的上下文管理作用域。
    # @param self 当前策略环境。
    # @return 当前策略环境。
    def __enter__(self):
        return self

    ## @brief 离开上下文管理作用域时释放相机渲染资源。
    # @param self 当前策略环境。
    # @param _ 上下文管理器传入的异常类型、异常对象及回溯。
    def __exit__(self, *_):
        self.close()

    def close(self):
        self.renderer.close()

    ## @brief 重置方块位置、固定机械臂开场并初始化本回合的评分。
    # @param self 当前策略环境。
    # @param offset 默认方块位置的 XY 偏移，单位为米。
    def reset(self, offset):
        self.offset = offset
        self.start = reset_episode(self.model, self.data, offset, fixed_home=True)
        self.score = PlacementScore(self.model, self.data)

    ## @brief 刷新渲染位姿并采集当前控制周期的策略输入。
    # @param self 已重置的策略环境。
    # @return 包含 float32 关节位置、任务文本及两路 RGB 图像的字典。
    def observe(self):
        # mj_step 积分后，刷新用于渲染的相机和刚体位姿。
        #根据当前 data.qpos计算所有 body、site、geom 的世界位姿并写入
        mujoco.mj_kinematics(self.model, self.data)
        #根据刚算好的运动学结果，更新相机和光照的世界位姿
        mujoco.mj_camlight(self.model, self.data)
        observation = {
            # 读回物理步进后的六个实际关节位置，作为策略下一轮的状态输入。
            "observation.state": self.data.qpos[self.positions].astype(np.float32),
            "task": TASK,
        }
        for key, camera in CAMERAS.items():
            self.renderer.update_scene(self.data, camera=camera)
            observation[key] = self.renderer.render()
        return observation

    ## @brief 将逐物理步的专家轨迹按控制周期中点下采样。
    # @param self 已重置的策略环境。
    # @return 逐控制周期产出按 JOINTS 排序的 float32 关节目标。
    def expert_actions(self):
        commands = expert_commands(self.model, self.data, self.start, fixed_home=True)
        # 用每个控制周期中点的关节目标，作为整个周期的保持值。
        for _, _, _, command in islice(commands, self.substeps // 2, None, self.substeps):
            yield command.astype(np.float32)

    ## @brief 裁剪策略动作到执行器范围，保持一个控制周期并更新评分。
    # @param self 已重置的策略环境。
    # @param action 按 JOINTS 顺序排列的六个位置目标，单位为弧度。
    # @exception ValueError 动作数组形状错误或含有非有限值。
    def step(self, action):
        if action.shape != (len(JOINTS),) or not np.isfinite(action).all():
            raise ValueError(f"策略必须输出 {len(JOINTS)} 个有限关节目标，收到 {action}")
        # 把限幅后的关节目标写入执行器命令 ctrl，在整个控制周期内保持该目标。
        self.data.ctrl[self.motors] = action.clip(*self.limits)
        for _ in range(self.substeps):
            # MuJoCo 根据执行器和接触力推进仿真，并更新实际关节位置 qpos。
            mujoco.mj_step(self.model, self.data)
            # 逐物理步累计接触、抬升与连续稳定放置的评分。
            self.score.update(self.data)

    ## @brief 读取当前回合的抓取和放置结果。
    # @param self 已重置的策略环境。
    # @return 开场偏移、最高抬升、最终偏差、连续稳定时间与成功标记。
    def result(self):
        return self.score.result(self.offset)


## @brief 为各回合均匀采样方块的 XY 开场偏移。
# @param episodes 需要采样的回合数。
# @param seed 用于复现偏移的随机种子。
# @return 形状为 (episodes, 2) 的偏移数组，单位为米。
def sample_offsets(episodes, seed):
    return np.random.default_rng(seed).uniform(-SPAWN_JITTER, SPAWN_JITTER, size=(episodes, 2))
