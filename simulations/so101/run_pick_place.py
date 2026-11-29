## @file run_pick_place.py
# @brief 运行和评估 SO-101 桌面抓放的逆运动学基线。

"""运行 SO-101 桌面抓放，输出每回合的物理判定。"""

import argparse
import json
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np


SCENE = Path(__file__).with_name("scene.xml")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
OPEN = 0.36
CLOSED = 0.0
## @brief 放置条件连续满足的最短时长，单位为秒。
REQUIRED_HOLD = 0.25
## @brief 双指抓取所需的最小抬升高度，单位为米。
MIN_LIFT = 0.04
## @brief 方块相对托盘中心允许的水平误差，单位为米。
MAX_PLACE_ERROR = 0.025
## @brief 稳定放置允许的方块线速度上限，单位为米每秒。
MAX_PLACE_SPEED = 0.02
## @brief 方块开场在 X 和 Y 方向上的最大随机偏移，单位为米。
SPAWN_JITTER = 0.012
VIDEO_FPS = 25
# gripperframe 的 X 轴沿指尖方向，Z 轴沿开合方向。
TOOL_ROTATION = np.array(((0, -1, 0), (0, 0, 1), (-1, 0, 0)))


## @brief 使用带阻尼的雅可比最小二乘方法求解五个臂关节的目标角。
class ArmIK:
    ## @brief 分配独立的运动学状态、关节索引和雅可比缓冲区。
    # @param self 要初始化的求解器。
    # @param model 含 SO-101 臂关节与 gripperframe 参考点的 MuJoCo 模型。
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        joints = [model.joint(name) for name in ARM_JOINTS]
        self.qpos = [int(joint.qposadr[0]) for joint in joints]
        self.dofs = [int(joint.dofadr[0]) for joint in joints]
        self.ranges = model.jnt_range[[joint.id for joint in joints]]
        self.site = self.data.site("gripperframe")
        self.jac_position = np.zeros((3, model.nv))
        self.jac_rotation = np.zeros_like(self.jac_position)
        self.damping = 1e-5 * np.eye(len(joints))

    ## @brief 求解指定夹持中心和固定工具姿态对应的关节角。
    # @param self 当前逆运动学求解器。
    # @param target 夹持中心的三维世界坐标，单位为米。
    # @param seed 按 ARM_JOINTS 排列的初始关节角，单位为弧度。
    # @return 满足误差阈值的五个臂关节角，单位为弧度。
    # @exception ValueError 在迭代上限内未达到位置和姿态误差阈值。
    def solve(self, target, seed):
        q = seed.copy()
        for _ in range(90):
            self.data.qpos[self.qpos] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            rotation = self.site.xmat.reshape(3, 3)
            # 有效夹持中心比模型的参考点更靠近固定指 7 mm。
            center = self.site.xpos - 0.007 * rotation[:, 2]
            position_error = target - center
            rotation_error = 0.5 * np.cross(rotation.T, TOOL_ROTATION.T).sum(axis=0)
            if np.linalg.norm(position_error) < 0.0004 and np.linalg.norm(rotation_error) < 0.003:
                return q
            mujoco.mj_jac(
                self.model, self.data, self.jac_position, self.jac_rotation,
                center, self.model.site_bodyid[self.site.id],
            )
            jac = np.vstack((self.jac_position[:, self.dofs], 0.12 * self.jac_rotation[:, self.dofs]))
            error = np.concatenate((position_error, 0.12 * rotation_error))
            delta = np.linalg.solve(jac.T @ jac + self.damping, jac.T @ error)
            q = np.clip(q + np.clip(delta, -0.15, 0.15), *self.ranges.T)
        raise ValueError(
            f"末端无法到达 {target.round(4).tolist()} m，"
            f"位置误差 {np.linalg.norm(position_error):.4f} m，"
            f"姿态误差 {np.linalg.norm(rotation_error):.4f} rad"
        )


## @brief 查找当前与指定方块几何体接触的其他几何体。
# @param data 包含当前接触列表的 MuJoCo 状态。
# @param cube_geom 方块几何体 ID。
# @return 与方块接触的几何体 ID 集合。
def cube_contacts(data, cube_geom):
    touched = set()
    for contact in data.contact:
        if contact.geom1 == cube_geom:
            touched.add(contact.geom2)
        elif contact.geom2 == cube_geom:
            touched.add(contact.geom1)
    return touched


## @brief 加载 SO-101 场景并设置夹爪执行器的力限。
# @return 场景模型和新建的配套仿真状态。
def make_simulation():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.actuator("gripper").forcerange[:] = (-0.45, 0.45)
    return model, mujoco.MjData(model)


## @brief 策略与执行器共用的关节顺序，夹爪位于最后一项。
JOINTS = (*ARM_JOINTS, "gripper")
IK_SEED = np.array((0.48, 0.35, -0.3, 1.5, 2.1))
CLEARANCE = 0.073


## @brief 重置场景，移动方块并将张开的夹爪放到起始位置。
# @param model 已加载的 MuJoCo 模型。
# @param data 原地更新的 MuJoCo 状态。
# @param start_offset 默认方块位置的 XY 偏移，单位为米。
# @param fixed_home 是否让夹爪始终从默认方块位置上方出发。
# @return 开场时五个臂关节的角度，单位为弧度。
def reset_episode(model, data, start_offset, *, fixed_home=False):
    mujoco.mj_resetData(model, data)
    data.joint("cube_free").qpos[:2] += start_offset
    mujoco.mj_forward(model, data)
    home_xy = data.body("cube").xpos[:2]
    if fixed_home:
        home_xy = model.body("cube").pos[:2]
    start = ArmIK(model).solve(np.r_[home_xy, CLEARANCE], IK_SEED)
    for name, position in zip(JOINTS, (*start, OPEN), strict=True):
        data.joint(name).qpos[0] = position
        data.actuator(name).ctrl[0] = position
    mujoco.mj_forward(model, data)
    return start


## @brief 按抓取、搬运和放置阶段生成平滑的逐步关节目标。
# @param model 已加载的 MuJoCo 模型。
# @param data 重置后包含方块和托盘位姿的 MuJoCo 状态。
# @param start 起始臂关节角，单位为弧度。
# @param fixed_home 是否从默认方块位置上方开始插值。
# @return 逐物理步产出阶段名、阶段内从 1 开始的步号、阶段总步数及按 JOINTS 排列的控制目标。
def expert_commands(model, data, start, *, fixed_home=False):
    """Generate the action at each physics step for the scripted demonstration."""
    ik = ArmIK(model)
    # 从仿真读取方块和托盘的世界坐标，得到抓取点与放置点的水平位置。
    pick_xy = data.body("cube").xpos[:2].copy()
    tray = model.geom("tray")
    place_xy = data.geom("tray").xpos[:2].copy()
    tray_top = data.geom("tray").xpos[2] + tray.size[2]
    # 抓取点和放置点用于下降，两个上方点用于抬升与水平搬运。
    grasp_height = 0.017
    above_pick = np.r_[pick_xy, CLEARANCE]
    above_tray = np.r_[place_xy, CLEARANCE]
    pick = np.r_[pick_xy, grasp_height]
    drop = np.r_[place_xy, grasp_height + tray_top + 0.004]
    # 固定开场时，末端从方块默认位置上方出发，抓取目标仍随方块实际位置变化。
    previous_target = np.r_[model.body("cube").pos[:2], CLEARANCE] if fixed_home else above_pick
    # 每个阶段依次指定阶段名、末端目标、夹爪目标和持续时间（秒）。
    phases = (
        ("下降对齐", pick, OPEN, 0.85),
        ("合拢夹爪", pick, CLOSED, 0.80),
        ("抬起方块", above_pick, CLOSED, 0.85),
        ("搬运到托盘", above_tray, CLOSED, 1.15),
        ("下降放置", drop, CLOSED, 0.85),
        ("松开夹爪", drop, OPEN, 0.55),
        ("撤离夹爪", above_tray, OPEN, 0.85),
        ("检查放置", above_tray, OPEN, 0.50),
    )
    previous_jaw = OPEN
    q = start
    for label, target, jaw, duration in phases:
        # 沿末端直线按最多 6 mm 分段。每个路点用上一点的关节解作为 IK 初值。
        segments = max(1, int(np.ceil(np.linalg.norm(target - previous_target) / 0.006)))
        # 生成每个阶段的逐物理步关节目标。
        path = [q]
        # 在每个阶段内按末端直线插值生成路点，求解每个路点的关节角。
        for fraction in np.linspace(0.0, 1.0, segments + 1)[1:]:
            waypoint = previous_target + fraction * (target - previous_target)
            q = ik.solve(waypoint, q)
            path.append(q)

        # 用平滑曲线分配阶段进度。前 80% 时间完成变化，剩余时间保持目标。
        steps = round(duration / model.opt.timestep)
        for step in range(1, steps + 1):
            progress = min(1.0, step / steps / 0.8)
            blend = progress**2 * (3 - 2 * progress)
            # 找到当前进度所在的关节轨迹段，在相邻解之间插值。
            segment = min(int(blend * segments), segments - 1)
            fraction = blend * segments - segment
            arm = (1 - fraction) * path[segment] + fraction * path[segment + 1]
            # 五个臂关节目标与夹爪目标拼成六维动作，每个物理步产出一次。
            yield label, step, steps, np.r_[arm, previous_jaw + blend * (jaw - previous_jaw)]
        previous_target = target
        previous_jaw = jaw


## @brief 累计方块抬升与放置状态，用于判断抓放回合是否成功。
class PlacementScore:
    ## @brief 缓存方块、托盘、双指和初始高度以便逐步评分。
    # @param self 要初始化的评分器。
    # @param model 已加载的 MuJoCo 模型。
    # @param data 重置后且位姿已刷新的 MuJoCo 状态。
    def __init__(self, model, data):
        self.model = model
        self.cube = data.joint("cube_free")
        self.cube_geom = model.geom("cube_geom").id
        self.tray = model.geom("tray").id
        self.tray_xy = data.geom("tray").xpos[:2].copy()
        self.tray_top = data.geom("tray").xpos[2] + model.geom("tray").size[2]
        self.jaws = {model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
        # 记录回合起始高度，之后用高度差衡量方块被抬升了多少。
        self.initial_height = float(self.cube.qpos[2])
        self.high_point = self.initial_height
        self.grasped = False
        self.stable_time = 0.0

    ## @brief 更新最高抬升、双指抓取和连续稳定放置时间。
    # @param self 本回合的评分器。
    # @param data 当前物理步的 MuJoCo 状态。
    # @param check_placement 是否在这一步检查托盘接触、位置、速度与松爪条件。
    # @details 抓取要求双指接触和足够抬升。开启放置检查时，任一放置条件失效都会清零连续时间。
    def update(self, data, *, check_placement=True):
        # 记录方块的最高抬升高度，判断双指是否接触方块并抬升超过门槛。
        height = float(self.cube.qpos[2])
        # 记录回合中方块的最高点，便于计算抬升高度。
        self.high_point = max(self.high_point, height)
        touched = cube_contacts(data, self.cube_geom)
        # 接触记录的是几何体编号，转换成刚体编号后才能判断两个指尖是否都碰到了方块。
        contact_bodies = {self.model.geom_bodyid[geom] for geom in touched}
        # 同一个物理步满足双指接触和抬升门槛即确认抓取，之后松爪也会保留这一结果。
        self.grasped |= self.jaws.issubset(contact_bodies) and height - self.initial_height >= MIN_LIFT
        if check_placement:
            # 计算方块的线速度，判断是否低于稳定放置的速度门槛。
            speed = np.linalg.norm(self.cube.qvel[:3])
            # 方块须接触托盘、高于托盘表面、靠近中心、移动够慢，且两个指尖都已离开方块。
            placed = (
                self.tray in touched and height > self.tray_top
                and np.linalg.norm(self.cube.qpos[:2] - self.tray_xy) < MAX_PLACE_ERROR
                and speed < MAX_PLACE_SPEED and self.jaws.isdisjoint(contact_bodies)
            )
            # 每个符合条件的物理步累加一个步长。任一条件失效时从零重新计时。
            self.stable_time = self.stable_time + self.model.opt.timestep if placed else 0.0

    ## @brief 汇总抓放指标并按抓取与稳定放置条件判断成功。
    # @param self 本回合的评分器。
    # @param start_offset 回合开场方块的 XY 偏移，单位为米。
    # @return 含毫米偏移、厘米级抬升和误差、稳定秒数及成功标记的字典。
    def result(self, start_offset):
        xy_error = np.linalg.norm(self.cube.qpos[:2] - self.tray_xy)
        return {
            "offset_mm": (start_offset * 1000).round(2).tolist(),
            "grasped": bool(self.grasped),
            "lift_cm": round(100 * (self.high_point - self.initial_height), 2),
            "final_xy_cm": round(100 * float(xy_error), 2),
            "stable_seconds": round(self.stable_time, 3),
            # 成功要求曾经抓起方块，并且回合末累计的连续稳定时间达到门槛。
            # 判定使用原始秒数，报告显示的稳定时间经过四舍五入。
            "success": bool(self.grasped and self.stable_time >= REQUIRED_HOLD),
        }


## @brief 执行一回合专家抓放，并在放置检查阶段累计稳定时间。
# @param model 已加载的 MuJoCo 模型。
# @param data 原地更新的 MuJoCo 状态。
# @param start_offset 回合开场方块的 XY 偏移，单位为米。
# @param draw_frame 接收 MuJoCo 状态的回调，在开场及指定物理步调用。
# @param verbose 是否输出抓放阶段名。
# @return 本回合的抓取、抬升和放置评分。
def run_episode(model, data, start_offset, draw_frame, *, verbose=False):
    start = reset_episode(model, data, start_offset)
    score = PlacementScore(model, data)
    motors = [model.actuator(name).id for name in JOINTS]
    draw_frame(data)
    for label, step, steps, action in expert_commands(model, data, start):
        if verbose and step == 1:
            print(label, flush=True)
        data.ctrl[motors] = action
        mujoco.mj_step(model, data)
        score.update(data, check_placement=label == "检查放置")
        if step % 10 == 0 or step == steps:
            draw_frame(data)
    return score.result(start_offset)


## @brief 运行 SO-101 基线并输出逐回合得分，可选显示或导出单回合回放。
# @return 全部回合成功时返回 0，存在失败时返回 1，捕获中断时返回 130。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1, help="回合数，首回合固定开场")
    parser.add_argument("--seed", type=int, default=42, help="后续回合开场随机种子")
    parser.add_argument("--viewer", action="store_true", help="实时显示单回合")
    parser.add_argument("--video", type=Path, help="将单回合保存为 MP4")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes 必须大于 0")
    if args.seed < 0:
        parser.error("--seed 必须大于或等于 0")
    if (args.viewer or args.video) and args.episodes != 1:
        parser.error("--viewer 和 --video 只支持单回合")
    if args.video and args.video.suffix.lower() != ".mp4":
        parser.error("--video 路径须以 .mp4 结尾")

    model, data = make_simulation()
    rng = np.random.default_rng(args.seed)
    with ExitStack() as stack:
        window = None
        renderer = None
        if args.viewer:
            from mujoco import viewer

            existing_threads = set(threading.enumerate())
            window = viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
            # launch_passive 的窗口关闭是异步的。等渲染线程退出后再结束进程。
            for thread in set(threading.enumerate()) - existing_threads:
                if thread.daemon:
                    stack.callback(thread.join, timeout=3.0)
            stack.enter_context(window)
            with window.lock():
                window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                window.cam.fixedcamid = model.camera("overview").id
        if args.video:
            import av

            args.video.parent.mkdir(parents=True, exist_ok=True)
            container = stack.enter_context(av.open(str(args.video), mode="w"))
            stream = container.add_stream("libx264", rate=VIDEO_FPS)
            stream.width, stream.height = 720, 480
            stream.pix_fmt = "yuv420p"
            renderer = stack.enter_context(mujoco.Renderer(model, height=stream.height, width=stream.width))
        frames = 0

        ## @brief 更新被动查看器并按视频帧率编码俯视画面。
        # @param state 要显示或录制的当前 MuJoCo 状态。
        # @exception KeyboardInterrupt 查看器已关闭。
        def draw_frame(state):
            nonlocal frames
            if window and not window.is_running():
                raise KeyboardInterrupt
            if window or renderer:
                mujoco.mj_forward(model, state)
            if window:
                window.sync(state_only=True)
                time.sleep(0.02)
            if renderer and state.time >= (frames / VIDEO_FPS) - model.opt.timestep / 2:
                renderer.update_scene(state, camera="overview")
                frame = av.VideoFrame.from_ndarray(renderer.render(), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
                frames += 1

        results = []
        try:
            for index in range(args.episodes):
                offset = np.zeros(2) if index == 0 else rng.uniform(-SPAWN_JITTER, SPAWN_JITTER, size=2)
                result = run_episode(model, data, offset, draw_frame, verbose=args.viewer)
                results.append(result)
                print(json.dumps({"episode": index + 1, **result}), flush=True)
            if renderer:
                for packet in stream.encode():
                    container.mux(packet)
            passed = sum(result["success"] for result in results)
            print(f"成功 {passed}/{args.episodes}", flush=True)
            while window and window.is_running():
                time.sleep(0.05)
        except KeyboardInterrupt:
            return 130
    return int(passed != args.episodes)


if __name__ == "__main__":
    raise SystemExit(main())
