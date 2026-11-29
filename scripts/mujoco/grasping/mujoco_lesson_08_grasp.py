## @file mujoco_lesson_08_grasp.py
# @brief 演示滑轨夹爪依靠接触与摩擦完成抓放。

"""用两指接触抓起方块，搬运到托盘，松爪后检查是否放稳。"""

import math
import time
from pathlib import Path

import mujoco
import numpy as np


MODEL_PATH = Path(__file__).with_name("pick_and_place.xml")
DROP_OFFSET_X = 0.0  # 相对托盘中心的放置偏移，单位米。
STEPS_PER_FRAME = 10
REQUIRED_HOLD_SECONDS = 0.25
CLOSED = 0.049  # 两根手指分别朝中线移动的目标距离。


## @brief 执行滑轨夹爪抓放，并按松爪后方块在托盘上连续稳定的时间评分。
# @param model 已加载的 MuJoCo 模型。
# @param data 原地更新的 MuJoCo 状态。
# @param draw_frame 每批物理步后的无参回调，返回假时中止。
# @param drop_offset 相对托盘中心的 X 向放置偏移，单位为米。
# @param start_offset 相对默认方块开场的 X 向偏移，单位为米。
# @param verbose 是否打印阶段和评分。
# @return 包含最高抬升、最终水平误差、稳定时长和成功标记的字典。中止时返回 None。
def run_episode(model, data, draw_frame, *, drop_offset, start_offset=0.0, verbose=True):
    # 阶段目标依次是水平位移、垂直位移、手指闭合距离，全部使用米。
    mujoco.mj_resetData(model, data)
    data.joint("cube_free").qpos[0] += start_offset
    mujoco.mj_forward(model, data)
    initial_height = float(data.body("cube").xpos[2])
    transport_x = 0.36 + drop_offset
    phases = (
        ("下降对齐", 0.60, start_offset, -0.170, 0.0, False),
        ("合拢夹爪", 0.45, start_offset, -0.170, CLOSED, False),
        ("抬起方块", 0.65, start_offset, -0.035, CLOSED, False),
        ("水平搬运", 0.85, transport_x, -0.035, CLOSED, False),
        ("下降放置", 0.65, transport_x, -0.150, CLOSED, False),
        ("松开夹爪", 0.45, transport_x, -0.150, 0.0, False),
        ("抬爪并检查放置", 0.85, transport_x, -0.025, 0.0, True),
    )
    cube = model.geom("cube_geom").id
    tray = model.geom("tray").id
    fingers = {model.geom("left_pad").id, model.geom("right_pad").id}
    high_point = initial_height
    hold_seconds = 0.0
    for phase, seconds, x, z, closure, check_release in phases:
        if verbose:
            print(phase, flush=True)
        data.actuator("travel_motor").ctrl[0] = x
        data.actuator("height_motor").ctrl[0] = z
        data.actuator("left_motor").ctrl[0] = closure
        data.actuator("right_motor").ctrl[0] = closure
        steps = round(seconds / model.opt.timestep)
        for step in range(0, steps, STEPS_PER_FRAME):
            count = min(STEPS_PER_FRAME, steps - step)
            mujoco.mj_step(model, data, nstep=count)
            mujoco.mj_forward(model, data)
            position = data.body("cube").xpos
            high_point = max(high_point, float(position[2]))
            if check_release:
                touched = set()
                for contact in data.contact:
                    if contact.geom1 == cube:
                        touched.add(contact.geom2)
                    elif contact.geom2 == cube:
                        touched.add(contact.geom1)
                xy_error = math.dist(position[:2], data.geom("tray").xpos[:2])
                speed = np.linalg.norm(data.joint("cube_free").qvel[:3])
                placed = tray in touched and not fingers.intersection(touched)
                placed = placed and xy_error < 0.030 and speed < 0.020
                hold_seconds = hold_seconds + count * model.opt.timestep if placed else 0.0
            if not draw_frame():
                return None

    lift_cm = 100 * (high_point - initial_height)
    final_xy_cm = 100 * xy_error
    success = hold_seconds >= REQUIRED_HOLD_SECONDS
    if verbose:
        print(f"最大抬升 {lift_cm:.1f} cm，最终方块到托盘中心的水平距离 {final_xy_cm:.1f} cm")
        print(f"释放后连续采样满足放置条件 {hold_seconds:.2f} s，成功={success}")
    return {
        "lift_cm": lift_cm,
        "final_xy_cm": final_xy_cm,
        "stable_seconds": hold_seconds,
        "success": success,
    }


## @brief 加载滑轨抓放场景并打开查看器执行一回合。
def main():
    from mujoco import viewer

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = (0.0, 0.0, 0.12)
            window.cam.distance = 0.96
            window.cam.azimuth = 90
            window.cam.elevation = -27
        window.sync()

        ## @brief 按控制间隔同步查看器中的夹爪画面。
        # @return 查看器仍在运行时返回真。
        def draw_frame():
            if not window.is_running():
                return False
            window.sync(state_only=True)
            time.sleep(0.02)
            return True

        run_episode(model, data, draw_frame, drop_offset=DROP_OFFSET_X)
        while window.is_running():
            draw_frame()


if __name__ == "__main__":
    main()
