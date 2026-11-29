## @file mujoco_lesson_02_FK.py
# @brief 用 MuJoCo 验证平面两连杆机械臂的正运动学。

"""练习二：观察父子刚体的运动，以及肩角和肘角如何决定末端位置。"""

import math
import time
from pathlib import Path

import mujoco
from mujoco import viewer


SHOULDER_DEGREES = 30
ELBOW_DEGREES = -60
STEPS = 1000  # 2 秒仿真时间，让两关节有时间稳定下来。
STEPS_PER_FRAME = 10
FRAME_SECONDS = 0.035  # 播放时慢一点，便于观察两个关节。


## @brief 用实测关节角计算末端位置，并与 MuJoCo 的世界坐标比较。
# @param model 已加载的 MuJoCo 模型。
# @param data 与模型配套的 MuJoCo 状态。
def print_result(model, data):
    # 用最新的 qpos 更新派生位姿，再读两个标记点的世界坐标。
    mujoco.mj_forward(model, data)
    shoulder = float(data.joint("shoulder").qpos[0])
    elbow = float(data.joint("elbow").qpos[0])
    print(f"实测肩角 {math.degrees(shoulder):.2f}°，实测肘角 {math.degrees(elbow):.2f}°")

    for name in ("elbow_marker", "tip"):
        x, y, z = data.site(name).xpos
        print(f"{name}_world_xyz=({x:.4f}, {y:.4f}, {z:.4f}) m")

    # 这个模型的两节杆都沿各自的局部 +X 定义，从 XML 对应的 pos 取长度。
    upper_length = float(model.body("forearm").pos[0])
    forearm_length = float(model.site("tip").pos[0])

    # 肘角是相对上臂的角度，前臂在世界 XY 平面里的朝向要把两个角相加。
    forearm_angle = shoulder + elbow
    print(f"前臂的世界朝向 {math.degrees(forearm_angle):.2f}°")

    # 正运动学：把两节杆在世界坐标里的位移相加。三角函数使用弧度。
    tip_x = upper_length * math.cos(shoulder) + forearm_length * math.cos(forearm_angle)
    tip_y = upper_length * math.sin(shoulder) + forearm_length * math.sin(forearm_angle)
    tip_calculated = (tip_x, tip_y, 0.0)
    tip_error = math.dist(tip_calculated, data.site("tip").xpos)
    print(f"公式算出的末端坐标 ({tip_x:.4f}, {tip_y:.4f}, 0.0000) m")
    print(f"与 MuJoCo 末端坐标的距离 {tip_error:.2e} m")


## @brief 分批推进物理步并同步两关节机械臂的查看器。
# @param model 已加载的 MuJoCo 模型。
# @param data 原地更新的 MuJoCo 状态。
# @param report 运动完成后接收模型和最终状态的结果回调。
# @param on_frame 可选帧回调，接收查看器，在初始帧和每批物理步后调用。
def show_motion(model, data, report, *, on_frame=None):
    mujoco.mj_forward(model, data)

    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = (0.18, 0.0, 0.0)
            window.cam.distance = 1.0
            window.cam.azimuth = 90
            window.cam.elevation = -80
        if on_frame is not None:
            on_frame(window)
        window.sync()
        time.sleep(0.5)  # 先看清两个关节的初始位置。

        # 每组物理步完成后把最新状态送给窗口。
        for step in range(0, STEPS, STEPS_PER_FRAME):
            if not window.is_running():
                return
            frame_start = time.monotonic()
            count = min(STEPS_PER_FRAME, STEPS - step)
            mujoco.mj_step(model, data, nstep=count)
            if on_frame is not None:
                on_frame(window)
            window.sync(state_only=True)
            time.sleep(max(0.0, FRAME_SECONDS - (time.monotonic() - frame_start)))

        report(model, data)
        while window.is_running():
            window.sync(state_only=True)
            time.sleep(FRAME_SECONDS)


## @brief 设置肩关节和肘关节的目标角，再展示正运动学结果。
def main():
    xml_path = Path(__file__).resolve().with_name("two_joints.xml")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # 肩角相对基座，肘角相对上臂。两个位置执行器的目标都用弧度。
    data.actuator("shoulder_servo").ctrl[0] = math.radians(SHOULDER_DEGREES)
    data.actuator("elbow_servo").ctrl[0] = math.radians(ELBOW_DEGREES)
    show_motion(model, data, print_result)


if __name__ == "__main__":
    main()
