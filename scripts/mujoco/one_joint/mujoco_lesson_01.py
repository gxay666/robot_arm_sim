## @file mujoco_lesson_01.py
# @brief 演示位置执行器如何驱动单关节机械臂。

"""练习一：给单关节机械臂设定目标角，观察关节角和末端世界坐标。"""

import math
import os
import time
from pathlib import Path

SHOW_VIEWER = True  # 默认弹出 MuJoCo 窗口。设为 False 时生成 GIF。

if not SHOW_VIEWER:
    # 离屏模式下，在导入 MuJoCo 前选择项目已经配置好的 OSMesa 后端。
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco

TARGET_DEGREES = -30  # 第一次运行后，改成 -30 再观察。
STEPS = 500  # 每步 0.002 秒，共推进 1 秒仿真时间。
STEPS_PER_FRAME = 10  # 每推进 10 个物理步，保存一帧画面。


## @brief 实时推进单关节仿真并在查看器中显示运动。
# @param model 已加载的 MuJoCo 模型。
# @param data 原地更新的 MuJoCo 状态。
def show_viewer(model, data):
    from mujoco import viewer

    # 被动查看器负责显示，物理仍由下面的 mj_step 推进。
    mujoco.mj_forward(model, data)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        # 从接近俯视的角度开始，方便观察杆在 XY 平面内转动。
        with window.lock():
            window.cam.lookat[:] = (0.13, 0.0, 0.0)
            window.cam.distance = 0.65
            window.cam.azimuth = 90
            window.cam.elevation = -80
        window.sync()
        time.sleep(0.5)  # 先展示初始姿态。

        for step in range(0, STEPS, STEPS_PER_FRAME):
            if not window.is_running():
                return
            frame_start = time.monotonic()
            count = min(STEPS_PER_FRAME, STEPS - step)
            mujoco.mj_step(model, data, nstep=count)
            window.sync(state_only=True)  # 把最新状态同步到 3D 窗口。
            # 每帧按 0.05 秒播放，便于看清转动过程。
            time.sleep(max(0.0, 0.05 - (time.monotonic() - frame_start)))

        print_result(model, data)
        # 到达目标后保留画面，直到手动关闭窗口。
        while window.is_running():
            window.sync(state_only=True)
            time.sleep(0.05)


## @brief 从俯视相机采样单关节运动并写入 GIF。
# @param model 已加载的 MuJoCo 模型。
# @param data 原地更新的 MuJoCo 状态。
# @param animation_path 输出 GIF 路径。
def save_animation(model, data, animation_path):
    from PIL import Image

    # 先刷新初始位姿并拍第一帧，再边推进仿真边从俯视相机取图。
    frames = []
    with mujoco.Renderer(model, height=360, width=480) as renderer:
        for step in range(STEPS + 1):
            if step > 0:
                mujoco.mj_step(model, data)
            if step % STEPS_PER_FRAME == 0 or step == STEPS:
                # 刷新当前位姿，使画面和此刻的关节状态对齐。
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="top")
                frames.append(Image.fromarray(renderer.render()))

    # 慢放转动过程，并在起点和终点多停留一会儿。
    frame_durations_ms = [50] * len(frames)
    frame_durations_ms[0] = 500
    frame_durations_ms[-1] = 1000
    frames[0].save(
        animation_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_durations_ms,
        loop=0,
    )
    print(f"animation={animation_path}")


## @brief 打印目标角、实测角、角速度和末端世界坐标。
# @param model 已加载的 MuJoCo 模型。
# @param data 与模型配套的 MuJoCo 状态。
def print_result(model, data):
    # 根据最终关节状态刷新末端世界坐标。
    mujoco.mj_forward(model, data)

    # 用关节名读取状态。qpos 是实际角度（弧度），qvel 是角速度（弧度/秒）。
    pivot = data.joint("pivot")
    angle_degrees = math.degrees(float(pivot.qpos[0]))
    speed = float(pivot.qvel[0])

    # XML 的 site pos 相对 arm 定义，xpos 则是当前的世界坐标（米）。
    x, y, z = data.site("tip").xpos

    print(f"sim_time={data.time:.3f}s target={TARGET_DEGREES:.1f}deg "
          f"measured={angle_degrees:.1f}deg speed={speed:.3f}rad/s")
    print(f"tip_world_xyz=({x:.6f}, {y:.6f}, {z:.6f}) m")


## @brief 加载单关节模型并执行查看器或 GIF 演示。
def main():
    # 从当前 Python 文件所在的目录查找模型。
    xml_path = Path(__file__).resolve().with_name("one_joint.xml")

    # MjModel 保存编译后的模型，MjData 保存本轮的状态和计算结果。
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # ctrl 是位置执行器的目标角。把方便阅读的度数转换为弧度再写入。
    data.actuator("servo").ctrl[0] = math.radians(TARGET_DEGREES)

    if SHOW_VIEWER:
        show_viewer(model, data)
    else:
        save_animation(model, data, xml_path.with_suffix(".gif"))
        print_result(model, data)


if __name__ == "__main__":
    main()
