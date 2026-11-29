## @file mujoco_lesson_06_friction.py
# @brief 比较相同初速度下两种接触摩擦系数的滑行结果。

"""让两个滑块以相同初速度出发，比较地面摩擦对滑行距离的影响。"""

import time
from pathlib import Path

import mujoco
from mujoco import viewer


INITIAL_SPEED = 1.6  # 两个滑块沿世界 +X 方向出发，单位 m/s。
SETTLE_STEPS = 150
STEPS = 1000  # 2 秒仿真时间。
STEPS_PER_FRAME = 10
FRAME_SECONDS = 0.035
SLIDERS = (
    ("蓝色", "low_box", "low_slide", "low_friction"),
    ("橙色", "high_box", "high_slide", "high_friction"),
)


## @brief 等待滑块落稳，然后给两者设置相同的世界 X 方向初速度。
# @param model 已加载的 MuJoCo 模型。
# @param data 原地更新的 MuJoCo 状态。
# @return 以滑块刚体名为键的起始 X 坐标，单位为米。
def prepare_slide(model, data):
    # 先等两个滑块在地面上稳定，再设置相同的世界 X 方向速度。
    mujoco.mj_step(model, data, nstep=SETTLE_STEPS)
    start_x = {}
    for _, body_name, joint_name, _ in SLIDERS:
        start_x[body_name] = float(data.joint(joint_name).qpos[0])
        data.joint(joint_name).qvel[0] = INITIAL_SPEED
    mujoco.mj_forward(model, data)
    return start_x


## @brief 打印每个滑块的摩擦系数、沿 X 的位移和末速度。
# @param model 已加载的 MuJoCo 模型。
# @param data 仿真结束时的 MuJoCo 状态。
# @param start_x 以刚体名为键的起始 X 坐标，单位为米。
def print_result(model, data, start_x):
    for color, body_name, joint_name, pair_name in SLIDERS:
        joint = data.joint(joint_name)
        distance = joint.qpos[0] - start_x[body_name]
        friction = model.pair(pair_name).friction[0]
        print(f"{color}滑块 μ={friction:.2f}，沿 X 滑了 {distance:.3f} m，"
              f"末速度 {abs(joint.qvel[0]):.3f} m/s")


## @brief 运行双滑块摩擦实验并在查看器中显示结果。
def main():
    xml_path = Path(__file__).resolve().with_name("sliding_friction.xml")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    start_x = prepare_slide(model, data)
    print(f"两个滑块的初速度均为 {INITIAL_SPEED:.1f} m/s")

    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = (0.0, 0.0, 0.0)
            window.cam.distance = 1.4
            window.cam.azimuth = 90
            window.cam.elevation = -68
        window.sync()
        time.sleep(0.5)

        for step in range(0, STEPS, STEPS_PER_FRAME):
            if not window.is_running():
                return
            count = min(STEPS_PER_FRAME, STEPS - step)
            mujoco.mj_step(model, data, nstep=count)
            window.sync(state_only=True)
            time.sleep(FRAME_SECONDS)

        print_result(model, data, start_x)
        while window.is_running():
            window.sync(state_only=True)
            time.sleep(FRAME_SECONDS)


if __name__ == "__main__":
    main()
