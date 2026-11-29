## @file mujoco_lesson_05_contact.py
# @brief 使用落球场景观察接触几何、法向力和静止支撑力。

"""观察小球落地，读取接触对、碰撞峰值和静止时的支撑力。"""

import math
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer


STEPS = 600  # 1.2 秒仿真时间，包括小球落地后趋于静止的过程。
STEPS_PER_FRAME = 5
FRAME_SECONDS = 0.035  # 慢放，方便看清碰撞。


## @brief 推进落球仿真并打印首次接触、峰值力和最终支撑力。
# @param model 已加载的 MuJoCo 模型。
# @param data 原地更新的 MuJoCo 状态。
# @param draw_frame 定期调用的无参绘制回调，返回假时提前结束。
def simulate_drop(model, data, draw_frame):
    contact_force = np.zeros(6)
    first_contact = False
    peak_force = 0.0
    normal_force = 0.0
    for step in range(1, STEPS + 1):
        mujoco.mj_step(model, data)
        # 用积分后的状态重新计算接触，将力和球心位置对齐到同一个时刻。
        mujoco.mj_forward(model, data)

        normal_force = 0.0
        for contact_id in range(data.ncon):
            # 接触坐标系的第一个力分量沿接触法线，单位是牛顿。
            mujoco.mj_contactForce(model, data, contact_id, contact_force)
            normal_force += contact_force[0]

        if data.ncon and not first_contact:
            contact = data.contact[0]  # 当前场景里，小球与平面最多产生一个接触点。
            geom1 = model.geom(contact.geom1).name
            geom2 = model.geom(contact.geom2).name
            height = data.body("ball").xpos[2]
            print(f"首次接触 t={data.time:.3f} s，{geom1} ↔ {geom2}，球心 z={height:.4f} m")
            first_contact = True
        peak_force = max(peak_force, normal_force)

        if step % STEPS_PER_FRAME == 0 and not draw_frame():
            return

    mass = model.body("ball").mass[0]
    weight = mass * math.hypot(*model.opt.gravity)
    print(f"碰撞期间记录的最大法向力 {peak_force:.2f} N")
    print(f"最后一帧 ncon={data.ncon}，法向力 {normal_force:.2f} N，球的重量 {weight:.2f} N")


## @brief 加载落球场景并在被动查看器中运行接触实验。
def main():
    xml_path = Path(__file__).resolve().with_name("ball_drop.xml")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f"初始 ncon={data.ncon}，球心 z={data.body('ball').xpos[2]:.2f} m")

    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = (0.0, 0.0, 0.23)
            window.cam.distance = 1.1
            window.cam.azimuth = 125
            window.cam.elevation = -12
        window.sync()
        time.sleep(0.5)

        ## @brief 同步落球画面并按帧间隔暂停。
        # @return 查看器仍在运行时返回真。
        def draw_frame():
            if not window.is_running():
                return False
            window.sync(state_only=True)
            time.sleep(FRAME_SECONDS)
            return True

        simulate_drop(model, data, draw_frame)
        while window.is_running():
            draw_frame()


if __name__ == "__main__":
    main()
