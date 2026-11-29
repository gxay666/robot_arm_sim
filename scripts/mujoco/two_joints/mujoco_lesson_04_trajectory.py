## @file mujoco_lesson_04_trajectory.py
# @brief 比较关节空间与笛卡尔空间插值得到的末端轨迹。

"""比较关节插值和笛卡尔插值产生的末端轨迹。"""

import math
from pathlib import Path

import mujoco
import numpy as np

if __package__:
    from .mujoco_lesson_02_FK import show_motion
    from .mujoco_lesson_03_IK import solve_ik
else:
    from mujoco_lesson_02_FK import show_motion
    from mujoco_lesson_03_IK import solve_ik


CARTESIAN_SPACE = True  # 第一次运行用关节插值，第二次改成 True。
START_XY = (0.30, 0.20)
GOAL_XY = (0.30, -0.20)
MOVE_SECONDS = 1.5  # 余下的仿真时间让位置执行器收敛。
REFERENCE_COLOR = np.array([0.60, 0.82, 1.0, 1.0], dtype=np.float32)
TRACE_COLOR = np.array([1.0, 0.44, 0.15, 1.0], dtype=np.float32)


## @brief 在查看器的附加场景中添加一条线段。
# @param scene 有可用几何槽位的可视化场景。
# @param start 线段起点的三维世界坐标，单位为米。
# @param end 线段终点的三维世界坐标，单位为米。
# @param color 四通道 RGBA 颜色。
# @param width 可视化线宽，单位为像素。
def draw_line(scene, start, end, color, width):
    # 只给查看器添加显示线段，实际模型和接触计算不受影响。
    geom = scene.geoms[scene.ngeom]
    line_type = mujoco.mjtGeom.mjGEOM_LINE
    mujoco.mjv_initGeom(geom, line_type, np.zeros(3), start, np.eye(3).ravel(), color)
    mujoco.mjv_connector(geom, line_type, width, start, end)
    scene.ngeom += 1


## @brief 运行选定的插值方式并测量末端轨迹对参考直线的偏差。
def main():
    xml_path = Path(__file__).resolve().with_name("two_joints.xml")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    upper_length = float(model.body("forearm").pos[0])
    forearm_length = float(model.site("tip").pos[0])
    start = np.array((*START_XY, 0.0))
    goal = np.array((*GOAL_XY, 0.0))
    direction = goal - start
    length_squared = float(direction @ direction)
    if length_squared == 0.0:
        raise SystemExit("请设置不同的起点和终点。")

    start_angles = np.array(solve_ik(*START_XY, upper_length, forearm_length, False))
    goal_angles = np.array(solve_ik(*GOAL_XY, upper_length, forearm_length, False))
    target_marker = model.site("ik_target")
    target_marker.pos[:2] = GOAL_XY
    target_marker.rgba[3] = 0.9

    # 两种方法从同一个关节姿态开始，直接比较起点到终点这一段。
    data = mujoco.MjData(model)
    data.qpos[:] = start_angles
    data.ctrl[:] = start_angles
    trace = []

    ## @brief 记录当前末端位置、绘制轨迹并更新下一批物理步的控制目标。
    # @param window 带有附加可视化场景的 MuJoCo 查看器。
    def on_frame(window):
        # 从当前状态读取实际末端位置，并为下一组物理步设置目标。
        mujoco.mj_forward(model, data)
        tip = data.site("tip").xpos.copy()
        with window.lock():
            if not trace:
                draw_line(window.user_scn, start, goal, REFERENCE_COLOR, 2)
            elif math.dist(trace[-1], tip) > 1e-6:
                draw_line(window.user_scn, trace[-1], tip, TRACE_COLOR, 4)
        trace.append(tip)

        fraction = min(data.time / MOVE_SECONDS, 1.0)
        if CARTESIAN_SPACE:
            # 沿 XY 直线取一个中间点，然后求该点的肩角和肘角。
            x, y, _ = start + fraction * direction
            data.ctrl[:] = solve_ik(x, y, upper_length, forearm_length, False)
        else:
            # 直接在起点和终点的两组关节角之间插值。
            data.ctrl[:] = start_angles + fraction * (goal_angles - start_angles)

    ## @brief 打印实测轨迹到参考线段的最大距离以及最终末端误差。
    # @param _model 查看器回调传入的模型。
    # @param _data 查看器回调传入的最终状态。
    # @details 计算使用前面采集并保存在闭包中的轨迹。
    def report(_model, _data):
        # 将每个实测点投影到参考线段上，再取最大的偏离距离。
        offsets = np.array(trace) - start
        fractions = np.clip((offsets @ direction) / length_squared, 0.0, 1.0)
        distances = np.linalg.norm(offsets - fractions[:, None] * direction, axis=1)
        print(f"实测轨迹距参考线段的最大偏差 {1000 * distances.max():.1f} mm")
        print(f"末端到终点的最终误差 {1000 * math.dist(trace[-1], goal):.1f} mm")

    print("笛卡尔空间插值" if CARTESIAN_SPACE else "关节空间插值")
    print("浅蓝线是参考直线，橙线是 MuJoCo 实测轨迹。")
    show_motion(model, data, report, on_frame=on_frame)


if __name__ == "__main__":
    main()
