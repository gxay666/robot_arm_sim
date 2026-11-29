## @file mujoco_lesson_03_IK.py
# @brief 求解平面两连杆机械臂的逆运动学并验证末端误差。

"""练习三：给定末端的世界坐标，求肩角和肘角，再用 MuJoCo 验证。"""

import math
from pathlib import Path

import mujoco

if __package__:
    from .mujoco_lesson_02_FK import show_motion
else:
    from mujoco_lesson_02_FK import show_motion


TARGET_X = 0.30  # 世界坐标，单位为米。
TARGET_Y = 0.20
POSITIVE_ELBOW = True  # 改成 True，试试肘弯向另一侧。


## @brief 用余弦定理解平面两连杆机械臂的关节角。
# @param x 相对肩关节的 X 坐标，单位为米。
# @param y 相对肩关节的 Y 坐标，单位为米。
# @param upper_length 正的上臂长度，单位为米。
# @param forearm_length 正的前臂长度，单位为米。
# @param positive_elbow 为真时选择肘角非负的解支。
# @return 肩角和肘角，单位均为弧度。
# @exception ValueError 目标距离非有限值或超出可达范围。
def solve_ik(x, y, upper_length, forearm_length, positive_elbow):
    # 目标、肩和肘形成一个三角形。用余弦定理从肩到目标的距离求肘角。
    distance = math.hypot(x, y)
    min_reach = abs(upper_length - forearm_length)
    max_reach = upper_length + forearm_length
    if not math.isfinite(distance) or not min_reach - 1e-12 <= distance <= max_reach + 1e-12:
        raise ValueError(f"目标 ({x:.3f}, {y:.3f}) m 不可达。"
                         f"目标到肩的距离须在 {min_reach:.3f}–{max_reach:.3f} m 之间。")

    cos_elbow = (distance**2 - upper_length**2 - forearm_length**2) / (
        2 * upper_length * forearm_length
    )
    # 在可达边界，把浮点舍入造成的微小超界压回 acos 的定义域。
    elbow = math.acos(max(-1.0, min(1.0, cos_elbow)))
    if not positive_elbow:
        elbow = -elbow

    # 先求目标的世界方向，再减去弯肘使末端相对上臂偏转的角度。
    target_angle = math.atan2(y, x)
    bend_offset = math.atan2(
        forearm_length * math.sin(elbow), upper_length + forearm_length * math.cos(elbow)
    )
    return target_angle - bend_offset, elbow


## @brief 刷新末端坐标并打印到预设目标的距离。
# @param model 已加载的 MuJoCo 模型。
# @param data 与模型配套的 MuJoCo 状态。
def print_result(model, data):
    mujoco.mj_forward(model, data)
    x, y, z = data.site("tip").xpos
    error = math.dist((TARGET_X, TARGET_Y, 0.0), (x, y, z))
    print(f"MuJoCo 实测末端位置 ({x:.4f}, {y:.4f}, {z:.4f}) m")
    print(f"末端到目标的距离 {error * 1000:.3f} mm")


## @brief 为预设目标求解关节角，并在查看器中验证末端位置。
def main():
    xml_path = Path(__file__).resolve().with_name("two_joints.xml")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    upper_length = float(model.body("forearm").pos[0])
    forearm_length = float(model.site("tip").pos[0])

    try:
        shoulder, elbow = solve_ik(
            TARGET_X, TARGET_Y, upper_length, forearm_length, POSITIVE_ELBOW
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None

    # 蓝色标记画在目标正下方，便于和橙色末端对照。
    target_marker = model.site("ik_target")
    target_marker.pos[:2] = (TARGET_X, TARGET_Y)
    target_marker.rgba[3] = 0.9

    data = mujoco.MjData(model)
    data.actuator("shoulder_servo").ctrl[0] = shoulder
    data.actuator("elbow_servo").ctrl[0] = elbow
    print(f"目标 ({TARGET_X:.3f}, {TARGET_Y:.3f}) m")
    print(f"逆运动学求出的肩角 {math.degrees(shoulder):.2f}°，肘角 {math.degrees(elbow):.2f}°")
    show_motion(model, data, print_result)


if __name__ == "__main__":
    main()
