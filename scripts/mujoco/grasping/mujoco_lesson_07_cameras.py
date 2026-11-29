## @file mujoco_lesson_07_cameras.py
# @brief 在固定物理状态下对照俯视相机和夹爪相机。

"""在同一物理状态上比较固定相机和夹爪相机，只移动固定相机。"""

import os
from pathlib import Path

# 设置项目使用的离屏后端，再导入 MuJoCo。
os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image


MODEL_PATH = Path(__file__).with_name("pick_and_place.xml")
OUTPUT_PATH = MODEL_PATH.with_name("camera_preview.png")
OVERHEAD_X_OFFSET = 0.08  # 只移动固定相机的世界 X 坐标，单位米。
WIDTH, HEIGHT = 360, 270
CAMERAS = ("overhead", "gripper_camera")


## @brief 按相机配置顺序渲染当前仿真状态。
# @param renderer 已初始化的 MuJoCo 离屏渲染器。
# @param data 与模型配套的 MuJoCo 状态。
# @return 各相机的 RGB 图像，顺序与 CAMERAS 一致。
def capture(renderer, data):
    images = []
    for name in CAMERAS:
        renderer.update_scene(data, camera=name)
        images.append(renderer.render())
    return images


## @brief 导出移动俯视相机前后的双相机对照图，并报告像素变化。
# @param output_path 输出对照图路径。
def main(output_path=OUTPUT_PATH):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    original_state = data.qpos.copy()

    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        before = capture(renderer, data)
        # 移动相机后刷新派生位姿，全程处在 t=0。
        model.camera("overhead").pos[0] += OVERHEAD_X_OFFSET
        mujoco.mj_forward(model, data)
        after = capture(renderer, data)

    preview = Image.new("RGB", (2 * WIDTH, 2 * HEIGHT))
    for row, images in enumerate((before, after)):
        for column, pixels in enumerate(images):
            preview.paste(Image.fromarray(pixels), (column * WIDTH, row * HEIGHT))
    preview.save(output_path)

    for name, old, new in zip(CAMERAS, before, after):
        changed = np.count_nonzero(np.any(old != new, axis=2))
        print(f"{name}: RGB {old.shape}，改变的像素占 {changed / (WIDTH * HEIGHT):.1%}")
    print(f"qpos 相同={np.array_equal(original_state, data.qpos)}，time={data.time:.3f} s")
    print(f"图片路径 {output_path}")


if __name__ == "__main__":
    main()
