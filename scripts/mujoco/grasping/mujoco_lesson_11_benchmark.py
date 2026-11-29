## @file mujoco_lesson_11_benchmark.py
# @brief 以配对开场评估滑轨夹爪在两种放置偏移下的表现。

"""固定种子，复用同一组开场对照两种放置设置，并导出逐回合结果。"""

import csv
import random
from pathlib import Path

import mujoco

if __package__:
    from .mujoco_lesson_08_grasp import MODEL_PATH, run_episode
else:
    from mujoco_lesson_08_grasp import MODEL_PATH, run_episode


SEED = 42
PAIRS = 5
CONDITIONS = {"baseline": 0.0, "biased_drop": 0.10}
OUTPUT_PATH = Path(__file__).with_name("benchmark_results.csv")


## @brief 对每个随机开场执行两种抓放条件，并写入逐回合指标。
# @param output_path 接收配对结果的 CSV 路径。
def main(output_path=OUTPUT_PATH):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    rng = random.Random(SEED)
    rows = []
    for pair in range(1, PAIRS + 1):
        # 每组为两个条件分配同一个初始方块位置。
        start_offset = rng.uniform(-0.025, 0.025)
        for condition, drop_offset in CONDITIONS.items():
            result = run_episode(
                model, data, lambda: True,
                start_offset=start_offset, drop_offset=drop_offset, verbose=False,
            )
            rows.append({
                "seed": SEED,
                "pair": pair,
                "condition": condition,
                "start_offset_m": start_offset,
                "drop_offset_m": drop_offset,
                **result,
            })

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for condition in CONDITIONS:
        successes = sum(row["success"] for row in rows if row["condition"] == condition)
        print(f"{condition}: {successes}/{PAIRS} 成功")
    print(f"逐回合指标 {output_path}")


if __name__ == "__main__":
    main()
