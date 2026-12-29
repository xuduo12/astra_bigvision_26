"""trace 离线回放最终评估（tuned profile, aim_mode=njust vs 旧 trace tx_yaw）。

真值：pixel（bbox 中心 → 世界方位，与 PnP 方位差 std≈0.01°），相邻帧插值。
命令的预期弹着时刻：t + horizon（njust: age + fly_time；旧: trace 的 yaw_horizon_ms）。
运行：cd F:/astra/code/6/gimbal/sp25_port && python -m sp25_port.replay
"""
from __future__ import annotations

import os
import sys

import numpy as np

from .evalkit import (Dataset, fmt_stats, old_baseline_records, segment_masks, stats)
from .pipeline import Pipeline
from .run_tuning import TRACES, run_aim, tracker_cache
from .tuned import apply as apply_tuned
from .types import BLUE

WINDOWS = ["all", "before spin", "move_start 0-0.3", "move_start 0.3-0.8",
           "spin_start 0-0.3", "spin_start 0.3-0.8", "spin_start 0.8-3", "spin 3+"]


def main():
    names = sys.argv[1:] if len(sys.argv) > 1 else ["064400", "064452"]
    apply_tuned("tuned")
    for n in names:
        ds = Dataset(TRACES[n], n, truth_source="pixel")
        cache = tracker_cache(ds)
        masks = segment_masks(ds)
        old = old_baseline_records(ds)
        rec = run_aim(ds, cache, Pipeline(aim_mode="njust", enemy_color=BLUE))
        print(f"==== trace {n}  frames={len(ds.frames)}  spin_start={ds.spin_start_time()}  "
              f"move_start={ds.move_start_time()}")
        for nm in WINDOWS:
            if nm not in masks:
                continue
            m = masks[nm]
            print("  ", fmt_stats("NEW " + nm, stats(rec["err"], m & rec["ctrl"])))
            print("  ", fmt_stats("OLD " + nm, stats(old["err"], m & old["ctrl"])))


if __name__ == "__main__":
    main()
