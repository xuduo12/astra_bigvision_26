"""离线调参/对照脚本（trace_064400 调，trace_064452 验证）。

用法：cd F:/astra/code/6/gimbal/sp25_port && python -m sp25_port.run_tuning [mode]
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

from .adapter import _IdentitySolver
from .evalkit import (Dataset, eval_pipeline, fmt_stats, old_baseline_records,
                      recs_to_arrays, segment_masks, stats)
from .pipeline import Pipeline
from .tracker import Tracker
from .types import BLUE

HERE = os.path.dirname(os.path.abspath(__file__))
TRACES = {
    "064400": os.path.join(HERE, "..", "..", "backup", "20261228_vision_full",
                           "snapshots", "0645_traces", "trace_064400.jsonl"),
    "064452": os.path.join(HERE, "..", "..", "backup", "20261228_vision_full",
                           "snapshots", "0645_traces", "trace_064452.jsonl"),
}


def tracker_cache(ds: Dataset):
    tr = Tracker(enemy_color=BLUE, img_center=(320.0, 320.0))
    tr.set_solver(_IdentitySolver())
    obs_all = ds.get_obs()
    out = []
    sid = 0
    last_obj = None
    for k, fr in enumerate(ds.frames):
        tgt = tr.track(obs_all[k], float(ds.ts[k]))
        if tr.target is not last_obj:
            sid += 1
            last_obj = tr.target
        tc = tr.target.copy() if (tgt and tr.target is not None) else None
        out.append((float(ds.ts[k]), float(ds.ages[k]), float(ds.gy[k]), tc, sid))
    return out


def run_aim(ds: Dataset, cache, pipe: Pipeline):
    recs = []
    last_sid = None
    for (t, age, gy, tgt, sid) in cache:
        pipe._update_cap(t, gy)
        if tgt is None:
            recs.append({"t": t, "ctrl": False, "err": np.nan, "yaw": np.nan, "h": np.nan,
                         "pre_aim": False, "degraded": False})
            continue
        if sid != last_sid:
            pipe.last_idx = -1
            pipe._last_target = tgt
            last_sid = sid
        future = t + age + pipe.delay_s
        if pipe.aim_mode == "sp25":
            out = pipe._step_sp25(tgt, t, future)
        elif pipe.aim_mode == "nearest":
            out = pipe._step_nearest(tgt, t, future)
        else:
            out = pipe._step_njust(tgt, t, future)
        if not out.get("control"):
            recs.append({"t": t, "ctrl": False, "err": np.nan, "yaw": np.nan, "h": np.nan,
                         "pre_aim": False, "degraded": False})
            continue
        tq = t + float(out["horizon_s"])
        e = ds.nearest_plate_err(tq, float(out["yaw_deg"]))
        recs.append({"t": t, "ctrl": True, "err": (np.nan if e is None else e),
                     "yaw": out["yaw_deg"], "h": out["horizon_s"],
                     "pre_aim": bool(out.get("pre_aim", False)),
                     "degraded": bool(out.get("degraded", False))})
    return recs_to_arrays(recs)


def report(ds: Dataset, rec: dict, title: str):
    print("---", title)
    masks = segment_masks(ds)
    for nm in ["all", "before spin", "move_start 0-0.3", "move_start 0.3-0.8",
               "spin_start 0-0.3", "spin_start 0.3-0.8", "spin_start 0.8-3", "spin 3+"]:
        if nm not in masks:
            continue
        m = masks[nm] & rec["ctrl"]
        s = stats(rec["err"], m)
        print("   ", fmt_stats(nm, s))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    ds40 = Dataset(TRACES["064400"], "064400")
    ds52 = Dataset(TRACES["064452"], "064452")
    c40 = None
    c52 = None

    if mode == "baseline":
        for ds, c in ((ds40, c40), (ds52, c52)):
            print("==== trace", ds.name, " frames", len(ds.frames), "spin_start", ds.spin_start_time(),
                  "move_start", ds.move_start_time())
            old = old_baseline_records(ds)
            report(ds, old, "OLD tx_yaw")
            c = tracker_cache(ds)
            for aim_mode in ("sp25", "nearest", "njust"):
                pipe = Pipeline(aim_mode=aim_mode, enemy_color=BLUE)
                rec = run_aim(ds, c, pipe)
                report(ds, rec, f"NEW {aim_mode}")
                if aim_mode == "sp25":
                    pipe2 = Pipeline(aim_mode="sp25", enemy_color=BLUE, use_true_spin_branch=True)
                    rec2 = run_aim(ds, c, pipe2)
                    report(ds, rec2, "NEW sp25 true_spin_branch")
    elif mode in ("delay", "offset"):
        key = "delay" if mode == "delay" else "offset"
        vals = (-0.03, -0.015, 0.0, 0.015, 0.03, 0.05, 0.08) if key == "delay" else \
               (-0.8, -0.4, -0.2, 0.0, 0.2, 0.4, 0.8)
        for ds in (ds40, ds52):
            c = tracker_cache(ds)
            masks = segment_masks(ds)
            print("==== trace", ds.name)
            for am in ("sp25", "njust"):
                for v in vals:
                    kw = {"delay_s": v} if key == "delay" else {"yaw_offset_deg": v}
                    pipe = Pipeline(aim_mode=am, enemy_color=BLUE, **kw)
                    rec = run_aim(ds, c, pipe)
                    s = stats(rec["err"], rec["ctrl"])
                    m_ss = masks.get("spin_start 0-0.3", np.zeros(len(ds.ts), bool)) & rec["ctrl"]
                    m_ss2 = masks.get("spin_start 0.3-0.8", np.zeros(len(ds.ts), bool)) & rec["ctrl"]
                    m_st = masks.get("spin 3+", np.zeros(len(ds.ts), bool)) & rec["ctrl"]
                    s1 = stats(rec["err"], m_ss)
                    s2 = stats(rec["err"], m_ss2)
                    s3 = stats(rec["err"], m_st)
                    f = lambda q: "%.2f/%.2f" % (q["med"], q["p90"]) if q else "  -  "
                    print("  %-5s %s=%+.3f  all %s  sp0-0.3 %s  sp0.3-0.8 %s  spin3+ %s" % (
                        am, key, v, f(s), f(s1), f(s2), f(s3)))
    elif mode == "sign":
        # 有符号误差（看偏置方向）
        for ds in (ds40, ds52):
            c = tracker_cache(ds)
            print("==== trace", ds.name)
            for am in ("sp25", "njust"):
                pipe = Pipeline(aim_mode=am, enemy_color=BLUE)
                rec = run_aim(ds, c, pipe)
                m = rec["ctrl"] & np.isfinite(rec["err"])
                # 最近板方位
                errs = []
                for t, y, ok in zip(rec["t"][m], rec["yaw"][m], m):
                    pass
                print("  ", am, fmt_stats("", stats(rec["err"], rec["ctrl"])))


if __name__ == "__main__":
    main()
