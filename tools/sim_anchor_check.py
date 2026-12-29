#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sim-only 核对工具（P0-3）：simfire.SimFireEngine.anchor_motion 的符号/静态判定离线验证。

用法（Bruce 上，仓库根目录）：
  /opt/autoaim-gpu-venv/bin/python tools/sim_anchor_check.py --selftest
  /opt/autoaim-gpu-venv/bin/python tools/sim_anchor_check.py --trace /tmp/xxx.jsonl --t0 10 --t1 20

--selftest：合成观测序列（已知真值 +540 / -540 / 静止 4 板），核对锚定恢复的 ω 符号、
  方向与锚定后板位姿误差；--trace：真实 trace 的观测 yaw 序列（yaw_raw/pose_ok）锚定，
  输出 ω_obs/direction/static 并与 yaw_raw 线性趋势方向交叉核对。
不读取也不修改任何 live 文件；仅调用 autoaim.simfire 离线判定。全部为 sim 数值。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from autoaim.simfire import SimFireConfig, SimFireEngine  # noqa: E402


def _obs_from_center(eng, center, dist_m):
    d = np.asarray(center, float) - eng.pivot
    yaw = math.degrees(math.atan2(-d[0], d[1]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    dist = float(np.linalg.norm(d)) - float(eng.cfg.cam_offset_m) - 0.0
    return yaw, pitch, dist


def selftest() -> int:
    ok = True
    cases = [("spin+540", 540.0, 0.0), ("spin-540", -540.0, 0.0),
             ("static4(default540)", 540.0, 0.0)]
    for name, cfg_spin, _ in cases:
        if name.startswith("static"):
            truth = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=0.0,
                                                n_plates=4), t0_wall=100.0)
        else:
            truth = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=cfg_spin,
                                                n_plates=4), t0_wall=100.0)
        obs = []
        for k in range(100):
            tau = 0.02 * k
            c = truth.plate_state_at(tau)["plates"][0]["center"]
            y, p, d = _obs_from_center(truth, c, 3.0)
            obs.append({"t": tau, "yaw_deg": y, "pitch_deg": p, "distance_m": d})
        eng = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=cfg_spin,
                                          n_plates=4), t0_wall=100.0)
        rep = eng.anchor_motion(obs, source="selftest:" + name)
        # 锚定后与真值板位姿在 t=1.5 处比较（仅当运动一致时有意义）
        err = None
        if rep.get("applied"):
            c_eng = eng.plate_state_at(1.5)["plates"][0]["center"]
            c_tr = truth.plate_state_at(1.5)["plates"][0]["center"]
            # 4 板时段对齐：取最近板心（周期 90°）
            best = min(float(np.linalg.norm(
                eng.plate_state_at(1.5)["plates"][k]["center"] - c_tr)) for k in range(4))
            err = best * 1000.0
        want_dir = 0 if name.startswith("static") else (1 if cfg_spin > 0 else -1)
        good = bool(rep.get("applied")) and rep.get("direction") == want_dir and \
            (rep.get("static") if want_dir == 0 else (not rep.get("static"))) and \
            (err is not None and err < 3.0)
        ok = ok and good
        print(f"[selftest] {name:22s} applied={rep.get('applied')} omega={rep.get('omega_dps')} "
              f"dir={rep.get('direction')} static={rep.get('static')} rms={rep.get('fit_rms_deg')} "
              f"pose_err_mm={None if err is None else round(err, 3)} -> {'PASS' if good else 'FAIL'}")
    # 默认不调用则行为不变（motion_anchored=False，ω 仍为配置值）
    e = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=540.0, n_plates=4),
                      t0_wall=100.0)
    unchanged = (e.motion_anchored is False) and abs(float(e.base_motion.omega_dps) - 540.0) < 1e-9
    ok = ok and unchanged
    print(f"[selftest] default-off unchanged: {'PASS' if unchanged else 'FAIL'}")
    return 0 if ok else 1


def trace_check(path: str, t0: float, t1: float, distance_m: float, azimuth_deg: float) -> int:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("type") not in (None, "frame"):
                continue
            if not r.get("pose_ok") or r.get("yaw_raw") is None:
                continue
            tt = r.get("t")
            if tt is None and r.get("wall") is not None:
                tt = r["wall"]
            if tt is None or tt < t0 or tt > t1:
                continue
            rows.append(r)
    if not rows:
        print("no frames in window")
        return 1
    # 真实 trace 的 t 为相对会话起点的秒；直接作为相对引擎时间喂入
    obs = []
    for r in rows:
        ob = {"t": float(r["t"]) if r.get("t") is not None else float(r["wall"]),
              "yaw_deg": float(r["yaw_raw"])}
        if r.get("distance_m") is not None:
            ob["distance_m"] = float(r["distance_m"])
        obs.append(ob)
    cfg = SimFireConfig(plate="small", distance_m=distance_m, azimuth_deg=azimuth_deg, spin_dps=540.0, n_plates=4)
    eng = SimFireEngine(cfg, t0_wall=0.0)
    rep = eng.anchor_motion(obs, source=os.path.basename(path))
    t = np.array([o["t"] for o in obs], float)
    y = np.array([o["yaw_deg"] for o in obs], float)
    # yaw_raw 简单线性趋势（去均值最小二乘）作方向交叉核对
    k = float(np.polyfit(t - t.mean(), y, 1)[0]) if len(t) > 2 else 0.0
    # 也核对默认引擎（未锚定）的板朝向范围
    print(json.dumps({"window_s": [t0, t1], "n_frames": len(rows),
                      "yaw_range_deg": round(float(y.max() - y.min()), 4),
                      "yaw_trend_dps": round(k, 3),
                      "anchor": rep}, ensure_ascii=False, indent=1))
    if not rep.get("applied"):
        return 1
    dir_yaw = 1 if k > 0.01 else (-1 if k < -0.01 else 0)
    agree = (rep.get("direction") == dir_yaw) or (rep.get("static") and abs(k) < 1.0)
    print(f"[trace] anchor_direction={rep.get('direction')} yaw_trend={k:+.4f} deg/s "
          f"-> {'PASS' if agree else 'FAIL'}")
    return 0 if agree else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--distance", type=float, default=3.0)
    ap.add_argument("--azimuth", type=float, default=0.0)
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.trace:
        rc |= trace_check(a.trace, a.t0, a.t1, a.distance, a.azimuth)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
