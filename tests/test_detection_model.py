#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检测模型单测（docs/plan/LEAGUE_SIM_SPEC_20261221.md §3 冻结接口）。

覆盖：
1) 物理单调性：blur↑ -> p_det↓；mean↓ -> p_det↓；exposure↑ -> blur_px↑；角点噪声随模糊单调不减；
2) 4 组实测条件复现：用 fit_detection_model.py 标定出的代表几何点，模型 p_det 与
   "目标在视场内实测检出率"偏差 <= 8 个百分点（目标值写死，防止代码/报告/JSON 三方漂移）；
3) 确定性：同 rng seed 两次 sample_detected 逐位一致；predict 的 jitter 也一致；
4) 角点噪声范围：[c0, sigma_px_max]，且 blur_ratio=0 时 == c0；
5) default_params() 与 docs/analysis/league/detection_model_params.json 完全一致。

写法与 tests/test_all.py 一致：每项 [PASS]/[FAIL]，失败退出非零，可独立运行：
    cd deploy/autoaim_competition
    /Users/yuefeng/.pyenv/shims/python3.11 tests/test_detection_model.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)              # deploy/autoaim_competition
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog
from autoaim.detection_model import DetectionModel, FrameGeom, default_params

LOG = None

FX = 1301.3619
PLATE_W = 0.133797            # m，小装甲板宽（config/competition_live.yaml）
PLATE_H = 0.052081
CALIB_JSON = os.path.join(REPO, "docs", "analysis", "league", "detection_model_params.json")

# ---------------------------------------------------------------------------
# 4 组实测条件（fit_detection_model.py 的 "代表几何点"：在视场秒样本按帧数加权中位）。
# 目标 = "目标在视场内"的实测检出率：连续在视场秒段两端累计命中数相减（telescoping）；
# dynamic 组没有连续秒段（只有 2 个可算 ω 的在视场秒），退化估计，标定报告里标【待核】。
# 复核命令：python3 tools/fit_detection_model.py（JSON conditions 字段）
# ---------------------------------------------------------------------------
CONDITIONS = [
    # name,      曝光s,   mean, 距离m, ω(°/s), 实测在视场 p_det（写死）
    ("static",   0.080, 161.0, 2.97,  0.01, 1.0000),   # 80ms 固定, 3m 静止靶, 100% (728 帧)
    ("highfps",  0.020,  29.0, 3.16,  4.48, 0.9715),   # 20ms@50fps, 3m 小陀螺, 补光 (620 帧)
    ("balanced", 0.020,  30.0, 3.23,  2.79, 1.0000),   # 20ms@50fps, 3m 小陀螺, 无补光 (85 帧)
    ("dynamic",  0.060,  86.0, 2.99, 37.73, 0.5967),   # 自适应 60ms, 3m 运动靶 (15 帧, 欠约束)
]
TOLERANCE = 0.08             # 8 个百分点（任务验收线）


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def geom(exposure_s, mean, dist_m, omega_dps, fx=FX, plate_w=PLATE_W, plate_h=PLATE_H):
    """按条件代表值构造 FrameGeom（角点仅占位；predict 只用几何量）。"""
    omega = math.radians(float(omega_dps))
    return FrameGeom(corners_px=np.zeros((4, 2), np.float32),
                     distance_m=float(dist_m),
                     plate_w_px=fx * plate_w / float(dist_m),
                     plate_h_px=fx * plate_h / float(dist_m),
                     v_perp_mps=float(dist_m) * omega,
                     omega_radps=omega,
                     mean=float(mean), exposure_s=float(exposure_s), fx=fx)


# ---------------------------------------------------------------------------
def test_monotonicity(model):
    # 1) blur↑ -> p_det↓（固定亮度/曝光/距离，只加横向速度）
    pv = []
    for vperp in (0.0, 0.5, 1.0, 2.0, 4.0):
        g = geom(0.02, 160.0, 3.0, 0.0)
        g.v_perp_mps = vperp
        pv.append(model.predict(g, None).p_det)
    ok = all(pv[i] > pv[i + 1] for i in range(len(pv) - 1))
    check("单调性：v_perp↑ -> p_det↓", ok,
          " ".join(f"{p:.3f}" for p in pv))

    # 2) 模糊（旋转项）↑ -> p_det↓：只加板旋转角速度
    pw = []
    for omega_dps in (0.0, 20.0, 60.0, 120.0, 240.0):
        pw.append(model.predict(geom(0.02, 160.0, 3.0, omega_dps), None).p_det)
    ok = all(pw[i] > pw[i + 1] for i in range(len(pw) - 1))
    check("单调性：omega↑ -> p_det↓", ok, " ".join(f"{p:.3f}" for p in pw))

    # 3) mean↓ -> p_det↓（固定中等模糊，避免落在 sigmoid 饱和区）
    pmeans = []
    for mean in (160.0, 100.0, 60.0, 41.0, 30.0):
        g = geom(0.02, mean, 3.0, 0.0)
        g.v_perp_mps = 4.7                    # blur_ratio≈0.70（不落在 sigmoid 饱和区）
        pmeans.append(model.predict(g, None).p_det)
    ok = all(pmeans[i] > pmeans[i + 1] for i in range(len(pmeans) - 1))
    check("单调性：mean↓ -> p_det↓", ok, " ".join(f"{p:.4f}" for p in pmeans))

    # 4) exposure↑ -> blur_px↑（同一几何：曝光越长，曝光内位移越大）
    blurs = []
    for exp in (0.01, 0.02, 0.04, 0.065, 0.08):
        g = geom(exp, 160.0, 3.0, 0.0)
        g.v_perp_mps = 1.0
        blurs.append(model.blur_px(g))
    ok = all(blurs[i] < blurs[i + 1] for i in range(len(blurs) - 1))
    check("单调性：exposure↑ -> blur_px↑", ok, " ".join(f"{b:.2f}px" for b in blurs))

    # 5) 极端外推行为：亮+零模糊 >=0.98；亮+超大模糊 <0.2
    hi = model.predict(geom(0.001, 160.0, 3.0, 0.0), None).p_det
    g = geom(0.08, 160.0, 3.0, 0.0)
    g.v_perp_mps = 4.0
    lo = model.predict(g, None).p_det
    check("量级：亮静止 p_det>=0.98 且超大模糊 p_det<0.2", hi >= 0.98 and lo < 0.2,
          f"hi={hi:.3f} lo={lo:.3f}")


def test_conditions(model):
    """4 组实测条件复现：代表几何点 vs 写死的在视场实测目标（|Δ|<=8pp）。"""
    worst = 0.0
    all_ok = True
    for name, exp, mean, dist, omega_dps, target in CONDITIONS:
        g = geom(exp, mean, dist, omega_dps)
        p = model.predict(g, None).p_det
        resid = p - target
        worst = max(worst, abs(resid))
        ok = abs(resid) <= TOLERANCE
        all_ok = all_ok and ok
        check(f"条件复现：{name} p_det={p:.3f} vs 实测 {target:.4f}", ok,
              f"残差 {100 * resid:+.1f}pp（容差 ±{100 * TOLERANCE:.0f}pp；"
              f"{exp * 1000:.0f}ms mean={mean:.0f} {dist:.2f}m ω={omega_dps:.2f}°/s）")
    check("条件复现：最大残差 <= 8pp", worst <= TOLERANCE, f"max={100 * worst:.1f}pp")


def test_noise_determinism(model):
    # 角点噪声范围 + 随 blur_ratio 单调不减
    p = model.p
    sigmas = []
    for ratio_scale in (0.0, 0.5, 1.0, 2.0, 8.0):
        g = geom(0.02, 160.0, 3.0, 0.0)
        # 用 v_perp 制造 blur_ratio: ratio = v*T/W（dist 抵消）
        g.v_perp_mps = ratio_scale * PLATE_W / 0.02
        out = model.predict(g, None)
        sigmas.append(out.corner_sigma_px)
    in_range = all(p.c0 - 1e-9 <= s <= p.sigma_px_max + 1e-9 for s in sigmas)
    mono = all(sigmas[i] <= sigmas[i + 1] + 1e-12 for i in range(len(sigmas) - 1))
    check("角点噪声 ∈ [c0, sigma_px_max]", in_range,
          f"c0={p.c0:.3f} sigma_max={p.sigma_px_max:.1f} " +
          " ".join(f"{s:.3f}" for s in sigmas))
    check("角点噪声随 blur_ratio 单调不减", mono and sigmas[0] == p.c0,
          " ".join(f"{s:.3f}" for s in sigmas))

    # 同 seed -> sample_detected 逐位一致（bool + 4x2 角点）
    g = geom(0.02, 30.0, 3.2, 4.5)
    g.corners_px = np.array([[10.0, 20.0], [60.0, 20.0], [60.0, 40.0], [10.0, 40.0]],
                            np.float32)
    r1, c1 = model.sample_detected(g, np.random.default_rng(20261222))
    r2, c2 = model.sample_detected(g, np.random.default_rng(20261222))
    check("确定性：同 rng seed sample_detected 逐位一致",
          bool(r1) == bool(r2) and np.array_equal(c1, c2),
          f"det={r1}/{r2} corners={c1.ravel()[:2].tolist()}")

    # predict 的 jitter 也确定（同 seed）
    j1 = model.predict(g, np.random.default_rng(7)).jitter_s
    j2 = model.predict(g, np.random.default_rng(7)).jitter_s
    check("确定性：同 rng seed jitter 一致", j1 == j2, f"jitter={j1:.6f}s")

    # 未检出占位形状/类型：构造 p_det 极低（高模糊+暗）的帧
    found_any = False
    for seed in range(20):
        ok, corners = model.sample_detected(
            geom(0.08, 25.0, 3.0, 240.0), np.random.default_rng(seed))
        if not ok:
            found_any = True
            check("未检出时角点为 (4,2) 零占位",
                  corners.shape == (4, 2) and not corners.any(), f"seed={seed}")
            break
    if not found_any:
        check("未检出时角点为 (4,2) 零占位", False, "20 个 seed 仍全检出（低 p 构造失败）")


def test_params_json(model):
    """default_params() 必须与标定 JSON 完全一致（防止报告/代码两套参数）。"""
    if not os.path.exists(CALIB_JSON):
        check("标定 JSON 存在", False,
              f"缺 {CALIB_JSON}；先跑 tools/fit_detection_model.py")
        return
    with open(CALIB_JSON, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    jp = payload.get("params", {})
    dp = default_params()
    keys = ["a0", "a1", "blur_cap", "a2", "bright_lo", "bright_hi",
            "c0", "c1", "t_infer_s", "jitter_s", "sigma_px_max"]
    bad = []
    for k in keys:
        got = getattr(dp, k, None)
        want = jp.get(k)
        if got is None or want is None or abs(float(got) - float(want)) > 1e-12:
            bad.append(f"{k}: default={got} json={want}")
    check("default_params() 与标定 JSON 一致", not bad,
          "全部 {} 个字段一致".format(len(keys)) if not bad else "; ".join(bad))
    check("标定 JSON schema 正确", payload.get("schema") == "detection_model_calibration/v1",
          str(payload.get("schema")))
    check("default_params() 是独立对象（非共享常量）",
          default_params() is not default_params())


def main():
    global LOG
    LOG = TestLog("test_detection_model")
    try:
        model = DetectionModel()
        print(f"params: {model.p}")
        test_monotonicity(model)
        test_conditions(model)
        test_noise_determinism(model)
        test_params_json(model)
    finally:
        pass
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())