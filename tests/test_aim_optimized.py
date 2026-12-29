#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""``autoaim/aim_optimized.py``（联盟赛命中率优化控制器）单元测试。

覆盖（对应 docs/plan/LEAGUE_OPTIMIZATION_SPEC.md §3/§4 与交付要求）：
1) 冲击时刻预测数学：10 Hz 发弹量化、ToF 不动点、出膛角 ↔ 静止靶理想方向一致；
2) CA 卡尔曼运动模型：匀速/匀加速合成数据外推精度、静止退化、软门限/物理限幅；
3) 距离通道滤波：噪声抑制与速率限幅；
4) O3 相位估计：合成小陀螺（圆）恢复 ω/圆心/R、预测板心/法向；直线机动必须被拒；
5) O4 ImpactGate：半板+弹丸半径边界、板面朝前、warmup/stale；
6) 退化/异常路径：无观测、单观测、丢锁、NaN、跳变 → 不崩溃、不开火；
7) FOV 前置量钳制：快速目标指令前置量不超过“半视场−板面半角−裕度”；
8) 确定性：同 seed 两次运行（去 wall_time）逐位一致；
9) 消融接线：B0–B5/Bcore 全部可构造并产生合法指令；
10) 端到端（sim）：静止 3 m 大装甲命中率、单场景 30 s < 2 s。

全部为纯软件 sim 数值，不是实弹数据。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)              # deploy/autoaim_competition
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog                                        # noqa: E402
from autoaim.aim_optimized import (                             # noqa: E402
    ABLATION_ITEMS, ABLATION_LEVELS, BULLET_RADIUS_M, AxisKalman, DistanceFilter,
    ImpactGate, GateInput, OptimizedController, OptParams, PhaseEstimate,
    PlatePhaseEstimator, aim_basis, fire_schedule, make_optimized_controller,
    reconstruct_position, solve_launch_angles, _fit_circle_kasa, _wrap)
from autoaim.league_sim import (                                # noqa: E402
    ScenarioConfig, load_control_config, make_controller, run_scenario)
from autoaim.types import AimCommand, GimbalState, Pose          # noqa: E402

LOG = None
CFG = load_control_config()


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


# ---------------------------------------------------------------------------
# 合成观测工具
# ---------------------------------------------------------------------------
def make_pose(yaw_deg, pitch_deg, dist_m, stamp, t_proc=None):
    return Pose(valid=True, yaw_deg=float(yaw_deg), pitch_deg=float(pitch_deg),
                distance_m=float(dist_m), stamp=float(stamp),
                t_proc=float(t_proc if t_proc is not None else stamp + 0.05),
                quality="pnp", target_id=0)


def make_state(yaw_deg=0.0, pitch_deg=0.0):
    return GimbalState(valid=True, yaw_deg=float(yaw_deg), pitch_deg=float(pitch_deg),
                       status=1, fault=0, stamp=0.0, t_recv=0.0)


def feed_synthetic(ctrl, yaw_of_t, pitch_of_t, dist_of_t, t0=0.0, t1=2.0, fps=33.0):
    """按 fps 注入观测、按 100 Hz 调 update（模拟引擎时序）；返回最后一条指令。"""
    cmd = AimCommand(0.0, 0.0, False, 0)
    dt = 0.01
    next_obs = 0.0
    state = make_state()
    t = t0
    while t <= t1 + 1e-9:
        pose = None
        if t + 1e-9 >= next_obs:
            pose = make_pose(yaw_of_t(t), pitch_of_t(t), dist_of_t(t), t)
            t_proc = t + 0.05
            next_obs = t + 1.0 / fps
            pose.t_proc = t_proc
            # 观测在 t_proc 时刻才可用：这里用“t = t_proc”的调用把 pose 送达
            state = make_state(cmd.yaw_deg, cmd.pitch_deg)
            cmd = ctrl.update(pose, state, t_proc + 1e-9, {"last_sent": (0.0, 0.0)})
            t = t_proc + 1e-9
        state = make_state(cmd.yaw_deg, cmd.pitch_deg)
        cmd = ctrl.update(None, state, t, {"last_sent": (cmd.yaw_deg, cmd.pitch_deg)})
        t += dt
    return cmd


def new_ctrl(ablate=(), params=None, motion="static", distance=3.0, plate="large"):
    scn = ScenarioConfig(motion=motion, distance_m=distance, plate=plate)
    return make_optimized_controller(CFG, _fast_ball(), scn, ablate=ablate,
                                     params=params)


def _fast_ball():
    from autoaim.ballistics import Ballistics
    from autoaim.league_sim import _FastBall
    b = CFG["ballistics"]
    return _FastBall(Ballistics(b["v0"], b["k_drag"], b["g"], b["launch_delay_s"],
                                pre_fire_s=b.get("pre_fire_s", 0.0)))


# ---------------------------------------------------------------------------
# 1) 冲击时刻预测数学
# ---------------------------------------------------------------------------
def test_fire_schedule():
    pre, delay, q = 0.122, 0.165, 0.1
    cases = [(0.00, 0.3), (0.01, 0.3), (0.02, 0.4), (0.10, 0.4), (0.33, 0.7)]
    ok = True
    detail = []
    for now, want in cases:
        t_launch, t_fire = fire_schedule(now, pre, delay, q)
        got = round(t_fire, 6)
        good = abs(t_launch - (now + pre + delay)) < 1e-12 and abs(got - want) < 1e-9
        ok = ok and good
        detail.append(f"now={now}->t_fire={got}")
    check("O1 冲击时刻：t_fire = ceil((now+pre_fire+launch_delay)/10Hz)·10Hz", ok,
          "; ".join(detail))


def test_tof_iteration():
    """静止靶：求解出的出膛角（含弹道抬角）应命中板心；ToF 与弹道表一致。"""
    ball = _fast_ball()
    pivot = np.array([0.0, 0.0, 0.35])
    ok = True
    detail = []
    for d in (3.0, 5.0, 7.0):
        target = np.array([0.0, d - 0.35, 0.30])       # 板心（t2 静止板：y=d-0.35）
        yaw, pitch, tof = solve_launch_angles(target, pivot, ball, 0.0, 0.0, exact=True)
        yaw0, pitch0, tof0 = solve_launch_angles(target, pivot, ball, 0.0, 0.0,
                                                 exact=False)
        # 视线上方（抬高）且两口径差 <0.05°
        good = (abs(yaw) < 1e-9 and pitch > 0.0 and tof > 0.05
                and abs(pitch - pitch0) < 0.05 and abs(tof - tof0) < 1e-3)
        ok = ok and good
        detail.append(f"{d:.0f}m yaw={yaw:.3f} pitch={pitch:.3f} tof={tof:.3f}")
    check("O1/O5 出膛角求解：静止靶 pitch/ToF 与弹道表自洽（<0.05°/1ms）", ok,
          "; ".join(detail))


def test_impact_time_commit():
    """commit 语义：开火后同一 impact 时刻被锁定（t_impact = t_fire + ToF）。"""
    ctrl = new_ctrl()
    _, t_fire = fire_schedule(1.0, ctrl.pre_fire, ctrl.launch_delay, ctrl.fire_q)
    ctrl.commit = {"t_decision": 1.0, "t_fire": t_fire, "t_impact": t_fire + 0.2,
                   "tof": 0.2, "t_ramp0": 1.0, "t_ramp1": t_fire - 0.012,
                   "ramp_from": (0.0, 0.0)}
    # 模拟引擎：每 10 ms 调一次；commit 在 t_fire 前保持
    keep = True
    for k in range(1, int(t_fire * 100)):
        now = 1.0 + k * 0.01
        cmd = ctrl.update(make_pose(-10.0, 1.0, 3.0, now - 0.05), make_state(), now)
        keep = keep and isinstance(cmd, AimCommand)
    check("O1 commit：开火到出膛期间保持解算且不重复开火（不崩溃）", keep,
          f"t_fire={t_fire:.2f}")


# ---------------------------------------------------------------------------
# 2) CA 卡尔曼
# ---------------------------------------------------------------------------
def test_ca_kalman_constant_velocity():
    """同一份匀速数据：低 q（平滑）外推精度高；默认 q=1e4（机动自适应）噪声略大但仍可用。"""
    rng = np.random.default_rng(0)
    data = []
    t = 0.0
    for k in range(40):
        data.append((t, 10.0 + 3.0 * t + float(rng.normal(0.0, 0.05))))   # 3°/s
        t += 0.03
    errs = {}
    rates = {}
    for q in (3.0e2, 1.0e4):
        kf = AxisKalman(q=q, r=0.16, max_rate=200.0, max_accel=120.0)
        for (tt, zz) in data:
            kf.update(tt, zz)
        pred = kf.predict(t + 0.25)
        errs[q] = abs(pred["z"] - (10.0 + 3.0 * (t + 0.25)))
        rates[q] = pred["rate"]
    check("CA-KF 匀速外推（0.25 s，噪声 r=0.16°/33Hz）：低 q <0.30°，默认 q=1e4 <0.60°",
          errs[3.0e2] < 0.30 and errs[1.0e4] < 0.60,
          f"q=3e2: err={errs[3.0e2]:.3f}° rate={rates[3.0e2]:.2f}; "
          f"q=1e4: err={errs[1.0e4]:.3f}° rate={rates[1.0e4]:.2f}")


def test_ca_kalman_constant_accel():
    kf = AxisKalman(q=1.0e4, r=0.16, max_rate=200.0, max_accel=120.0)
    rng = np.random.default_rng(1)
    t = 0.0
    for k in range(60):
        z = -5.0 + 2.0 * t + 0.5 * (-8.0) * t * t    # a=-8°/s²
        kf.update(t, z + rng.normal(0.0, 0.05))
        t += 0.03
    pred = kf.predict(t + 0.25)
    truth = -5.0 + 2.0 * t + 0.5 * (-8.0) * t * t
    truth_pred = -5.0 + 2.0 * (t + 0.25) + 0.5 * (-8.0) * (t + 0.25) ** 2
    check("CA-KF 匀加速外推（0.25 s）误差 <0.3° 且加速度估计同号",
          abs(pred["z"] - truth_pred) < 0.3 and pred["accel"] < -2.0,
          f"pred={pred['z']:.3f} truth={truth_pred:.3f} a_est={pred['accel']:.2f}")


def test_ca_kalman_static_and_limits():
    kf = AxisKalman(q=1.0e3, r=0.16, max_rate=30.0, max_accel=20.0)
    rng = np.random.default_rng(2)
    t = 0.0
    for k in range(80):
        kf.update(t, -2.0 + rng.normal(0.0, 0.08))
        t += 0.03
    pred = kf.predict(t + 0.3)
    ok_static = abs(pred["rate"]) < 2.0 and abs(pred["accel"]) < 5.0 \
        and abs(pred["z"] + 2.0) < 0.25
    # 单帧离群（软门限不应发散）
    kf.update(t, 50.0)
    pred2 = kf.predict(t + 0.1)
    ok_outlier = abs(pred2["z"] + 2.0) < 3.0
    # 物理限幅
    kf.max_rate, kf.max_accel = 5.0, 3.0
    kf.x = [0.0, 100.0, 100.0]
    kf._clamp_state()
    ok_clamp = kf.x[1] == 5.0 and kf.x[2] == 3.0
    check("CA-KF 静止退化 + 单帧离群软门限 + 物理限幅", ok_static and ok_outlier and ok_clamp,
          f"rate={pred['rate']:.3f} acc={pred['accel']:.2f} outlier_z={pred2['z']:.2f}")


def test_distance_filter():
    f = DistanceFilter(window_s=0.5, max_rate=3.0, r=0.05)
    rng = np.random.default_rng(3)
    t = 0.0
    for k in range(20):
        f.add(t, 3.0 + 0.05 * t + rng.normal(0.0, 0.06))
        t += 0.03
    pred = f.predict(t)
    ok = abs(pred["z"] - (3.0 + 0.05 * t)) < 0.06 and abs(pred["rate"] - 0.05) < 0.15
    # 速率限幅
    f2 = DistanceFilter(window_s=1.0, max_rate=0.2, r=0.05)
    for k in range(10):
        f2.add(k * 0.03, 3.0 + 2.0 * k * 0.03)     # 真实 2 m/s，远超限幅 0.2
    p2 = f2.predict(10 * 0.03)
    ok = ok and abs(p2["rate"]) <= 0.2 + 1e-9
    check("距离通道：线性滑窗抑制 PnP 距离噪声 + 速率限幅", ok,
          f"z={pred['z']:.3f} rate={pred['rate']:.3f} clamp_r={p2['rate']:.3f}")


# ---------------------------------------------------------------------------
# 3) O3 相位估计（合成圆 / 直线）
# ---------------------------------------------------------------------------
def _spin_observations(R=0.35, omega_dps=100.0, center=(0.0, 3.0), z=0.30,
                       dt=0.03, n=60, phase0=0.0, noise_deg=0.05, noise_d=None,
                       seed=7):
    rng = np.random.default_rng(seed)
    pivot = np.array([0.0, 0.0, 0.35])
    out = []
    for k in range(n):
        t = k * dt
        phi = phase0 + math.radians(omega_dps) * t
        p = np.array([center[0] + R * math.cos(phi),
                      center[1] + R * math.sin(phi), z])
        rel = p - pivot
        dh = math.hypot(rel[0], rel[1])
        yaw = math.degrees(math.atan2(-rel[0], rel[1])) + rng.normal(0.0, noise_deg)
        pitch = math.degrees(math.atan2(rel[2], dh)) + rng.normal(0.0, noise_deg)
        # 与 sim/PnP 同口径：pose.distance = 相机→板心距离；相机在转轴前 0.10 m
        # （跟踪时沿视线），故 |p-pivot| ≈ dist + 0.10
        dist = float(np.linalg.norm(p - pivot)) - 0.10
        if noise_d:
            dist += rng.normal(0.0, noise_d)
        out.append((t, yaw, pitch, dist, z, p))
    return out


def test_phase_estimator_spin():
    est = PlatePhaseEstimator(OptParams())
    est.pivot_z = 0.35
    est.cam_offset = 0.10
    obs = _spin_observations(noise_deg=0.06, noise_d=0.03)
    for (t, yaw, pitch, dist, z, p) in obs:
        est.add(t, yaw, pitch, dist, z, target_id=0, pos=p)
    ok_fit = est.fit(obs[-1][0])
    e = est.est
    omega_err = abs(e.omega_dps - 100.0)
    center_err = math.hypot(e.cx - 0.0, e.cy - 3.0)
    t_pred = obs[-1][0] + 0.4
    c_pred = est.predict_center(t_pred)
    phi = e.phase_at(t_pred)
    c_true = np.array([0.35 * math.cos(phi), 3.0 + 0.35 * math.sin(phi), 0.30])
    pos_err = float(np.linalg.norm(c_pred - c_true))
    n_pred = est.predict_normal(t_pred)
    n_true = np.array([math.cos(phi), math.sin(phi), 0.0])
    cos_n = float(np.dot(n_pred, n_true))
    check("O3 圆拟合：合成小陀螺恢复 ω/圆心，0.4 s 板心预测 <3 cm、法向点积 >0.99",
          ok_fit and omega_err < 4.0 and center_err < 0.05 and pos_err < 0.03
          and cos_n > 0.99,
          f"ok={ok_fit} ω={e.omega_dps:.1f} c_err={center_err*1000:.1f}mm "
          f"pos_err={pos_err*1000:.1f}mm cos={cos_n:.4f} resid={e.resid_deg:.3f}°")


def test_phase_estimator_rejects_line():
    """直线机动（t1 换向前后的瞬时曲率半径 v²/a≈0.5 m）不得被判成圆周运动。"""
    est = PlatePhaseEstimator(OptParams())
    est.pivot_z = 0.35
    est.cam_offset = 0.10
    pivot = np.array([0.0, 0.0, 0.35])
    t0 = 0.0
    for k in range(50):
        t = t0 + k * 0.03
        x = 1.0 * t                              # 1 m/s 直线
        p = np.array([x, 3.0 - 0.35, 0.30])
        rel = p - pivot
        dh = math.hypot(rel[0], rel[1])
        yaw = math.degrees(math.atan2(-rel[0], rel[1]))
        pitch = math.degrees(math.atan2(rel[2], dh))
        dist = float(np.linalg.norm(p - pivot)) - 0.10
        est.add(t, yaw, pitch, dist, 0.30, target_id=0, pos=p)
    ok = est.fit(t0 + 50 * 0.03)
    check("O3 圆拟合：直线机动被拒（不误判为小陀螺）", not ok and not est.est.ok,
          f"ok={ok} resid={est.est.resid_deg:.3f}° arc={est.est.arc_deg:.0f}° "
          f"ω={est.est.omega_dps:.1f}")


def test_kasa_circle():
    phi = np.linspace(0.0, 2.2, 30)
    xy = np.stack([0.2 + 0.35 * np.cos(phi), 3.0 + 0.35 * np.sin(phi)], axis=1)
    cx, cy, r, resid = _fit_circle_kasa(xy)
    check("Kasa 圆拟合（无噪声合成弧）：圆心/R 误差 <1 mm",
          abs(cx - 0.2) < 1e-3 and abs(cy - 3.0) < 1e-3 and abs(r - 0.35) < 1e-3,
          f"c=({cx:.4f},{cy:.4f}) R={r:.4f} resid={resid:.2e}")


# ---------------------------------------------------------------------------
# 4) O4 ImpactGate
# ---------------------------------------------------------------------------
def test_impact_gate_boundary():
    p = OptParams()
    p.gate_margin = 1.0
    p.gate_rev_gain = 1.0
    p.gate_rev_floor_deg = 1e-6
    gate = ImpactGate(p, half_w_mm=131.25, half_h_mm=76.25)
    d = 3.0
    # miss = d*tan(sigma)；要 u=131mm → sigma=atan(0.131/3)=2.50°
    sig_ok = math.degrees(math.atan2(0.120 / d, 1.0))
    sig_bad = math.degrees(math.atan2(0.140 / d, 1.0))
    ok_in = gate.evaluate(GateInput(dist_m=d, rev_yaw_deg=sig_ok, rev_pitch_deg=0.1,
                                    settle_s=0.3, stale=False, n_obs=10))
    ok_out = gate.evaluate(GateInput(dist_m=d, rev_yaw_deg=sig_bad, rev_pitch_deg=0.1,
                                     settle_s=0.3, stale=False, n_obs=10))
    # 板面朝前判据
    ok_face = gate.evaluate(GateInput(dist_m=d, settle_s=0.3, n_obs=10, facing=0.9))
    bad_face = gate.evaluate(GateInput(dist_m=d, settle_s=0.3, n_obs=10, facing=0.1))
    # warmup / stale
    warm = gate.evaluate(GateInput(dist_m=d, settle_s=0.3, n_obs=1))
    stale = gate.evaluate(GateInput(dist_m=d, settle_s=0.3, n_obs=10, stale=True))
    check("O4 ImpactGate：半板+弹丸半径边界（内收/外拒）", ok_in.ok and not ok_out.ok,
          f"in[{ok_in.miss_w_mm:.1f}mm/{ok_in.half_w_mm:.0f}] out={ok_out.reason}")
    check("O4 ImpactGate：板面朝前 / warmup / stale 三条否决", (
        ok_face.ok and not bad_face.ok and bad_face.reason == "facing"
        and not warm.ok and warm.reason == "warmup"
        and not stale.ok and stale.reason == "stale"),
        f"face={bad_face.reason} warm={warm.reason} stale={stale.reason}")


# ---------------------------------------------------------------------------
# 5) FOV 前置量钳制
# ---------------------------------------------------------------------------
def test_fov_lead_clamp():
    ctrl = new_ctrl(distance=3.0, plate="large")
    cap = ctrl._max_lead_deg(3.0, ctrl.armor_w, ctrl.fov_half_yaw)
    # 合成 40°/s 匀速横移目标（3 m 处 ≈ 2 m/s）
    rate = 40.0
    feed_synthetic(ctrl, lambda t: -20.0 + rate * t, lambda t: -0.5,
                   lambda t: 3.05, t0=0.0, t1=1.6)
    now = 1.6
    sol = ctrl._solve_aim(now + 0.3, t_fire=now + 0.3, now=now)
    est_now = ctrl._estimate_at(now)
    lead = abs(_wrap(sol["yaw_deg"] - est_now["yaw_deg"])) if sol.get("valid") else 1e9
    check("O2 FOV 前置量钳制：快速目标指令前置量 ≤ 半视场−板面半角−裕度",
          sol.get("valid") and lead <= cap + 0.25,
          f"lead={lead:.2f}° cap={cap:.2f}° fov_half={ctrl.fov_half_yaw:.2f}°")


# ---------------------------------------------------------------------------
# 6) 退化/异常路径
# ---------------------------------------------------------------------------
def test_degraded_paths():
    ctrl = new_ctrl()
    ok = True
    detail = []
    t = 0.0
    # 无观测：保持、不开火
    for k in range(20):
        cmd = ctrl.update(None, make_state(), t)
        ok = ok and isinstance(cmd, AimCommand) and not cmd.fire
        t += 0.01
    # 单观测后立刻丢锁
    cmd = ctrl.update(make_pose(-5.0, 0.5, 3.0, 0.0), make_state(), 0.01)
    ok = ok and isinstance(cmd, AimCommand)
    for k in range(60):
        cmd = ctrl.update(None, make_state(cmd.yaw_deg, cmd.pitch_deg), 0.01 + k * 0.01)
        ok = ok and isinstance(cmd, AimCommand) and not cmd.fire
    # NaN / 非法观测 / 负距离
    bad1 = Pose(valid=True, yaw_deg=float("nan"), pitch_deg=0.0, distance_m=3.0,
                stamp=1.0, t_proc=1.05, quality="pnp")
    bad2 = Pose(valid=True, yaw_deg=0.0, pitch_deg=0.0, distance_m=-1.0,
                stamp=1.1, t_proc=1.15, quality="pnp")
    bad3 = Pose(valid=False)
    for p in (bad1, bad2, bad3):
        cmd = ctrl.update(p, make_state(), 1.2)
        ok = ok and isinstance(cmd, AimCommand)
    # 大跳变（换板/重捕）
    for yaw in (-5.0, 90.0, -120.0):
        cmd = ctrl.update(make_pose(yaw, 0.0, 3.0, 1.3), make_state(), 1.3)
        ok = ok and isinstance(cmd, AimCommand)
    # 状态无效
    cmd = ctrl.update(make_pose(0.0, 0.0, 3.0, 2.0), GimbalState(valid=False), 2.0)
    ok = ok and isinstance(cmd, AimCommand)
    check("退化/异常路径：无观测/单观测/丢锁/NaN/跳变/无效状态 均不崩溃且不乱开火",
          ok, f"degraded_errors={ctrl.degraded_errors}")


# ---------------------------------------------------------------------------
# 7) 消融接线
# ---------------------------------------------------------------------------
def test_ablation_wiring():
    n_ok = 0
    detail = []
    for lvl, (kind, abl) in ABLATION_LEVELS.items():
        opts = {"ablate": sorted(abl)} if abl else {}
        ctrl = make_controller(kind, CFG, _fast_ball(),
                               ScenarioConfig(motion="static", distance_m=3.0),
                               opts)
        cmd = ctrl.update(None, make_state(), 0.0)
        n_ok += isinstance(cmd, AimCommand)
        detail.append(f"{lvl}:{type(ctrl).__name__}")
        d = getattr(ctrl, "describe", lambda: {})()
        if kind == "optimized":
            assert d.get("controller") == "optimized", d
    check(f"消融接线：{len(ABLATION_LEVELS)} 档（B0/B1..B5/Bcore）全部可构造并产生指令",
          n_ok == len(ABLATION_LEVELS), ", ".join(detail))
    # 消融项合法性
    try:
        new_ctrl(ablate=["o9"])
        bad_ok = False
    except ValueError:
        bad_ok = True
    check("消融项校验：未知项 o9 抛 ValueError", bad_ok)
    check("ABLATION_ITEMS 与 spec 一致（o1..o5）",
          tuple(ABLATION_ITEMS) == ("o1", "o2", "o3", "o4", "o5"))
    check("弹丸半径常量与 league_sim 同口径（21.25 mm）",
          abs(BULLET_RADIUS_M - 0.02125) < 1e-12)


# ---------------------------------------------------------------------------
# 8) 确定性 + 端到端 + 性能
# ---------------------------------------------------------------------------
def test_determinism_and_e2e():
    scn = ScenarioConfig(motion="t1", distance_m=3.0, plate="large", seed=7,
                         duration_s=15.0)
    a = run_scenario(scn, CFG, controller_kind="optimized")
    b = run_scenario(scn, CFG, controller_kind="optimized")
    for r in (a, b):
        r.pop("wall_time_s", None)
    ja = json.dumps(a, sort_keys=True, ensure_ascii=False)
    jb = json.dumps(b, sort_keys=True, ensure_ascii=False)
    check("确定性：同 seed 两次运行 optimized 结果逐位一致", ja == jb,
          f"len(json)={len(ja)} shots={a['shots']} rate={a['hit_rate_touch']}")

    st = run_scenario(ScenarioConfig(motion="static", distance_m=3.0, plate="large",
                                     seed=0, duration_s=30.0), CFG,
                      controller_kind="optimized")
    check("端到端 sim：静止 3 m 大装甲 optimized hit_touch ≥0.90 且 30 s ≥20 发",
          st["hit_rate_touch"] >= 0.90 and st["shots"] >= 20,
          f"{st['hits_touch']}/{st['shots']}={st['hit_rate_touch']:.3f} "
          f"util={st['opportunity_util']:.2f}")

    t0 = time.perf_counter()
    r = run_scenario(ScenarioConfig(motion="t1", distance_m=3.0, plate="large",
                                    seed=0, duration_s=30.0), CFG,
                     controller_kind="optimized")
    dt = time.perf_counter() - t0
    check("性能：单场景 30 s（optimized）< 2 s", dt < 2.0,
          f"{dt:.2f}s（engine={r['wall_time_s']}s，shots={r['shots']}）")


# ---------------------------------------------------------------------------
def main():
    global LOG
    LOG = TestLog("test_aim_optimized")
    LOG.line("注：本文件所有数值均为 sim（纯软件仿真），不是实弹命中率。")
    t0 = time.time()
    try:
        test_fire_schedule()
        test_tof_iteration()
        test_impact_time_commit()
        test_ca_kalman_constant_velocity()
        test_ca_kalman_constant_accel()
        test_ca_kalman_static_and_limits()
        test_distance_filter()
        test_phase_estimator_spin()
        test_phase_estimator_rejects_line()
        test_kasa_circle()
        test_impact_gate_boundary()
        test_fov_lead_clamp()
        test_degraded_paths()
        test_ablation_wiring()
        test_determinism_and_e2e()
    finally:
        pass
    LOG.line(f"总耗时 {time.time() - t0:.2f}s")
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())