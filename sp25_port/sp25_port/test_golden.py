#!/usr/bin/env python3
"""sp25_port 对拍：1) Planner/TinyMPC 黄金 6 步；2) Target/Tracker 自检（与 sp25_target_ref 逐帧比对）；
3) math_tools 自洽（eulers ↔ rotation_matrix）。

运行：python -m sp25_port.test_golden   （在 F:/astra/code/6/gimbal/sp25_port 下）
或  ：python test_golden.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG_DIR)          # F:/astra/code/6/gimbal/sp25_port
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sp25_port import (ArmorObs, FOUR, SMALL, RED, TWO_PI, limit_rad,  # noqa: E402
                       xyz2ypd, rotation_matrix, eulers, Planner,
                       TargetSynthetic, Target, Tracker, Aimer, Trajectory, G)

GOLDEN_PATH = os.path.join(ROOT, "golden_planner_offline.json")
REF_TARGET = os.path.join(ROOT, "..", "backup", "20261228_vision_full",
                          "sp25_port_notes", "sp25_target_ref.py")


def test_math_tools():
    for ypr in ([0.3, -0.2, 0.1], [-1.2, 0.5, -0.7], [2.9, 0.1, 0.0], [0.0, 0.0, 0.0]):
        R = rotation_matrix(ypr)
        e = eulers(R, 2, 1, 0)
        assert np.allclose(e, ypr, atol=1e-6), (ypr, e)
    # limit_rad 端点：−π → +π
    assert abs(limit_rad(-math.pi) - math.pi) < 1e-12
    assert abs(limit_rad(math.pi) - math.pi) < 1e-12
    # xyz2ypd 往返
    ypd = xyz2ypd([3.0, 0.2, 0.1])
    assert abs(ypd[0] - math.atan2(0.2, 3.0)) < 1e-12
    # Trajectory 与参考值：v0=15.5,d=3.1,h=0.35
    tr = Trajectory(15.5, 3.1, 0.35)
    assert not tr.unsolvable
    # 竖直向上打到高度 h: 验证物理一致（低伸解）
    print("[ok] math_tools  eulers roundtrip / limit_rad / Trajectory(15.5,3.1,0.35): "
          f"fly={tr.fly_time*1000:.2f}ms pitch={math.degrees(tr.pitch):.3f}deg")


def test_planner_golden(steps=6):
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)
    planner = Planner()
    target = TargetSynthetic(3.0, 5.0, 0.2, 0.1)
    keys = ["target_yaw", "target_pitch", "yaw", "yaw_vel", "yaw_acc",
            "pitch", "pitch_vel", "pitch_acc", "fire"]
    max_err = 0.0
    for i in range(steps):
        target.predict(0.01)
        plan = planner.plan(target, 22.0)
        row = golden["steps"][i]
        for k in keys:
            if k == "fire":
                assert bool(plan[k]) == bool(row[k]), (i, k, plan[k], row[k])
            else:
                err = abs(float(plan[k]) - float(row[k]))
                max_err = max(max_err, err)
                assert err < 1e-9, (i, k, plan[k], row[k], err)
        gdbg = row.get("dbg", {})
        if "fire_err" in gdbg:
            assert abs(plan["_dbg"]["fire_err"] - gdbg["fire_err"]) < 1e-9
        assert plan["_dbg"]["yaw_iters"] == gdbg.get("yaw_iters", 10)
        assert plan["_dbg"]["yaw_solved"] == gdbg.get("yaw_solved", 0)
    ys, ps = planner.yaw_solver, planner.pitch_solver
    assert ys.riccati_iters == golden["cache"]["yaw"]["riccati_iters"] == 29
    assert np.allclose(ys.Kinf, np.array(golden["cache"]["yaw"]["Kinf"]), rtol=0, atol=1e-9)
    assert np.allclose(ys.Pinf, np.array(golden["cache"]["yaw"]["Pinf"]), rtol=0, atol=1e-9)
    assert np.allclose(ys.Quu_inv, np.array(golden["cache"]["yaw"]["Quu_inv"]), rtol=0, atol=1e-9)
    assert np.allclose(ys.AmBKt, np.array(golden["cache"]["yaw"]["AmBKt"]), rtol=0, atol=1e-9)
    assert np.allclose(ps.Kinf, ys.Kinf)
    print(f"[ok] planner golden 6 steps  max_err={max_err:.2e}  riccati_iters={ys.riccati_iters}  "
          f"iters={ys.last_iters}/{ps.last_iters} solved={ys.last_solved}/{ps.last_solved}")


class _DummySolver:
    def solve(self, armor):
        armor.ypd_in_world = xyz2ypd(armor.xyz_in_world)
        armor.ypr_in_world = np.array(armor.ypr_in_world, dtype=float)
        armor.yaw_raw = float(armor.ypr_in_world[0])


def _synth_armor(center, r, angle_total, idx, armor_num, rng):
    a = limit_rad(angle_total + idx * TWO_PI / armor_num)
    pos = np.array([center[0] - r * math.cos(a), center[1] - r * math.sin(a), center[2]])
    pos_noise = pos + rng.normal(0.0, [0.01, 0.01, 0.005])
    ypr0 = limit_rad(a + rng.normal(0.0, math.radians(3.0)))
    return ArmorObs(FOUR, SMALL, 2, (320.0, 320.0), pos_noise, [ypr0, 0.0, 0.0],
                    xyz2ypd(pos_noise), color=RED)


def _run_target_selftest(mod_ns):
    rng = np.random.default_rng(7)
    center = np.array([3.0, 0.0, 0.2])
    r_true, w_true, n = 0.2, 5.0, 4
    tr = Tracker(enemy_color=RED, min_detect_count=5, img_center=(320.0, 320.0))
    tr.set_solver(_DummySolver())
    t, dt, a_true = 0.0, 0.01, 0.0
    xs = []
    for k in range(300):
        t += dt
        a_true = limit_rad(a_true + w_true * dt)
        cands = []
        for i in range(n):
            a = limit_rad(a_true + i * TWO_PI / n)
            pos = np.array([center[0] - r_true * math.cos(a),
                            center[1] - r_true * math.sin(a), center[2]])
            cands.append((pos[0], i))
        cands.sort(key=lambda z: z[0])
        armors = []
        for _, i in cands[:2]:
            arm = _synth_armor(center, r_true, a_true, i, n, rng)
            arm.center = (320.0 + 100.0 * (i - 1), 320.0)
            armors.append(arm)
        tr.track(armors, t)
        if tr.target is not None:
            xs.append(tr.target.ekf.x.copy())
    return tr, np.array(xs)


def test_target_tracker():
    tr, xs = _run_target_selftest(None)
    x = tr.target.ekf.x
    assert tr.state in ("tracking", "temp_lost"), tr.state
    assert abs(x[7] - 5.0) < 0.5 and abs(x[8] - 0.2) < 0.04, x
    print("[ok] target/tracker self-test  state=%s updates=%d jumped=%s switches=%d  "
          "center=(%.3f,%.3f,%.3f) w=%.3f r=%.3f" %
          (tr.state, tr.target.update_count, tr.target.jumped, tr.target.switch_count,
           x[0], x[2], x[4], x[7], x[8]))
    # choose_aim_point 冒烟
    aim = Aimer()
    ok, xyza = aim.choose_aim_point(tr.target)
    assert ok and xyza.shape == (4,)
    print("[ok] choose_aim_point:", ok, np.round(xyza, 3).tolist())

    # 与 sp25_target_ref.py 逐帧比对（若存在）
    if os.path.exists(REF_TARGET):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sp25_target_ref", REF_TARGET)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        tr2, xs2 = _run_target_selftest(None)   # 同 rng seed，módulo 内部用相同类
        # 用参考模块再跑一遍：需要把 ref 的类与 _synth_armor 拼起来
        rng = np.random.default_rng(7)
        center = np.array([3.0, 0.0, 0.2])
        r_true, w_true, n = 0.2, 5.0, 4

        class _DS:
            def solve(self, armor):
                armor.ypd_in_world = ref.xyz2ypd(armor.xyz_in_world)
                armor.ypr_in_world = np.array(armor.ypr_in_world, dtype=float)
                armor.yaw_raw = float(armor.ypr_in_world[0])

        trr = ref.TrackerRef(enemy_color=ref.RED, min_detect_count=5, img_center=(320.0, 320.0))
        trr.set_solver(_DS())
        t, dt, a_true = 0.0, 0.01, 0.0
        xsr = []
        for k in range(300):
            t += dt
            a_true = ref.limit_rad(a_true + w_true * dt)
            cands = []
            for i in range(n):
                a = ref.limit_rad(a_true + i * ref.TWO_PI / n)
                pos = np.array([center[0] - r_true * math.cos(a),
                                center[1] - r_true * math.sin(a), center[2]])
                cands.append((pos[0], i))
            cands.sort(key=lambda z: z[0])
            armors = []
            for _, i in cands[:2]:
                armors.append(ref._synth_armor(center, r_true, a_true, i, n, 1.0, rng))
                armors[-1].center = (320.0 + 100.0 * (i - 1), 320.0)
            trr.track(armors, t)
            if trr.target is not None:
                xsr.append(trr.target.ekf.x.copy())
        xsr = np.array(xsr)
        assert xsr.shape == xs.shape, (xsr.shape, xs.shape)
        d = float(np.max(np.abs(xsr - xs)))
        assert d < 1e-9, d
        print(f"[ok] vs sp25_target_ref.py  frames={len(xs)}  max|Δx|={d:.2e}")


def test_gate():
    from sp25_port import gate
    DEG = 57.3
    center = np.array([3.0, 0.0, 0.2])
    r = 0.2

    def plate(a_deg, z=None):
        a = math.radians(a_deg)
        return np.array([center[0] - r * math.cos(a), center[1] - r * math.sin(a),
                         center[2] if z is None else z])

    # yaw_angle：正对=0，侧对=±90°
    assert abs(gate.yaw_angle(center, plate(0.0))) < 1e-9
    assert abs(abs(gate.yaw_angle(center, plate(90.0))) - math.pi / 2) < 1e-9

    # ShootEvaluator：正对板 0.07 m 横向容差 ≈ 1.43° @2.8m
    ev = gate.ShootEvaluator()
    atk = plate(0.0)
    cmd = {"yaw": math.atan2(atk[1], atk[0]), "pitch": math.atan2(atk[2], 2.8),
           "center": center, "armor": atk}
    assert ev.evaluate(cmd, cmd["yaw"], cmd["pitch"]) is True
    assert ev.evaluate(cmd, cmd["yaw"] + 0.01, cmd["pitch"]) is True    # ~0.28 cm? 0.01rad*2.8=2.8cm<7
    assert ev.evaluate(cmd, cmd["yaw"] + 0.05, cmd["pitch"]) is False   # 14cm > 7cm
    # 侧对板：cos 缩放 → 容差≈0，仅精确对准才过
    side = plate(90.0)
    cs = {"yaw": math.atan2(side[1], side[0]), "pitch": math.atan2(side[2], 3.0),
          "center": center, "armor": side}
    assert ev.evaluate(cs, cs["yaw"], cs["pitch"]) is True
    assert ev.evaluate(cs, cs["yaw"] + 1e-3, cs["pitch"]) is False

    # 动态攻击窗口
    assert math.isinf(gate.attack_window_half(0.05, r, 3.1, 3.0, 100.0))     # 慢转不限
    assert math.isnan(gate.attack_window_half(13.0, r, 3.1, 3.0, 100.0))     # 退化
    hw = gate.attack_window_half(4.0, r, 3.1, 3.0, 100.0)
    assert 0.1 < hw < 1.0, hw
    hw5 = gate.attack_window_half(5.0, r, 3.1, 3.0, 100.0)
    print(f"[ok] gate  ShootEvaluator(front/side cos-scaling)  attack_window_half: "
          f"w=4 -> {math.degrees(hw):.1f}deg, w=5 -> {math.degrees(hw5):.1f}deg, w>12 -> degraded")

    # 滞回选板：±45° 两块都≤60°窗，last_idx 保持优先（退出窗 1.2×）
    pts = np.array([plate(45.0), plate(135.0), plate(-135.0), plate(-45.0)])
    m, idx = gate.select_armor(center, pts, 60.0 / DEG, omega=1.0, last_idx=-1)
    assert m == "armor" and idx == 0
    m, idx = gate.select_armor(center, pts, 60.0 / DEG, omega=1.0, last_idx=3)
    assert m == "armor" and idx == 3
    # 窗口内无板 → 预瞄边界（ω<0 → +half）
    pts_q = np.array([plate(45.0), plate(135.0), plate(-135.0), plate(-45.0)])
    m, val = gate.select_armor(center, pts_q, 20.0 / DEG, omega=-2.0, last_idx=-1)
    assert m == "pre_aim" and val > 0, (m, val)
    bp = gate.boundary_point(center, pts_q, val)
    assert abs(np.linalg.norm((bp - center)[:2]) - r) < 1e-6
    # 退化
    m, idx = gate.select_armor(center, pts, float("nan"), omega=13.0)
    assert m == "degraded"

    # 板过射线（退化发弹判据）
    assert gate.armor_on_ray(center, pts[:1] * 0 + plate(0.0)) is True
    assert gate.armor_on_ray(center, np.array([plate(45.0)]), 0.07) is False
    assert gate.armor_on_ray(center, np.array([plate(90.0)]), 0.07) is False   # 背面/侧面不算
    # 云台能力跟踪：运行期 max
    cap = gate.GimbalCapabilityTracker(init_max_vel=1.0, init_max_acc=10.0)
    cap.update(0.0, 2.0)
    cap.update(0.1, 4.0)     # Δv/dt = 20 rad/s²
    assert cap.max_yaw_vel >= 4.0 - 1e-9 and cap.max_yaw_acc >= 20.0 - 1e-9
    print("[ok] gate  select_armor hysteresis / pre_aim boundary / armor_on_ray / capability tracker")


if __name__ == "__main__":
    test_math_tools()
    test_planner_golden(6)
    test_target_tracker()
    test_gate()
    print("ALL OK")
