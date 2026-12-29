#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重装机器人增强物理（autoaim/hero_physics.py + autoaim/hero_sim.py）单元测试。

覆盖：
1) 相机/炮口运动学偏移与坐标系一致性（yaw/pitch 基、相机/炮口世界位置）；
2) 炮口弹道 RK4：含阻力/风/自旋侧偏，时间步长收敛，阻力使射程/速度衰减；
3) 后坐俯仰瞬态冲量按指数恢复；
4) 云台遥测：惯量+阻尼+库仑摩擦+力矩上限饱和；
5) 炮口出膛闭环（static 3 m, seed 0）：10/10 命中、炮口位置与归零修正、
   trace 记录 launch/physics/recoil/muzzle_world；
6) 确定性：同 seed 两次运行（去 wall_time）逐位一致。

全部为离线 sim 数值，不连接任何硬件。
"""
from __future__ import annotations

import copy
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog                                            # noqa: E402
from autoaim import hero_physics as HP                             # noqa: E402
from autoaim import hero_sim as HS                                 # noqa: E402
from autoaim import league_sim as L                                # noqa: E402

LOG = None


def test_geometry():
    spec = HP.HeroRobotSpec()
    fwd, left, up = HP.aim_basis(0.0, 0.0)
    LOG.check("yaw=pitch=0 时 fwd=+y", np.allclose(fwd, [0, 1, 0], atol=1e-9),
              f"fwd={fwd.round(4)}")
    LOG.check("基向量正交且右手系", abs(fwd @ left) < 1e-12 and abs(fwd @ up) < 1e-12
              and np.allclose(np.cross(fwd, left), up, atol=1e-9))
    yaw, pitch = 12.5, -3.2
    y2, p2 = HP.aim_angles(HP.aim_basis(yaw, pitch)[0])
    LOG.check("aim_angles(aim_basis) 往返一致", abs(y2 - yaw) < 1e-9 and abs(p2 - pitch) < 1e-9,
              f"({y2:.4f}, {p2:.4f})")

    pivot = np.array([0.0, 0.0, spec.pivot_height_m])
    cam = spec.camera_position(pivot, yaw, pitch)
    mz = spec.muzzle_position(pivot, yaw, pitch)
    # 炮口相对相机：前向 0.260 m、下偏 0.075 m（相机 up 偏移 0）
    d = mz - cam
    f, l, u = HP.aim_basis(yaw, pitch)
    LOG.check("炮口在相机前下方（fwd 0.26 m / down 0.075 m）",
              abs(d @ f - 0.26) < 1e-9 and abs(d @ l) < 1e-9 and abs(d @ u + 0.075) < 1e-9,
              f"fwd={d @ f:.4f} left={d @ l:.4f} up={d @ u:.4f}")
    LOG.check("炮口方向 = 光轴方向", np.allclose(spec.muzzle_direction(yaw, pitch), f, atol=1e-12))
    ts, pos, vel = HP.integrate_projectile(spec, 0.0, mz, 0.0, 5.0, 16.0, dt=2e-4, max_flight=0.06)
    LOG.check("弹道起点 = 炮口且初速 = v0", np.allclose(pos[0], mz, atol=1e-12)
              and abs(np.linalg.norm(vel[0]) - 16.0) < 1e-9,
              f"v0_eff={np.linalg.norm(vel[0]):.3f}")


def test_ballistics():
    spec = HP.HeroRobotSpec()
    pivot = np.array([0.0, 0.0, spec.pivot_height_m])
    mz = spec.muzzle_position(pivot, 0.0, 1.0)
    kw = dict(dt=2e-4, max_flight=0.30)
    ts, pos, vel = HP.integrate_projectile(spec, 0.0, mz, 0.0, 1.0, 16.0, spin_accel=0.0, **kw)
    # 无阻力时竖直方向 z(t) = z0 + v_z t - 0.5 g t^2（精确）
    t = ts[-1]
    vz = 16.0 * math.sin(math.radians(1.0))
    z_expect = mz[2] + vz * t - 0.5 * HP.GRAVITY_MPS2 * t * t
    _, pos_ng, _ = HP.integrate_projectile(spec, 0.0, mz, 0.0, 1.0, 16.0,
                                           drag_k=0.0, spin_accel=0.0, **kw)
    LOG.check("重力项解析一致（无阻力时 z 抛物线与解析解吻合）",
              abs(pos_ng[-1, 2] - z_expect) < 2e-4,
              f"z err={abs(pos_ng[-1, 2] - z_expect):.2e} m")
    spd = float(np.linalg.norm(vel[-1]))
    LOG.check("空气阻力使速度衰减", spd < 16.0 - 0.05, f"t={t:.3f}s v={spd:.3f} m/s")
    _, pos_v, vel_v = HP.integrate_projectile(spec, 0.0, mz, 0.0, 1.0, 16.0,
                                              drag_k=0.0, spin_accel=0.0, **kw)
    LOG.check("阻力使水平位移减小", pos[-1, 1] < pos_v[-1, 1] - 0.005,
              f"y_drag={pos[-1, 1]:.4f} < y_vac={pos_v[-1, 1]:.4f}")
    # 自旋侧偏：沿发射时 left 的恒定侧向加速度
    _, pos_s, _ = HP.integrate_projectile(spec, 0.0, mz, 0.0, 1.0, 16.0,
                                          spin_accel=0.4, drag_k=0.0, **kw)
    left_disp = float(pos_s[-1] @ HP.aim_basis(0.0, 1.0)[1])
    expect = 0.5 * 0.4 * t * t
    LOG.check("自旋侧偏 ≈ 0.5·a_left·t²", abs(left_disp - expect) < 2e-3,
              f"disp={left_disp * 1000:.2f} mm expect={expect * 1000:.2f} mm")
    # 时间步长收敛（按共同时刻 t=0.25 s 插值比较）
    def at(tq, dt):
        t, p, _ = HP.integrate_projectile(spec, 0.0, mz, 0.0, 1.0, 16.0, dt=dt, max_flight=0.30)
        return np.array([np.interp(tq, t, p[:, j]) for j in range(3)])
    d1 = float(np.linalg.norm(at(0.25, 1e-3) - at(0.25, 1.25e-4)))
    LOG.check("RK4 步长收敛（t=0.25 s，dt 1e-3 vs 1.25e-4）", d1 < 5e-4,
              f"diff={d1:.2e} m")


def test_recoil_and_telemetry():
    spec = HP.HeroRobotSpec()
    r0 = HP.recoil_recovery(spec, 0.0)
    r1 = HP.recoil_recovery(spec, spec.recoil_recover_s)
    r2 = HP.recoil_recovery(spec, 5.0 * spec.recoil_recover_s)
    LOG.check("后坐冲量：t=0 为峰值、τ 后 1/e、5τ 后≈0",
              abs(r0 - spec.recoil_pitch_kick_deg) < 1e-12
              and abs(r1 - r0 / math.e) < 1e-9 and r2 < 0.003,
              f"{r0:.3f}° → {r1:.4f}° → {r2:.5f}°")

    lo = spec.gimbal_telemetry(0.5, 0.5, 20.0, 10.0, 1.0)
    hi = spec.gimbal_telemetry(600.0, 300.0, 50000.0, 30000.0, 1.0)
    for ax in ("yaw", "pitch"):
        m = lo[ax]
        grav = lo["gravity_torque_nm"] if ax == "pitch" else 0.0
        LOG.check(f"{ax} 低加速度遥测：需求力矩=惯量+阻尼+库仑(+重力)",
                  abs(m["torque_nm"] - (m["inertial_nm"] + m["damping_nm"] + m["coulomb_nm"] + grav)) < 1e-9
                  and not m["torque_limited"] and 0.0 < m["saturation"] < 1.0,
                  f"τ={m['torque_nm']:.3f} N·m sat={m['saturation']:.3f}")
        h = hi[ax]
        LOG.check(f"{ax} 大力矩：饱和率>1 且标记 torque_limited（需求 vs 上限）",
                  h["torque_limited"] and h["saturation"] > 1.0
                  and h["torque_nm"] > h["max_torque_nm"]
                  and h["max_torque_nm"] == (spec.yaw_max_torque_nm if ax == "yaw" else spec.pitch_max_torque_nm),
                  f"τ_req={h['torque_nm']:.2f}/{h['max_torque_nm']} N·m sat={h['saturation']:.1f}")
    LOG.check("重力矩字段存在且为正", lo["gravity_torque_nm"] >= 0.0)


def _run_static(trace=True):
    scn = L.ScenarioConfig(
        motion="static", distance_m=3.0, plate="small", seed=0, duration_s=10.0,
        pitch_mode="auto", pnp_gimbal="exp", predictor_lead_mode="tof",
        gate_mode="hit_window", v_perp_mode="relative", max_shots=10)
    cfg = copy.deepcopy(L.load_control_config())
    tr = {"frames": [], "shots": []} if trace else None
    res = HS.run_hero_scenario(scn, cfg, "optimized", trace=tr)
    return res, tr


def test_closed_loop():
    spec = HP.HeroRobotSpec()
    res, tr = _run_static()
    LOG.check("static 3 m seed0：10/10 命中（touch）",
              res["shots"] == 10 and res["hits_touch"] == 10 and res["hit_rate_touch"] == 1.0,
              f"{res['hits_touch']}/{res['shots']} CEP90={res['cep90_mm']:.1f} mm")
    shots = tr["shots"]
    LOG.check("trace 记录 10 发，含 launch/physics/recoil/muzzle_world",
              len(shots) == 10 and all(all(k in s for k in
              ("launch", "physics", "recoil_pitch_deg", "muzzle_world")) for s in shots))
    s0 = shots[0]
    pivot = np.array([0.0, 0.0, spec.pivot_height_m])
    gy = s0["gimbal_at_fire"]
    yaw = float(gy["yaw_deg"] if isinstance(gy, dict) else gy[0])
    pitch = float(gy["pitch_deg"] if isinstance(gy, dict) else gy[1])
    mz_expect = spec.muzzle_position(pivot, yaw, pitch)
    mz_trace = np.asarray(s0["muzzle_world"], float)
    LOG.check("trace 炮口位置 ≈ 规格炮口位置（世界系）",
              np.linalg.norm(mz_trace - mz_expect) < 5e-3,
              f"err={np.linalg.norm(mz_trace - mz_expect) * 1000:.2f} mm muzzle={mz_trace.round(4)}")
    LOG.check("炮口-相机归零修正：pitch 抬高（补偿 75 mm 下偏）",
              s0["launch"]["pitch_corr_deg"] > 0.35 and abs(s0["launch"]["yaw_corr_deg"]) < 0.3,
              f"Δpitch={s0['launch']['pitch_corr_deg']:+.3f}° Δyaw={s0['launch']['yaw_corr_deg']:+.4f}°")
    ph = s0["physics"]
    LOG.check("弹丸物理字段：动能/muzzle 速度/后坐/阻力",
              abs(ph["kinetic_energy_j"] - HP.kinetic_energy_j(spec, ph["v0_mps"])) < 1e-3
              and 11.0 < ph["muzzle_speed_mps"] < 13.0 and ph["recoil_pitch_kick_deg"] > 0
              and ph["drag_k"] > 0,
              f"KE={ph['kinetic_energy_j']:.2f} J v={ph['muzzle_speed_mps']:.2f} m/s")
    LOG.check("首发出膛时间与飞行时间合理",
              0.5 < s0["t_fire"] < res["duration_s"] and res["mean_tof_s"] < 0.25,
              f"t_fire={s0['t_fire']:.3f}s mean_tof={res['mean_tof_s'] * 1000:.1f} ms")


def test_determinism():
    a, ta = _run_static()
    b, tb = _run_static()
    da = {k: v for k, v in a.items() if k != "wall_time_s"}
    db = {k: v for k, v in b.items() if k != "wall_time_s"}
    LOG.check("同 seed 两次运行结果逐位一致", da == db)
    LOG.check("两次 trace 发弹记录一致", ta["shots"] == tb["shots"])


def main():
    global LOG
    LOG = TestLog("test_hero_sim")
    try:
        test_geometry()
        test_ballistics()
        test_recoil_and_telemetry()
        test_closed_loop()
        test_determinism()
    finally:
        pass
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())
