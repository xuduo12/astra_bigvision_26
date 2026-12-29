"""MIT 位置-速度控制 vs 滑模力控（SMC）离线对比仿真（F 盘，2026-12-28）。

模型（机械域，忽略电机内环，200Hz 离散控制 = 固件节拍）：
    J*ddθ + b*dθ + Tf*tanh(dθ/0.02) + G*sin(θ) = τ + d(t)
yaw 轴 J/b 由 trace_064400/064452 的 state_yaw 与 tx_yaw 回归得到
（J≈0.25 kg·m², b≈5.2 N·m·s/rad, R²≈0.73）；pitch 轴 J=0.05、G=7.5（重力表量级）。
下发的 τ 经 12bit 量化（±10N·m → 4.9mN·m），|τ|≤9.8 限幅，与 DM MIT 帧一致。

MIT 控制律（现固件，同 Gimbal.c）：
    τ = kp*(ref − θ) + kd*(0 − θ̇) + τ_ff(+积分)，yaw: kp=220 kd=2.5；pitch: kp=250 kd=4.0

滑模力控 SMC（等效控制 + 边界层饱和趋近）：
    s = (θ̇ − θ̇_ref) + λ(θ − θ_ref)
    τ = τ_ff + b*θ̇_ref + J*λ*(θ̇ − θ̇_ref) + K*sat(−s/φ)   ← 与 s 同号收敛
  等价形式：τ = τ_ff + b*θ̇_ref + J*λ*ė + K*sat(−(ė+λe)/φ)
  其中 e=θ−θ_ref，θ̇_ref 用一阶低通微分（固件里直接由编码器差分/电机 vel 反馈）。

仿真项：
  1) yaw 小阶跃 0.05 rad：上升时间(10-90%) / 超调 / 稳态RMS
  2) yaw 真实轨迹跟踪：trace_064400 tx_yaw 前 8s、200Hz
  3) 加 2 N·m 5Hz 正弦扰动：抗扰
  4) pitch 小阶跃 0.02 rad（重力 7.5 N·m + 前馈表误差 ±0.3 N·m）
  5) 参数扫描 + 选最优
输出 smc_sim_out/（csv + summary.json）
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "smc_sim_out")
TRACE = os.path.normpath(os.path.join(HERE, "..", "..", "autoaim_sp25", "backup",
                                      "20261228_vision_full", "snapshots", "0645_traces",
                                      "trace_064400.jsonl"))

# 机械参数
YAW = dict(J=0.25, b=5.2, Tf=0.15, G=0.0)
PITCH = dict(J=0.05, b=0.6, Tf=0.10, G=7.5)
KP_YAW, KD_YAW = 220.0, 2.5
KP_PITCH, KD_PITCH = 250.0, 4.0
TMAX = 9.8
DT = 0.005
TAU_LSB = 20.0 / 4095.0   # DM MIT 力矩 12bit 量化步长


def quant_tau(tau):
    tau = float(np.clip(tau, -TMAX, TMAX))
    return round(tau / TAU_LSB) * TAU_LSB


class Plant:
    def __init__(self, J, b, Tf, G):
        self.J, self.b, self.Tf, self.G = J, b, Tf, G
        self.th = 0.0
        self.om = 0.0

    def step(self, tau, dist, dt):
        fr = self.Tf * math.tanh(self.om / 0.02)
        acc = (tau + dist - self.b * self.om - fr - self.G * math.sin(self.th)) / self.J
        self.om += acc * dt
        self.th += self.om * dt
        return self.th, self.om


class MITCtrl:
    def __init__(self, kp, kd, ki=0.0, i_gate=0.03, i_min=-2.2, i_max=3.5):
        self.kp, self.kd = kp, kd
        self.ki, self.i_gate, self.i_min, self.i_max = ki, i_gate, i_min, i_max
        self.i_out = 0.0

    def __call__(self, th, om, ref, ref_v, ref_a, ff, dt):
        e = ref - th
        if self.ki > 0 and abs(e) < self.i_gate:
            self.i_out = float(np.clip(self.i_out + self.ki * e * dt, self.i_min, self.i_max))
        return quant_tau(self.kp * e - self.kd * om + ff + self.i_out)


class SMCCtrl:
    """τ = ff + b*ref_v + J*λ*(om − ref_v) + K*sat(−( (om−ref_v) + λ*(th−ref) )/φ)"""

    def __init__(self, lam, K, phi, J, b, ff_in_smc=True):
        self.lam, self.K, self.phi, self.J, self.b = lam, K, phi, J, b
        self.ff_in_smc = ff_in_smc

    def __call__(self, th, om, ref, ref_v, ref_a, ff, dt):
        e = th - ref
        de = om - ref_v
        s = de + self.lam * e
        tau = ff + self.b * ref_v + self.J * self.lam * de
        tau += -self.K * float(np.clip(s / self.phi, -1.0, 1.0))
        return quant_tau(tau)


def filt_ref(tg, ref, fc=12.0):
    """参考速度/加速度：中心差分 + 一阶低通（避免微分噪声进 SMC）。"""
    v = np.gradient(ref, tg)
    k = 1 - math.exp(-2 * math.pi * fc * DT)
    vf = np.empty_like(v)
    vf[0] = v[0]
    for i in range(1, len(v)):
        vf[i] = vf[i - 1] + k * (v[i] - vf[i - 1])
    a = np.gradient(vf, tg)
    return vf, a


def run_trial(ctrl_fn, tg, ref, plant_p, ff_fn, dist_fn=None, skip_s=0.3):
    p = Plant(**plant_p)
    n = len(tg)
    ref_v, ref_a = filt_ref(tg, ref)
    ths, taus, errs = np.empty(n), np.empty(n), np.empty(n)
    for k in range(n):
        refv, refa = ref_v[k], ref_a[k]
        ff = ff_fn(ref[k])
        tau = ctrl_fn(p.th, p.om, float(ref[k]), float(refv), float(refa), ff, DT)
        p.step(tau, dist_fn(tg[k]) if dist_fn else 0.0, DT)
        ths[k] = p.th; taus[k] = tau; errs[k] = p.th - ref[k]
    i0 = int(skip_s / DT)
    e = errs[i0:]
    return dict(ths=ths, taus=taus, errs=errs,
                rms=float(np.sqrt(np.mean(e ** 2))),
                p90=float(np.percentile(np.abs(e), 90)),
                maxe=float(np.max(np.abs(e))),
                chatter=float(np.sqrt(np.mean(np.diff(taus[i0:]) ** 2))))


def step_metrics(res, ref0, dt=DT):
    th = res["ths"]
    ref = ref0
    err = np.abs(ref - th)
    idx = np.where(err <= 0.9 * abs(ref))[0]
    i10 = idx[0] if len(idx) else 0
    idx = np.where(err <= 0.1 * abs(ref))[0]
    i90 = idx[0] if len(idx) else 0
    tr = max(0.0, (i90 - i10) * dt)
    os_ = max(0.0, (np.max(np.abs(th)) - abs(ref)) / abs(ref) * 100.0)
    return tr, os_, res["rms"]


def load_yaw_ref(seconds=8.0):
    ts, ys = [], []
    with open(TRACE, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("type") == "frame" and d.get("tx_yaw") is not None:
                ts.append(d["t_cap"]); ys.append(d["state_yaw"])
    t = np.array(ts) - ts[0]
    y = np.deg2rad(np.array(ys))
    tg = np.arange(0, min(seconds, t[-1]), DT)
    return tg, np.interp(tg, t, y)


def main():
    os.makedirs(OUT, exist_ok=True)
    print("=== 1) yaw 阶跃 0.05 rad（2.86°），200Hz ===")
    for tag, ctrl in [
        ("MIT kp220 kd2.5", MITCtrl(KP_YAW, KD_YAW)),
        ("SMC lam25 K4 phi0.30", SMCCtrl(25, 4, 0.30, YAW["J"], YAW["b"])),
        ("SMC lam25 K6 phi0.15", SMCCtrl(25, 6, 0.15, YAW["J"], YAW["b"])),
    ]:
        tg = np.arange(0, 1.0, DT)
        ref = np.full_like(tg, 0.05)
        rv, ra = filt_ref(tg, ref)
        res = run_trial(ctrl, tg, ref, YAW, lambda x: 0.0, skip_s=0.6)
        tr, os_, rms = step_metrics(res, 0.05)
        print(f"  {tag:24s} 上升={tr*1000:4.0f}ms 超调={os_:5.1f}% 末段RMS={np.degrees(rms):.4f}°")

    print("\n=== 2) yaw 真实轨迹跟踪（trace_064400 tx_yaw 8s） ===")
    tg, ref = load_yaw_ref(8.0)
    for tag, ctrl in [
        ("MIT kp220 kd2.5", MITCtrl(KP_YAW, KD_YAW)),
        ("SMC lam25 K4 phi0.30", SMCCtrl(25, 4, 0.30, YAW["J"], YAW["b"])),
        ("SMC lam25 K6 phi0.15", SMCCtrl(25, 6, 0.15, YAW["J"], YAW["b"])),
    ]:
        res = run_trial(ctrl, tg, ref, YAW, lambda x: 0.0)
        print(f"  {tag:24s} RMS={np.degrees(res['rms']):.4f}° p90={np.degrees(res['p90']):.4f}° "
              f"max={np.degrees(res['maxe']):.4f}° 抖振={res['chatter']:.2f}")

    print("\n=== 3) 加 2 N·m 5Hz 正弦扰动 ===")
    for tag, ctrl in [
        ("MIT kp220 kd2.5", MITCtrl(KP_YAW, KD_YAW)),
        ("SMC lam25 K4 phi0.30", SMCCtrl(25, 4, 0.30, YAW["J"], YAW["b"])),
        ("SMC lam25 K6 phi0.15", SMCCtrl(25, 6, 0.15, YAW["J"], YAW["b"])),
    ]:
        res = run_trial(ctrl, tg, ref, YAW, lambda x: 0.0,
                        dist_fn=lambda t: 2.0 * math.sin(2 * math.pi * 5.0 * t))
        print(f"  {tag:24s} RMS={np.degrees(res['rms']):.4f}° p90={np.degrees(res['p90']):.4f}° "
              f"max={np.degrees(res['maxe']):.4f}°")

    print("\n=== 4) pitch 阶跃 0.02 rad（重力 7.5N·m，前馈误差 +0.3N·m） ===")
    for tag, ctrl in [
        ("MIT kp250 kd4.0+ki40", MITCtrl(KP_PITCH, KD_PITCH, ki=40.0)),
        ("SMC lam25 K4 phi0.15", SMCCtrl(25, 4, 0.15, PITCH["J"], PITCH["b"])),
        ("SMC lam25 K6 phi0.10", SMCCtrl(25, 6, 0.10, PITCH["J"], PITCH["b"])),
    ]:
        tg2 = np.arange(0, 1.2, DT)
        ref2 = np.full_like(tg2, 0.02)
        res = run_trial(ctrl, tg2, ref2, PITCH,
                        lambda x: -(PITCH["G"] * math.sin(x)) + 0.3, skip_s=0.8)
        tr, os_, rms = step_metrics(res, 0.02)
        print(f"  {tag:24s} 上升={tr*1000:4.0f}ms 超调={os_:5.1f}% 末段RMS={np.degrees(rms):.4f}°")

    print("\n=== 5) SMC 参数扫描（yaw 跟踪 + 2N·m 扰动） ===")
    best = None
    for lam in (12.0, 20.0, 30.0):
        for K in (2.5, 4.0, 6.0):
            for phi in (0.05, 0.10, 0.20):
                ctrl = SMCCtrl(lam, K, phi, YAW["J"], YAW["b"])
                res = run_trial(ctrl, tg, ref, YAW, lambda x: 0.0,
                                dist_fn=lambda t: 2.0 * math.sin(2 * math.pi * 5.0 * t))
                sc = res["rms"] + 1e-6 * res["chatter"]
                if best is None or sc < best[0]:
                    best = (sc, lam, K, phi, res)
                print(f"  lam={lam:4.0f} K={K:4.1f} phi={phi:4.2f}: RMS={np.degrees(res['rms']):.4f}° "
                      f"p90={np.degrees(res['p90']):.4f}° 抖振={res['chatter']:.2f}")
    print(f"\n最优 SMC 参数（yaw）：lam={best[1]}, K={best[2]}, phi={best[3]}")

    # 存 step 对比 csv（MIT vs 最优 SMC）
    tg0 = np.arange(0, 1.0, DT)
    ref0 = np.full_like(tg0, 0.05)
    r_mit = run_trial(MITCtrl(KP_YAW, KD_YAW), tg0, ref0, YAW, lambda x: 0.0, skip_s=0.6)
    r_smc = run_trial(SMCCtrl(best[1], best[2], best[3], YAW["J"], YAW["b"]), tg0, ref0, YAW,
                      lambda x: 0.0, skip_s=0.6)
    with open(os.path.join(OUT, "step_compare.csv"), "w", encoding="utf-8") as f:
        f.write("t_mit,th_mit,tau_mit,t_smc,th_smc,tau_smc\n")
        for k in range(len(tg0)):
            f.write(f"{tg0[k]:.4f},{r_mit['ths'][k]:.6f},{r_mit['taus'][k]:.3f},"
                    f"{tg0[k]:.4f},{r_smc['ths'][k]:.6f},{r_smc['taus'][k]:.3f}\n")
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"plant_yaw": YAW, "plant_pitch": PITCH,
                   "mit_step": {"tr_ms": step_metrics(r_mit, 0.05)[0] * 1000,
                                "overshoot_pct": step_metrics(r_mit, 0.05)[1]},
                   "smc_step": {"tr_ms": step_metrics(r_smc, 0.05)[0] * 1000,
                                "overshoot_pct": step_metrics(r_smc, 0.05)[1]},
                   "best_smc": {"lam": best[1], "K": best[2], "phi": best[3],
                                "rms_deg": float(np.degrees(best[4]["rms"])),
                                "p90_deg": float(np.degrees(best[4]["p90"]))}},
                  f, ensure_ascii=False, indent=2)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
