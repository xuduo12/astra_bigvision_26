#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sim-only 诊断工具：靶自转相位锚定的观测拟合质量与几何可辨识度（P2-d/P2-e 复核）。

用途（Bruce 仓库根目录）：
  /opt/autoaim-gpu-venv/bin/python tools/sim_phase_fit_diag.py --selftest
  /opt/autoaim-gpu-venv/bin/python tools/sim_phase_fit_diag.py \
      --trace /tmp/xxx_trace.jsonl --t-lo 93 --t-hi 128

做什么
------
1. 直接从 trace 取 pose_ok 帧的 `yaw_raw`（观测方位）与 `t_cap`（曝光时刻），
   用 Gauss-Newton（Huber 权）拟合相位模型：
       χ(t) = χ0 + ω·t   (mod 360/n_plates)，χ_obs(t) 由「方位射线 ∩ 靶心圆」反解。
   输出参数 (azimuth, distance, ω, χ0)、相位残差 rms/std、按相位/时间分箱的均值，
   用于检查锚定残差是否存在系统结构（相位依赖/时间漂移）。
2. 半径-距离退化扫描：仅方位观测下 (D, r) 同比例缩放给出完全相同的 χ_obs 残差，
   绝对距离只能靠 PnP 测距定标（记录各 r 下同 rms、D/r 比值）。
3. 不读取也不修改任何 live 文件；不调用 SimFireEngine，仅做数值诊断。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _f(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def load_obs(trace, t_lo=None, t_hi=None, use_t_cap=True):
    """读 trace → (started_wall, t[], yaw_raw[], n_frames)。时刻相对 started，缺 t_cap 回退 t。"""
    meta, frames = {}, []
    with open(trace, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("type") == "meta":
                meta = r
            elif r.get("type") == "frame":
                frames.append(r)
    started = float(meta.get("started_wall"))
    T, Y = [], []
    for f in frames:
        if not f.get("pose_ok"):
            continue
        y = _f(f.get("yaw_raw"))
        tt = None
        if use_t_cap:
            tc = _f(f.get("t_cap"))
            if tc is not None and tc > 1.0e9:      # 绝对墙钟
                tt = tc
        if tt is None:
            tr = _f(f.get("t"))                    # 相对 started 的秒
            if tr is not None:
                tt = started + tr
        if y is None or tt is None:
            continue
        tr = tt - started
        if (t_lo is not None and tr < t_lo) or (t_hi is not None and tr > t_hi):
            continue
        T.append(tr)
        Y.append(y)
    return started, np.asarray(T, float), np.asarray(Y, float), len(frames)


def chi_obs(t, yaw_deg, az_deg, dist_m, r_m):
    """观测方位射线 ∩ 靶心圆(半径 r) 近交点 → 板法向方位 χ（度）与有效掩码。"""
    yaw = np.deg2rad(np.asarray(yaw_deg, float))
    a = math.radians(float(az_deg))
    u = np.stack([-np.sin(yaw), np.cos(yaw)], 1)
    C = np.array([-float(dist_m) * math.sin(a), float(dist_m) * math.cos(a)], float)
    b = u @ C
    off = float(dist_m) * np.sin(yaw - a)
    disc = float(r_m) ** 2 - off * off
    ok = (disc >= 0.0) & (b > 0.0)
    s = b - np.sqrt(np.maximum(disc, 0.0))
    rel = s[:, None] * u - C
    chi = np.rad2deg(np.arctan2(-rel[:, 0], rel[:, 1]))
    return chi, ok


def _wrap180(x, period):
    return (x + period / 2.0) % period - period / 2.0


def fit_phase(T, Y, az0, D0, w0=None, r_m=0.255, n_plates=4, center_free=True, iters=40):
    """Gauss-Newton（Huber 权）拟合 (az, D, ω, χ0)；返回 dict。center_free=False 时冻结 (az,D)。"""
    spacing = 360.0 / max(1, int(n_plates))
    T = np.asarray(T, float)
    Y = np.asarray(Y, float)
    if len(T) < 8:
        return {"ok": False, "reason": "too_few_samples", "n": int(len(T))}

    def resid(p):
        az, D = (p[0], p[1]) if center_free else (az0, D0)
        w, c0 = p[2], p[3]
        chi, ok = chi_obs(T, Y, az, D, r_m)
        return _wrap180(chi - (c0 + w * T), spacing)

    chi, ok = chi_obs(T, Y, az0, D0, r_m)
    if ok.mean() < 0.5:
        return {"ok": False, "reason": "geometry_inconsistent", "n": int(len(T)),
                "ok_frac": round(float(ok.mean()), 3)}
    if w0 is None:
        # 粗扫折叠集中度定初值（0.5 dps 步长）
        ws = np.arange(-600.0, 600.01, 0.5)
        ph = chi / spacing
        conc = np.abs(np.exp(2j * np.pi * (ph[None, :] - ws[:, None] * (T[None, :] / spacing))).mean(axis=1))
        w0 = float(ws[int(np.argmax(conc))])
    ang = 2.0 * np.pi * (chi - w0 * T) / spacing
    c0 = math.degrees(math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean()))) * spacing / 360.0
    x = np.array([float(az0), float(D0), float(w0), float(c0)], float)
    if not center_free:
        x[0], x[1] = float(az0), float(D0)

    def cost(f):
        return float(np.sum(np.minimum(f * f, 2.0 * np.abs(f) - 1.0)))

    f = resid(x)
    c = cost(f)
    lam = 1e-3
    for _ in range(int(iters)):
        J = np.zeros((len(T), 4))
        cols = [0, 1, 2, 3] if center_free else [2, 3]
        hs = [1e-3, 1e-3, 1e-2, 1e-3]
        for j in cols:
            xp = x.copy()
            xp[j] += hs[j]
            J[:, j] = (resid(xp) - f) / hs[j]
        wgt = np.where(np.abs(f) <= 1.0, 1.0, 1.0 / np.maximum(np.abs(f), 1e-9))
        A = J.T @ (J * wgt[:, None])
        g = J.T @ (wgt * f)
        improved = False
        for _t in range(12):
            try:
                dx = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            except Exception:
                lam *= 10.0
                continue
            xn = x + dx
            fn = resid(xn)
            cn = cost(fn)
            if cn < c:
                x, f, c = xn, fn, cn
                lam = max(1e-9, lam * 0.3)
                improved = True
                break
            lam *= 10.0
        if not improved or float(np.linalg.norm(dx)) < 1e-6:
            break
    az, D = (float(x[0]), float(x[1])) if center_free else (float(az0), float(D0))
    w, c0 = float(x[2]), float(x[3])
    chi, ok = chi_obs(T, Y, az, D, r_m)
    r = _wrap180(chi - (c0 + w * T), spacing)
    return {
        "ok": True, "n": int(len(T)), "ok_frac": round(float(ok.mean()), 3),
        "azimuth_deg": round(az, 4), "distance_m": round(D, 4),
        "omega_dps": round(w, 3), "chi0_deg": round(c0, 3),
        "rms_deg": round(float(np.sqrt(np.mean(r ** 2))), 3),
        "std_deg": round(float(np.std(r)), 3),
        "mad_deg": round(float(np.median(np.abs(r - np.median(r))) * 1.4826), 3),
        "mean_deg": round(float(np.mean(r)), 3),
        "d_rdps_to_u_mm_per_s": round(float(r_m * math.radians(abs(w)) * 1000.0), 1),
        "resid_deg": r, "t": T,
    }


def residual_structure(fit, n_bins=9):
    """相位残差按相位/时间分箱的均值（检查系统结构）。"""
    if not fit.get("ok"):
        return {}
    r, T, w, c0 = fit["resid_deg"], fit["t"], fit["omega_dps"], fit["chi0_deg"]
    out = {"by_phase": [], "by_time": []}
    ph = (c0 + w * T) % 90.0
    for b in range(n_bins):
        m = (ph >= b * 10.0) & (ph < (b + 1) * 10.0)
        if m.any():
            out["by_phase"].append([b * 10, int(m.sum()), round(float(r[m].mean()), 2),
                                    round(float(r[m].std()), 2)])
    t0 = float(np.min(T))
    t1 = float(np.max(T))
    span = max(1.0, (t1 - t0) / 6.0)
    for b in range(6):
        lo, hi = t0 + b * span, t0 + (b + 1) * span
        m = (T >= lo) & (T < hi)
        if m.any():
            out["by_time"].append([round(lo, 1), round(hi, 1), int(m.sum()),
                                   round(float(r[m].mean()), 2), round(float(r[m].std()), 2)])
    if len(T) > 4:
        dt = np.diff(T)
        m = dt < 0.02
        if m.any():
            out["frame_to_frame_diff_std_deg"] = round(float(np.std(np.diff(r)[m])), 3)
    return out


def degeneracy_scan(T, Y, fit, r_values=(0.20, 0.225, 0.255, 0.28, 0.30, 0.32, 0.34)):
    """r 扫描：保持 D/r 不变时相位残差逐位相同 → 仅方位观测不可辨识绝对尺度。"""
    rows = []
    if not fit.get("ok"):
        return rows
    az, D, w = fit["azimuth_deg"], fit["distance_m"], fit["omega_dps"]
    ratio = D / 0.255
    for r in r_values:
        f = fit_phase(T, Y, az, float(ratio * r), w0=w, r_m=float(r), center_free=False, iters=25)
        rows.append({"r_m": r, "D_m": round(float(ratio * r), 4),
                     "omega_dps": f.get("omega_dps"), "rms_deg": f.get("rms_deg")})
    return rows


def diagnose(trace, t_lo=None, t_hi=None, r_m=0.255):
    started, T, Y, n_frames = load_obs(trace, t_lo, t_hi)
    if len(T) < 8:
        return {"ok": False, "trace": trace, "reason": "too_few_obs", "n_obs": int(len(T))}
    az0 = float(np.median(Y))
    D0 = 3.45
    fit = fit_phase(T, Y, az0, D0, w0=None, r_m=r_m)
    if not fit.get("ok"):
        return {"ok": False, "trace": trace, **{k: v for k, v in fit.items() if k != "resid_deg"}}
    fit2 = fit_phase(T, Y, fit["azimuth_deg"], fit["distance_m"], w0=fit["omega_dps"],
                     r_m=r_m, center_free=False)
    fit["center_free"] = {k: fit[k] for k in ("azimuth_deg", "distance_m", "omega_dps",
                                             "chi0_deg", "rms_deg", "std_deg", "mad_deg")}
    fit["center_frozen"] = {k: fit2[k] for k in ("omega_dps", "chi0_deg", "rms_deg", "std_deg")}
    fit["structure"] = residual_structure(fit)
    fit["r_degeneracy"] = degeneracy_scan(T, Y, fit)
    out = {k: v for k, v in fit.items() if k not in ("resid_deg", "t")}
    out.update({"trace": trace, "started_wall": started, "n_frames": n_frames,
                "detector": "gauss_newton_huber", "use_t_cap": True})
    return out


def selftest():
    """合成 4 板观测：验证 GN 拟合回收参数；r–D 退化；相位/时间分箱输出。"""
    rng = np.random.default_rng(7)
    az_t, D_t, w_t, c0_t, r_t = 7.5, 3.35, 150.0, 22.0, 0.255
    T = np.arange(0.0, 4.0, 0.0077)
    chi_t = c0_t + w_t * T
    C = np.array([-D_t * math.sin(math.radians(az_t)), D_t * math.cos(math.radians(az_t))])
    yaw = []
    for k in range(len(T)):
        best = None
        for j in range(4):
            cc = math.radians(chi_t[k] + 90.0 * j)
            P = C + r_t * np.array([-math.sin(cc), math.cos(cc)])
            b = math.degrees(math.atan2(-P[0], P[1]))
            if best is None or abs(b - az_t) > abs(best - az_t):   # 近侧板（朝向相机）方位偏离中心最大
                best = b
        yaw.append(best + rng.normal(0.0, 0.02))
    Y = np.asarray(yaw)
    f = fit_phase(T, Y, az_t + 0.5, D_t + 0.15, w0=None, r_m=r_t)
    checks = []
    checks.append(("fit ok", bool(f.get("ok"))))
    checks.append(("omega recovered ±0.5 dps", abs(f["omega_dps"] - w_t) <= 0.5))
    checks.append(("azimuth recovered ±0.15°", abs(f["azimuth_deg"] - az_t) <= 0.15))
    checks.append(("distance recovered ±0.10 m", abs(f["distance_m"] - D_t) <= 0.10))
    # 近切向样本对 bearing 噪声放大（dχ/dyaw→∞），rms 被少数掠射点抬高 → 用稳健 MAD 判据
    checks.append(("phase mad < 1.0° (rms<4°)", f["mad_deg"] < 1.0 and f["rms_deg"] < 4.0))
    # 负向旋转（取反向）也能回收符号
    T2 = T.copy()
    fneg = fit_phase(T2, -Y + 2 * az_t, az_t, D_t, w0=None, r_m=r_t)
    checks.append(("reverse spin sign handled", fneg.get("ok") and fneg["omega_dps"] < 0))
    # r-D 退化：若 r 缩放则 D 同比缩放，rms 不变（同一 χ 轨迹）
    deg = degeneracy_scan(T, Y, f, r_values=(0.20, 0.255, 0.32))
    rms_r = [d["rms_deg"] for d in deg]
    checks.append(("r degeneracy: D/r constant & rms equal", rms_r and max(rms_r) - min(rms_r) < 1e-6))
    checks.append(("structure bins present", "by_phase" in residual_structure(f) and
                   len(residual_structure(f)["by_phase"]) == 9))
    checks.append(("too few samples rejected", fit_phase(T[:3], Y[:3], az_t, D_t, w0=150.0).get("ok") is False))
    for name, ok in checks:
        print(("[PASS] " if ok else "[FAIL] ") + name)
    n_ok = sum(1 for _, ok in checks if ok)
    print("SELFTEST %d/%d %s" % (n_ok, len(checks), "PASS" if n_ok == len(checks) else "FAIL"))
    return 0 if n_ok == len(checks) else 1


def main():
    ap = argparse.ArgumentParser(description="sim-only 相位锚定拟合诊断")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--t-lo", type=float, default=None)
    ap.add_argument("--t-hi", type=float, default=None)
    ap.add_argument("--r-m", type=float, default=0.255)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.trace:
        ap.error("--trace or --selftest required")
    rep = diagnose(a.trace, a.t_lo, a.t_hi, a.r_m)
    txt = json.dumps(rep, ensure_ascii=False, indent=1)
    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(txt)
    return 0 if rep.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
