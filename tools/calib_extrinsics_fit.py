#!/usr/bin/env python3
"""相机→云台外参 (R, t) 拟合：用“静止靶、多个云台姿态（可多个靶位）”的观测解 6DoF 外参。

模型（与 autoaim/pnp.py 同口径）：
  相机光学系 camera_opt：x 右、y 下、z 前
  云台系 gimbal(home)：x 前、y 左、z 上
  p_gimbal = R @ p_cam + t                              （R 行主序 9 值，t 米）
  对 pose (yaw, pitch)（state_yaw/state_pitch，yaw 左正，pitch 上正）：
      q_i = Ry(pitch_i) @ Rz(-yaw_i) @ P_g              （靶位 g 的固定点 P_g 在 home 系）
      R @ p_cam_i + t  ≈  q_i
  解 R∈SO(3)、t 及每个靶位的 P_g，最小化 Σ || R p_cam_i + t − q_i ||²。

数据 JSON（--samples）：
  {
    "intrinsics": {"fx":1301.3619,"fy":1301.3619,"cx":328.7832,"cy":318.6067,
                   "k1":-0.081795,"k2":0.125403,"p1":-0.008215,"p2":0.001897},
    "armor": {"width":0.133797,"height":0.052081},
    "samples": [
      {"pos": 0, "yaw_deg":0.0,"pitch_deg":0.0,"p_cam":[0.12,0.03,3.0]},  # 或给 "corners"
      {"pos": 1, "yaw_deg":10.0,"pitch_deg":2.0,"corners":[[u,v],[u,v],[u,v],[u,v]]}
    ]
  }
  · corners 顺序任意，按图像系质心极角排序为 TL,TR,BR,BL（与 pnp.py order_corners 一致）。
  · 建议 ≥2 个 pos（例如 2.5 m 与 5 m 两个静止靶位，或同一靶移一次位置），每组 ≥4 个姿态，
    总 ≥10 条；单一靶位+小角度只对 R 敏感，t 与 P 深度强相关，定不牢。

用法：
  python3 tools/calib_extrinsics_fit.py --samples calib_ext.json --out-json out_ext.json
  python3 tools/calib_extrinsics_fit.py --samples calib_ext.json --nominal config/competition_live.yaml
  python3 tools/calib_extrinsics_fit.py --selftest

判据（团队默认）：角度残差 RMS ≤ 0.5° 且 max ≤ 1.0°；分半拟合 ΔR < 0.5°、Δt < 20 mm；否则 WARN。
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import cv2
import numpy as np

R0_DEFAULT = np.array([0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0], float).reshape(3, 3)
T0_DEFAULT = np.array([0.10, 0.0, 0.0], float)


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    c = float(np.dot(a, b) / (na * nb))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    Rm = Ra.T @ Rb
    tr = max(-1.0, min(3.0, (np.trace(Rm) - 1.0) / 2.0))
    return math.degrees(math.acos(tr))


class _FitProblem:
    def __init__(self, yaw_deg, pitch_deg, p_cam, R0, t0, groups=None):
        self.yaw = np.radians(np.asarray(yaw_deg, float))
        self.pitch = np.radians(np.asarray(pitch_deg, float))
        self.pc = np.asarray(p_cam, float).reshape(-1, 3)
        self.R0 = np.asarray(R0, float).reshape(3, 3)
        self.t0 = np.asarray(t0, float).reshape(3)
        self.groups = np.asarray(groups if groups is not None else np.zeros(len(self.pitch)),
                                 int).reshape(-1)
        self.ng = int(self.groups.max()) + 1 if len(self.groups) else 0
        self.M = np.zeros((len(self.yaw), 3, 3))
        for i in range(len(self.yaw)):
            cy, sy = math.cos(self.yaw[i]), math.sin(self.yaw[i])
            cp, sp = math.cos(self.pitch[i]), math.sin(self.pitch[i])
            Rz_ny = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
            Ry_p = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
            self.M[i] = Ry_p @ Rz_ny

    def unpack(self, x):
        R_d, _ = cv2.Rodrigues(np.asarray(x[:3], float))
        return self.R0 @ R_d, np.asarray(x[3:6], float), np.asarray(x[6:], float).reshape(self.ng, 3)

    def res(self, x) -> np.ndarray:
        R, t, P = self.unpack(x)
        out = np.empty((len(self.pc), 3))
        for i in range(len(self.pc)):
            out[i] = R @ self.pc[i] + t - self.M[i] @ P[self.groups[i]]
        return out.reshape(-1)

    def init(self):
        P0 = []
        for g in range(self.ng):
            idx = np.where(self.groups == g)[0]
            est = np.array([self.M[i].T @ (self.R0 @ self.pc[i] + self.t0) for i in idx])
            P0.append(np.median(est, axis=0))
        return np.concatenate([np.zeros(3), self.t0, np.array(P0).reshape(-1)])

    def solve(self, max_iter=150):
        x = self.init()
        r = self.res(x)
        cost = 0.5 * float(np.dot(r, r))
        lam = 1e-3
        eps = 1e-6
        npar = len(x)
        for _ in range(max_iter):
            J = np.zeros((len(r), npar))
            for j in range(npar):
                dx = np.zeros(npar)
                dx[j] = eps * max(1.0, abs(x[j]))
                J[:, j] = (self.res(x + dx) - r) / dx[j]
            H = J.T @ J
            g = J.T @ r
            step = None
            for _k in range(8):
                try:
                    step = np.linalg.solve(H + lam * np.diag(np.maximum(np.diag(H), 1e-9)), -g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                xn = x + step
                rn = self.res(xn)
                cn = 0.5 * float(np.dot(rn, rn))
                if cn < cost:
                    x, r, cost = xn, rn, cn
                    lam = max(lam * 0.3, 1e-9)
                    break
                lam *= 10.0
            if step is None or float(np.linalg.norm(step)) < 1e-10:
                break
        return x, cost

    def metrics(self, x):
        R, t, P = self.unpack(x)
        angs, norms = [], []
        for i in range(len(self.pc)):
            vm = R @ self.pc[i] + t
            vp = self.M[i] @ P[self.groups[i]]
            angs.append(_angle_between(vm, vp))
            norms.append(float(np.linalg.norm(vm - vp)) * 1000.0)
        angs = np.asarray(angs)
        norms = np.asarray(norms)
        return {
            "rms_deg": float(np.sqrt(np.mean(angs ** 2))),
            "max_deg": float(np.max(angs)),
            "median_deg": float(np.median(angs)),
            "rms_mm": float(np.sqrt(np.mean(norms ** 2))),
            "max_mm": float(np.max(norms)),
            "worst_idx": int(np.argmax(angs)),
            "per_sample_deg": [round(float(a), 3) for a in angs],
        }


def _pnp_corners(corners, K, D, obj):
    pts = np.asarray(corners, float).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    img = pts[np.argsort(ang)].astype(np.float32)
    ok, _rv, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    return np.asarray(tvec, float).reshape(3)


def load_samples(path: str, R0=None, t0=None):
    d = json.load(open(path, encoding="utf-8"))
    samples = d.get("samples")
    if not isinstance(samples, list) or len(samples) < 4:
        raise SystemExit("samples 至少 4 条（建议 ≥10、≥2 个靶位、每靶位 ≥4 姿态）")
    intr = d.get("intrinsics")
    armor = d.get("armor") or {"width": 0.133797, "height": 0.052081}
    need_pnp = any(s.get("p_cam") is None for s in samples)
    K = D = obj = None
    if need_pnp:
        if not intr:
            raise SystemExit("样本含 corners 但缺 intrinsics")
        K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], float)
        D = np.array([intr.get("k1", 0), intr.get("k2", 0), intr.get("p1", 0),
                      intr.get("p2", 0), 0], float)
        w, h = float(armor["width"]), float(armor["height"])
        obj = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                        [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float32)
    yaw, pitch, pcs, pos_ids, src = [], [], [], [], []
    for i, s in enumerate(samples):
        if "yaw_deg" not in s or "pitch_deg" not in s:
            raise SystemExit(f"sample[{i}] 缺 yaw_deg/pitch_deg")
        if s.get("p_cam") is not None:
            pc = np.asarray(s["p_cam"], float).reshape(3)
            src.append("p_cam")
        else:
            pc = _pnp_corners(s.get("corners"), K, D, obj)
            if pc is None:
                raise SystemExit(f"sample[{i}] corners PnP 失败")
            src.append("corners")
        yaw.append(float(s["yaw_deg"]))
        pitch.append(float(s["pitch_deg"]))
        pcs.append(pc)
        pos_ids.append(s.get("pos", s.get("pos_id", 0)))
    uniq = []
    for v in pos_ids:
        if v not in uniq:
            uniq.append(v)
    groups = [uniq.index(v) for v in pos_ids]
    return {
        "yaw_deg": yaw, "pitch_deg": pitch, "p_cam": np.array(pcs), "groups": groups,
        "n_pos": len(uniq),
        "R0": R0 if R0 is not None else (np.asarray(d["nominal_R"], float).reshape(3, 3)
                                         if d.get("nominal_R") else R0_DEFAULT),
        "t0": t0 if t0 is not None else (np.asarray(d["nominal_t"], float)
                                         if d.get("nominal_t") else T0_DEFAULT),
        "source": src,
    }


def _fit(prob: _FitProblem):
    x, _cost = prob.solve()
    R, t, P = prob.unpack(x)
    return x, R, t, P, prob.metrics(x)


def _split_idx(groups):
    g = np.asarray(groups, int)
    half0, half1 = [], []
    for grp in sorted(set(g.tolist())):
        idx = np.where(g == grp)[0]
        half0.extend(idx[::2].tolist())
        half1.extend(idx[1::2].tolist())
    return np.array(sorted(half0), int), np.array(sorted(half1), int)


def run_fit(data: dict):
    yaw = np.asarray(data["yaw_deg"], float)
    pitch = np.asarray(data["pitch_deg"], float)
    pc = np.asarray(data["p_cam"], float)
    groups = np.asarray(data["groups"], int)
    prob = _FitProblem(yaw, pitch, pc, data["R0"], data["t0"], groups)
    x0 = prob.init()
    m0 = prob.metrics(x0)
    x, R, t, P, m = _fit(prob)
    res = {"R": R, "t": t, "P_home": P, "metrics": m, "nominal": m0, "n_pos": int(data["n_pos"])}
    have_split = False
    if len(pc) >= 8:
        i0, i1 = _split_idx(groups)
        if len(i0) >= 4 and len(i1) >= 4:
            p2a = _FitProblem(yaw[i0], pitch[i0], pc[i0], data["R0"], data["t0"], groups[i0])
            p2b = _FitProblem(yaw[i1], pitch[i1], pc[i1], data["R0"], data["t0"], groups[i1])
            _, Ra, ta, Pa, ma = _fit(p2a)
            _, Rb, tb, Pb, mb = _fit(p2b)
            res["split"] = {
                "n": [int(len(i0)), int(len(i1))],
                "dR_deg": _rot_angle_deg(Ra, Rb),
                "dt_mm": float(np.linalg.norm(ta - tb) * 1000.0),
                "dP_mm": float(np.linalg.norm(Pa - Pb) * 1000.0),
                "rms_deg": [ma["rms_deg"], mb["rms_deg"]],
            }
            have_split = True
    res["have_split"] = have_split
    return res


def _fmt_out(res: dict):
    R, t = res["R"], res["t"]
    m, m0 = res["metrics"], res["nominal"]
    print("== 拟合结果 ==")
    print("  R_fit =", [round(float(v), 5) for v in R.reshape(-1)])
    print("  t_fit_m =", [round(float(v), 4) for v in t])
    print("  P_home_m =", [[round(float(v), 3) for v in p] for p in res["P_home"]], f"(靶位数 {res['n_pos']})")
    print(f"  残差: 角度 RMS {m['rms_deg']:.3f}° max {m['max_deg']:.3f}° (中位 {m['median_deg']:.3f}°) | "
          f"3D RMS {m['rms_mm']:.1f} mm max {m['max_mm']:.1f} mm，最差样本 #{m['worst_idx']}")
    print(f"  名义(R0,t0)残差对比: 角度 RMS {m0['rms_deg']:.3f}° max {m0['max_deg']:.3f}°")
    if res.get("have_split"):
        s = res["split"]
        print(f"  分半稳定性(n={s['n']}): ΔR {s['dR_deg']:.3f}° / Δt {s['dt_mm']:.1f} mm / "
              f"ΔP {s['dP_mm']:.1f} mm（半集 RMS {s['rms_deg'][0]:.3f}/{s['rms_deg'][1]:.3f}°）")
    else:
        print("  （未做分半稳定性：需要 ≥8 条且各靶位至少 2 条）")
    ok_rms = m["rms_deg"] <= 0.5 and m["max_deg"] <= 1.0
    print("  判定 残差:", "PASS" if ok_rms else "WARN/FAIL（>0.5° RMS 或 >1.0° max：查同步/符号/机械/样本）")
    if res.get("have_split"):
        ok_s = res["split"]["dR_deg"] < 0.5 and res["split"]["dt_mm"] < 20.0
        print("  判定 稳定性:", "PASS" if ok_s else "WARN（分半差异偏大：查姿态/靶位覆盖、时同步、角点精度）")
    print("\n写入 config/competition_live.yaml 的 extrinsics（同时同步 calibration.yaml，记录 hash/日期/人员）：")
    print("  R: [" + ", ".join(f"{float(v):.6f}" for v in R.reshape(-1)) + "]")
    print("  t: [" + ", ".join(f"{float(v):.4f}" for v in t) + "]")


def selftest() -> int:
    rng = np.random.default_rng(7)
    R_true = cv2.Rodrigues(np.array([0.025, -0.018, 0.035], float))[0] @ R0_DEFAULT
    t_true = np.array([0.108, 0.012, -0.006])
    P_true = {0: np.array([2.6, 0.15, -0.08]), 1: np.array([5.0, -0.25, 0.04])}
    # 姿态覆盖：yaw ±35°、pitch ±20°（指南要求：小角度覆盖会让 R 的 pitch 分量与靶深度耦合，定不准）
    poses = [
        (0, -35, -12), (0, -22, 12), (0, -10, 20), (0, 0, 0), (0, 10, -12), (0, 24, 16), (0, 35, -6),
        (1, -30, 8), (1, -12, -16), (1, 0, 14), (1, 12, -10), (1, 26, 15), (1, 36, -4),
    ]
    yaw = [p[1] for p in poses]
    pitch = [p[2] for p in poses]
    groups = [p[0] for p in poses]
    pc = []
    for g, y, p in poses:
        yr, pr = math.radians(y), math.radians(p)
        Rz_ny = np.array([[math.cos(yr), math.sin(yr), 0], [-math.sin(yr), math.cos(yr), 0], [0, 0, 1]])
        Ry_p = np.array([[math.cos(pr), 0, math.sin(pr)], [0, 1, 0], [-math.sin(pr), 0, math.cos(pr)]])
        q = Ry_p @ Rz_ny @ P_true[g]
        pc.append(R_true.T @ (q - t_true) + rng.normal(0, 0.002, 3))  # 2 mm 噪声
    data = {"yaw_deg": yaw, "pitch_deg": pitch, "p_cam": np.array(pc), "groups": groups,
            "n_pos": 2, "R0": R0_DEFAULT, "t0": T0_DEFAULT, "source": ["p_cam"] * len(pc)}
    res = run_fit(data)
    dR = _rot_angle_deg(R_true, res["R"])
    dt = float(np.linalg.norm(t_true - res["t"]) * 1000.0)
    dP = max(float(np.linalg.norm(P_true[g] - res["P_home"][g]) * 1000.0) for g in (0, 1))
    print(f"selftest: R 误差 {dR:.3f}°, t 误差 {dt:.2f} mm, P 误差 {dP:.2f} mm, "
          f"残差 RMS {res['metrics']['rms_deg']:.3f}°, 分半 {res['split']['dR_deg']:.3f}°/{res['split']['dt_mm']:.1f}mm")
    ok = dR < 0.3 and dt < 10.0 and dP < 15.0 and res["metrics"]["rms_deg"] < 0.5
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="相机→云台外参 (R,t) 拟合（同靶/多靶位多姿态法）")
    ap.add_argument("--samples", help="样本 JSON 路径")
    ap.add_argument("--out-json", default="", help="把拟合结果写入 JSON（留档）")
    ap.add_argument("--nominal", default="", help="读 config yaml 的 extrinsics 作名义 R0/t0（不给 samples 时只评估名义残差）")
    ap.add_argument("--selftest", action="store_true", help="合成数据自检")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.samples:
        ap.print_help()
        return 2
    R0 = t0 = None
    if a.nominal:
        import yaml
        cfg = yaml.safe_load(open(a.nominal, encoding="utf-8"))
        ex = cfg.get("extrinsics", {})
        R0 = np.asarray(ex.get("R", R0_DEFAULT), float).reshape(3, 3)
        t0 = np.asarray(ex.get("t", T0_DEFAULT), float).reshape(3)
    data = load_samples(a.samples, R0=R0, t0=t0)
    res = run_fit(data)
    _fmt_out(res)
    if a.out_json:
        def enc(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(type(o))
        json.dump(res, open(a.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=enc)
        print("saved ->", a.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
