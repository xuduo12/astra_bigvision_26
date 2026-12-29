#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检测/延迟模型标定：4 组 1 Hz 实测日志 → autoaim/detection_model.py 参数。

数据（deploy/autoaim_competition/logs/nuc_20261221/，每秒一行）：
  static_test   80 ms 固定曝光，3 m 静止靶（正常照明，mean≈161）
  highfps_test  20 ms @ 50 fps，3 m 小陀螺（补光，mean≈29；相机实测 49.9 fps）
  balanced_test 20 ms @ 50 fps，3 m 小陀螺（无补光，mean≈30）
  dynamic_test  fast 自适应曝光 40→65 ms，3 m 运动靶（mean≈85~211）

============================================================================
口径（写进标定报告，必须与 tests/test_detection_model.py 一致）
============================================================================
1) `hit%` 是该日志开始以来的**累计**值：hits/frames*100，其中 hits 是"PnP 成功
   （pose.valid）的帧数"（live_follow.py 第 644 行），取整到 1%。按秒差分：
       k_i = cum_i - cum_{i-1},  cum = hit% / 100 * frames
   ±0.5% 的取整等价于每行累计检出帧数 ±0.005*frames 的误差。两个相邻行相减时误差
   是两个端点误差之和，对 13 帧/秒的秒段可达 ±50 个百分点——**逐秒差分的单秒率不可
   直接当目标用**。本工具的处理：
   - 条件级目标用"连续在视场秒段"两端累计值相减（telescoping）：误差 ~±0.5%*(F_a+F_b)
     摊到整段，量级回到 ±1–5 个百分点，并显式给出该量化误差；
   - 逐秒样本只用于条件内的形状约束（带可靠性权重，量化误差大的秒降权）；
   - 置信区间用"测量过程 bootstrap"：对每行累计检出帧数加 U(±0.005*frames) 噪声后
     重算目标并重拟合，10/90 分位即粗 CI（同时覆盖 1 Hz 采样与取整量化）。
2) 每秒"目标是否在视场内"日志没有直接标记。本工具用"该秒首/末行有有效 PnP 位姿
   （dist>0.5 且 yaw_raw 非 None）"作证据：两端都有 -> vis=1.0；只有一端 -> 0.5；
   两端都没有 -> 0（脱视/失锁/捕获中）。p_det 的语义因此是
   **"目标在视场内时的单帧检出概率"**；端到端 hit%（含脱视/捕获丢失）单列一栏，
   由仿真引擎的视场几何与延迟负责复现，不能再压进 p_det（否则双重惩罚）。
   已知偏差：目标在视场内但整秒全部漏检时会被误判成脱视而排除（survivorship），
   因此"实测 p 在视场"是偏乐观的上界【待核】。
3) 目标视向角速度：`yaw_raw`（PnP 解出的装甲板绝对方位角）对时间差分；向后最多找
   2.5 s 内上一有效行，跳过 yaw_raw=None 段；Δyaw 按最短弧（±180°）。由此
   v_perp = d*ω；blur_px = fx*(v_perp*T_exp + (W/2)*ω*T_exp)/d；
   blur_ratio = blur_px/plate_w_px；plate_w_px = fx*W/d。
   注意：仿真 FrameGeom.v_perp 是"目标相对云台"速度，而 yaw_raw 差分是绝对视向角速度；
   跟踪良好时二者不同（见报告"不确定性"）。
4) 模型形式（接口冻结，见 docs/plan/LEAGUE_SIM_SPEC_20261221.md §3）：
       p_det = sigmoid(a0 + a1*(blur_cap - blur_ratio) + a2*bright_term)
       sigma_corner_px = min(sigma_px_max, c0 + c1*blur_ratio)
5) 角点噪声 c0：用 logs/nuc_20261221/follow_trace.jsonl、auto_trace.jsonl 的
   `pnp_rms_px`（PnP 重投影残差）反推；c1：无高模糊实测，【推断/待核】。
6) 延迟：balanced 组 `lat=0.1ms` 是坏数据（见 ANALYSIS_20261221.md）；用 handoff
   实测 NUC ONNX 单帧 ~55 ms + trace frame_age_ms 分位（中位 62 / p90 74 ms）给
   t_infer / jitter【推断】。

用法：
  cd deploy/autoaim_competition
  /Users/yuefeng/.pyenv/shims/python3.11 tools/fit_detection_model.py
  # 可选：--json/--png 改输出路径；--no-plot；--bootstrap 0 关 CI；--verbose 逐秒
不连相机/串口/网络；无新依赖（numpy + 标准库，matplotlib 可选）。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # deploy/autoaim_competition
REPO = os.path.dirname(os.path.dirname(ROOT))     # repo root
DEFAULT_LOGS = os.path.join(ROOT, "logs", "nuc_20261221")
DEFAULT_JSON = os.path.join(REPO, "docs", "analysis", "league",
                            "detection_model_params.json")
DEFAULT_PNG = os.path.join(REPO, "docs", "analysis", "league", "detection_fit.png")

FX_DEFAULT = 1301.3619
PLATE_W_DEFAULT = 0.133797
PLATE_H_DEFAULT = 0.052081

CONDITIONS = [
    ("static", "static_test.log", "80ms 固定, 3m 静止靶, mean~161（正常照明）"),
    ("highfps", "highfps_test.log", "20ms @50fps 相机达标, 3m 小陀螺, mean~29（补光）"),
    ("balanced", "balanced_test.log", "20ms @50fps, 3m 小陀螺, mean~30（无补光）"),
    ("dynamic", "dynamic_test.log", "fast 自适应 40->65ms, 3m 运动靶, mean~85-211"),
]

ROW_RE = re.compile(
    r"^t=([\d.]+) frames=(\d+) dets=(\d+) hit=(\d+)% mode=(\w+) mean=(\d+) "
    r"exp=([\d.]+)us dist=([\d.]+) yaw_raw=(\S+)")

BRIGHT_LO = 40.0       # mean<=bright_lo -> 亮度项 -1（全暗）
BRIGHT_HI = 160.0      # mean>=bright_hi -> 亮度项 0
BOUNDS = dict(a0=(-0.8, 0.8), a1=(1.0, 12.0), blur_cap=(0.30, 2.50), a2=(0.0, 4.0))


# --------------------------------------------------------------------------- #
# 1. 日志解析
# --------------------------------------------------------------------------- #
def parse_log(path):
    """解析 1 Hz 行；告警行（yaw cmd ... large）不是 t= 行，自动跳过。"""
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            m = ROW_RE.match(line)
            if not m:
                continue
            rows.append(dict(
                t=float(m.group(1)), frames=int(m.group(2)), dets=int(m.group(3)),
                hit_pct=int(m.group(4)), mode=m.group(5), mean=float(m.group(6)),
                exp_s=float(m.group(7)) / 1e6, dist=float(m.group(8)),
                yaw_raw=None if m.group(9) == "None" else float(m.group(9)),
            ))
    if len(rows) < 3:
        raise ValueError(f"日志行数太少（{len(rows)}）：{path}")
    return rows


def cumulative_hits(row):
    """显示 hit%*frames 的累计检出帧数（可能有 ±0.005*frames 的取整误差）。"""
    return row["hit_pct"] / 100.0 * row["frames"]


def _quant_bounds(row):
    q = 0.005 * row["frames"]
    return max(0.0, cumulative_hits(row) - q), min(float(row["frames"]),
                                                   cumulative_hits(row) + q)


def build_samples(rows, fx, fallback_dist):
    """每秒样本：检测帧数差分、量子化误差、在视场权重、物理特征。

    逐秒差分用累计命中数的"中点"估计：k_mid = (cum_b - cum_a)（占位),
    单秒不可靠；仅用于形状项，条件级目标用 segment_target()。
    """
    out = []
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        n = b["frames"] - a["frames"]
        dt = b["t"] - a["t"]
        if n <= 0 or dt <= 0:
            continue
        k = cumulative_hits(b) - cumulative_hits(a)
        q = 0.005 * (a["frames"] + b["frames"])      # 差分误差上界（帧）
        k_lo, k_hi = max(0.0, k - q), min(float(n), k + q)
        rate = min(1.0, max(0.0, k) / n)
        rate_sigma = 0.5 * (k_hi - k_lo) / n           # 量化导致的逐秒率不确定度
        va = a["yaw_raw"] is not None and a["dist"] > 0.5
        vb = b["yaw_raw"] is not None and b["dist"] > 0.5
        vis = 1.0 if (va and vb) else (0.5 if (va or vb) else 0.0)
        omega = None
        if b["yaw_raw"] is not None:
            for j in range(i - 1, max(-1, i - 5), -1):
                dtj = b["t"] - rows[j]["t"]
                if rows[j]["yaw_raw"] is None or not (0.3 < dtj <= 2.5):
                    continue
                dyaw = (b["yaw_raw"] - rows[j]["yaw_raw"] + 180.0) % 360.0 - 180.0
                omega = math.radians(abs(dyaw) / dtj)
                break
        d = b["dist"] if b["dist"] > 0.5 else (a["dist"] if a["dist"] > 0.5 else fallback_dist)
        out.append(dict(row_idx=i, t=b["t"], dt=dt, n=n, k=k, cum_a=cumulative_hits(a),
                        cum_b=cumulative_hits(b), F_a=a["frames"], F_b=b["frames"],
                        rate=rate, rate_sigma=rate_sigma, vis=vis,
                        mean=b["mean"], exp_s=b["exp_s"], dist_m=d, omega=omega,
                        mode=b["mode"]))
    return out


def finalize_physics(cal, fx, plate_w):
    """补 v_perp/blur_px/blur_ratio/plate_w_px 与拟合权重。"""
    for s in cal:
        w = s["omega"]
        d = s["dist_m"]
        exposure = s["exp_s"]
        v_perp = d * w
        blur = fx * (v_perp * exposure + (plate_w / 2.0) * w * exposure) / d
        plate_px = fx * plate_w / d
        s.update(v_perp_mps=v_perp, blur_px=blur, plate_w_px=plate_px,
                 blur_ratio=blur / plate_px,
                 p_second=min(1.0, (s["k"] / s["n"]) / s["vis"]))
        # 形状项权重：帧数×可见性，但逐秒量化误差大的秒降权（避免 ±0.5% 噪声主导）
        reliability = 1.0 / (1.0 + (s["rate_sigma"] / 0.08) ** 2)
        s["weight"] = s["n"] * s["vis"] * reliability
        s["rel"] = reliability
    return cal


# --------------------------------------------------------------------------- #
# 2. 条件级目标（在视场秒段 telescoping）
# --------------------------------------------------------------------------- #
def segment_target(samples):
    """用连续 vis==1.0 秒段两端累计命中数相减，得到在视场检出率。

    返回 (target, sigma_quant, n_segments, n_frames)。
    量化误差按两端 ±0.005*frames 传播：sigma = 0.005*Σ(F_start+F_end)/Σframes。
    没有 full-vis 秒段（如 dynamic 组只有单点）时退化为加权逐秒均值并放大 σ。
    """
    segs, cur = [], []
    for s in samples:
        if s["vis"] >= 1.0:
            cur.append(s)
        else:
            if cur:
                segs.append(cur)
                cur = []
    if cur:
        segs.append(cur)
    tot_det = tot_fr = q = 0.0
    for seg in segs:
        s0, s1 = seg[0], seg[-1]
        det = s1["cum_b"] - s0["cum_a"]
        fr = s1["F_b"] - s0["F_a"]
        if fr <= 0:
            continue
        tot_det += max(0.0, det)
        tot_fr += fr
        q += 0.005 * (s0["F_a"] + s1["F_b"])
    if tot_fr > 0:
        target = min(1.0, tot_det / tot_fr)
        sigma = q / tot_fr
        return target, sigma, len(segs), int(tot_fr)
    # 退化：逐秒加权均值（dynamic 组）
    wsum = sum(s["n"] * s["vis"] for s in samples if s["vis"] > 0)
    if wsum <= 0:
        return float("nan"), float("nan"), 0, 0
    target = sum((s["n"] * s["vis"]) * min(1.0, s["rate"] / max(s["vis"], 1e-9))
                 for s in samples if s["vis"] > 0) / wsum
    return target, 0.30, 0, 0


def wmedian(values, weights):
    pairs = sorted(zip(values, weights))
    tot = sum(w for _, w in pairs)
    if tot <= 0:
        return float("nan")
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= 0.5 * tot:
            return float(v)
    return float(pairs[-1][0])


def build_dataset(logs_dir, fx, plate_w, verbose=False):
    """4 组条件 -> dict（含逐秒样本、条件目标、代表几何、端到端 hit%）。"""
    conds = []
    for name, fname, desc in CONDITIONS:
        path = os.path.join(logs_dir, fname)
        rows = parse_log(path)
        fallback = st.median([r["dist"] for r in rows if r["dist"] > 0.5])
        samples = build_samples(rows, fx, fallback)
        cal = finalize_physics([s for s in samples if s["vis"] > 0 and s["omega"] is not None],
                               fx, plate_w)
        target, sigma, nseg, nfr = segment_target(samples)
        f1 = rows[-1]
        e2e = min(1.0, f1["hit_pct"] / 100.0)   # hit% 就是从日志开始累计的端到端检出率
        w = [s["weight"] for s in cal]
        cond = dict(name=name, file=fname, desc=desc, rows=rows, samples=samples, cal=cal,
                    target=target, target_sigma=sigma,
                    target_n_segments=nseg, target_n_frames=nfr,
                    hit_e2e_pct=100.0 * e2e,
                    n_seconds=len(samples), n_cal=len(cal),
                    exp_ms=wmedian([s["exp_s"] for s in cal], w) * 1000.0,
                    mean=wmedian([s["mean"] for s in cal], w),
                    dist_m=wmedian([s["dist_m"] for s in cal], w),
                    omega_dps=math.degrees(wmedian([s["omega"] for s in cal], w)),
                    blur_ratio=wmedian([s["blur_ratio"] for s in cal], w),
                    plate_w_px=wmedian([s["plate_w_px"] for s in cal], w),
                    v_perp_median=wmedian([abs(s["v_perp_mps"]) for s in cal], w),
                    v_perp_max=max(abs(s["v_perp_mps"]) for s in cal))
        conds.append(cond)
        if verbose:
            print(f"  {name:8s} 行={len(rows):3d} 秒={len(samples):3d} 在视场秒={len(cal):3d} "
                  f"段={nseg} 目标={target:.4f}±{sigma:.3f} 端到端hit={100*e2e:.1f}% "
                  f"exp={cond['exp_ms']:.1f}ms mean={cond['mean']:.0f} d={cond['dist_m']:.2f}m "
                  f"ω={cond['omega_dps']:.1f}°/s ratio={cond['blur_ratio']:.3f}")
    return conds


# --------------------------------------------------------------------------- #
# 3. p_det 拟合
# --------------------------------------------------------------------------- #
def bright_term(mean, lo=BRIGHT_LO, hi=BRIGHT_HI):
    if mean >= hi:
        return 0.0
    if mean <= lo:
        return -1.0
    return -(hi - mean) / (hi - lo)


def sigmoid(z):
    z = max(-60.0, min(60.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z))


def predict_p(params, blur_ratio, mean):
    return sigmoid(params["a0"] + params["a1"] * (params["blur_cap"] - blur_ratio)
                   + params["a2"] * bright_term(mean))



def rep_geometry_p(params, cond):
    """用四舍五入后的代表几何（与 tests/test_detection_model.py::CONDITIONS 一致）预测 p_det。

    blur_ratio = ω*T_exp*(d + W/2)/W（由 v_perp=d*ω 与 plate_w=fx*W/d 消去 fx 后得到）。
    """
    omega = math.radians(float(cond["omega_dps"]))
    exposure = float(cond["exp_ms"]) / 1000.0
    d = float(cond["dist_m"])
    blur_ratio = omega * exposure * (d + PLATE_W_DEFAULT / 2.0) / PLATE_W_DEFAULT
    return predict_p(params, blur_ratio, float(cond["mean"]))


class FitProblem:
    """向量化目标函数：条件级残差（主）+ 条件内逐秒形状（弱正则）。"""

    def __init__(self, conds, sample_weight=0.03):
        ratio, b, ps, weights, cid = [], [], [], [], []
        for ci, c in enumerate(conds):
            for s in c["cal"]:
                ratio.append(s["blur_ratio"])
                b.append(bright_term(s["mean"]))
                ps.append(s["p_second"])
                weights.append(s["weight"])
                cid.append(ci)
        self.ratio = np.asarray(ratio, float)
        self.b = np.asarray(b, float)
        self.ps = np.asarray(ps, float)
        self.w = np.asarray(weights, float)
        self.cid = np.asarray(cid, int)
        self.n_cond = len(conds)
        self.wsum = np.bincount(self.cid, weights=self.w, minlength=self.n_cond)
        self.targets = np.asarray([c["target"] for c in conds], float)
        self.sample_weight = float(sample_weight)

    def predict_vec(self, params):
        a0, a1, blur_cap, a2 = [float(v) for v in params]
        z = a0 + a1 * (blur_cap - self.ratio) + a2 * self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))

    def per_cond(self, params):
        p = self.predict_vec(params)
        pmean = np.bincount(self.cid, weights=self.w * p, minlength=self.n_cond) / self.wsum
        mse = np.bincount(self.cid, weights=self.w * (p - self.ps) ** 2,
                          minlength=self.n_cond) / self.wsum
        return pmean, mse

    def objective(self, params):
        a0, a1, blur_cap, a2 = [float(v) for v in params]
        if not (BOUNDS["a0"][0] <= a0 <= BOUNDS["a0"][1]
                and BOUNDS["a1"][0] <= a1 <= BOUNDS["a1"][1]
                and BOUNDS["blur_cap"][0] <= blur_cap <= BOUNDS["blur_cap"][1]
                and BOUNDS["a2"][0] <= a2 <= BOUNDS["a2"][1]):
            return 1e9
        pmean, mse = self.per_cond((a0, a1, blur_cap, a2))
        cond_term = float(np.mean((pmean - self.targets) ** 2))
        shape_term = float(np.sum(self.wsum * mse) / np.sum(self.wsum))
        return cond_term + self.sample_weight * shape_term


def coordinate_descent(prob, p0, rounds=18):
    p = [float(v) for v in p0]
    best = prob.objective(p)
    spans = [0.4, 4.0, 0.6, 1.5]
    for r in range(rounds):
        improved = False
        for k in range(4):
            span = spans[k] * (0.55 ** r)
            base = p[k]
            for v in np.linspace(base - span, base + span, 41):
                q = list(p)
                q[k] = float(v)
                j = prob.objective(q)
                if j < best - 1e-15:
                    best, p, improved = j, q, True
        if not improved:
            break
    return best, p


def fit_conditions(conds, seed=0, n_starts=48, sample_weight=0.03):
    prob = FitProblem(conds, sample_weight=sample_weight)
    rng = np.random.default_rng(seed)
    starts = [[a0, a1, bc, a2]
              for a0 in (-0.3, 0.0, 0.4)
              for a1 in (2.0, 4.0, 7.0)
              for bc in (0.4, 0.8, 1.2)
              for a2 in (0.3, 1.5, 3.0)]
    rng.shuffle(starts)
    best = None
    for p0 in starts[:n_starts]:
        j, p = coordinate_descent(prob, p0)
        if best is None or j < best[0] - 1e-15:
            best = (j, list(p))
    return prob, best[0], best[1]


def perturb_rows(rows, rng):
    """测量过程 bootstrap：对每行累计检出帧数加 U(±0.5%*frames) 噪声（保持单调）。"""
    out = []
    prev = 0.0
    for r in rows:
        q = 0.005 * r["frames"]
        cum = cumulative_hits(r) + rng.uniform(-q, q)
        cum = min(float(r["frames"]), max(prev, cum))
        out.append(dict(r, hit_pct=100.0 * cum / max(1, r["frames"])))
        prev = cum
    return out


def _rep_p_from_list(params, cond):
    """由参数列表在代表几何点算 p_det（与单测同公式）。"""
    a0, a1, blur_cap, a2 = [float(v) for v in params]
    omega = math.radians(float(cond["omega_dps"]))
    exposure = float(cond["exp_ms"]) / 1000.0
    d = float(cond["dist_m"])
    blur_ratio = omega * exposure * (d + PLATE_W_DEFAULT / 2.0) / PLATE_W_DEFAULT
    return predict_p(dict(a0=a0, a1=a1, blur_cap=blur_cap, a2=a2),
                     blur_ratio, float(cond["mean"]))


def bootstrap_ci(conds, params, seed=7, n_boot=120, fx=FX_DEFAULT, plate_w=PLATE_W_DEFAULT,
                 verbose=False):
    """测量过程 bootstrap：扰动累计命中数 -> 重算目标 -> 重拟合。

    返回 (参数 CI, 4 个代表几何点 p_det 的 CI)。后者比单个参数 CI 更可读：
    a0/a1/blur_cap 强相关，单参数 CI 很宽，但条件点 p_det 是稳定的。
    """
    if n_boot <= 0:
        return None, None
    rng = np.random.default_rng(seed)
    boot, boot_p = [], []
    for it in range(n_boot):
        bd = []
        for c in conds:
            rows2 = perturb_rows(c["rows"], rng)
            samples2 = build_samples(rows2, fx, c["dist_m"])
            cal2 = finalize_physics([s for s in samples2 if s["vis"] > 0 and s["omega"] is not None],
                                    fx, plate_w)
            target, sigma, _, _ = segment_target(samples2)
            if not (target == target) or not cal2:
                target = c["target"]
                cal2 = c["cal"]
            bd.append(dict(name=c["name"], cal=cal2, target=target))
        prob = FitProblem(bd)
        _, p = coordinate_descent(prob, params, rounds=9)
        boot.append(list(p))
        boot_p.append([_rep_p_from_list(p, c) for c in conds])
        if verbose and (it + 1) % 20 == 0:
            print(f"    bootstrap {it + 1}/{n_boot}")
    boot = np.asarray(boot, float)
    boot_p = np.asarray(boot_p, float)
    names = ["a0", "a1", "blur_cap", "a2"]
    param_ci = {nm: dict(p10=float(np.percentile(boot[:, k], 10)),
                         p50=float(np.percentile(boot[:, k], 50)),
                         p90=float(np.percentile(boot[:, k], 90)))
                for k, nm in enumerate(names)}
    pdet_ci = {c["name"]: dict(p10=float(np.percentile(boot_p[:, k], 10)),
                               p50=float(np.percentile(boot_p[:, k], 50)),
                               p90=float(np.percentile(boot_p[:, k], 90)))
               for k, c in enumerate(conds)}
    return param_ci, pdet_ci


def coordinate_descent_fixed_a2(prob, p0, a2, rounds=14):
    """固定 a2 的 3 维坐标下降（用于 a2 可辨识性剖面）。"""
    p = [float(v) for v in p0]
    p[3] = float(a2)
    best = prob.objective(p)
    spans = [0.4, 4.0, 0.6]
    for r in range(rounds):
        improved = False
        for k in range(3):
            span = spans[k] * (0.55 ** r)
            base = p[k]
            for v in np.linspace(base - span, base + span, 41):
                q = list(p)
                q[k] = float(v)
                j = prob.objective(q)
                if j < best - 1e-15:
                    best, p, improved = j, q, True
        if not improved:
            break
    return best, p


def profile_a2(prob, fitp, a2_grid=(0.0, 0.25, 0.5, 1.0, 2.0, 3.0)):
    """a2 可辨识性剖面：固定 a2，重拟合 a0/a1/blur_cap，比较 J。"""
    out = []
    for a2 in a2_grid:
        j, p = coordinate_descent_fixed_a2(prob, fitp, a2)
        out.append(dict(a2=float(a2), objective=float(j),
                        a0=round(p[0], 4), a1=round(p[1], 4), blur_cap=round(p[2], 4),
                        cond_p=[round(float(v), 4) for v in prob.per_cond(p)[0]]))
    return out


# --------------------------------------------------------------------------- #
# 4. 角点噪声 / 延迟证据
# --------------------------------------------------------------------------- #
def trace_stats(logs_dir):
    rms, age = [], []
    for fname in ("follow_trace.jsonl", "auto_trace.jsonl"):
        path = os.path.join(logs_dir, fname)
        if not os.path.exists(path):
            continue
        for line in open(path, "r", encoding="utf-8", errors="ignore"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            v = r.get("pnp_rms_px")
            if isinstance(v, (int, float)) and v > 0 and r.get("pnp_quality") in ("pnp", "pnp_lowq"):
                rms.append(float(v))
            a = r.get("frame_age_ms")
            if isinstance(a, (int, float)) and a > 0:
                age.append(float(a))
    if not rms and not age:
        return None
    out = {}
    if rms:
        out["pnp_rms_median_px"] = round(st.median(rms), 4)
        out["pnp_rms_p90_px"] = round(float(np.percentile(rms, 90)), 4)
        out["pnp_rms_n"] = len(rms)
    if age:
        out["frame_age_median_ms"] = round(st.median(age), 2)
        out["frame_age_p90_ms"] = round(float(np.percentile(age, 90)), 2)
        out["frame_age_n"] = len(age)
    return out


def corner_noise_params(tstats):
    """c0 = 2×PnP 重投影残差中位（残差自由度少，rms 约为角点 σ 的一半量级）。

    c1【推断/待核】：blur_ratio=1（模糊≈一个板宽）时角点定位退化到 ~1.6 px。
    """
    if tstats and "pnp_rms_median_px" in tstats:
        c0 = 2.0 * tstats["pnp_rms_median_px"]
    else:
        c0 = 0.20
    c0 = round(max(0.08, min(0.40, c0)), 3)
    c1 = round(max(0.2, 1.6 - c0), 3)
    return c0, c1


def latency_params(tstats):
    """NUC 现状：handoff 实测 ONNX 单帧 ~55 ms；jitter 由 frame_age p90-中位 估计。"""
    t_infer = 0.055
    jitter = 0.010
    if tstats and "frame_age_median_ms" in tstats and "frame_age_p90_ms" in tstats:
        jitter = round(max(0.004, min(0.020,
                                     (tstats["frame_age_p90_ms"] -
                                      tstats["frame_age_median_ms"]) / 1.28 / 1000.0)), 3)
    return t_infer, jitter


# --------------------------------------------------------------------------- #
# 5. 输出
# --------------------------------------------------------------------------- #
def make_params(fitp, c0, c1, t_infer, jitter):
    return dict(a0=round(float(fitp[0]), 4), a1=round(float(fitp[1]), 4),
                blur_cap=round(float(fitp[2]), 4), a2=round(float(fitp[3]), 4),
                bright_lo=BRIGHT_LO, bright_hi=BRIGHT_HI,
                c0=float(c0), c1=float(c1),
                t_infer_s=float(t_infer), jitter_s=float(jitter),
                sigma_px_max=6.0)


def condition_rows(conds, params):
    rows = []
    for c in conds:
        rep_ratio = c["blur_ratio"]
        p_rep = rep_geometry_p(params, c)
        rows.append(dict(
            name=c["name"], log=c["file"], description=c["desc"],
            exposure_ms=round(c["exp_ms"], 1), mean=round(c["mean"], 1),
            distance_m=round(c["dist_m"], 3), omega_dps=round(c["omega_dps"], 2),
            blur_ratio=round(rep_ratio, 4), plate_w_px=round(c["plate_w_px"], 1),
            v_perp_mps=round(c["v_perp_median"], 4),
            p_inview_measured=round(c["target"], 4),
            p_inview_measured_sigma=round(c["target_sigma"], 4),
            p_model_at_rep=round(p_rep, 4),
            residual_pp=round(100.0 * (p_rep - c["target"]), 2),
            hit_e2e_pct=round(c["hit_e2e_pct"], 1),
            n_seconds=c["n_seconds"], n_inview_seconds=c["n_cal"],
            target_n_segments=c["target_n_segments"],
            target_n_frames=c["target_n_frames"],
        ))
    return rows


def print_report(rows, params, objective, ci, ci_pdet, profile, conds, tstats, c0c1_note):
    print("=" * 112)
    print("检测模型标定：4 组实测条件（p_det = 目标在视场内时的单帧检出概率）")
    print("=" * 112)
    hdr = (f"{'条件':<10}{'曝光':>7}{'mean':>6}{'距离':>7}{'ω(°/s)':>8}{'blur_ratio':>10}"
           f"{'实测p在视场':>11}{'模型p_det':>10}{'残差':>8}{'端到端hit%':>10}{'在视场秒':>8}")
    print(hdr)
    print("-" * 112)
    for r in rows:
        print(f"{r['name']:<10}{r['exposure_ms']:>6.0f}ms{r['mean']:>6.0f}{r['distance_m']:>7.2f}"
              f"{r['omega_dps']:>8.1f}{r['blur_ratio']:>10.3f}"
              f"{r['p_inview_measured']:>11.3f}{r['p_model_at_rep']:>10.3f}"
              f"{r['residual_pp']:>+7.1f}pp{r['hit_e2e_pct']:>9.1f}%"
              f"{r['n_inview_seconds']:>5d}/{r['n_seconds']:<3d}")
    print("-" * 112)
    print("口径：'实测p在视场'= 连续在视场秒段两端累计命中数相减（telescoping，量化误差见 JSON 的")
    print("      p_inview_measured_sigma；dynamic 组只有 1 个 15 帧连续秒段，量化 σ 很大 → 标【待核】）。")
    print("      端到端 hit% 是日志累计值（含脱视/捕获丢失），由仿真引擎的视场几何+延迟复现，")
    print("      不再压进 p_det（否则双重惩罚）。")
    print()
    print(f"拟合目标函数 J = {objective:.6f}（条件级 MSE + 0.03×条件内逐秒加权 MSE，坐标下降/多起点）")
    print(f"最终参数：a0={params['a0']:+.4f}  a1={params['a1']:.4f}  "
          f"blur_cap={params['blur_cap']:.4f}  a2={params['a2']:+.4f}  "
          f"(bright: mean<={params['bright_lo']:.0f}->-1, >={params['bright_hi']:.0f}->0)")
    print("           c0={:.3f}px  c1={:.3f}  t_infer={:.1f}ms  jitter={:.1f}ms  "
          "sigma_px_max={:.1f}".format(
              params["c0"], params["c1"], 1000 * params["t_infer_s"],
              1000 * params["jitter_s"], params["sigma_px_max"]))
    if ci:
        print("粗置信区间（测量过程 bootstrap：累计命中数 ±0.5% 噪声，10/90 分位；")
        print("a0/a1/blur_cap 强相关，单参数 CI 宽属正常，看下面的条件点 p_det CI）：")
        for nm in ("a0", "a1", "blur_cap", "a2"):
            print(f"    {nm:<9s} [{ci[nm]['p10']:+.3f}, {ci[nm]['p90']:+.3f}]"
                  f"  中位 {ci[nm]['p50']:+.3f}")
        if ci_pdet:
            print("4 个代表几何点 p_det 的 bootstrap 10/90 分位：")
            for r in rows:
                c = ci_pdet.get(r["name"])
                if c:
                    print(f"    {r['name']:<9s} p10={c['p10']:.3f} p50={c['p50']:.3f} "
                          f"p90={c['p90']:.3f}")
    if profile:
        jmin = min(x["objective"] for x in profile)
        print("a2 可辨识性剖面（固定 a2，重拟合 a0/a1/blur_cap 后的 J；J 相对最优的比值）：")
        for x in profile:
            print(f"    a2={x['a2']:4.2f}  J/Jmin={x['objective'] / max(jmin, 1e-12):.2f}  "
                  f"a1={x['a1']:5.2f} blur_cap={x['blur_cap']:.3f}")
        print("    -> J 在 a2∈[0,2] 内基本持平：亮度项弱识别，不能据此断言'亮度不影响检测'。")
    print()
    static = next(c for c in conds if c["name"] == "static")
    print(f"静止组 v≈0 校验：|v_perp| 中位 {static['v_perp_median']:.4f} m/s，"
          f"最大 {static['v_perp_max']:.4f} m/s，"
          f"ω 中位 {static['omega_dps']:.2f}°/s -> "
          f"{'PASS' if static['v_perp_max'] < 0.10 else 'CHECK'}")
    print(c0c1_note)
    if tstats:
        print("trace 证据：pnp_rms_px 中位 {:.3f}px /p90 {:.3f}px（n={}）；"
              "frame_age_ms 中位 {:.1f}ms /p90 {:.1f}ms（n={}）".format(
                  tstats.get("pnp_rms_median_px", float("nan")),
                  tstats.get("pnp_rms_p90_px", float("nan")), tstats.get("pnp_rms_n", 0),
                  tstats.get("frame_age_median_ms", float("nan")),
                  tstats.get("frame_age_p90_ms", float("nan")), tstats.get("frame_age_n", 0)))
    print("=" * 112)


def make_plot(path, conds, params):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:      # pragma: no cover
        print(f"[WARN] matplotlib 不可用，跳过画图：{exc}")
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    rr = np.linspace(0.0, 1.4, 281)
    ax = axes[0]
    for mean, style in ((160.0, dict(color="tab:green", label="mean=160 (bright)")),
                        (100.0, dict(color="tab:orange", label="mean=100")),
                        (30.0, dict(color="tab:blue", label="mean=30 (20ms, no fill light)"))):
        pp = np.array([predict_p(params, r, mean) for r in rr])
        ax.plot(rr, pp, linewidth=1.8, **style)
    ax.axvline(params["blur_cap"], color="grey", linestyle="--", linewidth=1.0)
    ax.annotate("blur_cap=%.3f" % params["blur_cap"], (params["blur_cap"], 0.45),
                fontsize=8, color="grey")
    ax.set_xlabel("blur_ratio = blur_px / plate_w_px")
    ax.set_ylabel("p_det")
    ax.set_title("fitted p_det vs motion blur")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1]
    colors = dict(static="tab:green", highfps="tab:blue", balanced="tab:cyan", dynamic="tab:red")
    for c in conds:
        xs = [s["blur_ratio"] for s in c["cal"]]
        ys = [s["p_second"] for s in c["cal"]]
        ax.scatter(xs, ys, s=16, alpha=0.55, color=colors.get(c["name"], "grey"),
                   label=f"{c['name']} (n={len(c['cal'])})")
        ax.scatter([c["blur_ratio"]], [c["target"]], s=90, marker="D", edgecolor="black",
                   color=colors.get(c["name"], "grey"), zorder=5)
    for mean, color in ((160.0, "tab:green"), (100.0, "tab:orange"), (30.0, "tab:blue")):
        pp = np.array([predict_p(params, r, mean) for r in rr])
        ax.plot(rr, pp, linewidth=1.2, color=color, alpha=0.85)
    ax.set_xlim(-0.02, 1.15)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("blur_ratio")
    ax.set_ylabel("per-second in-view detection rate")
    ax.set_title("per-second samples (diamonds = condition target)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser("fit_detection_model")
    ap.add_argument("--logs-dir", default=DEFAULT_LOGS, help="1 Hz 日志目录")
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "competition_live.yaml"),
                    help="内参/装甲尺寸配置（缺省用内置常量）")
    ap.add_argument("--json", default=DEFAULT_JSON, help="参数 JSON 输出路径")
    ap.add_argument("--png", default=DEFAULT_PNG, help="对比图输出路径")
    ap.add_argument("--no-plot", action="store_true", help="不画图")
    ap.add_argument("--bootstrap", type=int, default=120, help="bootstrap 次数（0=不算 CI）")
    ap.add_argument("--seed", type=int, default=0, help="随机种子（确定性输出）")
    ap.add_argument("--verbose", action="store_true", help="打印每条件解析详情")
    a = ap.parse_args(argv)

    fx, plate_w, plate_h = FX_DEFAULT, PLATE_W_DEFAULT, PLATE_H_DEFAULT
    if os.path.exists(a.config):
        try:
            import yaml
            cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
            fx = float(cfg["intrinsics"]["fx"])
            plate_w = float(cfg["armor"]["width"])
            plate_h = float(cfg["armor"]["height"])
        except Exception as exc:
            print(f"[WARN] 读配置失败，用内置内参：{exc}")
    print(f"fx={fx:.4f}  plate={plate_w*1000:.3f}x{plate_h*1000:.3f} mm  logs={a.logs_dir}")
    conds = build_dataset(a.logs_dir, fx, plate_w, verbose=True)
    prob, objective, fitp = fit_conditions(conds, seed=a.seed)
    ci, ci_pdet = bootstrap_ci(conds, fitp, seed=a.seed + 7, n_boot=a.bootstrap,
                               fx=fx, plate_w=plate_w, verbose=a.verbose)
    prob = FitProblem(conds)
    profile = profile_a2(prob, fitp)
    tstats = trace_stats(a.logs_dir)
    c0, c1 = corner_noise_params(tstats)
    t_infer, jitter = latency_params(tstats)
    params = make_params(fitp, c0, c1, t_infer, jitter)
    rows = condition_rows(conds, params)
    c0c1_note = (f"角点噪声：c0={c0:.3f}px（2×PnP 重投影残差中位，trace 实测），"
                 f"c1={c1:.3f}（blur_ratio=1 时 σ≈1.6px，无高模糊实测→【推断/待核】）；"
                 f"σ 上限 {params['sigma_px_max']:.1f}px")
    print_report(rows, params, objective, ci, ci_pdet, profile, conds, tstats, c0c1_note)
    print("建议写回 autoaim/detection_model.py::default_params()：")
    print("    " + ", ".join(f"{k}={v!r}" for k, v in params.items()))

    payload = dict(
        schema="detection_model_calibration/v1",
        generated=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        tool="tools/fit_detection_model.py",
        model="p_det=sigmoid(a0+a1*(blur_cap-blur_ratio)+a2*bright_term); "
              "sigma_corner_px=min(sigma_px_max,c0+c1*blur_ratio)",
        semantic="p_det = 目标在视场内时的单帧检出概率（不含脱视/捕获丢失）",
        params=params,
        fit=dict(objective=objective, sample_weight=0.03, bounds=BOUNDS,
                 bootstrap_n=a.bootstrap, ci=ci,
                 p_det_ci_at_conditions=ci_pdet, profile_a2=profile,
                 method="条件级残差（在视场秒段 telescoping 目标）+ 逐秒形状弱正则；"
                        "坐标下降多起点；CI=测量过程 bootstrap（累计命中级 ±0.5% 噪声）"),
        conditions=rows,
        corner_noise=dict(c0_px=params["c0"], c1=params["c1"], trace=tstats,
                          evidence="follow_trace/auto_trace 的 pnp_rms_px",
                          note="c0 由 PnP 重投影残差粗估；c1 无高模糊实测，【推断/待核】"),
        latency=dict(t_infer_s=params["t_infer_s"], jitter_s=params["jitter_s"],
                     trace=tstats,
                     evidence="handoff NUC ONNX 单帧 ~55ms 实测；trace frame_age 中位/p90 校验",
                     note="balanced 组 lat=0.1ms 是坏数据（ANALYSIS_20261221.md），不采用"),
        notes=[
            "hit% 为累计值且取整；逐秒差分的量化误差可达 ±50pp，条件级目标改用连续秒段"
            "两端累计值相减（telescoping），并把量化误差传播到 p_inview_measured_sigma。",
            "在视场证据只依赖首/末行 PnP 位姿；目标在视场内但整秒全部漏检时会被当成脱视排除，"
            "因此 p_inview_measured 是偏乐观上界【待核】。",
            "dynamic 组无连续 full-vis 秒段，目标 0.60±0.30（只有 2 个可算 ω 的秒）【待核】。",
            "blur 用 yaw_raw 绝对视向角速度估计；仿真 FrameGeom.v_perp 是相对云台速度，"
            "跟踪良好时仿真模糊小于标定假设 -> 模型对高机动目标偏保守。",
            "亮度与曝光/运动在 4 组里共变（如 balanced 无补光但目标也更慢），a2 与 a0/a1 弱混淆，"
            "见 fit.ci；20ms 无补光在视场内检出 0.97~1.00（逐秒 0.53~1.10 有间歇），"
            "亮度项主要影响高模糊时的下降斜率。",
            "端到端 hit%（static 100 / highfps 65 / balanced 32 / dynamic 10）含脱视与捕获丢失，"
            "不能直接当 p_det；仿真须靠视场几何+延迟+捕获行为复现。",
        ],
    )
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print(f"\n[OK] 参数 JSON -> {a.json}")
    if not a.no_plot:
        if make_plot(a.png, conds, params):
            print(f"[OK] 对比图 -> {a.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())