"""南理链复核审计（可复现证据，替代口头推断）。

包含三部分：
  1. 源码静态扫描：列出南理 `src/` 中函数体开头就无条件 `return`（后续代码不可达）的位置；
  2. NJUST 逐行复刻 EKF 在 trace 上的观测创新（像素残差）统计 —— 判断关联是否出错；
  3. 在**完全相同的帧、相同的预测 horizon** 下，对比两套 EKF 预测的 4 块板位置精度
     （phase_max / oracle4）以及速度估计噪声 —— 把"模型预测误差"和"选板策略"分开。

运行：python -m sp25_port.njust_audit
"""
from __future__ import annotations

import itertools
import math
import os

import numpy as np

from .evalkit import Dataset
from .njust_model import NJTrackable, RobotModelRef
from .njust_replay import _dets_to_nj
from .pipeline import Pipeline
from .run_tuning import TRACES, run_aim, tracker_cache
from . import tuned as _tuned


def scan_disabled_returns():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                        "backup", "20261228_vision_full", "ref_njust_rmcs_auto_aim_v2", "src")
    root = os.path.abspath(root)
    hits = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if not fn.endswith((".cpp", ".hpp")):
                continue
            p = os.path.join(dp, fn)
            lines = open(p, encoding="utf-8").read().splitlines()
            for idx, raw in enumerate(lines):
                code = raw.strip().split("//")[0].strip()
                if code in ("return;", "return false;"):
                    nxt = ""
                    for k in range(idx + 1, min(len(lines), idx + 8)):
                        t = lines[k].strip()
                        if t and not t.startswith("//"):
                            nxt = t
                            break
                    if nxt and not nxt.startswith("}"):
                        hits.append("%s:%d (%s)  next: %s" % (
                            os.path.relpath(p, root), idx + 1, code, nxt[:60]))
    return hits


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _metrics(tset, pred4):
    if not tset:
        return np.nan, np.nan
    best = None
    for perm in itertools.permutations(range(4), min(4, len(tset))):
        s = max(abs(_wrap(tset[j] - pred4[perm[j]])) for j in range(len(perm)))
        if best is None or s < best:
            best = s
    oracle = min(min(abs(_wrap(p - a)) for a in tset) for p in pred4)
    return best, oracle


def run_audit(name, use_nominal_dims=True):
    _tuned.apply("tuned")
    ds = Dataset(TRACES[name], name, truth_source="pixel")
    I = ds.header["intrinsics"]
    D = [I["k1"], I["k2"], I["p1"], I["p2"], 0.0]
    W = 0.135 if use_nominal_dims else ds.header["armor"]["width_m"]
    Hh = 0.056 if use_nominal_dims else ds.header["armor"]["height_m"]

    model = None
    last = None
    nj_hist = {}
    innov = []
    for k, fr in enumerate(ds.frames):
        t = float(ds.ts[k]); gy = float(ds.gy[k]); gp = float(ds.gp[k])
        dets = _dets_to_nj(fr, conf_min=0.7)
        if model is None:
            m = RobotModelRef(I["fx"], I["fy"], I["cx"], I["cy"], D, width=W, height=Hh)
            m.set_camera(gy, gp)
            if dets and m.init(dets, t):
                model = m
                model.observable_update()
            last = t
            continue
        model.set_camera(gy, gp)
        model.predict(t - last)
        model.correct(dets)
        last = t
        if model.diverged():
            model = None
            continue
        if model.converge(t):
            innov.extend(model.last_innov_norms)
            nj_hist[k] = (t, model.x.copy())

    # sp25 tuned（aim_mode=njust 只取 target 状态做同口径 EKF 比较）
    c = tracker_cache(ds)
    sp_t = {}
    for k, (tt, age, gy, tgt, sid) in enumerate(c):
        if tgt is not None:
            sp_t[k] = tgt

    nj_ph, nj_or, sp_ph, sp_or, nj_vx, sp_vx = [], [], [], [], [], []
    for k in sorted(set(nj_hist) & set(sp_t)):
        t, xn = nj_hist[k]
        age = float(ds.ages[k])
        fly0 = math.hypot(xn[0], xn[2]) / 15.5
        hor = age + fly0
        tq = t + hor
        tc = NJTrackable(xn, t); tc.jump_into(hor)
        pred4_n = [math.degrees(math.atan2(p[1], p[0])) for p in tc.aimpoints()]
        tset = ds.truth_az_list(tq)
        tset_u = []
        for a in tset:
            if all(abs(_wrap(a - b)) > 0.2 for b in tset_u):
                tset_u.append(a)
        if not tset_u:
            continue
        tc_s = sp_t[k].copy(); tc_s.predict_t(tq)
        pred4_s = [math.degrees(math.atan2(p[1], p[0])) for p in tc_s.armor_xyza_list()]
        a1, b1 = _metrics(tset_u, pred4_n)
        a2, b2 = _metrics(tset_u, pred4_s)
        nj_ph.append(a1); nj_or.append(b1); sp_ph.append(a2); sp_or.append(b2)
        nj_vx.append(xn[3]); sp_vx.append(float(sp_t[k].ekf.x[1]))

    nj_ph, nj_or, sp_ph, sp_or, nj_vx, sp_vx = map(np.array, (nj_ph, nj_or, sp_ph, sp_or, nj_vx, sp_vx))
    innov = np.array(innov)
    print("==== %s (nominal dims=%s)" % (name, use_nominal_dims))
    print("  converged frames: %d / %d" % (len(nj_hist), len(ds.frames)))
    print("  per-update 4D innovation (px): med %.2f p95 %.2f p99 %.2f  >50px %.3f%%  >100px %.3f%%" % (
        np.median(innov), np.percentile(innov, 95), np.percentile(innov, 99),
        100 * np.mean(innov > 50), 100 * np.mean(innov > 100)))
    print("  common frames: %d" % len(nj_ph))
    print("  phase_max (4板相位匹配max): NJUST %.2f/%.2f  sp25 %.2f/%.2f" % (
        np.median(nj_ph), np.percentile(nj_ph, 90), np.median(sp_ph), np.percentile(sp_ph, 90)))
    print("  oracle4  (4板挑最优):     NJUST %.2f/%.2f  sp25 %.2f/%.2f" % (
        np.median(nj_or), np.percentile(nj_or, 90), np.median(sp_or), np.percentile(sp_or, 90)))
    print("  vx std: NJUST %.3f m/s (p95|vx| %.2f)   sp25 %.3f m/s (p95|vx| %.2f)" % (
        np.std(nj_vx), np.percentile(np.abs(nj_vx), 95),
        np.std(sp_vx), np.percentile(np.abs(sp_vx), 95)))


if __name__ == "__main__":
    print("disabled early returns in NJUST src:")
    for h in scan_disabled_returns():
        print("  ", h)
    run_audit("064400", True)
    run_audit("064452", True)
