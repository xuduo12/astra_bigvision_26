"""南理 RM2026（rmcs_auto_aim_v2）链路在本地 trace 上的离线回放。

链路：trace det corners → RobotModelRef(11 维 EKF, 8 灯条像素观测, 灯条 id 递推)
      → NJFireController(动态窗口 / 滞回 / 预瞄边界 / 退化 / 带阻弹道 ×5 迭代)
输出：每个 trace 帧的 yaw 误差（对 t + age + horizon 时刻真实板方位，pixel 真值）
      + 与 sp25_port 调优版 / 旧 tx_yaw 对照。

用法：python -m sp25_port.njust_replay [064400|064452 ...]
"""
from __future__ import annotations

import math
import sys

import numpy as np

from .evalkit import Dataset, old_baseline_records, segment_masks, stats, fmt_stats
from .njust_model import (NJFireController, NJTrackable, RobotModelRef, Q_DIAG,
                          P0_DIAG, R_OBS)
from .run_tuning import TRACES, run_aim, tracker_cache
from .pipeline import Pipeline
from . import tuned as _tuned


def _dets_to_nj(fr, conf_min=0.0, drop_crossed=False):
    """trace det_list → 南理 Armor2d(tl,bl,br,tr)。trace corners=[LT,LB,RB,RT]。

    conf_min: 对应南理 detector.score_threshold=0.7（NMSBoxes 分数门限，NMS 前另有 sigmoid>0.5 的 min_confidence），默认 0.7；
    drop_crossed: 丢弃 tl.x > tr.x 的极斜视角检测（灯条 upper.x 交叉会让 x 排序递推换错 id）。
    """
    out = []
    for det in (fr.get("ext", {}).get("det_list") or []):
        cs = det.get("corners")
        if not cs:
            continue
        if conf_min > 0.0 and float(det.get("conf", 1.0)) < conf_min:
            continue
        c = np.asarray(cs, float).reshape(4, 2)
        if drop_crossed and c[3][0] <= c[0][0]:
            continue
        out.append({"tl": c[0], "bl": c[1], "br": c[2], "tr": c[3]})
    return out


def run_njust(ds: Dataset, v0=15.5, shoot_delay=0.04, verbose=False,
              conf_min=0.7, drop_crossed=False, q_w=None, r_obs=None, nominal_dims=True):
    """返回 (records, diag)。v0 用本地 trace 的 15.5 以与 sp25 对照（南理配置 22.5）。"""
    hdr = ds.header
    I = hdr["intrinsics"]
    D = [I["k1"], I["k2"], I["p1"], I["p2"], 0.0]
    W = hdr["armor"]["width_m"]
    Hh = hdr["armor"]["height_m"]
    model = None
    fire = NJFireController(v0=v0, shoot_delay=shoot_delay, degraded=12.0,
                            attack_preaim=True)
    recs = []
    diag = {"init_fail": 0, "diverged": 0, "lost": 0, "frames_ctrl": 0,
            "w_deg": [], "r_est": [], "d_est": [], "attempts": 0}
    last_t = None
    last_ts = None
    for k, fr in enumerate(ds.frames):
        t = float(ds.ts[k])
        age = float(ds.ages[k])
        gy = float(ds.gy[k])
        gp = float(ds.gp[k])
        dets = _dets_to_nj(fr, conf_min=conf_min, drop_crossed=drop_crossed)

        # 云台能力（component.cpp：gyro z → max_yaw_vel / max_yaw_acc）
        if last_ts is not None:
            dt = t - last_ts
        else:
            dt = 0.0
        yaw_rate = (gy - ds.gy[k - 1]) * math.pi / 180.0 / dt if k > 0 and dt > 1e-6 else 0.0
        fire.update_capability(yaw_rate, dt if dt > 1e-6 else 1e-3)
        last_ts = t

        if model is None:
            q_diag = None
            if q_w is not None:
                q_diag = Q_DIAG.copy()
                q_diag[7] = float(q_w)
            w_use = 0.135 if nominal_dims else W
            h_use = 0.056 if nominal_dims else Hh
            model = RobotModelRef(I["fx"], I["fy"], I["cx"], I["cy"], D, width=w_use, height=h_use,
                                  q_diag=q_diag, r_obs=r_obs)
            model.set_camera(gy, gp)
            diag["attempts"] += 1
            if not dets or not model.init(dets, t):
                diag["init_fail"] += 1
                model = None
                recs.append({"t": t, "ctrl": False, "err": np.nan, "yaw": np.nan,
                             "h": np.nan, "pre_aim": False, "degraded": False})
                last_t = t
                continue
            model.set_camera(gy, gp)
            model.observable_update()
            # init 后同帧再 correct 一次（南理 tracker 中 init 与更新同帧只 init，不 correct）
        else:
            model.set_camera(gy, gp)
            if last_t is not None:
                model.predict(t - last_t)
            model.correct(dets)
            if model.diverged():
                diag["diverged"] += 1
                model = None
                recs.append({"t": t, "ctrl": False, "err": np.nan, "yaw": np.nan,
                             "h": np.nan, "pre_aim": False, "degraded": False})
                last_t = t
                continue
        last_t = t

        if not model.converge(t):
            recs.append({"t": t, "ctrl": False, "err": np.nan, "yaw": np.nan,
                         "h": np.nan, "pre_aim": False, "degraded": False})
            continue
        tr = NJTrackable(model.x, t)
        out = fire.aim(tr, now_ts=t + age)
        if out is None:
            diag["lost"] += 1
            recs.append({"t": t, "ctrl": False, "err": np.nan, "yaw": np.nan,
                         "h": np.nan, "pre_aim": False, "degraded": False})
            continue
        yaw_deg = math.degrees(out["yaw"])
        tq = t + out["horizon"]
        e = ds.nearest_plate_err(tq, yaw_deg)
        recs.append({"t": t, "ctrl": True, "err": (np.nan if e is None else e),
                     "yaw": yaw_deg, "h": out["horizon"],
                     "pre_aim": bool(out["pre_aim"]), "degraded": bool(out["degraded"])})
        diag["frames_ctrl"] += 1
        diag["w_deg"].append(math.degrees(model.x[7]))
        diag["r_est"].append(float(model.x[8]))
        diag["d_est"].append(float(np.hypot(model.x[0], model.x[1])))

    out = {
        "t": np.array([r["t"] for r in recs]),
        "ctrl": np.array([r["ctrl"] for r in recs]),
        "err": np.array([r["err"] for r in recs], dtype=float),
        "yaw": np.array([r["yaw"] for r in recs], dtype=float),
        "h": np.array([r["h"] for r in recs], dtype=float),
        "pre_aim": np.array([r["pre_aim"] for r in recs], dtype=bool),
        "degraded": np.array([r["degraded"] for r in recs], dtype=bool),
    }
    return out, diag


def main():
    names = sys.argv[1:] if len(sys.argv) > 1 else ["064400", "064452"]
    _tuned.apply("tuned")
    for n in names:
        ds = Dataset(TRACES[n], n, truth_source="pixel")
        masks = segment_masks(ds)
        tuned_obs = tracker_cache(ds)
        sp25_rec = run_aim(ds, tuned_obs, Pipeline(aim_mode="njust", enemy_color=1))
        nj_rec, diag = run_njust(ds, v0=15.5, shoot_delay=0.04)
        nj0_rec, _ = run_njust(ds, v0=15.5, shoot_delay=0.0)
        old = old_baseline_records(ds)
        print("==== trace", n, "frames", len(ds.frames),
              "| NJUST diag:", {k: (round(v, 1) if isinstance(v, float) else v)
                                for k, v in diag.items() if not isinstance(v, list)})
        if diag["w_deg"]:
            w = np.array(diag["w_deg"])
            print("     NJUST w_deg med=%.1f p95(|w|)=%.1f ; r med=%.3f ; d med=%.2f" % (
                np.median(w), np.percentile(np.abs(w), 95),
                float(np.median(diag["r_est"])), float(np.median(diag["d_est"]))))
        for nm in ("all", "before spin", "move_start 0-0.3", "move_start 0.3-0.8",
                   "spin_start 0-0.3", "spin_start 0.3-0.8", "spin_start 0.8-3", "spin 3+"):
            if nm not in masks:
                continue
            m = masks[nm]
            print("  %-18s NJust  %s" % (nm, fmt_stats("", stats(nj_rec["err"], m & nj_rec["ctrl"]))))
            print("  %-18s NJust0 %s" % ("", fmt_stats("", stats(nj0_rec["err"], m & nj0_rec["ctrl"]))))
            print("  %-18s sp25p  %s" % ("", fmt_stats("", stats(sp25_rec["err"], m & sp25_rec["ctrl"]))))
            print("  %-18s old    %s" % ("", fmt_stats("", stats(old["err"], m & old["ctrl"]))))
        # 命中率：err < 板半宽对应角 (0.07m / 3.1m ≈ 1.29°) 与 2°
        for tag, rec in (("NJUST", nj_rec), ("sp25_tuned", sp25_rec), ("old", old)):
            e = rec["err"][np.isfinite(rec["err"])]
            if len(e):
                print("  %-10s n=%4d med=%.2f p90=%.2f  <1.2°=%.0f%% <2°=%.0f%%" % (
                    tag, len(e), np.median(e), np.percentile(e, 90),
                    100 * np.mean(e < 1.2), 100 * np.mean(e < 2.0)))


if __name__ == "__main__":
    main()
