"""离线回放评估工具：真值插值 + 分段指标 + 参数扫描。

真值：trace 每帧 det_list 的 PnP 世界方位角（az），在查询时刻 t_q 用相邻两帧做角度线性插值
（配对条件 |Δaz|≤12°，spin 最高 ~300°/s × 帧间隔 ~0.01–0.03 s → ≤9°），取与命令角最近的板。
指标只用于相对比较（真值含 PnP 噪声 ~0.1–0.3°）。
"""
from __future__ import annotations

import math

import numpy as np

from .adapter import TraceAdapter, load_trace


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _fl(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d


class Dataset:
    def __init__(self, trace_path, name="", truth_source="pnp"):
        self.path = trace_path
        self.name = name
        hdr, frames, shots = load_trace(trace_path)
        self.header = hdr
        self.frames = frames
        self.shots = shots
        self.adapter = TraceAdapter(hdr)
        self.t0 = float(frames[0]["t_cap"])
        self.ts = np.array([float(fr["t_cap"]) - self.t0 for fr in frames])
        self.ages = np.array([_fl(fr.get("age_ms"), 73.0) / 1000.0 for fr in frames])
        self.gy = np.array([float(fr["state_yaw"]) for fr in frames])
        self.gp = np.array([float(fr["state_pitch"]) for fr in frames])
        self.ag_mode = [fr.get("ag_mode") for fr in frames]
        self.truth_source = truth_source
        self.truth = self._build_truth()
        self.truth_ts = np.array([q[0] for q in self.truth])
        self.old = []      # (t, yaw_deg, horizon_s)
        for fr, t in zip(frames, self.ts):
            tx = fr.get("tx_yaw")
            hy = fr.get("yaw_horizon_ms")
            if tx is not None and hy is not None:
                self.old.append((float(t), float(tx), _fl(hy) / 1000.0))
        self.obs = None    # 延迟构建（较贵）

    def _build_truth(self):
        import cv2
        ad = self.adapter
        out = []
        for fr in self.frames:
            gy = float(fr["state_yaw"])
            lst = []
            for det in (fr.get("ext", {}).get("det_list") or []):
                if self.truth_source == "pixel":
                    bb = det.get("bbox")
                    if not bb or bb[2] <= 0:
                        continue
                    u = bb[0] + 0.5 * bb[2]
                    lst.append(gy + math.degrees(math.atan2(ad.cx - u, ad.fx)))
                    continue
                if "corners" not in det:
                    continue
                cs = np.asarray(det["corners"], float)[[0, 3, 2, 1]]
                ok, rv, tv = cv2.solvePnP(ad.obj_tj, cs, ad.K, ad.D, flags=cv2.SOLVEPNP_IPPE)
                if not ok:
                    continue
                pg = ad.R_c2g @ tv.ravel()
                c, s = math.cos(math.radians(gy)), math.sin(math.radians(gy))
                xw = c * pg[0] - s * pg[1]
                yw = s * pg[0] + c * pg[1]
                lst.append(math.degrees(math.atan2(yw, xw)))
            out.append((float(fr["t_cap"]) - self.t0, lst))
        return out

    def get_obs(self):
        if self.obs is None:
            self.obs = [self.adapter.frame_obs(fr) for fr in self.frames]
        return self.obs

    # ------------------------------------------------------------------ truth lookup
    def truth_az_list(self, tq, max_gap=0.10):
        """返回 tq 时刻各可见板方位角的插值估计列表（Hz 级轨迹，线性插值）。"""
        ts = self.truth_ts
        j = int(np.searchsorted(ts, tq))
        res = []
        # 在 j-1..j+1 里找两帧夹住 tq 的配对；也允许直接用最近帧
        cands = []
        for ja in (j - 2, j - 1):
            if ja < 0 or ja >= len(ts):
                continue
            for jb in (ja + 1, ja + 2):
                if jb >= len(ts):
                    continue
                if not (ts[ja] <= tq <= ts[jb]):
                    continue
                dt = ts[jb] - ts[ja]
                if dt <= 1e-6 or dt > max_gap:
                    continue
                a1 = self.truth[ja][1]
                a2 = self.truth[jb][1]
                w = (tq - ts[ja]) / dt
                matched = set()
                for a in a1:
                    best = None
                    for k, b in enumerate(a2):
                        if k in matched:
                            continue
                        d = _wrap(b - a)
                        if abs(d) <= 12.0 and (best is None or abs(d) < abs(best[1])):
                            best = (k, d)
                    if best is not None:
                        matched.add(best[0])
                        cands.append(a + best[1] * w)
                break
        if cands:
            return cands
        # fallback: 最近帧（≤25ms）
        jj = int(np.argmin(np.abs(ts - tq)))
        if abs(ts[jj] - tq) <= 0.025:
            return list(self.truth[jj][1])
        return []

    def nearest_plate_err(self, tq, az_cmd_deg):
        cands = self.truth_az_list(tq)
        if not cands:
            return None
        return min(abs(_wrap(az_cmd_deg - a)) for a in cands)

    # ------------------------------------------------------------------ segments
    def spin_start_time(self):
        """第一段 spin 的起始时间（ag_mode 从非 spin 变 spin）。"""
        prev = None
        for m, t in zip(self.ag_mode, self.ts):
            if m == "spin" and prev not in (None, "spin"):
                return float(t)
            prev = m
        return None

    def move_start_time(self):
        prev = None
        for m, t in zip(self.ag_mode, self.ts):
            if m == "move" and prev not in (None, "move"):
                return float(t)
            prev = m
        return None


def eval_pipeline(ds: Dataset, pipe):
    """跑一遍 pipeline，返回 (records, metrics)。records: dict of arrays。"""
    obs_all = ds.get_obs()
    recs = []
    for k, fr in enumerate(ds.frames):
        t = float(ds.ts[k])
        age = float(ds.ages[k])
        gy = float(ds.gy[k])
        out = pipe.step(t, obs_all[k], gy, age_s=age)
        if not out or not out.get("control"):
            recs.append({"t": t, "ctrl": False, "err": np.nan, "yaw": np.nan,
                         "h": np.nan, "pre_aim": False, "degraded": False})
            continue
        tq = t + float(out["horizon_s"])
        e = ds.nearest_plate_err(tq, float(out["yaw_deg"]))
        recs.append({"t": t, "ctrl": True, "err": (np.nan if e is None else e),
                     "yaw": out["yaw_deg"], "h": out["horizon_s"],
                     "pre_aim": bool(out.get("pre_aim", False)),
                     "degraded": bool(out.get("degraded", False))})
    return recs_to_arrays(recs)


def recs_to_arrays(recs):
    n = len(recs)
    out = {
        "t": np.array([r["t"] for r in recs]),
        "ctrl": np.array([r["ctrl"] for r in recs]),
        "err": np.array([r["err"] for r in recs], dtype=float),
        "yaw": np.array([r["yaw"] for r in recs], dtype=float),
        "h": np.array([r["h"] for r in recs], dtype=float),
        "pre_aim": np.array([r.get("pre_aim", False) for r in recs], dtype=bool),
        "degraded": np.array([r.get("degraded", False) for r in recs], dtype=bool),
    }
    return out


def old_baseline_records(ds: Dataset):
    recs = []
    for fr, t in zip(ds.frames, ds.ts):
        tx = fr.get("tx_yaw")
        hy = fr.get("yaw_horizon_ms")
        if tx is None or hy is None:
            recs.append({"t": float(t), "ctrl": False, "err": np.nan, "yaw": np.nan, "h": np.nan})
            continue
        h = _fl(hy) / 1000.0
        e = ds.nearest_plate_err(float(t) + h, float(tx))
        recs.append({"t": float(t), "ctrl": True, "err": (np.nan if e is None else e),
                     "yaw": float(tx), "h": h})
    return recs_to_arrays(recs)


def stats(err, mask=None):
    if mask is not None:
        err = err[mask]
    err = err[np.isfinite(err)]
    if len(err) == 0:
        return None
    return {"n": int(len(err)), "med": float(np.median(err)),
            "p75": float(np.percentile(err, 75)), "p90": float(np.percentile(err, 90)),
            "mean": float(np.mean(err)), "frac2": float(np.mean(err < 2.0)),
            "frac1": float(np.mean(err < 1.2))}


def fmt_stats(name, s):
    if s is None:
        return f"{name:34s} (n=0)"
    return ("%-34s n=%4d med=%5.2f p75=%5.2f p90=%5.2f mean=%5.2f <2°=%3.0f%% <1.2°=%3.0f%%" % (
        name, s["n"], s["med"], s["p75"], s["p90"], s["mean"],
        100 * s["frac2"], 100 * s["frac1"]))


def segment_masks(ds: Dataset):
    """按启动段切窗口（相对第一段 spin 起点和 move 起点）。"""
    t = ds.ts
    ss = ds.spin_start_time()
    ms = ds.move_start_time()
    masks = {"all": np.ones(len(t), dtype=bool)}
    if ms is not None:
        masks["move_start 0-0.3"] = (t >= ms) & (t < ms + 0.3)
        masks["move_start 0.3-0.8"] = (t >= ms + 0.3) & (t < ms + 0.8)
    if ss is not None:
        masks["spin_start 0-0.3"] = (t >= ss) & (t < ss + 0.3)
        masks["spin_start 0.3-0.8"] = (t >= ss + 0.3) & (t < ss + 0.8)
        masks["spin_start 0.8-3"] = (t >= ss + 0.8) & (t < ss + 3.0)
        masks["spin 3+"] = t >= ss + 3.0
        masks["before spin"] = t < ss
    return masks
