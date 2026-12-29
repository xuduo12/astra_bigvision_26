from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
import cv2
from .types import Frame


@dataclass
class ImpactResult:
    valid: bool = False
    dyaw_deg: float = 0.0
    dpitch_deg: float = 0.0
    method: str = "none"
    fit_rmse_px: float = 0.0
    points: int = 0
    u: float = 0.0
    v: float = 0.0
    stamp: float = 0.0


class TrajectoryAnalyzer:
    """射击后：帧差找弹丸/弹着 → 拟合曲线 → 目标平面角度偏差。"""
    def __init__(self, intr, D, cfg=None):
        cfg = cfg or {}
        self.K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], float)
        self.D = np.array([intr.get("k1", 0), intr.get("k2", 0),
                           intr.get("p1", 0), intr.get("p2", 0), 0], float)
        self.min_area = int(cfg.get("min_area", 3))
        self.max_area = int(cfg.get("max_area", 120))
        self.impact_min_area = int(cfg.get("impact_min_area", 25))
        self.max_rmse = float(cfg.get("max_fit_rmse_px", 6.0))

    def _blobs(self, prev, cur, roi, max_area=None):
        diff = cv2.absdiff(cur, prev)
        if roi is not None:
            x, y, w, h = [int(v) for v in roi]
            m = np.zeros_like(diff)
            m[max(0, y):y + h, max(0, x):x + w] = diff[max(0, y):y + h, max(0, x):x + w]
            diff = m
        _, bw = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
        out = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if self.min_area <= area <= (max_area or self.max_area):
                out.append((area, float(cents[i][0]), float(cents[i][1])))
        return out

    def pixel_to_angles(self, u, v, distance):
        und = cv2.undistortPoints(np.array([[[u, v]]], np.float64), self.K, self.D, P=self.K).reshape(2)
        x = (und[0] - self.K[0, 2]) / self.K[0, 0]
        y = (und[1] - self.K[1, 2]) / self.K[1, 1]
        return (math.degrees(math.atan2(x * distance, distance)),
                -math.degrees(math.atan2(y * distance, distance)))

    def analyze(self, frames, distance, roi=None):
        if len(frames) < 2 or distance <= 0.5:
            return ImpactResult()
        # 弹着：相邻帧大光斑（最后 1/3 帧里面积最大者）
        impact = None
        for i in range(max(1, len(frames) // 3), len(frames)):
            for area, u, v in self._blobs(frames[i - 1].image, frames[i].image, roi, 5000):
                if area >= self.impact_min_area and (impact is None or area > impact[0]):
                    impact = (area, u, v, frames[i].stamp)
        # 弹丸：逐帧小光斑，拟合 v(t) 二次、u(t) 一次
        pts = []
        for i in range(1, len(frames)):
            blobs = self._blobs(frames[i - 1].image, frames[i].image, roi)
            if not blobs:
                continue
            area, u, v = max(blobs, key=lambda b: b[0])
            pts.append((frames[i].stamp, u, v, area))
        fit = None
        if len(pts) >= 4:
            t = np.array([p[0] for p in pts]); u = np.array([p[1] for p in pts]); v = np.array([p[2] for p in pts])
            t = t - t[0]
            try:
                cv = np.polyfit(t, v, 2)
                cu = np.polyfit(t, u, 1)
                rv = float(np.sqrt(np.mean((np.polyval(cv, t) - v) ** 2)))
                ru = float(np.sqrt(np.mean((np.polyval(cu, t) - u) ** 2)))
                fit = (float(np.hypot(rv, ru)), float(np.polyval(cu, t[-1])), float(np.polyval(cv, t[-1])))
            except Exception:
                fit = None
        if impact is not None:
            _, u, v, ts = impact
            dy, dp = self.pixel_to_angles(u, v, distance)
            return ImpactResult(True, dy, dp, "impact", 0.0, len(pts), u, v, ts)
        if fit is not None and fit[0] <= self.max_rmse:
            rmse, u, v = fit
            dy, dp = self.pixel_to_angles(u, v, distance)
            return ImpactResult(True, dy, dp, "fit", rmse, len(pts), u, v, frames[-1].stamp)
        return ImpactResult(False, points=len(pts), stamp=frames[-1].stamp)


def synthetic_shot(distance, dyaw, dpitch, n=12, size=(1280, 1024), seed=0):
    """生成一串帧：弹丸沿抛物线飞过，最后一帧出现弹着光斑。"""
    rng = np.random.default_rng(seed)
    W, H = size
    frames = []
    bg = np.clip(24 + rng.normal(0, 1.5, (H, W)), 0, 255).astype(np.uint8)
    K = np.array([[1301.3619, 0, 648.7832], [0, 1301.3619, 510.6067], [0, 0, 1]])
    # 用目标平面角度反推终点像素
    X = distance * math.tan(math.radians(dyaw)); Y = -distance * math.tan(math.radians(dpitch))
    end = K @ np.array([X, Y, distance]); end = end[:2] / end[2]
    start = np.array([640.0, 900.0])
    for i in range(n):
        img = bg.copy()
        f = i / (n - 1)
        u = start[0] + (end[0] - start[0]) * f
        v = start[1] + (end[1] - start[1]) * f - 120 * math.sin(math.pi * f)
        cv2.circle(img, (int(u), int(v)), 3, 255, -1)
        frames.append(Frame(img, i * 0.005))
    img = bg.copy()
    cv2.circle(img, (int(end[0]), int(end[1])), 8, 255, -1)
    frames.append(Frame(img, n * 0.005))
    return frames


def classify_hit(miss_y_mm, miss_z_mm, face_angle_deg=0.0, launches=0,
                 armor_w_mm=133.797, armor_h_mm=52.081, deep_margin_mm=2.0,
                 back_face_deg=20.0):
    """命中判定三态纯函数（教科书 8.9）：hit / miss / inconclusive。

    - launches（以 launch_ok 计）< 5 → inconclusive（样本不足）
    - 背面入射（face_angle > 20°）→ miss
    - 落点在装甲矩形内缩 2 mm（not deep）→ hit，否则 miss
    """
    if launches < 5:
        return "inconclusive"
    if abs(face_angle_deg) > back_face_deg:
        return "miss"
    if abs(miss_y_mm) <= armor_w_mm / 2.0 - deep_margin_mm and \
            abs(miss_z_mm) <= armor_h_mm / 2.0 - deep_margin_mm:
        return "hit"
    return "miss"


def summarize_hits(states, min_launches=5, min_coverage=0.8):
    """汇总命中三态：命中率 + 覆盖率；launches<5 或覆盖率<80% 标 inconclusive。"""
    n = len(states)
    hits = sum(1 for s in states if s == "hit")
    misses = sum(1 for s in states if s == "miss")
    inc = sum(1 for s in states if s == "inconclusive")
    covered = hits + misses
    coverage = covered / n if n else 0.0
    if n < min_launches or coverage < min_coverage or covered == 0:
        rate = None
    else:
        rate = hits / covered
    return {"n": n, "hits": hits, "misses": misses, "inconclusive": inc,
            "coverage": round(coverage, 4), "hit_rate": rate}
