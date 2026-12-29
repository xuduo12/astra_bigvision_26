from __future__ import annotations
import math
import numpy as np
import cv2
from .types import Detection, Pose


def order_corners(pts):
    """按质心极角排序为 TL,TR,BR,BL（图像系 y 向下，与 obj 模板顺序一致）。"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    return pts


def quad_check(pts, min_area=30.0, min_edge_ratio=0.35, max_edge_ratio=2.85):
    """四点几何自检（教科书 7.8）：凸性/手性、对边比、对角线比、面积。

    输入顺序 TL,TR,BR,BL。返回 (ok, reason)。
    """
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    edges = [p[(i + 1) % 4] - p[i] for i in range(4)]
    lens = [float(np.linalg.norm(e)) for e in edges]
    if min(lens) < 1.5:
        return False, "edge_too_short"
    # 手性：相邻边叉积同号（凸且顶点顺序一致）；图像系 y 向下，TL→TR→BR→BL 叉积为正
    crosses = [float(edges[i][0] * edges[(i + 1) % 4][1] - edges[i][1] * edges[(i + 1) % 4][0])
               for i in range(4)]
    if not (all(c > 0 for c in crosses) or all(c < 0 for c in crosses)):
        return False, "not_convex_or_self_intersect"
    # 对边比：上/下、左/右
    if not (1.0 / max_edge_ratio <= lens[0] / lens[2] <= max_edge_ratio):
        return False, "top_bottom_ratio"
    if not (1.0 / max_edge_ratio <= lens[1] / lens[3] <= max_edge_ratio):
        return False, "left_right_ratio"
    # 邻边比（装甲板长宽比约束，宽松 0.2~6）
    if not (0.2 <= lens[0] / lens[1] <= 6.0):
        return False, "aspect_ratio"
    d1 = float(np.linalg.norm(p[2] - p[0]))
    d2 = float(np.linalg.norm(p[3] - p[1]))
    if not (min_edge_ratio <= d1 / max(d2, 1e-6) <= 1.0 / min_edge_ratio):
        return False, "diag_ratio"
    area = 0.5 * abs(sum(p[i][0] * p[(i + 1) % 4][1] - p[(i + 1) % 4][0] * p[i][1] for i in range(4)))
    if area < min_area:
        return False, "area_too_small"
    return True, "ok"


class PnPSolver:
    def __init__(self, intr, ext, armor_w, armor_h, boresight_yaw=0.0, boresight_pitch=0.0,
                 rms_soft_px=1.0, rms_reject_px=2.0, allow_bbox_fallback=True,
                 min_quad_area=30.0, yaw_sign=1.0):
        self.K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], float)
        self.D = np.array([intr.get("k1", 0), intr.get("k2", 0),
                           intr.get("p1", 0), intr.get("p2", 0), 0], float)
        self.R = np.asarray(ext["R"], float).reshape(3, 3)
        self.t = np.asarray(ext["t"], float).reshape(3)
        w, h = float(armor_w), float(armor_h)
        self.armor_w = w
        self.obj = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                             [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float32)
        self.by, self.bp = float(boresight_yaw), float(boresight_pitch)
        self.yaw_sign = float(yaw_sign)   # +1 理论；实车方向相反时置 -1
        self.rms_soft_px = float(rms_soft_px)
        self.rms_reject_px = float(rms_reject_px)
        self.allow_bbox_fallback = bool(allow_bbox_fallback)
        self.min_quad_area = float(min_quad_area)

    def _angles(self, pg):
        yaw = math.degrees(math.atan2(pg[1], pg[0]))
        pitch = math.degrees(math.atan2(pg[2], math.hypot(pg[0], pg[1])))
        return yaw, pitch

    def solve(self, det: Detection, gimbal_yaw, gimbal_pitch, stamp=0.0, t_proc=0.0) -> Pose:
        if det.corners is not None and len(det.corners) == 4:
            img = order_corners(det.corners)
            ok_q, qreason = quad_check(img, min_area=self.min_quad_area)
            if not ok_q:
                return Pose(False, stamp=stamp, t_proc=t_proc, quality="rejected_quad",
                            reject_reason=qreason, target_id=det.target_id,
                            color=det.color, num=det.num)
            ok, rvec, tvec = cv2.solvePnP(self.obj, img, self.K, self.D, flags=cv2.SOLVEPNP_IPPE)
            if ok:
                proj, _ = cv2.projectPoints(self.obj, rvec, tvec, self.K, self.D)
                err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
                if err > self.rms_reject_px:
                    return Pose(False, stamp=stamp, t_proc=t_proc, reproj_px=err,
                                quality="rejected_rms",
                                reject_reason=f"rms={err:.2f}>{self.rms_reject_px:.1f}",
                                target_id=det.target_id, color=det.color, num=det.num)
                pc = tvec.reshape(3)          # 装甲板原点在相机系的坐标
                pg = self.R @ pc + self.t
                yaw, pitch = self._angles(pg)
                yaw = self.yaw_sign * yaw
                quality = "pnp_lowq" if err > self.rms_soft_px else "pnp"
                return Pose(True, gimbal_yaw - yaw + self.by, gimbal_pitch + pitch + self.bp,
                            float(np.linalg.norm(tvec)), err, stamp, quality, t_proc,
                            "", det.target_id, det.color, det.num)
        if not self.allow_bbox_fallback:
            return Pose(False, stamp=stamp, t_proc=t_proc, quality="none",
                        reject_reason="no_corners", target_id=det.target_id,
                        color=det.color, num=det.num)
        x, y, w, h = det.bbox
        if w <= 1:
            return Pose(stamp=stamp, t_proc=t_proc, quality="none", reject_reason="empty_bbox",
                        target_id=det.target_id, color=det.color, num=det.num)
        d = self.K[0, 0] * self.armor_w / w
        u, v = det.center
        xn, yn = (u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]
        pc = np.array([xn * d, yn * d, d])
        pg = self.R @ pc + self.t
        yaw, pitch = self._angles(pg)
        yaw = self.yaw_sign * yaw
        return Pose(True, gimbal_yaw - yaw + self.by, gimbal_pitch + pitch + self.bp,
                    d, 0.0, stamp, "bbox_fallback", t_proc, "", det.target_id,
                    det.color, det.num)
