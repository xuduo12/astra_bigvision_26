"""trace_*.jsonl → sp25_port.ArmorObs 适配器（离线回放用）。

约定（已用 trace_064400 的 ext.pose 验证）：
  - 内参/畸变：header.intrinsics；板宽高：header.armor.{width_m,height_m}
  - 相机→云台：R_c2g = [[0,0,1],[-1,0,0],[0,-1,0]]，t_c2g = 0
  - 世界系：x 前、y 左、z 上；R_g2w = Rz(state_yaw)
  - PnP 角点顺序：trace corners 为 [LT, LB, RB, RT]，取 [0,3,2,1] → [LT, RT, RB, LB]
  - 法向 yaw：NormalYawOpt（±85°、0.2° 步长、15° 板倾角）
"""
from __future__ import annotations

import json
import math

import cv2
import numpy as np

from .math_tools import limit_rad, xyz2ypd
from .normyaw import NormalYawOpt, make_obj
from .types import (ArmorObs, RED, BLUE, EXTINGUISH, PURPLE, SMALL,
                    ONE, TWO, THREE, FOUR, FIVE, SENTRY, OUTPOST, BASE, NOT_ARMOR)

R_C2G = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_C2G = np.zeros(3)

COLS = {"red": RED, "blue": BLUE, "extinguish": EXTINGUISH, "purple": PURPLE}
NUMS = {"one": ONE, "two": TWO, "three": THREE, "four": FOUR, "five": FIVE,
        "sentry": SENTRY, "outpost": OUTPOST, "base": BASE}


def load_trace(path):
    header = None
    frames = []
    shots = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            t = d.get("type")
            if t == "meta" or header is None:
                header = d
            elif t == "frame":
                frames.append(d)
            elif t == "shot":
                shots.append(d)
    return header, frames, shots


class TraceAdapter:
    def __init__(self, header):
        I = header["intrinsics"]
        self.fx, self.fy, self.cx, self.cy = I["fx"], I["fy"], I["cx"], I["cy"]
        self.K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], float)
        self.D = np.array([I["k1"], I["k2"], I["p1"], I["p2"], 0.0], float)
        self.W = header["armor"]["width_m"]
        self.H = header["armor"]["height_m"]
        self.R_c2g = R_C2G.copy()
        self.t_c2g = T_C2G.copy()
        self.obj_tj = np.array([[0, self.W / 2, self.H / 2],
                                [0, -self.W / 2, self.H / 2],
                                [0, -self.W / 2, -self.H / 2],
                                [0, self.W / 2, -self.H / 2]], float)
        self.norm_opt = NormalYawOpt(self.K, self.D, self.R_c2g, self.t_c2g,
                                     make_obj(self.W, self.H), tilt_deg=15.0)
        self.header = header

    @staticmethod
    def _order(corners):
        return np.asarray(corners, float).reshape(4, 2)[[0, 3, 2, 1]]

    def solve_det(self, det, gy_deg):
        cs = self._order(det["corners"])
        ok, rv, tv = cv2.solvePnP(self.obj_tj, cs, self.K, self.D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        tc = tv.ravel()
        if tc[2] <= 0.2:
            return None
        pg = self.R_c2g @ tc + self.t_c2g
        c, s = math.cos(math.radians(gy_deg)), math.sin(math.radians(gy_deg))
        xw = c * pg[0] - s * pg[1]
        yw = s * pg[0] + c * pg[1]
        zw = pg[2]
        xyz = np.array([xw, yw, zw], dtype=float)
        ypd = xyz2ypd(xyz)
        try:
            _, ypr0, _ = self.norm_opt.solve(cs, gy_deg, pg)
        except Exception:
            ypr0 = limit_rad(math.atan2(yw, xw))
        return xyz, ypd, ypr0

    def frame_obs(self, fr):
        """返回 (armors, meta)：armors 仅含 PnP 成功的检测；color 按 trace 映射。"""
        gy = float(fr["state_yaw"])
        out = []
        for det in (fr.get("ext", {}).get("det_list") or []):
            if "corners" not in det:
                continue
            r = self.solve_det(det, gy)
            if r is None:
                continue
            xyz, ypd, ypr0 = r
            bb = det.get("bbox") or [0, 0, 0, 0]
            center = (bb[0] + 0.5 * bb[2], bb[1] + 0.5 * bb[3])
            name = NUMS.get(str(det.get("num", "")).lower(), FOUR)
            color = COLS.get(str(det.get("color", "")).lower(), BLUE)
            out.append(ArmorObs(name, SMALL, 1, center, xyz, [ypr0, 0.0, 0.0], ypd,
                                color=color, yaw_raw=ypr0))
        return out


class _IdentitySolver:
    """ArmorObs 已由适配器填好全字段，Tracker 的 solver.solve 不再需要做事。"""
    def solve(self, armor):
        return None
