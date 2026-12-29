from __future__ import annotations
import math
import numpy as np
from .ballistics import Ballistics


class Planner:
    def __init__(self, cfg, ball: Ballistics):
        self.c = cfg
        self.b = ball
        self.nominal_v0 = float(cfg.get("v0", ball.v0))
        self.v0_est = self.nominal_v0
        self.limit = float(cfg.get("bias_limit_deg", 1.5))
        # 初始偏差（来自实弹标定，如 15 m 弹群质心相对装甲中心偏移）；在线 on_miss 会继续修正
        self.yaw_bias = max(-self.limit, min(self.limit, float(cfg.get("bias_init_yaw_deg", 0.0))))
        self.pitch_bias = max(-self.limit, min(self.limit, float(cfg.get("bias_init_pitch_deg", 0.0))))
        self.shots = 0

    # ---- first shot guard -------------------------------------------------
    def first_shot_ready(self, since_start, aligned, settle, track_age):
        if not self.c.get("enable", True):
            return True
        return (since_start >= float(self.c.get("spinup_s", 0.6))
                and track_age >= float(self.c.get("track_age_s", 0.2))
                and aligned and settle >= int(self.c.get("settle_frames", 3)))

    # ---- correction -------------------------------------------------------
    def correction(self, distance, first_shot):
        if not self.c.get("enable", True):
            return 0.0, 0.0, self.v0_est, 0.0
        hit_pitch = math.degrees(math.atan(0.0260405 / max(1.0, distance)))
        hit_yaw = math.degrees(math.atan(0.0668985 / max(1.0, distance)))
        if self.c.get("enable_dp", True):
            py, pv = self._plan(self.pitch_bias, hit_pitch, self._dp_sigma("pitch"))
            yy, _ = self._plan(self.yaw_bias, hit_yaw, self._dp_sigma("yaw"))
        else:
            py, yy, pv = self.pitch_bias, self.yaw_bias, 0.0
        if first_shot:
            py += float(self.c.get("first_shot_bias_pitch_deg", 0.0))
            yy += float(self.c.get("first_shot_bias_yaw_deg", 0.0))
        lim = self.limit
        return (max(-lim, min(lim, yy)), max(-lim, min(lim, py)), self.v0_est, pv)

    # ---- observation ------------------------------------------------------
    def on_miss(self, dyaw, dpitch, distance):
        g = float(self.c.get("bias_gain", 0.6))
        self.yaw_bias = max(-self.limit, min(self.limit, self.yaw_bias - g * dyaw))
        self.pitch_bias = max(-self.limit, min(self.limit, self.pitch_bias - g * dpitch))
        h = 0.1
        tp = self.b.solve_at_v0(distance, self.v0_est + h).pitch_deg
        tm = self.b.solve_at_v0(distance, self.v0_est - h).pitch_deg
        dtheta = (tp - tm) / (2 * h)
        if abs(dtheta) > 1e-6:
            dv = (-dpitch) / dtheta
            self.v0_est = max(float(self.c.get("v0_min", 14.0)),
                              min(float(self.c.get("v0_max", 17.0)),
                                  self.v0_est + float(self.c.get("v0_gain", 0.5)) * dv))

    def on_hit(self):
        self.yaw_bias *= 0.5
        self.pitch_bias *= 0.5

    def on_shot(self):
        self.shots += 1

    # ---- certainty-equivalence DP over bias ------------------------------
    def _dp_sigma(self, axis):
        """各向异性 DP 散布核：yaw/pitch 分别取实测 σ，缺省回退旧标量 dp_sigma。"""
        key = "dp_sigma_pitch_deg" if axis == "pitch" else "dp_sigma_yaw_deg"
        return float(self.c.get(key, self.c.get("dp_sigma", 0.15)))

    def _plan(self, mean, hit_sigma, dp_sigma=None):
        B = self.limit
        N = 41
        grid = np.linspace(-B, B, N)
        step = grid[1] - grid[0]
        base = self._dp_sigma("yaw") if dp_sigma is None else float(dp_sigma)
        sig = math.hypot(base, hit_sigma)
        learn = float(self.c.get("dp_learn", 0.5))
        cost = float(self.c.get("dp_cost", 0.15))
        H = int(self.c.get("dp_horizon", 3))
        Jn = np.zeros(N)
        best_u = np.zeros(N)
        for _ in range(H):
            J = np.zeros(N)
            for i, m in enumerate(grid):
                z = (m - grid) / sig
                p = np.exp(-0.5 * z * z)
                m2 = np.clip(m + learn * (m - grid), -B, B)
                J2 = np.interp(m2, grid, Jn)
                val = p + (1 - p) * J2 - cost
                k = int(np.argmax(val))
                J[i] = val[k]
                best_u[i] = grid[k]
            Jn = J
        k = int(np.argmin(np.abs(grid - max(-B, min(B, mean)))))
        return float(best_u[k]), float(Jn[k])
