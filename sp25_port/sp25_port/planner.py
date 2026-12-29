"""tasks_auto_aim_planner_planner.cpp 移植：Planner（TinyMPC 轨迹跟踪）。

注意：plan(Target) 按值传参（Python 里先 copy）；Planner 的 aim() 永远取水平最近槽，
不走 choose_aim_point 的窗口/锁板逻辑。
"""
from __future__ import annotations

import math

import numpy as np

from .math_tools import limit_rad
from .tinympc import TinySolver
from .trajectory import Trajectory

DT = 0.01
HALF_HORIZON = 50
HORIZON = 100


class Planner:
    def __init__(self, yaw_offset_deg=2.0, pitch_offset_deg=6.5, fire_thresh=0.0035,
                 decision_speed=7.0, high_speed_delay_time=0.0, low_speed_delay_time=0.0,
                 max_yaw_acc=50.0, max_pitch_acc=100.0,
                 Q_yaw=(9e6, 0.0), R_yaw=(1.0,),
                 Q_pitch=(9e6, 0.0), R_pitch=(1.0,)):
        self.yaw_offset_ = yaw_offset_deg / 57.3
        self.pitch_offset_ = pitch_offset_deg / 57.3
        self.fire_thresh_ = fire_thresh
        self.decision_speed_ = decision_speed
        self.high_speed_delay_time_ = high_speed_delay_time
        self.low_speed_delay_time_ = low_speed_delay_time
        A = [[1.0, DT], [0.0, 1.0]]
        B = [[0.0], [DT]]
        f = [0.0, 0.0]
        self.yaw_solver = TinySolver(A, B, f, Q_yaw, R_yaw, 1.0, HORIZON, max_yaw_acc)
        self.pitch_solver = TinySolver(A, B, f, Q_pitch, R_pitch, 1.0, HORIZON, max_pitch_acc)
        self.debug_xyza = None

    # ------------------------------------------------------------------ aim
    def aim(self, target, bullet_speed: float):
        min_dist = 1e10
        xyz = None
        yaw = 0.0
        for xyza in target.armor_xyza_list():
            dist = math.hypot(xyza[0], xyza[1])
            if dist < min_dist:
                min_dist = dist
                xyz = xyza[:3].copy()
                yaw = float(xyza[3])
        self.debug_xyza = [xyz[0], xyz[1], xyz[2], yaw]
        azim = math.atan2(xyz[1], xyz[0])
        bt = Trajectory(bullet_speed, min_dist, xyz[2])
        if bt.unsolvable:
            raise RuntimeError("Unsolvable bullet trajectory!")
        return np.array([limit_rad(azim + self.yaw_offset_),
                         -bt.pitch - self.pitch_offset_], dtype=float)

    def get_trajectory(self, target, yaw0: float, bullet_speed: float):
        traj = np.zeros((4, HORIZON))
        target.predict(-DT * (HALF_HORIZON + 1))
        yp_last = self.aim(target, bullet_speed)
        target.predict(DT)                                   # [0] = −HALF_HORIZON·DT
        yp = self.aim(target, bullet_speed)
        for i in range(HORIZON):
            target.predict(DT)
            yp_next = self.aim(target, bullet_speed)
            yaw_vel = limit_rad(yp_next[0] - yp_last[0]) / (2.0 * DT)
            pitch_vel = (yp_next[1] - yp_last[1]) / (2.0 * DT)
            traj[:, i] = [limit_rad(yp[0] - yaw0), yaw_vel, yp[1], pitch_vel]
            yp_last = yp
            yp = yp_next
        return traj

    # ------------------------------------------------------------------ plan
    def plan(self, target_in, bullet_speed: float) -> dict:
        """与 C++ `Plan plan(Target target, double bullet_speed)` 一致：内部操作副本。"""
        target = target_in.copy()
        bs = float(bullet_speed)
        if bs < 10.0 or bs > 25.0:
            bs = 22.0

        min_dist = 1e10
        xyz = None
        for xyza in target.armor_xyza_list():
            dist = math.hypot(xyza[0], xyza[1])
            if dist < min_dist:
                min_dist = dist
                xyz = xyza[:3].copy()
        bt = Trajectory(bs, min_dist, xyz[2])
        target.predict(bt.fly_time)

        try:
            yaw0 = float(self.aim(target, bs)[0])
            traj = self.get_trajectory(target, yaw0, bs)
        except RuntimeError:
            return {"control": False, "fire": False}

        ys = self.yaw_solver
        ys.set_x0([traj[0, 0], traj[1, 0]])
        ys.Xref = traj[0:2, :].copy()
        ys.solve()

        ps = self.pitch_solver
        ps.set_x0([traj[2, 0], traj[3, 0]])
        ps.Xref = traj[2:4, :].copy()
        ps.solve()

        k = HALF_HORIZON + 2
        fire_err = math.hypot(traj[0, k] - ys.x[0, k], traj[2, k] - ps.x[0, k])
        out = {
            "control": True,
            "target_yaw": float(limit_rad(traj[0, HALF_HORIZON] + yaw0)),
            "target_pitch": float(traj[2, HALF_HORIZON]),
            "yaw": float(limit_rad(ys.x[0, HALF_HORIZON] + yaw0)),
            "yaw_vel": float(ys.x[1, HALF_HORIZON]),
            "yaw_acc": float(ys.u[0, HALF_HORIZON]),
            "pitch": float(ps.x[0, HALF_HORIZON]),
            "pitch_vel": float(ps.x[1, HALF_HORIZON]),
            "pitch_acc": float(ps.u[0, HALF_HORIZON]),
            "fire": bool(fire_err < self.fire_thresh_),
            "_dbg": {
                "yaw0": yaw0,
                "yaw_solved": ys.last_solved, "yaw_iters": ys.last_iters,
                "pitch_solved": ps.last_solved, "pitch_iters": ps.last_iters,
                "fire_err": float(fire_err),
            },
        }
        return out

    def plan_optional(self, target, now: float, bullet_speed: float) -> dict:
        """C++ `plan(std::optional<Target>, double)`：先 predict(now+delay)，再按值 copy。"""
        if target is None:
            return {"control": False, "fire": False}
        t = target.copy()
        delay = (self.high_speed_delay_time_ if abs(t.ekf.x[7]) > self.decision_speed_
                 else self.low_speed_delay_time_)
        t.predict_t(float(now) + delay)
        return self.plan(t, bullet_speed)
