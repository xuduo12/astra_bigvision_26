"""tasks_auto_aim_aimer.cpp 移植：Aimer.aim（to_now）+ choose_aim_point。

时间由调用方以秒数传入（timestamp = 图像时间戳，now = 当前时刻）。
"""
from __future__ import annotations

import math

from .math_tools import limit_rad
from .trajectory import Trajectory
from .types import OUTPOST


class Aimer:
    def __init__(self, yaw_offset_deg=2.0, pitch_offset_deg=6.5,
                 comming_angle_deg=55.0, leaving_angle_deg=20.0,
                 decision_speed=7.0, high_speed_delay_time=0.0, low_speed_delay_time=0.0,
                 use_true_spin_branch=False, spin_window_deg=60.0):
        self.yaw_offset = yaw_offset_deg / 57.3
        self.pitch_offset = pitch_offset_deg / 57.3
        self.comming_angle = comming_angle_deg / 57.3
        self.leaving_angle = leaving_angle_deg / 57.3
        self.decision_speed = decision_speed
        self.high_speed_delay_time = high_speed_delay_time
        self.low_speed_delay_time = low_speed_delay_time
        # 移植开关（默认关，保持 C++ 原样语义）
        self.use_true_spin_branch = bool(use_true_spin_branch)
        self.spin_window = spin_window_deg / 57.3
        self.lock_id = -1
        self.debug_aim_point = (False, None)   # (valid, xyza)

    def delay_time(self, target) -> float:
        # 注意 C++ Aimer 此处是 x[7] > decision_speed（未取 abs）
        return (self.high_speed_delay_time if target.ekf.x[7] > self.decision_speed
                else self.low_speed_delay_time)

    def choose_aim_point(self, target):
        x = target.ekf.x
        xyza_list = target.armor_xyza_list()
        armor_num = len(xyza_list)
        if not target.jumped:
            self.debug_aim_point = (True, xyza_list[0])
            return True, xyza_list[0]

        center_yaw = math.atan2(x[2], x[0])
        delta_angle_list = [limit_rad(xyza_list[i][3] - center_yaw) for i in range(armor_num)]

        # C++ 原版：判的是 ekf_x()[8]（半径 r，恒 ≤2），不是 [7]（w）。
        # 默认保留原样；use_true_spin_branch=True 时按注释意图用 x[7]。
        cond_val = x[7] if self.use_true_spin_branch else x[8]
        cond = abs(cond_val) <= 2.0 and target.name != OUTPOST
        if cond:
            id_list = [i for i in range(armor_num)
                       if abs(delta_angle_list[i]) <= self.spin_window]
            if not id_list:
                self.debug_aim_point = (False, xyza_list[0])
                return False, xyza_list[0]
            if len(id_list) > 1:
                id0, id1 = id_list[0], id_list[1]
                if self.lock_id != id0 and self.lock_id != id1:
                    self.lock_id = (id0 if abs(delta_angle_list[id0]) < abs(delta_angle_list[id1])
                                    else id1)
                self.debug_aim_point = (True, xyza_list[int(self.lock_id)])
                return True, xyza_list[int(self.lock_id)]
            self.lock_id = -1
            self.debug_aim_point = (True, xyza_list[id_list[0]])
            return True, xyza_list[id_list[0]]

        if target.name == OUTPOST:
            coming_angle, leaving_angle = 70.0 / 57.3, 30.0 / 57.3
        else:
            coming_angle, leaving_angle = self.comming_angle, self.leaving_angle
        for i in range(armor_num):
            if abs(delta_angle_list[i]) > coming_angle:
                continue
            if x[7] > 0 and delta_angle_list[i] < leaving_angle:
                self.debug_aim_point = (True, xyza_list[i])
                return True, xyza_list[i]
            if x[7] < 0 and delta_angle_list[i] > -leaving_angle:
                self.debug_aim_point = (True, xyza_list[i])
                return True, xyza_list[i]
        self.debug_aim_point = (False, xyza_list[0])
        return False, xyza_list[0]

    def aim(self, targets, timestamp: float, now: float, bullet_speed: float,
            to_now: bool = True):
        """返回 dict: control, shoot, yaw, pitch, debug_aim_point。"""
        if not targets:
            return {"control": False, "shoot": False, "yaw": 0.0, "pitch": 0.0}
        target = targets[0].copy()
        delay_time = self.delay_time(target)
        bs = float(bullet_speed)
        if bs < 14.0:
            bs = 23.0

        if to_now:
            future = float(timestamp) + (float(now) - float(timestamp)) + delay_time
        else:
            future = float(timestamp) + 0.005 + delay_time
        target.predict_t(future)

        ok0, ap0 = self.choose_aim_point(target)
        self.debug_aim_point = (ok0, ap0)
        if not ok0:
            return {"control": False, "shoot": False, "yaw": 0.0, "pitch": 0.0}

        xyz0 = ap0[:3]
        d0 = math.hypot(xyz0[0], xyz0[1])
        traj0 = Trajectory(bs, d0, xyz0[2])
        if traj0.unsolvable:
            self.debug_aim_point = (False, ap0)
            return {"control": False, "shoot": False, "yaw": 0.0, "pitch": 0.0}

        prev = traj0.fly_time
        cur = traj0
        copies = [target.copy() for _ in range(10)]
        for it in range(10):
            copies[it].predict_t(future + prev)
            ok, ap = self.choose_aim_point(copies[it])
            self.debug_aim_point = (ok, ap)
            if not ok:
                return {"control": False, "shoot": False, "yaw": 0.0, "pitch": 0.0}
            xyz = ap[:3]
            d = math.hypot(xyz[0], xyz[1])
            cur = Trajectory(bs, d, xyz[2])
            if cur.unsolvable:
                self.debug_aim_point = (False, ap)
                return {"control": False, "shoot": False, "yaw": 0.0, "pitch": 0.0}
            if abs(cur.fly_time - prev) < 0.001:
                break
            prev = cur.fly_time

        final_xyz = self.debug_aim_point[1][:3]
        yaw = math.atan2(final_xyz[1], final_xyz[0]) + self.yaw_offset
        pitch = -(cur.pitch + self.pitch_offset)   # 世界系抬头为负
        return {"control": True, "shoot": False, "yaw": yaw, "pitch": pitch}
