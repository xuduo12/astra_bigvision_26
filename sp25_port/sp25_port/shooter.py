"""tasks_auto_aim_shooter.cpp 移植：开火门控（3°/2° 容差 + 命令稳定 + 云台到位）。"""
from __future__ import annotations

import math


class Shooter:
    def __init__(self, first_tolerance_deg=3.0, second_tolerance_deg=2.0,
                 judge_distance=2.0, auto_fire=True):
        self.first_tolerance = first_tolerance_deg / 57.3
        self.second_tolerance = second_tolerance_deg / 57.3
        self.judge_distance = judge_distance
        self.auto_fire = bool(auto_fire)
        self.last_command = {"control": False, "shoot": False, "yaw": 0.0, "pitch": 0.0}
        self.has_last = False

    def shoot(self, command: dict, targets, gimbal_pos_yaw: float, aim_valid: bool) -> bool:
        if (not command.get("control")) or (not targets) or (not self.auto_fire):
            res = False
        else:
            t = targets[0]
            tol = (self.second_tolerance
                   if math.hypot(t.ekf.x[0], t.ekf.x[2]) > self.judge_distance
                   else self.first_tolerance)
            cmd_yaw = float(command["yaw"])
            last_yaw = float(self.last_command["yaw"])
            if self.has_last:
                res = bool(abs(last_yaw - cmd_yaw) < 2.0 * tol
                           and abs(float(gimbal_pos_yaw) - last_yaw) < tol
                           and aim_valid)
            else:
                res = False
        # 无论 true/false 末尾都刷新 last_command（C++ 原样）
        self.last_command = {
            "control": bool(command.get("control", False)),
            "shoot": bool(command.get("shoot", False)),
            "yaw": float(command.get("yaw", 0.0)),
            "pitch": float(command.get("pitch", 0.0)),
        }
        self.has_last = True
        return res
