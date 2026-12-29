"""tasks_auto_aim_armor.hpp 的枚举 + 供 Target/Tracker 使用的最小 Armor 数据类。"""
from __future__ import annotations

import numpy as np

# ArmorName
ONE, TWO, THREE, FOUR, FIVE, SENTRY, OUTPOST, BASE, NOT_ARMOR = range(9)
ARMOR_NAMES = ["one", "two", "three", "four", "five", "sentry", "outpost", "base", "not_armor"]

# ArmorType
BIG, SMALL = 0, 1

# Color
RED, BLUE, EXTINGUISH, PURPLE = 0, 1, 2, 3

# ArmorPriority（数值越小优先级越高）
PRIORITY = {"first": 1, "second": 2, "third": 3, "forth": 4, "fifth": 5}


class ArmorObs:
    """Tracker/Target 需要的最小 Armor 字段集；由 solver（本地 pnp + _NormalYawOpt）填充。"""

    __slots__ = ("color", "name", "type", "priority", "center",
                 "xyz_in_world", "ypr_in_world", "ypd_in_world", "yaw_raw")

    def __init__(self, name, armor_type, priority, center_xy,
                 xyz_in_world, ypr_in_world, ypd_in_world, color=RED, yaw_raw=None):
        self.color = color
        self.name = name
        self.type = armor_type
        self.priority = priority
        self.center = np.array(center_xy, dtype=float)        # 像素中心 (u, v)
        self.xyz_in_world = np.array(xyz_in_world, dtype=float)
        self.ypr_in_world = np.array(ypr_in_world, dtype=float)
        self.ypd_in_world = np.array(ypd_in_world, dtype=float)
        self.yaw_raw = float(self.ypr_in_world[0] if yaw_raw is None else yaw_raw)

    def __repr__(self):
        return (f"ArmorObs(name={self.name}, type={self.type}, pri={self.priority}, "
                f"center={self.center.tolist()}, xyz={np.round(self.xyz_in_world, 3).tolist()})")
