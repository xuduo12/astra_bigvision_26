"""tasks_auto_aim_tracker.cpp 第一重载（单相机；不含全向感知重载）。"""
from __future__ import annotations

import numpy as np

from .target import Target
from .types import BIG, THREE, FOUR, FIVE, OUTPOST, BASE


class Tracker:
    def __init__(self, enemy_color=0, min_detect_count=5, max_temp_lost_count=15,
                 outpost_max_temp_lost_count=75, img_center=(320.0, 320.0)):
        self.solver = None
        self.enemy_color = enemy_color
        self.min_detect_count = int(min_detect_count)
        self.max_temp_lost_count = int(max_temp_lost_count)
        self.outpost_max_temp_lost_count = int(outpost_max_temp_lost_count)
        self.normal_temp_lost_count = self.max_temp_lost_count
        self.max_temp_lost_count_cur = self.max_temp_lost_count
        self.detect_count = 0
        self.temp_lost_count = 0
        self.state = "lost"
        self.pre_state = "lost"
        self.target = None
        self.last_timestamp = 0.0
        self.has_last_timestamp = False
        self.img_center = np.array(img_center, dtype=float)

    def set_solver(self, solver):
        self.solver = solver

    # ------------------------------------------------------------------ state machine
    def _state_machine(self, found: bool):
        s = self.state
        if s == "lost":
            if not found:
                return
            self.state = "detecting"
            self.detect_count = 1
        elif s == "detecting":
            if found:
                self.detect_count += 1
                if self.detect_count >= self.min_detect_count:
                    self.state = "tracking"
            else:
                self.detect_count = 0
                self.state = "lost"
        elif s == "tracking":
            if found:
                return
            self.temp_lost_count = 1
            self.state = "temp_lost"
        elif s == "temp_lost":
            if found:
                self.state = "tracking"
            else:
                self.temp_lost_count += 1
                if self.target is not None and self.target.name == OUTPOST:
                    self.max_temp_lost_count_cur = self.outpost_max_temp_lost_count
                else:
                    self.max_temp_lost_count_cur = self.normal_temp_lost_count
                if self.temp_lost_count > self.max_temp_lost_count_cur:
                    self.state = "lost"

    # ------------------------------------------------------------------ set / update
    def _set_target(self, armors, t: float) -> bool:
        if not armors:
            return False
        armor = armors[0]
        if self.solver is not None:
            self.solver.solve(armor)
        is_balance = (armor.type == BIG) and (armor.name in (THREE, FOUR, FIVE))
        if is_balance:
            P0 = [1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1]
            self.target = Target(armor, t, 0.2, 2, P0)
        elif armor.name == OUTPOST:
            P0 = [1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0, 0]
            self.target = Target(armor, t, 0.2765, 3, P0)
        elif armor.name == BASE:
            P0 = [1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0]
            self.target = Target(armor, t, 0.3205, 3, P0)
        else:
            P0 = [1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1]
            self.target = Target(armor, t, 0.2, 4, P0)
        return True

    def _update_target(self, armors, t: float) -> bool:
        self.target.predict_t(t)
        found = [a for a in armors
                 if a.name == self.target.name and a.type == self.target.armor_type]
        if not found:
            return False
        for armor in found:
            if self.solver is not None:
                self.solver.solve(armor)
            self.target.update(armor)
        return True

    # ------------------------------------------------------------------ track
    def track(self, armors, t: float):
        dt = float(t) - self.last_timestamp if self.has_last_timestamp else 0.0
        self.last_timestamp = float(t)
        self.has_last_timestamp = True
        if self.state != "lost" and dt > 0.1:
            self.state = "lost"

        armors = [a for a in armors if a.color == self.enemy_color]
        # 先按离图像中心距离稳定排序，再按 priority 稳定排序
        armors = sorted(armors, key=lambda a: float(np.linalg.norm(a.center - self.img_center)))
        armors = sorted(armors, key=lambda a: a.priority)

        if self.state == "lost":
            found = self._set_target(armors, t)
        else:
            found = self._update_target(armors, t)
        self._state_machine(found)

        if self.state != "lost" and self.target.diverged():
            self.state = "lost"
            return []
        if sum(self.target.ekf.recent_nis_failures) >= (0.4 * self.target.ekf.window_size):
            self.state = "lost"
            return []
        if self.state == "lost":
            return []
        return [self.target]
