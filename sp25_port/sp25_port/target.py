"""tasks_auto_aim_target.cpp 移植：11 维轨道 EKF Target。

状态 [x, vx, y, vy, z, vz, a, w, r, l, h]
  a: 装甲板 0 的朝向角；w: 角速度；r: 半径（板 0/2）；l: 板 1/3 半径增量；h: 板 1/3 高度增量。
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .ekf import ExtendedKalmanFilter
from .math_tools import TWO_PI, limit_rad, xyz2ypd, xyz2ypd_jacobian
from .types import OUTPOST, BIG, THREE, FOUR, FIVE


class Target:
    # 过程噪声（可由调参脚本覆盖；默认同 sp25 standard3）
    V1 = 100.0
    V2 = 400.0
    OUTPOST_V1 = 10.0
    OUTPOST_V2 = 0.1
    # 量测噪声（sp25 原值；可由调参脚本覆盖）：
    #   R = diag(R_YAW, R_PITCH, R_DIST_A*log(|Δ|+1)+R_DIST_B, R_ARMOR_LOG*log(d+1)+R_ARMOR_BASE)
    R_YAW = 4e-3
    R_PITCH = 4e-3
    R_DIST_A = 1.0
    R_DIST_B = 1.0
    R_ARMOR_LOG = 1.0 / 200.0
    R_ARMOR_BASE = 9e-2
    # 可选：按 |w| 做 R_yaw 增益调度（None=关闭，始终用 R_YAW）
    R_YAW_SLOW = None
    W_SPLIT = 1.0

    def __init__(self, armor, t: float, radius: float, armor_num: int, P0_dig):
        self.name = armor.name
        self.armor_type = armor.type
        self.priority = armor.priority
        self.jumped = False
        self.last_id = 0
        self.update_count = 0
        self.armor_num = int(armor_num)
        self.t = float(t)
        self.is_switch = False
        self.is_converged = False
        self.switch_count = 0

        r = float(radius)
        xyz = np.asarray(armor.xyz_in_world, dtype=float)
        ypr = np.asarray(armor.ypr_in_world, dtype=float)
        x0 = np.array([
            xyz[0] + r * math.cos(ypr[0]), 0.0,
            xyz[1] + r * math.sin(ypr[0]), 0.0,
            xyz[2], 0.0,
            ypr[0], 0.0,
            r, 0.0, 0.0,
        ], dtype=float)
        P0 = np.diag(np.asarray(P0_dig, dtype=float))
        self.ekf = ExtendedKalmanFilter(x0, P0, self._x_add)

    @staticmethod
    def _x_add(a, b):
        c = a + b
        c[6] = limit_rad(c[6])
        return c

    # ------------------------------------------------------------------ copy
    def copy(self) -> "Target":
        c = Target.__new__(Target)
        c.name = self.name
        c.armor_type = self.armor_type
        c.priority = self.priority
        c.jumped = self.jumped
        c.last_id = self.last_id
        c.update_count = self.update_count
        c.armor_num = self.armor_num
        c.t = self.t
        c.is_switch = self.is_switch
        c.is_converged = self.is_converged
        c.switch_count = self.switch_count
        e = ExtendedKalmanFilter(self.ekf.x, self.ekf.P, self._x_add)
        e.recent_nis_failures = deque(self.ekf.recent_nis_failures)
        e.window_size = self.ekf.window_size
        e.last_nis = self.ekf.last_nis
        e.nis_count = self.ekf.nis_count
        e.nees_count = self.ekf.nees_count
        e.total_count = self.ekf.total_count
        c.ekf = e
        return c

    # ------------------------------------------------------------------ predict
    def ekf_x(self):
        return self.ekf.x.copy()

    def predict_t(self, t: float):
        """time_point 重载：dt = t − t_，然后 t_ = t。"""
        dt = float(t) - self.t
        self.predict(dt)
        self.t = float(t)

    def predict(self, dt: float):
        dt = float(dt)
        F = np.eye(11)
        F[0, 1] = dt
        F[2, 3] = dt
        F[4, 5] = dt
        F[6, 7] = dt
        if self.name == OUTPOST:
            v1, v2 = self.OUTPOST_V1, self.OUTPOST_V2
        else:
            v1, v2 = self.V1, self.V2
        a = dt * dt * dt * dt / 4.0
        b = dt * dt * dt / 2.0
        c = dt * dt
        Q = np.zeros((11, 11))
        for off in (0, 2, 4):
            Q[off, off] = a * v1
            Q[off, off + 1] = b * v1
            Q[off + 1, off] = b * v1
            Q[off + 1, off + 1] = c * v1
        Q[6, 6] = a * v2
        Q[6, 7] = b * v2
        Q[7, 6] = b * v2
        Q[7, 7] = c * v2

        def f(x):
            xp = F @ x
            xp[6] = limit_rad(xp[6])
            return xp

        # 前哨站转速特判（convergened() 有置位副作用，保留调用）
        if self.convergened() and self.name == OUTPOST and abs(self.ekf.x[7]) > 2.0:
            self.ekf.x[7] = 2.51 if self.ekf.x[7] > 0 else -2.51

        self.ekf.predict(F, Q, f)

    # ------------------------------------------------------------------ geometry
    def h_armor_xyz(self, x, i: int):
        angle = limit_rad(x[6] + i * TWO_PI / self.armor_num)
        use_l_h = (self.armor_num == 4) and (i == 1 or i == 3)
        r = (x[8] + x[9]) if use_l_h else x[8]
        return np.array([
            x[0] - r * math.cos(angle),
            x[2] - r * math.sin(angle),
            (x[4] + x[10]) if use_l_h else x[4],
        ], dtype=float)

    def h_jacobian(self, x, i: int):
        angle = limit_rad(x[6] + i * TWO_PI / self.armor_num)
        use_l_h = (self.armor_num == 4) and (i == 1 or i == 3)
        r = (x[8] + x[9]) if use_l_h else x[8]
        dx_da = r * math.sin(angle)
        dy_da = -r * math.cos(angle)
        dx_dr = -math.cos(angle)
        dy_dr = -math.sin(angle)
        dx_dl = -math.cos(angle) if use_l_h else 0.0
        dy_dl = -math.sin(angle) if use_l_h else 0.0
        dz_dh = 1.0 if use_l_h else 0.0

        H_armor_xyza = np.zeros((4, 11))
        H_armor_xyza[0, 0] = 1.0
        H_armor_xyza[0, 6] = dx_da
        H_armor_xyza[0, 8] = dx_dr
        H_armor_xyza[0, 9] = dx_dl
        H_armor_xyza[1, 2] = 1.0
        H_armor_xyza[1, 6] = dy_da
        H_armor_xyza[1, 8] = dy_dr
        H_armor_xyza[1, 9] = dy_dl
        H_armor_xyza[2, 4] = 1.0
        H_armor_xyza[2, 10] = dz_dh
        H_armor_xyza[3, 6] = 1.0

        xyz = self.h_armor_xyz(x, i)
        H_armor_ypd = xyz2ypd_jacobian(xyz)
        H_armor_ypda = np.zeros((4, 4))
        H_armor_ypda[:3, :3] = H_armor_ypd
        H_armor_ypda[3, 3] = 1.0
        return H_armor_ypda @ H_armor_xyza

    def armor_xyza_list(self):
        out = []
        x = self.ekf.x
        for i in range(self.armor_num):
            angle = limit_rad(x[6] + i * TWO_PI / self.armor_num)
            xyz = self.h_armor_xyz(x, i)
            out.append(np.array([xyz[0], xyz[1], xyz[2], angle], dtype=float))
        return out

    # ------------------------------------------------------------------ update
    def update(self, armor):
        xyza_list = self.armor_xyza_list()
        order = sorted(range(self.armor_num),
                       key=lambda i: xyz2ypd(xyza_list[i][:3])[2])
        n_take = min(3, self.armor_num)          # C++ 写死 3；2 板（平衡）会越界，移植取 min
        min_angle_error = 1e10
        idx = 0
        for k in range(n_take):
            i = order[k]
            xyza = xyza_list[i]
            ypd = xyz2ypd(xyza[:3])
            angle_error = (abs(limit_rad(armor.ypr_in_world[0] - xyza[3]))
                           + abs(limit_rad(armor.ypd_in_world[0] - ypd[0])))
            if abs(angle_error) < abs(min_angle_error):
                idx = i
                min_angle_error = angle_error

        if idx != 0:
            self.jumped = True                   # 只置 True，永不回 False
        self.is_switch = (idx != self.last_id)
        if self.is_switch:
            self.switch_count += 1
        self.last_id = idx
        self.update_count += 1
        self.update_ypda(armor, idx)

    def update_ypda(self, armor, idx: int):
        H = self.h_jacobian(self.ekf.x, idx)
        center_yaw = math.atan2(armor.xyz_in_world[1], armor.xyz_in_world[0])
        delta_angle = limit_rad(armor.ypr_in_world[0] - center_yaw)
        r_yaw = self.R_YAW
        if self.R_YAW_SLOW is not None:
            frac = min(1.0, abs(float(self.ekf.x[7])) / max(1e-6, float(self.W_SPLIT)))
            r_yaw = self.R_YAW_SLOW + (self.R_YAW - self.R_YAW_SLOW) * frac
        R = np.diag([
            r_yaw,
            self.R_PITCH,
            self.R_DIST_A * math.log(abs(delta_angle) + 1.0) + self.R_DIST_B,
            self.R_ARMOR_LOG * math.log(abs(armor.ypd_in_world[2]) + 1.0) + self.R_ARMOR_BASE,
        ])

        def h(x):
            xyz = self.h_armor_xyz(x, idx)
            ypd = xyz2ypd(xyz)
            angle = limit_rad(x[6] + idx * TWO_PI / self.armor_num)
            return np.array([ypd[0], ypd[1], ypd[2], angle], dtype=float)

        def z_subtract(a, b):
            c = np.array(a, dtype=float) - np.array(b, dtype=float)
            c[0] = limit_rad(c[0])
            c[1] = limit_rad(c[1])
            c[3] = limit_rad(c[3])
            return c

        z = np.array([armor.ypd_in_world[0], armor.ypd_in_world[1],
                      armor.ypd_in_world[2], armor.ypr_in_world[0]], dtype=float)
        self.ekf.update(z, H, R, h, z_subtract)

    def diverged(self) -> bool:
        x = self.ekf.x
        r_ok = 0.05 < x[8] < 0.5
        l_ok = 0.05 < (x[8] + x[9]) < 0.5
        return not (r_ok and l_ok)

    def convergened(self) -> bool:
        if self.name != OUTPOST and self.update_count > 3 and not self.diverged():
            self.is_converged = True
        if self.name == OUTPOST and self.update_count > 10 and not self.diverged():
            self.is_converged = True
        return self.is_converged


class TargetSynthetic(Target):
    """测试用：Target(double x, double vyaw, double radius, double h) 构造（P0 全 0）。"""

    def __init__(self, x=0.0, vyaw=0.0, radius=0.0, h=0.0):
        self.name = FOUR
        self.armor_type = BIG
        self.priority = 1
        self.jumped = False
        self.last_id = 0
        self.update_count = 0
        self.armor_num = 4
        self.t = 0.0
        self.is_switch = False
        self.is_converged = False
        self.switch_count = 0
        # golden 基准固定用 sp25 原版过程噪声，不随 tuned profile 变化
        self.V1 = 100.0
        self.V2 = 400.0
        self.ekf = ExtendedKalmanFilter(
            np.array([x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h], dtype=float),
            np.zeros((11, 11)), self._x_add)
