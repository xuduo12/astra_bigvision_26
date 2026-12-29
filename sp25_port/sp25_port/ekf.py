"""tools_extended_kalman_filter.cpp 逐行移植。

关键顺序（与教科书 EKF 不同，务必保留）：
  K = P Hᵀ (H P Hᵀ + R)⁻¹
  P = (I − K H) P (I − K H)ᵀ + K R Kᵀ            (Joseph)
  x = x_add(x, K · z_subtract(z, h(x先验)))
  residual = z_subtract(z, h(x后验))             # 用更新后的 x 再算一次
  S = H P Hᵀ + R                                 # 用更新后的 P
  nis  = residualᵀ S⁻¹ residual
  nees = (x − x先验)ᵀ P⁻¹ (x − x先验)
  nis/nees 阈值 0.711；recent_nis_failures 初值 [0]，window=100
"""
from __future__ import annotations

from collections import deque

import numpy as np


class ExtendedKalmanFilter:
    def __init__(self, x0, P0, x_add):
        self.x = np.array(x0, dtype=float).copy()
        self.P = np.array(P0, dtype=float).copy()
        self.I = np.eye(len(x0))
        self.x_add = x_add
        self.recent_nis_failures = deque([0])
        self.window_size = 100
        self.last_nis = 0.0
        self.nis_count = 0
        self.nees_count = 0
        self.total_count = 0

    def predict(self, F, Q, f):
        self.P = F @ self.P @ F.T + Q
        self.x = f(self.x)
        return self.x

    def update(self, z, H, R, h, z_subtract):
        x_prior = self.x.copy()
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        IKH = self.I - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        # h(x) 在 x 被替换前求值（C++ 实参求值顺序）
        self.x = self.x_add(self.x, K @ z_subtract(z, h(self.x)))
        residual = z_subtract(z, h(self.x))        # 更新后 x 再算一次
        S = H @ self.P @ H.T + R
        nis = float(residual @ np.linalg.inv(S) @ residual)
        dx = self.x - x_prior
        nees = float(dx @ np.linalg.inv(self.P) @ dx)
        if nis > 0.711:
            self.nis_count += 1
        if nees > 0.711:
            self.nees_count += 1
        self.total_count += 1
        self.last_nis = nis
        self.recent_nis_failures.append(1 if nis > 0.711 else 0)
        if len(self.recent_nis_failures) > self.window_size:
            self.recent_nis_failures.popleft()
        return self.x
