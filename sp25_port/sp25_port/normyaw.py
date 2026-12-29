"""法向角优化（对应本地 model_spin.py 的 _NormalYawOpt，逐行移植；已验证与 trace 的 PnP 约定一致）。

输入：det（需有 bbox、corners），gy_ref_deg（曝光时刻编码器 yaw），以及 PnP 参数。
输出：(ypd, ypr0)。ypr0 = limit_rad(gy_ref + psi_best)，与 Tongji Target 的 x[6]（ypr_in_world[0]）同语义。
"""
from __future__ import annotations

import math

import numpy as np

# 本地 pnp.obj 约定：z=0 平面，x=±W/2，y=±H/2；M 把 Tongji 的 (y 横向, z 竖) 映射到此约定
_M = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)


def make_obj(width_m: float, height_m: float):
    """由真实板宽/高生成 pnp.obj（z=0 平面，x=±W/2, y=±H/2），顺序匹配 corners [LT, RT, RB, LB]。"""
    # 与 pnp 约定一致：obj = M^T @ obj_tongji
    obj_tj = np.array([[0, width_m / 2, height_m / 2],
                       [0, -width_m / 2, height_m / 2],
                       [0, -width_m / 2, -height_m / 2],
                       [0, width_m / 2, -height_m / 2]], dtype=float)
    return obj_tj @ _M   # (M^T @ obj_tj.T).T == obj_tj @ M


class NormalYawOpt:
    def __init__(self, K, D, R_c2g, t_c2g, obj, tilt_deg=15.0):
        self.K = np.asarray(K, dtype=float)
        self.D = np.asarray(D, dtype=float)
        self.R = np.asarray(R_c2g, dtype=float)
        self.t = np.asarray(t_c2g, dtype=float)
        self.obj = np.asarray(obj, dtype=np.float64)
        psis = np.radians(np.arange(-85.0, 85.01, 0.2))
        self.psis = psis
        cp, sp = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
        Rs_tj = np.zeros((len(psis), 3, 3))
        cy, sy = np.cos(psis), np.sin(psis)
        Rs_tj[:, 0, 0] = cy * cp
        Rs_tj[:, 0, 1] = -sy
        Rs_tj[:, 0, 2] = cy * sp
        Rs_tj[:, 1, 0] = sy * cp
        Rs_tj[:, 1, 1] = cy
        Rs_tj[:, 1, 2] = sy * sp
        Rs_tj[:, 2, 0] = -sp
        Rs_tj[:, 2, 1] = 0.0
        Rs_tj[:, 2, 2] = cp
        Rs_g = Rs_tj @ _M
        self.Rs_c = np.einsum('ij,njk->nik', self.R.T, Rs_g)

    def _err(self, idxs, img, tac):
        Rsub = self.Rs_c[idxs]
        pts_c = np.einsum('nij,kj->nki', Rsub, self.obj) + tac[None, None, :]
        z = np.maximum(1e-3, pts_c[:, :, 2])
        K = self.K
        proj = np.stack([pts_c[:, :, 0] / z * K[0, 0] + K[0, 2],
                         pts_c[:, :, 1] / z * K[1, 1] + K[1, 2]], axis=2)
        return np.sum(np.linalg.norm(proj - img[None, :, :], axis=2), axis=1)

    def solve(self, corners_img, gy_ref_deg, pg):
        """corners_img: (4,2) 顺序 [LT, RT, RB, LB]；pg: 相机→云台系 tvec（3,）。"""
        img = np.asarray(corners_img, dtype=float).reshape(4, 2)
        gy_r = math.radians(float(gy_ref_deg))
        tac = self.R.T @ (np.asarray(pg, dtype=float) - self.t)
        idx = np.arange(0, len(self.psis), 5)
        errs = self._err(idx, img, tac)
        psi0 = self.psis[idx[int(np.argmin(errs))]]
        idxs = np.where(np.abs(self.psis - psi0) <= math.radians(2.5))[0]
        errs2 = self._err(idxs, img, tac)
        best = int(idxs[int(np.argmin(errs2))])
        return best, float(limit_rad(gy_r + self.psis[best])), float(errs2.min())


def limit_rad(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a <= -math.pi:
        a += 2 * math.pi
    return a
