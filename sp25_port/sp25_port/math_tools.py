"""tools/math_tools.cpp 逐行移植（sp_vision_25, Tongji）。

只保留自瞄链路用到的函数；不依赖 Eigen，纯 numpy。
"""
from __future__ import annotations

import math

import numpy as np

PI = math.pi
TWO_PI = 2.0 * PI


def limit_rad(a: float) -> float:
    """while 循环，(−π, π]，−π 映射到 +π（与 model_spin.py 的 % 取法在端点不同）。"""
    while a > PI:
        a -= TWO_PI
    while a <= -PI:
        a += TWO_PI
    return a


def xyz2ypd(xyz):
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    return np.array([math.atan2(y, x),
                     math.atan2(z, math.hypot(x, y)),
                     math.sqrt(x * x + y * y + z * z)], dtype=float)


def xyz2ypd_jacobian(xyz):
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    r2xy = x * x + y * y          # C++ 无 epsilon（原样保留）
    r2 = r2xy + z * z
    J = np.zeros((3, 3))
    J[0, 0] = -y / r2xy
    J[0, 1] = x / r2xy
    J[1, 0] = -(x * z) / ((z * z / r2xy + 1.0) * r2xy ** 1.5)
    J[1, 1] = -(y * z) / ((z * z / r2xy + 1.0) * r2xy ** 1.5)
    J[1, 2] = 1.0 / ((z * z / r2xy + 1.0) * math.sqrt(r2xy))
    J[2, 0] = x / math.sqrt(r2)
    J[2, 1] = y / math.sqrt(r2)
    J[2, 2] = z / math.sqrt(r2)
    return J


def ypd2xyz(ypd):
    yaw, pitch, distance = float(ypd[0]), float(ypd[1]), float(ypd[2])
    return np.array([distance * math.cos(pitch) * math.cos(yaw),
                     distance * math.cos(pitch) * math.sin(yaw),
                     distance * math.sin(pitch)], dtype=float)


def ypd2xyz_jacobian(ypd):
    yaw, pitch, distance = float(ypd[0]), float(ypd[1]), float(ypd[2])
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([
        [-distance * cp * sy, -distance * sp * cy, cp * cy],
        [distance * cp * cy, -distance * sp * sy, cp * sy],
        [0.0, distance * cp, sp],
    ], dtype=float)


def rotation_matrix(ypr):
    """zyx 欧拉角 → R（roll=ypr[2], pitch=ypr[1], yaw=ypr[0]），与 C++ 同式。"""
    roll, pitch, yaw = float(ypr[2]), float(ypr[1]), float(ypr[0])
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=float)


def _quat_from_R(R):
    """3×3 旋转矩阵 → (w, x, y, z)，w ≥ 0。"""
    R = np.asarray(R, dtype=float)
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    return w, x, y, z


def eulers(q, axis0, axis1, axis2, extrinsic: bool = False):
    """四元数/旋转矩阵 → 欧拉角（evbernardes quaternion_to_euler 算法，照 C++ 逐行）。

    q: 3×3 旋转矩阵，或 (w, x, y, z) 四元数。
    常用：eulers(R, 2, 1, 0) → [yaw, pitch, roll]（intrinsic zyx）。
    """
    if isinstance(q, np.ndarray) and q.shape == (3, 3):
        w, x, y, z = _quat_from_R(q)
    else:
        w, x, y, z = q
    xyzw = np.array([x, y, z, w], dtype=float)  # 与 Eigen::Quaterniond::coeffs() 同序

    if not extrinsic:
        axis0, axis2 = axis2, axis0
    i, j, k = axis0, axis1, axis2
    is_proper = (i == k)
    if is_proper:
        k = 3 - i - j
    sign = (i - j) * (j - k) * (k - i) / 2.0

    if is_proper:
        a = xyzw[3]
        b = xyzw[i]
        c = xyzw[j]
        d = xyzw[k] * sign
    else:
        a = xyzw[3] - xyzw[j]
        b = xyzw[i] + xyzw[k] * sign
        c = xyzw[j] + xyzw[3]
        d = xyzw[k] * sign - xyzw[i]

    n2 = a * a + b * b + c * c + d * d
    e1 = math.acos(2.0 * (a * a + b * b) / n2 - 1.0)
    half_sum = math.atan2(b, a)
    half_diff = math.atan2(-d, c)

    eps = 1e-7
    safe1 = abs(e1) >= eps
    safe2 = abs(e1 - PI) >= eps
    safe = safe1 and safe2
    if safe:
        e0 = half_sum + half_diff
        e2 = half_sum - half_diff
    else:
        if not extrinsic:
            e0 = 0.0
            e2 = 0.0
            if not safe1:
                e2 = 2.0 * half_sum
            if not safe2:
                e2 = -2.0 * half_diff
        else:
            e2 = 0.0
            e0 = 0.0
            if not safe1:
                e0 = 2.0 * half_sum
            if not safe2:
                e0 = 2.0 * half_diff

    e = [limit_rad(e0), limit_rad(e1), limit_rad(e2)]
    if not is_proper:
        e[2] *= sign
        e[1] -= PI / 2.0
    if not extrinsic:
        e[0], e[2] = e[2], e[0]
    return np.array(e, dtype=float)


def get_abs_angle(vec1, vec2) -> float:
    v1 = np.asarray(vec1, dtype=float)
    v2 = np.asarray(vec2, dtype=float)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return math.acos(float(np.dot(v1, v2)) / (n1 * n2))


def limit_min_max(x: float, lo: float, hi: float) -> float:
    if x > hi:
        return hi
    if x < lo:
        return lo
    return x
