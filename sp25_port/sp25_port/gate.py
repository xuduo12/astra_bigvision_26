"""南理工 RM2026（rmcs_auto_aim_v2）火控门控思想的可移植部分。

来源（GitHub Alliance-Algorithm/rmcs_auto_aim_v2, commit 4f434095）：
  src/module/fire_control/shoot_evaluator.cpp  -> ShootEvaluator
  src/kernel/fire_control.cpp                  -> attack_window_half / select_armor / armor_on_ray
  src/component.cpp                            -> GimbalCapabilityTracker（max_yaw_vel/acc 运行期自标定）

这些函数只吃"几何量"（中心、板位、角速度、云台能力），不依赖南理的像素级 EKF，
可以直接挂在 sp25_port 的 Target/Aimer/Planner 输出上做开火门控与选板窗口。
默认参数照抄南理 executor.yaml：attack_window=120°（半窗 60°）、degraded 12 rad/s、
redundancy 0.8、hysteresis 0.2、yaw_tol 0.07 m、pitch_tol 0.04 m。
"""
from __future__ import annotations

import math

import numpy as np

from .math_tools import limit_rad

DEG = 57.3


# --------------------------------------------------------------------------- geometry
def yaw_angle(center, armor) -> float:
    """南理 yaw_angle(center, armor)：center→原点 与 center→armor 的带符号夹角。

    装板正对枪口时 ≈ 0；侧对 → ±π/2；背对 → ≈ ±π。
    """
    c = np.asarray(center, dtype=float)
    a = np.asarray(armor, dtype=float)
    v1x, v1y = -c[0], -c[1]
    v2x, v2y = -c[0] + a[0], -c[1] + a[1]
    dot = v1x * v2x + v1y * v2y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    denom = n1 * n2
    if denom < 1e-6:
        return 0.0
    cos_t = min(1.0, max(-1.0, dot / denom))
    ang = math.acos(cos_t)
    cross = v1x * v2y - v1y * v2x
    return ang if cross >= 0.0 else -ang


class ShootEvaluator:
    """开火几何评估：gimbal 当前朝向 (yaw,pitch) 是否落在"命令点可命中窗口"内。

    与固定角度阈值（同济 3°/2°、本地 0.8°/0.3°）不同：容差是**米**（板半宽/半高），
    按距离换算成角（>dist_clamp 后不继续收窄），再按板朝向 cos(δ) 缩放。
    """

    def __init__(self, yaw_tolerance=0.07, pitch_tolerance=0.04, dist_clamp=5.0):
        self.yaw_tol = float(yaw_tolerance)      # m（小装甲板半宽 0.0669）
        self.pitch_tol = float(pitch_tolerance)  # m
        self.dist_clamp = float(dist_clamp)

    def evaluate(self, cmd: dict, yaw: float, pitch: float) -> bool:
        """cmd: {'yaw','pitch','center'(3,),'armor'(3,)}；yaw/pitch 为云台当前实际角。"""
        if not all(np.isfinite([cmd["yaw"], cmd["pitch"], yaw, pitch])):
            return False
        center = np.asarray(cmd["center"], dtype=float)
        armor = np.asarray(cmd["armor"], dtype=float)
        if not (np.all(np.isfinite(center)) and np.all(np.isfinite(armor))):
            return False
        dxy = math.hypot(armor[0], armor[1])
        if dxy < 0.01:
            return False
        ratio = min(dxy, self.dist_clamp) / dxy
        atk = armor * ratio

        scale = math.cos(yaw_angle(center, armor))
        yt = self.yaw_tol * scale
        pt = self.pitch_tol * scale

        # yaw 窗：atk 方位角 ± 横向 yt 在距离 dxy 处的方位差
        yaw_c = math.atan2(atk[1], atk[0])
        latx, laty = -math.sin(yaw_c), math.cos(yaw_c)
        left = limit_rad(math.atan2(atk[1] + laty * yt, atk[0] + latx * yt) - yaw_c)
        right = limit_rad(math.atan2(atk[1] - laty * yt, atk[0] - latx * yt) - yaw_c)
        ey = limit_rad(float(yaw) - float(cmd["yaw"]))
        if not (right <= ey <= left):
            return False

        # pitch 窗
        dxy_atk = math.hypot(atk[0], atk[1])
        p_c = math.atan2(atk[2], dxy_atk)
        pl = math.atan2(atk[2] - pt, dxy_atk) - p_c
        pu = math.atan2(atk[2] + pt, dxy_atk) - p_c
        ep = float(pitch) - float(cmd["pitch"])
        return pl <= ep <= pu


# --------------------------------------------------------------------------- attack window
def attack_window_half(omega: float, radius: float, distance: float,
                       max_yaw_vel: float, max_yaw_acc: float,
                       redundancy=0.8, degraded_angle_speed=12.0,
                       max_half_window_deg=60.0):
    """南理 get_attack_window：锯齿波动态攻击窗口（目标本体角半宽，rad）。

    返回：
      math.inf -> 不限（静止/慢转，用 max_half_window_deg）
      nan      -> 退化（|omega| > degraded_angle_speed）：下游改瞄车心 + armor_on_ray
      float    -> 动态半窗（已与 max_half_window_deg 取 min）
    """
    w = abs(float(omega))
    max_half = max_half_window_deg / DEG
    if w < 0.1:
        return math.inf
    if w > degraded_angle_speed:
        return float("nan")
    if max_yaw_vel <= 0.0 or max_yaw_acc <= 0.0:
        return math.inf
    r = float(radius)
    d = float(distance)
    if r <= 0.0 or d <= 0.0:
        return math.inf

    half_angle = math.pi / 4.0
    L = math.sqrt(d * d + r * r - 2.0 * d * r * math.cos(half_angle))
    A = math.asin(r * math.sin(half_angle) / L)
    stroke = 2.0 * A

    cycle_time = math.pi / (2.0 * w)
    v_track = stroke / cycle_time
    v_max = max_yaw_vel * redundancy
    a_max = max_yaw_acc * redundancy

    if math.sqrt(stroke * a_max) <= v_max + v_track:
        stable = stroke - 2.0 * v_track * math.sqrt(stroke / a_max)
    else:
        stable = (v_max * stroke / (v_max + v_track)
                  - v_track * (v_max + v_track) / a_max)
    stable = max(stable, 0.0)

    phi = stable * 0.5
    sin_sum = (d / r) * math.sin(phi)
    if sin_sum >= 1.0:
        half = math.inf
    else:
        half = math.asin(sin_sum) - phi
    return min(max_half, half)


def select_armor(center, aimpoints, half_window: float, omega: float,
                 last_idx: int = -1, hysteresis=0.2, use_pre_aim=True,
                 max_half_window_deg=60.0):
    """南理 evaluate_armor 的选板部分（不含弹道）。

    返回 (mode, idx_or_offset)：
      ('degraded', 0)         -> aimpoints 无效（omega 超退化阈值），下游瞄中心
      ('armor', idx)          -> 选第 idx 块板
      ('pre_aim', boundary)   -> 窗口内无板，瞄来板侧边界（boundary 为目标本体角偏移，rad）
      ('none', 0)             -> 无板且 use_pre_aim=False
    """
    center = np.asarray(center, dtype=float)
    pts = np.asarray(aimpoints, dtype=float)
    n = len(pts)
    if math.isnan(half_window):
        return "degraded", 0
    half = min(half_window, math.pi) if math.isfinite(half_window) else (max_half_window_deg / DEG)
    enter = half * (1.0 - hysteresis) if use_pre_aim else half
    exit_ = half * (1.0 + hysteresis)

    deltas = [limit_rad(yaw_angle(center, pts[i])) for i in range(n)]

    if use_pre_aim and 0 <= last_idx < n and abs(deltas[last_idx]) <= exit_:
        return "armor", int(last_idx)

    best_i, best_d = -1, 1e9
    for i in range(n):
        ad = abs(deltas[i])
        if ad <= enter and ad < best_d:
            best_d, best_i = ad, i
    if best_i >= 0:
        return "armor", best_i

    if not use_pre_aim:
        return "none", 0
    boundary = half if omega < 0 else -half
    return "pre_aim", boundary


def boundary_point(center, aimpoints, offset: float):
    """南理 boundary_point：来板一侧窗口边界在装甲轨道上的点（世界系 3D）。"""
    center = np.asarray(center, dtype=float)
    pts = np.asarray(aimpoints, dtype=float)
    n = len(pts)
    incoming = None
    best = 1e9
    for i in range(n):
        delta = limit_rad(yaw_angle(center, pts[i]))
        if ((offset > 0) == (delta > 0)) and abs(delta) < best:
            best = abs(delta)
            incoming = i
    if incoming is not None:
        radius = math.hypot(pts[incoming][0] - center[0], pts[incoming][1] - center[1])
        z = pts[incoming][2]
    else:
        radius = math.hypot(pts[0][0] - center[0], pts[0][1] - center[1])
        z = center[2]
    angle = math.atan2(-center[1], -center[0]) + offset
    return np.array([center[0] + radius * math.cos(angle),
                     center[1] + radius * math.sin(angle), z], dtype=float)


def armor_on_ray(center, aimpoints, yaw_tolerance=0.07) -> bool:
    """退化模式发弹判据：任一面板（|δ|<90°）板心到过车心射线的垂距 ≤ yaw_tolerance(m)。"""
    center = np.asarray(center, dtype=float)
    pts = np.asarray(aimpoints, dtype=float)
    cd = math.hypot(center[0], center[1])
    if cd <= 1e-6:
        return False
    for i in range(len(pts)):
        if abs(yaw_angle(center, pts[i])) >= math.pi / 2.0:
            continue
        offset = abs(pts[i][0] * center[1] - pts[i][1] * center[0]) / cd
        if offset <= yaw_tolerance:
            return True
    return False


class GimbalCapabilityTracker:
    """南理 component.cpp：用运行期实测角速度/角加速度维护云台能力上界（初值 3 rad/s, 100 rad/s²）。"""

    def __init__(self, init_max_vel=3.0, init_max_acc=100.0, ceiling_vel=None, ceiling_acc=None):
        self.max_yaw_vel = float(init_max_vel)
        self.max_yaw_acc = float(init_max_acc)
        self.ceiling_vel = None if ceiling_vel is None else float(ceiling_vel)
        self.ceiling_acc = None if ceiling_acc is None else float(ceiling_acc)
        self._last_t = None
        self._last_v = None

    def update(self, t: float, yaw_rate: float):
        if self._last_t is not None and self._last_v is not None:
            dt = float(t) - self._last_t
            if dt > 1e-6:
                acc = abs((float(yaw_rate) - self._last_v) / dt)
                self.max_yaw_acc = max(self.max_yaw_acc, acc)
        self.max_yaw_vel = max(self.max_yaw_vel, abs(float(yaw_rate)))
        if self.ceiling_vel is not None:
            self.max_yaw_vel = min(self.max_yaw_vel, self.ceiling_vel)
        if self.ceiling_acc is not None:
            self.max_yaw_acc = min(self.max_yaw_acc, self.ceiling_acc)
        self._last_t = float(t)
        self._last_v = float(yaw_rate)
