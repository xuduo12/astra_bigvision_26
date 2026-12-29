"""联盟赛（RoboMaster）42 mm 弹丸命中率“闭环”仿真引擎 —— **纯软件 sim，不连相机/串口/网络**。

定位
----
回答三件事（见 ``docs/plan/LEAGUE_SIM_SPEC_20261221.md``）：
1. 不同靶机运动下 42 mm 弹丸**物理可达**的命中率是多少；
2. 现有栈（42 mm 弹道 + 25 Hz 串口 + 55 ms 视觉 + pitch 手动）离标准差多少；
3. 调什么参数能补上（暴露/延迟/pitch/云台/火控时间量化）。

本文件只 import 复用现有模块（不改动任何其它文件）：
``PnPSolver`` / ``Tracker`` / ``Predictor`` / ``Planner`` / ``FireGate`` / ``Ballistics`` /
``GimbalSim`` / ``YawSmoother`` / ``TargetLock``，检测环节用 ``detection_model.DetectionModel``
（概率+噪声模型，不渲染图像；接口冻结，见 spec §3）。

坐标系与角度约定（与现有 ``pnp.py`` + ``config/competition_live.yaml`` 严格一致）
-------------------------------------------------------------------------------
- 场坐标：``x`` 右、``y`` 前、``z`` 上（右手系，单位 m）。云台转轴在
  ``(0, 0, pivot_height)``；相机在转轴前方 ``t_ext = (0.10, 0, 0)`` m（配置外参）。
- “瞄准角”约定（与 PnP 输出/云台指令同一套）：对目标方向 ``u = p_target - pivot``，
  ``aim_yaw = atan2(-u_x, u_y)``（+ = 向左，即 -x），``aim_pitch = atan2(u_z, hypot(u_x, u_y))``
  （+ = 抬高）。这与 ``PnPSolver`` 的 ``pose.yaw = gimbal_yaw - yaw_sign*yaw(pg)``
  （yaw_sign=-1）在“云台对准目标”时严格自洽：对准时 pose.yaw==gimbal_yaw、pose.pitch==gimbal_pitch。
- 相机系（OpenCV）：x 右、y 下、z 前。世界→机器人系（前/左/上）：
  ``fwd = (-cosψ sinθ, cosψ cosθ, sinψ)``，``left = (-cosθ, -sinθ, 0)``，``up = fwd × left``；
  机器人系→相机系：``p_cam = R_ext^T (p_robot - t_ext)``，投影用 ``cv2.projectPoints``（含畸变）。
  于是无噪声 ``solvePnP`` 可逐位还原真值（自检 ``pnp_roundtrip_selfcheck``）。

三时钟（spec §2，**禁止提前看未来**）
------------------------------------
===== ============================================= =========================
t_exp 曝光开始时刻（100 Hz MCU 网格量化，≤10 ms）      决定图像内容的世界状态
t_proc t_exp + 曝光 + t_infer + jitter                检测/PnP 完成、观测注入时刻
t_cmd  火控解算/串口下发时刻（send_hz 网格，25 Hz）    云台角度指令
t_fire 开火决策 + pre_fire + launch_delay + 10 Hz 量化 弹道起点
===== ============================================= =========================
云台实际角只由“已下发指令”经 ``GimbalSim`` 二阶动力学得到；控制器只能看到 ``Pose``（观测）
与 ``GimbalState``（反馈），看不到任何真值 —— ``world_hint`` 只传检测框，不传未来。

弹道/命中判据（spec §6）
------------------------
- 42.5 mm 弹（r=21.25 mm）、v0=16.0±0.05、k_drag=0.0043965、g=9.81、可选风；
- 3D RK4（dt=5e-4）求与“目标板平面（飞行期间随时间平移+旋转）”的**首次相交**；
- ``hit_strict``：交点落在板面矩形 ``[-W/2,W/2]×[-H/2,H/2]`` 内；
- ``hit_touch``（联盟赛口径，主指标）：弹丸圆柱与板面相交 → 中心到矩形距离 ≤ 21.25 mm
  （到矩形的欧氏距离，角点自然按圆角处理），且从板正面进入（``v·n < 0``）。

确定性
------
``np.random.SeedSequence(seed)`` 派生 5 条独立流（运动/检测/辅助日志/发弹/操作手），
同 seed 同参数两次运行结果逐位一致（``tests/test_league_sim.py`` 有断言）。

**所有输出都是 sim 值，不冒充实弹。**
"""
from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Optional, Protocol, Sequence

import numpy as np
import yaml

try:  # cv2 已在 pnp.py 依赖链中（投影/畸变用）
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .ballistics import Ballistics, Trajectory
from .gimbal_sim import GimbalParams, GimbalSim
from .planner import Planner
from .pnp import PnPSolver
from .predictor import Predictor, Tracker
from .safety import FireGate
from .target_lock import TargetLock
from .types import AimCommand, Detection, GimbalState, Pose
from .yaw_filter import YawSmoother

# ---------------------------------------------------------------------------
# 依赖：检测模型（league-calib 所有，接口冻结；缺失/接口不符时用本地等价兜底）
# ---------------------------------------------------------------------------
_DETECTION_MODEL_PATH = ""
_DETECTION_MODEL_ERR = ""
try:  # pragma: no cover - 正常路径
    from . import detection_model as _det_mod
    from .detection_model import DetectionModel, FrameGeom, default_params as _det_default_params

    _DETECTION_MODEL_PATH = getattr(_det_mod, "__file__", "autoaim/detection_model.py")
    _DETECTION_MODEL_OK = True
except Exception as exc:  # pragma: no cover - 只在检测模型文件缺失/接口被改时走
    _DETECTION_MODEL_OK = False
    _DETECTION_MODEL_ERR = f"{type(exc).__name__}: {exc}"
    DetectionModel = None  # type: ignore
    FrameGeom = None  # type: ignore
    _det_default_params = None  # type: ignore


SIM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # deploy/autoaim_competition
DEFAULT_CONTROL_CONFIG = os.path.join(SIM_ROOT, "config", "competition_live.yaml")

BULLET_RADIUS_M = 0.02125          # 42.5 mm 弹丸半径（touch 判定用）
# 靶面两档：小装甲 = 官方 GLB；大装甲 220×110 mm【待核，参数可配】
PLATE_SIZES = {
    "small": (0.133797, 0.052081),
    "large": (0.220, 0.110),
}
PLATE_NOTES = {
    "small": "133.797×52.081 mm（官方 GLB），touch 等效半宽/半高 +21.25 mm",
    "large": "220×110 mm【待核】，touch 等效半宽/半高 +21.25 mm；英雄 42mm 主要打大装甲",
}
GRAVITY = 9.81
DT_MCU = 0.01                      # 100 Hz 状态帧
SHOT_RK4_DT = 5e-4                 # 弹道 RK4 步长（spec §6）
SHOT_MAX_FLIGHT_S = 0.9            # 7 m 飞行 ~0.45 s，留裕量
SQRT2 = math.sqrt(2.0)

MOTIONS = ("static", "t05", "t1", "t2", "l03", "random",
           "spin60", "spin100", "spin150", "spin_t1", "dual", "spin_custom",
           "spin4_360", "spin4_540", "spin4_900")
SPIN4_MOTIONS = ("spin4_360", "spin4_540", "spin4_900")   # 4 板小陀螺（60/90/150 rpm；LEAGUE_SPIN4_SPEC）
DISTANCES = (2.0, 3.0, 5.0, 7.0)
AZIMUTHS = (0.0, 15.0, -15.0)
# 曝光/帧率档（spec §8）。注意：实际帧周期 = max(1/fps, 曝光+读出)，80 ms 曝光物理上
# 只能 ~12.5 fps（实测 80 ms 静态测试 1 Hz 日志 742 帧/59 s ≈ 12.6 fps，吻合）。
EXPOSURE_PRESETS = {
    "80ms@25fps": dict(exposure_ms=80.0, fps=25.0),
    "20ms@50fps": dict(exposure_ms=20.0, fps=50.0),
    "20ms@100fps": dict(exposure_ms=20.0, fps=100.0),
    # 2026-12-22 Bruce 真机实测口径（RTX4060 ONNX 11–12 ms；15 ms@60 fps；mean≈23 @gain16）
    "15ms@60fps": dict(exposure_ms=15.0, fps=60.0, latency_ms=11.5, mean_per_ms=1.5,
                       frame_readout_s=0.001),
}

ASSUMPTIONS = [
    "【推断】云台频响取 GimbalSim 默认（wn=28 rad/s, ζ=0.9, ≤720°/s, 8 ms, 死区0.015°, 编码器0.01°）；本机无实测频响。",
    "【推断】目标机动为“匀速段+瞬时换向”（三角波/随机方向），无加速度约束实测；random 每 1.5 s 换向。",
    "【推断】横向靶 t05/t1/t2 在 ±lane_m(默认2.0 m) 间往返匀速（否则 30 s 后跑出视场）；l03 在 ±long_amp(1.0 m) 间往返。",
    "【推断】板心高度 0.30 m、云台转轴高 0.35 m（由实测 pitch_raw≈-0.99°@2.93 m 反推）；相机在转轴前 0.10 m（配置外参）。",
    "【待核】大装甲 220×110 mm（联盟赛英雄 42mm 主要打大装甲；PnP 的 armor 参数随 plate 档切换，避免距离尺度错）。",
    "【推断】小装甲 133.797×52.081 mm（官方 GLB）；hit_touch 一律用“矩形膨胀弹丸半径 21.25 mm”，hit_strict 用原始矩形。",
    "【外部锚点】HUST 2024 42mm 实弹 0–10 m 静止 90%、7 m 前哨站旋转 81.5%；同济 16 m 固定点≈50%；实战 42mm 34–50%；发弹延迟 165 ms±12.7 ms（与本 config 一致）。",
    "【推断】检测概率/角点噪声来自 detection_model（4 组 1 Hz 日志标定，秒级分辨率；补光外推）。",
    "【推断】视觉延迟 = 曝光 + 推理延迟档（55/25/15 ms）+ jitter；PnP 注入的云台角默认取 t_proc 时刻最新状态（复刻 pipeline.py 真实行为），可选 exp 历史补偿。",
    "【推断】10 Hz 发弹量化 = 开火决策到出膛多等 0~0.1 s（对齐 10 Hz 网格），代价 v*0.05 s 量级。",
    "【假设】出膛方向 = t_fire 时刻云台实际指向（物理）；提前量默认只用 ToF（连续跟踪下才自洽）。现有 Predictor 把 pre_fire+launch_delay 也算进提前量，开火延迟期间云台继续跟踪 → 动目标系统过提前 (pre_fire+launch_delay)·ω（用 predictor_lead_mode=full 复现，见报告瓶颈）。",
    "【推断】pitch 手动：操作手按目视设 hold=初始距离理想抬角±N(0,0.5°) + Gauss-Markov 手抖 σ_op=0.5°(τ=1s) + 慢漂移速率≤0.2°/s、幅度±0.5°。",
    "【推断】弹道散布按 15 m 实弹标定 σ_yaw=0.327°/σ_pitch=0.391°（角量，随距离线性放大）；v0 散布 0.05 m/s、发弹延迟 3 ms。",
    "【推断】仿真不含图像渲染，检测成功是概率模型；命中判定用弹丸中心线穿板平面 + 21.25 mm 圆角缓冲。",
    "【实测/推断】p_det 语义 = 目标在视场内单帧检出概率；本引擎先做 FOV 几何（640×640、四角全在画面内留 4px）与板可见性（法向点积>0.2）判定，再抽样 p_det；det_rate（端到端）与 det_rate_inview（在视场内）分开报。",
    "【口径】v_perp 默认用“目标相对云台”的垂直视线速度（spec 接口定义）；标定用绝对视向角速度，二者在“稳定跟踪”时不同，v_perp_mode=absolute 可做敏感性对比（见报告）。",
    "【推断】火控解算/门控按 25 Hz 串口节拍执行，Tracker 按检测到达帧更新（≤100 Hz）；未模拟 trajectory 拟合在线修正（on_miss/on_hit 不调用）。",
]


# ---------------------------------------------------------------------------
# 快速 2D 弹道（与 autoaim.ballistics.Ballistics 数值等价，供 Predictor 每 tick 解算）
# ---------------------------------------------------------------------------
class _FastBall:
    """``Ballistics`` 的快速等价实现（表格插值），物理与原实现完全一致。

    ``Predictor.solve`` 每个控制 tick 要调 ``ball.solve(d_lead)`` 6 次；原实现每个新距离
    要 26 次二分 × RK4（≈21 ms），移动目标每 tick 都是新距离 → 30 s 仿真会 >40 s。
    这里用同样的 RK4/阻力/重力在 0.2–10 m 上预计算 ``(pitch, flight_s)`` 表（步长 0.2 m，
    一次 ~0.13 s），线性插值误差 ≤0.005°/≤0.4 ms（自检见 tests/test_league_sim.py）。
    非默认 v0 或非零风直接回落原 ``Ballistics.solve``（本仿真不用）。
    """

    _TABLE: dict = {}

    def __init__(self, base: Ballistics):
        self._base = base
        self.v0 = float(base.v0)
        self.delay = float(base.delay)
        self.pre_fire_s = float(base.pre_fire_s)
        self.k = float(base.k)
        self.g = float(base.g)
        key = (round(self.v0, 6), round(self.k, 10), round(self.g, 6))
        tab = _FastBall._TABLE.get(key)
        if tab is None:
            grid = np.arange(0.2, 10.001, 0.2)
            pitch, flight = [], []
            for d in grid:
                p, t = self._solve_flat(float(d))
                pitch.append(p)
                flight.append(t)
            pitch = np.asarray(pitch, float)
            flight = np.asarray(flight, float)
            # 三次 Hermite 插值的端点斜率（np.gradient 二阶精度）；12 m/s 下弹道曲率更大，
            # 原线性插值在 0.2 m 网格上误差可达 0.04°，不满足 ≤0.01° 自检。
            dp = np.gradient(pitch, grid)
            dt = np.gradient(flight, grid)
            tab = (grid, pitch, flight, dp, dt)
            _FastBall._TABLE[key] = tab
        self._grid, self._pitch, self._flight, self._dp, self._df = tab

    # ---- 物理：与 Ballistics._sim 同一套 RK4（阻力 ∝ v²、dt=5e-4）----
    def _sim_flat(self, theta, distance, dt=5e-4):
        x = y = 0.0
        vx, vy = self.v0 * math.cos(theta), self.v0 * math.sin(theta)
        t = 0.0
        xp = yp = tp = 0.0
        while x < distance and t < 3.0:
            xp, yp, tp = x, y, t
            k1 = (vx, vy, -self.k * math.hypot(vx, vy) * vx,
                  -self.g - self.k * math.hypot(vx, vy) * vy)
            vx2, vy2 = vx + dt / 2 * k1[2], vy + dt / 2 * k1[3]
            k2 = (vx2, vy2, -self.k * math.hypot(vx2, vy2) * vx2,
                  -self.g - self.k * math.hypot(vx2, vy2) * vy2)
            vx3, vy3 = vx + dt / 2 * k2[2], vy + dt / 2 * k2[3]
            k3 = (vx3, vy3, -self.k * math.hypot(vx3, vy3) * vx3,
                  -self.g - self.k * math.hypot(vx3, vy3) * vy3)
            vx4, vy4 = vx + dt * k3[2], vy + dt * k3[3]
            k4 = (vx4, vy4, -self.k * math.hypot(vx4, vy4) * vx4,
                  -self.g - self.k * math.hypot(vx4, vy4) * vy4)
            x += dt * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
            y += dt * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
            vx += dt * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6
            vy += dt * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) / 6
            t += dt
        frac = (distance - xp) / (x - xp) if abs(x - xp) > 1e-12 else 0.0
        return yp + frac * (y - yp), tp + frac * (t - tp)

    def _solve_flat(self, distance):
        """Newton 求“平射命中同高目标”的抬角（几何导数 d/cos²θ 收敛快，3 次足够）。

        积分步长取 2e-3（Newton）/1e-3（终值）：相对 ``Ballistics``（dt=5e-4）抬角误差
        ≤2.4e-4°、飞行时间误差 ≤1e-6 s（测试 ``fast_ball_accuracy`` 断言 ≤0.01°/≤0.5 ms）。
        """
        theta = math.atan(0.5 * self.g * distance / (self.v0 * self.v0))
        # 几何导数只对无阻力精确；12 m/s 低初速下阻力项让 3 次 Newton 尚未收敛（误差 ~0.04°），
        # 这里放宽到 8 次并加收敛判据（残差 <1e-5 m 即停），表构建一次性成本几乎不变。
        for _ in range(8):
            y, _ = self._sim_flat(theta, distance, dt=2e-3)
            if abs(y) < 1e-5:
                break
            dy = distance / max(1e-6, math.cos(theta) ** 2)   # 几何导数（忽略阻力修正）
            theta -= y / dy
        y, t = self._sim_flat(theta, distance, dt=1e-3)
        return math.degrees(theta), float(t)

    # ---- 对外接口（Predictor 只用 solve / solve_at_v0 / pre_fire_s / delay）----
    def solve(self, distance, v0=None, wind_mps=None):
        d = float(distance)
        if v0 is not None and abs(float(v0) - self.v0) > 1e-9:
            return self._base.solve(d, v0, wind_mps)
        if wind_mps is not None and abs(float(wind_mps)) > 1e-9:
            return self._base.solve(d, v0, wind_mps)
        if d <= 0.2:
            return Trajectory(0.0, 0.0)
        d = min(max(d, self._grid[0]), self._grid[-1])
        x = self._grid
        i = int(np.searchsorted(x, d, side="right")) - 1
        i = max(0, min(len(x) - 2, i))
        h = float(x[i + 1] - x[i])
        u = (float(d) - float(x[i])) / h
        u2, u3 = u * u, u * u * u
        h00, h10 = 2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u
        h01, h11 = -2.0 * u3 + 3.0 * u2, u3 - u2
        pitch = (h00 * self._pitch[i] + h10 * h * self._dp[i]
                 + h01 * self._pitch[i + 1] + h11 * h * self._dp[i + 1])
        flight = (h00 * self._flight[i] + h10 * h * self._df[i]
                  + h01 * self._flight[i + 1] + h11 * h * self._df[i + 1])
        return Trajectory(float(pitch), float(flight))

    def solve_at_v0(self, distance, v0):
        return self.solve(distance, v0)

    def total_lead_s(self, distance, v0=None, wind_mps=None):
        return self.pre_fire_s + self.delay + self.solve(distance, v0, wind_mps).flight_s

    def __getattr__(self, name):   # 其余方法/属性透传真实 Ballistics
        return getattr(self._base, name)


# ---------------------------------------------------------------------------
# 几何工具：瞄准角基、世界→机器人→相机、投影
# ---------------------------------------------------------------------------
def aim_basis(yaw_deg: float, pitch_deg: float):
    """瞄准角基（世界坐标）：返回 (fwd, left, up) 三个行向量。

    fwd  = (-cosψ sinθ, cosψ cosθ, sinψ)   （θ=ψ=0 时 +y，即相机初始朝向）
    left = (-cosθ, -sinθ, 0)               （水平左，⊥fwd）
    up   = fwd × left = (sinψ sinθ, -sinψ cosθ, cosψ)
    """
    th, ps = math.radians(yaw_deg), math.radians(pitch_deg)
    cth, sth, cps, sps = math.cos(th), math.sin(th), math.cos(ps), math.sin(ps)
    fwd = np.array([-cps * sth, cps * cth, sps])
    left = np.array([-cth, -sth, 0.0])
    up = np.cross(fwd, left)
    return fwd, left, up


def aim_angles(direction: np.ndarray):
    """世界方向向量 → 瞄准角 (yaw°, pitch°)，与 PnP/云台同一约定。"""
    d = np.asarray(direction, float)
    yaw = math.degrees(math.atan2(-d[0], d[1]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    return yaw, pitch


def world_to_robot_batch(points_w: np.ndarray, pivot: np.ndarray,
                         yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """世界点 (N,3) → 机器人系 (N,3)：分量 = (·fwd, ·left, ·up)，原点 = 云台转轴。"""
    fwd, left, up = aim_basis(yaw_deg, pitch_deg)
    rel = np.asarray(points_w, float) - np.asarray(pivot, float)
    return np.stack([rel @ fwd, rel @ left, rel @ up], axis=1)


def robot_to_camera_batch(points_robot: np.ndarray, r_ext: np.ndarray, t_ext: np.ndarray):
    """机器人系 (N,3) → 相机系 (N,3)。配置外参定义 ``p_robot = R@pcam + t``（pipeline 同款）。"""
    return (np.asarray(points_robot, float) - np.asarray(t_ext, float)) @ np.asarray(r_ext, float)


def project_points_camera(points_cam: np.ndarray, intr: dict) -> np.ndarray:
    """相机系 3D 点 (N,3) → 像素 (N,2)（含 k1/k2/p1/p2 畸变）。"""
    if cv2 is None:  # pragma: no cover
        raise RuntimeError("cv2 not available")
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], float)
    D = np.array([intr.get("k1", 0.0), intr.get("k2", 0.0),
                  intr.get("p1", 0.0), intr.get("p2", 0.0), 0.0], float)
    pts = np.asarray(points_cam, float).reshape(-1, 1, 3)
    uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2)


def project_world_points(points_w: np.ndarray, pivot: np.ndarray, gimbal_yaw: float,
                         gimbal_pitch: float, intr: dict, r_ext: np.ndarray,
                         t_ext: np.ndarray) -> np.ndarray:
    """世界点 → 像素（云台角 = 云台实际角）。"""
    robot = world_to_robot_batch(points_w, pivot, gimbal_yaw, gimbal_pitch)
    cam = robot_to_camera_batch(robot, r_ext, t_ext)
    return project_points_camera(cam, intr)


def camera_origin(pivot: np.ndarray, gimbal_yaw: float, gimbal_pitch: float,
                  t_ext: np.ndarray) -> np.ndarray:
    """相机光心世界坐标 = 转轴 + t_ext（机器人系，前/左/上）。"""
    fwd, left, up = aim_basis(gimbal_yaw, gimbal_pitch)
    return np.asarray(pivot, float) + t_ext[0] * fwd + t_ext[1] * left + t_ext[2] * up


def point_to_rect_dist(u: float, v: float, half_w: float, half_h: float) -> float:
    """板面局部坐标 (u,v) 到矩形 [-hw,hw]×[-hh,hh] 的欧氏距离（角点天然圆角）。"""
    du = max(abs(u) - half_w, 0.0)
    dv = max(abs(v) - half_h, 0.0)
    return math.hypot(du, dv)


class _FallbackFrameGeom:  # pragma: no cover - 兜底（detection_model 缺失时）
    def __init__(self, corners_px, distance_m, plate_w_px, plate_h_px, v_perp_mps=0.0,
                 omega_radps=0.0, mean=160.0, exposure_s=0.08, fx=1301.3619, yaw_rate_dps=0.0):
        self.corners_px = corners_px
        self.distance_m = distance_m
        self.plate_w_px = plate_w_px
        self.plate_h_px = plate_h_px
        self.v_perp_mps = v_perp_mps
        self.omega_radps = omega_radps
        self.mean = mean
        self.exposure_s = exposure_s
        self.fx = fx
        self.yaw_rate_dps = yaw_rate_dps


@dataclass
class _FallbackDetParams:
    a0: float = 1.2
    a1: float = 6.0
    blur_cap: float = 0.45
    a2: float = 0.6
    bright_lo: float = 60.0
    bright_hi: float = 160.0
    c0: float = 0.35
    c1: float = 2.5
    t_infer_s: float = 0.043
    jitter_s: float = 0.008
    sigma_px_max: float = 6.0


class _FallbackDetectionModel:  # pragma: no cover - 兜底（与 detection_model 同物理形式）
    """detection_model.py 缺失/接口不符时的本地等价兜底（公式同 spec §3，参数为占位）。"""

    def __init__(self, params=None):
        self.p = params or _FallbackDetParams()

    def predict(self, g, rng=None):
        p = self.p
        blur = g.fx * (abs(g.v_perp_mps) * g.exposure_s
                       + (g.plate_w_px / max(g.fx, 1e-9) * g.distance_m / 2.0)
                       * abs(g.omega_radps) * g.exposure_s) / max(g.distance_m, 0.2)
        ratio = blur / max(g.plate_w_px, 1e-6)
        b = (0.0 if g.mean >= p.bright_hi else
             (-1.0 if g.mean <= p.bright_lo else -(p.bright_hi - g.mean) / (p.bright_hi - p.bright_lo)))
        z = max(-60.0, min(60.0, p.a0 + p.a1 * (p.blur_cap - ratio) + p.a2 * b))
        p_det = 1.0 / (1.0 + math.exp(-z))
        if g.mean <= p.bright_lo - 20:
            p_det *= 0.2
        sigma = min(p.sigma_px_max, p.c0 + p.c1 * ratio)
        rng = rng or np.random.default_rng(0)
        return type("Outcome", (), dict(p_det=float(max(0.0, min(1.0, p_det))),
                                        corner_sigma_px=float(sigma), blur_px=float(blur),
                                        t_infer_s=float(p.t_infer_s),
                                        jitter_s=abs(float(rng.normal(0.0, p.jitter_s))),
                                        brightness_penalty=float(b)))()

    def sample_detected(self, g, rng):
        out = self.predict(g, rng)
        ok = bool(rng.random() < out.p_det)
        if not ok:
            return False, np.zeros((4, 2), np.float32)
        noisy = np.asarray(g.corners_px, np.float32) + \
            rng.normal(0.0, out.corner_sigma_px, (4, 2)).astype(np.float32)
        return True, noisy.astype(np.float32)


def build_detection_model():
    """返回 (model, frame_geom_factory, provenance)。接口不符时用等价兜底并记录。"""
    if _DETECTION_MODEL_OK:
        try:
            model = DetectionModel(_det_default_params())
            return model, FrameGeom, {"source": "autoaim/detection_model.py", "fallback": False}
        except Exception as exc:  # pragma: no cover - 接口变动
            return (_FallbackDetectionModel(), _FallbackFrameGeom,
                    {"source": "autoaim/detection_model.py", "fallback": True,
                     "error": f"{type(exc).__name__}: {exc}"})
    return (_FallbackDetectionModel(), _FallbackFrameGeom,
            {"source": "local_fallback", "fallback": True, "error": _DETECTION_MODEL_ERR})


# ---------------------------------------------------------------------------
# 场景配置
# ---------------------------------------------------------------------------
@dataclass
class ScenarioConfig:
    """单个场景的全部可调参数（矩阵/扫参都只改这里；默认 = 基线矩阵配置）。"""
    motion: str = "static"
    distance_m: float = 3.0
    azimuth_deg: float = 0.0
    duration_s: float = 30.0
    seed: int = 0
    plate: str = "small"               # small（默认）| large（英雄 42mm 主要打大装甲）

    # --- 相机/检测（检测模型本身由 detection_model.py 提供，这里只给几何/曝光） ---
    exposure_ms: float = 20.0          # 默认=参考配置（20 ms @50 fps，有效帧周期 20 ms）
    fps: float = 50.0
    frame_readout_s: float = 0.002     # 帧间隔 = max(1/fps, 曝光 + 读出)
    mean_per_ms: float = 2.0           # 画面均值/ms：80ms→160（实测 static_test 带补光）
    detect_noise: bool = True           # False = 强制检出且无角点噪声（解析自检用）
    latency_ms: float = 25.0            # 推理延迟档（不含曝光）：55 现状 / 25 TensorRT / 15 理想
    # --- 图像域去模糊预处理（运动模糊 → 卷积复原，见 autoaim/deblur.py）---
    deblur: bool = False                # True = 检出前先做卷积复原（默认关闭，保持既有基线）
    deblur_mode: str = "rl"             # rl（Richardson-Lucy）| wiener（Wiener 正则反卷积）
    deblur_nsr: float = 0.02            # Wiener 正则系数（噪声/信号功率比）
    deblur_sub_steps: int = 5           # 曝光窗口内采样步数（运动模糊积分精度）
    deblur_noise_sigma: float = 2.0     # 传感器噪声 σ（灰度级）
    deblur_burst: int = 5               # 多帧配准融合的帧数（burst 长度）
    deblur_flow: bool = False           # True = 用帧间光流（Farneback）配准，否则用角点相似变换
    deblur_reg: str = "sim"             # 配准模型：sim/nos/trans/tps（薄板样条非刚性）
    deblur_max_resid: float = 1.2       # 配准残差阈值（px）：超过的帧不参与融合
    deblur_max_scale: float = 0.04      # 帧间缩放偏差阈值：超过的帧不参与融合
    deblur_exposure: str = "uniform"    # uniform（均匀曝光）| coded（编码曝光/频闪快门）
    deblur_code: str = "c21"            # 编码码型（autoaim.deblur.CODED_PATTERNS）
    deblur_prior: str = "none"          # none | traj（跟踪先验仿射轨迹时空反卷积）

    # --- 云台 ---
    gimbal_model: str = "ideal"         # ideal（默认）| current（当前固件；未实现会标记）
    pitch_mode: str = "auto"            # auto（闭环）| manual（操作手保持）
    manual_sigma_deg: float = 0.5       # 操作手抖动 σ_op
    manual_hold_sigma_deg: float = 0.5  # 操作手按目视设 pitch_hold 的误差（每场景抽一次）
    manual_drift_dps: float = 0.2       # 漂移率上限 °/s
    manual_drift_max_deg: float = 0.4   # 漂移软限幅
    pnp_gimbal: str = "exp"             # exp=历史补偿（参考默认）| proc=复刻现状 pipeline 缺陷（用处理时刻状态）
    v_perp_mode: str = "relative"       # relative=目标相对云台的垂直视线速度（接口定义）| absolute=标定口径 d·|ω|

    # --- 发弹/弹道 ---
    # 预测提前量口径：
    #   tof  = 只用飞行时间 ToF 做提前量（物理正确：云台连续跟踪时，出膛方向 = 目标在“出膛+ToF”处）
    #   full = 复刻现有 Predictor 口径（pre_fire+launch_delay+ToF）。开火延迟期间云台继续跟踪，
    #          会多提前 (pre_fire+launch_delay)·ω → 动目标系统性过提前（引擎把它作为可复现的栈缺陷单列）
    predictor_lead_mode: str = "tof"
    reacquire_loss_s: float = 0.6      # 连续无有效 Pose 超过该时长就重置 KF（重捕），0=不重捕
    pose_timeout_s: float = 0.15       # 超过该时长无新 Pose 视为丢锁：停止外推、冻结最后有效瞄准
    # 开火门控的 at_target 判据：
    #   hit_window = 参考/优化判据：云台真实指向与“瞄准解”的角误差 ≤ 命中窗口（板半宽/半高+弹丸半径
    #                在距离上的张角 ×0.7 裕量）→ 保证“门控放行时弹道大概率能中”
    #   firmware   = 现状固件判据：编码器 vs 已下发指令 ≤0.1°（25 Hz 阶梯指令下，运动目标
    #                的 at_target 几乎恒 N —— 与实测日志 highfps/balanced/dynamic 全部 at=N 一致）
    gate_mode: str = "hit_window"
    fire_quantize_s: float = 0.1        # 10 Hz 发弹量化窗口
    v0_sigma: float = 0.05
    delay_sigma_s: float = 0.003
    aim_sigma_yaw_deg: float = 0.327    # 15 m 实弹标定（角量，随距离放大）
    aim_sigma_pitch_deg: float = 0.391
    wind_x_mps: float = 0.0
    wind_y_mps: float = 0.0

    # --- 目标/场地 ---
    armor_radius_m: float = 0.35
    armor_height_m: float = 0.30
    pivot_height_m: float = 0.35
    dual_angle_deg: float = 90.0
    dual_rotation_dps: float = 20.0     # 双板慢速轮换角速度
    plates: int = 1                     # 小陀螺装甲板数：1=单板（既有默认，结果逐位不变）；4=四板 90° 等分
    lane_m: float = 2.0                 # 横向靶往返半幅
    long_amp_m: float = 1.0             # 纵向靶往返半幅
    random_interval_s: float = 1.5
    random_speed_mps: float = 1.0
    target_accel_mps2: float = 2.0       # 靶机换向/变向的加速度上限【待核】
    custom_spin_dps: float = 0.0         # motion="spin_custom" 时的整机角速度
    fault_windows: tuple = ()            # 串口/MCU 反馈故障窗口 [(t0,t1), ...]（回放标定用）

    # --- 控制节拍 ---
    dt_mcu: float = DT_MCU
    send_hz: float = 25.0
    max_shots: int = 40

    def __post_init__(self):
        if int(self.plates) not in (1, 2, 3, 4):
            raise ValueError(f"plates must be 1|2|3|4, got {self.plates!r}")

    def n_plates(self) -> int:
        """实际装甲板数：spin4_* 运动恒为 4 板；其它运动取 ``plates`` 字段（默认 1）。"""
        if str(self.motion).startswith("spin4_"):
            return 4
        return int(self.plates)

    def scenario_id(self) -> str:
        return f"{self.motion}_{self.distance_m:g}m"

    def cell_id(self) -> str:
        """矩阵/CSV 用完整 id（含靶面档）。"""
        return f"{self.scenario_id()}_{self.plate}"

    def armor_size(self):
        if self.plate not in PLATE_SIZES:
            raise ValueError(f"unknown plate {self.plate!r}; known: {tuple(PLATE_SIZES)}")
        return PLATE_SIZES[self.plate]

    def with_(self, **kw) -> "ScenarioConfig":
        out = copy.deepcopy(self)
        for k, v in kw.items():
            if not hasattr(out, k):
                raise KeyError(f"unknown ScenarioConfig field: {k}")
            setattr(out, k, v)
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        # 默认单板（plates=1）时保持既有输出逐位不变（不含 plates 键）；多板/4 板才写出实际板数
        n_pl = self.n_plates()
        if n_pl != 1:
            d["plates"] = n_pl
        else:
            d.pop("plates", None)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 6)
        return d


# ---------------------------------------------------------------------------
# 世界 / 目标运动库（spec §1/§8）
# ---------------------------------------------------------------------------
@dataclass
class PlateState:
    """某时刻一块装甲板的世界位姿。板面坐标：u 沿板宽（水平）、v 沿板高（+z）。"""
    index: int
    center: np.ndarray        # 板心世界坐标 (3,)
    normal: np.ndarray        # 板法向（朝外/朝相机一侧）(3,)
    u: np.ndarray             # 板宽方向单位向量 (3,)
    v: np.ndarray             # 板高方向单位向量 (3,)
    center_vel: np.ndarray    # 板心速度 (3,)
    omega_radps: float        # 板绕 z 角速度（rad/s）


@dataclass
class WorldState:
    t: float
    robot_xy: np.ndarray
    heading_deg: float
    plates: list


def _patrol(t, speed: float, amp: float, accel: float):
    """“匀速段 + 加速度受限换向”的往返巡逻轨迹（t=0 在原点、朝 + 方向、速度=speed）。

    解析梯形速度剖面：加速 ta=speed/accel → 匀速 tc → 减速；单程位移 2·amp、周期 2T。
    加速度限制用于避免“瞬时反向”（会人为放大 motion 失败）；spec 的加速度约束【待核】，
    默认 accel=2 m/s²（与真实靶机底盘量级一致）。
    """
    t_arr = np.asarray(t, float)
    speed = max(float(speed), 1e-6)
    accel = max(float(accel), 1e-6)
    amp = max(float(amp), 1e-6)
    ta = speed / accel
    dist_acc = speed * speed / accel
    if dist_acc >= 2.0 * amp:          # 跑不到匀速段：三角形速度剖面
        v_peak = math.sqrt(accel * amp)
        ta = v_peak / accel
        v_use = v_peak
        tc = 0.0
    else:
        v_use = speed
        tc = (2.0 * amp - dist_acc) / speed
    T = 2.0 * ta + tc
    # t0：x(t0)=0 且速度>0（在首段加速或匀速段内）
    if 0.5 * accel * ta * ta >= amp:
        t0 = math.sqrt(2.0 * amp / accel)
    else:
        t0 = ta + (amp - 0.5 * accel * ta * ta) / v_use
    n = np.floor((t_arr + t0) / T)
    w = np.mod(t_arr + t0, T)
    x = np.where(
        w < ta, -amp + 0.5 * accel * w * w,
        np.where(w < ta + tc,
                 -amp + 0.5 * accel * ta * ta + v_use * (w - ta),
                 amp - 0.5 * accel * (T - w) ** 2))
    v = np.where(w < ta, accel * w,
                 np.where(w < ta + tc, v_use, -accel * (T - w)))
    sign = np.where(np.mod(n, 2.0) == 0.0, 1.0, -1.0)
    return x * sign, v * sign


class TargetMotion:
    """目标运动基类：机器人中心轨迹 + 板法向朝向（小陀螺时随整机旋转）。

    子类实现 ``_xy/_vel/_heading/_omega``（均支持 ndarray 时间），本类负责：
    - 板心 = 机器人中心 + R_armor·n（n 为水平外法向，n 角 χ 满足 n=(-sinχ, cosχ)）
    - 板心速度 = 机器人速度 + R_armor·ω·(-cosχ, -sinχ)
    - ``plates_arrays`` 给弹道命中判定用的向量化时变板平面
    """

    name = "static"
    spin = False

    def __init__(self, scn: ScenarioConfig, rng: np.random.Generator):
        self.scn = scn
        self.rng = rng
        self.pivot = np.array([0.0, 0.0, scn.pivot_height_m])
        self.armor_r = float(scn.armor_radius_m)
        self.armor_h = float(scn.armor_height_m)
        # 初始方位角：aim_yaw=+A 对应机器人中心在 (-d sinA, d cosA)
        az = math.radians(float(scn.azimuth_deg))
        self.x0 = -float(scn.distance_m) * math.sin(az)
        self.y0 = float(scn.distance_m) * math.cos(az)
        self.heading0_deg = math.degrees(math.atan2(-(0.0 - self.x0), (0.0 - self.y0)))
        # 默认单板；dual 用两块
        self.plate_offsets_deg = (0.0,)

    # ---- 子类接口（ndarray 时间 → ndarray）----
    def _xy(self, t):
        raise NotImplementedError

    def _vel(self, t):
        raise NotImplementedError

    def _heading(self, t):
        raise NotImplementedError

    def _omega(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.full(t_arr.shape, 0.0)      # deg/s

    # ---- 通用：板位姿（向量化）----
    def plate_arrays(self, times, index: int = 0) -> dict:
        t_arr = np.atleast_1d(np.asarray(times, float))
        xy = self._xy(t_arr)
        vel = self._vel(t_arr)
        chi_deg = self._heading(t_arr) + float(self.plate_offsets_deg[index])
        chi = np.radians(chi_deg)
        omega = np.radians(self._omega(t_arr))           # rad/s
        cos_c, sin_c = np.cos(chi), np.sin(chi)
        ones = np.ones_like(chi)
        normals = np.stack([-sin_c, cos_c, np.zeros_like(chi)], axis=1)
        us = np.stack([cos_c, sin_c, np.zeros_like(chi)], axis=1)
        vs = np.stack([np.zeros_like(chi), np.zeros_like(chi), ones], axis=1)
        centers = np.empty((t_arr.size, 3))
        centers[:, 0] = xy[:, 0] + self.armor_r * normals[:, 0]
        centers[:, 1] = xy[:, 1] + self.armor_r * normals[:, 1]
        centers[:, 2] = self.armor_h
        cvel = np.zeros((t_arr.size, 3))
        cvel[:, 0] = vel[:, 0] + self.armor_r * omega * (-cos_c)
        cvel[:, 1] = vel[:, 1] + self.armor_r * omega * (-sin_c)
        return {"centers": centers, "normals": normals, "u": us, "v": vs,
                "center_vel": cvel, "omega_radps": omega}

    def state(self, t: float) -> WorldState:
        xy = self._xy(np.atleast_1d(float(t)))[0]
        plates = []
        for i in range(len(self.plate_offsets_deg)):
            arr = self.plate_arrays(float(t), index=i)
            plates.append(PlateState(i, arr["centers"][0], arr["normals"][0],
                                     arr["u"][0], arr["v"][0], arr["center_vel"][0],
                                     float(arr["omega_radps"][0])))
        return WorldState(float(t), xy, float(self._heading(np.atleast_1d(float(t)))[0]),
                          plates)

    def plate_index_at(self, t: float, pivot_xy=None) -> Optional[int]:
        """可见板选择：法向与“指向相机”方向点积 > 0.2，取最大者（spec §1 可见性判据）。"""
        pv = self.pivot[:2] if pivot_xy is None else np.asarray(pivot_xy, float)
        st = self.state(t)
        best, best_dot = None, -2.0
        for pl in st.plates:
            d = np.array([pv[0] - pl.center[0], pv[1] - pl.center[1]])
            nrm = float(np.linalg.norm(d))
            if nrm < 1e-6:
                continue
            dot = float(pl.normal[:2] @ (d / nrm))
            if dot > 0.2 and dot > best_dot:
                best, best_dot = pl.index, dot
        return best


class StaticMotion(TargetMotion):
    name = "static"

    def __init__(self, scn, rng):
        super().__init__(scn, rng)

    def _xy(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.stack([np.full_like(t_arr, self.x0), np.full_like(t_arr, self.y0)], 1)

    def _vel(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.zeros((t_arr.size, 2))

    def _heading(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.full(t_arr.shape, self.heading0_deg)      # 正对相机


class _PingPongMotion(TargetMotion):
    """机器人中心沿某轴往返匀速（横向 x 或纵向 y）+ 板固定朝前（n=(0,-1)）。"""

    axis = "x"
    heading_fixed_deg = 180.0     # n=(0,-1)：朝相机初始朝向（+y 场地的 -y 方向）

    def __init__(self, scn, rng, speed, amp):
        super().__init__(scn, rng)
        self.speed = float(speed)
        self.amp = float(amp)
        self.accel = float(getattr(scn, "target_accel_mps2", 2.0))

    def _disp(self, t):
        return _patrol(t, self.speed, self.amp, self.accel)

    def _xy(self, t):
        disp, _ = self._disp(t)
        t_arr = np.atleast_1d(np.asarray(t, float))
        if self.axis == "x":
            return np.stack([self.x0 + disp, np.full_like(t_arr, self.y0)], 1)
        return np.stack([np.full_like(t_arr, self.x0), self.y0 + disp], 1)

    def _vel(self, t):
        _, vel = self._disp(t)
        t_arr = np.atleast_1d(np.asarray(t, float))
        if self.axis == "x":
            return np.stack([vel, np.zeros_like(vel)], 1)
        return np.stack([np.zeros_like(vel), vel], 1)

    def _heading(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.full(t_arr.shape, self.heading_fixed_deg)


class LateralMotion(_PingPongMotion):
    axis = "x"


class LongitudinalMotion(_PingPongMotion):
    axis = "y"


class RandomMotion(TargetMotion):
    """随机机动：每 random_interval_s 换一次方向（速度大小 U(0,1) m/s，方向均匀），
    在 x0±lane_m / y0±long_amp 的矩形内反射（否则 30 s 会跑出视场）。"""
    name = "random"
    heading_fixed_deg = 180.0

    def __init__(self, scn, rng):
        super().__init__(scn, rng)
        self._dt = 0.002
        n = int((float(scn.duration_s) + 2.0) / self._dt) + 2
        xs = np.zeros(n)
        ys = np.zeros(n)
        vxs = np.zeros(n)
        vys = np.zeros(n)
        x, y = self.x0, self.y0
        vx = vy = 0.0
        self._vx_target = self._vy_target = 0.0
        next_change = 0.0
        x_lo, x_hi = self.x0 - float(scn.lane_m), self.x0 + float(scn.lane_m)
        y_lo, y_hi = self.y0 - float(scn.long_amp_m), self.y0 + float(scn.long_amp_m)
        interval = float(scn.random_interval_s)
        for i in range(n):
            t = i * self._dt
            if t + 1e-12 >= next_change:
                r = math.sqrt(float(rng.random())) * float(scn.random_speed_mps)
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                self._vx_target, self._vy_target = r * math.cos(ang), r * math.sin(ang)
                next_change += interval
            # 速度朝随机目标按加速度上限变化（避免瞬时反向的非物理加速度）
            a = float(getattr(scn, "target_accel_mps2", 2.0))
            dvx = max(-a * self._dt, min(a * self._dt, self._vx_target - vx))
            dvy = max(-a * self._dt, min(a * self._dt, self._vy_target - vy))
            vx += dvx
            vy += dvy
            x += vx * self._dt
            y += vy * self._dt
            if x < x_lo:
                x = 2 * x_lo - x
                vx = -vx
            elif x > x_hi:
                x = 2 * x_hi - x
                vx = -vx
            if y < y_lo:
                y = 2 * y_lo - y
                vy = -vy
            elif y > y_hi:
                y = 2 * y_hi - y
                vy = -vy
            xs[i], ys[i], vxs[i], vys[i] = x, y, vx, vy
        self._xs, self._ys, self._vxs, self._vys = xs, ys, vxs, vys
        self._ts = np.arange(n) * self._dt

    def _xy(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.stack([np.interp(t_arr, self._ts, self._xs),
                         np.interp(t_arr, self._ts, self._ys)], 1)

    def _vel(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.stack([np.interp(t_arr, self._ts, self._vxs),
                         np.interp(t_arr, self._ts, self._vys)], 1)

    def _heading(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.full(t_arr.shape, self.heading_fixed_deg)


class SpinMotion(TargetMotion):
    """小陀螺：整机绕 z 匀速转，板心绕机器人中心半径 R_armor 旋转、板法向随之转。

    ``n_plates=1``（默认）= 既有单板模型（逐位不变）；``n_plates=4`` = 4 块板按 90° 等分
    （真实小陀螺，LEAGUE_SPIN4_SPEC）：第 k 块板法向 = 径向向外（相差 90°·k），
    同一时刻可能多块可见，``plate_index_at`` 取最正对相机者。
    """

    name = "spin"
    spin = True

    def __init__(self, scn, rng, omega_dps, lateral_speed=0.0, lateral_amp=0.0,
                 n_plates=None):
        super().__init__(scn, rng)
        self.omega_dps = float(omega_dps)
        self.lateral_speed = float(lateral_speed)
        self.lateral_amp = float(lateral_amp)
        n = int(n_plates if n_plates is not None else scn.n_plates())
        if n < 1 or n > 8:
            raise ValueError(f"spin plates must be 1..8, got {n}")
        self.n_plates = n
        if n > 1:
            self.plate_offsets_deg = tuple(360.0 * k / n for k in range(n))

    def _lateral(self, t):
        if self.lateral_speed <= 0.0:
            t_arr = np.atleast_1d(np.asarray(t, float))
            return np.zeros_like(t_arr), np.zeros_like(t_arr)
        return _patrol(t, self.lateral_speed, self.lateral_amp,
                       float(getattr(self.scn, "target_accel_mps2", 2.0)))

    def _xy(self, t):
        disp, _ = self._lateral(t)
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.stack([self.x0 + disp, np.full_like(t_arr, self.y0)], 1)

    def _vel(self, t):
        _, vel = self._lateral(t)
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.stack([vel, np.zeros_like(vel)], 1)

    def _heading(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return self.heading0_deg + self.omega_dps * t_arr

    def _omega(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.full(t_arr.shape, self.omega_dps)


class DualMotion(TargetMotion):
    """双板：两块板法向相差 dual_angle_deg，整机慢速旋转实现“轮换”（板心/法向都动）。"""

    def __init__(self, scn, rng):
        super().__init__(scn, rng)
        self.plate_offsets_deg = (0.0, float(scn.dual_angle_deg))
        self.omega_dps = float(scn.dual_rotation_dps)

    def _xy(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.stack([np.full_like(t_arr, self.x0), np.full_like(t_arr, self.y0)], 1)

    def _vel(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.zeros((t_arr.size, 2))

    def _heading(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return self.heading0_deg + self.omega_dps * t_arr

    def _omega(self, t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        return np.full(t_arr.shape, self.omega_dps)


def make_motion(scn: ScenarioConfig, rng: np.random.Generator) -> TargetMotion:
    """按 motion id 构造目标运动（spec §8 运动库）。"""
    m = scn.motion
    if m == "static":
        return StaticMotion(scn, rng)
    if m == "t05":
        return LateralMotion(scn, rng, 0.5, scn.lane_m)
    if m == "t1":
        return LateralMotion(scn, rng, 1.0, scn.lane_m)
    if m == "t2":
        return LateralMotion(scn, rng, 2.0, scn.lane_m)
    if m == "l03":
        return LongitudinalMotion(scn, rng, 0.3, scn.long_amp_m)
    if m == "random":
        return RandomMotion(scn, rng)
    if m == "spin60":
        return SpinMotion(scn, rng, 60.0)
    if m == "spin100":
        return SpinMotion(scn, rng, 100.0)
    if m == "spin150":
        return SpinMotion(scn, rng, 150.0)
    if m == "spin_t1":
        return SpinMotion(scn, rng, 100.0, lateral_speed=1.0, lateral_amp=scn.lane_m)
    if m == "dual":
        return DualMotion(scn, rng)
    if m == "spin_custom":
        return SpinMotion(scn, rng, float(scn.custom_spin_dps))
    if str(m).startswith("spin4_"):
        try:
            omega = float(str(m).split("_", 1)[1])
        except ValueError:
            raise ValueError(f"bad spin4 motion {m!r}; expect spin4_<dps>, e.g. spin4_540")
        return SpinMotion(scn, rng, omega, n_plates=4)
    raise ValueError(f"unknown motion {m!r}; known: {MOTIONS}")


# ---------------------------------------------------------------------------
# 云台模型（spec §4）
# ---------------------------------------------------------------------------
def _aligned_check(yaw, pitch, aim_yaw, aim_pitch, tol_yaw, tol_pitch, check_pitch=True):
    """到位判据（与 pipeline.aligned_check 一致）：两轴各自 ≤ tol，不是 max 共用阈值。

    pitch 手动档时 pitch 不由我们控制，只判 yaw（否则永远不会 at_target）。
    """
    dy = abs(yaw - aim_yaw)
    dp = abs(pitch - aim_pitch) if check_pitch else 0.0
    return (dy <= tol_yaw and dp <= tol_pitch), max(dy, dp)


class _CurrentFirmwareYaw:
    """“当前固件”yaw 轴结构复现：位置环 PID + 积分限幅/抗饱和 + 速度内环一阶跟随。

    ⚠ 增益（kp/ki/kd/i_max/速度环时间常数）**无实测标定**，仅复现结构（积分饱和 → 手扶松手
    大转 / 静态极限环）；结论里只能当“方向性/机理”证据，不当定量。默认 gimbal_model=ideal。
    """

    def __init__(self, kp=4.0, ki=0.6, kd=0.05, i_max=100.0, out_max=330.0,
                 tau_speed=0.02, max_rate=720.0, deadband=0.015):
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.i_max, self.out_max = float(i_max), float(out_max)
        self.tau_speed = float(tau_speed)
        self.max_rate = float(max_rate)
        self.deadband = float(deadband)
        self.angle = 0.0
        self.rate = 0.0
        self.iout = 0.0
        self.prev_e = 0.0

    def step(self, cmd_deg, dt):
        e = float(cmd_deg) - self.angle
        if abs(e) < self.deadband and abs(self.rate) < 1e-6:
            e = 0.0
        de = (e - self.prev_e) / max(dt, 1e-6)
        self.prev_e = e
        i_new = self.iout + self.ki * e * dt
        i_new = max(-self.i_max, min(self.i_max, i_new))
        u = self.kp * e + i_new + self.kd * de
        if abs(u) > self.out_max:
            u = math.copysign(self.out_max, u)
            # 抗积分饱和：输出饱和且误差同向时冻结积分（对应固件 iout 限幅/回退）
            if e * u > 0.0:
                i_new = self.iout
        self.iout = i_new
        self.rate += (u - self.rate) / self.tau_speed * dt
        self.rate = max(-self.max_rate, min(self.max_rate, self.rate))
        self.angle += self.rate * dt
        return round(self.angle / 0.01) * 0.01


class GimbalModel:
    """双轴云台模型（spec §4）。

    - ``gimbal_model="ideal"``（默认）：``GimbalSim`` 二阶（wn=28 rad/s, ζ=0.9, ≤720°/s,
      8 ms 纯延迟, 死区 0.015°, 编码器 0.01°）。
    - ``gimbal_model="current"``：yaw 用 ``_CurrentFirmwareYaw``（PID+积分饱和，增益未标定）；
      pitch 仍用理想二阶（或操作手手动）。
    - ``pitch_mode="manual"``（当前实车）：pitch 不进闭环，pitch(t) = hold + drift + N(0,σ_op)，
      用 Gauss-Markov 实现：``dp = -p dt/τ + σ√(2dt/τ)·N(0,1)``（τ_drift=8 s → 稳态漂移率
      ≈ σ·√(2/τ)=0.2°/s，与 spec 的 drift≤0.2°/s 一致；τ_op=0.2 s）。
    """

    def __init__(self, scn: ScenarioConfig, rng: np.random.Generator):
        self.scn = scn
        self.params = GimbalParams()
        self.sim = GimbalSim(self.params)
        self.rng = rng
        self.pitch_is_manual = (scn.pitch_mode == "manual")
        if scn.gimbal_model == "ideal":
            self.current_yaw = None
            self.provenance = ("ideal: GimbalSim 默认二阶 wn=28/ζ=0.9/≤720°/s/8ms/"
                               "死区0.015°/编码器0.01°（频响【待核】）")
        elif scn.gimbal_model == "current":
            self.current_yaw = _CurrentFirmwareYaw()
            self.provenance = ("current: yaw PID+积分饱和（结构复现；增益【未标定】，"
                               "仅机理可信）+ ideal pitch")
        else:
            raise ValueError(f"unknown gimbal_model {scn.gimbal_model!r}")
        self.pitch_hold = 0.0
        self.drift = 0.0
        self.jitter = 0.0
        self._drift_rate = 0.0
        self.tau_drift = 5.0          # 漂移速率 OU 相关时间
        self.tau_op = 1.0             # 操作手手抖相关时间（≈1 Hz 带宽；不能当 100 Hz 白噪声）
        self.cmd_yaw = 0.0
        self.cmd_pitch = 0.0
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.yaw_rate_dps = 0.0
        self.pitch_rate_dps = 0.0
        self._prev_pitch_cont = 0.0
        # 速度前馈：真实固件是“位置环 PID + 陀螺速度内环”的级联（GimbalSim 只是等效二阶位置伺服）。
        # 对斜坡指令，纯位置伺服稳态滞后 = 2ζ/wn·rate（默认 0.0643 s）；速度内环等价于给指令加速度前馈
        # cmd + T_ff·dcmd/dt（与 gimbal_sim.GimbalFollower 的 lead_s 前馈同构），否则运动目标永远
        # 无法满足 0.1° 的 at_target。T_ff 取 2ζ/wn，理由：抵消二阶等效滞后。
        # 等效滞后 = 二阶伺服斜坡滞后 2ζ/wn + 纯延迟 latency（GimbalSim 内部 8 ms 移位寄存器）
        self._ff_lead = (2.0 * float(self.params.zeta) / max(1e-6, float(self.params.wn))
                         + float(self.params.latency_s))
        self._cmd_rate_yaw = 0.0
        self._cmd_rate_pitch = 0.0
        self._last_cmd_t = None
        self._last_cmd_yaw = 0.0
        self._last_cmd_pitch = 0.0
        self._ff_enabled = (scn.gimbal_model == "ideal")
        # 手工 pitch 档：pitch 由操作手保持在 hold（初始理想抬角；对齐/闭环不参与）
        if self.pitch_is_manual:
            self.pitch_deg = 0.0

    def set_manual_hold(self, hold_deg: float, hold_sigma_deg: float = 0.0):
        """操作手 “拨到” pitch 保持位：真实抬角 + 目视设定误差（每场景抽样一次）。"""
        self.pitch_hold = float(hold_deg) + (float(self.rng.normal(0.0, hold_sigma_deg))
                                             if hold_sigma_deg else 0.0)
        self.pitch_deg = round(self.pitch_hold / self.params.encoder_res_deg) * self.params.encoder_res_deg
        self._prev_pitch_cont = self.pitch_hold

    def command(self, yaw_deg: float, pitch_deg: float, now: Optional[float] = None):
        """串口下发（调用方已做 0.01° 量化）；estimating 指令角速度用于速度前馈。"""
        y = float(yaw_deg)
        p = float(pitch_deg)
        if now is not None and self._last_cmd_t is not None:
            dtc = max(1e-4, float(now) - self._last_cmd_t)
            ry = (y - self._last_cmd_yaw) / dtc
            rp = (p - self._last_cmd_pitch) / dtc
            # MCU 侧 yaw_tgt_ramp 平滑 + 估计噪声：一阶低通
            a = 0.5
            self._cmd_rate_yaw += a * (ry - self._cmd_rate_yaw)
            self._cmd_rate_pitch += a * (rp - self._cmd_rate_pitch)
        if now is not None:
            self._last_cmd_t = float(now)
        self._last_cmd_yaw, self._last_cmd_pitch = y, p
        self.cmd_yaw, self.cmd_pitch = y, p
        if self._ff_enabled:
            self.sim.command(self.cmd_yaw + self._ff_lead * self._cmd_rate_yaw,
                             self.cmd_pitch + self._ff_lead * self._cmd_rate_pitch)
        else:
            self.sim.command(self.cmd_yaw, self.cmd_pitch)

    def step(self, dt: float, now: float) -> GimbalState:
        ff_y = self._ff_lead * self._cmd_rate_yaw if self._ff_enabled else 0.0
        if self.pitch_is_manual:
            if self.current_yaw is not None:
                self.yaw_deg = self.current_yaw.step(self.cmd_yaw, dt)
                self.yaw_rate_dps = self.current_yaw.rate
            else:
                self.yaw_deg = self.sim.yaw.step(self.cmd_yaw + ff_y, dt)
                self.yaw_rate_dps = self.sim.yaw.rate
            sig = self.scn.manual_sigma_deg
            drs = self.scn.manual_drift_dps
            # 慢漂移：漂移速率 r 为 OU 过程（τ=5 s，RMS 0.5·drs，硬限 ±drs），
            # drift = ∫r dt、幅度软限 ±0.5°（操作手会大致回中）。对应 spec "drift ≤ 0.2°/s"。
            self._drift_rate += (-self._drift_rate * dt / self.tau_drift
                                 + 0.5 * drs * math.sqrt(2.0 * dt / self.tau_drift)
                                 * self.rng.normal())
            self._drift_rate = max(-drs, min(drs, self._drift_rate))
            self.drift += self._drift_rate * dt
            self.drift = max(-0.5, min(0.5, self.drift))
            # 操作手抖动 = Gauss-Markov（τ=1 s，稳态 σ=manual_sigma_deg；手抖带宽 ~1 Hz）
            self.jitter += (-self.jitter * dt / self.tau_op
                            + sig * math.sqrt(2.0 * dt / self.tau_op) * self.rng.normal())
            p_cont = self.pitch_hold + self.drift + self.jitter
            self.pitch_rate_dps = (p_cont - self._prev_pitch_cont) / max(dt, 1e-9)
            self._prev_pitch_cont = p_cont
            self.pitch_deg = round(p_cont / self.params.encoder_res_deg) * self.params.encoder_res_deg
            status = 1
        else:
            if self.current_yaw is not None:
                self.yaw_deg = self.current_yaw.step(self.cmd_yaw, dt)
                self.yaw_rate_dps = self.current_yaw.rate
                self.pitch_deg = self.sim.pitch.step(self.cmd_pitch, dt)
                self.pitch_rate_dps = self.sim.pitch.rate
            else:
                self.yaw_deg, self.pitch_deg, status = self.sim.step(dt, now)
                self.yaw_rate_dps = self.sim.yaw.rate
                self.pitch_rate_dps = self.sim.pitch.rate
            status = 1
        return GimbalState(valid=True, yaw_deg=float(self.yaw_deg),
                           pitch_deg=float(self.pitch_deg), status=status, fault=0,
                           stamp=float(now), t_recv=float(now))


# ---------------------------------------------------------------------------
# 可插拔瞄准控制器（spec §5）
# ---------------------------------------------------------------------------
class AimController(Protocol):
    """仿真只依赖这个接口（为接哨兵同学的代码预留）。

    ``pose`` 只在有新的有效观测时可非 None；``state`` 是云台反馈；``now`` 是 MCU 时钟；
    ``world_hint`` 只允许放**已观测**信息（如检测框），**不得包含任何真值/未来信息**。
    """

    def update(self, pose: Optional[Pose], state: GimbalState, now: float,
               world_hint: Optional[dict] = None) -> AimCommand: ...


class FireControlController:
    """默认实现 = 现有火控链：Tracker → Predictor → Planner → FireGate（全部复用，不重写）。

    时序与 pipeline.py 对齐：
    - 观测注入：每个 MCU tick（100 Hz）只要该 tick 有检测完成就直接 ``Tracker.update``（用全部检测帧）；
    - 火控解算 / 门控：按 ``send_hz``（默认 25 Hz，= 串口下发节拍）执行；中间 tick 复用上一条指令。
      这样云台实际收到的指令序列与实车 25 Hz 串口一致，Predictor 的提前量账本也对齐。
    - ``at_target``：云台**真实角**（反馈）vs 指令角，两轴各自 ≤ tol；pitch 手动档只判 yaw。
    """

    def __init__(self, cfg: dict, ball, scn: ScenarioConfig):
        self.cfg = cfg
        self.scn = scn
        tcfg = cfg.get("tracker", {})
        tiers = tcfg.get("r_tiers")
        self._tracker_kw = dict(
            q=float(tcfg.get("q", 8.0)), r=float(tcfg.get("r", 0.5)),
            max_predict=float(tcfg.get("max_predict", 0.5)),
            gate_chi2=float(tcfg.get("gate_chi2", 9.21)),
            lowq_r_scale=float(tcfg.get("lowq_r_scale", 2.0)),
            # 注意：PyYAML 会把 1e9 解析成字符串 '1e9'，必须 float() 转换
            r_tiers=[(float(a), float(b)) for a, b in tiers] if tiers else None)
        self.tracker = Tracker(**self._tracker_kw)
        pcfg = cfg.get("predictor", {})
        f = cfg["fire"]
        # 提前量口径：tof = 只用飞行时间（物理正确）；full = 现有代码（pre_fire+launch_delay+ToF）
        self.lead_mode = str(getattr(scn, "predictor_lead_mode", "tof"))
        if self.lead_mode == "tof":
            # 同一套 2D 弹道表（v0/k/g 相同），只把“开火时机”延迟从提前量里去掉
            base2 = Ballistics(ball.v0, ball.k, ball.g, 0.0, pre_fire_s=0.0)
            aim_ball = _FastBall(base2)
        else:
            aim_ball = ball
        self.predictor = Predictor(aim_ball, f.get("max_yaw_deg", 90.0),
                                   f.get("min_pitch_deg", -30.0),
                                   f.get("max_pitch_deg", 45.0),
                                   max_iters=int(pcfg.get("max_iters", 5)),
                                   converge_s=float(pcfg.get("converge_s", 5e-4)))
        self.planner = Planner(cfg.get("planner", {}), ball)
        self.gate = FireGate(cfg.get("fire", {}))
        self.check_pitch = (scn.pitch_mode != "manual")
        self.gate_mode = str(getattr(scn, "gate_mode", "hit_window"))
        self.armor_w, self.armor_h = scn.armor_size()
        self.control_hz = float(scn.send_hz)
        self.next_calc = 0.0
        self.t_start = None
        self.track_start = None
        self.settle = 0
        self.first_shot = True
        self._det_since_calc = False
        self._last_pose_t = None
        self._kf_rejects = 0
        self.reacquire_loss_s = float(getattr(scn, "reacquire_loss_s", 0.6))
        self.pose_timeout_s = float(getattr(scn, "pose_timeout_s", 0.15))
        self.reacquires = 0
        self.fault_windows = tuple(tuple(float(x) for x in w)
                                   for w in getattr(scn, "fault_windows", ()) or ())
        self._corr_cache = {}
        self.last_cmd = AimCommand(0.0, 0.0, False, 0)
        self.last_aim = None
        self.last_valid_aim = None      # 丢失时冻结到“最后有效瞄准解”，避免 coast 过冲后永久脱视
        self.last_track = None
        self.last_decision = None
        self.last_aligned = False
        self.last_err = 1e9
        self.last_first_ready = False
        self.last_corr = (0.0, 0.0)
        self.calc_ticks = 0
        self.id_switches = 0

    def reset_tracker(self, now):
        self.tracker = Tracker(**self._tracker_kw)
        self.track_start = now

    def _correction(self, distance, first_shot):
        """Planner.correction 的记忆化（**不改 Planner 逻辑**）。

        DP 偏置只依赖 (距离, first_shot) 与 planner 内部 bias/v0_est；本仿真不喂 on_miss/on_hit
        （无实弹弹着观测），bias 不变，因此按 5 cm 距离桶缓存是**精确等价**的；
        真实 pipeline 每 tick 重算，但那是纯 CPU 开销，不影响指令数值（距离量化误差 <0.005°）。
        """
        key = (round(max(0.5, min(30.0, float(distance))) * 20.0) / 20.0, bool(first_shot))
        out = self._corr_cache.get(key)
        if out is None:
            out = self.planner.correction(float(distance), bool(first_shot))
            self._corr_cache[key] = out
        return out

    def _ingest_pose(self, pose: Pose, now: float):
        if pose is None or not pose.valid:
            # 连续丢失 → 重置 KF（重捕）。真实系统靠 TargetLock/操作手重捕；自动档没有重捕策略时
            # 旧航迹会被马氏门限永久拒绝（predictor._Axis 在 reject 时不增长协方差）。
            if (self.reacquire_loss_s > 0.0 and self._last_pose_t is not None
                    and now - self._last_pose_t >= self.reacquire_loss_s
                    and self.tracker.a.ok):
                self.reset_tracker(now)
                self.reacquires += 1
            return False
        if (self.tracker.target_id != -1 and pose.target_id != -1
                and pose.target_id != self.tracker.target_id):
            # 双板轮换/换板 → 重置航迹（pipeline.py 同款处理），避免旧速度带飞
            self.reset_tracker(now)
            self.id_switches += 1
        ok = self.tracker.update(pose)
        if not ok:
            # 马氏门限连续拒绝（predictor._Axis 在 reject 时不增长协方差 → 会永久拒绝）：
            # 连续 N 次拒绝后用当前量测重建航迹（重捕）。真实工程同样需要这个“KF 重捕”兜底。
            self._kf_rejects += 1
            if self._kf_rejects >= 3:
                self.reset_tracker(now)
                self.tracker.update(pose)
                self.reacquires += 1
                self._kf_rejects = 0
                ok = True
        else:
            self._kf_rejects = 0
        self._last_pose_t = float(now)
        if ok and self.track_start is None:
            self.track_start = now
        self._det_since_calc = True
        return bool(ok)

    def update(self, pose: Optional[Pose], state: GimbalState, now: float,
               world_hint: Optional[dict] = None) -> AimCommand:
        if self.t_start is None:
            self.t_start = float(now)
        self._ingest_pose(pose, now)
        if now + 1e-9 < self.next_calc:
            # 中间 tick 复用上一条指令，但 fire 只在决策 tick 有效一次（避免重复发弹）
            return AimCommand(self.last_cmd.yaw_deg, self.last_cmd.pitch_deg, False,
                              self.last_cmd.flags)
        self.next_calc += 1.0 / max(1.0, self.control_hz)
        if self.next_calc < now:                    # 掉拍时对齐，避免控制节拍漂移
            self.next_calc = now + 1.0 / max(1.0, self.control_hz)
        self.calc_ticks += 1
        stale = (self._last_pose_t is None or
                 (now - self._last_pose_t) > max(1e-3, self.pose_timeout_s))
        tr = self.tracker.predict(now)
        aim = self.predictor.solve(tr)
        if stale:
            aim.valid = False          # 丢锁停止外推（避免 rate×max_predict 过冲出视场）
        corr = self._correction(aim.distance_m or 4.0, self.first_shot)
        self.last_corr = (corr[0], corr[1])
        if aim.valid:
            aim.yaw_deg += corr[0]
            aim.pitch_deg += corr[1]
        hint = world_hint or {}
        sent = hint.get("last_sent")
        if self.gate_mode == "firmware":
            # 现状固件 at_target：编码器 vs **已下发指令**（25 Hz 阶梯）。运动目标下 |state-sent|
            # 随 25 Hz 台阶呈锯齿（rate×0~40 ms），0.1° 容差几乎恒 N —— 复刻“现状不能对动目标开火”。
            ref_yaw, ref_pitch = ((float(sent[0]), float(sent[1])) if sent is not None
                                  else (aim.yaw_deg, aim.pitch_deg))
            aligned, err = _aligned_check(state.yaw_deg, state.pitch_deg,
                                          ref_yaw, ref_pitch,
                                          self.gate.tol_yaw, self.gate.tol,
                                          check_pitch=self.check_pitch)
        else:
            # 参考判据：当前云台真实指向 vs 瞄准解的角误差，落在“命中窗口”内即放行
            d = max(0.8, float(tr.distance_m) if tr.valid else 3.0)
            dy = abs(state.yaw_deg - aim.yaw_deg)
            dp = abs(state.pitch_deg - aim.pitch_deg)
            tol_y = max(self.gate.tol_yaw,
                        math.degrees(math.atan2(0.7 * (self.armor_w / 2.0 + BULLET_RADIUS_M), d)))
            tol_p = max(self.gate.tol,
                        math.degrees(math.atan2(0.7 * (self.armor_h / 2.0 + BULLET_RADIUS_M), d)))
            aligned = bool(dy <= tol_y and (not self.check_pitch or dp <= tol_p))
            err = max(dy, dp if self.check_pitch else 0.0)
        if self._det_since_calc:
            self.settle = self.settle + 1 if aligned else 0
            self._det_since_calc = False
        track_age = 0.0 if self.track_start is None else float(now - self.track_start)
        first_ready = self.planner.first_shot_ready(float(now - self.t_start), aligned,
                                                    self.settle, track_age)
        fresh = bool(state.valid)      # 仿真反馈零延迟（st.t_recv == now）
        mcu_ready = bool(state.ready) and not any(a <= now < b for a, b in self.fault_windows)
        want = bool(aim.valid and tr.valid and (not self.first_shot or first_ready))
        decision = self.gate.update(now, aligned, True, True, mcu_ready, fresh, want)
        if decision.fire:
            self.planner.on_shot()
            self.first_shot = False
        if aim.valid:
            self.last_valid_aim = (float(aim.yaw_deg), float(aim.pitch_deg))
        # 丢失目标时：冻结到最后有效瞄准解（不是继续 coast，也不是回读当前角）——
        # 真实系统丢锁后云台保持/回中；继续按旧速度外推会过冲 (~rate×max_predict) 后永久脱视。
        if aim.valid or self.last_valid_aim is None:
            cmd_yaw, cmd_pitch = (float(aim.yaw_deg) if aim.valid else float(state.yaw_deg),
                                  float(aim.pitch_deg) if aim.valid else float(state.pitch_deg))
        else:
            cmd_yaw, cmd_pitch = self.last_valid_aim
        cmd = AimCommand(cmd_yaw, cmd_pitch, bool(decision.fire), 0)
        self.last_cmd = cmd
        self.last_aim = aim
        self.last_track = tr
        self.last_decision = decision
        self.last_aligned = bool(aligned)
        self.last_err = float(err)
        self.last_first_ready = bool(first_ready)
        return cmd


class FollowController:
    """对照实现（与 ``live_follow.py`` 同参）：``TargetLock`` + ``YawSmoother``，**只控 yaw**、
    pitch 手动、绝不发火。它的“命中”是跟随命中，不是弹丸命中（报告里必须区分）。

    参数取 live_follow 默认：alpha=0.35, beta=0.08, lead=60 ms, max_jump=12°, max_step=4°,
    lock grace=0.45 s。平滑器只在**检测帧到达时**更新（与 live_follow 每帧更新一致）。
    """

    def __init__(self, cfg: dict | None = None, scn: ScenarioConfig | None = None):
        self.smoother = YawSmoother(alpha=0.35, beta=0.08, lead_s=0.060,
                                    max_jump_deg=12.0, max_step_deg=4.0)
        self.locker = TargetLock(grace_s=0.45)
        self.last_cmd = AimCommand(0.0, 0.0, False, 0)
        self._pose_now = None
        self.shots = 0

    def update(self, pose: Optional[Pose], state: GimbalState, now: float,
               world_hint: Optional[dict] = None) -> AimCommand:
        det = (world_hint or {}).get("det")
        if det is not None:
            try:
                self.locker.update([det], now)
            except Exception:       # pragma: no cover - 锁定器接口异常不影响主流程
                pass
        if pose is not None and pose.valid:
            yaw_cmd = self.smoother.update(pose.yaw_deg, now)
            self.last_cmd = AimCommand(float(yaw_cmd), float(pose.pitch_deg), False, 0)
        return self.last_cmd


def make_controller(kind: str, cfg: dict, ball, scn: ScenarioConfig,
                    controller_opts: Optional[dict] = None):
    """控制器工厂（仿真只依赖 AimController 协议）。

    kind:
      - ``fire``：既有火控链 FireControlController（基线 B0）；
      - ``optimized``：``autoaim/aim_optimized.py`` 的 OptimizedController（O1–O5 可消融，
        ``controller_opts={"ablate": [...], "params": {...}}``）；
      - ``follow``：跟随对照（live_follow 同构，只控 yaw、不发火）。
    """
    opts = dict(controller_opts or {})
    if kind == "fire":
        return FireControlController(cfg, ball, scn)
    if kind == "follow":
        return FollowController(cfg, scn)
    if kind in ("optimized", "opt"):
        from .aim_optimized import OptimizedController, OptParams
        prm = opts.get("params")
        if isinstance(prm, dict):
            prm = OptParams(**prm)
        return OptimizedController(cfg, ball, scn, ablate=opts.get("ablate"),
                                   params=prm)
    raise ValueError(f"unknown controller {kind!r}")


# ---------------------------------------------------------------------------
# 弹丸 3D RK4 + 移动/旋转靶板命中判定（spec §6）
# ---------------------------------------------------------------------------
def integrate_projectile(t_fire: float, launch_pos: np.ndarray, yaw_deg: float,
                         pitch_deg: float, v0: float, wind: np.ndarray,
                         k_drag: float, g: float, dt: float = SHOT_RK4_DT,
                         max_flight: float = SHOT_MAX_FLIGHT_S):
    """世界系 3D RK4 弹道（阻力 ∝ |v-v_wind|²，与 ballistics._sim 同一物理）。

    返回 ``(ts, pos, vel)``，``ts[0] == t_fire``，步长 dt（默认 5e-4，spec §6）。
    注：``ballistics_sim._rk4_3d`` 的积分系是“x 朝前固定”，无法处理“飞行期间移动/旋转的板”，
    因此这里按 spec 的物理口径自写世界系积分（参数/阻力/重力与 Ballistics 完全一致）。
    """
    fwd, _, _ = aim_basis(yaw_deg, pitch_deg)
    x, y, z = float(launch_pos[0]), float(launch_pos[1]), float(launch_pos[2])
    vx, vy, vz = v0 * float(fwd[0]), v0 * float(fwd[1]), v0 * float(fwd[2])
    wx, wy, wz = float(wind[0]), float(wind[1]), float(wind[2])
    ts = [float(t_fire)]
    pos = [(x, y, z)]
    vel = [(vx, vy, vz)]
    n_steps = int(max_flight / dt) + 1
    t = float(t_fire)
    for _ in range(n_steps):
        # 加速度 a(v) = -k|v_rel| v_rel - g ẑ
        rx, ry, rz = vx - wx, vy - wy, vz - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax1, ay1, az1 = -k_drag * sp * rx, -k_drag * sp * ry, -g - k_drag * sp * rz
        vx2, vy2, vz2 = vx + 0.5 * dt * ax1, vy + 0.5 * dt * ay1, vz + 0.5 * dt * az1
        rx, ry, rz = vx2 - wx, vy2 - wy, vz2 - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax2, ay2, az2 = -k_drag * sp * rx, -k_drag * sp * ry, -g - k_drag * sp * rz
        vx3, vy3, vz3 = vx + 0.5 * dt * ax2, vy + 0.5 * dt * ay2, vz + 0.5 * dt * az2
        rx, ry, rz = vx3 - wx, vy3 - wy, vz3 - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax3, ay3, az3 = -k_drag * sp * rx, -k_drag * sp * ry, -g - k_drag * sp * rz
        vx4, vy4, vz4 = vx + dt * ax3, vy + dt * ay3, vz + dt * az3
        rx, ry, rz = vx4 - wx, vy4 - wy, vz4 - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax4, ay4, az4 = -k_drag * sp * rx, -k_drag * sp * ry, -g - k_drag * sp * rz
        x += dt * (vx + 2 * vx2 + 2 * vx3 + vx4) / 6
        y += dt * (vy + 2 * vy2 + 2 * vy3 + vy4) / 6
        z += dt * (vz + 2 * vz2 + 2 * vz3 + vz4) / 6
        vx += dt * (ax1 + 2 * ax2 + 2 * ax3 + ax4) / 6
        vy += dt * (ay1 + 2 * ay2 + 2 * ay3 + ay4) / 6
        vz += dt * (az1 + 2 * az2 + 2 * az3 + az4) / 6
        t += dt
        ts.append(t)
        pos.append((x, y, z))
        vel.append((vx, vy, vz))
    return (np.asarray(ts, float), np.asarray(pos, float), np.asarray(vel, float))


def hit_test_move_plate(motion: TargetMotion, plate_index: int, ts: np.ndarray,
                        pos: np.ndarray, vel: np.ndarray, armor_w: float, armor_h: float,
                        bullet_r: float = BULLET_RADIUS_M,
                        any_crossing: bool = False) -> dict:
    """求弹道与“随时间平移+旋转的板平面”的**首次正面相交**，并按两种口径判命中。

    - 板法向 n 指向板正面（朝相机一侧）；正面进入 ⇔ 交点处 ``v·n < 0``。
    - 板面局部坐标 ``(u,v) = ((q-c)·u, (q-c)·v)``，u 水平沿板宽、v 沿板高。
    - ``hit_strict``：|u|≤W/2 且 |v|≤H/2（中心穿板）。
    - ``hit_touch``：到矩形距离 ≤ 21.25 mm（矩形膨胀 = 弹丸圆柱；角点即圆角）。
    - ``any_crossing=False``（默认，保持既有单板结果逐位不变）：返回**第一个**正面穿过的
      平面交点（哪怕交点远离板面）。
    - ``any_crossing=True``（多板/高转速用）：旋转板平面在弹丸飞行期间可能多次扫过弹道，
      先只越过无限平面、远离板面的交点并不算“穿板”；改为遍历全部正面交点，任一
      ``hit_touch`` 即返回（取最早命中的），否则返回离板面矩形最近的交点（用于归因）。
      命中口径本身（正面穿板 + hit_touch 矩形膨胀）不变。
    返回 dict：crossed/hit_*/u_mm/v_mm/tof/speed/t_impact/plate_center/plate_normal。
    """
    arr = motion.plate_arrays(ts, plate_index)
    rel = np.asarray(pos, float) - arr["centers"]
    s = np.einsum("ij,ij->i", rel, arr["normals"])       # 板平面有符号距离（+ = 正面外侧）
    out = {"crossed": False, "hit_touch": False, "hit_strict": False,
           "u_mm": 0.0, "v_mm": 0.0, "tof_s": 0.0, "speed_mps": 0.0,
           "t_impact": 0.0, "plate_center": None, "plate_normal": None}
    idx = np.nonzero((s[:-1] > 0.0) & (s[1:] <= 0.0))[0]
    near = None
    for i in idx:
        denom = float(s[i] - s[i + 1])
        w = float(s[i] / denom) if denom > 1e-12 else 0.0
        w = min(max(w, 0.0), 1.0)
        tc = float(ts[i] + w * (ts[i + 1] - ts[i]))
        q = pos[i] + w * (pos[i + 1] - pos[i])
        vq = vel[i] + w * (vel[i + 1] - vel[i])
        a2 = motion.plate_arrays([tc], plate_index)
        c = a2["centers"][0]
        n = a2["normals"][0]
        if float(vq @ n) >= 0.0:          # 从背面/侧面穿过平面不计（必须正面来）
            continue
        u_axis, v_axis = a2["u"][0], a2["v"][0]
        relq = q - c
        qu = float(relq @ u_axis)
        qv = float(relq @ v_axis)
        strict = abs(qu) <= armor_w / 2.0 + 1e-9 and abs(qv) <= armor_h / 2.0 + 1e-9
        dist = point_to_rect_dist(qu, qv, armor_w / 2.0, armor_h / 2.0)
        rec = {
            "crossed": True, "hit_strict": bool(strict),
            "hit_touch": bool(dist <= bullet_r + 1e-12),
            "u_mm": qu * 1000.0, "v_mm": qv * 1000.0,
            "tof_s": tc - float(ts[0]), "speed_mps": float(np.linalg.norm(vq)),
            "t_impact": tc,
            "plate_center": c.copy(), "plate_normal": n.copy(),
            "plate_u": u_axis.copy(), "plate_v": v_axis.copy(),
            "rect_dist_mm": dist * 1000.0,
        }
        if not any_crossing:
            return rec
        if rec["hit_touch"]:
            return rec
        if near is None or rec["rect_dist_mm"] < near["rect_dist_mm"]:
            near = rec
    return near if near is not None else out


def hit_test_any_plate(motion: TargetMotion, plate_index: int, ts: np.ndarray,
                       pos: np.ndarray, vel: np.ndarray, armor_w: float, armor_h: float,
                       bullet_r: float = BULLET_RADIUS_M) -> dict:
    """多板目标（4 板小陀螺）的弹道-装甲命中判定：对**所有板**做正面穿板检测。

    - 单板（``len(plate_offsets_deg) == 1``）直接等价 ``hit_test_move_plate``（逐位不变）；
    - 多板：任一板 hit_touch 即命中（取最早 impact 的那块）；否则取离板面矩形最近的正面
      交点（用于失败归因 ``crossed_plane_miss``）；都没穿过则返回目标板（``plate_index``）
      的空结果（物理上打不到正面 → ``no_front_crossing``）。结果附加 ``plate_hit_index``。
    """
    n = len(getattr(motion, "plate_offsets_deg", (0.0,)))
    if n <= 1:
        return hit_test_move_plate(motion, plate_index, ts, pos, vel, armor_w, armor_h,
                                   bullet_r)
    best_hit = None
    best_cross = None
    primary = None
    for k in range(n):
        # 多板且高转速：旋转板平面会在弹丸飞行中多次扫过弹道 → 遍历该板全部正面穿板交点
        # （任一 hit_touch 即命中；命中口径不变）。单板仍走原默认路径（逐位不变）。
        h = hit_test_move_plate(motion, k, ts, pos, vel, armor_w, armor_h, bullet_r,
                                any_crossing=True)
        if k == int(plate_index):
            primary = h
        if h["hit_touch"] and (best_hit is None or h["t_impact"] < best_hit["t_impact"]):
            best_hit = dict(h)
            best_hit["plate_hit_index"] = k
        if h["crossed"] and (best_cross is None or
                             h.get("rect_dist_mm", 1e9) < best_cross.get("rect_dist_mm", 1e9)):
            best_cross = dict(h)
            best_cross["plate_hit_index"] = k
    if best_hit is not None:
        return best_hit
    if best_cross is not None:
        return best_cross
    out = dict(primary) if primary is not None else {
        "crossed": False, "hit_touch": False, "hit_strict": False, "u_mm": 0.0, "v_mm": 0.0,
        "tof_s": 0.0, "speed_mps": 0.0, "t_impact": 0.0,
        "plate_center": None, "plate_normal": None}
    out["plate_hit_index"] = int(plate_index)
    return out


# ---------------------------------------------------------------------------
# 指标（Wilson CI / CEP / 百分位）
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.96):
    """二项比例 Wilson 95% 置信区间。"""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(vals, p: float) -> float:
    """线性插值百分位（与 analyze_session 的 CEP 口径一致）。"""
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _r(x, nd=6):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _pct_ratio(a, b):
    return (float(a) / float(b)) if b else 0.0


# ---------------------------------------------------------------------------
# 闭环仿真引擎
# ---------------------------------------------------------------------------
class LeagueSimulator:
    """一个场景的闭环仿真：世界/目标 → 相机几何+检测模型 → PnP → 火控 → 云台 → 发弹/命中。

    **控制器永远看不到真值**：它只拿到 ``Pose``（含噪声/延迟的观测）与 ``GimbalState``；
    真值只用于生成图像几何与最后命中判定。
    """

    def __init__(self, scn: ScenarioConfig, control_cfg: Optional[dict] = None,
                 controller_kind: str = "fire", controller_opts: Optional[dict] = None,
                 trace: Optional[dict] = None):
        self.scn = scn
        self.cfg = control_cfg if control_cfg is not None else load_control_config()
        self.controller_kind = controller_kind
        # 可选的逐帧/逐发观测记录（只读拷贝，不参与任何决策/随机流；None = 完全关闭，
        # 既有结果逐位不变）。供 tools/render_league_frames.py 用真实状态渲染相机帧。
        self.trace = trace
        self._trace_frame = None
        self.controller_opts = dict(controller_opts or {})
        # 内参/外参/装甲（plate 档决定 PnP 的 armor 尺寸，避免距离尺度错）
        self.intr = dict(self.cfg["intrinsics"])
        self.ext_r = np.asarray(self.cfg["extrinsics"]["R"], float).reshape(3, 3)
        self.ext_t = np.asarray(self.cfg["extrinsics"]["t"], float).reshape(3)
        self.armor_w, self.armor_h = scn.armor_size()
        bcfg = self.cfg["ballistics"]
        self.ball = Ballistics(bcfg["v0"], bcfg["k_drag"], bcfg["g"],
                               bcfg["launch_delay_s"], pre_fire_s=bcfg.get("pre_fire_s", 0.0))
        self.fast_ball = _FastBall(self.ball)
        pcfg = self.cfg.get("pnp", {})
        self.pnp = PnPSolver(self.intr, self.cfg["extrinsics"], self.armor_w, self.armor_h,
                             self.cfg["extrinsics"].get("boresight_yaw_deg", 0.0),
                             self.cfg["extrinsics"].get("boresight_pitch_deg", 0.0),
                             rms_soft_px=pcfg.get("rms_soft_px", 1.0),
                             rms_reject_px=pcfg.get("rms_reject_px", 2.0),
                             allow_bbox_fallback=False,
                             min_quad_area=pcfg.get("min_quad_area", 30.0),
                             yaw_sign=pcfg.get("yaw_sign", 1.0))
        self.det_model, self._geom_cls, self.det_provenance = build_detection_model()
        self._deblur_pipe = None          # 图像域去模糊流水线（deblur=True 时才建）
        self._burst_cache = {}            # 多帧 burst 渲染缓存（滑窗复用）
        self.dt = float(scn.dt_mcu)
        self.duration = float(scn.duration_s)
        self.pivot = np.array([0.0, 0.0, float(scn.pivot_height_m)])
        self.launch_pos = self.pivot.copy()
        self.wind = np.array([float(scn.wind_x_mps), float(scn.wind_y_mps), 0.0])
        self.exposure_s = float(scn.exposure_ms) / 1000.0
        self.frame_period = max(1.0 / max(1e-6, float(scn.fps)),
                                self.exposure_s + float(scn.frame_readout_s))
        self.mean = min(255.0, max(0.0, float(scn.mean_per_ms) * float(scn.exposure_ms)))
        # 5 条独立可复现随机流
        children = np.random.SeedSequence(int(scn.seed)).spawn(5)
        self.rng_motion = np.random.default_rng(children[0])
        self.rng_det = np.random.default_rng(children[1])
        self.rng_aux = np.random.default_rng(children[2])
        self.rng_fire = np.random.default_rng(children[3])
        self.rng_manual = np.random.default_rng(children[4])
        # 运行期状态
        self.controller = None
        self.gimbal = None
        self.motion = None
        self.state = None
        self.shots = []
        self.pending_shots = []
        self.pending = []
        self.last_sent = (0.0, 0.0)
        self.n_frames = 0
        self.n_visible_frames = 0
        self.n_in_fov = 0
        self.n_det = 0
        self.n_det_frames = 0      # 有≥1个检测的帧数（单板 == n_det；多板 det_rate 用帧口径）
        self.n_pose = 0
        self.n_pnp_reject = 0
        self.n_quad_reject = 0
        self._latency_ms = []
        self._blur = []
        self._pdet = []
        # 去模糊预处理统计（deblur=True 时填充）
        self._db_n = 0
        self._db_found_blur = 0
        self._db_found_rest = 0
        self._db_rms_blur = []
        self._db_rms_rest = []
        self._db_blur50_pre = []
        self._db_blur50_post = []
        self._db_pdet_pre = []
        self._db_pdet_post = []
        self.ready_time = 0.0
        self.align_ticks = 0
        self._seen_calc_ticks = 0
        self.wall_time_s = 0.0

    # ---- 单帧几何 + 检测采样 ------------------------------------------------
    def _plate_corners(self, plate: PlateState) -> np.ndarray:
        hw, hh = self.armor_w / 2.0, self.armor_h / 2.0
        return np.array([
            plate.center - hw * plate.u - hh * plate.v,
            plate.center + hw * plate.u - hh * plate.v,
            plate.center + hw * plate.u + hh * plate.v,
            plate.center - hw * plate.u + hh * plate.v,
        ], float)

    def _v_perp(self, plate: PlateState, gimbal_yaw: float, gimbal_pitch: float,
                yaw_rate_dps: float, pitch_rate_dps: float) -> float:
        """目标相对云台、垂直于视线的速度大小（决定曝光内运动模糊，spec §3）。"""
        cam = camera_origin(self.pivot, gimbal_yaw, gimbal_pitch, self.ext_t)
        los = plate.center - cam
        d = float(np.linalg.norm(los))
        if d < 1e-6:
            return 0.0
        u = los / d
        fwd, left, up = aim_basis(gimbal_yaw, gimbal_pitch)
        # 云台转动带给“板上一点”的速度：ω_yaw·(ẑ×r) + ω_pitch·(right×r)，right = -left
        w_y = math.radians(yaw_rate_dps)
        w_p = math.radians(pitch_rate_dps)
        z_axis = np.array([0.0, 0.0, 1.0])
        v_rot = w_y * np.cross(z_axis, los) + w_p * np.cross(-left, los)
        v_rel = plate.center_vel - v_rot
        v_perp = v_rel - float(v_rel @ u) * u
        return float(np.linalg.norm(v_perp))

    # ---- 渲染用 trace（只读；trace is None 时零开销、零行为变化）----------------
    @staticmethod
    def _tr_num(x):
        try:
            v = float(x)
        except Exception:
            return None
        return v if math.isfinite(v) else None

    def _trace_frame_start(self, t: float, motion: TargetMotion):
        """相机帧开始：记录真实云台角/目标位姿/控制器瞄准解（仅 trace 开启时）。"""
        if self.trace is None:
            self._trace_frame = None
            return
        try:
            st = motion.state(t)
            pv = self.pivot[:2]
            dots = {}
            for pl in st.plates:
                d = np.array([pv[0] - pl.center[0], pv[1] - pl.center[1]], float)
                nrm = float(np.linalg.norm(d))
                dots[int(pl.index)] = (float(pl.normal[:2] @ (d / nrm))
                                       if nrm > 1e-6 else -2.0)
            primary = motion.plate_index_at(t)
            aim = getattr(self.controller, "last_aim", None)
            aim_d = None
            if aim is not None:
                aim_d = {k: getattr(aim, k, None) for k in (
                    "valid", "yaw_deg", "pitch_deg", "distance_m", "flight_s",
                    "t_lead_s", "t_impact_s", "t_fire_s", "pred_yaw_deg",
                    "pred_pitch_deg", "pred_dist_m", "facing", "plate_index",
                    "motion_model", "converged")}
                aim_d["valid"] = bool(aim_d.get("valid"))
                for k in list(aim_d):
                    if k != "valid" and isinstance(aim_d[k], (int, float, np.floating, np.integer)):
                        aim_d[k] = self._tr_num(aim_d[k])
                if aim_d.get("plate_index") is not None:
                    aim_d["plate_index"] = int(aim_d["plate_index"])
            dec = getattr(self.controller, "last_decision", None)
            rec = {
                "i": len(self.trace["frames"]),
                "t": float(t),
                "yaw_deg": float(self.state.yaw_deg),
                "pitch_deg": float(self.state.pitch_deg),
                "yaw_rate_dps": self._tr_num(getattr(self.gimbal, "yaw_rate_dps", 0.0)),
                "pitch_rate_dps": self._tr_num(getattr(self.gimbal, "pitch_rate_dps", 0.0)),
                "primary": (int(primary) if primary is not None else -1),
                "dots": dots,
                "plates": [{
                    "index": int(pl.index),
                    "center": [float(x) for x in pl.center],
                    "normal": [float(x) for x in pl.normal],
                    "u": [float(x) for x in pl.u],
                    "v": [float(x) for x in pl.v],
                    "omega_dps": float(math.degrees(pl.omega_radps)),
                } for pl in st.plates],
                "robot_xy": [float(x) for x in st.robot_xy],
                "heading_deg": float(st.heading_deg),
                "eval": {},
                "ctrl_aim": aim_d,
                "ctrl_aligned": bool(getattr(self.controller, "last_aligned", False)),
                "ctrl_reason": (str(getattr(dec, "reason", "")) if dec is not None else ""),
            }
            self.trace["frames"].append(rec)
            self._trace_frame = rec
        except Exception:  # pragma: no cover - trace 绝不能影响仿真
            self._trace_frame = None

    def _trace_shot_record(self, sh: dict, hit: dict, yaw_dir: float,
                           pitch_dir: float, v0: float, ts, pos):
        if self.trace is None:
            return
        try:
            hit_s = {}
            for k, v in hit.items():
                if isinstance(v, np.ndarray):
                    hit_s[k] = [float(x) for x in v.tolist()]
                elif isinstance(v, (np.floating,)):
                    hit_s[k] = float(v)
                elif isinstance(v, (np.integer,)):
                    hit_s[k] = int(v)
                elif isinstance(v, (np.bool_,)):
                    hit_s[k] = bool(v)
                else:
                    hit_s[k] = v
            self.trace.setdefault("shots", []).append({
                "shot_id": len(self.shots) + 1,
                "t_decision": float(sh["t_decision"]),
                "t_launch": float(sh["t_launch"]),
                "t_fire": float(sh["t_fire"]),
                "plate_index": int(sh["plate_index"]),
                "yaw_dir_deg": float(yaw_dir), "pitch_dir_deg": float(pitch_dir),
                "v0_mps": float(v0),
                "gimbal_at_fire": [float(self.state.yaw_deg), float(self.state.pitch_deg)],
                "aim": {"yaw_deg": float(sh["aim_yaw"]), "pitch_deg": float(sh["aim_pitch"]),
                        "distance_m": float(sh["aim_distance_m"]),
                        "t_lead_s": float(sh["aim_t_lead_s"]),
                        "lead_yaw_deg": float(sh["aim_lead_yaw"]),
                        "iterations": int(sh["aim_iterations"])},
                "cmd": {"yaw_deg": float(sh["cmd_yaw"]), "pitch_deg": float(sh["cmd_pitch"])},
                "hit": hit_s,
                "traj_t": [float(x) for x in ts],
                "traj_pos": [[float(a), float(b), float(c)] for a, b, c in pos],
            })
        except Exception:  # pragma: no cover - trace 绝不能影响仿真
            pass

    def _in_fov(self, corners_px: np.ndarray) -> bool:
        """视场几何（640×640，半视场 ±13.8°）：**整板**四角都要在画面内（留 4 px 边距，
        与 live_follow --edge-margin 同口径）。p_det 的语义是“目标在视场内”，
        视场外不抽样（否则会把端到端掉检重复压进 p_det，见标定报告 §7.1）。"""
        w = float(self.intr.get("width", 640))
        h = float(self.intr.get("height", 640))
        m = 4.0
        c = np.asarray(corners_px, float)
        return bool(np.all(c[:, 0] >= m) and np.all(c[:, 0] <= w - m)
                    and np.all(c[:, 1] >= m) and np.all(c[:, 1] <= h - m))

    # ---- 图像域去模糊预处理（运动模糊 → 卷积复原 → 图像域检出） ---------
    def _deblur_pipeline_obj(self):
        """惰性构造 :class:`autoaim.deblur.DeburPipeline`（按场景配置）。"""
        if self._deblur_pipe is None:
            from . import deblur as DB
            self._deblur_pipe = DB.DeburPipeline(DB.DeburConfig(
                mode=str(getattr(self.scn, "deblur_mode", "rl")),
                nsr=float(getattr(self.scn, "deblur_nsr", 0.02)),
                noise_sigma=float(getattr(self.scn, "deblur_noise_sigma", 2.0)),
                reg=str(getattr(self.scn, "deblur_reg", "sim")),
                exposure=str(getattr(self.scn, "deblur_exposure", "uniform")),
                code=str(getattr(self.scn, "deblur_code", "c21")),
                prior=str(getattr(self.scn, "deblur_prior", "none")),
            ))
        return self._deblur_pipe

    def _plate_quad_at(self, plate: PlateState, gimbal, tau: float) -> np.ndarray:
        """板在 t+tau 时刻的四角像素投影（板心平移 + 绕 z 自转 + 云台同步转动）。"""
        c = np.asarray(plate.center, float) + np.asarray(plate.center_vel, float) * float(tau)
        ang = float(plate.omega_radps) * float(tau)
        ca, sa = math.cos(ang), math.sin(ang)
        u = np.array([ca * plate.u[0] - sa * plate.u[1],
                      sa * plate.u[0] + ca * plate.u[1], float(plate.u[2])])
        v = np.array([ca * plate.v[0] - sa * plate.v[1],
                      sa * plate.v[0] + ca * plate.v[1], float(plate.v[2])])
        hw, hh = self.armor_w / 2.0, self.armor_h / 2.0
        corners3d = np.array([c - hw * u - hh * v, c + hw * u - hh * v,
                              c + hw * u + hh * v, c - hw * u + hh * v], float)
        yaw = self.state.yaw_deg + float(getattr(gimbal, "yaw_rate_dps", 0.0)) * float(tau)
        pitch = self.state.pitch_deg + float(getattr(gimbal, "pitch_rate_dps", 0.0)) * float(tau)
        return project_world_points(corners3d, self.pivot, yaw, pitch,
                                    self.intr, self.ext_r, self.ext_t)

    def _deblur_quads(self, plate: PlateState, gimbal, steps: int) -> list:
        exp = float(self.exposure_s)
        return [self._plate_quad_at(plate, gimbal, exp * k / float(steps))
                for k in range(int(steps) + 1)]

    def _geom_with_blur(self, geom, blur_px: float):
        """构造一个"模糊长度恰为 blur_px"的几何（用于复用标定检测模型）。"""
        g = copy.copy(geom)
        T = max(1e-6, float(geom.exposure_s))
        d = max(0.2, float(geom.distance_m))
        rot = (float(geom.plate_w_px) / max(float(geom.fx), 1e-9) * d / 2.0) \
            * abs(float(geom.omega_radps)) * T
        v = (float(blur_px) * d / max(float(geom.fx), 1e-9) - rot) / T
        g.v_perp_mps = max(0.0, float(v))
        g.omega_radps = 0.0
        return g

    # ---- 多帧（burst）渲染与缓存 ------------------------------------------
    def _burst_frame(self, plate: PlateState, gimbal, t: float, frame_id: int,
                     steps: int) -> dict:
        """渲染 burst 中的一帧（并做一次图像域检出）；按 frame_id 缓存以便滑窗复用。

        过去帧的板位姿用**当前板状态线性外推**（板心平移 + 绕 z 自转 + 云台同步），
        近似误差在 ~100 ms 内可忽略。
        """
        from . import deblur as DB
        key = (int(plate.index), int(frame_id))
        ent = self._burst_cache.get(key)
        if ent is not None:
            return ent
        period = float(self.frame_period) if self.frame_period > 1e-6 else 0.02
        dt = (float(frame_id) * period) - float(t)          # 相对当前帧的时间偏移（负）
        exp_s = float(self.exposure_s)
        sub = np.linspace(0.0, 1.0, int(steps) + 1)
        quads = [self._plate_quad_at(plate, gimbal, dt + s * exp_s) for s in sub]
        truth = self._plate_quad_at(plate, gimbal, dt + exp_s * 0.5)
        cfg = self._deblur_pipeline_obj().cfg
        seed = (int(abs(round(float(t) * 1000.0))) * 7919
                + int(plate.index) * 104729 + int(frame_id) * 31) % (2 ** 32)
        rend = DB.render_motion_blur([np.asarray(q, float) for q in quads],
                                     np.asarray(truth, float),
                                     margin=cfg.margin_px, noise_sigma=cfg.noise_sigma,
                                     idx=int(plate.index),
                                     rng=np.random.default_rng(seed))
        det = DB.detect_plate_quad(rend["blur"], cfg.min_area)
        ent = {"img": rend["blur"], "det": det, "crop": rend["crop"],
               "truth": np.asarray(truth, float),
               "quads": np.asarray(quads, np.float32)}
        if len(self._burst_cache) > 256:
            self._burst_cache.pop(next(iter(self._burst_cache)))
        self._burst_cache[key] = ent
        return ent

    def _deblur_burst_detect(self, t: float, plate: PlateState, gimbal, geom) -> dict:
        """多帧配准 + 融合复原（burst）。

        流程：取最近 K 帧 → 各自渲染运动模糊帧 → 图像域检出 → 配准（角点相似变换
        或帧间光流）→ 对齐平均 → 反卷积 → 在融合图上检出。
        """
        from . import deblur as DB
        mode = str(getattr(self.scn, "deblur_mode", "multi"))
        flow = bool(getattr(self.scn, "deblur_flow", False))
        K = int(max(2, min(8, int(getattr(self.scn, "deblur_burst", 5)))))
        steps = int(max(2, min(9, int(getattr(self.scn, "deblur_sub_steps", 5)))))
        period = float(self.frame_period) if self.frame_period > 1e-6 else 0.02
        fid = int(round(float(t) / period))
        burst = []
        for k in range(K):
            ent = self._burst_frame(plate, gimbal, t, fid - (K - 1 - k), steps)
            burst.append(ent)
        truth = burst[-1]["truth"]
        burst_quads = np.asarray([b["quads"] for b in burst], np.float32)
        burst_truth = np.asarray([b["truth"] for b in burst], np.float32)
        pipe = self._deblur_pipeline_obj()
        res = pipe.process_burst(burst, truth, idx=int(plate.index),
                                  mode=mode, flow=flow,
                                  exposure_ratio=float(self.exposure_s) / max(period, 1e-9),
                                  max_scale_dev=float(getattr(self.scn, "deblur_max_scale", 0.04)),
                                  max_resid_px=float(getattr(self.scn, "deblur_max_resid", 1.2)))
        if not res.get("ok"):
            return {"geom_eff": geom, "p_det_eff": None,
                    "summary": {"on": True, "error": str(res.get("reason", "burst_failed"))}}
        blur_pre = float(res.get("blur50_mean") or 0.0)
        blur_post = res.get("blur50_fused")
        blur_post = float(blur_pre if blur_post is None else blur_post)
        out_pre = self.det_model.predict(self._geom_with_blur(geom, blur_pre), None)
        found = bool(res.get("found_fused"))
        geom_eff = self._geom_with_blur(geom, blur_post) if found else geom
        out_post = self.det_model.predict(geom_eff, None)
        # 统计（与单帧路径同口径）
        self._db_n += 1
        self._db_found_blur += int(bool(res.get("found_mean")))
        self._db_found_rest += int(found)
        if res.get("rms_mean_px") is not None:
            self._db_rms_blur.append(float(res["rms_mean_px"]))
        if res.get("rms_fused_px") is not None:
            self._db_rms_rest.append(float(res["rms_fused_px"]))
        self._db_blur50_pre.append(blur_pre)
        self._db_blur50_post.append(blur_post)
        self._db_pdet_pre.append(float(out_pre.p_det))
        self._db_pdet_post.append(float(out_post.p_det))
        # st / st_multi 模式：主输出是"曝光内 dense flow + 时空反卷积"的结果
        rms_r = res.get("rms_fused_px")
        b50_r = blur_post
        sharp_r = res.get("sharp_fused", 0.0)
        if mode in ("st", "st_multi") and res.get("rms_st_px") is not None:
            rms_r = res.get("rms_st_px")
            b50_r = res.get("blur50_st") or blur_post
            sharp_r = res.get("sharp_st", 0.0)
        summary = {
            "on": True,
            "mode": str(res.get("mode", mode)),
            "burst": int(res.get("burst", K)),
            "quads": burst[-1].get("quads"),
            "truth": burst[-1].get("truth"),
            "found_blur": bool(res.get("found_mean")),
            "found_restore": found,
            "rms_blur_px": res.get("rms_mean_px"),
            "rms_restore_px": rms_r,
            "rms_joint_px": res.get("rms_joint_px"),
            "rms_st_px": res.get("rms_st_px"),
            "blur50_st": res.get("blur50_st"),
            "sharp_st": res.get("sharp_st"),
            "flow_mean_len": res.get("flow_mean_len"),
            "flow_max_len": res.get("flow_max_len"),
            "blur50_blur": blur_pre,
            "blur50_restore": b50_r,
            "sharp_blur": float(res.get("sharp_mean", 0.0)),
            "sharp_restore": float(sharp_r),
            "p_det_blur": round(float(out_pre.p_det), 4),
            "p_det_restore": round(float(out_post.p_det), 4),
            "regs": res.get("regs"),
            "burst_kept": int(res.get("burst_kept", 0)),
            "burst_quads": burst_quads,
            "burst_truth": burst_truth,
            "psf_params": res.get("psf_params"),
            "crop": res.get("crop"),
            "det_blur": None,
            "det_restore": res.get("det_fused"),
        }
        return {"geom_eff": geom_eff, "p_det_eff": float(out_post.p_det), "summary": summary}

    def _deblur_detect(self, t: float, plate: PlateState, gimbal, geom) -> dict:
        """图像域去模糊 + 双路检出（模糊图 / 复原图）。

        返回 ``{"geom_eff": geom, "p_det_eff": float, "summary": {...}}``：
        ``geom_eff`` 是"复原后残余模糊"对应的几何（供标定检测模型重新求值），
        ``summary`` 里是给界面看的实测指标（模糊长度、残余模糊、角点 RMS、检出率）。
        """
        steps = int(max(2, min(9, int(getattr(self.scn, "deblur_sub_steps", 5)))))
        # 模糊太小（<2 px）时复原没有意义，直接走原路径（省算力）
        try:
            blur_analytic = float(self.det_model.blur_px(geom))
        except Exception:
            blur_analytic = 1e9
        if blur_analytic < 2.0:
            return {"geom_eff": geom, "p_det_eff": None,
                    "summary": {"on": True, "skipped": "blur_too_small",
                                "blur_analytic_px": round(blur_analytic, 3)}}
        mode = str(getattr(self.scn, "deblur_mode", "rl"))
        if mode in ("multi", "multi_wiener", "joint", "mean", "st", "st_multi"):
            return self._deblur_burst_detect(t, plate, gimbal, geom)
        quads = self._deblur_quads(plate, gimbal, steps)
        truth = self._plate_quad_at(plate, gimbal, float(self.exposure_s) * 0.5)
        pipe = self._deblur_pipeline_obj()
        seed = int(abs(round(t * 1000.0))) * 7919 + int(plate.index) * 104729
        rng = np.random.default_rng(seed % (2 ** 32))
        res = pipe.process(quads, truth, idx=int(plate.index), rng=rng)
        if not res.get("ok"):
            return {"geom_eff": geom, "p_det_eff": None,
                    "summary": {"on": True, "error": str(res.get("reason", "process_failed"))}}

        # 标定模型在"模糊前 / 复原后残余模糊"两种情况下的检出率
        blur_pre = float(res.get("blur50_blur") or 0.0)
        blur_post = res.get("blur50_restore")
        blur_post = float(blur_pre if blur_post is None else blur_post)
        out_pre = self.det_model.predict(self._geom_with_blur(geom, blur_pre), None)
        found = bool(res.get("found_restore"))
        geom_eff = self._geom_with_blur(geom, blur_post) if found else geom
        out_post = self.det_model.predict(geom_eff, None)

        self._db_n += 1
        self._db_found_blur += int(bool(res.get("found_blur")))
        self._db_found_rest += int(found)
        if res.get("rms_blur_px") is not None:
            self._db_rms_blur.append(float(res["rms_blur_px"]))
        if res.get("rms_restore_px") is not None:
            self._db_rms_rest.append(float(res["rms_restore_px"]))
        self._db_blur50_pre.append(blur_pre)
        self._db_blur50_post.append(blur_post)
        self._db_pdet_pre.append(float(out_pre.p_det))
        self._db_pdet_post.append(float(out_post.p_det))

        summary = {
            "on": True,
            "mode": str(res.get("mode", "")),
            "exposure": res.get("exposure"),
            "code": res.get("code"),
            "duty": res.get("duty"),
            "prior": res.get("prior"),
            "blur_len_px": float(res.get("blur_len_px", 0.0)),
            "psf_deg": float(res.get("psf_deg", 0.0)),
            "found_blur": bool(res.get("found_blur")),
            "found_restore": found,
            "rms_blur_px": res.get("rms_blur_px"),
            "rms_restore_px": res.get("rms_restore_px"),
            "blur50_blur": blur_pre,
            "blur50_restore": blur_post,
            "sharp_blur": float(res.get("sharp_blur", 0.0)),
            "sharp_restore": float(res.get("sharp_restore", 0.0)),
            "p_det_blur": round(float(out_pre.p_det), 4),
            "p_det_restore": round(float(out_post.p_det), 4),
            "sigma_blur": round(float(getattr(out_pre, "corner_sigma_px", 0.0)), 3),
            "sigma_restore": round(float(getattr(out_post, "corner_sigma_px", 0.0)), 3),
            "crop": res.get("crop"),
            "det_blur": res.get("det_blur"),
            "det_restore": res.get("det_restore"),
            "quads": np.asarray(quads, np.float32),
            "truth": np.asarray(truth, np.float32),
        }
        return {"geom_eff": geom_eff, "p_det_eff": float(out_post.p_det), "summary": summary}

    def _detect_plate(self, t: float, plate: PlateState, gimbal: GimbalModel):
        """单块板的投影→视场→检测采样。

        返回 ``(in_fov, item)``：``in_fov=False`` 表示整板不在视场（不抽样 p_det）；
        ``item`` 是待入队的 pending 记录（None = 在视场但检测模型判未检出）。
        逐位口径与单板原实现完全一致（同随机流调用顺序、同几何量）。
        """
        corners_px = project_world_points(self._plate_corners(plate), self.pivot,
                                          self.state.yaw_deg, self.state.pitch_deg,
                                          self.intr, self.ext_r, self.ext_t)
        fr = self._trace_frame if self.trace is not None else None
        ev = None
        if fr is not None:
            ev = {"index": int(plate.index),
                  "corners_px": [[float(a), float(b)] for a, b in corners_px]}
            fr["eval"][str(int(plate.index))] = ev
        if not self._in_fov(corners_px):
            if ev is not None:
                ev["in_fov"] = False
            return False, None          # 目标不在视场：无检测（视场外不抽样 p_det）
        if ev is not None:
            ev["in_fov"] = True
        cam = camera_origin(self.pivot, self.state.yaw_deg, self.state.pitch_deg, self.ext_t)
        dist = float(np.linalg.norm(plate.center - cam))
        p = corners_px
        w_px = 0.5 * (float(np.linalg.norm(p[1] - p[0])) + float(np.linalg.norm(p[2] - p[3])))
        h_px = 0.5 * (float(np.linalg.norm(p[3] - p[0])) + float(np.linalg.norm(p[2] - p[1])))
        if self.scn.v_perp_mode == "absolute":
            # 标定口径：blur 由目标**绝对**视向角速度驱动（yaw_raw 差分），与标定报告 §1.3 一致
            v_perp = abs(float(plate.omega_radps)) * max(dist, 0.2)
        else:
            v_perp = self._v_perp(plate, self.state.yaw_deg, self.state.pitch_deg,
                                  gimbal.yaw_rate_dps, gimbal.pitch_rate_dps)
        geom = self._geom_cls(
            corners_px=np.asarray(corners_px, np.float32), distance_m=dist,
            plate_w_px=w_px, plate_h_px=h_px, v_perp_mps=v_perp,
            omega_radps=float(plate.omega_radps), mean=float(self.mean),
            exposure_s=self.exposure_s, fx=float(self.intr["fx"]),
            yaw_rate_dps=float(gimbal.yaw_rate_dps))
        # 日志用（辅助 rng，不污染检测主随机流）：p_det / blur
        out = self.det_model.predict(geom, self.rng_aux)
        self._blur.append(float(getattr(out, "blur_px", 0.0)))
        self._pdet.append(float(getattr(out, "p_det", 0.0)))
        if ev is not None:
            ev["p_det"] = float(getattr(out, "p_det", 0.0))
            ev["blur_px"] = float(getattr(out, "blur_px", 0.0))
        if getattr(self.scn, "deblur", False):
            # ---- 图像域：运动模糊 → 卷积复原 → 用"残余模糊"重估检出/角点噪声 ----
            db = self._deblur_detect(t, plate, gimbal, geom)
            summary = db.get("summary") or {}
            geom_eff = db.get("geom_eff", geom)
            # 与基线路径完全相同的随机流调用顺序（唯一差别 = 模糊长度）
            ok, noisy = self.det_model.sample_detected(geom_eff, self.rng_det)
            jitter = abs(float(self.rng_det.normal(0.0, float(getattr(self.det_model.p, "jitter_s", 0.008)))))
            p_det_eff = db.get("p_det_eff")
            out_conf = float(p_det_eff) if p_det_eff is not None else float(getattr(out, "p_det", 1.0))
            if ev is not None:
                ev["deblur"] = summary
                ev["p_det"] = out_conf
                ev["detected"] = bool(ok)
        elif self.scn.detect_noise:
            ok, noisy = self.det_model.sample_detected(geom, self.rng_det)
            jitter = abs(float(self.rng_det.normal(0.0, float(getattr(self.det_model.p, "jitter_s", 0.008)))))
            out_conf = float(getattr(out, "p_det", 1.0))
        else:
            ok, noisy = True, np.asarray(corners_px, np.float32)
            jitter = 0.0
            out_conf = float(getattr(out, "p_det", 1.0))
        if ev is not None and "detected" not in ev:
            ev["detected"] = bool(ok)
        if not ok:
            return True, None
        self.n_det += 1
        bbox = (float(p[:, 0].min()), float(p[:, 1].min()),
                float(p[:, 0].max() - p[:, 0].min()), float(p[:, 1].max() - p[:, 1].min()))
        det = Detection(bbox=bbox, conf=out_conf, cls=0,
                        corners=np.asarray(noisy, np.float32), stamp=float(t),
                        t_proc=0.0, target_id=int(plate.index))
        t_proc = float(t) + self.exposure_s + float(self.scn.latency_ms) / 1000.0 + jitter
        det.t_proc = t_proc
        if ev is not None:
            ev["det_corners_px"] = [[float(a), float(b)] for a, b in np.asarray(noisy, float)]
            ev["bbox"] = [float(x) for x in bbox]
        item = {"t_exp": float(t), "t_proc": t_proc, "det": det,
                "gimbal_yaw": float(self.state.yaw_deg),
                "gimbal_pitch": float(self.state.pitch_deg),
                "plate_idx": int(plate.index), "blur_px": float(getattr(out, "blur_px", 0.0)),
                "p_det": float(out_conf)}
        return True, item

    def _sample_frame(self, t: float, motion: TargetMotion, gimbal: GimbalModel):
        if len(getattr(motion, "plate_offsets_deg", (0.0,))) > 1:
            return self._sample_frame_multi(t, motion, gimbal)
        self._trace_frame_start(t, motion)
        self.n_frames += 1
        idx = motion.plate_index_at(t)
        if idx is None:
            return                      # 板转背/遮挡：本帧无检测（但仍是相机帧）
        self.n_visible_frames += 1
        plate = motion.state(t).plates[idx]
        in_fov, item = self._detect_plate(t, plate, gimbal)
        if not in_fov:
            return                      # 目标不在视场：无检测（视场外不抽样 p_det）
        self.n_in_fov += 1
        if item is None:
            return
        self.n_det_frames += 1
        self.pending.append(item)

    def _sample_frame_multi(self, t: float, motion: TargetMotion, gimbal: GimbalModel):
        """多板（4 板小陀螺）一帧：对所有“正面可见（dot>0.2）且整板在 FOV 内”的板采样。

        - 每块可见板独立走同一检测模型/同一随机流（按板号顺序，确定性）；
        - 主目标 ``is_primary`` = 最正对相机者（``plate_index_at`` 口径，LEAGUE_SPIN4_SPEC §2）；
        - ``n_in_fov`` / ``n_det_frames`` 为帧口径（该帧至少一块板在视场 / 至少一块被检出），
          ``n_det`` 为检测次数（一帧最多可检出 2 块），故 ``det_rate_inview`` 仍归一化到 ≤1。
        """
        self._trace_frame_start(t, motion)
        self.n_frames += 1
        st = motion.state(t)
        pv = self.pivot[:2]
        vis = []
        for pl in st.plates:
            d = np.array([pv[0] - pl.center[0], pv[1] - pl.center[1]], float)
            nrm = float(np.linalg.norm(d))
            if nrm < 1e-6:
                continue
            dot = float(pl.normal[:2] @ (d / nrm))
            if dot > 0.2:
                vis.append((dot, pl.index))
        if not vis:
            return
        self.n_visible_frames += 1
        idx_primary = max(vis, key=lambda x: (x[0], -x[1]))[1]
        any_fov = False
        any_det = False
        for _dot, k in sorted(vis, key=lambda x: x[1]):
            in_fov, item = self._detect_plate(t, st.plates[k], gimbal)
            if in_fov:
                any_fov = True
            if item is not None:
                any_det = True
                item["is_primary"] = bool(k == idx_primary)
                self.pending.append(item)
        if any_fov:
            self.n_in_fov += 1
        if any_det:
            self.n_det_frames += 1

    def _build_pose(self, item: dict):
        # 复刻 pipeline.py：PnP 用的云台角 = “处理时刻”最新 MCU 状态（不是曝光时刻）
        if self.scn.pnp_gimbal == "exp":
            gy, gp = item["gimbal_yaw"], item["gimbal_pitch"]
        else:
            gy, gp = float(self.state.yaw_deg), float(self.state.pitch_deg)
        pose = self.pnp.solve(item["det"], gy, gp, item["t_exp"], item["t_proc"])
        self._latency_ms.append((item["t_proc"] - item["t_exp"]) * 1000.0)
        if pose.valid:
            self.n_pose += 1
        elif pose.quality == "rejected_quad":
            self.n_quad_reject += 1
        else:
            self.n_pnp_reject += 1
        return pose

    # ---- 弹道/命中 + 失败归因 ----------------------------------------------
    def _replay_hit(self, motion, plate_index, t_fire, yaw_deg, pitch_deg, v0,
                    max_flight=None):
        mf = float(max_flight) if max_flight else 0.7
        ts, pos, vel = integrate_projectile(t_fire, self.launch_pos, yaw_deg, pitch_deg,
                                            v0, self.wind, self.ball.k, self.ball.g,
                                            dt=1e-3, max_flight=mf)
        # 单板时 hit_test_any_plate 直接透传 hit_test_move_plate（逐位等价）；多板查所有板
        return hit_test_any_plate(motion, plate_index, ts, pos, vel,
                                  self.armor_w, self.armor_h)

    def _solve_ideal_dir(self, motion, plate_index, t_fire, max_flight=0.7):
        """**后验归因专用**：用真值未来板位姿解“能命中的理想发射方向”。

        只在失败归因时调用（绝不给控制器）；先 2D 弹道表固定点，再用真值弹道数值修正。
        多板：瞄准 t_hit 时刻最正对发射点的板（任一板命中都算）。
        """
        n_pl = len(getattr(motion, "plate_offsets_deg", (0.0,)))
        k_aim = int(plate_index)
        t_hit = t_fire + 0.3
        yaw = pitch = 0.0
        for _ in range(4):
            if n_pl > 1:
                best_dot, c_best = -2.0, None
                for k in range(n_pl):
                    a = motion.plate_arrays([t_hit], k)
                    ck = a["centers"][0]
                    nk = a["normals"][0]
                    to_sh = self.launch_pos - ck
                    ln = float(np.linalg.norm(to_sh))
                    dot = float(nk @ to_sh) / max(1e-6, ln)
                    if dot > best_dot:
                        best_dot, c_best, k_aim = dot, ck, k
                c = c_best
            else:
                c = motion.plate_arrays([t_hit], plate_index)["centers"][0]
            rel = c - self.launch_pos
            dh = math.hypot(rel[0], rel[1])
            d3 = max(float(np.linalg.norm(rel)), 0.2)
            yaw = math.degrees(math.atan2(-rel[0], rel[1]))
            elev = math.degrees(math.atan2(rel[2], dh))
            traj = self.fast_ball.solve(d3)
            pitch = elev + traj.pitch_deg
            t_hit = t_fire + traj.flight_s

        def impact(yaw_, pitch_):
            h = self._replay_hit(motion, k_aim, t_fire, yaw_, pitch_, self.ball.v0,
                                 max_flight=max_flight)
            if not h["crossed"]:
                return None
            return np.array([h["u_mm"], h["v_mm"]], float)

        base = impact(yaw, pitch)
        for _ in range(2):
            if base is None or math.hypot(base[0], base[1]) < 1.0:
                break
            J = np.zeros((2, 2))
            for j, (dy, dp) in enumerate(((0.05, 0.0), (0.0, 0.05))):
                h2 = impact(yaw + dy, pitch + dp)
                if h2 is None:
                    return yaw, pitch
                J[:, j] = (h2 - base) / 0.05
            try:
                delta = np.linalg.solve(J, -base)
            except np.linalg.LinAlgError:
                break
            delta = np.clip(delta, -1.0, 1.0)
            yaw += float(delta[0])
            pitch += float(delta[1])
            base = impact(yaw, pitch)
        return yaw, pitch

    def _classify_failure(self, motion, shot_rec, yaw_actual, pitch_actual,
                          dyaw, dpitch, v0):
        """失败原因归因：单因素“拆除”后能否命中（优先级 quantize > latency > aim_err > motion/spin）。

        每个因素独立回放（互不叠加），同时报告“单因素修复数”的边际统计（报告用它排序瓶颈）。
        """
        idx = shot_rec["plate_index"]
        t_fire = shot_rec["t_fire"]
        t_launch = shot_rec["t_launch"]
        cmd_yaw, cmd_pitch = shot_rec["_cmd_at_fire"]
        try:
            flight_est = float(self.fast_ball.solve(
                max(0.5, shot_rec["aim"]["distance_m"])).flight_s)
        except Exception:       # pragma: no cover
            flight_est = 0.45
        mf = min(SHOT_MAX_FLIGHT_S, 0.10 + 1.8 * flight_est)
        fixes = {}
        fixes["quantize"] = bool(self._replay_hit(motion, idx, t_launch,
                                                  yaw_actual + dyaw, pitch_actual + dpitch,
                                                  v0, max_flight=mf)["hit_touch"])
        fixes["latency"] = bool(self._replay_hit(motion, idx, t_fire,
                                                 cmd_yaw + dyaw, cmd_pitch + dpitch,
                                                 v0, max_flight=mf)["hit_touch"])
        fixes["aim_err"] = bool(self._replay_hit(motion, idx, t_fire,
                                                 yaw_actual, pitch_actual, v0,
                                                 max_flight=mf)["hit_touch"])
        iy, ip = self._solve_ideal_dir(motion, idx, t_fire, max_flight=mf)
        fixes["motion_or_spin"] = bool(self._replay_hit(motion, idx, t_fire, iy, ip,
                                                        v0, max_flight=mf)["hit_touch"])
        reason = None
        for key in ("quantize", "latency", "aim_err"):
            if fixes[key]:
                reason = key
                break
        if reason is None and fixes["motion_or_spin"]:
            reason = "spin" if motion.spin else "motion"
        if reason is None:
            reason = "aim_err"
        return reason, fixes

    # ---- 发弹 ---------------------------------------------------------------
    def _schedule_shot(self, cmd: AimCommand, now: float, motion: TargetMotion):
        if len(self.shots) + len(self.pending_shots) >= int(self.scn.max_shots):
            return
        ctrl = self.controller
        if ctrl is None or getattr(ctrl, "last_decision", None) is None:
            return
        n_pl = len(getattr(motion, "plate_offsets_deg", (0.0,)))
        cmd_pi = int(getattr(cmd, "plate_index", -1))
        if n_pl > 1 and 0 <= cmd_pi < n_pl:
            # 多板：采用控制器按 impact 时刻选定的板（可为当前未正对/未可见的另一块）
            idx = cmd_pi
        else:
            idx = motion.plate_index_at(now)
            if idx is None:
                idx = 0
        delay = max(0.0, self.ball.delay + float(self.rng_fire.normal(0.0, self.scn.delay_sigma_s)))
        t_launch = float(now) + self.ball.pre_fire_s + delay
        q = float(self.scn.fire_quantize_s)
        t_fire = (math.ceil(t_launch / q - 1e-9) * q) if q > 1e-9 else t_launch
        aim = getattr(ctrl, "last_aim", None)
        tr = getattr(ctrl, "last_track", None)
        dec = ctrl.last_decision
        self.pending_shots.append({
            "t_decision": float(now), "t_launch": t_launch, "t_fire": float(t_fire),
            "plate_index": int(idx),
            "decision_reason": str(getattr(dec, "reason", "")),
            "heat": float(getattr(dec, "heat", 0.0)),
            "cmd_yaw": float(cmd.yaw_deg), "cmd_pitch": float(cmd.pitch_deg),
            "aim_yaw": _r(getattr(aim, "yaw_deg", 0.0), 4),
            "aim_pitch": _r(getattr(aim, "pitch_deg", 0.0), 4),
            "aim_distance_m": _r(getattr(aim, "distance_m", 0.0), 4),
            "aim_t_lead_s": _r(getattr(aim, "t_lead_s", 0.0), 4),
            "aim_lead_yaw": _r(getattr(aim, "lead_yaw", 0.0), 4),
            "aim_iterations": int(getattr(aim, "iterations", 0)),
            "track_yaw": _r(getattr(tr, "yaw_deg", 0.0), 4),
            "track_yaw_rate": _r(getattr(tr, "yaw_rate", 0.0), 4),
            "track_valid": bool(getattr(tr, "valid", False)),
        })

    def _launch_shot(self, sh: dict, motion: TargetMotion):
        gy, gp = float(self.state.yaw_deg), float(self.state.pitch_deg)
        dyaw = float(self.rng_fire.normal(0.0, self.scn.aim_sigma_yaw_deg))
        dpitch = float(self.rng_fire.normal(0.0, self.scn.aim_sigma_pitch_deg))
        v0 = float(self.ball.v0 + self.rng_fire.normal(0.0, self.scn.v0_sigma))
        yaw_dir = gy + dyaw
        pitch_dir = gp + dpitch
        # 积分窗自适应：按名义飞行时间的 1.6× 截断（省 CPU；7 m 也就 0.45 s）
        try:
            flight_est = float(self.fast_ball.solve(max(0.5, sh["aim_distance_m"])).flight_s)
        except Exception:       # pragma: no cover
            flight_est = 0.45
        max_flight = min(SHOT_MAX_FLIGHT_S, 0.08 + 1.6 * flight_est)
        ts, pos, vel = integrate_projectile(sh["t_fire"], self.launch_pos, yaw_dir, pitch_dir,
                                            v0, self.wind, self.ball.k, self.ball.g,
                                            max_flight=max_flight)
        # 单板：hit_test_any_plate 直接透传 hit_test_move_plate；4 板：任一板正面命中即中
        hit = hit_test_any_plate(motion, sh["plate_index"], ts, pos, vel,
                                 self.armor_w, self.armor_h)
        plate = motion.state(sh["t_fire"]).plates[sh["plate_index"]]
        rec = {
            "shot_id": len(self.shots) + 1,
            "t_decision": _r(sh["t_decision"], 4),
            "t_launch": _r(sh["t_launch"], 4),
            "t_fire": _r(sh["t_fire"], 4),
            "quant_delay_s": _r(sh["t_fire"] - sh["t_launch"], 4),
            "plate_index": int(sh["plate_index"]),
            "decision_reason": sh["decision_reason"],
            "heat": _r(sh["heat"], 1),
            "aim": {"yaw_deg": sh["aim_yaw"], "pitch_deg": sh["aim_pitch"],
                    "distance_m": sh["aim_distance_m"], "t_lead_s": sh["aim_t_lead_s"],
                    "lead_yaw_deg": sh["aim_lead_yaw"], "iterations": sh["aim_iterations"]},
            "track": {"yaw_deg": sh["track_yaw"], "yaw_rate_dps": sh["track_yaw_rate"],
                      "valid": sh["track_valid"]},
            "cmd": {"yaw_deg": _r(sh["cmd_yaw"], 4), "pitch_deg": _r(sh["cmd_pitch"], 4)},
            "gimbal_at_fire": {"yaw_deg": _r(gy, 4), "pitch_deg": _r(gp, 4)},
            "aim_noise": {"yaw_deg": _r(dyaw, 4), "pitch_deg": _r(dpitch, 4)},
            "v0_mps": _r(v0, 4),
            "plate_at_fire": {
                "center": [_r(x, 4) for x in plate.center],
                "normal": [_r(x, 4) for x in plate.normal],
                "omega_dps": _r(math.degrees(plate.omega_radps), 3),
            },
            "impact": {
                "crossed": bool(hit["crossed"]),
                "u_mm": _r(hit["u_mm"], 3), "v_mm": _r(hit["v_mm"], 3),
                "tof_s": _r(hit["tof_s"], 5),
                "speed_mps": _r(hit["speed_mps"], 3),
                "rect_dist_mm": _r(hit.get("rect_dist_mm", 0.0), 3),
            },
            "hit_touch": bool(hit["hit_touch"]),
            "hit_strict": bool(hit["hit_strict"]),
            "_cmd_at_fire": (gy, gp),
        }
        if len(getattr(motion, "plate_offsets_deg", (0.0,))) > 1:
            rec["plate_hit_index"] = int(hit.get("plate_hit_index", sh["plate_index"]))
        if not hit["hit_touch"]:
            if not hit["crossed"]:
                # 弹道没有“从板正面”穿过板平面（小陀螺时板在出膛延迟内转到背面）：
                # 物理上不可能命中（spec §6 正面约束），单独标 no_front_crossing，不归为瞄准误差。
                reason = "spin" if motion.spin else "motion"
                fixes = {"quantize": False, "latency": False, "aim_err": False,
                         "motion_or_spin": False}
                rec["failure_detail"] = "no_front_crossing"
            else:
                reason, fixes = self._classify_failure(motion, rec, gy, gp, dyaw, dpitch, v0)
                rec["failure_detail"] = "crossed_plane_miss"
            rec["failure_reason"] = reason
            rec["failure_fixes"] = fixes
            rec["_fixes"] = fixes
        else:
            rec["failure_reason"] = "hit"
            rec["failure_fixes"] = {}
            rec["_fixes"] = {}
        self._trace_shot_record(sh, hit, yaw_dir, pitch_dir, v0, ts, pos)
        self.shots.append(rec)

    # ---- 主循环 -------------------------------------------------------------
    def _ideal_pitch_hold(self, motion: TargetMotion, plate_index: int, t: float) -> float:
        """操作手 pitch 保持值：按**卷尺量到的名义距离**（机器人中心）目视设定。

        注意这不是“完美补偿”——卷尺距离 = 机器人中心距离，而板心比中心近 R_armor、
        且高度差固定；再加上操作手目视误差 N(0, manual_hold_sigma_deg)，所以手动档
        天生带 ~0.5° 量级系统抬角偏差（这正是“跟随 hit 高、实弹命中低”的来源之一）。
        """
        d_nom = max(0.5, float(self.scn.distance_m))
        elev = math.degrees(math.atan2(float(self.scn.armor_height_m)
                                       - float(self.scn.pivot_height_m), d_nom))
        return elev + float(self.fast_ball.solve(d_nom).pitch_deg)

    def _opportunity_tick(self):
        ctrl = self.controller
        if ctrl is None or getattr(ctrl, "last_aim", None) is None:
            return
        ticks = getattr(ctrl, "calc_ticks", 0)
        if ticks == self._seen_calc_ticks:
            return
        self._seen_calc_ticks = ticks
        aim = ctrl.last_aim
        aligned = bool(getattr(ctrl, "last_aligned", False))
        first_ready = bool(getattr(ctrl, "last_first_ready", False))
        if aligned:
            self.align_ticks += 1
        if aim is not None and aim.valid and aligned and first_ready \
                and ctrl.gate.heat_budget_ok():
            self.ready_time += 1.0 / max(1.0, float(ctrl.control_hz))

    def run(self) -> dict:
        import time as _time
        t_wall0 = _time.perf_counter()
        scn = self.scn
        motion = make_motion(scn, self.rng_motion)
        self.motion = motion
        gimbal = GimbalModel(scn, self.rng_manual)
        self.gimbal = gimbal
        plate0 = motion.plate_index_at(0.0)
        if plate0 is None:
            plate0 = 0
        if scn.pitch_mode == "manual":
            gimbal.set_manual_hold(self._ideal_pitch_hold(motion, plate0, 0.0),
                                   hold_sigma_deg=float(scn.manual_hold_sigma_deg))
        self.controller = make_controller(self.controller_kind, self.cfg, self.fast_ball,
                                          scn, self.controller_opts)
        self.state = GimbalState(valid=True, yaw_deg=0.0, pitch_deg=gimbal.pitch_deg,
                                 status=1, fault=0, stamp=0.0, t_recv=0.0)
        t_end = self.duration + 0.5           # 尾部多跑 0.5 s 让最后决策的弹丸出膛/判定
        n_steps = int(round(t_end / self.dt)) + 1
        next_exp = 0.0
        next_cmd = 0.0
        cmd = AimCommand(0.0, 0.0, False, 0)
        for k in range(n_steps):
            t = round(k * self.dt, 9)
            active = t <= self.duration + 1e-9
            # 1) 相机帧（曝光开始时刻 = MCU 网格上的 t_exp）
            if active and t + 1e-9 >= next_exp and next_exp <= self.duration + 1e-9:
                self._sample_frame(t, motion, gimbal)
                next_exp = next_exp + self.frame_period
                next_exp = math.ceil(next_exp / self.dt - 1e-6) * self.dt
                if next_exp <= t:
                    next_exp = t + self.dt
            # 2) 检测/PnP 完成 → 控制器观测
            latest_pose = None
            latest_det = None
            due_poses = []
            if self.pending:
                due = [p for p in self.pending if p["t_proc"] <= t + 1e-9]
                if due:
                    self.pending = [p for p in self.pending if p["t_proc"] > t + 1e-9]
                    for item in due:
                        pose = self._build_pose(item)
                        if pose.valid:
                            latest_pose = pose
                            latest_det = item["det"]
                            due_poses.append((item, pose))
            if len(getattr(motion, "plate_offsets_deg", (0.0,))) > 1 and due_poses:
                # 多板：主目标 = 最正对相机且有效的板；全部有效位姿作为观测列表交给控制器
                prim = next(((it, ps) for it, ps in reversed(due_poses)
                             if it.get("is_primary")), due_poses[-1])
                latest_pose, latest_det = prim[1], prim[0]["det"]
            # 3) 火控解算/门控（控制器内部按 send_hz 节拍；100 Hz tick 只做 KF 观测注入）
            if active:
                hint = {"last_sent": self.last_sent}
                if latest_det is not None:
                    hint["det"] = latest_det
                if len(getattr(motion, "plate_offsets_deg", (0.0,))) > 1 and due_poses:
                    hint["poses"] = [ps for _it, ps in due_poses]
                cmd = self.controller.update(latest_pose, self.state, t, hint)
                self._opportunity_tick()
                if cmd.fire:
                    self._schedule_shot(cmd, t, motion)
                # 4) 25 Hz 串口下发（0.01° 量化 = 15B 协议分辨率）
                if t + 1e-9 >= next_cmd:
                    qy = round(float(cmd.yaw_deg) / 0.01) * 0.01
                    qp = round(float(cmd.pitch_deg) / 0.01) * 0.01
                    gimbal.command(qy, qp, now=t)
                    self.last_sent = (qy, qp)
                    next_cmd += 1.0 / max(1.0, float(scn.send_hz))
            # 5) 到点出膛（方向 = t_fire 时刻云台真实角 + 弹道散布）
            if self.pending_shots:
                due_shots = [s for s in self.pending_shots if s["t_fire"] <= t + 1e-9]
                if due_shots:
                    self.pending_shots = [s for s in self.pending_shots
                                          if s["t_fire"] > t + 1e-9]
                    for sh in due_shots:
                        self._launch_shot(sh, motion)
            # 6) 云台推进到 t+dt
            self.state = gimbal.step(self.dt, t + self.dt)
        self.wall_time_s = _time.perf_counter() - t_wall0
        return self._result(gimbal)

    # ---- 汇总 ---------------------------------------------------------------
    def _result(self, gimbal: GimbalModel) -> dict:
        scn = self.scn
        shots = self.shots
        n = len(shots)
        n_touch = sum(1 for s in shots if s["hit_touch"])
        n_strict = sum(1 for s in shots if s["hit_strict"])
        ci = wilson_ci(n_touch, n)
        impacted = [s for s in shots if s["impact"]["crossed"]]
        rad = [math.hypot(s["impact"]["u_mm"], s["impact"]["v_mm"]) for s in impacted]
        us = [s["impact"]["u_mm"] for s in impacted]
        vs = [s["impact"]["v_mm"] for s in impacted]
        tofs = [s["impact"]["tof_s"] for s in impacted]
        first_hit = next((s["shot_id"] for s in shots if s["hit_touch"]), None)
        fail_counts = {}
        fix_counts = {"quantize": 0, "latency": 0, "aim_err": 0, "motion_or_spin": 0}
        for s in shots:
            if not s["hit_touch"]:
                fail_counts[s["failure_reason"]] = fail_counts.get(s["failure_reason"], 0) + 1
            for key, ok in (s.get("_fixes") or {}).items():
                if ok:
                    fix_counts[key] = fix_counts.get(key, 0) + 1
        fcfg = self.cfg.get("fire", {})
        heat_cycle_s = float(fcfg.get("shot_heat", 100)) / max(1e-6, float(fcfg.get("cool_per_s", 100)))
        opportunities = self.ready_time / max(1e-9, heat_cycle_s)
        util = (n / opportunities) if opportunities > 1e-9 else (1.0 if n > 0 else 0.0)
        calc_ticks = int(getattr(self.controller, "calc_ticks", 0))
        id_switches = int(getattr(self.controller, "id_switches", 0))
        mean_lat = (sum(self._latency_ms) / len(self._latency_ms)) if self._latency_ms else 0.0
        det_params = {}
        try:
            det_params = {k: (float(v) if isinstance(v, (int, float)) else v)
                          for k, v in vars(self.det_model.p).items()}
        except Exception:       # pragma: no cover
            det_params = {}
        try:
            controller_detail = (self.controller.describe()
                                 if hasattr(self.controller, "describe") else {})
        except Exception:       # pragma: no cover
            controller_detail = {}
        out = {
            "sim": True,
            "tag": "sim",
            "scenario": scn.scenario_id(),
            "cell": scn.cell_id(),
            "controller": self.controller_kind,
            "controller_detail": controller_detail,
            "motion": scn.motion,
            "distance_m": float(scn.distance_m),
            "azimuth_deg": float(scn.azimuth_deg),
            "plate": scn.plate,
            "plate_w_mm": round(self.armor_w * 1000.0, 3),
            "plate_h_mm": round(self.armor_h * 1000.0, 3),
            "seed": int(scn.seed),
            "duration_s": float(scn.duration_s),
            "max_shots": int(scn.max_shots),
            "params": scn.to_dict(),
            "shots": n,
            "hits_touch": n_touch,
            "hits_strict": n_strict,
            "hit_rate_touch": _r(_pct_ratio(n_touch, n)),
            "hit_rate_strict": _r(_pct_ratio(n_strict, n)),
            "ci95_touch": [_r(ci[0]), _r(ci[1])],
            "cep50_mm": _r(percentile(rad, 50), 3),
            "cep90_mm": _r(percentile(rad, 90), 3),
            "miss_u_mean_mm": _r((sum(us) / len(us)) if us else 0.0, 3),
            "miss_u_std_mm": _r(_std(us), 3),
            "miss_v_mean_mm": _r((sum(vs) / len(vs)) if vs else 0.0, 3),
            "miss_v_std_mm": _r(_std(vs), 3),
            "shots_to_first_hit": first_hit,
            "opportunity_util": _r(min(1.0, util)),
            "ready_time_s": _r(self.ready_time, 3),
            "heat_cycle_s": _r(heat_cycle_s, 3),
            "mean_tof_s": _r((sum(tofs) / len(tofs)) if tofs else 0.0, 5),
            "frames": self.n_frames,
            "visible_frames": self.n_visible_frames,
            "in_fov_frames": self.n_in_fov,
            "detections": self.n_det,
            "poses": self.n_pose,
            "pnp_reject": self.n_pnp_reject,
            "quad_reject": self.n_quad_reject,
            "det_rate": _r(_pct_ratio(self.n_det_frames, self.n_frames)),
            "det_rate_inview": _r(_pct_ratio(self.n_det_frames, self.n_in_fov)),
            "in_fov_ratio": _r(_pct_ratio(self.n_in_fov, self.n_frames)),
            "visible_rate": _r(_pct_ratio(self.n_visible_frames, self.n_frames)),
            "pose_rate": _r(_pct_ratio(self.n_pose, self.n_det)),
            "mean_latency_ms": _r(mean_lat, 3),
            "mean_p_det": _r((sum(self._pdet) / len(self._pdet)) if self._pdet else 0.0, 4),
            "mean_blur_px": _r((sum(self._blur) / len(self._blur)) if self._blur else 0.0, 3),
            "deblur": {
                "on": bool(getattr(scn, "deblur", False)),
                "mode": str(getattr(scn, "deblur_mode", "")),
                "exposure": str(getattr(scn, "deblur_exposure", "uniform")),
                "code": str(getattr(scn, "deblur_code", "c21")),
                "prior": str(getattr(scn, "deblur_prior", "none")),
                "nsr": float(getattr(scn, "deblur_nsr", 0.0)),
                "samples": int(self._db_n),
                "found_blur_rate": _r(_pct_ratio(self._db_found_blur, self._db_n), 4),
                "found_restore_rate": _r(_pct_ratio(self._db_found_rest, self._db_n), 4),
                "mean_rms_blur_px": _r((sum(self._db_rms_blur) / len(self._db_rms_blur))
                                       if self._db_rms_blur else 0.0, 3),
                "mean_rms_restore_px": _r((sum(self._db_rms_rest) / len(self._db_rms_rest))
                                          if self._db_rms_rest else 0.0, 3),
                "mean_blur50_blur_px": _r((sum(self._db_blur50_pre) / len(self._db_blur50_pre))
                                          if self._db_blur50_pre else 0.0, 3),
                "mean_blur50_restore_px": _r((sum(self._db_blur50_post) / len(self._db_blur50_post))
                                             if self._db_blur50_post else 0.0, 3),
                "mean_pdet_blur": _r((sum(self._db_pdet_pre) / len(self._db_pdet_pre))
                                     if self._db_pdet_pre else 0.0, 4),
                "mean_pdet_restore": _r((sum(self._db_pdet_post) / len(self._db_pdet_post))
                                        if self._db_pdet_post else 0.0, 4),
            },
            "align_rate": _r(_pct_ratio(self.align_ticks, max(1, calc_ticks))),
            "ctrl_calc_ticks": calc_ticks,
            "id_switches": id_switches,
            "reacquires": int(getattr(self.controller, "reacquires", 0)),
            "predictor_lead_mode": scn.predictor_lead_mode,
            "mean_exposure_ms": float(scn.exposure_ms),
            "latency_setting_ms": float(scn.latency_ms),
            "pitch_mode": scn.pitch_mode,
            "gate_mode": str(getattr(scn, "gate_mode", "")),
            "v_perp_mode": str(getattr(scn, "v_perp_mode", "")),
            "latency_setting_ms": float(scn.latency_ms),
            "mean_exposure_ms": float(scn.exposure_ms),
            "fps_setting": float(scn.fps),
            "failure_counts": dict(sorted(fail_counts.items())),
            "failure_fix_repairs": fix_counts,
            "detection_model": dict(self.det_provenance),
            "detection_model_params": det_params,
            "gimbal_provenance": gimbal.provenance,
            "assumptions": list(ASSUMPTIONS) + [PLATE_NOTES.get(scn.plate, "")],
            "shot_ledger": [_strip_private(s) for s in shots],
            "wall_time_s": _r(self.wall_time_s, 4),
        }
        n_pl = scn.n_plates()
        if n_pl > 1:
            # 多板附加口径（单板不写这些键 → 既有结果逐位不变）
            out["plates"] = int(n_pl)
            out["det_per_frame"] = _r(_pct_ratio(self.n_det, self.n_frames), 4)
            hit_plates: dict = {}
            for s in shots:
                if s["hit_touch"]:
                    k = int(s.get("plate_hit_index", s["plate_index"]))
                    hit_plates[str(k)] = hit_plates.get(str(k), 0) + 1
            out["hit_plate_counts"] = dict(sorted(hit_plates.items()))
        return out


def _std(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))


def _strip_private(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def load_control_config(path: Optional[str] = None) -> dict:
    p = path or DEFAULT_CONTROL_CONFIG
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_scenario(scn: ScenarioConfig, control_cfg: Optional[dict] = None,
                 controller_kind: str = "fire",
                 controller_opts: Optional[dict] = None,
                 trace: Optional[dict] = None) -> dict:
    """跑一个场景，返回可 JSON 化的结果 dict（含逐发台账）。

    ``controller_kind/controller_opts`` 只切换“瞄准控制器”（AimController 协议），
    不改变检测模型/弹道物理/命中判据/场景定义。

    ``trace``：可选的渲染观测记录 dict（传入时写入 ``frames``/``shots``；不传 = 关闭，
    结果与旧版逐位一致）。只读拷贝，不进入任何决策/随机流。
    """
    return LeagueSimulator(scn, control_cfg, controller_kind=controller_kind,
                           controller_opts=controller_opts, trace=trace).run()

# ===========================================================================
# 自检（spec §10 验收 1/3；tests/test_league_sim.py 直接调用）
# ===========================================================================
def _gauss_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT2))


def _plate_facing_pivot(center: np.ndarray, pivot: np.ndarray):
    """竖直板：法向水平朝向 pivot；u 水平切向、v=+z。"""
    n_h = np.array([pivot[0] - center[0], pivot[1] - center[1], 0.0])
    n_h = n_h / max(np.linalg.norm(n_h), 1e-9)
    u = np.array([-n_h[1], n_h[0], 0.0])
    v = np.array([0.0, 0.0, 1.0])
    return n_h, u, v


def pnp_roundtrip_selfcheck(control_cfg: Optional[dict] = None,
                            plate: str = "small") -> dict:
    """自检 1a：相机投影 ↔ 真实 PnPSolver 无噪声回路（spec 验收 1a）。

    对一组 (距离 × 方位 × 云台偏离) 真值位姿：把板四角按真实相机模型投到像素，
    再交给**真实 PnPSolver** 解算，比较 pose.yaw/pitch 与真值瞄准角、pose.distance
    与相机→板心真值距离。判据：±0.05° / ±1 cm。
    """
    cfg = control_cfg if control_cfg is not None else load_control_config()
    intr = cfg["intrinsics"]
    ext_r = np.asarray(cfg["extrinsics"]["R"], float).reshape(3, 3)
    ext_t = np.asarray(cfg["extrinsics"]["t"], float).reshape(3)
    if plate not in PLATE_SIZES:
        raise ValueError(f"unknown plate {plate!r}")
    w, h = PLATE_SIZES[plate]
    pcfg = cfg.get("pnp", {})
    pnp = PnPSolver(intr, cfg["extrinsics"], w, h,
                    cfg["extrinsics"].get("boresight_yaw_deg", 0.0),
                    cfg["extrinsics"].get("boresight_pitch_deg", 0.0),
                    rms_soft_px=pcfg.get("rms_soft_px", 1.0),
                    rms_reject_px=pcfg.get("rms_reject_px", 2.0),
                    allow_bbox_fallback=False,
                    min_quad_area=-1.0,        # 自检不设面积门槛
                    yaw_sign=pcfg.get("yaw_sign", 1.0))
    pivot = np.array([0.0, 0.0, 0.35])
    cases = []
    max_dy = max_dp = max_dd = 0.0
    for dist in (2.0, 3.0, 5.0, 7.0):
        for az in (0.0, 15.0, -15.0):
            azr = math.radians(az)
            elev = math.radians(-1.0)
            direction = np.array([-math.cos(elev) * math.sin(azr),
                                  math.cos(elev) * math.cos(azr),
                                  math.sin(elev)])
            center = pivot + dist * direction
            n_h, u_ax, v_ax = _plate_facing_pivot(center, pivot)
            rel = center - pivot
            true_yaw = math.degrees(math.atan2(-rel[0], rel[1]))
            true_pitch = math.degrees(math.atan2(rel[2], math.hypot(rel[0], rel[1])))
            corners = np.array([center - w / 2 * u_ax - h / 2 * v_ax,
                                center + w / 2 * u_ax - h / 2 * v_ax,
                                center + w / 2 * u_ax + h / 2 * v_ax,
                                center - w / 2 * u_ax + h / 2 * v_ax])
            for off_y, off_p in ((0.0, 0.0), (2.5, -1.5), (-2.5, 1.5), (4.0, -3.0)):
                gy = true_yaw + off_y
                gp = true_pitch + off_p
                cam = camera_origin(pivot, gy, gp, ext_t)
                true_dist = float(np.linalg.norm(center - cam))
                uv = project_world_points(corners, pivot, gy, gp, intr, ext_r, ext_t)
                det = Detection(bbox=(0.0, 0.0, 10.0, 10.0), conf=1.0, cls=0,
                                corners=np.asarray(uv, np.float32), stamp=0.0)
                pose = pnp.solve(det, gy, gp, 0.0, 0.0)
                dy = dp = dd = float("nan")
                if pose.valid:
                    dy = abs(pose.yaw_deg - true_yaw)
                    dp = abs(pose.pitch_deg - true_pitch)
                    dd = abs(pose.distance_m - true_dist)
                    max_dy, max_dp, max_dd = max(max_dy, dy), max(max_dp, dp), max(max_dd, dd)
                cases.append({"dist_m": dist, "azimuth_deg": az,
                              "gimbal_offset_deg": [off_y, off_p],
                              "pose_valid": bool(pose.valid), "quality": pose.quality,
                              "dyaw_deg": _r(dy, 6), "dpitch_deg": _r(dp, 6),
                              "ddist_m": _r(dd, 6)})
    ok = (max_dy <= 0.05 and max_dp <= 0.05 and max_dd <= 0.01 and all(c["pose_valid"] for c in cases))
    return {"ok": bool(ok), "n": len(cases), "plate": plate,
            "max_dyaw_deg": _r(max_dy, 6), "max_dpitch_deg": _r(max_dp, 6),
            "max_ddist_m": _r(max_dd, 6),
            "tol": {"yaw_deg": 0.05, "pitch_deg": 0.05, "dist_m": 0.01},
            "cases": cases}


def fast_ball_accuracy(control_cfg: Optional[dict] = None) -> dict:
    """自检：快速 2D 弹道表 vs 真实 Ballistics（Predictor 共用，误差须可忽略）。"""
    cfg = control_cfg if control_cfg is not None else load_control_config()
    b = cfg["ballistics"]
    base = Ballistics(b["v0"], b["k_drag"], b["g"], b["launch_delay_s"],
                      pre_fire_s=b.get("pre_fire_s", 0.0))
    fast = _FastBall(base)
    max_dp = max_dt = 0.0
    n = 0
    for i in range(24):
        d = 1.0 + 0.37 * i
        tr = base.solve(d)
        ftr = fast.solve(d)
        max_dp = max(max_dp, abs(ftr.pitch_deg - tr.pitch_deg))
        max_dt = max(max_dt, abs(ftr.flight_s - tr.flight_s))
        n += 1
    return {"ok": bool(max_dp <= 0.01 and max_dt <= 5e-4), "n": n,
            "max_dpitch_deg": _r(max_dp, 8), "max_dflight_s": _r(max_dt, 8),
            "tol": {"pitch_deg": 0.01, "flight_s": 5e-4}}


def single_shot_selfcheck(control_cfg: Optional[dict] = None) -> dict:
    """自检 1b：静止 3 m、pitch 精确补偿、无延迟/无噪声 → 首发必中（hit_touch）。"""
    scn = ScenarioConfig(motion="static", distance_m=3.0, duration_s=3.5, seed=0,
                         exposure_ms=20.0, fps=50.0, latency_ms=0.0,
                         detect_noise=False,
                         pitch_mode="auto", pnp_gimbal="exp",
                         aim_sigma_yaw_deg=0.0, aim_sigma_pitch_deg=0.0,
                         v0_sigma=0.0, delay_sigma_s=0.0,
                         wind_x_mps=0.0, wind_y_mps=0.0,
                         fire_quantize_s=0.0)
    r = run_scenario(scn, control_cfg)
    shots = r["shot_ledger"]
    return {"ok": bool(len(shots) >= 1 and all(s["hit_touch"] for s in shots)),
            "shots": len(shots), "hits_touch": sum(1 for s in shots if s["hit_touch"]),
            "first_shot": shots[0] if shots else None}


def dispersion_selfcheck(control_cfg: Optional[dict] = None, n: int = 300,
                         seed: int = 20261222) -> dict:
    """自检 1c：解析高斯自检 —— 静止场景多次采样落点，落点分布 σ 与输入角噪声一致。

    对照解析式（无风、无其它散布、pitch 精确补偿）：
      σ_u = dh·tan(σ_yaw)，σ_v = d3·tan(σ_pitch)（dh=水平距离、d3=转轴→板心距离）；
      P_hit_touch = [2Φ((W/2+r)/σ_u)-1]·[2Φ((H/2+r)/σ_v)-1]，r=21.25 mm。
    判据：|仿真命中率 − 解析值| ≤ 3 pp，且经验 σ 与解析 σ 偏差 ≤5%。
    """
    cfg = control_cfg if control_cfg is not None else load_control_config()
    out = {"ok": True, "cases": []}
    for d in (3.0, 5.0):
        scn = ScenarioConfig(motion="static", distance_m=d)
        sim = LeagueSimulator(scn, cfg)
        motion = StaticMotion(scn, np.random.default_rng(seed + int(d * 10)))
        iy, ip = sim._solve_ideal_dir(motion, 0, 0.0, max_flight=0.9)
        c = motion.plate_arrays([0.0], 0)["centers"][0]
        rel = c - sim.pivot
        dh = math.hypot(rel[0], rel[1])
        d3 = float(np.linalg.norm(rel))
        sig_u = dh * math.tan(math.radians(scn.aim_sigma_yaw_deg)) * 1000.0
        sig_v = d3 * math.tan(math.radians(scn.aim_sigma_pitch_deg)) * 1000.0
        half_w = sim.armor_w / 2.0 * 1000.0 + BULLET_RADIUS_M * 1000.0
        half_h = sim.armor_h / 2.0 * 1000.0 + BULLET_RADIUS_M * 1000.0
        p_analytic = ((2.0 * _gauss_cdf(half_w / sig_u) - 1.0)
                      * (2.0 * _gauss_cdf(half_h / sig_v) - 1.0))
        rng = np.random.default_rng(seed * 7 + int(d * 100))
        v0 = sim.ball.v0
        uu, vv, hits = [], [], 0
        for _ in range(int(n)):
            yaw = iy + float(rng.normal(0.0, scn.aim_sigma_yaw_deg))
            pitch = ip + float(rng.normal(0.0, scn.aim_sigma_pitch_deg))
            ts, pos, vel = integrate_projectile(0.0, sim.launch_pos, yaw, pitch, v0,
                                                np.zeros(3), sim.ball.k, sim.ball.g,
                                                dt=1e-3, max_flight=0.9)
            hit = hit_test_move_plate(motion, 0, ts, pos, vel, sim.armor_w, sim.armor_h)
            if hit["crossed"]:
                uu.append(hit["u_mm"])
                vv.append(hit["v_mm"])
            if hit["hit_touch"]:
                hits += 1
        p_emp = hits / max(1, int(n))
        eu = _std(uu)
        ev = _std(vv)
        dp = abs(p_emp - p_analytic)
        du = abs(eu - sig_u) / max(1e-9, sig_u)
        dv = abs(ev - sig_v) / max(1e-9, sig_v)
        case_ok = (dp <= 0.03 and du <= 0.05 and dv <= 0.05)
        out["ok"] = out["ok"] and case_ok
        out["cases"].append({
            "distance_m": d, "n": int(n), "plate": scn.plate,
            "sigma_u_pred_mm": _r(sig_u, 3), "sigma_u_emp_mm": _r(eu, 3),
            "sigma_v_pred_mm": _r(sig_v, 3), "sigma_v_emp_mm": _r(ev, 3),
            "p_touch_analytic": _r(p_analytic, 4), "p_touch_sim": _r(p_emp, 4),
            "d_pp": _r(100.0 * dp, 2), "rel_sigma_u": _r(du, 4), "rel_sigma_v": _r(dv, 4),
            "ok": bool(case_ok)})
    return out


# 4 组实测检测条件（detection_model 标定报告 §2.1 代表几何点）：只验"在视场单帧 p_det"
DETECTION_CONDITIONS = (
    dict(name="static", exposure_ms=80.0, mean=161.0, distance_m=2.97,
         omega_dps=0.01, measured_p=1.0000, measured_pm=0.005),
    dict(name="highfps", exposure_ms=20.0, mean=29.0, distance_m=3.16,
         omega_dps=4.48, measured_p=0.9715, measured_pm=0.049),
    dict(name="balanced", exposure_ms=20.0, mean=30.0, distance_m=3.23,
         omega_dps=2.79, measured_p=1.0000, measured_pm=0.018),
    dict(name="dynamic", exposure_ms=60.0, mean=86.0, distance_m=2.99,
         omega_dps=37.7, measured_p=0.5967, measured_pm=0.300),
)


def detection_condition_validation(control_cfg: Optional[dict] = None) -> dict:
    """检测模型集成自检：4 组实测条件的**在视场单帧 p_det** vs 标定报告（±8 pp）。

    用标定口径（v_perp = d·|ω|，绝对视向角速度）构造 FrameGeom，直接问 DetectionModel。
    这是引擎的“看得见时能不能检出”，不含 FOV/捕获（另一组 e2e 回放代理验证）。
    """
    cfg = control_cfg if control_cfg is not None else load_control_config()
    intr = cfg["intrinsics"]
    model, geom_cls, prov = build_detection_model()
    fx = float(intr["fx"])
    w_m, h_m = PLATE_SIZES["small"]
    cases = []
    ok = True
    for cond in DETECTION_CONDITIONS:
        d = float(cond["distance_m"])
        omega = math.radians(float(cond["omega_dps"]))
        v_perp = d * abs(omega)
        geom = geom_cls(
            corners_px=np.zeros((4, 2), np.float32), distance_m=d,
            plate_w_px=fx * w_m / d, plate_h_px=fx * h_m / d,
            v_perp_mps=v_perp, omega_radps=omega, mean=float(cond["mean"]),
            exposure_s=float(cond["exposure_ms"]) / 1000.0, fx=fx,
            yaw_rate_dps=float(cond["omega_dps"]))
        out = model.predict(geom, np.random.default_rng(0))
        diff = float(out.p_det) - float(cond["measured_p"])
        case_ok = abs(diff) <= 0.08
        ok = ok and case_ok
        cases.append({
            "condition": cond["name"], "exposure_ms": cond["exposure_ms"],
            "mean": cond["mean"], "distance_m": d, "omega_dps": cond["omega_dps"],
            "blur_px": _r(out.blur_px, 2),
            "blur_ratio": _r(out.blur_px / max(1e-9, fx * w_m / d), 4),
            "p_det_model": _r(out.p_det, 4),
            "p_det_measured": cond["measured_p"], "measured_pm": cond["measured_pm"],
            "diff_pp": _r(100.0 * diff, 2), "ok": bool(case_ok)})
    return {"ok": bool(ok), "cases": cases, "detection_model": prov,
            "tol_pp": 8.0}


# 端到端回放代理（4 组实测条件；follow 控制器 = live_follow 同构，PNP/时延按“现状栈”）
E2E_REPLAY_CONDITIONS = (
    dict(name="static", measured_e2e=1.00, measured_inview=1.000, tol_e2e=0.05,
         cfg=dict(exposure_ms=80.0, fps=13.0, latency_ms=55.0, motion="static",
                  duration_s=30.0, pnp_gimbal="exp", controller="follow")),
    dict(name="highfps", measured_e2e=0.64, measured_inview=0.9715, tol_e2e=0.12,
         cfg=dict(exposure_ms=20.0, fps=50.0, latency_ms=55.0, motion="spin_custom",
                  custom_spin_dps=4.48, duration_s=30.0, pnp_gimbal="exp",
                  controller="follow")),
    dict(name="balanced", measured_e2e=0.30, measured_inview=1.000, tol_e2e=0.10,
         cfg=dict(exposure_ms=20.0, fps=50.0, latency_ms=55.0, motion="spin_custom",
                  custom_spin_dps=2.79, duration_s=19.5, pnp_gimbal="proc",
                  fault_windows=((11.3, 19.5),), controller="follow")),
    dict(name="dynamic", measured_e2e=0.10, measured_inview=0.5967, tol_e2e=0.10,
         cfg=dict(exposure_ms=60.0, fps=17.0, latency_ms=55.0, motion="spin_custom",
                  custom_spin_dps=37.7, duration_s=30.0, pnp_gimbal="proc",
                  controller="follow")),
)


def replay_e2e_validation(control_cfg: Optional[dict] = None, seeds=(0, 1, 2)) -> dict:
    """端到端回放标定验证（4 组实测条件）。

    **这是“回放代理”**：1 Hz 日志无法重建真实逐帧场景/操作手轨迹，因此每组用与实测
    同曝光/帧率/角速度/时延的代理场景，验证“引擎的端到端掉检量级”（不是精确复现）。
    代理只在两种机制上产生端到端损失：① 板可见性/视场几何；② 现状栈 PnP 云台角时刻误差
    （pnp_gimbal=proc）与 follow 平滑器；不建模“靶离场/操作手不跟”等场地流程因素。
    """
    rows = []
    ok = True
    for cond in E2E_REPLAY_CONDITIONS:
        cfg_kw = dict(cond["cfg"])
        controller = cfg_kw.pop("controller")
        e2es, inviews, fovs = [], [], []
        for seed in seeds:
            scn = ScenarioConfig(distance_m=3.0, seed=int(seed), pitch_mode="manual",
                                 v_perp_mode="absolute", **cfg_kw)
            r = run_scenario(scn, control_cfg, controller_kind=controller)
            e2es.append(float(r["det_rate"]))
            inviews.append(float(r["det_rate_inview"]))
            fovs.append(float(r["in_fov_ratio"]))
        e2e = sum(e2es) / len(e2es)
        inview = sum(inviews) / len(inviews)
        fov = sum(fovs) / len(fovs)
        dev = e2e - float(cond["measured_e2e"])
        case_ok = abs(dev) <= float(cond["tol_e2e"])
        ok = ok and case_ok
        rows.append({
            "condition": cond["name"],
            "proxy": cond["cfg"]["motion"] + (
                f"@{cond['cfg']['custom_spin_dps']}°/s"
                if cond["cfg"].get("custom_spin_dps") else ""),
            "e2e_sim": _r(e2e, 3), "e2e_measured": cond["measured_e2e"],
            "diff_pp": _r(100.0 * dev, 1), "tol_pp": _r(100.0 * cond["tol_e2e"], 0),
            "inview_p_sim": _r(inview, 3), "inview_p_measured": cond["measured_inview"],
            "in_fov_ratio_sim": _r(fov, 3), "seeds": list(seeds), "ok": bool(case_ok),
        })
    return {"ok": bool(ok), "rows": rows,
            "note": "回放代理；动态组实测含“靶离场/操作手不跟”场地因素，代理只能给上界。"}


# ===========================================================================
# 场景矩阵（spec §8）与并行执行
# ===========================================================================
# 运动库按 spec §8 表（正文写“9 运动”，表列实为 11 项；这里全跑并注明）
BASELINE_MOTIONS = ("static", "t05", "t1", "t2", "l03", "random",
                    "spin60", "spin100", "spin150", "spin_t1", "dual")

# 参考配置（baseline/gap/opt 共用的“优化后”默认）：
#   20 ms 曝光 @50 fps（有效帧周期 20 ms） + 25 ms 推理（TensorRT 档） + pitch auto
#   + 出膛方向=云台实际指向 + 提前量只含 ToF + 命中窗口门控 + KF 重捕
REFERENCE_DEFAULTS = dict(exposure_ms=20.0, fps=50.0, latency_ms=25.0,
                          pitch_mode="auto", pnp_gimbal="exp",
                          predictor_lead_mode="tof", gate_mode="hit_window",
                          v_perp_mode="relative")


def matrix_cells(kind: str = "baseline", seeds: Sequence[int] = (0, 1, 2),
                 duration_s: float = 30.0, motions: Optional[Sequence[str]] = None,
                 distances: Optional[Sequence[float]] = None,
                 plate_sizes: Sequence[str] = ("small", "large"),
                 azimuth_deg: float = 0.0,
                 reference: Optional[dict] = None,
                 levels: Optional[Sequence[str]] = None,
                 plates: int = 1) -> list[dict]:
    """生成矩阵单元列表（每个单元 = 一次场景运行；含 label 与 ScenarioConfig 参数）。

    kind:
      - ``baseline``：9(实为 11) 运动 × 4 距离 × {small,large} × seeds（25 ms / auto 参考配置）
      - ``gap``：static/t1/spin100/spin_t1 × 4 距离 × {55,20} ms × {manual,auto}
      - ``opt``：static/t1/spin100 × 3 距离 × 3 曝光/帧率档 × {55,25,15} ms × {manual,auto}
      - ``gate``：现状固件 at_target 门控 vs 命中窗口门控（ablations）
      - ``lead``：现有 Predictor 全提前量 vs ToF-only（ablations）
      - ``ablation``：B0（基线 FireControlController）vs B1..B5（OptimizedController 逐项累加
        O1–O5），默认 5 运动 × 3 距离 × {small,large} × seeds；每个单元带
        ``controller``/``controller_opts``/``level``，供 ``run_cells`` 逐单元覆盖。
      - ``spin4``：4 板小陀螺矩阵（LEAGUE_SPIN4_SPEC §3）：ω∈{360,540,900}°/s × 距离 ×
        {small,large} × seeds × {fire,optimized}。``plates=4``（默认）跑 spin4_*（4 板）；
        ``plates=1`` 跑同转速单板对照（spin_custom + custom_spin_dps，plates=1）。
    """
    base = dict(REFERENCE_DEFAULTS)
    if reference:
        base.update(reference)
    base.update(dict(duration_s=float(duration_s), azimuth_deg=float(azimuth_deg),
                     plate="small", motion="static", distance_m=3.0, seed=0))
    if int(plates) != 1:
        base["plates"] = int(plates)
    cells: list[dict] = []

    def add(label, **kw):
        scn = dict(base)
        scn.update(kw)
        cells.append({"label": label, "scn": scn})

    if kind == "baseline":
        for mot in (motions or BASELINE_MOTIONS):
            for d in (distances or DISTANCES):
                for plate in plate_sizes:
                    for sd in seeds:
                        add(f"{mot}_{d:g}m_{plate}_s{sd}", motion=mot, distance_m=float(d),
                            plate=plate, seed=int(sd))
    elif kind == "gap":
        for mot in (motions or ("static", "t1", "spin100", "spin_t1")):
            for d in (distances or DISTANCES):
                for lat in (55.0, 20.0):
                    for pitch in ("manual", "auto"):
                        for sd in seeds:
                            add(f"{mot}_{d:g}m_{lat:.0f}ms_{pitch}_s{sd}", motion=mot,
                                distance_m=float(d), latency_ms=lat, pitch_mode=pitch,
                                seed=int(sd))
    elif kind == "opt":
        for mot in (motions or ("static", "t1", "spin100")):
            for d in (distances or (2.0, 3.0, 5.0)):
                for exp_name, preset in EXPOSURE_PRESETS.items():
                    for lat in (55.0, 25.0, 15.0):
                        for pitch in ("manual", "auto"):
                            for sd in seeds:
                                add(f"{mot}_{d:g}m_{exp_name}_{lat:.0f}ms_{pitch}_s{sd}",
                                    motion=mot, distance_m=float(d), latency_ms=lat,
                                    pitch_mode=pitch, seed=int(sd), **preset)
    elif kind == "gate":
        for mot in (motions or ("static", "t1", "spin100")):
            for d in (distances or (3.0, 7.0)):
                for mode in ("firmware", "hit_window"):
                    for sd in seeds:
                        add(f"{mot}_{d:g}m_gate-{mode}_s{sd}", motion=mot,
                            distance_m=float(d), gate_mode=mode, seed=int(sd))
    elif kind == "lead":
        for mot in (motions or ("t1", "spin100")):
            for d in (distances or (3.0, 7.0)):
                for mode in ("full", "tof"):
                    for sd in seeds:
                        add(f"{mot}_{d:g}m_lead-{mode}_s{sd}", motion=mot,
                            distance_m=float(d), predictor_lead_mode=mode, seed=int(sd))
    elif kind == "ablation":
        from .aim_optimized import ABLATION_LEVELS
        lv = tuple(levels or ("B0", "B1", "B2", "B3", "B4", "B5"))
        for mot in (motions or ("static", "t1", "t2", "spin100", "spin_t1")):
            for d in (distances or (3.0, 5.0, 7.0)):
                for plate in plate_sizes:
                    for sd in seeds:
                        for lvl in lv:
                            ctrl, abl = ABLATION_LEVELS[lvl]
                            add(f"{lvl}_{mot}_{d:g}m_{plate}_s{sd}", motion=mot,
                                distance_m=float(d), plate=plate, seed=int(sd))
                            cells[-1]["controller"] = ctrl
                            cells[-1]["controller_opts"] = {"ablate": sorted(abl)} if abl else {}
                            cells[-1]["level"] = lvl
    elif kind == "spin4":
        n_pl = int(plates)
        mot_list = tuple(motions or SPIN4_MOTIONS)
        for mot in mot_list:
            ms = str(mot)
            if ms.startswith("spin4_"):
                omega = float(ms.split("_", 1)[1])
            elif ms == "spin_custom":
                omega = float(base.get("custom_spin_dps") or 540.0)
            else:
                omega = float(ms)
            for d in (distances or (2.0, 3.0, 5.0, 7.0)):
                for plate in plate_sizes:
                    for sd in seeds:
                        for ctrl in ("fire", "optimized"):
                            if n_pl > 1:
                                kw = dict(motion=f"spin4_{omega:g}", plates=n_pl)
                                lbl = f"spin4_{omega:g}_{d:g}m_{plate}_s{sd}_{ctrl}"
                            else:
                                # 单板对照：不写 plates 键（默认 1，保持单板场景字典逐位不变）
                                kw = dict(motion="spin_custom", custom_spin_dps=omega)
                                lbl = f"spin1_{omega:g}_{d:g}m_{plate}_s{sd}_{ctrl}"
                            add(lbl, distance_m=float(d), plate=plate, seed=int(sd), **kw)
                            cells[-1]["controller"] = ctrl
                            cells[-1]["controller_opts"] = {}
                            cells[-1]["omega_dps"] = omega
                            cells[-1]["plates"] = n_pl
    elif kind in ("rule10", "rule10_single"):
        # 重装自瞄测试规章仿真：3 m、小装甲、旋转 >0.4 rps（144 °/s）、连续 10 发、统计命中率。
        # 默认 4 板小陀螺（plates=4，R=0.35 m）；rule10_single 为同转速单板（更严格对照）。
        # 相机口径 = 2026-12-22 Bruce 真机：15 ms 曝光 @60 fps、mean≈23（mean_per_ms=1.5）、
        # 视觉延迟 11.5 ms（RTX4060 ONNX，trace lat p50≈11.5ms）。
        n_pl = 1 if kind == "rule10_single" else int(plates) if int(plates) != 1 else 4
        omegas = (144.0, 162.0, 180.0) if not motions else tuple(
            float(str(x).replace("spin4_", "").replace("spin", "")) for x in motions)
        for omega in omegas:
            for d in (distances or (3.0,)):
                for plate in plate_sizes:
                    for sd in seeds:
                        regimes = (("fire", {}), ("optimized", {}))
                        if kind == "rule10_single":
                            # 单板对照：默认 optimized 0 中；fast 相位门槛仅改单板相位拟合参数
                            # （spin_min_span_s=0.35 / arc=50° / min_samples=6），可复算。
                            regimes = (
                                ("fire", {}),
                                ("optimized", {}),
                                ("optimized", {"params": {
                                    "spin_min_span_s": 0.35,
                                    "spin_min_arc_deg": 50.0,
                                    "spin_min_samples": 6}}),
                            )
                        for ctrl, copts in regimes:
                            tag = ctrl if not copts else (ctrl + "_fast")
                            kw = dict(motion="spin_custom", distance_m=float(d),
                                      plate=plate, seed=int(sd),
                                      custom_spin_dps=float(omega), max_shots=10,
                                      duration_s=max(float(duration_s), 25.0),
                                      exposure_ms=15.0, fps=60.0, latency_ms=11.5,
                                      mean_per_ms=1.5, frame_readout_s=0.001)
                            if n_pl > 1:
                                kw["plates"] = n_pl
                            add(f"{'rule10' if n_pl > 1 else 'rule10s'}_{omega:g}_{d:g}m_{plate}_s{sd}_{tag}",
                                **kw)
                            cells[-1]["controller"] = ctrl
                            cells[-1]["controller_opts"] = dict(copts)
                            cells[-1]["omega_dps"] = float(omega)
                            cells[-1]["plates"] = n_pl
                            cells[-1]["tag"] = tag
    elif kind == "exposure":
        # 旋转靶曝光/帧率—运动模糊权衡扫描（规则工况 3 m 小装甲 4 板，ω=144/162/180 °/s）。
        # fps 固定 60 请求，实际帧周期 = max(1/60, exposure + readout)：曝光越大真实帧率越低。
        exps = (10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 70.0)
        omegas = (144.0, 162.0, 180.0) if not motions else tuple(
            float(str(x).replace("spin4_", "").replace("spin", "")) for x in motions)
        for omega in omegas:
            for exp in exps:
                for sd in seeds:
                    add(f"exp{exp:g}ms_w{omega:g}_s{sd}", motion="spin_custom",
                        custom_spin_dps=float(omega), plates=int(plates) if int(plates) != 1 else 4,
                        distance_m=3.0, plate="small", seed=int(sd),
                        exposure_ms=float(exp), fps=60.0, latency_ms=11.5,
                        mean_per_ms=1.5, frame_readout_s=0.001, max_shots=10,
                        duration_s=max(float(duration_s), 25.0))
                    cells[-1]["controller"] = "optimized"
                    cells[-1]["controller_opts"] = {}
                    cells[-1]["omega_dps"] = float(omega)
                    cells[-1]["plates"] = int(plates) if int(plates) != 1 else 4
                    cells[-1]["exposure_ms"] = float(exp)
    else:
        raise ValueError(f"unknown matrix kind {kind!r}")
    return cells


def _cell_worker(args) -> dict:
    scn_dict, cfg_path, controller_kind = args[:3]
    controller_opts = args[3] if len(args) > 3 else None
    cfg = load_control_config(cfg_path) if cfg_path else None
    return run_scenario(ScenarioConfig(**scn_dict), cfg, controller_kind=controller_kind,
                        controller_opts=controller_opts)


def run_cells(cells: Sequence[dict], workers: int = 1,
              cfg_path: Optional[str] = None,
              controller_kind: str = "fire",
              controller_opts: Optional[dict] = None) -> list[dict]:
    """跑一批场景；workers>1 用 multiprocessing（fork，≤4 进程，确定性按 seed）。

    每个结果附加 ``cell_label``；若 cell 带 ``controller``/``controller_opts``/``level``
    （消融矩阵用），则按 cell 覆盖批次默认并透传到结果（``level`` 供聚合分组）。
    单场景 ~0.2–1 s（取决于运动/曝光）。
    """
    tasks = []
    for c in cells:
        kind = c.get("controller", controller_kind)
        opts = c.get("controller_opts", controller_opts)
        tasks.append((c["scn"], cfg_path, kind, opts))
    if workers <= 1:
        results = [_cell_worker(t) for t in tasks]
    else:
        import multiprocessing as mp
        n = max(1, min(int(workers), 4))
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n) as pool:
            results = pool.map(_cell_worker, tasks)
    for cell, res in zip(cells, results):
        res["cell_label"] = cell["label"]
        if "level" in cell:
            res["level"] = cell["level"]
        if "omega_dps" in cell:
            res["omega_dps"] = float(cell["omega_dps"])
        if "plates" in cell:
            res["plates"] = int(cell["plates"])
        if "tag" in cell:
            res["tag"] = cell["tag"]
    return results


# ---------------------------------------------------------------------------
# 汇总与表格
# ---------------------------------------------------------------------------
_AGG_METRICS = ("hit_rate_touch", "hit_rate_strict", "cep50_mm", "cep90_mm",
                "det_rate", "det_rate_inview", "in_fov_ratio", "pose_rate",
                "mean_latency_ms", "shots", "opportunity_util")


def aggregate_results(results: Sequence[dict],
                      keys: Sequence[str] = ("motion", "distance_m", "plate")) -> list[dict]:
    """按 keys 聚合多个 seed：报均值±std + 池化命中率 + 总发数/命中数。"""
    groups: dict = {}
    for r in results:
        k = tuple(r.get(key) for key in keys)
        groups.setdefault(k, []).append(r)
    rows = []
    for k, rs in groups.items():
        row = {key: val for key, val in zip(keys, k)}
        row["n_seeds"] = len(rs)
        row["shots_total"] = int(sum(x["shots"] for x in rs))
        row["hits_touch_total"] = int(sum(x["hits_touch"] for x in rs))
        row["hits_strict_total"] = int(sum(x["hits_strict"] for x in rs))
        pooled = _pct_ratio(row["hits_touch_total"], row["shots_total"])
        row["hit_rate_touch_pooled"] = _r(pooled, 4)
        row["hit_rate_strict_pooled"] = _r(_pct_ratio(row["hits_strict_total"],
                                                      row["shots_total"]), 4)
        ci = wilson_ci(row["hits_touch_total"], row["shots_total"])
        row["ci95_touch_pooled"] = [_r(ci[0], 4), _r(ci[1], 4)]
        for m in _AGG_METRICS:
            vals = [float(x.get(m) or 0.0) for x in rs]
            row[m + "_mean"] = _r(sum(vals) / len(vals), 4)
            row[m + "_std"] = _r(_std(vals), 4)
        if any("det_per_frame" in x for x in rs):
            # 多板专用：每帧检出板数（帧口径 det_rate 的分母是帧，分子是“至少一板检出”的帧）
            vals = [float(x.get("det_per_frame") or 0.0) for x in rs]
            row["det_per_frame_mean"] = _r(sum(vals) / len(vals), 4)
            row["det_per_frame_std"] = _r(_std(vals), 4)
        # 失败归因池化（跨 seed 求和）：报告“4 板 vs 单板”对照表用
        fc: dict = {}
        for x in rs:
            for k, v in (x.get("failure_counts") or {}).items():
                fc[k] = int(fc.get(k, 0)) + int(v)
        row["failure_counts"] = fc
        if any("hit_plate_counts" in x for x in rs):
            hp: dict = {}
            for x in rs:
                for k, v in (x.get("hit_plate_counts") or {}).items():
                    hp[str(k)] = int(hp.get(str(k), 0)) + int(v)
            row["hit_plate_counts"] = hp
        rows.append(row)
    return rows


def _fmt_metric(row, key, nd=3):
    m = row.get(key + "_mean")
    s = row.get(key + "_std")
    if m is None:
        return "—"
    if s is None:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f}±{s:.{nd}f}"


def aggregate_markdown(rows: Sequence[dict], keys: Sequence[str] = ("motion", "distance_m", "plate"),
                       title: str = "", kind: str = "") -> str:
    """人读的 markdown 汇总表（所有列都标 sim）。"""
    head = [k for k in keys] + ["发数", "hit_touch(sim)", "95%CI(sim)", "hit_strict(sim)",
                                "CEP90 mm(sim)", "det_rate(sim)", "det_rate_inview(sim)",
                                "in_fov_ratio(sim)", "pose_rate(sim)"]
    lines = []
    if title:
        lines.append(f"### {title}")
    if kind:
        lines.append(f"- 矩阵：`{kind}`；所有数字 = **sim**（纯软件仿真，非实弹）")
    lines.append("| " + " | ".join(str(h) for h in head) + " |")
    lines.append("|" + "|".join(["---"] * len(head)) + "|")
    for row in rows:
        ci = row.get("ci95_touch_pooled") or [0, 0]
        cells = [str(row.get(k)) for k in keys]
        cells += [
            str(row.get("shots_total", 0)),
            f"{row.get('hit_rate_touch_pooled', 0.0):.3f}",
            f"[{ci[0]:.2f},{ci[1]:.2f}]",
            f"{row.get('hit_rate_strict_pooled', 0.0):.3f}",
            f"{row.get('cep90_mm_mean', 0.0):.1f}",
            f"{row.get('det_rate_mean', 0.0):.3f}",
            f"{row.get('det_rate_inview_mean', 0.0):.3f}",
            f"{row.get('in_fov_ratio_mean', 0.0):.3f}",
            f"{row.get('pose_rate_mean', 0.0):.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def aggregate_csv(rows: Sequence[dict], keys: Sequence[str] = ("motion", "distance_m", "plate")) -> str:
    """CSV 文本（首行表头；数值为 sim）。"""
    cols = list(keys) + ["n_seeds", "shots_total", "hits_touch_total", "hits_strict_total",
                         "hit_rate_touch_pooled", "hit_rate_strict_pooled",
                         "cep50_mm_mean", "cep90_mm_mean", "det_rate_mean",
                         "det_rate_inview_mean", "in_fov_ratio_mean", "pose_rate_mean",
                         "mean_latency_ms_mean"]
    lines = [",".join(cols)]
    for row in rows:
        vals = []
        for c in cols:
            v = row.get(c)
            if isinstance(v, float):
                vals.append(f"{v:.6g}")
            else:
                vals.append("" if v is None else str(v))
        lines.append(",".join(vals))
    return "\n".join(lines) + "\n"


def scenario_result_csv(results: Sequence[dict]) -> str:
    """逐场景 CSV（每行一个 seed 场景）。"""
    cols = ["cell_label", "scenario", "motion", "distance_m", "plate", "seed",
            "shots", "hits_touch", "hits_strict", "hit_rate_touch", "hit_rate_strict",
            "ci95_low", "ci95_high", "cep50_mm", "cep90_mm", "det_rate", "det_rate_inview",
            "in_fov_ratio", "pose_rate", "mean_latency_ms", "shots_to_first_hit",
            "opportunity_util", "failure_counts"]
    lines = [",".join(cols)]
    for r in results:
        ci = r.get("ci95_touch") or [0, 0]
        row = [r.get("cell_label", ""), r.get("scenario", ""), r.get("motion", ""),
               r.get("distance_m", ""), r.get("plate", ""), r.get("seed", ""),
               r.get("shots", 0), r.get("hits_touch", 0), r.get("hits_strict", 0),
               r.get("hit_rate_touch", 0), r.get("hit_rate_strict", 0),
               ci[0], ci[1], r.get("cep50_mm", 0), r.get("cep90_mm", 0),
               r.get("det_rate", 0), r.get("det_rate_inview", 0),
               r.get("in_fov_ratio", 0), r.get("pose_rate", 0),
               r.get("mean_latency_ms", 0), r.get("shots_to_first_hit", ""),
               r.get("opportunity_util", 0),
               json.dumps(r.get("failure_counts", {}), ensure_ascii=False)]
        lines.append(",".join(str(x) for x in row))
    return "\n".join(lines) + "\n"


def bottleneck_ranking(results: Sequence[dict]) -> list[dict]:
    """按“失败原因/单因素修复数”统计瓶颈（所有场景的失弹汇总）。"""
    fail: dict = {}
    fix: dict = {}
    n_miss = 0
    for r in results:
        for k, v in (r.get("failure_counts") or {}).items():
            fail[k] = fail.get(k, 0) + int(v)
            n_miss += int(v)
        for k, v in (r.get("failure_fix_repairs") or {}).items():
            fix[k] = fix.get(k, 0) + int(v)
    rows = []
    for k, v in sorted(fail.items(), key=lambda kv: -kv[1]):
        rows.append({"原因分类": k, "失弹数": v,
                     "占失弹比例": _r(100.0 * v / n_miss if n_miss else 0.0, 1),
                     "单因素可修复数": fix.get(k, 0),
                     "说明": {
                         "quantize": "拆掉 10 Hz 发弹量化后命中（量化时序误差）",
                         "latency": "用最后下发指令角替代实际角后命中（云台跟踪滞后）",
                         "aim_err": "拆掉弹道/瞄准散布后命中",
                         "motion": "用真值未来位置理想瞄准后命中（预测/机动误差）",
                         "spin": "目标旋转（板心圆周运动）导致的预测误差（真值理想可中）",
                     }.get(k, "")})
    for k, v in fix.items():
        if k in ("motion_or_spin",) and k not in fail:
            pass
    # “motion_or_spin” 归并计数换算成 motion/spin 前的人读行
    mos = fix.get("motion_or_spin")
    if mos is not None:
        rows.append({"原因分类": "motion_or_spin(合计)", "失弹数": mos,
                     "占失弹比例": _r(100.0 * mos / n_miss if n_miss else 0.0, 1),
                     "单因素可修复数": mos,
                     "说明": "真值未来理想瞄准可命中（motion+spin 合计）"})
    return rows
