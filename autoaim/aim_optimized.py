"""联盟赛 42 mm 命中率优化控制器 —— ``OptimizedController``（纯计算，无硬件依赖）。

定位
----
本模块是 ``docs/plan/LEAGUE_OPTIMIZATION_SPEC.md`` 的 O1–O5 实现，只做“观测 → 瞄准/开火”
这一层的**预测、选板与门控**；不修改 PnP/Tracker/Predictor/Planner/FireGate/弹道/命中判定，
不读取任何真值（只吃 ``Pose`` 观测、``GimbalState`` 反馈与 MCU 时钟 ``now``）。

与 ``league_sim`` 的接口
------------------------
实现 ``league_sim.AimController`` 协议::

    update(pose: Pose | None, state: GimbalState, now: float,
           world_hint: dict | None = None) -> AimCommand

并额外提供仿真引擎会读取的诊断属性（与 ``FireControlController`` 同名）：
``last_aim`` / ``last_track`` / ``last_decision`` / ``last_aligned`` /
``last_first_ready`` / ``calc_ticks`` / ``reacquires`` / ``id_switches`` /
``control_hz`` / ``gate`` / ``planner``。

五个可独立消融的优化件（``ablate={"o1",...}`` 表示**关闭**该项）
------------------------------------------------------------------
- **O1 冲击时刻预测/延迟补偿**：把瞄准解算到弹丸真正“出膛 + 飞到板面”的时刻
  ``t_impact = t_fire + ToF``，其中 ``t_fire = ceil((now + pre_fire + launch_delay)/10Hz)*10Hz``；
  开火后**锁定 impact 时刻**（commit），在出膛前的剩余 ~0.29 s 内继续用最新观测修正
  *同一时刻* 的预测（而不是让瞄准点随指令时刻往前跑）。未开火时用一个**连续**的
  ``now + pre_fire + launch_delay + 10Hz/2 + ToF`` 作预瞄准，避免 10 Hz 量化台阶
  被云台速度前馈放大成过冲。
- **O2 视场/锁定保持**：观测中断时按运动模型 coast（而不是立刻冻结瞄准）、
  大跳变/换板时的软重捕、指令变化率限幅（抑制 GimbalSim 速度前馈对阶跃指令的过冲）。
  目标不可见时**不开火**（安全），但瞄准会继续外推以缩短重捕时间。
- **O3 小陀螺相位模型**：对最近板心观测做**圆拟合**（圆心/R/ω/相位，稳健最小二乘），
  预测 impact 时刻的板心与板面法向；只在“impact 时板面朝前（法向点积 > 阈值）”时开火；
  圆拟合不可信（直线/残差大/角速度越界）时自动退回 CA 笛卡尔预测。
- **O4 ImpactGate**：用“impact 时刻预测脱靶量 (u,v mm)”与“半板 + 弹丸半径”**同口径**
  比较决定开火（替代固定 at_target 角容差），并叠加“预测修订量（40 ms 内同一 impact
  时刻的预测变化）”作为机动瞬态/外推发散的拒发判据；安全链仍走 ``safety.FireGate``。
- **O5 弹道标定口径**：由预测 3D 位置反解出膛俯仰（“水平距离 + 弹道下坠”而不是
  “视线角 + 2D 弹道表”近似），并对相机-转轴外参（弹从转轴出膛）做一致性修正。

运动模型（所有 B1+ 共用）
------------------------
每个角度通道（yaw/pitch）用 **CA（匀加速）卡尔曼滤波**：状态 ``[角度, 角速度, 角加速度]``，
连续白噪声 jerk 过程噪声 + 马氏门限软更新（大残差时膨胀量测噪声而不是直接判丢）。
距离通道单独用一个小过程噪声的 CA-KF（PnP 距离噪声远大于角度噪声，混在一起会把
弹道俯仰带偏）。静止/低速时加速度估计自然收敛到 0（不需要显式退化分支）。

确定性
------
只用观测时间戳 + 纯浮点运算，无随机数、无 wall clock；同一 seed/同一观测序列输出逐位一致。

**所有输出都是 sim 值，不冒充实弹。**
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np

from .planner import Planner
from .safety import FireGate, GateDecision
from .types import AimCommand, GimbalState, Pose

# 42.5 mm 弹丸半径（与 league_sim.BULLET_RADIUS_M 同口径；命中判据 = 板面矩形膨胀该半径）
BULLET_RADIUS_M = 0.02125

#: 可消融项（CLI ``--ablate o1,o2,...`` / 报告 B0–B5 使用）
ABLATION_ITEMS = ("o1", "o2", "o3", "o4", "o5")

#: 消融档位 B0–B5（B0 = 既有 FireControlController，不经过本模块；B1..B5 = 累加 O1..O5）
ABLATION_LEVELS = {
    "B0": ("fire", frozenset(ABLATION_ITEMS)),
    "B1": ("optimized", frozenset(("o2", "o3", "o4", "o5"))),
    "B2": ("optimized", frozenset(("o3", "o4", "o5"))),
    "B3": ("optimized", frozenset(("o4", "o5"))),
    "B4": ("optimized", frozenset(("o5",))),
    "B5": ("optimized", frozenset()),
}
#: 诊断档：只开“共用运动模型”，O1–O5 全关（用于把“估计器收益”和“O1 收益”拆开）
ABLATION_LEVELS["Bcore"] = ("optimized", frozenset(ABLATION_ITEMS))

_EPS = 1e-9


# ---------------------------------------------------------------------------
# 小工具（纯函数，可单测）
# ---------------------------------------------------------------------------
def fire_schedule(now: float, pre_fire_s: float, launch_delay_s: float,
                  quantize_s: float) -> tuple[float, float]:
    """开火决策时刻 → (t_launch, t_fire)。

    ``t_launch`` = 决策 + pre_fire + launch_delay；``t_fire`` = 对齐到 10 Hz 网格的出膛时刻
    （与 ``league_sim.LeagueSimulator._schedule_shot`` 完全同口径：向上取整到 q 的整数倍）。
    """
    t_launch = float(now) + float(pre_fire_s) + float(launch_delay_s)
    q = float(quantize_s)
    if q > _EPS:
        t_fire = math.ceil(t_launch / q - 1e-9) * q
    else:
        t_fire = t_launch
    return t_launch, t_fire


def aim_basis(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """瞄准角 → 单位方向（与 league_sim.aim_basis / PnP 同一套约定）。

    世界系 x 右、y 前、z 上；``aim_yaw = atan2(-x, y)``（+ 向左）、``aim_pitch``（+ 抬高）。
    """
    y = math.radians(float(yaw_deg))
    p = math.radians(float(pitch_deg))
    return np.array([-math.cos(p) * math.sin(y), math.cos(p) * math.cos(y), math.sin(p)],
                    float)


def reconstruct_position(yaw_deg: float, pitch_deg: float, distance_m: float,
                         pivot: np.ndarray, cam_offset_m: float) -> np.ndarray:
    """观测 (视线角, PnP 距离) → 板心世界坐标（转轴为原点）。

    相机在转轴前方 ``cam_offset_m``（外参 t 的模长），PnP 距离是**相机→板心**；
    跟踪正常时相机光轴≈视线，故 ``p = pivot + (d + cam_offset)·dir(yaw,pitch)``
    （无噪声回环验证：误差 < 1 mm，见 ``tests/test_aim_optimized.py``）。
    """
    return np.asarray(pivot, float) + (float(distance_m) + float(cam_offset_m)) * aim_basis(
        yaw_deg, pitch_deg)


def solve_launch_angles(target_pos: np.ndarray, pivot: np.ndarray,
                        ballistic, bias_yaw_deg: float = 0.0,
                        bias_pitch_deg: float = 0.0,
                        exact: bool = False) -> tuple[float, float, float]:
    """预测板心位置 → 出膛角 ``(yaw_deg, pitch_deg, tof_s)``。

    ``exact=False``（基线口径）：``pitch = 视线俯仰 + 2D 弹道表俯仰``；
    ``exact=True``（O5）：用“水平距离 + 下坠量”反解俯仰 ``atan2(Δz + drop, dh)``，
    其中 ``drop = dh·tan(弹道表俯仰(dh))``，且弹道表按**水平距离**求解。
    返回的出膛角含 Planner 偏置补偿（与基线 FireControlController 同口径，保证对比公平）。
    """
    rel = np.asarray(target_pos, float) - np.asarray(pivot, float)
    dh = float(math.hypot(rel[0], rel[1]))
    dh = max(0.5, dh)
    d3 = float(np.linalg.norm(rel))
    d3 = max(0.5, d3)
    yaw = math.degrees(math.atan2(-rel[0], rel[1]))
    if exact:
        traj = ballistic.solve(dh)
        drop = dh * math.tan(math.radians(traj.pitch_deg))
        pitch = math.degrees(math.atan2(float(rel[2]) + drop, dh))
        tof = float(traj.flight_s)
    else:
        traj = ballistic.solve(d3)
        pitch = math.degrees(math.atan2(float(rel[2]), dh)) + float(traj.pitch_deg)
        tof = float(traj.flight_s)
    return (yaw + float(bias_yaw_deg), pitch + float(bias_pitch_deg), tof)


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
@dataclass
class OptParams:
    """OptimizedController 的全部可调参数（默认值在 sim 上标定，见报告 §2）。"""

    # --- 共用运动模型（O1 开启时 = CA-KF；O1 关闭时退化为 CV-KF） ---
    q_yaw: float = 1.0e4              # yaw 通道 jerk 过程噪声 deg²/s⁵（CA）
    q_pitch: float = 1.0e3            # pitch 通道（心高度不变 → pitch 比 yaw 平滑得多）
    q_yaw_cv: float = 1.5e3            # O1 关闭时的 CV 过程噪声
    q_pitch_cv: float = 3.0e2
    dist_window_s: float = 0.50        # 距离通道线性滑窗长度 s（距离是慢变量，别用二阶外推）
    max_dist_rate_mps: float = 3.0     # 距离速率物理上限 m/s
    r_tiers: tuple = ((3.0, 0.16), (6.0, 0.24), (1.0e9, 0.34))   # 角度量测噪声 deg
    r_dist_tiers: tuple = ((3.0, 0.035), (6.0, 0.055), (1.0e9, 0.08))
    nis_gate: float = 25.0            # 马氏门限（软更新：超限时膨胀 R，不丢观测）
    hard_jump_deg: float = 6.0        # 单帧角度跳变超过该值视为换板/重捕（O2：软重捕）
    max_accel_yaw_dps2: float = 120.0
    max_accel_pitch_dps2: float = 40.0
    max_accel_dist_mps2: float = 4.0
    min_obs_for_fire: int = 4         # 至少 N 个观测才允许开火
    # 目标运动物理上界（机器人底盘量级，不是真值）：用于 KF 状态限幅
    max_target_speed_mps: float = 3.5
    max_target_accel_mps2: float = 3.0

    # --- O1 冲击时刻预测 ---
    commit: bool = True                  # 开火后锁定 impact 时刻并平滑过渡（False=纯连续跟踪口径）
    commit_ramp_rate_dps: float = 60.0   # 预留：ramp 速率上限（当前用 smoothstep 规划）

    # --- O2 视场/锁定保持 ---
    pose_timeout_s: float = 0.15      # 超过该时长无新观测 → 硬丢锁（不开火）
    coast_max_s: float = 0.50         # coast 上限（瞄准继续外推，超过则冻结）
    fov_guard: bool = True            # 前置量钳制：保证当前目标仍在视场内（关键！）
    fov_margin_deg: float = 0.6       # 距视场边的安全裕度
    max_cmd_rate_dps: float = 90.0    # 指令角变化率限幅（抑制云台前馈过冲）
    reacquire_jump_deg: float = 5.0

    # --- O3 小陀螺相位模型 ---
    spin_window_s: float = 1.60       # 相位拟合观测窗（覆盖一个可见窗口的相位弧）
    spin_min_samples: int = 8
    spin_min_arc_deg: float = 60.0    # 相位覆盖（太小无法区分圆与直线）
    spin_min_span_s: float = 0.90     # 观测窗最小时间跨度（更短无法区分“短弧”与直线机动）
    spin_radius_prior_m: float = 0.35  # 板心圆半径物理先验（装甲半径量级，不是真值）
    spin_resid_deg: float = 0.35       # 角度域拟合残差 RMS 上限（deg；机动轨迹会被拒）
    spin_resid_dist_m: float = 0.12    # 距离域拟合残差 RMS 上限（m；防“直线机动被拟合为圆周”）
    spin_ang_sigma_deg: float = 0.15   # 角度量测噪声（权重/归一化用）
    spin_dist_sigma_m: float = 0.08    # 距离量测噪声（权重/归一化用）
    spin_fit_iters: int = 6            # 高斯-牛顿迭代上限
    spin_fit_period_s: float = 0.16     # 相位拟合周期（6.25 Hz，与 25 Hz 控制解耦）
    spin_omega_min_dps: float = 50.0   # 整机角速度合法区间
    spin_omega_max_dps: float = 400.0
    facing_min: float = 0.35          # impact 时刻板面法向与“指向射手”方向的最小点积
    facing_ok_margin: float = 0.02
    # --- 单板旋转靶（测试规章 3 m / >0.4 rps 小装甲 10 发）专用（默认关，保持既有结果逐位不变）---
    # 单板可见窗口短（~0.8 s），旧 spin_min_span_s=0.90 永远无法锁相；缩短到可见弧内可用后，
    # 再用 phase_ready_for_fire 强制“相位未锁定不开火”，避免退回 CA 盲打（spin 失弹）。
    spin_min_span_s_fast: float = 0.35
    spin_min_arc_deg_fast: float = 50.0
    phase_ready_for_fire: bool = False  # 单板旋转：相位模型未就绪时不开火（默认 False=旧行为）
    gate_actual_state: bool = False     # True=ImpactGate 用云台真实反馈 residual 判到位
    gate_track_full_weight: bool = False  # True=实际状态残差不打 (1-frac) 折扣
    phase_max_age_s: float = 1.2        # 相位锁相后允许 coast 的最大无观测时长 s
    # --- O3 多板小陀螺（4 板 90° 等分；LEAGUE_SPIN4_SPEC §1/§2） ---
    spin4_omega_min_dps: float = 60.0     # 4 板：真实小陀螺 60–150 rpm（360–900 °/s）
    spin4_omega_max_dps: float = 1100.0   # ω 合法上界（覆盖 900 °/s + 裕量）
    spin4_facing_min: float = 0.5         # cos(60°)：impact 时刻所选板必须正对射手（可配）
    spin4_window_s: float = 1.60          # 相位拟合观测窗（多板可略长，ω 估计更稳）
    spin4_min_span_s: float = 0.20        # 多板最小观测跨度（4 重对称 × 圆周 → 0.2 s 即可锁相）
    spin4_grid_step_dps: float = 30.0     # 粗网格 ω 搜索步长（±1100 → 75 个候选）
    spin4_dist_sigma_m: float = 1.50      # 多板距离量测噪声尺度（5–7 m 小装甲 PnP 距离噪声 ~0.3–0.5 m；弱约束）
    spin4_resid_dist_m: float = 1.20      # 多板距离残差上限（仅作“非圆周”粗校验，不卡角度拟合）
    spin4_commit_margin_s: float = 0.012  # 多板 commit ramp 结束提前量（出膛前保持恒定解的时长）
    spin4_commit_kp: float = 1.0          # 多板 commit 位置反馈增益（抑制云台速度前馈过冲）

    # --- O4 ImpactGate ---
    gate_margin: float = 0.85         # 预测脱靶量相对（半板 + 弹丸半径）的裕度系数
    gate_rev_gain: float = 1.5        # 预测修订量 → 等效脱靶角增益
    gate_rev_floor_deg: float = 0.05  # 修订量下限（数值噪声）
    gate_rev_ema: float = 0.5         # 修订量 EMA 权重
    gate_max_axis_ratio: float = 1.0   # 预留：脱靶椭圆 vs 板面矩形（1.0=矩形）

    # --- O5 弹道标定口径 ---
    exact_ballistic: bool = True

    # --- 通用 ---
    settle_tau_s: float = 0.05        # 云台一阶到位时间常数（预测出膛时刻指向用）
    max_iterations: int = 3
    converge_s: float = 1.0e-3


# ---------------------------------------------------------------------------
# CA 卡尔曼滤波（逐通道）
# ---------------------------------------------------------------------------
class AxisKalman:
    """单通道匀加速卡尔曼（状态 = 角度/角速度/角加速度），带马氏软门限。

    - 过程噪声：连续白噪声 jerk（``Q = q·∫``），``q`` 越大越“信观测/机动”。
    - 量测噪声：``r``（deg 或 m），大残差时按 ``nis/nis_gate`` 膨胀而不是丢弃观测
      （真实系统丢观测会让协方差永久不增长，见 ``predictor._Axis`` 的重捕问题）。
    - 加速度状态限幅（物理上限，防噪声发散）。
    - **纯标量实现**（3×3 展开）：仿真里每控制拍要预测 ~9 次，numpy 3×3 的开销比
      算术本身大一个量级（实测单场景从 2.6 s 降到 <1.2 s）。

    单位：角度通道 deg / deg·s⁻¹ / deg·s⁻²；距离通道 m。
    """

    __slots__ = ("q", "r", "nis_gate", "max_accel", "max_rate", "x", "P", "t",
                 "updates", "rejects", "nis_ema")

    def __init__(self, q: float, r: float, nis_gate: float = 25.0,
                 max_accel: float = 1e9, max_rate: float = 1e9):
        self.q = float(q)
        self.r = float(r)
        self.nis_gate = float(nis_gate)
        self.max_accel = float(max_accel)
        self.max_rate = float(max_rate)
        self.x = None          # [angle, rate, accel]（Python list，标量运算）
        self.P = None          # [p00,p01,p02,p11,p12,p22]（对称展开）
        self.t = None
        self.updates = 0
        self.rejects = 0
        self.nis_ema = 1.0

    # ---- 基础 ----
    def set_measurement_noise(self, r: float):
        self.r = max(1e-6, float(r))

    def set_limits(self, max_rate: float, max_accel: float):
        """按当前距离设置物理限幅（目标线速度/线加速度上限 → 角度域）。"""
        self.max_rate = max(0.5, float(max_rate))
        self.max_accel = max(0.5, float(max_accel))

    def reset(self):
        self.x = None
        self.P = None
        self.t = None
        self.updates = 0
        self.rejects = 0
        self.nis_ema = 1.0

    @property
    def ok(self) -> bool:
        return self.x is not None

    def _clamp_state(self):
        """物理限幅：角速度/角加速度不超过“目标线速度/线加速度上限 ÷ 距离”。"""
        v = self.x[1]
        if v > self.max_rate:
            self.x[1] = self.max_rate
        elif v < -self.max_rate:
            self.x[1] = -self.max_rate
        a = self.x[2]
        if a > self.max_accel:
            self.x[2] = self.max_accel
        elif a < -self.max_accel:
            self.x[2] = -self.max_accel

    def _init(self, z: float, t: float):
        self.x = [float(z), 0.0, 0.0]
        p00 = self.r * self.r
        p11 = max(4.0, (2.0 * self.r) ** 2)
        p22 = max(400.0, (40.0 * self.r) ** 2)
        self.P = [p00, 0.0, 0.0, p11, 0.0, p22]
        self.t = float(t)

    def _propagate(self, dt: float):
        """x_{k+1} = F x；P_{k+1} = F P Fᵀ + Q（全部标量）。"""
        x0, x1, x2 = self.x
        dt2 = dt * dt
        s = 0.5 * dt2
        nx0 = x0 + dt * x1 + s * x2
        nx1 = x1 + dt * x2
        p00, p01, p02, p11, p12, p22 = self.P
        # F P
        f00 = p00 + dt * p01 + s * p02
        f01 = p01 + dt * p11 + s * p12
        f02 = p02 + dt * p12 + s * p22
        f10 = p01 + dt * p02
        f11 = p11 + dt * p12
        f12 = p12 + dt * p22
        # (F P) Fᵀ + Q
        q = self.q
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        dt5 = dt4 * dt
        n00 = f00 + dt * f01 + s * f02 + q * dt5 / 20.0
        n01 = f01 + dt * f02 + q * dt4 / 8.0
        n02 = f02 + q * dt3 / 6.0
        n11 = f11 + dt * f12 + q * dt3 / 3.0
        n12 = f12 + q * dt2 / 2.0
        n22 = p22 + q * dt
        self.x = [nx0, nx1, x2]
        self.P = [n00, n01, n02, n11, n12, n22]

    def update(self, t: float, z: float) -> bool:
        """量测更新；返回是否被接受（软门限下总能返回 True；硬跳变由调用方判断）。"""
        if not (_finite(t) and _finite(z)):
            return False
        t = float(t)
        z = float(z)
        if self.x is None or self.t is None:
            self._init(z, t)
            self.updates += 1
            return True
        dt = t - self.t
        if dt <= 0.0:
            self.x[0] += 0.2 * (z - self.x[0])
            return False
        # 第二个观测到达时用差分**热启动**速度（避免 CA-KF 从 v=0 起步时把前几帧
        # 当成噪声/机动，外推出离群提前角 → 云台被带出视场、形成失锁死锁）
        if self.updates == 1 and dt <= 0.25:
            v0 = (z - self.x[0]) / dt
            if _finite(v0):
                v0 = max(-self.max_rate, min(self.max_rate, v0))
                self.x = [z, v0, 0.0]
                sv = max(3.0 * self.r / dt, 1.0)
                self.P = [self.r * self.r, 0.0, 0.0, sv * sv, 0.0,
                          max(self.max_accel, 10.0) ** 2]
                self.t = t
                self.updates += 1
                self._clamp_state()
                return True
        self._propagate(dt)
        p00, p01, p02, p11, p12, p22 = self.P
        S = p00 + self.r * self.r
        innov = z - self.x[0]
        nis = innov * innov / max(S, 1e-12)
        if nis > self.nis_gate:
            self.rejects += 1
            S = S * min(nis / self.nis_gate, 1.0e4)
        S = max(S, 1e-12)
        k0, k1, k2 = p00 / S, p01 / S, p02 / S
        self.x = [self.x[0] + k0 * innov, self.x[1] + k1 * innov,
                  self.x[2] + k2 * innov]
        self.P = [p00 - k0 * p00, p01 - k0 * p01, p02 - k0 * p02,
                  p11 - k1 * p01, p12 - k1 * p02, p22 - k2 * p02]
        self.t = t
        self._clamp_state()
        self.nis_ema = 0.8 * self.nis_ema + 0.2 * min(nis, 100.0)
        self.updates += 1
        return True

    def predict(self, tq: float) -> dict:
        return self.predict_from(self.snapshot(), tq)

    def snapshot(self) -> tuple:
        if self.x is None:
            return (None, None, None)
        return (self.t, list(self.x), list(self.P))

    def predict_from(self, snap: tuple, tq: float) -> dict:
        out = {"valid": False, "z": 0.0, "rate": 0.0, "accel": 0.0,
               "sigma": 0.0, "sigma_a": 0.0}
        if snap is None or snap[0] is None:
            return out
        t, x, P = snap
        if t is None or x is None:
            return out
        dt = float(tq) - float(t)
        dt2 = dt * dt
        s = 0.5 * dt2
        x0, x1, x2 = x
        out["valid"] = True
        out["z"] = x0 + dt * x1 + s * x2
        out["rate"] = x1 + dt * x2
        out["accel"] = x2
        p00, p01, p02, p11, p12, p22 = P
        f00 = p00 + dt * p01 + s * p02
        f01 = p01 + dt * p11 + s * p12
        f02 = p02 + dt * p12 + s * p22
        q = self.q
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        dt5 = dt4 * dt
        n00 = f00 + dt * f01 + s * f02 + q * dt5 / 20.0
        n22 = p22 + q * dt
        out["sigma"] = math.sqrt(max(0.0, n00))
        out["sigma_a"] = math.sqrt(max(0.0, n22))
        for k in ("z", "rate", "accel", "sigma", "sigma_a"):
            if not _finite(out[k]):
                out["valid"] = False
        return out


# ---------------------------------------------------------------------------
# 距离滤波（PnP 距离噪声远大于角度噪声：绝不能用 CA 外推，否则弹道俯仰会飞）
# ---------------------------------------------------------------------------
class DistanceFilter:
    """板心距离（相机→板心）的稳健滑窗线性拟合 + 物理限幅。

    为什么单独做：PnP 距离噪声在 5–7 m 有 30–60 mm 量级，而弹道俯仰对距离的灵敏度
    约 1.3°/m（5 m 档）→ 距离外推一旦发散（CA/二阶）就会把 pitch 指令带到几度~几十度，
    云台直接把目标带出视场。距离通道本质是“慢变量”，用线性滑窗 + 速率限幅最稳。

    接口与 ``AxisKalman`` 的预测字典对齐（accel/sigma_a 恒为 0）。
    """

    __slots__ = ("window_s", "max_rate", "max_samples", "r", "_t", "_z", "updates",
                 "_dirty", "_fit_tref", "_fit_value", "_fit_rate", "_fit_n")

    def __init__(self, window_s: float = 0.5, max_rate: float = 3.0,
                 max_samples: int = 48, r: float = 0.05):
        self.window_s = float(window_s)
        self.max_rate = float(max_rate)
        self.max_samples = int(max_samples)
        self.r = float(r)
        self._t: list = []
        self._z: list = []
        self.updates = 0
        self._dirty = True
        self._fit_tref = None
        self._fit_value = 0.0
        self._fit_rate = 0.0
        self._fit_n = 0

    def reset(self):
        self._t = []
        self._z = []
        self.updates = 0
        self._dirty = True
        self._fit_tref = None
        self._fit_value = 0.0
        self._fit_rate = 0.0
        self._fit_n = 0

    def set_measurement_noise(self, r: float):
        self.r = max(1e-4, float(r))

    def set_limits(self, max_rate: float, max_accel: float):
        self.max_rate = max(0.2, float(max_rate))

    def add(self, t: float, z: float):
        if not (_finite(t) and _finite(z)):
            return
        self._t.append(float(t))
        self._z.append(float(z))
        win = self.window_s
        while len(self._t) > self.max_samples or (self._t and self._t[-1] - self._t[0] > win):
            self._t.pop(0)
            self._z.pop(0)
        self.updates += 1
        self._dirty = True

    def snapshot(self) -> tuple:
        """快照 = 当前拟合结果（(tref, value, rate, n)）；predict 为 O(1) 求值。"""
        self._refit()
        return (self._fit_tref, self._fit_value, self._fit_rate, self._fit_n)

    def predict(self, tq: float) -> dict:
        return self.predict_from(self.snapshot(), tq)

    def predict_from(self, snap: tuple, tq: float) -> dict:
        out = {"valid": False, "z": 0.0, "rate": 0.0, "accel": 0.0,
               "sigma": 0.0, "sigma_a": 0.0}
        if not snap or snap[0] is None:
            return out
        tref, value, rate, n = snap
        z_pred = float(value) + float(rate) * (float(tq) - float(tref))
        out.update(valid=True, z=float(max(0.5, min(30.0, z_pred))), rate=float(rate),
                   sigma=float(max(self.r / math.sqrt(max(1, int(n))), 1e-4)),
                   sigma_a=0.0)
        return out

    def _refit(self) -> None:
        """在 add 后/慢路径重拟合一次（O(n)，n≤48）；predict 只做线性求值。"""
        if self._dirty is False:
            return
        self._dirty = False
        n = len(self._t)
        if n == 0:
            self._fit_tref, self._fit_value, self._fit_rate, self._fit_n = None, 0.0, 0.0, 0
            return
        if n == 1:
            self._fit_tref = float(self._t[-1])
            self._fit_value = float(self._z[-1])
            self._fit_rate = 0.0
            self._fit_n = 1
            return
        t = np.asarray(self._t, float)
        z = np.asarray(self._z, float)
        tref = float(t[-1])
        span = float(max(t[-1] - t[0], 1e-3))
        u = (t - tref) / span
        A = np.stack([u, np.ones_like(u)], axis=1)
        w = np.ones_like(u)
        coef = np.array([0.0, float(np.median(z))])
        for _ in range(2):
            try:
                coef, *_ = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)
            except np.linalg.LinAlgError:       # pragma: no cover
                break
            resid = z - A @ coef
            sscale = 1.4826 * float(np.median(np.abs(resid))) + 1e-6
            w = 1.0 / (1.0 + (resid / (2.5 * sscale)) ** 2)
        rate = float(coef[0]) / span
        rate = max(-self.max_rate, min(self.max_rate, rate))
        self._fit_tref = tref
        self._fit_value = float(coef[1])
        self._fit_rate = rate
        self._fit_n = n


# ---------------------------------------------------------------------------
# O3：小陀螺相位估计（圆拟合）
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# O3：小陀螺相位估计（角度域圆周模型 + R 物理先验）
# ---------------------------------------------------------------------------
@dataclass
class PhaseEstimate:
    """整机旋转（小陀螺）的相位估计结果。

    模型：机器人中心 ``c=(cx, cy)``（水平面），板心绕 c 以半径 ``R`` 旋转：
    ``phi(t) = phi0 + omega*(t - tref)``，``p(t) = c + R*(cos phi, sin phi)``；
    板面法向 = 径向朝外单位向量。``R`` 用目标物理先验（英雄/哨兵装甲半径 ~0.35 m），
    其余 (cx, cy, phi0, omega) 全部从**角度观测**估计。
    """

    ok: bool = False
    cx: float = 0.0
    cy: float = 0.0
    radius_m: float = 0.35
    z_m: float = 0.30
    omega_dps: float = 0.0
    phi_rad: float = 0.0
    t_ref: float = 0.0
    resid_deg: float = 0.0        # 角度域拟合残差 RMS（deg）
    resid_dist_m: float = 0.0     # 距离域拟合残差 RMS（m）
    arc_deg: float = 0.0          # 窗口内相位覆盖（deg）
    n: int = 0
    n_plates: int = 1             # 1=单板（既有）；>1=多板 90° 等分（4 板小陀螺）

    def phase_at(self, t: float) -> float:
        return self.phi_rad + math.radians(self.omega_dps) * (float(t) - self.t_ref)

    def predict_center(self, t: float) -> np.ndarray:
        phi = self.phase_at(t)
        return np.array([self.cx + self.radius_m * math.cos(phi),
                         self.cy + self.radius_m * math.sin(phi), self.z_m], float)

    def predict_normal(self, t: float) -> np.ndarray:
        phi = self.phase_at(t)
        return np.array([math.cos(phi), math.sin(phi), 0.0], float)

    def candidates_at(self, t: float):
        """多板：t 时刻全部板候选 ``[(k, center(3,), normal(3,)), ...]``（k=0..n-1）。"""
        n = max(1, int(self.n_plates))
        phi0 = self.phase_at(t)
        out = []
        for k in range(n):
            phi = phi0 + 2.0 * math.pi * k / n
            c = np.array([self.cx + self.radius_m * math.cos(phi),
                          self.cy + self.radius_m * math.sin(phi), self.z_m], float)
            nrm = np.array([math.cos(phi), math.sin(phi), 0.0], float)
            out.append((k, c, nrm))
        return out


class PlatePhaseEstimator:
    """小陀螺相位估计：**角度域**圆周模型 + 高斯-牛顿（R 用物理先验）。

    为什么不在笛卡尔系直接圆拟合：PnP 的**距离**噪声（3 m 档 ~25 mm、5 m 档 ~70 mm）远大于
    角度噪声（~0.1°）。板心位置在“视线径向”上的噪声最大，直接 Kasa 圆拟合会把 R=0.35 m
    压成 0.14–0.29 m（半径偏差 → 相位/法向全错），还会把直线机动（t1/t2 换向，瞬时曲率半径
    v²/a ≈ 0.5 m）误判成小陀螺。

    这里只拟合**角度观测**（yaw/pitch）：给定 R 先验，最小化
    ``(cx, cy, phi0, omega)`` 的圆周模型角度残差。直线机动的角度轨迹无法被“半径 0.35 m
    绕固定圆心的圆周”解释（残差大），会被 ``spin_resid_deg`` 门限拒绝。
    """

    def __init__(self, params: OptParams, n_plates: int = 1):
        self.p = params
        self.pivot_z = 0.35
        self.cam_offset = 0.10
        self.n_plates = max(1, int(n_plates))
        self.reset()

    def reset(self):
        self._t: list = []
        self._yaw: list = []
        self._pitch: list = []
        self._z: list = []
        self._d: list = []
        self._pos: list = []
        self._pid: list = []          # 多板：每条观测的板号（target_id；-1=未知）
        self._id: int = -1
        self.est = PhaseEstimate()
        self.last_fit_t = -1e9

    # ---- 观测 ----
    def add(self, t: float, yaw_deg: float, pitch_deg: float, dist_m: float,
            z_m: float, target_id: int = -1, pos=None, now: float = 0.0):
        if not (_finite(t) and _finite(yaw_deg) and _finite(pitch_deg)
                and _finite(z_m) and _finite(dist_m)):
            return
        if self.n_plates <= 1:
            if self._id != -1 and target_id != -1 and target_id != self._id:
                self.reset()
            self._id = int(target_id)
        t = float(t)
        if self._t and t <= self._t[-1] - 1e-9:
            return                              # 乱序/重复时间戳
        if self.n_plates > 1:
            # 多板：换板不是换目标（同一台 4 板小陀螺），不重置；板号逐条记录
            self._pid.append(int(target_id))
        self._t.append(t)
        self._yaw.append(float(yaw_deg))
        self._pitch.append(float(pitch_deg))
        self._z.append(float(z_m))
        self._d.append(float(dist_m))
        if pos is not None and np.all(np.isfinite(pos)):
            self._pos.append(np.asarray(pos, float).copy())
        else:
            self._pos.append(np.zeros(3))
        win = float(self.p.spin4_window_s if self.n_plates > 1 else self.p.spin_window_s)
        while len(self._t) > 2 and (self._t[-1] - self._t[0]) > win:
            self._t.pop(0)
            self._yaw.pop(0)
            self._pitch.pop(0)
            self._z.pop(0)
            self._d.pop(0)
            self._pos.pop(0)
            if self._pid:
                self._pid.pop(0)

    # ---- 拟合 ----
    def fit(self, now: float) -> bool:
        if self.n_plates > 1:
            return self._fit_multi(now)
        n = len(self._t)
        p = self.p
        R = float(p.spin_radius_prior_m)
        if n < max(4, int(p.spin_min_samples)) or R <= 0.0:
            self.est = PhaseEstimate(radius_m=max(0.05, R))
            return False
        t = np.asarray(self._t, float)
        yaw = np.asarray(self._yaw, float)
        pitch = np.asarray(self._pitch, float)
        zpos = np.asarray(self._pos, float)
        d_meas = np.asarray(self._d, float) + float(self.cam_offset)
        z = float(np.median(np.asarray(self._z, float)))
        tref = float(t[-1])
        dt = t - tref
        pivot_z = self.pivot_z
        prev = self.est if self.est.ok else None
        w_dist = float(p.spin_ang_sigma_deg) / max(1e-3, float(p.spin_dist_sigma_m))

        def resid(prm):
            cx, cy, phi0, omega = prm
            phi = phi0 + omega * dt
            px = cx + R * np.cos(phi)
            py = cy + R * np.sin(phi)
            dh = np.maximum(0.5, np.hypot(px, py))
            ym = np.degrees(np.arctan2(-px, py))
            pm = np.degrees(np.arctan2(z - pivot_z, dh))
            d_model = np.hypot(px, py)
            return np.concatenate([yaw - ym, pitch - pm, (d_meas - d_model) * w_dist])

        # 初值：上一帧热启动；否则用“粗重构位置均值 + 相位/ω 网格搜索”
        if prev is not None:
            prm0 = np.array([prev.cx, prev.cy,
                             prev.phi_rad + math.radians(prev.omega_dps)
                             * (prev.t_ref - tref),
                             math.radians(prev.omega_dps)], float)
        else:
            prm0 = self._grid_init(dt, yaw, pitch, d_meas, zpos, z, pivot_z, R, w_dist)
        if prm0 is None:
            self.est = PhaseEstimate(radius_m=R)
            return False
        prm = self._gauss_newton(resid, prm0, p)
        if prm is None:
            self.est = PhaseEstimate(radius_m=R)
            return False
        cx, cy, phi0, omega = (float(prm[0]), float(prm[1]), float(prm[2]),
                               float(prm[3]))
        res = resid(prm)
        n_ang = 2 * len(dt)
        resid_rms = float(np.sqrt(np.mean(res[:n_ang] * res[:n_ang])))
        resid_dist = float(np.sqrt(np.mean((res[n_ang:] / w_dist) ** 2)))
        phi = phi0 + omega * dt
        arc_deg = math.degrees(abs(float(np.max(phi) - np.min(phi))))
        span_s = float(t[-1] - t[0])
        w_dps = math.degrees(omega)
        ok = (abs(w_dps) >= p.spin_omega_min_dps
              and abs(w_dps) <= p.spin_omega_max_dps
              and resid_rms <= p.spin_resid_deg
              and resid_dist <= p.spin_resid_dist_m
              and arc_deg >= p.spin_min_arc_deg
              and span_s >= p.spin_min_span_s
              and 0.5 <= math.hypot(cx, cy) <= 20.0)
        # 角速度一致性（防“每帧换一个假圆”）
        if ok and prev is not None and abs(prev.omega_dps) > 1e-3:
            ok = abs(math.degrees(omega) - prev.omega_dps) <=                 (0.30 * abs(prev.omega_dps) + 10.0)
        self.est = PhaseEstimate(ok=bool(ok), cx=cx, cy=cy, radius_m=R, z_m=z,
                                 omega_dps=w_dps, phi_rad=phi0, t_ref=tref,
                                 resid_deg=resid_rms, resid_dist_m=resid_dist,
                                 arc_deg=arc_deg, n=n)
        self.last_fit_t = float(now)
        return self.est.ok

    # ---- 多板（4 板 90° 等分）对称相位拟合 ----
    def _fit_multi(self, now: float) -> bool:
        """多板相位拟合：角度域圆周模型 + **n 重旋转对称**（未知观测来自哪块板）。

        观测只给“板心在当前相机系下的 yaw/pitch/距离”，任一时刻可见板可能是 4 块中的任意
        一块（相差 90°）。因此模型对每条观测的相位取
        ``φ_i = φ(t_i) + (2π/n)·round((θ_i − φ(t_i)) / (2π/n))``
        （θ_i = 观测板心绕圆心的方位角）——即残差按 90° 取模，**不依赖 target_id/板号**。
        ``(cx, cy, φ0, ω)`` 仍用高斯-牛顿；ω 合法区间扩到 ``spin4_omega_max_dps``（覆盖 900°/s）。
        """
        n = len(self._t)
        p = self.p
        R = float(p.spin_radius_prior_m)
        if n < max(4, int(p.spin_min_samples)) or R <= 0.0:
            self.est = PhaseEstimate(radius_m=max(0.05, R), n_plates=self.n_plates)
            return False
        t = np.asarray(self._t, float)
        yaw = np.asarray(self._yaw, float)
        pitch = np.asarray(self._pitch, float)
        zpos = np.asarray(self._pos, float)
        d_meas = np.asarray(self._d, float) + float(self.cam_offset)
        z = float(np.median(np.asarray(self._z, float)))
        tref = float(t[-1])
        dt = t - tref
        xy = zpos[:, :2]
        pivot_z = self.pivot_z
        prev = self.est if self.est.ok else None
        # 多板距离噪声远大于角度噪声（5–7 m 小装甲 PnP 距离 σ≈0.3–0.5 m），距离项只作弱约束；
        # 相位/圆心/ω 主要由角度残差决定（角度 PnP 噪声 ~0.03–0.06°）。
        w_dist = float(p.spin_ang_sigma_deg) / max(1e-3, float(p.spin4_dist_sigma_m))
        step = 2.0 * math.pi / self.n_plates
        ks = np.arange(self.n_plates, dtype=float) * step
        # 板号（target_id）可用 → 带标签拟合（φ_k = φ(t) + 90°·k）：固定了相位规范，
        # 旋转方向 ω 的符号可辨识（4 重对称下仅靠板心角度时 ±ω 近似简并，见报告 §局限）。
        if len(self._pid) == len(t):
            pid = np.asarray(self._pid, float)
        else:
            pid = np.full(len(t), -1.0)
        labeled = bool(np.all((pid >= 0.0) & (pid < self.n_plates)))
        pid_rad = pid * step if labeled else None

        def resid(prm):
            cx, cy, phi0, omega = prm
            if labeled:
                phi = phi0 + omega * dt + pid_rad
                px = cx + R * np.cos(phi)
                py = cy + R * np.sin(phi)
                dh = np.maximum(0.5, np.hypot(px, py))
                ym = np.degrees(np.arctan2(-px, py))
                pm = np.degrees(np.arctan2(z - pivot_z, dh))
                dm = np.hypot(px, py)
                return np.concatenate([yaw - ym, pitch - pm, (d_meas - dm) * w_dist])
            # 无板号兜底：观测归属哪块板按**角度观测**就近匹配（4 重对称，φ 取模 90°）
            phi_b = (phi0 + omega * dt)[:, None] + ks[None, :]
            px = cx + R * np.cos(phi_b)
            py = cy + R * np.sin(phi_b)
            dh = np.maximum(0.5, np.hypot(px, py))
            ym = np.degrees(np.arctan2(-px, py))
            pm = np.degrees(np.arctan2(z - pivot_z, dh))
            dm = np.hypot(px, py)
            dy = (yaw[:, None] - ym + 180.0) % 360.0 - 180.0
            dp = pitch[:, None] - pm
            kbest = np.argmin(dy * dy + dp * dp, axis=1)
            idx = np.arange(dt.size)
            return np.concatenate([yaw - ym[idx, kbest], pitch - pm[idx, kbest],
                                   (d_meas - dm[idx, kbest]) * w_dist])

        if prev is not None:
            prm0 = np.array([prev.cx, prev.cy,
                             prev.phi_rad + math.radians(prev.omega_dps)
                             * (prev.t_ref - tref),
                             math.radians(prev.omega_dps)], float)
        else:
            prm0 = self._grid_init_multi(dt, yaw, pitch, d_meas, zpos, z, pivot_z, R,
                                         w_dist, pid_rad=pid_rad)
        if prm0 is None:
            self.est = PhaseEstimate(radius_m=R, n_plates=self.n_plates)
            return False
        prm = self._gauss_newton(resid, prm0, p,
                                 limit_w=math.radians(float(p.spin4_omega_max_dps)))
        if prm is None:
            self.est = PhaseEstimate(radius_m=R, n_plates=self.n_plates)
            return False
        cx, cy, phi0, omega = (float(prm[0]), float(prm[1]), float(prm[2]), float(prm[3]))
        res = resid(prm)
        n_ang = 2 * len(dt)
        resid_rms = float(np.sqrt(np.mean(res[:n_ang] * res[:n_ang])))
        resid_dist = float(np.sqrt(np.mean((res[n_ang:] / w_dist) ** 2)))
        phi = phi0 + omega * dt
        arc_deg = math.degrees(abs(float(np.max(phi) - np.min(phi))))
        span_s = float(t[-1] - t[0])
        w_dps = math.degrees(omega)
        ok = (abs(w_dps) >= p.spin4_omega_min_dps
              and abs(w_dps) <= p.spin4_omega_max_dps
              and resid_rms <= p.spin_resid_deg
              and resid_dist <= p.spin4_resid_dist_m
              and arc_deg >= p.spin_min_arc_deg
              and span_s >= p.spin4_min_span_s
              and 0.5 <= math.hypot(cx, cy) <= 20.0)
        if ok and prev is not None and abs(prev.omega_dps) > 1e-3:
            ok = abs(w_dps - prev.omega_dps) <= (0.30 * abs(prev.omega_dps) + 10.0)
        self.est = PhaseEstimate(ok=bool(ok), cx=cx, cy=cy, radius_m=R, z_m=z,
                                 omega_dps=w_dps, phi_rad=phi0, t_ref=tref,
                                 resid_deg=resid_rms, resid_dist_m=resid_dist,
                                 arc_deg=arc_deg, n=n, n_plates=self.n_plates)
        self.last_fit_t = float(now)
        return self.est.ok

    def _grid_init_multi(self, dt, yaw, pitch, d_meas, zpos, z, pivot_z, R, w_dist,
                         pid_rad=None):
        """多板无历史拟合时的初值：圆心 = 平均视线方向 + 距离中位数；再对 (φ0, ω) 粗网格。

        圆心不用 Kasa 圆拟合：5–7 m 小装甲的 PnP 距离噪声（0.3–0.5 m）与 R（0.35 m）
        同量级，Kasa 的圆心/半径会严重偏离；角度残差对圆心横向偏移极敏感，GN 会迅速修正。
        - 带板号（labeled）：φ0 ∈ [0, 2π) 步长 30°，ω ∈ [−ω_max, ω_max]；
        - 无板号兜底：φ0 ∈ [0, 90°) 步长 10°（4 重对称，φ 只定义到 90° 的整数倍）。
        """
        try:
            d_med = float(np.median(np.asarray(d_meas, float))) - float(self.cam_offset)
            d_med = max(0.5, min(30.0, d_med))
            yaw_m = math.radians(float(np.mean(yaw)))
            cx0 = float(-d_med * math.sin(yaw_m))
            cy0 = float(d_med * math.cos(yaw_m))
            xy = np.asarray(zpos[:, :2], float)
        except Exception:                        # pragma: no cover - 数值兜底
            return None
        step = 2.0 * math.pi / self.n_plates
        w_max = float(self.p.spin4_omega_max_dps)
        w_step = max(5.0, float(self.p.spin4_grid_step_dps))
        if pid_rad is not None:
            phi_grid = np.arange(0.0, 2.0 * math.pi, 2.0 * math.pi / 12.0)
        else:
            phi_span = 2.0 * math.pi / self.n_plates
            phi_grid = np.arange(0.0, phi_span, phi_span / 9.0)
        best, best_score = None, 1e18
        for w_dps in np.arange(-w_max, w_max + 0.5 * w_step, w_step):
            omega = math.radians(float(w_dps))
            for phi0 in phi_grid:
                prm = np.array([cx0, cy0, float(phi0), omega], float)
                score = self._resid_probe_multi(prm, dt, yaw, pitch, d_meas, z, pivot_z,
                                                R, w_dist, xy, step, pid_rad=pid_rad)
                if score < best_score:
                    best_score, best = score, prm
        return best

    @staticmethod
    def _resid_probe_multi(prm, dt, yaw, pitch, d_meas, z, pivot_z, R, w_dist, xy, step,
                           pid_rad=None):
        cx, cy, phi0, omega = prm
        if pid_rad is not None:
            phi = phi0 + omega * dt + pid_rad
            px = cx + R * np.cos(phi)
            py = cy + R * np.sin(phi)
            dh = np.maximum(0.5, np.hypot(px, py))
            ym = np.degrees(np.arctan2(-px, py))
            pm = np.degrees(np.arctan2(z - pivot_z, dh))
            dm = np.hypot(px, py)
            res = np.concatenate([yaw - ym, pitch - pm, (d_meas - dm) * w_dist])
            return float(np.sqrt(np.mean(res * res)))
        n_pl = int(round(2.0 * math.pi / step))
        ks = np.arange(n_pl, dtype=float) * step
        phi_b = (phi0 + omega * dt)[:, None] + ks[None, :]
        px = cx + R * np.cos(phi_b)
        py = cy + R * np.sin(phi_b)
        dh = np.maximum(0.5, np.hypot(px, py))
        ym = np.degrees(np.arctan2(-px, py))
        pm = np.degrees(np.arctan2(z - pivot_z, dh))
        dm = np.hypot(px, py)
        dy = (yaw[:, None] - ym + 180.0) % 360.0 - 180.0
        dp = pitch[:, None] - pm
        kbest = np.argmin(dy * dy + dp * dp, axis=1)
        idx = np.arange(dt.size)
        res = np.concatenate([yaw - ym[idx, kbest], pitch - pm[idx, kbest],
                              (d_meas - dm[idx, kbest]) * w_dist])
        return float(np.sqrt(np.mean(res * res)))

    def _grid_init(self, dt, yaw, pitch, d_meas, zpos, z, pivot_z, R, w_dist):
        """无历史拟合时的初值：Kasa 粗圆拟合给圆心 + (phi0, ω) 粗网格搜索。

        注意：圆心不能用“位置均值”——可见窗口是**一段弧**（约 140°），弧的质心相对
        圆心的偏移可达 0.27R（R=0.35 时 ~9 cm），会把高斯-牛顿带进局部极小。
        """
        try:
            cx0, cy0, _r0, _res0 = _fit_circle_kasa(np.asarray(zpos[:, :2], float))
            if cx0 is None or not (_finite(cx0) and _finite(cy0)):
                c0 = np.mean(zpos[:, :2], axis=0)
                cx0, cy0 = float(c0[0]), float(c0[1])
            p_last = zpos[-1, :2]
            phi_last = math.atan2(float(p_last[1] - cy0), float(p_last[0] - cx0))
        except Exception:                        # pragma: no cover - 数值兜底
            return None
        best, best_score = None, 1e18
        for w_dps in np.arange(-330.0, 331.0, 15.0):
            omega = math.radians(float(w_dps))
            phi0 = phi_last - omega * float(dt[-1])
            prm = np.array([cx0, cy0, phi0, omega], float)
            score = self._resid_probe(prm, dt, yaw, pitch, d_meas, z, pivot_z, R, w_dist)
            if score < best_score:
                best_score, best = score, prm
        return best

    @staticmethod
    def _resid_probe(prm, dt, yaw, pitch, d_meas, z, pivot_z, R, w_dist):
        cx, cy, phi0, omega = prm
        phi = phi0 + omega * dt
        px = cx + R * np.cos(phi)
        py = cy + R * np.sin(phi)
        dh = np.maximum(0.5, np.hypot(px, py))
        ym = np.degrees(np.arctan2(-px, py))
        pm = np.degrees(np.arctan2(z - pivot_z, dh))
        d_model = np.hypot(px, py)
        res = np.concatenate([yaw - ym, pitch - pm, (d_meas - d_model) * w_dist])
        return float(np.sqrt(np.mean(res * res)))

    @staticmethod
    def _gauss_newton(resid_fn, prm0, params: OptParams, limit_w: Optional[float] = None):
        prm = np.asarray(prm0, float).copy()
        lam = 1.0e-3
        f = resid_fn(prm)
        cost = float(f @ f)
        limit_w = (math.radians(float(params.spin_omega_max_dps))
                   if limit_w is None else float(limit_w))
        eps = np.array([1e-3, 1e-3, 1e-4, 1e-5])   # m, m, rad, rad/s
        for _ in range(int(params.spin_fit_iters)):
            J = np.zeros((f.size, 4))
            for k in range(4):
                prm2 = prm.copy()
                prm2[k] += eps[k]
                J[:, k] = (resid_fn(prm2) - f) / eps[k]
            H = J.T @ J + lam * np.eye(4)
            g = J.T @ f
            try:
                delta = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:        # pragma: no cover
                return None
            delta[0] = max(-0.5, min(0.5, delta[0]))
            delta[1] = max(-0.5, min(0.5, delta[1]))
            delta[3] = max(-80.0, min(80.0, delta[3]))
            trial = prm + delta
            trial[3] = max(-limit_w, min(limit_w, trial[3]))
            ft = resid_fn(trial)
            ct = float(ft @ ft)
            if ct < cost:
                improved = cost - ct
                prm, f, cost = trial, ft, ct
                lam = max(1e-6, lam * 0.5)
                if improved <= 1e-8 * max(1.0, cost):
                    break
            else:
                lam = min(1.0e4, lam * 4.0)
            if float(np.linalg.norm(delta)) < 1e-7:
                break
        if not np.all(np.isfinite(prm)):
            return None
        return prm

    # ---- 预测 ----
    def predict_center(self, t: float) -> Optional[np.ndarray]:
        if not self.est.ok:
            return None
        return self.est.predict_center(t)

    def predict_normal(self, t: float) -> Optional[np.ndarray]:
        if not self.est.ok:
            return None
        return self.est.predict_normal(t)


def _fit_circle_kasa(xy: np.ndarray, w: Optional[np.ndarray] = None):
    """Kasa 代数圆拟合：min Σ w·(|p-c|² - R²)²。返回 (cx, cy, R, rms_resid)。"""
    if xy is None or len(xy) < 3:
        return None, None, None, float("inf")
    x = np.asarray(xy[:, 0], float)
    y = np.asarray(xy[:, 1], float)
    A = np.stack([2.0 * x, 2.0 * y, np.ones_like(x)], axis=1)
    b = x * x + y * y
    if w is not None:
        w = np.asarray(w, float)
        A = A * w[:, None]
        b = b * w
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:            # pragma: no cover - 数值兜底
        return None, None, None, float("inf")
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c + cx * cx + cy * cy
    if not _finite(r2) or r2 <= 0.0:
        return None, None, None, float("inf")
    rr = math.sqrt(r2)
    d = np.hypot(x - cx, y - cy) - rr
    rmse = float(math.sqrt(float(np.mean(d * d))))
    return cx, cy, rr, rmse


def _robust_slope(dt: np.ndarray, y: np.ndarray):
    """稳健线性拟合 y = a·dt + b（2 次 Huber IRLS）。返回 (a, b, 覆盖角 span_deg)。"""
    if len(dt) < 2:
        return None, None, 0.0
    dt = np.asarray(dt, float)
    y = np.asarray(y, float)
    A = np.stack([dt, np.ones_like(dt)], axis=1)
    w = np.ones_like(dt)
    coef = np.array([0.0, float(np.median(y))])
    for _ in range(3):
        Aw = A * w[:, None]
        yw = y * w
        try:
            coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        except np.linalg.LinAlgError:       # pragma: no cover
            return None, None, 0.0
        res = y - A @ coef
        s = 1.4826 * float(np.median(np.abs(res))) + 1e-6
        w = 1.0 / (1.0 + (res / (2.5 * s)) ** 2)
    arc_deg = math.degrees(float(np.max(y) - np.min(y)))
    return float(coef[0]), float(coef[1]), abs(arc_deg)


# ---------------------------------------------------------------------------
# O4：ImpactGate
# ---------------------------------------------------------------------------
@dataclass
class GateInput:
    """ImpactGate 输入（全部来自观测/预测，**无真值**）。"""

    dist_m: float = 3.0
    rev_yaw_deg: float = 0.0        # 40 ms 内同一 impact 时刻的 yaw 预测修订量
    rev_pitch_deg: float = 0.0
    step_yaw_deg: float = 0.0       # 出膛前瞄准角相对当前指令的预计变化（量化台阶）
    step_pitch_deg: float = 0.0
    track_yaw_deg: float = 0.0      # 当前云台实际 vs 指令
    track_pitch_deg: float = 0.0
    rate_yaw_dps: float = 0.0
    rate_pitch_dps: float = 0.0
    settle_s: float = 0.3           # 距出膛剩余时间
    facing: Optional[float] = None  # impact 时刻板面朝前程度（O3 相位模型；None=不判）
    stale: bool = False
    n_obs: int = 0
    spin: bool = False


@dataclass
class GateResult:
    ok: bool
    miss_w_mm: float
    miss_h_mm: float
    half_w_mm: float
    half_h_mm: float
    reason: str
    sigma_yaw_deg: float = 0.0
    sigma_pitch_deg: float = 0.0


class ImpactGate:
    """O4：impact 时刻预测脱靶量门控（与 sim 命中判据同口径）。

    脱靶量 = 距离 × tan(等效角误差)，其中等效角误差 = max(预测修订量×增益, 下限)
    + 云台未到位残差 + 量化台阶残差；与“半宽/半高 + 弹丸半径”×裕度 比较。
    O3 相位模型可用时额外要求 impact 时刻板面朝前。
    """

    def __init__(self, params: OptParams, half_w_mm: float, half_h_mm: float):
        self.p = params
        self.half_w_mm = float(half_w_mm)
        self.half_h_mm = float(half_h_mm)
        self.miss_w = 0.0
        self.miss_h = 0.0
        self.reason = "init"

    def evaluate(self, g: GateInput) -> GateResult:
        p = self.p
        d = max(0.5, float(g.dist_m))
        # 1) 预测修订量（机动瞬态）→ 等效角误差
        sy = max(p.gate_rev_floor_deg, p.gate_rev_gain * abs(float(g.rev_yaw_deg)))
        sp = max(p.gate_rev_floor_deg, p.gate_rev_gain * abs(float(g.rev_pitch_deg)))
        # 2) 出膛前瞄准阶跃（10 Hz 量化 / commit 切换）：剩余时间足够则按一阶到位折算
        if g.settle_s >= 0.0:
            frac = 1.0 - math.exp(-float(g.settle_s) / max(1e-3, p.settle_tau_s))
        else:                                    # pragma: no cover
            frac = 1.0
        sy += abs(float(g.step_yaw_deg)) * (1.0 - min(1.0, max(0.0, frac)))
        sp += abs(float(g.step_pitch_deg)) * (1.0 - min(1.0, max(0.0, frac)))
        # 3) 云台当前未到位残差（还会继续收敛，按剩余时间折算；可选全权重=直接判当前真实到位）
        w_track = 1.0 if p.gate_track_full_weight else (1.0 - min(1.0, max(0.0, frac)))
        sy += abs(float(g.track_yaw_deg)) * w_track
        sp += abs(float(g.track_pitch_deg)) * w_track
        sy = max(sy, p.gate_rev_floor_deg)
        sp = max(sp, p.gate_rev_floor_deg)
        miss_w = d * math.tan(math.radians(sy)) * 1000.0
        miss_h = d * math.tan(math.radians(sp)) * 1000.0
        half_w = self.half_w_mm * p.gate_margin
        half_h = self.half_h_mm * p.gate_margin
        reason = "ok"
        ok = True
        if g.stale:
            ok, reason = False, "stale"
        elif int(g.n_obs) < p.min_obs_for_fire:
            ok, reason = False, "warmup"
        elif abs(miss_w) > half_w:
            ok, reason = False, "miss_w"
        elif abs(miss_h) > half_h:
            ok, reason = False, "miss_h"
        elif g.facing is not None and float(g.facing) < p.facing_min:
            ok, reason = False, "facing"
        self.miss_w, self.miss_h, self.reason = miss_w, miss_h, reason
        return GateResult(ok=bool(ok), miss_w_mm=float(miss_w), miss_h_mm=float(miss_h),
                          half_w_mm=float(half_w), half_h_mm=float(half_h),
                          reason=reason, sigma_yaw_deg=sy, sigma_pitch_deg=sp)


# ---------------------------------------------------------------------------
# 诊断用轻量对象（字段名对齐 predictor.Aim / Tracker.Track，便于引擎台账复用）
# ---------------------------------------------------------------------------
@dataclass
class OptAim:
    valid: bool = False
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    distance_m: float = 0.0
    flight_s: float = 0.0
    lead_yaw_deg: float = 0.0
    t_lead_s: float = 0.0
    motion_model: str = "ca"
    iterations: int = 0
    converged: bool = False
    t_impact_s: float = 0.0
    t_fire_s: float = 0.0
    pred_yaw_deg: float = 0.0
    pred_pitch_deg: float = 0.0
    pred_dist_m: float = 0.0
    facing: float = 1.0
    plate_index: int = -1


@dataclass
class OptTrack:
    valid: bool = False
    yaw_deg: float = 0.0
    yaw_rate: float = 0.0
    pitch_deg: float = 0.0
    pitch_rate: float = 0.0
    distance_m: float = 0.0
    target_id: int = -1
    interval_s: float = 0.0


# ---------------------------------------------------------------------------
# 主控制器
# ---------------------------------------------------------------------------
def _scn_n_plates(scn) -> int:
    """场景装甲板数（4 板小陀螺 = 4；默认单板 = 1）。兼容无 ``n_plates`` 的测试桩。"""
    fn = getattr(scn, "n_plates", None)
    if callable(fn):
        try:
            return max(1, int(fn()))
        except Exception:                       # pragma: no cover - 防御
            pass
    m = str(getattr(scn, "motion", ""))
    if m.startswith("spin4_"):
        return 4
    try:
        return max(1, int(getattr(scn, "plates", 1) or 1))
    except Exception:                           # pragma: no cover - 防御
        return 1


class OptimizedController:
    """联盟赛命中率优化控制器（O1–O5 可独立消融；多板小陀螺按 impact 时刻选板）。"""

    def __init__(self, cfg: dict, ball, scn, ablate: Optional[Sequence[str]] = None,
                 params: Optional[OptParams] = None):
        self.cfg = cfg or {}
        self.ball = ball
        self.scn = scn
        self.params = params or OptParams()
        self.n_plates = _scn_n_plates(scn)
        self.multi_plate = self.n_plates > 1
        if self.multi_plate:
            # 4 板口径（LEAGUE_SPIN4_SPEC §2）：impact 时刻所选板 dot(n, to_shooter) > cos(60°)
            self.params = replace(
                self.params,
                facing_min=max(float(self.params.facing_min),
                               float(self.params.spin4_facing_min)))
        abl = {str(x).strip().lower() for x in (ablate or ()) if str(x).strip()}
        unknown = abl - set(ABLATION_ITEMS)
        if unknown:
            raise ValueError(f"unknown ablate item(s) {sorted(unknown)}; "
                             f"known: {ABLATION_ITEMS}")
        # enabled["o1"]=True 表示该优化开启；ablate 列表语义 = 关闭
        self.enabled = {k: (k not in abl) for k in ABLATION_ITEMS}

        # --- 场景/弹道常量（全部是“已知配置”，不是真值） ---
        self.armor_w, self.armor_h = scn.armor_size()
        self.pivot = np.array([0.0, 0.0, float(getattr(scn, "pivot_height_m", 0.35))], float)
        self.cam_offset = self._cam_offset_from_cfg(cfg)
        self.fire_q = float(getattr(scn, "fire_quantize_s", 0.1) or 0.0)
        self.pre_fire = float(getattr(ball, "pre_fire_s", 0.0) or 0.0)
        self.launch_delay = float(getattr(ball, "delay", 0.0) or 0.0)
        self.control_hz = float(getattr(scn, "send_hz", 25.0) or 25.0)
        self.half_w_mm = (self.armor_w / 2.0 + BULLET_RADIUS_M) * 1000.0
        self.half_h_mm = (self.armor_h / 2.0 + BULLET_RADIUS_M) * 1000.0
        self.check_pitch = (str(getattr(scn, "pitch_mode", "auto")) != "manual")

        # --- 复用现有 Planner/FireGate（热量与安全链，语义与基线一致） ---
        self.planner = Planner(self.cfg.get("planner", {}) or {}, ball)
        self.gate = FireGate(self.cfg.get("fire", {}) or {})
        self.impact_gate = ImpactGate(self.params, self.half_w_mm, self.half_h_mm)

        # --- 估计器（O1 开 = CA-KF；O1 关 = CV-KF，其余优化项共用同一套观测） ---
        ca = bool(self.enabled["o1"])
        qy = self.params.q_yaw if ca else self.params.q_yaw_cv
        qp = self.params.q_pitch if ca else self.params.q_pitch_cv
        ay = self.params.max_accel_yaw_dps2 if ca else 0.0
        ap = self.params.max_accel_pitch_dps2 if ca else 0.0
        self.yaw_kf = AxisKalman(qy, self.params.r_tiers[0][1], self.params.nis_gate, ay)
        self.pitch_kf = AxisKalman(qp, self.params.r_tiers[0][1], self.params.nis_gate, ap)
        self.dist_f = DistanceFilter(window_s=self.params.dist_window_s,
                                     max_rate=self.params.max_dist_rate_mps,
                                     r=self.params.r_dist_tiers[0][1])
        self.phase = PlatePhaseEstimator(self.params, n_plates=self.n_plates)
        # 视场半角（640×640 ROI；margin=4 px 与 live_follow 同口径）→ O2 前置量钳制用
        self.fov_half_yaw, self.fov_half_pitch = self._fov_half_from_cfg(cfg)

        # --- 状态 ---
        self.t_start: Optional[float] = None
        self.track_start: Optional[float] = None
        self.next_calc = 0.0
        self.calc_ticks = 0
        self.settle = 0
        self.first_shot = True
        self.last_cmd = AimCommand(0.0, 0.0, False, 0)
        self.last_aim: Optional[OptAim] = None
        self.last_track: Optional[OptTrack] = None
        self.last_decision: Optional[GateDecision] = None
        self.last_aligned = False
        self.last_err = 1e9
        self.last_first_ready = False
        self.last_valid_aim: Optional[tuple] = None
        self.commit: Optional[dict] = None
        self.reacquires = 0
        self.id_switches = 0
        self.degraded_errors = 0
        self.fire_blocks: dict = {}
        self.last_obs_proc: Optional[float] = None
        self.last_obs_stamp: Optional[float] = None
        self.last_id = -1
        self.n_obs = 0
        self._prev_snap = None
        self._rev_yaw = 0.0
        self._rev_pitch = 0.0
        self._last_target_id = -1
        self._slew_hold = None
        self._last_tof = 0.3
        self._gate_rev_ema_y = 0.0
        self._gate_rev_ema_p = 0.0
        self._last_gate_ok = False
        self._bias_cache = {}
        self.commands = 0
        self._phase_last_fit_t = -1e9
        self._phase_ok_est: Optional[PhaseEstimate] = None
        self._phase_obs_t: Optional[float] = None
        self._cur_state_yaw: float = 0.0
        self._cur_state_pitch: float = 0.0

    # ------------------------------------------------------------------
    # 外参/内参
    # ------------------------------------------------------------------
    @staticmethod
    def _cam_offset_from_cfg(cfg: dict) -> float:
        try:
            t = np.asarray(cfg["extrinsics"]["t"], float).reshape(3)
            v = float(np.linalg.norm(t))
            if _finite(v) and 0.0 <= v <= 0.5:
                return v
        except Exception:                       # pragma: no cover - 配置缺字段
            pass
        return 0.10

    def describe(self) -> dict:
        out = {"controller": "optimized", "enabled": dict(self.enabled),
               "ablate": sorted(k for k, v in self.enabled.items() if not v),
               "half_w_mm": round(self.half_w_mm, 3),
               "half_h_mm": round(self.half_h_mm, 3),
               "committed": self.commit is not None}
        if self.multi_plate:
            out["n_plates"] = int(self.n_plates)
            out["facing_min"] = float(self.params.facing_min)
        return out

    # ------------------------------------------------------------------
    # 观测注入
    # ------------------------------------------------------------------
    def _r_for_distance(self, dist: float, tiers) -> float:
        for dmax, r in tiers:
            if dist <= float(dmax):
                return float(r)
        return float(tiers[-1][1])

    @staticmethod
    def _pose_tid(pose) -> int:
        """Pose.target_id → int；注意 0 是**有效板号**（不可用 ``x or -1`` 吞掉）。"""
        raw = getattr(pose, "target_id", -1)
        if raw is None:
            return -1
        try:
            return int(raw)
        except (TypeError, ValueError):          # pragma: no cover - 异常字段兜底
            return -1

    def _ingest(self, pose: Pose, now: float) -> None:
        stamp = float(getattr(pose, "stamp", 0.0) or 0.0)
        t_proc = float(getattr(pose, "t_proc", 0.0) or 0.0)
        if t_proc <= 0.0:
            t_proc = stamp
        yaw = float(getattr(pose, "yaw_deg", float("nan")))
        pitch = float(getattr(pose, "pitch_deg", float("nan")))
        dist = float(getattr(pose, "distance_m", float("nan")))
        if not (_finite(stamp) and _finite(yaw) and _finite(pitch) and _finite(dist)):
            return
        if not (0.3 <= dist <= 30.0):
            return
        # 单板沿用既有表达式（保持逐位不变）；多板 0 是有效板号，不能 `0 or -1`
        tid = (self._pose_tid(pose) if self.multi_plate
               else int(getattr(pose, "target_id", -1) or -1))
        gap = (stamp - self.last_obs_stamp) if self.last_obs_stamp is not None else 0.0
        if gap > 0.6 and not self.enabled["o2"]:
            # O2 关：复刻基线的“长丢失硬重捕”（0.6 s 无观测 → 重置航迹，见
            # FireControlController.reacquire_loss_s 语义）。
            self.reacquires += 1
            self.yaw_kf.reset()
            self.pitch_kf.reset()
            self.dist_f.reset()
            self.phase.reset()
            self.commit = None

        # 换板/换 ID：硬重置估计器（与 pipeline 一致），O2 下记为软重捕。
        # 多板（4 板）：主目标板号切换只是“同一台靶机的另一块对称板”，相位模型连续
        # 有效 → 只重置单板 KF，不重置相位估计与 commit（否则 900°/s 每 0.1 s 清一次永远不收敛）。
        if self._last_target_id != -1 and tid != -1 and tid != self._last_target_id:
            self.id_switches += 1
            self.yaw_kf.reset()
            self.pitch_kf.reset()
            self.dist_f.reset()
            if not self.multi_plate:
                self.phase.reset()
                self.commit = None
        self._last_target_id = tid

        # 大跳变（丢锁后重捕）：O2 开时接受并重置航迹；关时同样接受（否则无法重捕），
        # 但 O2 的区别在于“允许在 coast 期间不冻结瞄准/不重置 settle 计数”。
        pred = self.yaw_kf.predict(stamp)
        if pred["valid"]:
            jump = abs(yaw - pred["z"])
            thr = self.params.reacquire_jump_deg if self.enabled["o2"] else 1e9
            if jump > thr:
                self.reacquires += 1
                self.yaw_kf.reset()
                self.pitch_kf.reset()
                self.dist_f.reset()
                if not self.multi_plate:
                    self.phase.reset()
                    self.commit = None

        rr = self._r_for_distance(dist, self.params.r_tiers)
        # 物理限幅：目标线速度/线加速度上限 ÷ 距离（不是真值；是机器人运动的物理上界，
        # 用来防“启动/单帧噪声把 CA 状态带飞 → 提前角离群 → 云台出视场失锁”）
        v_lin = float(self.params.max_target_speed_mps)
        a_lin = float(self.params.max_target_accel_mps2)
        rate_lim = math.degrees(v_lin / max(0.5, dist))
        acc_lim = math.degrees(a_lin / max(0.5, dist))
        self.yaw_kf.set_measurement_noise(rr)
        self.pitch_kf.set_measurement_noise(rr)
        self.dist_f.set_measurement_noise(
            self._r_for_distance(dist, self.params.r_dist_tiers))
        self.yaw_kf.set_limits(rate_lim, acc_lim)
        self.pitch_kf.set_limits(rate_lim, acc_lim)
        self.yaw_kf.update(stamp, yaw)
        self.pitch_kf.update(stamp, pitch)
        self.dist_f.add(stamp, dist)

        pos = reconstruct_position(yaw, pitch, dist, self.pivot, self.cam_offset)
        self.phase.pivot_z = float(self.pivot[2])
        self.phase.cam_offset = float(self.cam_offset)
        # 多板：target_id = 板号（0..n-1，检测/PnP 透传），相位估计器按板号固定相位规范；
        # 单板：沿用原语义（换 ID 重置）
        self.phase.add(stamp, yaw, pitch, dist, float(pos[2]), tid, pos=pos, now=now)
        self._phase_obs_t = float(now)

        self.last_obs_proc = float(now)
        self.last_obs_stamp = stamp
        self.n_obs += 1
        if self.track_start is None:
            self.track_start = float(now)

    def _ingest_phase_only(self, pose: Pose, now: float) -> None:
        """多板：把同帧其它可见板的观测只喂给相位估计器（不进单板 KF/距离/重置逻辑）。"""
        stamp = float(getattr(pose, "stamp", 0.0) or 0.0)
        yaw = float(getattr(pose, "yaw_deg", float("nan")))
        pitch = float(getattr(pose, "pitch_deg", float("nan")))
        dist = float(getattr(pose, "distance_m", float("nan")))
        if not (_finite(stamp) and _finite(yaw) and _finite(pitch) and _finite(dist)):
            return
        if not (0.3 <= dist <= 30.0):
            return
        tid = self._pose_tid(pose)
        pos = reconstruct_position(yaw, pitch, dist, self.pivot, self.cam_offset)
        self.phase.pivot_z = float(self.pivot[2])
        self.phase.cam_offset = float(self.cam_offset)
        self.phase.add(stamp, yaw, pitch, dist, float(pos[2]), tid, pos=pos, now=now)
        self._phase_obs_t = float(now)
        self.n_obs += 1

    # ------------------------------------------------------------------
    # 预测
    # ------------------------------------------------------------------
    def _is_spin_target(self) -> bool:
        """场景是否为小陀螺/旋转靶（单板 spin* / 多板）。只看场景配置，不读真值。"""
        try:
            m = str(getattr(self.scn, "motion", ""))
            return m.startswith("spin") or self.multi_plate
        except Exception:
            return bool(self.multi_plate)

    def _phase_est_available(self) -> bool:
        """多板：相位模型是否可用（当前拟合 ok，或保留最近一次 ok 的估计用于短期 coast）。"""
        if not self.multi_plate:
            return bool(self.phase.est.ok)
        return bool(self.phase.est.ok or self._phase_ok_est is not None)

    def _active_phase_est(self) -> Optional[PhaseEstimate]:
        if self.phase.est.ok:
            return self.phase.est
        if self.multi_plate or self.params.phase_ready_for_fire:
            return self._phase_ok_est
        return None

    def _phase_candidates_best(self, est: PhaseEstimate, t: float):
        """多板：t 时刻最正对射手（pivot）的板候选。

        返回 ``(facing, k, center, normal, yaw_deg, pitch_deg, dist_m)``；est 不可用返回 None。
        facing = dot(n_k, unit(pivot − center))（水平面），4 板 90° 等分时其最大值 ≥ cos45°。
        """
        if est is None or not est.ok:
            return None
        best = None
        for k, c, nrm in est.candidates_at(t):
            los = self.pivot - c
            lh = float(math.hypot(los[0], los[1]))
            if lh < 1e-6:
                continue
            f = float(nrm[0] * los[0] + nrm[1] * los[1]) / lh
            if best is None or f > best[0]:
                rel = c - self.pivot
                dh = max(0.5, float(math.hypot(rel[0], rel[1])))
                yaw = math.degrees(math.atan2(-rel[0], rel[1]))
                pitch = math.degrees(math.atan2(float(rel[2]), dh))
                dist_m = max(0.5, float(np.linalg.norm(rel)) - self.cam_offset)
                best = (float(f), int(k), c, nrm, yaw, pitch, dist_m)
        return best

    def _estimate_at(self, t: float, snap: Optional[tuple] = None) -> dict:
        """预测 t 时刻的目标状态（角度/距离/来源）。"""
        ys, ps, ds = snap if snap is not None else (
            self.yaw_kf.snapshot(), self.pitch_kf.snapshot(), self.dist_f.snapshot())
        yk = self.yaw_kf.predict_from(ys, t)
        pk = self.pitch_kf.predict_from(ps, t)
        dk = self.dist_f.predict_from(ds, t)
        out = {"valid": bool(yk["valid"] and pk["valid"] and dk["valid"]),
               "yaw_deg": yk["z"], "pitch_deg": pk["z"], "dist_m": max(0.5, dk["z"]),
               "yaw_rate_dps": yk["rate"], "pitch_rate_dps": pk["rate"],
               "dist_rate_mps": dk["rate"], "accel_yaw_dps2": yk["accel"],
               "accel_pitch_dps2": pk["accel"],
               "sigma_yaw_deg": yk["sigma"], "sigma_pitch_deg": pk["sigma"],
               "sigma_dist_m": dk["sigma"], "model": "ca", "spin": False,
               "center": None, "normal": None}
        # O3：相位模型可用时用圆周运动预测板心（位置 + 法向）
        phase_est = self._active_phase_est() if self.enabled["o3"] else None
        if phase_est is not None and snap is None:
            if self.multi_plate:
                best = self._phase_candidates_best(phase_est, t)
                if best is not None:
                    f, k, c, nrm, yw, pt, dm = best
                    out.update({
                        "valid": True, "spin": True, "model": "spin",
                        "center": c, "normal": nrm, "plate_index": k,
                        "yaw_deg": yw, "pitch_deg": pt, "dist_m": dm,
                        "yaw_rate_dps": float(phase_est.omega_dps),
                        "pitch_rate_dps": 0.0, "dist_rate_mps": 0.0,
                    })
            else:
                c = self.phase.predict_center(t)
                if c is not None and np.all(np.isfinite(c)):
                    rel = np.asarray(c, float) - self.pivot
                    dh = max(0.5, float(math.hypot(rel[0], rel[1])))
                    out.update({
                        "valid": True, "spin": True, "model": "spin",
                        "center": c, "normal": self.phase.predict_normal(t),
                        "yaw_deg": math.degrees(math.atan2(-rel[0], rel[1])),
                        "pitch_deg": math.degrees(math.atan2(float(rel[2]), dh)),
                        "dist_m": max(0.5, float(np.linalg.norm(rel)) - self.cam_offset),
                        "yaw_rate_dps": float(self.phase.est.omega_dps),
                        "pitch_rate_dps": 0.0, "dist_rate_mps": 0.0,
                    })
        return out

    def _snapshot(self) -> tuple:
        if self.multi_plate:
            pe = self._active_phase_est()
        else:
            pe = self.phase.est if self.phase.est.ok else None
        return (self.yaw_kf.snapshot(), self.pitch_kf.snapshot(),
                self.dist_f.snapshot(), pe)


    @staticmethod
    def _fov_half_from_cfg(cfg: dict) -> tuple:
        """相机半视场角（度）：取 intrinsics 的 width/height 与 fx/fy（缺省 640/1301）。"""
        try:
            intr = cfg["intrinsics"]
            w = float(intr.get("width", 640))
            h = float(intr.get("height", 640))
            fx = float(intr.get("fx", 1301.3619))
            fy = float(intr.get("fy", fx))
            return (math.degrees(math.atan2(w / 2.0 - 4.0, max(1.0, fx))),
                    math.degrees(math.atan2(h / 2.0 - 4.0, max(1.0, fy))))
        except Exception:                       # pragma: no cover - 配置缺字段
            return 13.6, 13.6

    def _max_lead_deg(self, dist_m: float, plate_size_m: float, fov_half_deg: float) -> float:
        """O2：视线前置量上限 = 半视场 − 板面半角 − 安全裕度（保证当前目标不脱视场）。"""
        plate_half = math.degrees(math.atan2(plate_size_m / 2.0, max(0.5, float(dist_m))))
        return max(2.0, float(fov_half_deg) - plate_half - float(self.params.fov_margin_deg))

    def _solve_aim(self, base_time: float, t_fire: Optional[float] = None,
                   now: Optional[float] = None) -> dict:
        """解算瞄准角：``T_impact = base_time + ToF`` 不动点迭代 → 预测 → 出膛角。

        - ``base_time = now``：**连续预瞄准**（= 基线口径：瞄准 now + ToF，前置量小、视场安全），
          云台持续跟踪时出膛瞬间的指向自然落在“出膛 + ToF”的目标位置上；
        - ``base_time = t_fire``：**冲击时刻瞄准**（O1：出膛时刻 + ToF），开火后由
          ``commit_ramp_rate_dps`` 平滑过渡过去并保持；
        - O2 开启时按“当前目标角 + 半视场/板面几何”钳制前置量，防止快速目标被提前量
          带出视场（会把单目云台系统直接锁死）。
        """
        p = self.params
        tof = self._last_tof
        # 多板：相位模型未就绪时不做未来外推（只瞄“当前主目标板方向”把目标保持
        # 在视场内等待锁相；单板 CA 冷启动在 4 板换板下会外推出视场）。
        phase_model = bool(self.enabled["o3"] and self._phase_est_available())
        # 多板：相位模型未就绪时只“锁住当前主目标板方向”（直接用 now 的滤波角，不外推
        # ToF、不按换板跳变的 CA 速度外推），把目标保持在视场内等待锁相。
        lock_only = bool(self.multi_plate and not phase_model and now is not None)
        base_eval = float(now) if lock_only else float(base_time)
        t_impact = base_eval if lock_only else base_eval + tof
        est = self._estimate_at(t_impact)
        iterations = 0
        converged = False
        for iterations in range(1, max(1, int(p.max_iterations)) + 1):
            if not est["valid"]:
                break
            dist3 = max(0.5, float(est["dist_m"]) + self.cam_offset)
            try:
                traj = self.ball.solve(dist3)
                tof_new = float(traj.flight_s)
            except Exception:                   # pragma: no cover - 数值兜底
                tof_new = tof
            if lock_only:
                tof = tof_new
                converged = True
                break
            if abs(tof_new - tof) < p.converge_s:
                converged = True
                tof = tof_new
                t_impact = base_eval + tof
                break
            tof = tof_new
            t_impact = base_eval + tof
            est = self._estimate_at(t_impact)
        if self.multi_plate and est.get("valid"):
            # 多板：ToF 收敛后再按最终 impact 时刻刷新一次候选板（相位对时刻敏感，Δ≤1 ms）
            est2 = self._estimate_at(t_impact)
            if est2.get("valid"):
                est = est2
        if not est["valid"]:
            return {"valid": False}
        if est.get("center") is not None:
            target_pos = np.asarray(est["center"], float)
        else:
            target_pos = reconstruct_position(est["yaw_deg"], est["pitch_deg"],
                                              est["dist_m"], self.pivot, self.cam_offset)
        # O5：物理正确的“转轴出膛 + 转轴-目标水平距离”弹道口径；不叠加 15 m 实弹 pitch
        # 偏置（sim 弹道无该偏置，叠加只会引入 +0.15° 系统抬角）。
        # O5 关闭：基线口径（相机距离 + Planner 标定偏置）。
        if self.enabled["o5"] and bool(p.exact_ballistic):
            bias_y, bias_p = 0.0, 0.0
            exact = True
        else:
            bias_y, bias_p = self._planner_bias(est["dist_m"], self.first_shot)
            exact = False
        yaw, pitch, tof_b = solve_launch_angles(
            target_pos, self.pivot, self.ball, bias_y, bias_p, exact=exact)
        dist_m = float(max(0.5, np.linalg.norm(target_pos - self.pivot)))
        lead_clipped = False
        if now is not None and self.enabled["o2"] and bool(p.fov_guard) \
                and not self.multi_plate:
            est_now = self._estimate_at(float(now))
            if est_now["valid"]:
                cap_y = self._max_lead_deg(dist_m, self.armor_w, self.fov_half_yaw)
                cap_p = self._max_lead_deg(dist_m, self.armor_h, self.fov_half_pitch)
                ly = _wrap(yaw - float(est_now["yaw_deg"]))
                if abs(ly) > cap_y:
                    yaw = float(est_now["yaw_deg"]) + math.copysign(cap_y, ly)
                    lead_clipped = True
                lp = pitch - float(est_now["pitch_deg"])
                if abs(lp) > cap_p:
                    pitch = float(est_now["pitch_deg"]) + math.copysign(cap_p, lp)
                    lead_clipped = True
        self._last_tof = tof_b
        out = {
            "valid": True,
            "yaw_deg": float(yaw), "pitch_deg": float(pitch),
            "dist_m": dist_m,
            "flight_s": float(tof_b), "iterations": int(iterations),
            "converged": bool(converged),
            "t_impact_s": float(t_impact),
            "t_fire_s": float(t_fire) if t_fire is not None else float("nan"),
            "pred_yaw_deg": float(est["yaw_deg"]), "pred_pitch_deg": float(est["pitch_deg"]),
            "pred_dist_m": float(est["dist_m"]),
            "yaw_rate_dps": float(est["yaw_rate_dps"]),
            "pitch_rate_dps": float(est["pitch_rate_dps"]),
            "model": str(est.get("model", "ca")), "spin": bool(est.get("spin", False)),
            "target_pos": target_pos,
            "normal": est.get("normal"),
            "sigma_yaw_deg": float(est.get("sigma_yaw_deg", 0.0)),
            "sigma_pitch_deg": float(est.get("sigma_pitch_deg", 0.0)),
            "lead_clipped": bool(lead_clipped),
            "plate_index": int(est.get("plate_index", -1)),
        }
        if out["spin"] and out["normal"] is not None:
            los = self.pivot - np.asarray(target_pos, float)
            n = np.asarray(out["normal"], float)
            ln = float(np.linalg.norm(los))
            out["facing"] = float(np.dot(n, los) / max(1e-6, ln))
        else:
            out["facing"] = None
        return out

    def _planner_bias(self, distance_m: float, first_shot: bool = True) -> tuple:
        """Planner 弹道/标定偏置（与基线同口径；仿真里 bias 不变，按距离桶记忆化）。"""
        key = (round(max(0.5, min(30.0, float(distance_m))) * 20.0) / 20.0, bool(first_shot))
        cache = getattr(self, "_bias_cache", None)
        if cache is None:
            cache = {}
            self._bias_cache = cache
        out = cache.get(key)
        if out is None:
            try:
                cy, cp, _v0, _p = self.planner.correction(float(distance_m), bool(first_shot))
                out = (float(cy), float(cp))
            except Exception:                   # pragma: no cover - 配置缺字段
                out = (0.0, 0.0)
            cache[key] = out
        return out

    def _compute_revision(self, now: float) -> None:
        """O4 预测修订量：同一“近未来时刻”(now+ToF) 的当前估计 vs 上一控制拍估计。

        这是“连续 N 帧预测一致”的可计算版本：机动起始/外推发散时该量变大，
        稳态跟踪时接近 0（与真实预测误差强相关，用于门控）。
        """
        self._rev_yaw = 0.0
        self._rev_pitch = 0.0
        if self._prev_snap is None:
            return
        if self.multi_plate:
            # 多板：主目标板会切换（单板 KF 的跳变不是“预测修订”）；相位模型可用时按
            # 上一拍相位估计 vs 当前相位估计对同一 impact 时刻的板心预测差算修订量。
            if self.enabled["o3"]:
                cur_est = self._active_phase_est()
                prev_est = self._prev_snap[3] if len(self._prev_snap) > 3 else None
                if cur_est is not None and prev_est is not None \
                        and getattr(prev_est, "ok", False):
                    tq = float(now) + max(0.05, float(self._last_tof))
                    cur = self._phase_candidates_best(cur_est, tq)
                    old = self._phase_candidates_best(prev_est, tq)
                    if cur is not None and old is not None and cur[1] == old[1]:
                        self._rev_yaw = _wrap(float(cur[4]) - float(old[4]))
                        self._rev_pitch = float(cur[5]) - float(old[5])
            return
        tq = float(now) + max(0.05, float(self._last_tof))
        cur_y = self.yaw_kf.predict(tq)
        cur_p = self.pitch_kf.predict(tq)
        prev = self._prev_snap
        if prev is None:
            return
        old_y = self.yaw_kf.predict_from(prev[0], tq)
        old_p = self.pitch_kf.predict_from(prev[1], tq)
        if cur_y["valid"] and cur_p["valid"] and old_y["valid"] and old_p["valid"]:
            self._rev_yaw = _wrap(float(cur_y["z"]) - float(old_y["z"]))
            self._rev_pitch = float(cur_p["z"]) - float(old_p["z"])

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def update(self, pose: Optional[Pose], state: GimbalState, now: float,
               world_hint: Optional[dict] = None) -> AimCommand:
        """AimController 协议入口（任何异常都退化为“保持+不开火”，不打断仿真）。"""
        try:
            return self._update(pose, state, now, world_hint)
        except Exception:                       # pragma: no cover - 安全兜底
            self.degraded_errors += 1
            try:
                return AimCommand(self.last_cmd.yaw_deg, self.last_cmd.pitch_deg, False, 0)
            except Exception:
                return AimCommand(0.0, 0.0, False, 0)

    def _update(self, pose: Optional[Pose], state: GimbalState, now: float,
                world_hint: Optional[dict]) -> AimCommand:
        now = float(now)
        if self.t_start is None:
            self.t_start = now
        if pose is not None and bool(getattr(pose, "valid", False)):
            self._ingest(pose, now)
        if self.multi_plate and world_hint:
            # 多板：同帧其它可见板的位姿补进相位估计器（同一检测模型/同一命中判定，不读真值）
            for ps in (world_hint.get("poses") or ()):
                if ps is None or ps is pose:
                    continue
                if bool(getattr(ps, "valid", False)):
                    self._ingest_phase_only(ps, now)

        # 只在 25 Hz 控制节拍解算（与串口下发频率一致）
        if now + 1e-9 < self.next_calc:
            return AimCommand(self.last_cmd.yaw_deg, self.last_cmd.pitch_deg, False,
                              self.last_cmd.flags, self.last_cmd.plate_index)
        self.next_calc += 1.0 / max(1.0, self.control_hz)
        if self.next_calc < now:
            self.next_calc = now + 1.0 / max(1.0, self.control_hz)
        self.calc_ticks += 1
        self.commands += 1

        state_yaw = float(getattr(state, "yaw_deg", 0.0) or 0.0)
        state_pitch = float(getattr(state, "pitch_deg", 0.0) or 0.0)
        self._cur_state_yaw, self._cur_state_pitch = state_yaw, state_pitch
        state_ready = bool(getattr(state, "ready", bool(getattr(state, "valid", False))))
        pose_age = (now - self.last_obs_proc) if self.last_obs_proc is not None else 1e9
        hard_stale = pose_age > max(self.params.pose_timeout_s, 1e-3)
        coast_stale = pose_age > max(self.params.coast_max_s, 1e-3)
        if self.multi_plate:
            # 多板：主目标板切换会重置单板 KF 的 updates 计数，预热用累计观测数
            n_obs = int(self.n_obs)
        else:
            n_obs = min(int(self.yaw_kf.updates), int(self.pitch_kf.updates))

        # --- O4 预测修订量（用上一拍快照；必须在覆盖快照前算） ---
        if self.enabled["o4"]:
            self._compute_revision(now)
        self._prev_snap = self._snapshot()

        # --- O3：小陀螺相位拟合（降频：相位是慢变量，6 Hz 足够；性能敏感） ---
        if self.enabled["o3"]:
            try:
                if (now - self._phase_last_fit_t) >= float(self.params.spin_fit_period_s):
                    self.phase.fit(now)
                    self._phase_last_fit_t = now
            except Exception:                    # pragma: no cover
                self.phase.est.ok = False
        if self.multi_plate:
            if pose_age > 1.0:
                # 长丢失：丢弃旧相位估计，重捕后需重新锁相
                self._phase_ok_est = None
                if self.phase.est.ok:
                    self.phase.est.ok = False
            if self.phase.est.ok:
                self._phase_ok_est = self.phase.est
        elif self.enabled["o3"] and self.params.phase_ready_for_fire and self.phase.est.ok:
            self._phase_ok_est = self.phase.est
        phase_ready = True
        if self.enabled["o3"]:
            if self.multi_plate:
                phase_ready = bool(self._phase_est_available())
            elif self.params.phase_ready_for_fire and self._is_spin_target():
                # 严格：当前拟合本身 ok 且观测新鲜（不拿过期 best 估计兜底）
                est_p = self.phase.est
                fresh = (est_p is not None and self._phase_obs_t is not None
                         and (now - self._phase_obs_t) <= float(self.params.phase_max_age_s))
                phase_ready = bool(est_p is not None and est_p.ok and fresh)

        # --- 瞄准时刻：O1 开 = 出膛/冲击时刻 + commit；关 = 基线口径 now + ToF ---
        _, cand_fire = fire_schedule(now, self.pre_fire, self.launch_delay, self.fire_q)
        commit_active = bool(self.enabled["o1"] and self.params.commit
                             and self.commit is not None
                             and now <= float(self.commit["t_fire"]) + 1e-6)
        sol_smooth = self._solve_aim(now, now=now)
        if commit_active:
            sol = self._solve_aim(float(self.commit["t_fire"]),
                                  t_fire=float(self.commit["t_fire"]), now=now)
            if not sol.get("valid"):
                sol = sol_smooth
        elif self.enabled["o1"]:
            sol_fire = self._solve_aim(cand_fire, t_fire=cand_fire, now=now)
            sol = sol_fire if sol_fire.get("valid") else sol_smooth
        else:
            sol = sol_smooth

        valid = bool(sol.get("valid")) and not coast_stale
        fire = False
        decision = None
        first_ready = False
        aligned_now = False

        # --- 无有效解：保持/冻结（严格不崩溃路径） ---
        if not valid:
            self.last_aim = OptAim(valid=False)
            self.last_track = OptTrack(valid=False)
            if self.last_valid_aim is None:
                cmd_yaw, cmd_pitch = state_yaw, state_pitch
            else:
                cmd_yaw, cmd_pitch = self.last_valid_aim
            cmd = AimCommand(float(cmd_yaw), float(cmd_pitch), False, 0)
            self.last_cmd = cmd
            self.last_aligned = False
            self.last_first_ready = False
            self.last_decision = GateDecision(False, "no_solution", self.gate.heat,
                                              self.gate.shots, False)
            self.fire_blocks["no_solution"] = self.fire_blocks.get("no_solution", 0) + 1
            self._expire_commit(now)
            return cmd

        # --- 门控（安全链仍走 safety.FireGate，语义与基线一致） ---
        if commit_active:
            aligned_now = True            # 出膛前视为“已在命中窗口内”（诊断口径）
            decision = GateDecision(False, "committed", self.gate.heat, self.gate.shots,
                                    False)
        else:
            if self.enabled["o4"]:
                gate_res = self._evaluate_gate(now, sol, cand_fire, hard_stale, n_obs,
                                               sol_now=sol_smooth)
                aligned_now = (bool(gate_res.ok) and not hard_stale and phase_ready)
            else:
                aligned_now = bool(self._aligned_check(sol_smooth, state_yaw, state_pitch)) \
                    and not hard_stale and phase_ready
            track_age = 0.0 if self.track_start is None else float(now - self.track_start)
            first_ready = bool(self.planner.first_shot_ready(
                float(now - self.t_start), aligned_now, self.settle, track_age))
            want = bool(valid and (not self.first_shot or first_ready))
            if self.enabled["o4"]:
                # ImpactGate 的 ok（含脱靶窗口 + O3 板面朝前 + warmup/stale）作为 want_fire
                # 的一部分；FireGate 内部再按 miss vs 半板口径复核一次，安全链不变。
                decision = self.gate.update_hit_window(
                    now, True, True, state_ready, not hard_stale,
                    bool(want and gate_res.ok and phase_ready),
                    gate_res.miss_w_mm, gate_res.miss_h_mm,
                    gate_res.half_w_mm, gate_res.half_h_mm)
            else:
                decision = self.gate.update(now, aligned_now, True, True, state_ready,
                                            not hard_stale, want)
            fire = bool(decision.fire)
            if fire:
                self.planner.on_shot()
                self.first_shot = False
                if self.enabled["o1"] and self.params.commit:
                    tof = float(sol.get("flight_s", self._last_tof))
                    # 多板（4 板）：相位模型下冲击时刻解是固定的，可提前结束 ramp 并保持，
                    # 让云台指令速率前馈在出膛前衰减（否则 7 m 小装甲上残留过冲偏置）。
                    # 单板固定 12 ms 不变（逐位回归）。
                    t1_margin = (float(self.params.spin4_commit_margin_s)
                                 if self.multi_plate else 0.012)
                    self.commit = {"t_decision": now, "t_fire": float(cand_fire),
                                   "t_impact": float(cand_fire) + tof, "tof": tof,
                                   "t_ramp0": float(now),
                                   "t_ramp1": max(float(now) + 1e-3,
                                                  float(cand_fire) - t1_margin),
                                   "ramp_from": (float(self.last_cmd.yaw_deg),
                                                 float(self.last_cmd.pitch_deg))}
                self.settle = 0
            else:
                self.fire_blocks[decision.reason] =                     self.fire_blocks.get(decision.reason, 0) + 1
                self.settle = self.settle + 1 if aligned_now else 0

        # --- 指令角 ---
        if commit_active:
            # O1：从预瞄平滑过渡到“冲击时刻解”，并在出膛前用最新观测持续修正同一时刻预测
            cmd_yaw, cmd_pitch = self._ramp_command(float(sol["yaw_deg"]),
                                                    float(sol["pitch_deg"]), now)
            if self.multi_plate and self.params.spin4_commit_kp > 0.0:
                # 多板：真实云台带指令速度前馈（理想二阶 + 速率前馈），ramp 结束瞬间 feedforward
                # 残留会把云台带过 aim 解 ~0.2–0.35°（7 m = 25–45 mm 系统偏置）。用反馈回来的
                # 云台真实角对指令做 P 修正：cmd += kp·(goal − state)，稳态精确落在 goal。
                kp = float(self.params.spin4_commit_kp)
                cmd_yaw = float(cmd_yaw) + kp * _wrap(float(sol["yaw_deg"]) - state_yaw)
                cmd_pitch = float(cmd_pitch) + kp * (float(sol["pitch_deg"]) - state_pitch)
        elif fire:
            # 开火这一拍仍按预瞄准下发（下一拍开始 ramp，避免云台速度前馈被阶跃打爆）
            cmd_yaw, cmd_pitch = float(sol_smooth["yaw_deg"]), float(sol_smooth["pitch_deg"])
            self._slew_hold = (cmd_yaw, cmd_pitch)
        else:
            cmd_yaw, cmd_pitch = self._shape_command(float(sol_smooth["yaw_deg"]),
                                                     float(sol_smooth["pitch_deg"]), now)
        self.last_valid_aim = (cmd_yaw, cmd_pitch)

        # --- 诊断对象（字段对齐引擎台账） ---
        aim_src = sol if commit_active else sol_smooth
        aim = OptAim(
            valid=True, yaw_deg=float(aim_src["yaw_deg"]),
            pitch_deg=float(aim_src["pitch_deg"]),
            distance_m=float(aim_src["dist_m"]), flight_s=float(aim_src["flight_s"]),
            lead_yaw_deg=float(aim_src["yaw_deg"]) - float(aim_src["pred_yaw_deg"]),
            t_lead_s=float(aim_src["t_impact_s"]) - now,
            motion_model=str(aim_src["model"]), iterations=int(aim_src["iterations"]),
            converged=bool(aim_src["converged"]),
            t_impact_s=float(aim_src["t_impact_s"]),
            t_fire_s=float(aim_src["t_fire_s"]) if _finite(aim_src.get("t_fire_s",
                                                                      float("nan")))
            else float("nan"),
            pred_yaw_deg=float(aim_src["pred_yaw_deg"]),
            pred_pitch_deg=float(aim_src["pred_pitch_deg"]),
            pred_dist_m=float(aim_src["pred_dist_m"]),
            facing=float(aim_src["facing"]) if aim_src.get("facing") is not None else 1.0,
            plate_index=int(aim_src.get("plate_index", -1)) if self.multi_plate else -1)
        self.last_aim = aim
        tr = self._estimate_at(now)
        self.last_track = OptTrack(
            valid=bool(tr["valid"]), yaw_deg=float(tr["yaw_deg"]),
            yaw_rate=float(tr["yaw_rate_dps"]), pitch_deg=float(tr["pitch_deg"]),
            pitch_rate=float(tr["pitch_rate_dps"]), distance_m=float(tr["dist_m"]),
            target_id=int(self._last_target_id), interval_s=float(pose_age))
        self.last_decision = decision
        self.last_aligned = bool(aligned_now)
        self.last_first_ready = bool(first_ready)
        plate_pi = int(sol.get("plate_index", -1)) if self.multi_plate else -1
        cmd = AimCommand(float(cmd_yaw), float(cmd_pitch), bool(fire), 0, plate_pi)
        self.last_cmd = cmd
        self._expire_commit(now)
        return cmd

    # ------------------------------------------------------------------
    def _expire_commit(self, now: float):
        if self.commit is not None and now > float(self.commit["t_fire"]) + 0.03:
            self.commit = None

    def _ramp_command(self, goal_yaw: float, goal_pitch: float, now: float) -> tuple:
        """O1：出膛前把指令角平滑到“冲击时刻解”。

        用 **smoothstep 规划**（起点=开火拍指令，终点=出膛前 12 ms，末端速率为 0），
        而不是限速直线 ramp：云台仿真/固件有速度前馈（lead≈2ζ/ωn+latency），
        斜率在出膛瞬间突然归零会留下“前馈残差过冲”，实测造成 ~0.7° 的出膛指向滞后。
        smoothstep 末端导数=0 → 前馈残差≈0，出膛时刻指向 = 冲击时刻解。
        """
        cm = self.commit
        if cm is None:
            return goal_yaw, goal_pitch
        t0 = float(cm.get("t_ramp0", cm.get("t_decision", now)))
        t1 = float(cm.get("t_ramp1", cm.get("t_fire", now + 1e-3)))
        from_y, from_p = cm.get("ramp_from", (float(self.last_cmd.yaw_deg),
                                             float(self.last_cmd.pitch_deg)))
        if t1 <= t0 + 1e-6:
            s = 1.0
        else:
            s = (float(now) - t0) / (t1 - t0)
            s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
            s = s * s * (3.0 - 2.0 * s)          # smoothstep（末端速率 0）
        out = (float(from_y) + _wrap(goal_yaw - from_y) * s,
               float(from_p) + (goal_pitch - from_p) * s)
        self._slew_hold = out
        return out

    def _shape_command(self, aim_yaw: float, aim_pitch: float, now: float) -> tuple:
        """O2：指令变化率限幅（抑制速度前馈对阶跃的过冲）；O2 关 = 直通。"""
        if not self.enabled["o2"]:
            self._slew_hold = None
            return aim_yaw, aim_pitch
        max_step = max(0.2, float(self.params.max_cmd_rate_dps)
                       / max(1.0, self.control_hz))
        prev = self._slew_hold
        if prev is None:
            prev = (self.last_cmd.yaw_deg, self.last_cmd.pitch_deg)
        dy = max(-max_step, min(max_step, _wrap(aim_yaw - prev[0])))
        dp = max(-max_step, min(max_step, aim_pitch - prev[1]))
        out = (prev[0] + dy, prev[1] + dp)
        self._slew_hold = out
        return out

    def _aligned_check(self, sol: dict, state_yaw: float, state_pitch: float) -> bool:
        """基线口径的到位判据（hit_window：真实指向 vs 瞄准解 的角误差）。"""
        d = max(0.8, float(sol.get("dist_m", 3.0)))
        tol_y = max(float(self.gate.tol_yaw),
                    math.degrees(math.atan2(0.7 * (self.armor_w / 2.0 + BULLET_RADIUS_M), d)))
        tol_p = max(float(self.gate.tol),
                    math.degrees(math.atan2(0.7 * (self.armor_h / 2.0 + BULLET_RADIUS_M), d)))
        dy = abs(_wrap(state_yaw - float(sol["yaw_deg"])))
        dp = abs(state_pitch - float(sol["pitch_deg"]))
        ok = bool(dy <= tol_y and (not self.check_pitch or dp <= tol_p))
        self.last_err = max(dy, dp if self.check_pitch else 0.0)
        return ok

    def _evaluate_gate(self, now: float, sol: dict, cand_fire: float,
                       hard_stale: bool, n_obs: int, sol_now: Optional[dict] = None) -> GateResult:
        """O4：计算 impact 时刻预测脱靶量（mm）并判定。"""
        a = float(self.params.gate_rev_ema)
        self._gate_rev_ema_y = a * abs(float(self._rev_yaw)) + (1 - a) * self._gate_rev_ema_y
        self._gate_rev_ema_p = a * abs(float(self._rev_pitch)) + (1 - a) * self._gate_rev_ema_p
        settle = max(0.0, float(cand_fire) - now)
        if self.params.gate_actual_state:
            ref = sol_now if (sol_now and sol_now.get("valid")) else sol
            track_y = _wrap(self._cur_state_yaw - float(ref["yaw_deg"]))
            track_p = float(self._cur_state_pitch) - float(ref["pitch_deg"])
        else:
            track_y = _wrap(self.last_cmd.yaw_deg - float(sol["yaw_deg"]))
            track_p = float(self.last_cmd.pitch_deg) - float(sol["pitch_deg"])
        gin = GateInput(
            dist_m=float(sol.get("dist_m", 3.0)),
            rev_yaw_deg=self._gate_rev_ema_y, rev_pitch_deg=self._gate_rev_ema_p,
            step_yaw_deg=0.0, step_pitch_deg=0.0,
            track_yaw_deg=track_y,
            track_pitch_deg=track_p,
            rate_yaw_dps=float(sol.get("yaw_rate_dps", 0.0)),
            rate_pitch_dps=float(sol.get("pitch_rate_dps", 0.0)),
            settle_s=float(settle),
            facing=sol.get("facing") if self.enabled["o3"] else None,
            stale=bool(hard_stale), n_obs=int(n_obs),
            spin=bool(sol.get("spin", False)))
        res = self.impact_gate.evaluate(gin)
        self._last_gate_ok = bool(res.ok) and not hard_stale
        return res


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _wrap(deg: float) -> float:
    """角度差归一到 (-180, 180]。"""
    d = float(deg) % 360.0
    if d > 180.0:
        d -= 360.0
    return d


def make_optimized_controller(cfg: dict, ball, scn, ablate: Optional[Sequence[str]] = None,
                              params: Optional[OptParams] = None) -> OptimizedController:
    """工厂（与 ``league_sim.make_controller`` 兼容的构造入口）。"""
    return OptimizedController(cfg, ball, scn, ablate=ablate, params=params)
