"""重装机器人（英雄）物理模型：整机几何、相机/炮口位姿、云台力矩、弹丸外弹道。

本模块是纯几何/物理计算，不连接任何硬件。给 ``autoaim/hero_sim.py``（增强版闭环仿真）
与 ``tools/hero_view.py``（实时 3D 可视化）共用。

坐标约定与 ``league_sim`` 完全一致
----------------------------------
- 世界系：``x`` 右、``y`` 前、``z`` 上（右手系，m）。
- 云台转轴（pivot）在 ``(0, 0, pivot_height_m)``。
- 机器人系（瞄准基）::

      fwd  = (-cosψ sinθ, cosψ cosθ, sinθ)   # 相机/炮管指向
      left = (-cosθ, -sinθ, 0)               # 水平左
      up   = fwd × left

- 机器人局部安装偏移用 ``(fwd, left, up)`` 米表示，随 yaw/pitch 一起旋转。
  相机偏移默认 ``(0.10, 0, 0)``，与 ``config/competition_live.yaml`` 外参 ``t`` 一致；
  炮口在两轴转轴前下方，默认 ``(0.36, 0, -0.075)``。
- 随机体固定（不随云台转动）的部件（底盘、轮子）在 yaw=0 时 x=右、y=前、z=上。

物理参数说明
------------
- 云台：转动惯量、粘性阻尼、库仑摩擦、力矩上限、角速度上限、齿隙（仅展示/遥测）。
- 弹丸：42.5 mm、质量 0.21 kg、初速 16 m/s、阻力 ``a = -k |v_rel| v_rel``、
  重力、风、自旋侧偏（Magnus 等效恒定侧向加速度，沿发射时的 left 方向）。
- 后坐力：每次出膛给俯仰轴一个瞬态冲量（可视化叠加在云台俯仰上，指数衰减）。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np

GRAVITY_MPS2 = 9.81
BULLET_RADIUS_M = 0.02125


# ---------------------------------------------------------------------------
# 基础几何（与 league_sim.aim_basis 定义一致，独立实现便于单测对照）
# ---------------------------------------------------------------------------
def aim_basis(yaw_deg: float, pitch_deg: float):
    """返回 (fwd, left, up) 三个世界系单位行向量（与 league_sim.aim_basis 相同）。"""
    th, ps = math.radians(float(yaw_deg)), math.radians(float(pitch_deg))
    cth, sth, cps, sps = math.cos(th), math.sin(th), math.cos(ps), math.sin(ps)
    fwd = np.array([-cps * sth, cps * cth, sps], float)
    left = np.array([-cth, -sth, 0.0], float)
    up = np.cross(fwd, left)
    return fwd, left, up


def aim_angles(direction: Sequence[float]):
    """世界方向 → (yaw_deg, pitch_deg)，与 PnP/云台指令同一约定。"""
    d = np.asarray(direction, float)
    yaw = math.degrees(math.atan2(-d[0], d[1]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    return yaw, pitch


@dataclass
class HeroRobotSpec:
    """重装机器人（英雄）整机参数。长度 m、质量 kg、惯量 kg·m²、力矩 N·m。"""

    # ---- 底盘 / 行走机构（仅几何与显示）----
    chassis_width_m: float = 0.58       # x（左右）
    chassis_length_m: float = 0.66      # y（前后）
    chassis_height_m: float = 0.19
    chassis_mass_kg: float = 28.0
    wheel_radius_m: float = 0.10
    wheel_width_m: float = 0.095
    wheelbase_m: float = 0.42           # 前后轮距
    track_width_m: float = 0.48         # 左右轮距
    ground_clearance_m: float = 0.045

    # ---- 云台（yaw 轴竖直 / pitch 轴水平左右）----
    pivot_height_m: float = 0.35        # 云台转轴（两轴交点）离地高度
    yaw_inertia_kgm2: float = 0.42
    pitch_inertia_kgm2: float = 0.085
    yaw_max_torque_nm: float = 12.0
    pitch_max_torque_nm: float = 5.0
    yaw_viscous_damping: float = 0.55   # N·m·s/rad
    pitch_viscous_damping: float = 0.18
    yaw_coulomb_nm: float = 0.25
    pitch_coulomb_nm: float = 0.08
    yaw_max_speed_dps: float = 720.0
    pitch_max_speed_dps: float = 360.0
    yaw_backlash_deg: float = 0.03
    pitch_backlash_deg: float = 0.03
    pitch_gravity_torque_nm: float = 0.22   # 俯仰组件偏心重力矩幅值
    turret_mass_kg: float = 4.2

    # ---- 相机（安装在 pitch 组件上，偏移在机器人系）----
    camera_offset_fwd_m: float = 0.10
    camera_offset_left_m: float = 0.0
    camera_offset_up_m: float = 0.0
    camera_body_w_m: float = 0.075      # x
    camera_body_l_m: float = 0.088      # y（前后）
    camera_body_h_m: float = 0.072      # z
    camera_lens_radius_m: float = 0.024
    camera_lens_len_m: float = 0.030
    camera_mass_kg: float = 0.35
    camera_fx_px: float = 1301.3619
    camera_fy_px: float = 1301.3619
    camera_width_px: int = 640
    camera_height_px: int = 640

    # ---- 炮口 / 身管（偏移在机器人系）----
    muzzle_offset_fwd_m: float = 0.36
    muzzle_offset_left_m: float = 0.0
    muzzle_offset_up_m: float = -0.075
    barrel_start_fwd_m: float = 0.055
    barrel_radius_m: float = 0.0225
    barrel_inner_radius_m: float = 0.0212
    muzzle_brake_radius_m: float = 0.030
    muzzle_brake_len_m: float = 0.055
    recoil_pitch_kick_deg: float = 0.34     # 单发后坐给俯仰轴的瞬态仰角（°）
    recoil_recover_s: float = 0.075        # 后坐指数恢复时间常数 s

    # ---- 42 mm 弹丸 ----
    projectile_mass_kg: float = 0.21
    projectile_radius_m: float = BULLET_RADIUS_M
    v0_mps: float = 12.0               # 重装实测弹丸初速 12 m/s（原 16 为英雄旧标定）
    drag_k: float = 0.0043965           # a = -k |v_rel| v_rel
    gravity_mps2: float = GRAVITY_MPS2
    spin_drift_mps2: float = 0.04       # 自旋侧偏等效侧向加速度（沿发射时 left）
    wind_x_mps: float = 0.0
    wind_y_mps: float = 0.0

    # ---- 装甲板 / 靶标 ----
    armor_radius_m: float = 0.35
    armor_height_m: float = 0.30

    # ------------------------------------------------------------------
    # 位姿计算
    # ------------------------------------------------------------------
    def camera_offset(self) -> np.ndarray:
        """相机原点相对云台转轴（fwd, left, up）m。"""
        return np.array([self.camera_offset_fwd_m, self.camera_offset_left_m,
                         self.camera_offset_up_m], float)

    def muzzle_offset(self) -> np.ndarray:
        """炮口相对云台转轴（fwd, left, up）m。"""
        return np.array([self.muzzle_offset_fwd_m, self.muzzle_offset_left_m,
                         self.muzzle_offset_up_m], float)

    def local_to_world(self, pivot: Sequence[float], yaw_deg: float, pitch_deg: float,
                       fwd_m: float, left_m: float = 0.0, up_m: float = 0.0) -> np.ndarray:
        fwd, left, up = aim_basis(yaw_deg, pitch_deg)
        return (np.asarray(pivot, float) + fwd_m * fwd + left_m * left + up_m * up)

    def camera_position(self, pivot: Sequence[float], yaw_deg: float,
                        pitch_deg: float) -> np.ndarray:
        c = self.camera_offset()
        return self.local_to_world(pivot, yaw_deg, pitch_deg, c[0], c[1], c[2])

    def muzzle_position(self, pivot: Sequence[float], yaw_deg: float,
                        pitch_deg: float) -> np.ndarray:
        m = self.muzzle_offset()
        return self.local_to_world(pivot, yaw_deg, pitch_deg, m[0], m[1], m[2])

    def muzzle_direction(self, yaw_deg: float, pitch_deg: float) -> np.ndarray:
        fwd, _, _ = aim_basis(yaw_deg, pitch_deg)
        return fwd

    def camera_basis(self, yaw_deg: float, pitch_deg: float):
        """相机视图基（Three.js 用）：right, up, back（+z 为相机后方）。"""
        fwd, left, up = aim_basis(yaw_deg, pitch_deg)
        return -left, up, -fwd

    # ------------------------------------------------------------------
    # 云台遥测（由相邻帧角速度估算）
    # ------------------------------------------------------------------
    @staticmethod
    def _single_axis_torque(inertia, damping, coulomb, rate_dps, acc_dps2,
                            extra_nm: float = 0.0) -> dict:
        w = math.radians(rate_dps)
        alpha = math.radians(acc_dps2)
        tau_inertial = inertia * alpha
        tau_damp = damping * w
        tau_coulomb = coulomb * (1.0 if w > 1e-6 else (-1.0 if w < -1e-6 else 0.0))
        tau = tau_inertial + tau_damp + tau_coulomb + extra_nm
        return {"torque_nm": tau, "inertial_nm": tau_inertial,
                "damping_nm": tau_damp, "coulomb_nm": tau_coulomb,
                "power_w": tau * w}

    def gimbal_telemetry(self, yaw_rate_dps: float, pitch_rate_dps: float,
                         yaw_acc_dps2: float, pitch_acc_dps2: float,
                         pitch_deg: float = 0.0) -> dict:
        """根据角速度/角加速度估算驱动力矩（N·m）与功率（W）。"""
        yaw = self._single_axis_torque(
            self.yaw_inertia_kgm2, self.yaw_viscous_damping, self.yaw_coulomb_nm,
            yaw_rate_dps, yaw_acc_dps2)
        grav = self.pitch_gravity_torque_nm * math.cos(math.radians(pitch_deg))
        pitch = self._single_axis_torque(
            self.pitch_inertia_kgm2, self.pitch_viscous_damping, self.pitch_coulomb_nm,
            pitch_rate_dps, pitch_acc_dps2, extra_nm=grav)
        out = {}
        for name, d, tmax in (("yaw", yaw, self.yaw_max_torque_nm),
                              ("pitch", pitch, self.pitch_max_torque_nm)):
            d = dict(d)
            d["max_torque_nm"] = float(tmax)
            d["saturation"] = abs(d["torque_nm"]) / max(tmax, 1e-9)
            d["torque_limited"] = abs(d["torque_nm"]) > tmax
            out[name] = d
        out["gravity_torque_nm"] = grav
        return out

    # ------------------------------------------------------------------
    # 弹丸外弹道（世界系 RK4；阻力相对风、重力、自旋侧偏）
    # ------------------------------------------------------------------
    def launch_kinematics(self, pivot: Sequence[float], yaw_deg: float, pitch_deg: float,
                          v0: Optional[float] = None, spin_accel: Optional[float] = None,
                          wind: Optional[Sequence[float]] = None) -> dict:
        """炮口处弹丸初始状态（位置、速度矢量、相对气流的初速）。"""
        p = self.muzzle_position(pivot, yaw_deg, pitch_deg)
        fwd, left, _up = aim_basis(yaw_deg, pitch_deg)
        speed = float(self.v0_mps if v0 is None else v0)
        vel = speed * fwd
        wx, wy = (self.wind_x_mps, self.wind_y_mps) if wind is None else (
            float(wind[0]), float(wind[1]))
        wa = np.array([wx, wy, 0.0], float)
        drift = float(self.spin_drift_mps2 if spin_accel is None else spin_accel)
        return {"position_m": p, "velocity_mps": vel, "fwd": fwd, "left": left,
                "speed_mps": speed, "wind_mps": wa, "spin_accel_mps2": drift,
                "drift_dir": left}


def integrate_projectile(spec: HeroRobotSpec, t_fire: float,
                         launch_pos: Sequence[float], yaw_deg: float, pitch_deg: float,
                         v0: float, wind: Optional[Sequence[float]] = None,
                         dt: float = 5e-4, max_flight: float = 0.9,
                         spin_accel: Optional[float] = None, drag_k: Optional[float] = None):
    """世界系 3D RK4 弹道，返回 ``(ts, pos, vel)``（ts[0] == t_fire）。

    与 ``league_sim.integrate_projectile`` 同一套阻力模型（``a=-k|v_rel|v_rel-g z``），
    额外支持沿发射时 ``left`` 方向的恒定自旋侧偏加速度。
    """
    fwd, left, _up = aim_basis(yaw_deg, pitch_deg)
    k = float(spec.drag_k if drag_k is None else drag_k)
    g = float(spec.gravity_mps2)
    drift = float(spec.spin_drift_mps2 if spin_accel is None else spin_accel)
    ax_d = drift * left
    x, y, z = (float(launch_pos[0]), float(launch_pos[1]), float(launch_pos[2]))
    vx, vy, vz = v0 * float(fwd[0]), v0 * float(fwd[1]), v0 * float(fwd[2])
    if wind is None:
        wx, wy = float(spec.wind_x_mps), float(spec.wind_y_mps)
    else:
        wx, wy = float(wind[0]), float(wind[1])
    wz = 0.0
    ts = [float(t_fire)]
    pos = [(x, y, z)]
    vel = [(vx, vy, vz)]
    n_steps = int(max_flight / dt) + 1
    t = float(t_fire)
    dt2 = 0.5 * dt
    for _ in range(n_steps):
        # RK4（k1..k4 的加速度）
        rx, ry, rz = vx - wx, vy - wy, vz - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax1, ay1, az1 = -k * sp * rx + ax_d[0], -k * sp * ry + ax_d[1], -g - k * sp * rz
        vx2, vy2, vz2 = vx + dt2 * ax1, vy + dt2 * ay1, vz + dt2 * az1
        rx, ry, rz = vx2 - wx, vy2 - wy, vz2 - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax2, ay2, az2 = -k * sp * rx + ax_d[0], -k * sp * ry + ax_d[1], -g - k * sp * rz
        vx3, vy3, vz3 = vx + dt2 * ax2, vy + dt2 * ay2, vz + dt2 * az2
        rx, ry, rz = vx3 - wx, vy3 - wy, vz3 - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax3, ay3, az3 = -k * sp * rx + ax_d[0], -k * sp * ry + ax_d[1], -g - k * sp * rz
        vx4, vy4, vz4 = vx + dt * ax3, vy + dt * ay3, vz + dt * az3
        rx, ry, rz = vx4 - wx, vy4 - wy, vz4 - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax4, ay4, az4 = -k * sp * rx + ax_d[0], -k * sp * ry + ax_d[1], -g - k * sp * rz
        x += dt * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4) / 6.0
        y += dt * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4) / 6.0
        z += dt * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4) / 6.0
        vx += dt * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4) / 6.0
        vy += dt * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4) / 6.0
        vz += dt * (az1 + 2.0 * az2 + 2.0 * az3 + az4) / 6.0
        t += dt
        ts.append(t)
        pos.append((x, y, z))
        vel.append((vx, vy, vz))
    return np.asarray(ts, float), np.asarray(pos, float), np.asarray(vel, float)


def kinetic_energy_j(spec: HeroRobotSpec, speed_mps: float) -> float:
    return 0.5 * spec.projectile_mass_kg * float(speed_mps) ** 2


def recoil_recovery(spec: HeroRobotSpec, dt_since_fire: float) -> float:
    """出膛后 dt 秒的俯仰后坐角（°）：指数衰减。"""
    if dt_since_fire < 0.0:
        return 0.0
    return float(spec.recoil_pitch_kick_deg) * math.exp(-float(dt_since_fire) /
                                                         max(1e-6, spec.recoil_recover_s))


def spec_to_dict(spec: HeroRobotSpec) -> dict:
    d = asdict(spec)
    # 方便前端直接读取的派生字段
    d["camera_offset_m"] = {"fwd": spec.camera_offset_fwd_m,
                            "left": spec.camera_offset_left_m,
                            "up": spec.camera_offset_up_m}
    d["muzzle_offset_m"] = {"fwd": spec.muzzle_offset_fwd_m,
                            "left": spec.muzzle_offset_left_m,
                            "up": spec.muzzle_offset_up_m}
    d["muzzle_speed_default_mps"] = spec.v0_mps
    d["bullet_kinetic_energy_j"] = kinetic_energy_j(spec, spec.v0_mps)
    return d


def spec_from_overrides(base: Optional[HeroRobotSpec] = None, **kw) -> HeroRobotSpec:
    """从默认 spec 复制并覆盖子集字段（拒绝未知字段）。"""
    spec = HeroRobotSpec(**asdict(base or HeroRobotSpec()))
    for k, v in kw.items():
        if v is None:
            continue
        if not hasattr(spec, k):
            raise KeyError(f"unknown HeroRobotSpec field: {k}")
        setattr(spec, k, type(getattr(spec, k))(v) if not isinstance(v, bool) else v)
    return spec
