"""真机 dry-run 的“模拟发弹”引擎（sim only —— 不碰硬件、绝不发真实弹）。

定位
----
真机测试时 `live_follow` / `live_simfire` 只把云台目标角下发给下位机（`fire=False`）。
本模块在**主机侧**假设“如果此刻允许发弹，会发生什么”，直接复用 `league_sim` 的：

- 世界/目标运动模型（`SpinMotion` 4 板小陀螺 / 单板 / 静止；`ScenarioConfig`）；
- 42mm 弹丸 3D RK4 弹道积分（`integrate_projectile`，与 `Ballistics` 同一物理参数）；
- 移动/旋转板正面穿板 + 板面 (u,v) 落点 + `hit_touch`/`hit_strict` 判定
  （`hit_test_any_plate`，板矩形膨胀 21.25 mm 弹丸半径 = touch）。

真机提供的是“观测”（PnP 的板心视线角/距离、云台反馈、指令角、时间戳），引擎据此：
1. 把观测到的板心反投影到世界系（`aim_optimized.reconstruct_position`），
   对 4 板/单板小陀螺求**相位对齐** `phase_shift_s`，使仿真靶的旋转相位与真实靶一致；
2. 按 `fire_schedule`（决策 + pre_fire + launch_delay + 10 Hz 出膛量化）排定模拟发弹；
3. 出膛时刻用**云台真实指向**（串口反馈；无串口时用当前指令角）作为出膛方向，
   叠加可选散布（默认 0，纯评估；可开启与 sim 同口径的 aim_sigma/v0_sigma）；
4. 积分弹道并对旋转板做命中判定，输出逐发记录与命中率汇总。

口径约定（与 league_sim 完全一致，见 docs/plan/LEAGUE_SIM_SPEC_20261221.md）：
世界系 x 右、y 前、z 上；`aim_basis(yaw,pitch)` 同上位机约定；靶板中心高
= `armor_height_m`（默认 0.30 m）；出膛点在转轴 `(0,0,pivot_height_m)`；
时间：`t_fire` 等为相对引擎 `t0_wall` 的秒（`τ = wall − t0_wall`）。

**所有数值都是 sim 结果，不冒充实弹。**
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .aim_optimized import fire_schedule, reconstruct_position
from .league_sim import (
    PLATE_SIZES,
    aim_basis,
    ScenarioConfig,
    hit_test_any_plate,
    integrate_projectile,
    make_motion,
)

SIMFIRE_VERSION = 2
_EPS = 1e-9

# P1-1 弹速单一来源：sim 独立运行时的弹道/炮口默认口径只在此一处定义。
# 仅 sim 读取（live 代码显式传 --sim-v0 / 读 competition_live.yaml，不读本文件）。
_SIM_BALLISTICS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config", "simfire_ballistics.json")
_SIM_BALLISTICS_FALLBACK = {
    "v0": 16.0, "k_drag": 0.0043965, "g": 9.81,
    "launch_delay_s": 0.165, "pre_fire_s": 0.122,
    "muzzle_forward_m": 0.0, "muzzle_up_m": 0.0,
}


def _load_sim_ballistics():
    vals = dict(_SIM_BALLISTICS_FALLBACK)
    try:
        with open(_SIM_BALLISTICS_FILE, encoding="utf-8") as fh:
            raw = json.load(fh)
        for k in list(vals):
            if k in raw:
                vals[k] = float(raw[k])
        return vals, _SIM_BALLISTICS_FILE
    except Exception:
        return vals, "builtin-fallback"


SIM_BALLISTICS, SIM_BALLISTICS_SOURCE = _load_sim_ballistics()


def _wrap_mod(x_deg: float, period_deg: float) -> float:
    """把角度残差折到 [-period/2, +period/2)。"""
    p = float(period_deg)
    return (float(x_deg) + p / 2.0) % p - p / 2.0


def _r(v, nd=4):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, nd)


def percentile(vals, p: float) -> float:
    """线性插值百分位（与 league_sim.percentile 同口径）；空列表返回 0。"""
    v = sorted(float(x) for x in vals)
    if not v:
        return 0.0
    if len(v) == 1:
        return v[0]
    k = (len(v) - 1) * max(0.0, min(1.0, float(p) / 100.0))
    lo = int(math.floor(k))
    hi = min(len(v) - 1, lo + 1)
    w = k - lo
    return v[lo] * (1.0 - w) + v[hi] * w


@dataclass
class SimFireConfig:
    """模拟发弹引擎配置（默认 = 3 m 4 板小陀螺 540°/s 小装甲，即联盟赛常见工况）。"""

    # --- 场地/目标（与真机现场摆放一致）---
    plate: str = "small"              # small | large（PLATE_SIZES）
    distance_m: float = 3.0           # 靶机中心到本机中心的水平距离（真机现场实测）
    azimuth_deg: float = 0.0          # 靶机方位角（+ 向左，与 aim_basis 同约定）
    spin_dps: float = 540.0           # 整机自转角速度 °/s（1.5 圈/秒 = 90 rpm）
    n_plates: int = 4                 # 1..4（4 = spin4 四板 90° 等分）
    armor_radius_m: float = 0.35      # 板心到整机转轴半径
    armor_height_m: float = 0.30      # 板心高度（也是 sim 命中判定的板心 z）
    pivot_height_m: float = 0.35      # 云台转轴高度 = 出膛点高度
    cam_offset_m: float = 0.10        # 相机在转轴前方距离（外参 t 模长）
    # 炮口外参（0 = 旧行为：出膛点=云台转轴，与历史 trace 可比）。物理模式取 0.155/0.10。
    muzzle_forward_m: float = SIM_BALLISTICS["muzzle_forward_m"]  # 炮口沿瞄准向前的偏移
    muzzle_up_m: float = SIM_BALLISTICS["muzzle_up_m"]            # 炮口相对转轴的抬高
    bullet_radius_m: float = 0.02125  # 42.5mm 弹丸半径（touch 判定膨胀）
    # --- 弹道（与 competition_live.yaml ballistics 同口径）---
    v0: float = SIM_BALLISTICS["v0"]
    k_drag: float = SIM_BALLISTICS["k_drag"]
    g: float = SIM_BALLISTICS["g"]
    launch_delay_s: float = SIM_BALLISTICS["launch_delay_s"]
    pre_fire_s: float = SIM_BALLISTICS["pre_fire_s"]
    quantize_s: float = 0.1           # 10 Hz 出膛量化
    # --- 发弹节拍/散布（默认纯评估无额外散布）---
    cooldown_s: float = 1.0
    aim_sigma_yaw_deg: float = 0.0
    aim_sigma_pitch_deg: float = 0.0
    v0_sigma: float = 0.0
    wind_x_mps: float = 0.0
    wind_y_mps: float = 0.0
    max_shots: int = 10000
    seed: int = 0
    # 观测锚定（P0-3）：|观测 ω| 低于该阈值判静止靶（冻结，不随 wb_omega 抖动翻转）
    anchor_static_dps: float = 12.0

    def __post_init__(self):
        if self.plate not in PLATE_SIZES:
            raise ValueError(f"unknown plate {self.plate!r}; known {tuple(PLATE_SIZES)}")
        if int(self.n_plates) not in (1, 2, 3, 4):
            raise ValueError(f"n_plates must be 1..4, got {self.n_plates!r}")
        if self.distance_m <= 0.4:
            raise ValueError("distance_m must be > 0.4")


class _ShiftedMotion:
    """把 TargetMotion 的时钟平移 `shift_s`（相位对齐用）。

    只暴露 `hit_test_any_plate` / `plate_arrays` 需要的接口；`plate_arrays(ts)` 按
    `ts + shift_s` 查询底层模型，于是“模型在 τ 时刻的相位”= 底层模型在 τ+shift 的相位。
    """

    def __init__(self, base, shift_s: float = 0.0):
        self.base = base
        self.shift_s = float(shift_s)

    @property
    def plate_offsets_deg(self):
        return self.base.plate_offsets_deg

    @property
    def spin(self):
        return bool(getattr(self.base, "spin", False))

    @property
    def x0(self):
        return float(self.base.x0)

    @property
    def y0(self):
        return float(self.base.y0)

    def plate_arrays(self, times, index: int = 0) -> dict:
        t = np.atleast_1d(np.asarray(times, float)) + self.shift_s
        return self.base.plate_arrays(t, index)


class SimFireEngine:
    """模拟发弹引擎：外部每帧喂 `wall` 时刻、云台指向与（可选）PnP 观测。

    典型用法（见 `autoaim/live_simfire.py`）::

        eng = SimFireEngine(SimFireConfig(distance_m=3.0, plate="small"), t0_wall=time.time())
        # 每帧：
        eng.align_observation(pose.yaw_deg, pose.pitch_deg, pose.distance_m, now_wall)
        if ready and eng.can_decide(now_wall):
            eng.request_shot(now_wall, yaw_cmd, pitch_cmd, state_yaw=..., state_pitch=...)
        events = eng.update(now_wall, point_yaw, point_pitch)   # 到点出膛 → 积分 → 判中
    """

    def __init__(self, cfg: Optional[SimFireConfig] = None, t0_wall: Optional[float] = None):
        self.cfg = cfg or SimFireConfig()
        c = self.cfg
        self.armor_w, self.armor_h = PLATE_SIZES[c.plate]
        self.pivot = np.array([0.0, 0.0, float(c.pivot_height_m)], float)
        self.launch_pos = self.pivot.copy()
        self.wind = np.array([float(c.wind_x_mps), float(c.wind_y_mps), 0.0], float)
        self.rng = np.random.default_rng(int(c.seed))

        if int(c.n_plates) == 4:
            motion_id = f"spin4_{float(c.spin_dps):g}"
            plates = 4
        elif abs(float(c.spin_dps)) <= 1e-9:
            motion_id = "static"
            plates = int(c.n_plates)
        else:
            motion_id = "spin_custom"
            plates = int(c.n_plates)
        self.motion_id = motion_id
        self.scn = ScenarioConfig(
            motion=motion_id, distance_m=float(c.distance_m), azimuth_deg=float(c.azimuth_deg),
            plate=c.plate, plates=plates, armor_radius_m=float(c.armor_radius_m),
            armor_height_m=float(c.armor_height_m), pivot_height_m=float(c.pivot_height_m),
            custom_spin_dps=float(c.spin_dps), duration_s=1.0,
            wind_x_mps=float(c.wind_x_mps), wind_y_mps=float(c.wind_y_mps), max_shots=int(c.max_shots),
        )
        self.base_motion = make_motion(self.scn, np.random.default_rng(int(c.seed)))
        self.motion = _ShiftedMotion(self.base_motion, 0.0)
        self.target_pivot_xy = np.array([self.base_motion.x0, self.base_motion.y0], float)
        self.heading0_deg = float(self.base_motion.heading0_deg)
        self.t0_wall = float(t0_wall) if t0_wall is not None else None

        # 相位对齐状态
        self.phase_shift_s = 0.0
        self.phase_aligned = False
        self.phase_samples = 0
        self.phase_last_resid_deg = None
        self.last_align_reject = ""
        # 观测锚定状态（默认关闭：只有显式调用 anchor_motion() 才改写世界运动）
        self.motion_anchored = False
        self.anchor_info: Optional[dict] = None

        # 发弹状态
        self.pending: list[dict] = []
        self.shots: list[dict] = []
        self._last_decision_t: Optional[float] = None
        self._next_shot_id = 1
        self.skipped_cooldown = 0

    # ------------------------------------------------------------------ 时钟
    def rel_time(self, wall: float) -> float:
        if self.t0_wall is None:
            self.t0_wall = float(wall)
        return float(wall) - self.t0_wall

    def _wrap_phase_s(self, shift_s: float) -> float:
        """把相位平移量折回一个板间距周期内（只影响数值大小，不影响相位）。"""
        c = self.cfg
        omega = float(c.spin_dps)
        if abs(omega) < 1e-9:
            return 0.0
        spacing = 360.0 / max(1, int(c.n_plates)) if int(c.n_plates) > 1 else 360.0
        period_s = abs(spacing / omega)
        if period_s <= 1e-9:
            return 0.0
        if omega > 0:
            return ((shift_s + period_s / 2.0) % period_s) - period_s / 2.0
        return -(((shift_s + period_s / 2.0) % period_s) - period_s / 2.0)

    def set_phase_shift(self, shift_s: float):
        self.phase_shift_s = self._wrap_phase_s(float(shift_s))
        self.motion.shift_s = self.phase_shift_s
        self.phase_aligned = True

    # ------------------------------------------------------------------ 相位对齐
    def align_observation(self, pose_yaw_deg: float, pose_pitch_deg: float,
                          distance_m: float, wall: float, r_tol_m: Optional[float] = None) -> bool:
        """用一帧 PnP 观测对齐目标旋转相位（4 板/单板小陀螺）。

        观测 → 板心世界坐标（`reconstruct_position`）→ 相对靶心的径向方向给出
        该板法向方位角 χ_obs → 求时钟平移使模型在该时刻的板方位角 = χ_obs（4 板按 90°
        取模，不需知道是哪块板）。静止靶只标记 aligned，不改进相位。
        返回是否成功（几何不自洽/距离不匹配/无旋转时返回 False，不污染相位）。
        """
        c = self.cfg
        if self.t0_wall is None:
            self.t0_wall = float(wall)
        tau = self.rel_time(wall)
        try:
            pos = reconstruct_position(float(pose_yaw_deg), float(pose_pitch_deg),
                                       float(distance_m), self.pivot, float(c.cam_offset_m))
            rel = np.asarray(pos[:2], float) - self.target_pivot_xy
            r = float(math.hypot(rel[0], rel[1]))
        except Exception:
            self.last_align_reject = "reconstruct_fail"
            return False
        if r < 1e-6 or not math.isfinite(r):
            self.last_align_reject = "degenerate"
            return False
        tol = float(r_tol_m) if r_tol_m is not None else max(0.12, 0.04 * float(c.distance_m))
        if abs(r - float(c.armor_radius_m)) > tol:
            self.last_align_reject = f"r={r:.3f}m != armor_radius={c.armor_radius_m:.3f}m"
            return False
        # 板法向 n=(nx,ny)=(-sinχ, cosχ) → χ = atan2(-nx, ny)（与 aim_basis 同角约定）
        nx, ny = rel[0] / r, rel[1] / r
        chi_obs = math.degrees(math.atan2(-nx, ny))
        omega = float(c.spin_dps)
        if abs(omega) < 1e-9:
            # 2026-12-26：静态多板（如 4 板 90° 静置靶）用观测到的板法向对齐朝向：
            # 只绕靶心旋转装甲板（改 heading0），不动靶心位置；相邻板按 spacing 自动同步。
            n_pl = len(getattr(self.base_motion, "plate_offsets_deg", (0.0,)))
            if n_pl > 1:
                spacing_ = 360.0 / n_pl
                resid_ = _wrap_mod(chi_obs - float(self.base_motion.heading0_deg), spacing_)
                self.base_motion.heading0_deg = float(self.base_motion.heading0_deg) + resid_
            self.phase_aligned = True
            self.phase_samples += 1
            self.phase_last_resid_deg = 0.0
            return True
        spacing = 360.0 / int(c.n_plates) if int(c.n_plates) > 1 else 360.0
        if self.phase_samples == 0:
            resid = _wrap_mod(chi_obs - (self.heading0_deg + omega * tau), spacing)
            shift_new = self._wrap_phase_s(resid / omega)
        else:
            cur_chi = self.heading0_deg + omega * (tau + self.phase_shift_s)
            resid = _wrap_mod(chi_obs - cur_chi, spacing)
            # 递推平均（gain=1/(n+1)）抑制单帧 PnP 噪声，同时允许慢漂移跟踪
            shift_new = self._wrap_phase_s(
                self.phase_shift_s + (resid / omega) / (self.phase_samples + 1.0))
        self.phase_shift_s = shift_new
        self.motion.shift_s = self.phase_shift_s
        self.phase_samples += 1
        self.phase_aligned = True
        self.phase_last_resid_deg = float(_wrap_mod(
            chi_obs - (self.heading0_deg + omega * (tau + self.phase_shift_s)), spacing))
        return True

    # ------------------------------------------------------------------ 观测锚定（P0-3）
    @staticmethod
    def _bearing_chi(taus, yaws, az_deg, dist_m, r_m):
        """方位射线 ∩ 靶心圆(半径 r) 近交点 → 板法向方位 χ（可见侧观测）。"""
        yaw = np.deg2rad(np.asarray(yaws, float))
        a = math.radians(float(az_deg))
        u = np.stack([-np.sin(yaw), np.cos(yaw)], 1)
        C = np.array([-float(dist_m) * math.sin(a), float(dist_m) * math.cos(a)], float)
        b = u @ C
        off = float(dist_m) * np.sin(yaw - a)
        disc = float(r_m) ** 2 - off * off
        ok = (disc >= 0.0) & (b > 0.0)
        s = b - np.sqrt(np.maximum(disc, 0.0))
        rel = s[:, None] * u - C
        chi = np.rad2deg(np.arctan2(-rel[:, 0], rel[:, 1]))
        return chi, ok

    @staticmethod
    def _fold_omega(t, chi, spacing, w_max, coarse=0.25):
        """圆周折叠集中度 |mean exp(2πi(χ/spacing − ω t/spacing))| 最大化求 ω（含符号）。"""
        t = np.asarray(t, float)
        chi = np.asarray(chi, float)
        ph = chi / float(spacing)
        ws = np.arange(-float(w_max), float(w_max) + 1e-9, float(coarse))
        conc = np.abs(np.exp(2j * np.pi * (ph[None, :] - ws[:, None] * (t[None, :] / spacing))).mean(axis=1))
        w0 = float(ws[int(np.argmax(conc))])
        fine = np.arange(w0 - coarse, w0 + coarse + 1e-9, 0.005)
        cf = np.abs(np.exp(2j * np.pi * (ph[None, :] - fine[:, None] * (t[None, :] / spacing))).mean(axis=1))
        k = int(np.argmax(cf))
        return float(fine[k]), float(cf[k])

    @staticmethod
    def _fold_conc(t, chi, spacing, w):
        z = np.exp(2j * np.pi * (np.asarray(chi, float) / spacing - float(w) * np.asarray(t, float) / spacing))
        return float(abs(z.mean()))

    # ------------------------------------------------------------------ 观测锚定（P0-3 / P2-d）
    def anchor_motion(self, obs_seq, static_dps: Optional[float] = None,
                      min_samples: int = 8, max_gap_s: float = 0.5,
                      r_tol_m: Optional[float] = None,
                      source: str = "obs_seq", omega_max_dps: float = 600.0,
                      center_refine: bool = True) -> dict:
        """按观测方位序列确定靶自转 ω/相位/中心，改写 sim 世界运动（默认不调用=旧行为）。

        obs_seq 每项可为 dict 或 4 元组（wall, yaw_deg, pitch_deg, distance_m）：
        - `wall`（绝对秒）或 `t`（相对引擎 t0 秒）；`yaw_deg`（或 yaw_raw/pose_yaw_deg）；
        - `distance_m`/`pitch_deg` 可缺省（缺省或距离噪声大时按「方位射线 ∩ 靶心圆」求 χ，
          不再用径向距离反投影，避免距离抖动放大成 χ 抖动）。
        估计量（P2-d）：
        1) 中心 (方位, 距离) 取候选（cfg 中心 / 方位中值区间中点+距离中位）中折叠集中度最大者，
           再局部网格细化（方位 ±0.5°、距离 ±0.25 m）；
        2) ω 由折叠集中度 |mean exp(2πi(χ/spacing − ω·t/spacing))| 粗扫(0.25 dps)+细扫(0.005 dps)
           最大化得到（含符号，不依赖解缠）；|ω|<static_dps 判静止；
        3) heading0 = χ − ω·t 的圆周均值（模 spacing），拟合残差 rms 记入报告；
        4) 锚定后同步更新引擎世界中心 (azimuth_deg/distance_m) 与 SpinMotion 参数。
        仅当样本足够且几何自洽时生效；返回锚定报告 dict（同时存 self.anchor_info）。
        """
        c = self.cfg
        n_pl = max(1, int(c.n_plates))
        spacing = 360.0 / n_pl if n_pl > 1 else 360.0
        r_arm = float(c.armor_radius_m)
        cam_off = float(c.cam_offset_m)
        tol = float(r_tol_m) if r_tol_m is not None else max(0.12, 0.04 * float(c.distance_m))
        thr = float(c.anchor_static_dps if static_dps is None else static_dps)
        az_prev, D_prev = float(c.azimuth_deg), float(c.distance_m)
        dz = float(c.armor_height_m) - float(c.pivot_height_m)

        raw, rejected = [], 0
        for ob in obs_seq:
            try:
                if isinstance(ob, dict):
                    yaw = ob.get("yaw_deg", ob.get("yaw_raw", ob.get("pose_yaw_deg")))
                    pitch = ob.get("pitch_deg", ob.get("pose_pitch_deg"))
                    dist = ob.get("distance_m", ob.get("dist"))
                    tau_in = ob.get("t")
                    wall = ob.get("wall")
                else:
                    wall, yaw, pitch, dist = ob[0], ob[1], ob[2], ob[3]
                    tau_in = None
                if yaw is None:
                    rejected += 1
                    continue
                tau = float(tau_in) if tau_in is not None else self.rel_time(float(wall))
                raw.append((tau, float(yaw),
                            None if dist is None else float(dist),
                            None if pitch is None else float(pitch)))
            except Exception:
                rejected += 1
        raw.sort(key=lambda x: x[0])
        runs, cur = [], []
        for p in raw:
            if cur and p[0] - cur[-1][0] > float(max_gap_s):
                runs.append(cur)
                cur = []
            cur.append(p)
        if cur:
            runs.append(cur)
        run = max(runs, key=len) if runs else []
        if len(run) < int(min_samples):
            info = {"applied": False, "source": str(source), "reason": "too_few_samples",
                    "n_obs": len(raw), "n_used": len(run), "n_rejected": rejected}
            self.anchor_info = info
            return dict(info)
        if len(run) > 480:
            idx = np.linspace(0, len(run) - 1, 480).round().astype(int)
            run = [run[i] for i in idx]
        taus = np.array([p[0] for p in run], float)
        yaws = np.array([p[1] for p in run], float)
        dists = [p[2] for p in run]
        pitches = [p[3] for p in run]

        # 3D 反投影（仅当距离可靠、点落在靶心圆上时才采用；实测 PnP 距离噪声大时不采用）
        pos3 = []
        for i in range(len(taus)):
            d_i = dists[i]
            if d_i is None:
                pos3.append(None)
                continue
            p_i = pitches[i]
            if p_i is None:
                p_i = math.degrees(math.asin(max(-1.0, min(1.0, dz / (d_i + cam_off)))))
            try:
                pp = reconstruct_position(float(yaws[i]), float(p_i), float(d_i), self.pivot, cam_off)
                pos3.append((float(pp[0]), float(pp[1])))
            except Exception:
                pos3.append(None)
        tol3 = 0.02

        def build_chi(az_c, D_c):
            """距离可靠 → 3D 反投影 χ；否则 方位射线 ∩ 靶心圆（可见侧板，抗距离抖动）。"""
            Cxy = np.array([-float(D_c) * math.sin(math.radians(az_c)),
                            float(D_c) * math.cos(math.radians(az_c))], float)
            chi3 = np.zeros(len(taus), float)
            ok3 = np.zeros(len(taus), bool)
            for i, pp in enumerate(pos3):
                if pp is None:
                    continue
                relx, rely = pp[0] - Cxy[0], pp[1] - Cxy[1]
                if abs(math.hypot(relx, rely) - r_arm) <= tol3:
                    chi3[i] = math.degrees(math.atan2(-relx, rely))
                    ok3[i] = True
            if int(ok3.sum()) >= max(int(min_samples), int(0.5 * len(taus))):
                return chi3, ok3
            chi_b, ok_b = self._bearing_chi(taus, yaws, az_c, D_c, r_arm)
            return np.array(chi_b, float), np.array(ok_b, bool)

        # 中心候选：cfg 中心 + 「方位中值区间中点 / 距离中位」自洽中心
        cands = [(az_prev, D_prev)]
        y_lo, y_hi = percentile(list(yaws), 1.0), percentile(list(yaws), 99.0)
        if (y_hi - y_lo) < 60.0:
            ok_d = [d for d in dists if d is not None]
            d_est = (float(np.median(ok_d)) + cam_off + 0.9 * r_arm) if ok_d else D_prev
            cands.append((0.5 * (y_lo + y_hi), float(d_est)))
        best = None
        n_min = int(min_samples)
        for az_i, D_i in cands:
            chi_i, ok_i = build_chi(az_i, D_i)
            n_ok = int(ok_i.sum())
            if n_ok < n_min or n_ok < 0.5 * len(taus):
                continue
            w_i, conc_i = self._fold_omega(taus[ok_i], chi_i[ok_i], spacing, omega_max_dps)
            if best is None or conc_i > best[0]:
                best = (conc_i, w_i, az_i, D_i, chi_i, ok_i)
        if best is None:
            info = {"applied": False, "source": str(source), "reason": "geometry_inconsistent",
                    "n_obs": len(raw), "n_used": len(taus), "n_rejected": rejected}
            self.anchor_info = info
            return dict(info)
        conc, w_s, az_c, D_c, chi, ok = best
        if center_refine:
            # 静止靶的方位角可由方位分布中值定；距离在纯方位观测下不可辨识 → 冻结 D 不细化
            dD_grid = [0.0] if abs(w_s) < thr else list(np.arange(-0.25, 0.251, 0.05))
            for _ in range(2):
                base_n = int(ok.sum())
                best_c = (conc, az_c, D_c)
                for daz in np.arange(-0.5, 0.501, 0.1):
                    for dD in dD_grid:
                        if daz == 0.0 and dD == 0.0:
                            continue
                        chi_t, ok_t = build_chi(az_c + float(daz), D_c + float(dD))
                        if int(ok_t.sum()) < max(n_min, int(0.9 * base_n)):
                            continue
                        ct = self._fold_conc(taus[ok_t], chi_t[ok_t], spacing, w_s)
                        if ct > best_c[0] + 1e-6:
                            best_c = (ct, az_c + float(daz), D_c + float(dD))
                if best_c[1] == az_c and best_c[2] == D_c:
                    break
                az_c, D_c = float(best_c[1]), float(best_c[2])
                chi, ok = build_chi(az_c, D_c)
                w_s, conc = self._fold_omega(taus[ok], chi[ok], spacing, omega_max_dps)
            conc = self._fold_conc(taus[ok], chi[ok], spacing, w_s)

        # 静态/旋转判定 + 相位 + 残差
        static = abs(w_s) < thr
        omega_used = 0.0 if static else float(w_s)
        ang = 2.0 * np.pi * (chi[ok] - omega_used * taus[ok]) / spacing
        chi0 = math.degrees(math.atan2(float(np.sin(ang).mean()),
                                       float(np.cos(ang).mean()))) * (spacing / 360.0)
        resid = ((chi[ok] - (chi0 + omega_used * taus[ok])) + spacing / 2.0) % spacing - spacing / 2.0
        rms = float(np.sqrt(np.mean(resid ** 2)))

        scn2 = replace(self.scn, motion="spin_custom", custom_spin_dps=float(omega_used),
                       plates=n_pl, distance_m=float(D_c), azimuth_deg=float(az_c))
        new_base = make_motion(scn2, np.random.default_rng(int(c.seed)))
        new_base.heading0_deg = float(chi0)
        self.scn = scn2
        self.base_motion = new_base
        self.motion = _ShiftedMotion(new_base, 0.0)
        self.heading0_deg = float(chi0)
        self.target_pivot_xy = np.array([new_base.x0, new_base.y0], float)
        self.cfg.azimuth_deg = float(az_c)
        self.cfg.distance_m = float(D_c)
        self.phase_shift_s = 0.0
        self.phase_samples = len(taus)
        self.phase_aligned = True
        self.phase_last_resid_deg = float(resid[-1])
        self.motion_anchored = True
        info = {
            "applied": True, "source": str(source), "estimator": "fold_concentration",
            "n_obs": len(raw), "n_used": len(taus),
            "n_rejected": rejected + int((~ok).sum()),
            "n_chi_valid": int(ok.sum()),
            "omega_obs_dps": _r(w_s, 3), "omega_dps": _r(omega_used, 3),
            "direction": 1 if omega_used > 0 else (-1 if omega_used < 0 else 0),
            "static": bool(static), "static_thr_dps": _r(thr, 3),
            "t_span_s": _r(float(taus[-1] - taus[0]), 3),
            "span_deg": _r(float(omega_used * (taus[-1] - taus[0])), 3),
            "fit_rms_deg": _r(rms, 3), "concentration": _r(conc, 4),
            "heading0_deg": _r(chi0, 3),
            "center": {"azimuth_deg": _r(az_c, 4), "distance_m": _r(D_c, 4),
                       "azimuth_prev_deg": _r(az_prev, 4), "distance_prev_m": _r(D_prev, 4)},
        }
        self.anchor_info = info
        return dict(info)

    def plate_state_at(self, tau: float) -> dict:
        """返回引擎相对时刻 τ 的全部板位姿（世界系）。"""
        n = len(self.motion.plate_offsets_deg)
        plates = []
        for k in range(n):
            arr = self.motion.plate_arrays([tau], k)
            plates.append({
                "index": k,
                "center": arr["centers"][0].astype(float),
                "normal": arr["normals"][0].astype(float),
                "u": arr["u"][0].astype(float),
                "v": arr["v"][0].astype(float),
            })
        return {"tau": float(tau), "plates": plates}

    def _muzzle_pos(self, yaw_deg: float, pitch_deg: float) -> np.ndarray:
        """出膛点 = 转轴 + 炮口外参（未配置偏移时返回转轴，保持历史口径）。"""
        c = self.cfg
        mf, mu = float(c.muzzle_forward_m), float(c.muzzle_up_m)
        if mf == 0.0 and mu == 0.0:
            return self.launch_pos
        fwd, _right, up = aim_basis(float(yaw_deg), float(pitch_deg))
        return (self.launch_pos + mf * np.asarray(fwd, float)
                + mu * np.asarray(up, float))

    # ------------------------------------------------------------------ 发弹调度
    def can_decide(self, wall: float) -> bool:
        τ = self.rel_time(wall)
        if len(self.shots) + len(self.pending) >= int(self.cfg.max_shots):
            return False
        if self._last_decision_t is not None and \
                τ - self._last_decision_t < float(self.cfg.cooldown_s) - 1e-9:
            return False
        return True

    def request_shot(self, wall: float, cmd_yaw_deg: float, cmd_pitch_deg: float,
                     state_yaw_deg: Optional[float] = None,
                     state_pitch_deg: Optional[float] = None,
                     distance_m: Optional[float] = None,
                     source: str = "track") -> Optional[dict]:
        """排定一次模拟发弹（决策）；到 `t_fire` 由 `update()` 真正“出膛”。"""
        if cmd_yaw_deg is None or cmd_pitch_deg is None:
            return None
        if not self.can_decide(wall):
            self.skipped_cooldown += 1
            return None
        c = self.cfg
        τ = self.rel_time(wall)
        t_launch, t_fire = fire_schedule(τ, c.pre_fire_s, c.launch_delay_s, c.quantize_s)
        rec = {
            "decision_id": len(self.shots) + len(self.pending) + 1,
            "t_decision": float(τ),
            "t_launch": float(t_launch),
            "t_fire": float(t_fire),
            "cmd_yaw": float(cmd_yaw_deg),
            "cmd_pitch": float(cmd_pitch_deg),
            "state_yaw": None if state_yaw_deg is None else float(state_yaw_deg),
            "state_pitch": None if state_pitch_deg is None else float(state_pitch_deg),
            "distance_m": None if distance_m is None else float(distance_m),
            "gate": str(source),
            "phase_aligned": bool(self.phase_aligned),
        }
        self.pending.append(rec)
        self._last_decision_t = τ
        return rec

    def _launch(self, p: dict, point_yaw: float, point_pitch: float) -> dict:
        c = self.cfg
        rng = self.rng
        dyaw = float(rng.normal(0.0, c.aim_sigma_yaw_deg)) if c.aim_sigma_yaw_deg > 0 else 0.0
        dpitch = float(rng.normal(0.0, c.aim_sigma_pitch_deg)) if c.aim_sigma_pitch_deg > 0 else 0.0
        v0 = float(c.v0 + (rng.normal(0.0, c.v0_sigma) if c.v0_sigma > 0 else 0.0))
        yaw_dir = float(point_yaw) + dyaw
        pitch_dir = float(point_pitch) + dpitch
        t_fire = float(p["t_fire"])

        # 积分窗：名义飞行时间的 1.6×（7 m 约 0.45 s），上限 0.9 s（与 sim 同）
        dist_nom = max(0.5, float(p.get("distance_m") or c.distance_m))
        max_flight = min(0.9, 0.08 + 1.6 * max(0.12, dist_nom / 16.0))
        launch = self._muzzle_pos(yaw_dir, pitch_dir)
        ts, pos, vel = integrate_projectile(t_fire, launch, yaw_dir, pitch_dir, v0,
                                            self.wind, c.k_drag, c.g, max_flight=max_flight)
        hit = hit_test_any_plate(self.motion, 0, ts, pos, vel, self.armor_w, self.armor_h,
                                 bullet_r=float(c.bullet_radius_m))
        crossed = bool(hit.get("crossed", False))
        touch = bool(hit.get("hit_touch", False))
        strict = bool(hit.get("hit_strict", False))
        tof = float(hit.get("tof_s", 0.0))
        t_impact = t_fire + tof if crossed else None

        # 显示用“飞行终点”：未穿板时取落地(z<=0)/到达板高以下的首个时刻，否则 ts[-1]
        end_t = t_fire + (tof if crossed else float(ts[-1] - ts[0]))
        if not crossed:
            below = np.nonzero(pos[1:, 2] <= 0.0)[0]
            if below.size:
                end_t = t_fire + float(ts[int(below[0]) + 1] - ts[0])
        else:
            end_t = t_fire + max(tof, 1e-3)

        if touch:
            failure = "hit_touch"
        elif crossed:
            failure = "crossed_plane_miss"
        else:
            failure = "no_front_crossing"

        plate_at_fire = None
        try:
            arr = self.motion.plate_arrays([t_fire], 0)
            nrm = np.asarray(arr["normals"][0], float)
            ell = float(np.linalg.norm(self.target_pivot_xy))
            to_robot = (-self.target_pivot_xy / ell) if ell > 1e-9 else np.zeros(2)
            plate_at_fire = {
                "index": 0,
                "center": [_r(x) for x in arr["centers"][0]],
                "normal": [_r(x) for x in nrm],
                "omega_dps": _r(math.degrees(float(arr["omega_radps"][0])), 3),
                "facing_dot": _r(float(nrm[:2] @ to_robot), 4),
            }
        except Exception:
            plate_at_fire = None

        # 轨迹抽稀（≤16 点）用于 trace/视图复现
        n_pts = int(len(ts))
        step = max(1, n_pts // 16)
        idx = list(range(0, n_pts, step))
        if idx[-1] != n_pts - 1:
            idx.append(n_pts - 1)
        traj = [[_r(ts[i] - t_fire, 4)] + [_r(v, 4) for v in pos[i]] for i in idx]

        rec = {
            "shot_id": int(self._next_shot_id),
            "decision_id": int(p["decision_id"]),
            "t_decision": float(p["t_decision"]),
            "t_launch": float(p["t_launch"]),
            "t_fire": t_fire,
            "quant_delay_s": float(t_fire - float(p["t_launch"])),
            "t_decide_to_fire_s": float(t_fire - float(p["t_decision"])),
            "t_impact": None if t_impact is None else float(t_impact),
            "end_t": float(end_t),
            "cmd_yaw_deg": float(p["cmd_yaw"]),
            "cmd_pitch_deg": float(p["cmd_pitch"]),
            "state_yaw_deg": p.get("state_yaw"),
            "state_pitch_deg": p.get("state_pitch"),
            "point_yaw_deg": float(yaw_dir),
            "point_pitch_deg": float(pitch_dir),
            "aim_noise": {"yaw_deg": _r(dyaw, 4), "pitch_deg": _r(dpitch, 4)},
            "v0_mps": _r(v0, 4),
            "launch_pos": [_r(x, 4) for x in launch],
            "distance_m": p.get("distance_m"),
            "gate": p.get("gate"),
            "phase_aligned": bool(p.get("phase_aligned")),
            "crossed": crossed,
            "hit_touch": touch,
            "hit_strict": strict,
            "failure": failure,
            "plate_hit_index": int(hit.get("plate_hit_index", 0)),
            "impact": {
                "u_mm": _r(hit.get("u_mm", 0.0), 3),
                "v_mm": _r(hit.get("v_mm", 0.0), 3),
                "tof_s": _r(tof, 5),
                "speed_mps": _r(hit.get("speed_mps", 0.0), 3),
                "rect_dist_mm": _r(hit.get("rect_dist_mm", 0.0), 3),
            },
            "plate_at_fire": plate_at_fire,
            "traj": traj,
        }
        self._next_shot_id += 1
        return rec

    def update(self, wall: float, point_yaw_deg: Optional[float],
               point_pitch_deg: Optional[float]) -> list[dict]:
        """推进到 wall 时刻：到点（t_fire ≤ τ）的待发弹依次出膛并完成命中判定。

        point_yaw/pitch = 出膛瞬间云台真实指向（有串口用反馈，无串口用当前指令角）。
        返回本次新出膛的 shot 记录列表（已按 t_fire 顺序）。
        """
        τ = self.rel_time(wall)
        launched = []
        due = [p for p in self.pending if float(p["t_fire"]) <= τ + _EPS]
        if due:
            self.pending = [p for p in self.pending if float(p["t_fire"]) > τ + _EPS]
            due.sort(key=lambda p: p["t_fire"])
            for p in due:
                y = p["cmd_yaw"] if point_yaw_deg is None else float(point_yaw_deg)
                pt = p["cmd_pitch"] if point_pitch_deg is None else float(point_pitch_deg)
                rec = self._launch(p, y, pt)
                self.shots.append(rec)
                launched.append(rec)
        return launched

    def replay_shot(self, wall: float, yaw_deg: float, pitch_deg: float,
                    distance_m: Optional[float] = None, gate: str = "replay_gimbal",
                    t_fire_offset_s: float = 0.0) -> dict:
        """离线回放用：按给定时刻与**实测云台指向**直接判定一发。

        不走冷却/10 Hz 出膛量化/决策延迟（这些由调用方按真实事件时间驱动），
        用于“真实瞄准源”评估，避免 live 侧 solve_launch_angles 覆写出膛方向。
        """
        if yaw_deg is None or pitch_deg is None:
            raise ValueError("replay_shot requires yaw/pitch")
        tau = self.rel_time(wall)
        p = {
            "decision_id": len(self.shots) + len(self.pending) + 1,
            "t_decision": float(tau), "t_launch": float(tau),
            "t_fire": float(tau + t_fire_offset_s),
            "cmd_yaw": float(yaw_deg), "cmd_pitch": float(pitch_deg),
            "state_yaw": None, "state_pitch": None,
            "distance_m": None if distance_m is None else float(distance_m),
            "gate": str(gate), "phase_aligned": bool(self.phase_aligned),
        }
        rec = self._launch(p, float(yaw_deg), float(pitch_deg))
        rec["gate"] = str(gate)
        self.shots.append(rec)
        return rec

    def flush(self, wall: Optional[float] = None) -> list[dict]:
        """结束前把仍在等待/未出膛的弹立即结算（按各自 t_fire 出膛）。"""
        out = []
        if not self.pending:
            return out
        pend = sorted(self.pending, key=lambda p: p["t_fire"])
        self.pending = []
        for p in pend:
            rec = self._launch(p, p["cmd_yaw"], p["cmd_pitch"])
            self.shots.append(rec)
            out.append(rec)
        return out

    # ------------------------------------------------------------------ 视图查询
    def visible_stats(self, tau: float) -> dict:
        """截至 τ 时刻“已到弹”的统计（UI 用，不提前剧透飞行中的弹）。"""
        arrived = [s for s in self.shots if float(s.get("t_impact") or s["end_t"]) <= tau + _EPS]
        n = len(arrived)
        kt = sum(1 for s in arrived if s["hit_touch"])
        ks = sum(1 for s in arrived if s["hit_strict"])
        return {"n": n, "hits_touch": kt, "hits_strict": ks,
                "hit_pct": (100.0 * kt / n) if n else None,
                "inflight": sum(1 for s in self.shots
                                if float(s["t_fire"]) <= tau + _EPS <
                                float(s.get("t_impact") or s["end_t"])) + len(self.pending)}

    def inflight_now(self, tau: float) -> list[dict]:
        """当前在飞的弹（含待出膛的）→ [{frac, pos_traj:[x,y,z], shot}]。"""
        out = []
        for s in self.shots:
            end_t = float(s.get("t_impact") or s["end_t"])
            if float(s["t_fire"]) <= tau + _EPS < end_t:
                frac = (tau - float(s["t_fire"])) / max(1e-6, end_t - float(s["t_fire"]))
                # 由抽稀轨迹插值当前位置
                tr = s.get("traj") or []
                pos = None
                if tr:
                    for i in range(len(tr) - 1):
                        if tr[i][0] <= tau - s["t_fire"] <= tr[i + 1][0] or i == len(tr) - 2:
                            t0, t1 = tr[i][0], tr[i + 1][0]
                            w = 0.0 if t1 <= t0 else min(1.0, max(0.0, (tau - s["t_fire"] - t0) / (t1 - t0)))
                            pos = [tr[i][k] * (1 - w) + tr[i + 1][k] * w for k in (1, 2, 3)]
                            break
                out.append({"frac": max(0.0, min(1.0, frac)), "pos": pos, "shot": s})
        return out

    # ------------------------------------------------------------------ 汇总
    def summary(self) -> dict:
        shots = self.shots
        n = len(shots)
        kt = sum(1 for s in shots if s["hit_touch"])
        ks = sum(1 for s in shots if s["hit_strict"])
        impacted = [s for s in shots if s["crossed"]]
        rad = [math.hypot(s["impact"]["u_mm"], s["impact"]["v_mm"]) for s in impacted]
        us = [s["impact"]["u_mm"] for s in impacted]
        vs = [s["impact"]["v_mm"] for s in impacted]
        failures: dict[str, int] = {}
        plate_hits: dict[str, int] = {}
        for s in shots:
            failures[s["failure"]] = failures.get(s["failure"], 0) + 1
            if s["hit_touch"]:
                k = str(int(s.get("plate_hit_index", 0)))
                plate_hits[k] = plate_hits.get(k, 0) + 1
        c = self.cfg
        return {
            "simfire_v": SIMFIRE_VERSION,
            "note": "sim fired/ballistics/hit results (NOT real shots)",
            "config": {
                "plate": c.plate, "distance_m": c.distance_m, "azimuth_deg": c.azimuth_deg,
                "spin_dps": c.spin_dps, "n_plates": int(c.n_plates),
                "armor_w_m": self.armor_w, "armor_h_m": self.armor_h,
                "armor_radius_m": c.armor_radius_m, "pivot_height_m": c.pivot_height_m,
                "v0": c.v0, "k_drag": c.k_drag, "g": c.g,
                "muzzle_forward_m": c.muzzle_forward_m, "muzzle_up_m": c.muzzle_up_m,
                "pre_fire_s": c.pre_fire_s, "launch_delay_s": c.launch_delay_s,
                "quantize_s": c.quantize_s, "cooldown_s": c.cooldown_s,
                "bullet_radius_m": c.bullet_radius_m,
                "aim_sigma_yaw_deg": c.aim_sigma_yaw_deg,
                "aim_sigma_pitch_deg": c.aim_sigma_pitch_deg,
                "v0_sigma": c.v0_sigma,
            },
            "ballistics_source": SIM_BALLISTICS_SOURCE,
            "motion_anchor": self.anchor_info or {"applied": False},
            "phase": {
                "aligned": bool(self.phase_aligned),
                "samples": int(self.phase_samples),
                "shift_s": _r(self.phase_shift_s, 6),
                "last_resid_deg": _r(self.phase_last_resid_deg, 4),
            },
            "n_shots": n, "n_hits_touch": kt, "n_hits_strict": ks,
            "hit_pct": _r(100.0 * kt / n, 2) if n else None,
            "hit_strict_pct": _r(100.0 * ks / n, 2) if n else None,
            "crossed": len(impacted),
            "failure_counts": failures,
            "plate_hit_counts": plate_hits,
            "cep50_mm": _r(percentile(rad, 50), 3) if rad else None,
            "cep90_mm": _r(percentile(rad, 90), 3) if rad else None,
            "mean_u_mm": _r(float(np.mean(us)), 3) if us else None,
            "mean_v_mm": _r(float(np.mean(vs)), 3) if vs else None,
            "last_shot": self.serialize_shot(shots[-1]) if shots else None,
        }

    @staticmethod
    def serialize_shot(s: dict) -> dict:
        """发弹记录 → JSON 友好（trace `type=shot` 行用）。"""
        out = {
            "type": "shot",
            "simfire_v": SIMFIRE_VERSION,
            "shot_id": int(s["shot_id"]),
            "decision_id": int(s["decision_id"]),
            "t_decision": _r(s["t_decision"], 4),
            "t_launch": _r(s["t_launch"], 4),
            "t_fire": _r(s["t_fire"], 4),
            "quant_delay_s": _r(s["quant_delay_s"], 4),
            "t_impact": _r(s["t_impact"], 4) if s.get("t_impact") is not None else None,
            "end_t": _r(s["end_t"], 4),
            "cmd": {"yaw_deg": _r(s["cmd_yaw_deg"], 4),
                    "pitch_deg": _r(s["cmd_pitch_deg"], 4)},
            "state_at_decision": {
                "yaw_deg": _r(s["state_yaw_deg"], 4) if s.get("state_yaw_deg") is not None else None,
                "pitch_deg": _r(s["state_pitch_deg"], 4) if s.get("state_pitch_deg") is not None else None,
            },
            "point_at_fire": {"yaw_deg": _r(s["point_yaw_deg"], 4),
                              "pitch_deg": _r(s["point_pitch_deg"], 4)},
            "aim_noise": s["aim_noise"],
            "v0_mps": s["v0_mps"],
            "launch_pos": s.get("launch_pos"),
            "distance_m": _r(s["distance_m"], 4) if s.get("distance_m") is not None else None,
            "gate": s.get("gate"),
            "phase_aligned": bool(s.get("phase_aligned")),
            "crossed": bool(s["crossed"]),
            "hit_touch": bool(s["hit_touch"]),
            "hit_strict": bool(s["hit_strict"]),
            "failure": s["failure"],
            "plate_hit_index": int(s["plate_hit_index"]),
            "impact": s["impact"],
            "plate_at_fire": s.get("plate_at_fire"),
            "traj": s.get("traj"),
        }
        return out
