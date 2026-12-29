"""在 ``league_sim`` 闭环基础上加入“重装机器人”实体物理的增强仿真器。

与现有 ``LeagueSimulator`` 的唯一差别集中在**出膛**环节（其余检测/PnP/火控/云台完全复用）：

1. 弹丸从**炮口**（``spec.muzzle_position``，位于云台转轴前下方）出膛，而不是从云台转轴；
2. 火控仍按“转轴处弹道”解算，出膛方向做**归零修正**：把炮口弹道改到原转轴弹道在
   瞄准距离 D 处的落点（D = 控制器 ``aim.distance_m``），模拟真实机器人“在某个距离
   上做过枪口-相机归零”的物理约束（距离变化会带来毫米级偏差）；
3. 弹道由 ``hero_physics.integrate_projectile`` 积分：阻力、重力、风、自旋侧偏，
   并在命中判定中记录出膛点/落点能量/飞行时间；
4. 每发记录后坐冲量（俯仰瞬态仰角 ``recoil_pitch_deg``），供可视化/遥测使用；
   不改变云台二阶模型本身（后坐仅叠加显示，避免破坏既有控制器整定）。

其余行为（随机流、检测模型、PnP、控制器、命中口径、结果字段）与父类一致。
``HeroLeagueSimulator`` 仅被新工具使用；既有测试/矩阵仍走 ``LeagueSimulator``。
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from . import hero_physics as HP
from . import league_sim as L


class HeroLeagueSimulator(L.LeagueSimulator):
    """带相机/炮口/云台物理几何的闭环仿真器（构造参数兼容 ``LeagueSimulator``）。"""

    def __init__(self, scn, control_cfg=None, controller_kind: str = "fire",
                 controller_opts=None, trace=None,
                 spec: Optional[HP.HeroRobotSpec] = None):
        super().__init__(scn, control_cfg, controller_kind=controller_kind,
                         controller_opts=controller_opts, trace=trace)
        self.spec = spec if spec is not None else HP.HeroRobotSpec()

    # ------------------------------------------------------------------ 几何
    def muzzle_world(self, yaw_deg: Optional[float] = None,
                     pitch_deg: Optional[float] = None) -> np.ndarray:
        gy = float(self.state.yaw_deg if yaw_deg is None else yaw_deg)
        gp = float(self.state.pitch_deg if pitch_deg is None else pitch_deg)
        return self.spec.muzzle_position(self.pivot, gy, gp)

    def camera_world(self, yaw_deg: Optional[float] = None,
                     pitch_deg: Optional[float] = None) -> np.ndarray:
        gy = float(self.state.yaw_deg if yaw_deg is None else yaw_deg)
        gp = float(self.state.pitch_deg if pitch_deg is None else pitch_deg)
        return self.spec.camera_position(self.pivot, gy, gp)

    def _trajectory_point_at_range(self, yaw_deg: float, pitch_deg: float, v0: float,
                                   distance_m: float) -> np.ndarray:
        """**参考**（转轴出膛）弹道在水平距离 D 处的空间点（用于炮口归零修正）。"""
        D = max(0.4, float(distance_m))
        ts, pos, _vel = HP.integrate_projectile(
            self.spec, 0.0, self.pivot, yaw_deg, pitch_deg, v0,
            wind=[float(self.wind[0]), float(self.wind[1])], dt=1e-3, max_flight=0.9,
            spin_accel=0.0, drag_k=float(self.ball.k))
        pivot = self.pivot
        dh = np.hypot(pos[:, 0] - pivot[0], pos[:, 1] - pivot[1])
        if dh[-1] < D:
            return pos[-1].copy()
        idx = int(np.searchsorted(dh, D))
        if idx <= 0:
            return pos[0].copy()
        d0, d1 = float(dh[idx - 1]), float(dh[idx])
        w = 0.0 if d1 <= d0 + 1e-12 else (D - d0) / (d1 - d0)
        return pos[idx - 1] + w * (pos[idx] - pos[idx - 1])

    def _corrected_launch(self, gy: float, gp: float, yaw_dir: float, pitch_dir: float,
                          v0: float, aim_distance_m: float) -> dict:
        """炮口出膛方向：从炮口指向“原转轴弹道在 D 处的点”，并补该距离的弹道落差。"""
        muzzle = self.muzzle_world(gy, gp)
        D = max(0.5, float(aim_distance_m))
        P = self._trajectory_point_at_range(yaw_dir, pitch_dir, v0, D)
        dvec = P - muzzle
        rng_h = math.hypot(float(dvec[0]), float(dvec[1]))
        yaw_l = math.degrees(math.atan2(-float(dvec[0]), float(dvec[1])))
        elev = math.degrees(math.atan2(float(dvec[2]), max(rng_h, 1e-9)))
        drop = float(self.fast_ball.solve(max(0.5, rng_h)).pitch_deg)
        pitch_l = elev + drop
        return {"muzzle": muzzle, "yaw_deg": yaw_l, "pitch_deg": pitch_l,
                "range_m": D, "aim_point": P,
                "yaw_corr_deg": yaw_l - yaw_dir, "pitch_corr_deg": pitch_l - pitch_dir}

    # ------------------------------------------------------------------ 出膛
    def _launch_shot(self, sh: dict, motion) -> None:
        gy, gp = float(self.state.yaw_deg), float(self.state.pitch_deg)
        dyaw = float(self.rng_fire.normal(0.0, self.scn.aim_sigma_yaw_deg))
        dpitch = float(self.rng_fire.normal(0.0, self.scn.aim_sigma_pitch_deg))
        v0 = float(self.ball.v0 + self.rng_fire.normal(0.0, self.scn.v0_sigma))
        yaw_dir = gy + dyaw
        pitch_dir = gp + dpitch
        try:
            corr = self._corrected_launch(gy, gp, yaw_dir, pitch_dir, v0,
                                          sh.get("aim_distance_m", self.scn.distance_m))
        except Exception:      # pragma: no cover - 几何修正失败时退回转轴出膛
            corr = {"muzzle": self.pivot.copy(), "yaw_deg": yaw_dir, "pitch_deg": pitch_dir,
                    "range_m": float(sh.get("aim_distance_m", self.scn.distance_m)),
                    "aim_point": None, "yaw_corr_deg": 0.0, "pitch_corr_deg": 0.0}
        yaw_l, pitch_l = float(corr["yaw_deg"]), float(corr["pitch_deg"])
        muzzle = np.asarray(corr["muzzle"], float)
        try:
            flight_est = float(self.fast_ball.solve(max(0.5, sh["aim_distance_m"])).flight_s)
        except Exception:      # pragma: no cover
            flight_est = 0.45
        max_flight = min(L.SHOT_MAX_FLIGHT_S, 0.08 + 1.6 * flight_est)
        ts, pos, vel = HP.integrate_projectile(
            self.spec, float(sh["t_fire"]), muzzle, yaw_l, pitch_l, v0,
            wind=[float(self.wind[0]), float(self.wind[1])], dt=L.SHOT_RK4_DT,
            max_flight=max_flight, spin_accel=float(self.spec.spin_drift_mps2),
            drag_k=float(self.ball.k))
        hit = L.hit_test_any_plate(motion, sh["plate_index"], ts, pos, vel,
                                   self.armor_w, self.armor_h)
        plate = motion.state(sh["t_fire"]).plates[sh["plate_index"]]
        rec = {
            "shot_id": len(self.shots) + 1,
            "t_decision": L._r(sh["t_decision"], 4),
            "t_launch": L._r(sh["t_launch"], 4),
            "t_fire": L._r(sh["t_fire"], 4),
            "quant_delay_s": L._r(sh["t_fire"] - sh["t_launch"], 4),
            "plate_index": int(sh["plate_index"]),
            "decision_reason": sh["decision_reason"],
            "heat": L._r(sh["heat"], 1),
            "aim": {"yaw_deg": sh["aim_yaw"], "pitch_deg": sh["aim_pitch"],
                    "distance_m": sh["aim_distance_m"], "t_lead_s": sh["aim_t_lead_s"],
                    "lead_yaw_deg": sh["aim_lead_yaw"], "iterations": sh["aim_iterations"]},
            "track": {"yaw_deg": sh["track_yaw"], "yaw_rate_dps": sh["track_yaw_rate"],
                      "valid": sh["track_valid"]},
            "cmd": {"yaw_deg": L._r(sh["cmd_yaw"], 4), "pitch_deg": L._r(sh["cmd_pitch"], 4)},
            "gimbal_at_fire": {"yaw_deg": L._r(gy, 4), "pitch_deg": L._r(gp, 4)},
            "aim_noise": {"yaw_deg": L._r(dyaw, 4), "pitch_deg": L._r(dpitch, 4)},
            "v0_mps": L._r(v0, 4),
            "plate_at_fire": {
                "center": [L._r(x, 4) for x in plate.center],
                "normal": [L._r(x, 4) for x in plate.normal],
                "omega_dps": L._r(math.degrees(plate.omega_radps), 3),
            },
            "impact": {
                "crossed": bool(hit["crossed"]),
                "u_mm": L._r(hit["u_mm"], 3), "v_mm": L._r(hit["v_mm"], 3),
                "tof_s": L._r(hit["tof_s"], 5),
                "speed_mps": L._r(hit["speed_mps"], 3),
                "rect_dist_mm": L._r(hit.get("rect_dist_mm", 0.0), 3),
            },
            "hit_touch": bool(hit["hit_touch"]),
            "hit_strict": bool(hit["hit_strict"]),
            # ---- 重装机器人物理附加字段 ----
            "launch": {
                "muzzle_world": [L._r(x, 5) for x in muzzle],
                "yaw_deg": L._r(yaw_l, 4), "pitch_deg": L._r(pitch_l, 4),
                "range_m": L._r(corr["range_m"], 4),
                "yaw_corr_deg": L._r(corr["yaw_corr_deg"], 4),
                "pitch_corr_deg": L._r(corr["pitch_corr_deg"], 4),
            },
            "physics": {
                "v0_mps": L._r(v0, 4),
                "muzzle_speed_mps": L._r(float(np.linalg.norm(vel[0])), 4),
                "kinetic_energy_j": L._r(HP.kinetic_energy_j(self.spec, v0), 4),
                "muzzle_offset": {"fwd": self.spec.muzzle_offset_fwd_m,
                                  "left": self.spec.muzzle_offset_left_m,
                                  "up": self.spec.muzzle_offset_up_m},
                "drag_k": float(self.ball.k),
                "gravity_mps2": float(self.ball.g),
                "wind_mps": [float(self.wind[0]), float(self.wind[1]), 0.0],
                "spin_drift_mps2": float(self.spec.spin_drift_mps2),
                "recoil_pitch_kick_deg": float(self.spec.recoil_pitch_kick_deg),
                "recoil_recover_s": float(self.spec.recoil_recover_s),
            },
            "_cmd_at_fire": (gy, gp),
        }
        if len(getattr(motion, "plate_offsets_deg", (0.0,))) > 1:
            rec["plate_hit_index"] = int(hit.get("plate_hit_index", sh["plate_index"]))
        if not hit["hit_touch"]:
            if not hit["crossed"]:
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
        if self.trace is not None and self.trace.get("shots"):
            trec = self.trace["shots"][-1]
            trec["launch"] = rec["launch"]
            trec["physics"] = rec["physics"]
            trec["recoil_pitch_deg"] = float(self.spec.recoil_pitch_kick_deg)
            trec["muzzle_world"] = [float(x) for x in muzzle]
        self.shots.append(rec)

    def _replay_hit(self, motion, plate_index, t_fire, yaw_deg, pitch_deg, v0,
                    max_flight=None):
        mf = float(max_flight) if max_flight else 0.7
        muzzle = self.spec.muzzle_position(self.pivot, yaw_deg, pitch_deg)
        ts, pos, vel = HP.integrate_projectile(
            self.spec, t_fire, muzzle, yaw_deg, pitch_deg, v0,
            wind=[float(self.wind[0]), float(self.wind[1])], dt=1e-3, max_flight=mf,
            spin_accel=float(self.spec.spin_drift_mps2), drag_k=float(self.ball.k))
        return L.hit_test_any_plate(motion, plate_index, ts, pos, vel,
                                    self.armor_w, self.armor_h)


def run_hero_scenario(scn, control_cfg=None, controller_kind: str = "fire",
                      controller_opts=None, trace=None,
                      spec: Optional[HP.HeroRobotSpec] = None) -> dict:
    """便捷入口：跑一次增强版闭环场景（可带 trace 记录帧/弹道）。"""
    return HeroLeagueSimulator(scn, control_cfg, controller_kind=controller_kind,
                               controller_opts=controller_opts, trace=trace,
                               spec=spec).run()
