"""sp25_port 完整预测链路（每帧）：Tracker(sp25) → 选板(南理窗口 / sp25 choose) → 弹道迭代 → Aim 输出。

可选：
  aim_mode = "sp25"  : 原版 choose_aim_point（60° 窗 + lock_id；可选 use_true_spin_branch 用 x[7]）
  aim_mode = "njust" : 南理动态窗口 + 0.8/1.2 滞回 + 预瞄边界 + 退化(瞄中心)
  planner            : 可选 Planner（TinyMPC），用于对比/前馈，默认不用
返回 dict：control, yaw_deg, pitch_deg, horizon_s, aim_valid, pre_aim, degraded, fire_ok(可选门控)
"""
from __future__ import annotations

import math

from .aimer import Aimer
from .gate import (ShootEvaluator, armor_on_ray, attack_window_half,
                   boundary_point, select_armor)
from .tracker import Tracker
from .trajectory import Trajectory
from . import tuned as _tuned


class Pipeline:
    def __init__(self, aim_mode="njust", enemy_color=1, bullet_speed=15.5,
                 delay_s=0.0, yaw_offset_deg=0.0, pitch_offset_deg=0.0,
                 use_true_spin_branch=False,
                 # NJUST window params (executor.yaml defaults)
                 redundancy=0.8, degraded_rad_s=12.0, max_half_window_deg=60.0,
                 hysteresis=0.2, use_pre_aim=True, attack_preaim=False,
                 # capability (运行期自标定；初始化同南理)
                 cap_init_vel=3.0, cap_init_acc=100.0,
                 # fire gate
                 yaw_tol_m=0.07, pitch_tol_m=0.04, dist_clamp_m=5.0,
                 img_center=(320.0, 320.0), min_detect_count=5,
                 max_temp_lost_count=15, outpost_max_temp_lost_count=75,
                 profile="tuned"):
        if profile in ("tuned", "standard"):
            _tuned.apply(profile)
        self.profile = profile
        self.aim_mode = aim_mode
        self.bs = float(bullet_speed)
        self.delay_s = float(delay_s)
        self.yaw_offset_deg = float(yaw_offset_deg)
        self.pitch_offset_deg = float(pitch_offset_deg)
        self.use_true_spin_branch = bool(use_true_spin_branch)
        self.redundancy = float(redundancy)
        self.degraded_rad_s = float(degraded_rad_s)
        self.max_half_window_deg = float(max_half_window_deg)
        self.hysteresis = float(hysteresis)
        self.use_pre_aim = bool(use_pre_aim)
        self.attack_preaim = bool(attack_preaim)
        self.tracker = Tracker(enemy_color=enemy_color, img_center=img_center,
                               min_detect_count=min_detect_count,
                               max_temp_lost_count=max_temp_lost_count,
                               outpost_max_temp_lost_count=outpost_max_temp_lost_count)
        self.aimer = Aimer(yaw_offset_deg=yaw_offset_deg, pitch_offset_deg=pitch_offset_deg,
                           use_true_spin_branch=use_true_spin_branch)
        self.shoot_eval = ShootEvaluator(yaw_tolerance=yaw_tol_m, pitch_tolerance=pitch_tol_m,
                                         dist_clamp=dist_clamp_m)
        # NJUST 状态
        self.last_idx = -1
        self.last_device = None
        self.lock_id = -1
        self._last_target = None
        # 云台能力自标定
        self.max_vel = float(cap_init_vel)
        self.max_acc = float(cap_init_acc)
        self._cap_t = None
        self._cap_v = None

    def _update_cap(self, t, gy_yaw_deg):
        if gy_yaw_deg is None:
            return
        if self._cap_t is not None and self._cap_v is not None:
            dt = float(t) - self._cap_t
            if 1e-6 < dt < 0.2:
                w = (float(gy_yaw_deg) - self._cap_v) / dt
                self.max_vel = max(self.max_vel, abs(math.radians(w)))
                self.max_acc = max(self.max_acc, abs(math.radians(w) / 0.02))   # 每 20ms 差分近似
        self._cap_v = float(gy_yaw_deg)
        self._cap_t = float(t)

    def set_capability(self, max_vel_rad_s, max_acc_rad_s2):
        self.max_vel = float(max_vel_rad_s)
        self.max_acc = float(max_acc_rad_s2)

    # ------------------------------------------------------------------ main step
    def step(self, t, armors, gy_yaw_deg, age_s=0.073):
        """t: 曝光时间戳(s, 相对)；armors: 本帧 ArmorObs；gy_yaw_deg: 编码器 yaw；age_s: 曝光→当前处理完的时延。"""
        self._update_cap(t, gy_yaw_deg)
        targets = self.tracker.track(armors, t)
        if not targets:
            return {"control": False, "yaw_deg": 0.0, "pitch_deg": 0.0, "horizon_s": 0.0,
                    "aim_valid": False, "pre_aim": False, "degraded": False}
        target = targets[0]
        if target is not self._last_target:
            self._last_target = target
            self.last_idx = -1
        future = float(t) + float(age_s) + self.delay_s

        if self.aim_mode == "sp25":
            return self._step_sp25(target, t, future)
        if self.aim_mode == "nearest":
            return self._step_nearest(target, t, future)
        return self._step_njust(target, t, future)

    # ------------------------------------------------------------------ sp25 Aimer path
    def _step_sp25(self, target, t, future):
        out = self.aimer.aim([target], float(t), future, self.bs, to_now=True)
        if not out["control"]:
            return {"control": False, "yaw_deg": 0.0, "pitch_deg": 0.0, "horizon_s": 0.0,
                    "aim_valid": False, "pre_aim": False, "degraded": False}
        ap = self.aimer.debug_aim_point[1]
        traj = Trajectory(self.bs, math.hypot(ap[0], ap[1]), ap[2])
        return {"control": True,
                "yaw_deg": math.degrees(out["yaw"]),
                "pitch_deg": math.degrees(out["pitch"]),
                "horizon_s": (future - float(t)) + traj.fly_time,
                "aim_valid": float(self.aimer.debug_aim_point[0]) > 0,
                "pre_aim": False, "degraded": False, "fire_ok": True,
                "attack": (float(ap[0]), float(ap[1]), float(ap[2]))}

    # ------------------------------------------------------------------ nearest-slot path
    def _step_nearest(self, target, t, future):
        """sp25 Planner.aim 口径：预测到 impact 时刻，取水平距离最近（最正对相机）的槽。"""
        t_fly = 0.0
        attack = None
        traj = None
        for it in range(10):
            tc = target.copy()
            tc.predict_t(future + t_fly)
            pts = tc.armor_xyza_list()
            j = min(range(len(pts)), key=lambda i: math.hypot(pts[i][0], pts[i][1]))
            attack = (float(pts[j][0]), float(pts[j][1]), float(pts[j][2]))
            traj = Trajectory(self.bs, math.hypot(attack[0], attack[1]), attack[2])
            if traj.unsolvable:
                return {"control": False, "yaw_deg": 0.0, "pitch_deg": 0.0, "horizon_s": 0.0,
                        "aim_valid": False, "pre_aim": False, "degraded": False}
            if abs(traj.fly_time - t_fly) < 0.001:
                t_fly = traj.fly_time
                break
            t_fly = traj.fly_time
        yaw = math.atan2(attack[1], attack[0]) + math.radians(self.yaw_offset_deg)
        pitch = -(traj.pitch + math.radians(self.pitch_offset_deg))
        out = {"control": True, "yaw_deg": math.degrees(yaw), "pitch_deg": math.degrees(pitch),
               "horizon_s": (future - float(t)) + t_fly, "aim_valid": True,
               "pre_aim": False, "degraded": False, "fire_ok": True, "attack": attack}
        self.last_out = out
        return out

    # ------------------------------------------------------------------ NJUST window path
    def _step_njust(self, target, t, future):
        """按南理 fire_control.cpp::aim 的顺序：
        1) 在 future+t_fly(time_guess) 处 evaluate_armor 一次，定 aim_selected/pre_aim_offset/degraded；
        2) 只迭代弹道（≤5 次，每次 clone 后 jump 到 future+new_time，板 id/边界偏移保持不变）；
        3) armor_on_ray 用最后一次迭代时的 center/aimpoints。
        """
        def _state_at(t_abs):
            tc = target.copy()
            tc.predict_t(t_abs)
            return tc

        x0 = target.ekf.x
        center0 = (float(x0[0]), float(x0[2]), float(x0[4]))
        dist0 = math.hypot(center0[0], center0[1])
        t_fly = max(0.0, dist0 / self.bs)
        tc0 = _state_at(future + t_fly)
        xq = tc0.ekf.x
        aimpts0 = tc0.armor_xyza_list()
        center_q = (float(xq[0]), float(xq[2]), float(xq[4]))
        d_q = math.hypot(center_q[0], center_q[1])
        r_q = math.hypot(aimpts0[0][0] - center_q[0], aimpts0[0][1] - center_q[1])
        omega_q = float(xq[7])
        hw = attack_window_half(omega_q, r_q, d_q, self.max_vel, self.max_acc,
                                redundancy=self.redundancy,
                                degraded_angle_speed=self.degraded_rad_s,
                                max_half_window_deg=self.max_half_window_deg) \
            if len(aimpts0) == 4 else (self.max_half_window_deg / 57.3)
        mode, val = select_armor(center_q, aimpts0, hw, omega_q, self.last_idx,
                                 hysteresis=self.hysteresis, use_pre_aim=self.use_pre_aim,
                                 max_half_window_deg=self.max_half_window_deg)
        degraded = (mode == "degraded")
        pre_aim = (mode == "pre_aim")
        aim_selected = -1
        offset = 0.0
        if degraded:
            self.last_idx = -1
        elif mode == "armor":
            aim_selected = int(val)
            self.last_idx = aim_selected
        elif mode == "pre_aim":
            self.last_idx = -1
            offset = float(val)
        else:  # none（use_pre_aim=False 且无板）
            self.last_idx = -1

        new_time = t_fly
        attack = center_q
        center = center_q
        aimpts = aimpts0
        traj = None
        for _ in range(5):
            tc = _state_at(future + new_time)
            xf = tc.ekf.x
            center = (float(xf[0]), float(xf[2]), float(xf[4]))
            aimpts = tc.armor_xyza_list()
            if degraded:
                attack = center
            elif pre_aim:
                bp = boundary_point(center, [a[:3] for a in aimpts], offset)
                attack = (float(bp[0]), float(bp[1]), float(bp[2]))
            elif aim_selected >= 0:
                attack = tuple(float(v) for v in aimpts[aim_selected][:3])
            else:
                attack = center
            d_att = math.hypot(attack[0], attack[1])
            traj = Trajectory(self.bs, d_att, attack[2])
            if traj.unsolvable:
                return {"control": False, "yaw_deg": 0.0, "pitch_deg": 0.0, "horizon_s": 0.0,
                        "aim_valid": False, "pre_aim": pre_aim, "degraded": degraded}
            prev = new_time
            new_time = traj.fly_time
            if abs(new_time - prev) < 0.001:
                break

        yaw = math.atan2(attack[1], attack[0]) + math.radians(self.yaw_offset_deg)
        pitch = -(traj.pitch + math.radians(self.pitch_offset_deg))
        # 退化模式开火判据：板过射线（南理用最后一次 clone 的 center/aimpoints）
        fire_ok = True
        if degraded:
            fire_ok = armor_on_ray(center, [a[:3] for a in aimpts],
                                   yaw_tolerance=self.shoot_eval.yaw_tol)
        elif pre_aim and not self.attack_preaim:
            fire_ok = False
        out = {"control": True,
               "yaw_deg": math.degrees(yaw),
               "pitch_deg": math.degrees(pitch),
               "horizon_s": (future - float(t)) + new_time,
               "aim_valid": True, "pre_aim": pre_aim, "degraded": degraded,
               "fire_ok": fire_ok,
               "attack": attack, "center": center,
               "aim_idx": aim_selected, "mode": mode}
        self.last_out = out
        return out

    def eval_fire_geometric(self, gy_yaw_deg, gy_pitch_deg, out=None):
        """南理 ShootEvaluator：用当前云台角评估上一帧输出是否满足几何容差。"""
        if out is None:
            out = getattr(self, "last_out", None)
        if not out or not out.get("control") or out.get("attack") is None:
            return False
        cmd = {"yaw": math.radians(out["yaw_deg"]), "pitch": math.radians(out["pitch_deg"]),
               "center": out["center"], "armor": out["attack"]}
        return self.shoot_eval.evaluate(cmd, math.radians(gy_yaw_deg), math.radians(gy_pitch_deg))
