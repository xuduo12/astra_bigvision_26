"""靶机运动预测：旋转（自转/小陀螺）与移动（整体平移/纵向）两条链分开（2026-12-25）。

背景：live_simfire 之前只用一个 KF（KalmanSmoother）对 yaw/pitch 做短时外推，
把靶机**自转**造成的锁定板视线摆动与靶机**整体移动**造成的靶心视线漂移
混在同一个角速度里，既无法分别调参，也无法在测试图里分别度量。

分离依据（时间尺度分解，不依赖靶机几何/板数/半径先验）：
  视线角 θ(t) = θ_center(t) + δ_spin(t)
  - 移动预测 MovePredictor：θ_center 是**低频漂移**（横向平移→yaw 漂移，
    纵向→distance 变化→ToF 变化，pitch 也随之变化）。用低带宽 CV 滤波估计
    center / rate，并对偏离中心的观测降权（防自转摆动把中心带走）。
  - 旋转预测 SpinPredictor：δ_spin = θ - θ_center 是**高频残差**（板绕靶心转）。
    主路用**正弦相位模型**：对最近 0.3 s 残差做频率网格 + 线性最小二乘拟合
    δ(t) ≈ a·sin(2πf t) + b·cos(2πf t)（f∈[0.9,12] Hz，覆盖单板/4 板小陀螺），
    直接给出 δ(t+h) − δ(t) 作为 spin lead（不是线性斜率外推，避免半个周期后反向）；
    拟合不过门（残差小/不周期/样本不足）→ 退回短窗线性斜率，再不行 → 0（静止靶）。

合成：θ(t+h) ≈ center + rate_move·h + residual + rate_spin·h
即 total_lead = move_lead + spin_lead；两路都带硬上限，防检测噪声被 horizon 放大。

单位：角度 deg、角速度 deg/s、距离 m、时间 s（与 live_simfire 内部口径一致）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .prediction_core import (
    _ag_wrap180, _ag_v_deadband, _ag_soft_dead, _ag_rot2,
    _ShapeMotionTracker, _SettleGate, _TrendHarmonicBranch, _OrbitSlotBranch,
    _SlotHarmonicTracker, _PeriodicHarmonicTracker, _ag_periodic_reliable, _TransHarmonicFitter, _VaPhaseGate,
)


DEFAULT_PARAMS = {
    # 移动预测（低带宽 CV）
    # 2026-12-25 实测：q 12 会把 1–2 Hz 的自转残差当靶心漂移吸收（旋转误检为移动）；
    # 降到 5/4 后低频自转留在残差里交给 spin 相位拟合，纯平移仍能在 ~0.4 s 内收敛
    "move_q_yaw": 5.0, "move_q_pitch": 4.0, "move_r_yaw": 0.35, "move_r_pitch": 0.30,
    "move_q_dist": 0.8, "move_r_dist": 0.08,
    "move_clip_deg": 1.8,          # |观测-中心预测| 超过该值视为旋转残差 → 降权
    "move_max_lead_deg": 8.0,      # 移动提前量硬上限
    # 2026-12-26：move_active 改按角速度/距离速率判定，避免 horizon 从 35ms 拉到弹丸 ToF(~0.3s)
    # 后把微小噪声速率也判成“移动活跃”（原按 lead>=0.10° 判定，0.3s 时域下 0.33°/s 就触发）
    "move_rate_min_dps": 2.5, "move_dist_rate_min_mps": 0.25,
    # 旋转预测：主路正弦相位拟合
    # 2026-12-25：窗 0.30 s 只能覆盖 ≥2.7 Hz（4 板 540°/s 的 6 Hz 够、单板 1.5 Hz 不够），
    # 实测旋转误判为 move；窗放宽到 1.0 s、频带 0.8–12 Hz，覆盖单板 360–900°/s 到 4 板 900°/s。
    "spin_fit_window_s": 1.00, "spin_fit_min_samples": 16, "spin_fit_min_span_s": 0.15,
    "spin_freq_min_hz": 0.85, "spin_freq_max_hz": 12.0, "spin_freq_step_hz": 0.2,
    # ≥0.92 个周期：压掉 0.3 Hz 平移摆动被 0.8 Hz 半周期“拟合”成旋转的误判
    "spin_fit_min_cycles": 0.92, "spin_fit_r2_min": 0.60, "spin_min_amp_deg": 0.80,
    "spin_ref_tau_s": 1.2,          # 相位拟合的慢中心参考 EMA τ（只用于分离残差，不做输出）
    # 旋转预测：退路短窗线性斜率
    "spin_window_s": 0.05, "spin_min_span_s": 0.02,
    "spin_min_range_deg": 0.50, "spin_rate_min_dps": 20.0,
    "spin_rate_max_dps": 400.0, "spin_ema": 0.5,
    "spin_max_lead_deg": 3.0,      # 旋转提前量硬上限
}

# 低频段网格更细（0.05 Hz）：1–2 Hz 单板自转用 0.2 Hz 网格会差半格（1.4 vs 1.5 Hz），
# 相位漂移会让 de-spin 扣不干净、残余泄漏回 move（实测 1.5 Hz 漏 ~4°/s）。
def _freq_grid(fmin, fmax, step):
    return np.concatenate([
        np.arange(float(fmin), 3.0, 0.05),
        np.arange(3.0, float(fmax) + 1e-9, float(step)),
    ]).astype(float)


_FREQS = _freq_grid(DEFAULT_PARAMS["spin_freq_min_hz"],
                    DEFAULT_PARAMS["spin_freq_max_hz"],
                    DEFAULT_PARAMS["spin_freq_step_hz"])


def _sinusoid_fit(ts, ys, freqs):
    """对残差做频率网格正弦拟合，返回 (f, a, b, r2)；数据不足返回 None。"""
    tt = np.asarray(ts, dtype=float)
    yy = np.asarray(ys, dtype=float)
    if tt.size < 3:
        return None
    tt = tt - tt[0]
    ym = float(yy.mean())
    yc = yy - ym
    tss = float((yc * yc).sum())
    if tss <= 1e-9:
        return None
    ang = 2.0 * np.pi * freqs[:, None] * tt[None, :]
    S = np.sin(ang)
    C = np.cos(ang)
    SS = (S * S).sum(1)
    CC = (C * C).sum(1)
    SC = (S * C).sum(1)
    Sy = S @ yc
    Cy = C @ yc
    det = SS * CC - SC * SC
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    a = (CC * Sy - SC * Cy) / det
    b = (SS * Cy - SC * Sy) / det
    explained = a * Sy + b * Cy
    r2 = explained / tss
    k = int(np.argmax(r2))
    return float(freqs[k]), float(a[k]), float(b[k]), float(r2[k])


@dataclass
class MotionPrediction:
    move_yaw_deg: float = 0.0
    move_pitch_deg: float = 0.0
    spin_yaw_deg: float = 0.0
    spin_pitch_deg: float = 0.0
    move_rate_yaw: float = 0.0
    move_rate_pitch: float = 0.0
    spin_rate_yaw: float = 0.0
    spin_rate_pitch: float = 0.0
    center_yaw: Optional[float] = None
    center_pitch: Optional[float] = None
    center_dist: Optional[float] = None
    dist_rate: float = 0.0
    resid_yaw: float = 0.0
    resid_pitch: float = 0.0
    horizon_y_s: float = 0.0
    horizon_p_s: float = 0.0
    spin_active: bool = False
    spin_mode: str = ""            # "phase" / "slope" / ""
    spin_freq_hz: float = 0.0
    spin_amp_deg: float = 0.0
    spin_r2: float = 0.0
    move_active: bool = False
    valid: bool = False

    @property
    def total_yaw_lead(self) -> float:
        return self.move_yaw_deg + self.spin_yaw_deg

    @property
    def total_pitch_lead(self) -> float:
        return self.move_pitch_deg + self.spin_pitch_deg

    @property
    def rate_yaw_total(self) -> float:
        return self.move_rate_yaw + self.spin_rate_yaw

    @property
    def rate_pitch_total(self) -> float:
        return self.move_rate_pitch + self.spin_rate_pitch


class _CV:
    """标量 CV（位置 + 速度）Kalman；update 支持 r_scale 降权离群观测。"""

    def __init__(self, q_acc: float, r_meas: float):
        self.q = max(1e-3, float(q_acc))
        self.r = max(1e-3, float(r_meas))
        self.x = None
        self.v = 0.0
        self.t = None
        self.p00 = self.p01 = self.p11 = 0.0

    def reset(self):
        self.x = None
        self.v = 0.0
        self.t = None
        self.p00 = self.p01 = self.p11 = 0.0

    def predict_var(self, t: float):
        if self.x is None or self.t is None:
            return None
        dt = max(0.0, min(0.25, float(t) - float(self.t)))
        p00 = self.p00 + 2.0 * dt * self.p01 + dt * dt * self.p11 + self.q * dt ** 3 / 3.0
        return self.x + self.v * dt, p00

    def update(self, z: float, t: float, r_scale: float = 1.0):
        z = float(z)
        t = float(t)
        if self.x is None:
            self.x = z
            self.v = 0.0
            self.t = t
            self.p00 = self.r * self.r
            self.p01 = 0.0
            self.p11 = 400.0
            return self.x, self.v
        dt = t - float(self.t)
        if dt <= 0.0:
            return self.x, self.v
        self.t = t
        dt = min(dt, 0.25)
        x_pred = self.x + self.v * dt
        p00 = self.p00 + 2.0 * dt * self.p01 + dt * dt * self.p11 + self.q * dt ** 3 / 3.0
        p01 = self.p01 + dt * self.p11 + self.q * dt * dt / 2.0
        p11 = self.p11 + self.q * dt
        r_eff = self.r * max(1.0, float(r_scale))
        s = p00 + r_eff * r_eff
        k0 = p00 / s
        k1 = p01 / s
        innov = z - x_pred
        self.x = x_pred + k0 * innov
        self.v = self.v + k1 * innov
        self.p00 = (1.0 - k0) * p00
        self.p01 = (1.0 - k0) * p01
        self.p11 = p11 - k1 * p01
        return self.x, self.v


class MovePredictor:
    """移动预测：靶心视线低频漂移（yaw/pitch）+ 距离变化率。"""

    def __init__(self, params: Optional[dict] = None):
        p = dict(DEFAULT_PARAMS)
        if params:
            p.update({k: v for k, v in params.items() if v is not None})
        self.p = p
        self.yaw = _CV(p["move_q_yaw"], p["move_r_yaw"])
        self.pitch = _CV(p["move_q_pitch"], p["move_r_pitch"])
        self.dist = _CV(p["move_q_dist"], p["move_r_dist"])
        self.valid = False

    def reset(self):
        self.yaw.reset()
        self.pitch.reset()
        self.dist.reset()
        self.valid = False

    def _r_scale(self, cv: _CV, z: float, t: float) -> float:
        pv = cv.predict_var(t)
        if pv is None:
            return 1.0
        pred, _ = pv
        d = abs(float(z) - pred)
        clip = max(0.05, float(self.p["move_clip_deg"]))
        if d <= clip:
            return 1.0
        return min(25.0, (d / clip) ** 2)

    def update(self, yaw_deg: float, pitch_deg: float, dist_m, t: float):
        rsy = self._r_scale(self.yaw, yaw_deg, t)
        rsp = self._r_scale(self.pitch, pitch_deg, t)
        cy, ry = self.yaw.update(yaw_deg, t, r_scale=rsy)
        cp, rp = self.pitch.update(pitch_deg, t, r_scale=rsp)
        cd = rd = None
        if dist_m is not None:
            cd, rd = self.dist.update(float(dist_m), t, r_scale=1.0)
        self.valid = True
        return {
            "center_yaw": cy, "center_pitch": cp, "center_dist": cd,
            "rate_yaw": float(ry), "rate_pitch": float(rp),
            "rate_dist": float(rd or 0.0),
        }


class SpinPredictor:
    """旋转预测：中心去除后的残差 → 正弦相位拟合（主）/ 短窗斜率（退）。"""

    def __init__(self, params: Optional[dict] = None):
        p = dict(DEFAULT_PARAMS)
        if params:
            p.update({k: v for k, v in params.items() if v is not None})
        self.p = p
        self.buf = []          # [(t, residual_yaw, residual_pitch)]  1.0 s 窗（相位拟合）
        self.rate_yaw = 0.0
        self.rate_pitch = 0.0
        self.active = False
        self.mode = ""
        self.freq_hz = 0.0
        self.amp_deg = 0.0
        self.r2 = 0.0
        # 2026-12-26：频率网格跟随实例参数生成（原固定用模块级 _FREQS，覆盖 spin_freq_min_hz
        # 到 0.7 Hz 时低频段实际仍只有 0.85 Hz 起的网格，慢自转拟合不到正确频率）
        self._freqs = _freq_grid(p["spin_freq_min_hz"], p["spin_freq_max_hz"],
                                 p["spin_freq_step_hz"])
        # 相位模型参数：(t0, w_rad_s, a_yaw, b_yaw, a_pitch, b_pitch) 或 None；
        # 用于把旋转分量从中心滤波输入里扣除（旋转不再泄漏成移动）
        self.model = None
        # 慢中心参考（EMA，仅用于提取自转残差做相位拟合；不参与输出，避免 de-spin 自反馈）
        self.slow_y = None
        self.slow_p = None
        self.slow_t = None

    def reset(self):
        self.buf = []
        self.rate_yaw = 0.0
        self.rate_pitch = 0.0
        self.active = False
        self.mode = ""
        self.freq_hz = 0.0
        self.amp_deg = 0.0
        self.r2 = 0.0
        self.model = None
        self.slow_y = None
        self.slow_p = None
        self.slow_t = None

    def model_value(self, t: float):
        """上一相位模型当前的残差预测 (res_yaw, res_pitch)，无模型/未激活=0。"""
        m = self.model
        if m is None or not self.active or self.mode != "phase":
            return 0.0, 0.0
        t0, w, ay, by, ap, bp = m
        dt = float(t) - float(t0)
        return (ay * math.sin(w * dt) + by * math.cos(w * dt),
                ap * math.sin(w * dt) + bp * math.cos(w * dt))

    @staticmethod
    def _slope(ts, vs) -> float:
        n = len(ts)
        if n < 2:
            return 0.0
        tm = sum(ts) / n
        vm = sum(vs) / n
        num = sum((t - tm) * (v - vm) for t, v in zip(ts, vs))
        den = sum((t - tm) ** 2 for t in ts)
        return num / den if den > 1e-9 else 0.0

    def _phase_axis(self, ts, ys, t: float, h_s: float):
        """相位拟合单轴：返回 (f, amp, r2, delta_lead, rate_now) 或 None。"""
        p = self.p
        res = _sinusoid_fit(ts, ys, self._freqs)
        if res is None:
            return None
        f, a, b, r2 = res
        amp = math.hypot(a, b)
        span = float(ts[-1]) - float(ts[0])
        if (r2 < float(p["spin_fit_r2_min"]) or amp < float(p["spin_min_amp_deg"])
                or f < float(p["spin_freq_min_hz"]) or f > float(p["spin_freq_max_hz"])
                or span * f < float(p["spin_fit_min_cycles"])):
            return None
        t0 = float(ts[0])
        w = 2.0 * math.pi * f

        def val(x):
            return a * math.sin(w * (x - t0)) + b * math.cos(w * (x - t0))

        delta = val(t + max(0.0, h_s)) - val(t)
        rate = a * w * math.cos(w * (t - t0)) - b * w * math.sin(w * (t - t0))
        return f, amp, r2, delta, rate, (t0, w, a, b)

    def update(self, t: float, yaw_deg: float, pitch_deg: float,
               horizon_y_s: float, horizon_p_s: float):
        """输入原始视线角，内部用慢 EMA 中心提残差做相位拟合（与 MovePredictor 解耦）。"""
        p = self.p
        t = float(t)
        tau = max(0.2, float(p.get("spin_ref_tau_s", 1.2)))
        if self.slow_y is None or self.slow_t is None:
            self.slow_y, self.slow_p, self.slow_t = float(yaw_deg), float(pitch_deg), t
        else:
            dt_ref = max(0.0, min(0.3, t - self.slow_t))
            self.slow_t = t
            a_ref = 1.0 - math.exp(-dt_ref / tau) if dt_ref > 0.0 else 0.0
            self.slow_y += a_ref * (float(yaw_deg) - self.slow_y)
            self.slow_p += a_ref * (float(pitch_deg) - self.slow_p)
        resid_y = float(yaw_deg) - self.slow_y
        resid_p = float(pitch_deg) - self.slow_p
        self.buf.append((t, resid_y, resid_p))
        fit_win = float(p["spin_fit_window_s"])
        while self.buf and float(t) - self.buf[0][0] > fit_win:
            self.buf.pop(0)
        n = len(self.buf)
        span = (self.buf[-1][0] - self.buf[0][0]) if n >= 2 else 0.0
        lmax = float(p["spin_max_lead_deg"])

        # ---- 主路：正弦相位拟合（0.30 s 窗，频率网格）----
        if (n >= int(p["spin_fit_min_samples"])
                and span >= float(p["spin_fit_min_span_s"])):
            ts = [x[0] for x in self.buf]
            ys = [x[1] for x in self.buf]
            ys_p = [x[2] for x in self.buf]
            ph_y = self._phase_axis(ts, ys, t, horizon_y_s)
            ph_p = self._phase_axis(ts, ys_p, t, horizon_p_s)
            if ph_y is not None or ph_p is not None:
                self.mode = "phase"
                self.active = True
                my = ph_y[5] if ph_y is not None else (float(t), 0.0, 0.0, 0.0)
                mp_ = ph_p[5] if ph_p is not None else (float(t), 0.0, 0.0, 0.0)
                # 单轴缺失时该轴模型归零（不再用上一帧旧模型扣该项）
                self.model = (my[0], my[1], my[2], my[3], mp_[2], mp_[3])
                if ph_y is not None:
                    self.freq_hz, self.amp_deg, self.r2 = ph_y[0], ph_y[1], ph_y[2]
                    self.rate_yaw = ph_y[4]
                    ly = max(-lmax, min(lmax, ph_y[3]))
                else:
                    self.rate_yaw = 0.0
                    ly = 0.0
                if ph_p is not None:
                    if ph_y is None:
                        self.freq_hz, self.amp_deg, self.r2 = ph_p[0], ph_p[1], ph_p[2]
                    self.rate_pitch = ph_p[4]
                    lp = max(-lmax, min(lmax, ph_p[3]))
                else:
                    self.rate_pitch = 0.0
                    lp = 0.0
                rmax = max(1.0, float(p["spin_rate_max_dps"]))
                self.rate_yaw = max(-rmax, min(rmax, self.rate_yaw))
                self.rate_pitch = max(-rmax, min(rmax, self.rate_pitch))
                return ly, lp

        # ---- 退路：短窗线性斜率（静止/周期不明）----
        win = float(p["spin_window_s"])
        short = [x for x in self.buf if float(t) - x[0] <= win]
        ns = len(short)
        sp_s = (short[-1][0] - short[0][0]) if ns >= 2 else 0.0
        if ns >= 3 and sp_s >= float(p["spin_min_span_s"]):
            ts = [x[0] for x in short]
            ys = [x[1] for x in short]
            ys_p = [x[2] for x in short]
            rng = max(max(ys) - min(ys), max(ys_p) - min(ys_p))
            sy = self._slope(ts, ys)
            sp = self._slope(ts, ys_p)
            rmax = max(1.0, float(p["spin_rate_max_dps"]))
            sy = max(-rmax, min(rmax, sy))
            sp = max(-rmax, min(rmax, sp))
            alpha = float(p["spin_ema"])
            self.rate_yaw = (1.0 - alpha) * self.rate_yaw + alpha * sy
            self.rate_pitch = (1.0 - alpha) * self.rate_pitch + alpha * sp
            rmin = float(p["spin_rate_min_dps"])
            if (rng >= float(p["spin_min_range_deg"])
                    and max(abs(self.rate_yaw), abs(self.rate_pitch)) >= rmin):
                self.mode = "slope"
                self.active = True
                self.freq_hz = 0.0
                self.amp_deg = 0.0
                self.r2 = 0.0
                ly = max(-lmax, min(lmax, self.rate_yaw * max(0.0, float(horizon_y_s))))
                lp = max(-lmax, min(lmax, self.rate_pitch * max(0.0, float(horizon_p_s))))
                return ly, lp
        self.mode = ""
        self.active = False
        self.freq_hz = 0.0
        self.amp_deg = 0.0
        self.r2 = 0.0
        self.rate_yaw = 0.0
        self.rate_pitch = 0.0
        self.model = None
        return 0.0, 0.0


class MotionPredictor:
    """把旋转预测与移动预测组合成一路（两条链完全独立，可分别读取/度量）。"""

    def __init__(self, params: Optional[dict] = None):
        self.p = dict(DEFAULT_PARAMS)
        if params:
            self.p.update({k: v for k, v in params.items() if v is not None})
        self.move = MovePredictor(self.p)
        self.spin = SpinPredictor(self.p)

    def reset_spin(self):
        self.spin.reset()

    def reset_all(self):
        self.move.reset()
        self.spin.reset()

    def update(self, yaw_deg: float, pitch_deg: float, dist_m, t: float,
               horizon_y_s: float, horizon_p_s: float) -> MotionPrediction:
        out = MotionPrediction()
        out.horizon_y_s = max(0.0, float(horizon_y_s))
        out.horizon_p_s = max(0.0, float(horizon_p_s))
        # 2026-12-25：去旋转（de-spin）——本轮更新中心 CV 前先扣除已锁定的相位模型分量，
        # 使旋转摆动不再被移动滤波吸收（此前 1–2 Hz 自转被误报为 move）。
        sy0 = sp0 = 0.0
        if self.spin.model is not None and self.spin.active and self.spin.mode == "phase":
            sy0, sp0 = self.spin.model_value(t)
        mv = self.move.update(float(yaw_deg) - sy0, float(pitch_deg) - sp0, dist_m, t)
        out.center_yaw = mv["center_yaw"]
        out.center_pitch = mv["center_pitch"]
        out.center_dist = mv["center_dist"]
        out.move_rate_yaw = mv["rate_yaw"]
        out.move_rate_pitch = mv["rate_pitch"]
        out.dist_rate = mv["rate_dist"]
        out.resid_yaw = float(yaw_deg) - float(out.center_yaw)
        out.resid_pitch = float(pitch_deg) - float(out.center_pitch)
        lm = float(self.p["move_max_lead_deg"])
        out.move_yaw_deg = max(-lm, min(lm, out.move_rate_yaw * out.horizon_y_s))
        out.move_pitch_deg = max(-lm, min(lm, out.move_rate_pitch * out.horizon_p_s))
        out.move_active = (
            abs(out.move_rate_yaw) >= float(self.p.get("move_rate_min_dps", 2.5))
            or abs(out.move_rate_pitch) >= float(self.p.get("move_rate_min_dps", 2.5))
            or abs(out.dist_rate) >= float(self.p.get("move_dist_rate_min_mps", 0.25)))
        out.spin_yaw_deg, out.spin_pitch_deg = self.spin.update(
            t, float(yaw_deg), float(pitch_deg), out.horizon_y_s, out.horizon_p_s)
        out.spin_rate_yaw = self.spin.rate_yaw
        out.spin_rate_pitch = self.spin.rate_pitch
        out.spin_active = bool(self.spin.active)
        out.spin_mode = self.spin.mode
        out.spin_freq_hz = self.spin.freq_hz
        out.spin_amp_deg = self.spin.amp_deg
        out.spin_r2 = self.spin.r2
        out.valid = True
        return out


# ================= 2026-12-26：面向弹丸 ToF 的 yaw 绝对目标预测 =================
AIM_DEFAULT_PARAMS = {
    # 移动角速度 EMA 时间常数与硬门限（低于门限不外推，防静止/准静止时把速率噪声乘 ~0.3s ToF 放大）
    "rate_tau_s": 0.16, "rate_gate_dps": 4.0,
    "move_max_rate_dps": 35.0,       # 移动速率分量上限（°/s）
    "move_lead_cap_deg": 8.0,        # 移动提前量硬上限（°）
    "spin_lead_cap_deg": 12.0,       # 旋转相位模型提前量硬上限（°；仅 phase 模式采用）
    "out_tau_s": 0.045,              # 输出绝对目标一阶低通 τ（s），抑制残差跳变
}


def bullet_tof_s(distance_m, v0_mps, k_drag):
    """按弹丸初速 v0 与平方阻力系数 k_drag 解析估算水平飞行时间 ToF（s）。

    由 dv/dx = -k·v 积分得 x(t) = ln(1 + k·v0·t)/k → t = (exp(k·D) - 1) / (k·v0)。
    与 42.5mm 弹道表（k=0.0043965, v0=12 m/s）RK4 解对比：
      D=2m: 0.1674s vs 0.1678s；D=3.5m: 0.2939s vs 0.2961s；D=5m: 0.4213s vs 0.4280s。
    O(1) 无缓存未命中，适合在相机主循环内按每帧实测距离连续调用。
    """
    try:
        d = float(distance_m)
        v0 = float(v0_mps)
        k = float(k_drag)
    except (TypeError, ValueError):
        return 0.0
    if not (0.3 <= d <= 30.0 and v0 > 0.5):
        return 0.0
    kd = k * d
    if abs(kd) < 1e-6:
        return d / v0
    return max(0.0, (math.exp(kd) - 1.0) / (k * v0))


def _wrap180_local(a: float) -> float:
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


class YawAimPredictor:
    """中心伺服 yaw 绝对目标合成器：KF 后验位置 + 平滑移动提前量 + 正弦相位旋转提前量。

    为什么不用 KalmanSmoother.predict(t_cap + ToF) 直接外推：
      实测 follow_20261226_015037 KF 瞬时角速度标准差 18.8°/s（p99≈41°/s），
      乘以 ~0.33s 的弹丸 ToF 会产生 ±6~10° 的指令抖动（原 lead 只有 35ms 时已出现 ±9° 偏移）。
      这里对 de-spin 后的低带宽移动速率做 EMA + 门限（不做门限幅值扣减，避免削小平移速度），
      旋转分量只在正弦相位模型（mode=='phase'）成立时取 δ(t+h)-δ(t)（能提前回摆、不会沿切线追飞），
      最后对合成目标角做短低通，保证静止稳、平移准、旋转按相位走。
    """

    def __init__(self, params: Optional[dict] = None):
        p = dict(AIM_DEFAULT_PARAMS)
        if params:
            p.update({k: v for k, v in params.items() if v is not None})
        self.p = p
        self.mv_ema = 0.0
        self.last_t = None
        self.out = None

    def reset(self):
        self.mv_ema = 0.0
        self.last_t = None
        self.out = None

    def update(self, t_cap: float, yaw_post_deg: float, pred: Optional[MotionPrediction],
               h_lat_s: float, tof_s: float):
        """返回预测的弹着时刻绝对方位角（deg，编码器/世界方位同坐标系）。"""
        t = float(t_cap)
        dt = min(0.1, max(0.002, t - self.last_t)) if (self.last_t is not None and t > self.last_t) else 0.015
        self.last_t = t
        ar = 1.0 - math.exp(-dt / max(1e-3, float(self.p["rate_tau_s"])))
        mr_raw = float(pred.move_rate_yaw) if (pred is not None and pred.move_active) else 0.0
        self.mv_ema += ar * (mr_raw - self.mv_ema)
        gate = float(self.p["rate_gate_dps"])
        mr = self.mv_ema if abs(self.mv_ema) >= gate else 0.0
        rmax = max(1.0, float(self.p["move_max_rate_dps"]))
        mr = max(-rmax, min(rmax, mr))
        h = max(0.0, float(h_lat_s)) + max(0.0, float(tof_s))
        mv_cap = max(0.0, float(self.p["move_lead_cap_deg"]))
        mv_lead = max(-mv_cap, min(mv_cap, mr * h))
        sp_lead = 0.0
        if pred is not None and pred.spin_active and pred.spin_mode == "phase":
            sp_cap = max(0.0, float(self.p["spin_lead_cap_deg"]))
            sp_lead = max(-sp_cap, min(sp_cap, float(pred.spin_yaw_deg)))
        raw = _wrap180_local(float(yaw_post_deg) + mv_lead + sp_lead)
        ao = 1.0 - math.exp(-dt / max(1e-3, float(self.p["out_tau_s"])))
        self.out = raw if self.out is None else _wrap180_local(self.out + ao * _wrap180_local(raw - self.out))
        return self.out


class YawLeadPredictor:
    """v3 轻量自适应 yaw 绝对目标预测器（2026-12-26 第二轮实测问题后重做）。

    与上一版 YawAimPredictor 的差异（针对实跑暴露的起停慢/过冲、旋转误判移动甩出车）：
    1) 位置/速度用单一 α-β 滤波（高 α=0.78 启动响应快、小 β=0.07 速度平滑且急停后快速衰减），
       不再叠加低带宽 _CV(_r_scale 把启动偏差 >1.8° 当真移动降权) + 160ms EMA 双重滞后；
    2) 对「提前量偏移本身」做速率限制 lead_slew_dps（默认 30°/s）：移动开始/停止或切模式时
       提前量平滑爬升/退坡，PRED 框绝不单帧跳几十像素；平移稳态仍给足 (h_lat+ToF)·v 提前量；
    3) 移动 vs 旋转区分用云台偏轴修正后的「板宽相对调制率」：
       w_corr = w·cos²(atan((u-cx)/fx)) 去除云台偏转透视虚宽，纯平移时 r_w≈tan(入射角)·方位角速率（很小），
       自转/摆动时板法线角速度远大于轨道偏移角速度，r_w 大 5–10 倍（带滞回防抖）；
       旋转模式下采用短窗正弦相位预测（会随相位回摆而不沿切线追飞）并硬限幅在拟合包络中心 ±spin_cap 内；
    4) 跳变保护：单帧残差 >jump_gate_deg 或切锁 reset_segment 只清零速度/提前量并锚定新位置，
       不把切板阶跃注入速度滤波器。

    全部串口安全限速（yaw 0.5 rad/s、pitch 1.0 rad/s）与 step_to_abs 出口逻辑不变。
    """

    DEFAULTS = dict(
        alpha=0.60, beta=0.12, v_tau_s=0.08, v_gate_on_dps=4.0, v_gate_off_dps=2.0,
        brake_beta_boost=3.0, mv_lead_cap_deg=5.0,
        lead_slew_dps=35.0, lead_slew_dn_dps=150.0, out_tau_s=0.012, jump_gate_deg=6.0,
        w_win_s=0.16, w_tau_s=0.06, w_enter=0.55, w_exit=0.38, enter_frames=3, exit_hold_s=0.15,
        spin_cap_deg=3.6, sin_win_s=0.42, sin_fmin=0.45, sin_fmax=4.0, sin_fstep=0.05,
    )

    def __init__(self, params: Optional[dict] = None):
        self.p = dict(self.DEFAULTS)
        if params:
            self.p.update({k: v for k, v in params.items() if v is not None})
        self.reset()

    def reset(self):
        self.x = None
        self.v = 0.0
        self.vlp = 0.0
        self.gate_on = False
        self.t_prev = None
        self.lead = 0.0
        self.yhist = []
        self.whist = []
        self.rw = 0.0
        self.rw_t = None
        self.spin_on = False
        self.enter_cnt = 0
        self.exit_timer = 0.0
        self.out = None
        self.out_t = None
        self.last_diag = {}

    def reset_segment(self):
        """同目标换航迹 ID 或切锁时调用：保留当前位置锚定，清速度/宽度历史防止阶跃变假提前量。"""
        self.v = 0.0
        self.vlp = 0.0
        self.gate_on = False
        self.lead = 0.0
        self.yhist = []
        self.whist = []
        self.rw = 0.0
        self.rw_t = None
        self.spin_on = False
        self.enter_cnt = 0
        self.exit_timer = 0.0
        self.out = None

    def _sin_fit(self, t_imp):
        p = self.p
        arr = self.yhist[-60:]
        n = len(arr)
        if n < 14 or (arr[-1][0] - arr[0][0]) < 0.18:
            return None
        ts = np.array([q[0] for q in arr], dtype=float)
        ys = np.array([q[1] for q in arr], dtype=float)
        yu = [float(ys[0])]
        for v in ys[1:]:
            yu.append(yu[-1] + _wrap180_local(float(v) - yu[-1]))
        ys = np.array(yu, dtype=float)
        tref = float(ts[-1])
        dt = ts - tref
        freqs = np.arange(p["sin_fmin"], p["sin_fmax"] + 1e-9, p["sin_fstep"])
        w = 2.0 * math.pi * freqs
        S = np.sin(np.outer(w, dt))
        C = np.cos(np.outer(w, dt))
        M = np.zeros((len(freqs), 3, 3), dtype=float)
        M[:, 0, 0] = n
        M[:, 0, 1] = S.sum(axis=1)
        M[:, 0, 2] = C.sum(axis=1)
        M[:, 1, 0] = M[:, 0, 1]
        M[:, 1, 1] = (S * S).sum(axis=1)
        M[:, 1, 2] = (S * C).sum(axis=1)
        M[:, 2, 0] = M[:, 0, 2]
        M[:, 2, 1] = M[:, 1, 2]
        M[:, 2, 2] = (C * C).sum(axis=1)
        M += np.eye(3)[None, :, :] * 1e-9
        R = np.stack([np.full(len(freqs), float(ys.sum())),
                      (S * ys[None, :]).sum(axis=1),
                      (C * ys[None, :]).sum(axis=1)], axis=1)
        try:
            sol = np.linalg.solve(M, R)
        except Exception:
            return None
        yp = sol[:, 0:1] + sol[:, 1:2] * S + sol[:, 2:3] * C
        var_y = float(((ys - ys.mean()) ** 2).sum()) or 1e-9
        r2 = 1.0 - ((ys[None, :] - yp) ** 2).sum(axis=1) / var_y
        ib = int(np.argmax(r2))
        f = float(freqs[ib])
        c0, a, b = float(sol[ib, 0]), float(sol[ib, 1]), float(sol[ib, 2])
        amp = math.hypot(a, b)
        dti = float(t_imp) - tref
        yi = c0 + a * math.sin(2.0 * math.pi * f * dti) + b * math.cos(2.0 * math.pi * f * dti)
        return yi, c0, amp, max(0.0, min(1.0, float(r2[ib])))

    def update(self, t_cap, yaw_meas, h_lat_s, tof_s, width_px=None, u_px=None,
               cx_px=328.7832, fx_px=1301.36):
        """返回预测的弹着时刻绝对目标方位角（deg）。tof_s 由调用方按每帧实测距离计算。"""
        p = self.p
        t = float(t_cap)
        h = max(0.0, float(h_lat_s)) + max(0.0, float(tof_s))
        dt = min(0.12, max(0.002, t - self.t_prev)) if (self.t_prev is not None and t > self.t_prev) else 0.014
        if self.x is None:
            self.x = float(yaw_meas)
            self.v = 0.0
        else:
            xp = _wrap180_local(self.x + self.v * dt)
            r = _wrap180_local(float(yaw_meas) - xp)
            if abs(r) > float(p["jump_gate_deg"]):
                self.x = float(yaw_meas)
                self.v = 0.0
                self.vlp = 0.0
                self.gate_on = False
                self.yhist = []
                self.whist = []
                self.lead = 0.0
                self.rw = 0.0
                self.spin_on = False
                self.enter_cnt = 0
                self.out = None
            else:
                be = float(p["beta"])
                if self.v * r < 0.0 and abs(r) > 0.15:
                    be *= float(p["brake_beta_boost"])  # 刹车残差反向 -> 速度快速塌缩防过冲
                self.x = _wrap180_local(xp + float(p["alpha"]) * r)
                self.v = max(-45.0, min(45.0, self.v + (be / dt) * r))
        av = 1.0 - math.exp(-dt / max(1e-3, float(p["v_tau_s"])))
        self.vlp += av * (self.v - self.vlp)
        self.t_prev = t
        self.yhist.append((t, float(yaw_meas)))
        self.yhist = [q for q in self.yhist if t - q[0] <= float(p["sin_win_s"]) + 1e-9]

        # 云台偏轴修正宽度调制率 r_w（1/s）
        if width_px is not None and width_px > 2.0:
            w_corr = float(width_px) * (math.cos(math.atan((float(u_px if u_px is not None else cx_px) - cx_px) / fx_px)) ** 2)
            self.whist.append((t, math.log(max(2.0, w_corr))))
        self.whist = [q for q in self.whist if t - q[0] <= float(p["w_win_s"]) + 1e-9]
        rw_inst = 0.0
        if len(self.whist) >= 5 and (self.whist[-1][0] - self.whist[0][0]) >= 0.06:
            ts = np.array([q[0] for q in self.whist], dtype=float) - t
            ls = np.array([q[1] for q in self.whist], dtype=float)
            tc = ts - ts.mean()
            var = float((tc * tc).sum())
            if var > 1e-9:
                rw_inst = max(0.0, abs(float((tc * (ls - ls.mean())).sum() / var)) - 0.06)
        arw = (1.0 - math.exp(-dt / max(1e-3, float(p["w_tau_s"])))) if self.rw_t is not None else 1.0
        self.rw_t = t
        self.rw += arw * (rw_inst - self.rw)

        if self.rw >= float(p["w_enter"]):
            self.enter_cnt += 1
            self.exit_timer = 0.0
        else:
            self.enter_cnt = 0
            self.exit_timer = (self.exit_timer + dt) if self.rw < float(p["w_exit"]) else 0.0
        if not self.spin_on and self.enter_cnt >= int(p["enter_frames"]):
            self.spin_on = True
        elif self.spin_on and self.exit_timer >= float(p["exit_hold_s"]):
            self.spin_on = False

        # 施密特滞回门控控制提前量开关（防阈值抖动），快速 v 限幅提前量大小（刹车瞬间立即收）
        if abs(self.vlp) >= float(p["v_gate_on_dps"]):
            self.gate_on = True
        elif abs(self.vlp) <= float(p["v_gate_off_dps"]) or abs(self.v) <= float(p["v_gate_off_dps"]):
            self.gate_on = False
        if not self.spin_on:
            cap_mv = max(0.0, float(p["mv_lead_cap_deg"]))
            if self.gate_on:
                vmag = math.copysign(min(abs(self.vlp), max(abs(self.v), float(p["v_gate_off_dps"]))), self.vlp)
            else:
                vmag = 0.0
            lead_t = max(-cap_mv, min(cap_mv, vmag * h))
        else:
            fit = self._sin_fit(t + h)
            ys_w = [q[1] for q in self.yhist]
            center_ref = float(np.median(ys_w)) if ys_w else self.x
            if fit is not None and fit[3] >= 0.45:
                yi, c0, amp, r2 = fit
                w_sin = max(0.0, min(1.0, (r2 - 0.45) / 0.35))
                center_ref = c0
                lin_part = self.x + max(-1.2, min(1.2, self.v * 0.06))
                raw_b = _wrap180_local(lin_part + w_sin * _wrap180_local(yi - lin_part))
                cap_e = min(float(p["spin_cap_deg"]), max(1.0, 1.15 * amp))
            else:
                raw_b = _wrap180_local(self.x + max(-1.2, min(1.2, self.v * 0.06)))
                cap_e = min(float(p["spin_cap_deg"]), 3.0)
            dev = max(-cap_e, min(cap_e, _wrap180_local(raw_b - center_ref)))
            sp_cap = float(p["spin_cap_deg"])
            lead_t = max(-sp_cap, min(sp_cap, _wrap180_local(center_ref + dev - self.x)))

        _slew = float(p["lead_slew_dps"]) if abs(lead_t) > abs(self.lead) else float(p["lead_slew_dn_dps"])
        max_dl = max(1.0, _slew) * dt
        dl = max(-max_dl, min(max_dl, lead_t - self.lead))
        self.lead = max(-float(p["mv_lead_cap_deg"]), min(float(p["mv_lead_cap_deg"]), self.lead + dl))
        raw = _wrap180_local(self.x + self.lead)
        ao = 1.0 - math.exp(-dt / max(1e-3, float(p["out_tau_s"])))
        self.out = raw if self.out is None else _wrap180_local(self.out + ao * _wrap180_local(raw - self.out))
        self.last_diag = dict(rw=self.rw, spin_on=self.spin_on, v_ab=self.v, lead=self.lead, x_ab=self.x)
        return self.out


# ================= 2026-12-26：反小陀螺自瞄 + 移动预测 严格向量叠加预测器 =================
# 设计标准（用户硬指标与物理分解）：
#   1) 移动预测：连续段趋势（线性斜率）+ 谐波联合最小二乘。线性趋势负责平移速度提前量，
#      谐波基负责曲线回摆（纯线性 rate*ToF 在 0.285s ToF 内对往复目标有 ~2° 切线曲率过冲）。
#   2) 反小陀螺自瞄：靶车装甲板绕车心公转，小陀螺旋转时单板可见段常仅 0.15–0.35s，频繁切板会饿死人肉分段拟合。
#      因此轨道相位使用“跨切板连续”的车心参考 + 相邻帧可见板相对方位增量 Δδ/dt 估自转角速度 Ω，
#      并用模 2π/N 对称 PLL（切到相邻板时相位差为整数板间距，模周期后≈0）维持连续不跳的轨道相位，
#      在刚体圆轨道圆上旋转参考相对向量并按弹着时正对度选择目标板槽（预测弹着位置而不是当前切线甩出）。
#   3) 移动 + 小陀螺叠加：两支路按自转角速度 |Ω| 的连续软权重 w_gyro（EMA 平滑，无硬开关）融合，
#      严格满足 aim = base + move_lead + gyro_lead（对角恒等式），丢检时同一模型曲线连续外推不冻结跳变。

AG_OVERLAY_DEFAULTS = dict(
    # 移动趋势-谐波支路
    mv_win_s=1.5, mv_f_min_hz=0.35, mv_f_max_hz=4.0, mv_f_step_hz=0.05, mv_harm_ridge=0.02,
    # 2026-12-26 04:4x 实测 trace 042640：静止靶下 mv_lead 曾顶到 ±14°，把靶推出 ±14° 半视场导致 44% 帧丢检；
    # 移动支路提前量上限收紧到 6°（正常移动预测需求约 2.5–3.5°），并加总偏移包络 max_total_lead_deg=7°（<半视场一半）。
    mv_lead_cap_deg=6.0,
    max_total_lead_deg=7.0,
    mv_jump_reanchor_deg=1.2,
    # 2026-12-26 05:4x 自激振荡修复（实跑 trace 052434 实锤）：
    # 1) 丢检间隔 >50ms 时不再把丢检前慢斜率与丢检后位移拼成一段拟合（曾把 60ms 盲区内 2.5° 位移折算成 40°/s 假速度，
    #    外推出 +2.65° 反向 move_lead 并作为 hold 锚点让云台盲冲过目标）；开新段并由 base 平滑桥接（τ=45ms）。
    # 2) 伺服层的超前量摆动由下游 ServoAimSmoother 位置/提前量分离平滑处理，预测器内部保留完整谐波模型
    #    （干净正弦跨半周期外推精度由 test_move_spin_superposition 消融保证）。
    mv_max_gap_s=0.05, mv_bridge_tau_s=0.045,
    # 小陀螺轨道支路
    orbit_r_m=0.32, n_slots=4, pll_k=0.25,
    center_q=8.0, center_r=0.25,
    omega_win_s=0.30, omega_tau_s=0.10, omega_dead_dps=26.0, omega_geom_cal=1.36,
    omega_cal_c_dead_dps=0.9,
    gyro_lead_cap_deg=10.0,
    # 融合权重（按 |Ω| 平滑斜坡）
    w_gyro_lo_dps=45.0, w_gyro_hi_dps=110.0, w_tau_s=0.15,
    # 2026-12-26 9:2x 锁定流周期多谐波（快旋/切板锯齿）分支参数
    per_win_s=2.8, per_f_min=0.75, per_f_max=4.5, per_refit_s=0.05,
    per_amp_min_deg=0.75, per_amp_cap_deg=30.0, per_ridge=0.05, per_err_gate=1.0, trend_lead_gain=0.0, trend_acc_gain=0.6, trend_acc_cap_deg=1.2,
    # 2026-12-26 12:5x 停稳门/平移方向持续性/平移关周期谐波/起步自适应短窗
    shape_trans_per_floor=0.0, persist_gain=1.0, persist_lo=0.15, persist_hi=0.80,
    onset_ols_boost=1.0, onset_win_v_s=0.16, onset_tau_v_ms=25.0,
)


def _ag_pure_spin_flag(shape_avail, shape_spin):
    return bool(shape_avail and float(shape_spin) > 0.35)


class AntiGyroMoveOverlayPredictor:
    """反小陀螺自瞄 + 移动预测叠加预测器（对外主接口，单位 deg/s，角度与 pose.yaw_deg 同系）。

    主循环调用顺序（每个视觉帧）：
      1) observe_dets(t_cap, det_bbox_cx_list, gimbal_yaw_at_cap, dist_hint)  —— 所有可见检测框都参与，切板不断流；
      2) pose.valid 帧：update_locked(t_cap, yaw_meas, switched=False) 更新两支路；
      3) result_at(t_eval, h_move, h_orb=None) 取叠加输出（pose 与短时丢检 coast 共用同一连续函数）。
    输出字典保证严格满足：aim == base + move_lead + gyro_lead（相差 <1e-9°）。
    """

    def __init__(self, params=None, fx=1301.3619, cx=328.7832):
        self.p = dict(AG_OVERLAY_DEFAULTS)
        if params:
            self.p.update({k: v for k, v in params.items() if v is not None})
        self.fx = float(fx); self.cx = float(cx)
        self.mv = _TrendHarmonicBranch(self.p)
        self.orb = _OrbitSlotBranch(self.p, self.fx, self.cx)
        # 2026-12-26 8:5x 慢自转/摆动模型支路（与 ServoLeadPredictor 同款多槽宽频谐波跟踪器）：
        # 纯自转 yaw 投影是 0.14–0.27Hz 慢摆，短窗线性趋势会把它当平移（trace 082643 实锤整段判 move）。
        self.slot_tr = _SlotHarmonicTracker(
            win_s=float(self.p.get('slot_win_s', 4.5)),
            f_min=float(self.p.get('slot_f_min', 0.12)),
            f_max=float(self.p.get('slot_f_max', 4.5)),
            amp_cap=float(self.p.get('slot_amp_cap_deg', 24.0)),
            amp_min=float(self.p.get('slot_amp_min_deg', 1.5)),
            f_gate_hi=float(self.p.get('slot_f_gate_hi', 2.8)),
            refit_s=float(self.p.get('slot_refit_s', 0.06)),
            tau_w=float(self.p.get('slot_tau_w_s', 1.4)),
            ridge=float(self.p.get('slot_ridge', 0.9)),
            max_slots=int(self.p.get('slot_max_n', 12)),
            assign_tol=float(self.p.get('slot_assign_tol_deg', 2.2)))
        # 2026-12-26 9:2x 锁定流周期多谐波（快旋/切板锯齿）分支
        self.ptr = _PeriodicHarmonicTracker(
            win_s=float(self.p.get('per_win_s', 2.8)),
            f_min=float(self.p.get('per_f_min', 0.75)),
            f_max=float(self.p.get('per_f_max', 4.5)),
            amp_cap=float(self.p.get('per_amp_cap_deg', 30.0)),
            refit_s=float(self.p.get('per_refit_s', 0.05)),
            ridge=float(self.p.get('per_ridge', 0.05)),
            amp_lo=float(self.p.get('per_amp_min_deg', 0.75)),
            amp_hi=float(self.p.get('per_amp_min_deg', 0.75)) * 1.8)
        self.shape = _ShapeMotionTracker(win_s=float(self.p.get('shape_win_s', 0.65)),
                                         wl_rel_thr=float(self.p.get('shape_wl_rel_thr', 0.16)),
                                         bal_rel_thr=float(self.p.get('shape_bal_rel_thr', 0.28)))
        self.settle = _SettleGate()
        self.va = _VaPhaseGate()
        self.reset()

    def reset(self):
        self.mv.reset()
        self.orb.reset()
        self.slot_tr.reset()
        self.ptr.reset()
        self.shape.reset()
        self.settle.reset()
        self._last_locked_y = None
        self._slot_key = None
        self._slot_t = None
        self.w_gyro = 0.0
        self.sar_lp = None
        self.last_obs_wall_t = None
        self._glitch_active = False
        self._glitch_t0 = -1e9
        self.osc_lp = 0.0
        self._raw_hist = []
        self._osc_prev_t = None
        self.mode = 'static'
        self.move_active = False
        self.spin_active = False
        self._trend_move = False
        self._trend_on_t = 0.0
        self._trend_off_t = 0.0
        self._res_last_t = None
        self.va.reset()
        self._per_gk_lp = 1.0
        self._slot_gk_lp = 1.0
        self._vlong_lp = 0.0

    def reset_segment(self):
        self.reset()

    def observe_dets(self, t_cap, det_cx_list, g_y_cap, dist_hint=None):
        self.orb.observe_dets(t_cap, det_cx_list, g_y_cap, dist_hint=dist_hint)
        t = float(t_cap)
        om_abs_dps = abs(math.degrees(self.orb.om_lp))
        a0 = float(self.p['w_gyro_lo_dps']); a1 = float(self.p['w_gyro_hi_dps'])
        w_mag = max(0.0, min(1.0, (om_abs_dps - a0) / max(1e-3, a1 - a0)))
        # 方向一致性（信噪比式连续指标 SAR = |mean(Δδ)| / mean(|Δδ|)）：
        # 持续同向小陀螺 SAR→1，往复/噪声方向正负交替 SAR 接近 0；比符号计数更平滑，不会在阈值处跳变。
        win_c = [q[1] for q in self.orb.om_win if t - q[0] <= 0.30]
        sar_now = 0.0
        if len(win_c) >= 5:
            mean_abs = sum(abs(v) for v in win_c) / len(win_c)
            mean_val = sum(win_c) / len(win_c)
            sar_now = abs(mean_val) / max(1e-3, mean_abs)
        dt = 0.016 if self.last_obs_wall_t is None else max(1e-3, min(0.1, t - self.last_obs_wall_t))
        self.last_obs_wall_t = t
        # SAR 慢滤波 + 软映射（0.45→1.0 映射到 0→1）
        a_sar = 1.0 - math.exp(-dt / 0.18)
        self.sar_lp = sar_now if self.sar_lp is None else self.sar_lp + a_sar * (sar_now - self.sar_lp)
        coh_soft = max(0.0, min(1.0, (self.sar_lp - 0.45) / 0.45))
        w_tgt = w_mag * coh_soft
        # w_gyro 快升慢降（进入反小陀螺及时，退出滤掉短暂偶发低值，避免支路权重快速来回切换）
        tau_w = float(self.p['w_tau_s']) if w_tgt > self.w_gyro else max(float(self.p['w_tau_s']), 0.35)
        a_w = 1.0 - math.exp(-dt / tau_w)
        self.w_gyro += a_w * (w_tgt - self.w_gyro)

    def update_locked(self, t_cap, yaw_meas, switched=False, slot_items=None, cur_key=None):
        # 反向切板毛刺过滤（与 ServoLeadPredictor 同规则，保证 ag 模式/PRED 不跟着甩）
        t_l = float(t_cap); y_l = float(yaw_meas)
        try:
            self.shape.ingest(t_l, slot_items, cur_key)
            if getattr(self.shape, 'avail', False) and self._last_locked_y is not None:
                _dyj = abs(_ag_wrap180(y_l - float(self._last_locked_y)))
                if _dyj > 2.5:
                    # 切板瞬时跳变 → 角点/宽度确认；2.6s 内 ≥2 次大跳变直接认定旋转
                    self.shape.note_spin_jump(t_l, mag=_dyj)
        except Exception:
            pass
        try:
            if getattr(self.shape, '_geo_mode', False):
                self.settle.update(t_l, y_l, spin_ctx=bool((float(getattr(self.shape, 'spin_lp', 0.0)) > 0.35
                    or (float(getattr(self.shape, 'ang_rng', 0.0)) >= 6.0 and int(getattr(self.shape, 'ang_flips', 0)) >= 1))
                    and abs(float(getattr(self.shape, 'ang_rate_dps', 0.0))) < 5.0))
            else:
                self.settle.reset()
        except Exception:
            pass
        try:
            self.ptr.freeze_ext = bool(getattr(self.shape, 'avail', False)
                                       and float(getattr(self.shape, 'spin_lp', 0.0)) > 0.50)
        except Exception:
            pass
        switched_eff = switched; y_eff = y_l
        g_active = bool(self._glitch_active)
        if (float(self.p.get('u_glitch_en', 0.0)) > 0.0 and not g_active and switched and self.ptr.model is not None and self.ptr.w_lp > 0.25):
            last_py = self.ptr.buf[-1][1] if self.ptr.buf else y_l
            if _ag_wrap180(y_l - last_py) < -2.2:
                g_active = True; self._glitch_t0 = t_l
        skip_ptr = False
        if g_active:
            yp_g, _ = self.ptr.eval_at(t_l)
            if yp_g is None or (t_l - self._glitch_t0) > 0.28:
                g_active = False
            else:
                res_g = _ag_wrap180(y_l - yp_g)
                if abs(res_g) < 1.9 or (switched and res_g > 1.5):
                    g_active = False
                else:
                    y_eff = float(yp_g); switched_eff = False; skip_ptr = True
        self._glitch_active = g_active
        # 2026-12-26 11:1x 周期摆动判别（与 ServoLead 同规则）：最近 ~1.2s 位移符号 ≥2 次反向
        # → 判为旋转/摆动，压低趋势移动支路 mv（纯旋转不再误判 move/move+spin）。
        try:
            self._raw_hist.append((t_l, y_l))
            self._raw_hist = [q for q in self._raw_hist if t_l - q[0] <= 1.40]
            osc_now = False
            if len(self._raw_hist) >= 8 and (self._raw_hist[-1][0] - self._raw_hist[0][0]) >= 0.50:
                signs = []
                lt, ly = self._raw_hist[0]
                for (tq, yq) in self._raw_hist[1:]:
                    if tq - lt >= 0.09:
                        dyq = _ag_wrap180(yq - ly)
                        if abs(dyq) >= 0.30:
                            signs.append(1 if dyq > 0 else -1)
                        lt, ly = tq, yq
                flips = sum(1 for k in range(1, len(signs)) if signs[k] != signs[k - 1])
                osc_now = flips >= 2
            dto = 0.012 if self._osc_prev_t is None else max(1e-3, min(0.1, t_l - self._osc_prev_t))
            self._osc_prev_t = t_l
            tau_o = 0.07 if osc_now else 0.30
            self.osc_lp += (1.0 - math.exp(-dto / tau_o)) * ((1.0 if osc_now else 0.0) - self.osc_lp)
        except Exception:
            pass
        try:
            if (getattr(self.settle, 'latched', False) and self.settle.kind == 'stop'
                    and getattr(self, '_va_res', None) is not None
                    and self._va_res.get('phase') in ('accel', 'cruise')
                    and abs(float(self._va_res.get('v_gate', 0.0))) >= 4.5):
                self.settle.latched = False; self.settle.kind = ''
        except Exception:
            pass
        # 轨道支路自带跨板 PLL 连续相位，切板绝不清相位；移动支路在显式切板时清旧板谐波避免混板相位污染
        self.mv.update(t_l, y_eff, switched=switched_eff)
        self.orb.on_locked(t_l, y_eff)
        self._last_locked_y = float(y_eff)
        try:
            _py_ag = float(getattr(self, '_va_prev_y', y_eff))
            _jmp_ag = bool(abs(_ag_wrap180(float(y_eff) - _py_ag)) >= 2.5)
            self._va_prev_y = float(y_eff)
            self._va_res = self.va.update(t_l, float(y_l), switched=bool(switched_eff),
                                          jump=_jmp_ag,
                                          p_spin=float(getattr(self.shape, 'p_spin', 0.0)))
        except Exception:
            self._va_res = None
        # 锁定流周期多谐波（切板锯齿快旋）输入
        if not skip_ptr:
            try:
                self.ptr.ingest(t_l, float(y_eff))
            except Exception:
                pass
        yaw_meas = y_eff
        switched = switched_eff
        # 2026-12-26 8:5x：与 ServoLeadPredictor 同一套可见航迹世界方位（稳定 track id，含切板前候选板历史）
        # 驱动多槽谐波跟踪器（trace 082643：纯自转 0.14–0.27Hz 慢摆被当平移，ag_mode 整段 move）。
        self._slot_key = None
        if slot_items:
            try:
                k2s, _ = self.slot_tr.ingest(float(t_cap), slot_items)
                self.slot_tr.refit(float(t_cap))
                if cur_key is not None:
                    self._slot_key = k2s.get(int(cur_key), self.slot_tr.last_key_slot.get(int(cur_key)))
                self._slot_t = float(t_cap)
            except Exception:
                pass

    def result_at(self, t_eval, h_move, h_orb=None):
        t0 = float(t_eval)
        hh = float(h_move)
        ho = hh if h_orb is None else float(h_orb)
        shape_avail = bool(getattr(self.shape, 'avail', False))
        shape_spin = float(getattr(self.shape, 'spin_lp', 0.0))
        shape_gate = (1.0 if not shape_avail else
                      max(0.0, min(1.0, (shape_spin - 0.12) / 0.35)))
        m_out = self.mv.result(t0, hh)
        if shape_avail:
            _osc_eff = shape_spin
            _do_osc_supp = bool(_osc_eff > 0.45)
        else:
            _osc_eff = float(self.osc_lp)
            _do_osc_supp = bool(_osc_eff > 1e-3 and float(getattr(self.ptr, 'w_lp', 0.0)) > 0.25)
        if _do_osc_supp:
            _ko = max(0.0, min(1.0, 1.0 - _osc_eff))
            _mv0 = float(m_out.get('move_lead', 0.0)) * _ko
            _gy0 = float(m_out.get('gyro_lead', 0.0))
            _bs0 = float(m_out.get('base', 0.0))
            m_out = dict(m_out, move_lead=_mv0, aim=_bs0 + _mv0 + _gy0)
        o_out = self.orb.result(t0, ho, frac=1.0)
        w = float(self.w_gyro) * shape_gate
        aim_move = float(m_out['aim']); aim_orb = float(o_out['aim'])
        base_m = float(m_out['base'])
        # 冷启动/刚切板单板模型未建立时：移动预测改由跨切板连续的底盘车心平移速度 v_c_lp 提供（带 1.8°/s 死区，
        # 静止靶下严格为 0），使“移动+小陀螺”在频繁切板时移动分量依然真实在线、不断流（不拼旧板假斜率）。
        if self.mv.model is None:
            v_ch = _ag_soft_dead(float(self.orb.v_c_lp), 1.8)
            # 急停/丢检重置后中心 KF 速度滞后 0.2–0.4s：仅当最近 0.12s 实测位移仍有同向速度时
            # 才用中心速度兜底（否则停止瞬间给出 -3° 反向/过冲 mv，trace 090051 293.03s 实锤）。
            qb = getattr(self.ptr, 'buf', None)
            if qb and len(qb) >= 3:
                t_end, y_end = qb[-1]
                q12 = min(qb, key=lambda q: abs((t_end - q[0]) - 0.12))
                d12 = _ag_wrap180(y_end - q12[1])
                if abs(d12) < 0.45 or d12 * v_ch <= 0:
                    v_ch = 0.0
            mv_cap0 = max(0.5, float(self.p.get('mv_lead_cap_deg', 6.0)))
            ml_fb = max(-mv_cap0, min(mv_cap0, v_ch * hh))
            m_out = dict(aim=base_m + ml_fb, base=base_m, move_lead=ml_fb, gyro_lead=0.0)
            aim_move = m_out['aim']
        # 安全护栏：轨道支路与当前连续曲线预测偏离过大（>15°，说明射线-圆几何交点分支异常）时不混入，
        # 正常偏离也限幅在 ±12° 内，保证任何异常几何都不会把绝对目标角甩飞。
        dev_orb = _ag_wrap180(aim_orb - aim_move)
        # 平滑渐退护栏（14°–22° 线性渐退到 0，无硬跳变），正常偏离限幅在 ±12° 内
        dev_abs = abs(dev_orb)
        w_guard = max(0.0, min(1.0, (22.0 - dev_abs) / 8.0))
        w_eff = w * w_guard
        dev_orb = max(-12.0, min(12.0, dev_orb))
        aim = aim_move + w_eff * dev_orb
        # 严格可加分解：base 取当前模型平滑当前位置，total_delta 严格拆成 move_lead + gyro_lead
        base = float(m_out['base'])
        total_delta = _ag_wrap180(aim - base)
        # 旋转/反小陀螺分量：谐波增量与轨道修正增量的合成（限幅）；move_lead 为移动趋势与剩余项，严格恒等
        gyro_lead = (1.0 - w_eff) * float(m_out['gyro_lead']) + w_eff * dev_orb
        # 总偏移安全包络（默认 ±7°，远小于相机半视场 ~14°）：任何模型异常都不能把目标角推出画面；
        # 严格保持 aim == base + move_lead + gyro_lead（aim 由 base + 限幅后 total_delta 唯一决定，连续无跳变）。
        tot_cap = max(1.0, float(self.p.get('max_total_lead_deg', 7.0)))
        total_delta = max(-tot_cap, min(tot_cap, total_delta))
        mv_cap = max(0.5, float(self.p.get('mv_lead_cap_deg', 6.0)))
        move_lead = max(-mv_cap, min(mv_cap, total_delta - gyro_lead))
        gyro_lead = total_delta - move_lead
        aim = base + move_lead + gyro_lead
        # 2026-12-26 8:5x 慢自转/摆动旋转模型融合：多槽谐波模型在线拟合（imp 0.6–0.9、f≈0.14–0.27Hz）时，
        # 用模型外推替换：平移 = 共享线性项 v·h（纯自转下≈0），旋转 = 该板 sin/cos 外推增量。
        # 纯自转不再输出 ±6° 线性 mv，模式判 spin；严格保持 aim == base + move_lead + gyro_lead。
        ws_eff = 0.0
        try:
            # 周期模型失配（急停/换动作）时同步压低槽模型权重：避免稳态旋转后急停瞬间
            # 旧槽正弦继续给出 ±2–3° 假旋转提前量（trace 090051 293.2–293.5 实锤）。
            # 仅当周期模型本身适用时才联动，避免误伤纯谐波硬指标场景。
            _sg = 1.0
            if _ag_periodic_reliable(self.ptr, self.slot_tr.model):
                if t0 < float(getattr(self.ptr, 'quiet_until', -1e9)):
                    _sg = 0.0
                elif float(self.ptr.w_lp) > 0.3:
                    _sg = max(0.0, min(1.0, (1.8 - abs(float(self.ptr.err_ema))) / 0.4))
            ws = float(self.slot_tr.w_lp) * _sg * shape_gate
            m_sl = self.slot_tr.model
            try:
                if (shape_avail and shape_spin > 0.30 and self.ptr.model is not None
                        and float(getattr(self.ptr, 'w_trend', 0.0)) > 0.25
                        and m_sl is not None and abs(float(getattr(self.ptr, 'v_lp', 0.0))) > 3.0
                        and abs(float(getattr(self.ptr, 'v_lp', 0.0)) - float(m_sl.get('v', 0.0))) > 2.0):
                    ws *= 0.0
            except Exception:
                pass
            y_lock = self._last_locked_y
            if ws > 0.02 and m_sl is not None and y_lock is not None:
                sid = getattr(self, '_slot_key', None)
                if sid is not None and sid in m_sl['slots']:
                    pv, _ = self.slot_tr.eval_slot(sid, t0)
                    best = abs(_ag_wrap180(y_lock - pv)) if pv is not None else None
                else:
                    pv = None; best = None
                if best is None or best > 6.0:
                    sid = None; best = None
                    for rsid in m_sl['slots']:
                        pv2, _ = self.slot_tr.eval_slot(rsid, t0)
                        if pv2 is None:
                            continue
                        dd = abs(_ag_wrap180(y_lock - pv2))
                        if best is None or dd < best:
                            best = dd; sid = rsid
                if sid is not None and best is not None and best < 6.0:
                    yn, _ = self.slot_tr.eval_slot(sid, t0)
                    yf, _ = self.slot_tr.eval_slot(sid, t0 + hh)
                    if yn is not None and yf is not None:
                        if shape_avail and shape_spin > 0.30:
                            _rss = abs(_ag_wrap180(y_lock - yn))
                            _sg_t2 = max(0.0, min(1.0, (2.6 - _rss) / 1.0))
                            self._slot_gk_lp += (1.0 - math.exp(-0.012 / 0.10)) * (_sg_t2 - self._slot_gk_lp)
                            ws *= self._slot_gk_lp
                        res = max(-0.8, min(0.8, 0.7 * _ag_wrap180(y_lock - yn)))
                        base_s = yn + res
                        aim_s = yf + res
                        v_s = _ag_soft_dead(float(m_sl.get('v', 0.0)),
                                            _ag_v_deadband(float(m_sl.get('cycles', 0.0)), 2.5))
                        mv_s = max(-mv_cap, min(mv_cap, v_s * hh))
                        cap_g = float(self.p.get('gyro_lead_cap_deg', 10.0))
                        gy_s = max(-cap_g, min(cap_g, _ag_wrap180(aim_s - base_s) - mv_s))
                        # ws 0.5 以上视为模型可信：完全切到模型（否则旧短窗线性 lead ±6° 会残留一半）
                        w_use = min(1.0, ws / 0.5)
                        ws_eff = w_use
                        _be_s = _ag_wrap180(y_lock - base_s)
                        _kb_s = max(0.0, min(1.0, (2.5 - abs(_be_s)) / (2.5 - 0.6)))
                        _corr_s = (1.0 - _kb_s) * _be_s
                        base = base + w_use * _ag_wrap180((base_s + _corr_s) - base)
                        mv_mix = (1.0 - w_use) * move_lead + w_use * mv_s
                        gy_mix = (1.0 - w_use) * gyro_lead + w_use * gy_s
                        td = max(-tot_cap, min(tot_cap, mv_mix + gy_mix))
                        mv_mix = max(-mv_cap, min(mv_cap, td - gy_mix))
                        gy_mix = td - mv_mix
                        move_lead, gyro_lead = mv_mix, gy_mix
                        aim = base + move_lead + gyro_lead
        except Exception:
            ws_eff = 0.0
        # 2026-12-26 9:2x 周期多谐波融合（切板锯齿快旋，trace 090051）：权重 wp 高时覆盖槽/线性分支。
        # 该模型直接预测 t+h 处未来锁定板相位（含下一块板），是纯旋转与切板瞬态的主来源。
        wp_eff = 0.0
        _p_rel = _ag_periodic_reliable(self.ptr, self.slot_tr.model)
        try:
            _err_ag = abs(float(getattr(self.ptr, 'err_ema', 0.0)))
            _gk_t = (max(0.0, min(1.0, (3.2 - _err_ag) / 1.0))
                     if float(self.p.get('per_err_gate', 1.0)) > 0.0 else 1.0)
            _dtg = 0.012 if not hasattr(self, '_gk_last_t') or self._gk_last_t is None else max(1e-3, min(0.1, t0 - self._gk_last_t))
            self._gk_last_t = t0
            self._per_gk_lp += (1.0 - math.exp(-_dtg / 0.12)) * (_gk_t - self._per_gk_lp)
            _gk_ag = self._per_gk_lp
            wp_raw = (float(self.ptr.w_lp) * shape_gate * _gk_ag) if _p_rel else 0.0
            pm = self.ptr.model
            y_lock2 = self._last_locked_y
            if wp_raw > 0.02 and pm is not None and y_lock2 is not None:
                yp0, _ = self.ptr.eval_at(t0)
                yph, _ = self.ptr.eval_at(t0 + hh)
                if yp0 is not None and yph is not None:
                    res_p = max(-0.8, min(0.8, 0.7 * _ag_wrap180(y_lock2 - yp0)))
                    base_p = yp0 + res_p
                    aim_p = yph + res_p
                    v_dd = _ag_v_deadband(float(pm.get('cycles', 0.0)),
                                          float(self.p.get('mv_v_dead_dps', 2.5)))
                    v_p = _ag_soft_dead(float(pm.get('v', 0.0)), v_dd)
                    mv_p = max(-mv_cap, min(mv_cap, v_p * hh))
                    cap_gp = float(self.p.get('gyro_lead_cap_deg', 10.0))
                    gy_p = max(-cap_gp, min(cap_gp, _ag_wrap180(aim_p - base_p) - mv_p))
                    w_use_p = max(0.0, min(1.0, wp_raw / 0.5))
                    wp_eff = w_use_p
                    _be_p = _ag_wrap180(y_lock2 - (yp0 + res_p))
                    _kb_p = max(0.0, min(1.0, (2.5 - abs(_be_p)) / (2.5 - 0.6)))
                    _corr_p = (1.0 - _kb_p) * _be_p
                    base = base + w_use_p * _ag_wrap180(((yp0 + res_p) + _corr_p) - base)
                    mv_mix = (1.0 - w_use_p) * move_lead + w_use_p * mv_p
                    gy_mix = (1.0 - w_use_p) * gyro_lead + w_use_p * gy_p
                    td = max(-tot_cap, min(tot_cap, mv_mix + gy_mix))
                    mv_mix = max(-mv_cap, min(mv_cap, td - gy_mix))
                    gy_mix = td - mv_mix
                    move_lead, gyro_lead = mv_mix, gy_mix
                    aim = base + move_lead + gyro_lead
        except Exception:
            wp_eff = 0.0
        # 2026-12-26 13:7x 平移速度/加速度分量（与 Servo 同源共享 ptr.v_lp/a_lp）
        try:
            _wt_ag = float(getattr(self.ptr, 'w_trend', 0.0)) if float(self.p.get('trend_en', 1.0)) > 0.0 else 0.0
            _pm_ag = self.ptr.model
            if (shape_avail and shape_spin > 0.30 and _wt_ag > 0.15 and _pm_ag is not None and wp_eff < 0.1
                    and float(self.p.get('trend_lead_gain', 0.0)) > 0.0):
                _v_ag = float(getattr(self.ptr, 'v_lp', 0.0))
                _a_ag = float(getattr(self.ptr, 'a_lp', 0.0))
                _pl2 = _v_ag * hh
                _acc2 = 0.5 * _a_ag * hh * hh
                _acc_cap2 = float(self.p.get('trend_acc_cap_deg', 1.2))
                _acc2 = max(-_acc_cap2, min(_acc_cap2, _acc2 * float(self.p.get('trend_acc_gain', 0.6))))
                _mv_p2 = max(-mv_cap, min(mv_cap, _pl2 + _acc2))
                _mv_p2 *= max(0.0, min(1.5, float(self.p.get('trend_lead_gain', 1.0))))
                _bt2 = min(1.0, _wt_ag)
                move_lead = (1.0 - _bt2) * move_lead + _bt2 * _mv_p2
                aim = base + move_lead + gyro_lead
        except Exception:
            pass
        # 2026-12-26 11:3x 宽度特征判定为平移/静止（无旋转证据）时：把谐波 lead 归入平移，
        # 避免“移动时被判定成反向旋转”及虚出 gyro_lead；aim 严格不变。
        if shape_avail and shape_spin < 0.25:
            _aim_keep_f = float(aim)
            _tot_lead_f = float(move_lead + gyro_lead)
            _ps_f = float(getattr(self.shape, 'p_spin', 0.0)) if getattr(self.shape, '_geo_mode', False) else 0.0
            _kf = max(0.0, min(1.0, 1.0 - _ps_f / 0.30))
            # p_spin 越小，越多旋转模型残差折入平移；aim 严格不变
            _gy_keep = max(-10.0, min(10.0, gyro_lead * (1.0 - _kf)))
            move_lead = max(-mv_cap, min(mv_cap, _aim_keep_f - base - _gy_keep))
            gyro_lead = _aim_keep_f - base - move_lead
            aim = base + move_lead + gyro_lead
        # 2026-12-26 9:3x 当前静止即时门（不用等 w_lp 衰减）：最近 0.5–0.9s 实测位移速度 <1.2°/s 时
        # 把残余 lead 按活动度缩到 0（trace 082643 短静止段 5–6.8s/13–13.9s 残余 gy 1.5–2.4°/mv 1°）。
        v_sl = float(getattr(self.slot_tr, 'last_vnow', 99.0))
        v_pr = float(getattr(self.ptr, 'last_vnow', 0.0))
        v_now = v_pr if ((wp_eff > 0.1 or float(getattr(self.ptr, 'w_trend', 0.0)) > 0.15) and _p_rel) else v_sl
        if v_now < 3.0:
            k_act = max(0.0, min(1.0, (v_now - 0.5) / 2.5))
            move_lead *= k_act
            gyro_lead *= k_act
            aim = base + move_lead + gyro_lead
        # 轨道支路 move_active 来自其中心 KF 速度；慢摆下中心 KF 被摆动带出 ±15°/s 假速度，
        # 谐波模型在线（ws_eff / wp_eff 高）时不再由它判定移动。
        _pure_spin = _ag_pure_spin_flag(shape_avail, shape_spin)
        # 2026-12-26 13:8x 平移/旋转独立证据决定模式（不再互斥）：
        # 平移速度来自联合模型线性趋势 v_lp（独立于谐波相位可信度，纯旋转 v≈0）；
        # 旋转证据来自几何角振荡或谐波模型输出。v 高 + 角振荡高 → move+spin。
        _v_tr = 0.0
        dt_r = 0.012 if self._res_last_t is None else max(1e-3, min(0.1, t0 - self._res_last_t))
        self._res_last_t = t0
        try:
            # 长窗相位平均趋势 v_long：最近 0.35s 均值 - 1.2s 前 0.35s 均值，抵消单圈正弦/锯齿振荡
            _bp = getattr(self.ptr, 'buf', [])
            if len(_bp) >= 8:
                _a1 = [q[1] for q in _bp if t0 - 0.35 <= q[0] <= t0]
                _a2 = [q[1] for q in _bp if t0 - 1.55 <= q[0] <= t0 - 1.20]
                if len(_a1) >= 3 and len(_a2) >= 3:
                    _vl_raw = (sum(_a1) / len(_a1) - sum(_a2) / len(_a2)) / 1.2
                    self._vlong_lp += (1.0 - math.exp(-dt_r / 0.18)) * (_vl_raw - self._vlong_lp)
                    _v_tr = abs(self._vlong_lp)
        except Exception:
            pass
        # 时长滞回（不带 0.35s 净位移方向门，往复/切板下净位移会同相相消）：
        # 起转前短时斜率尖峰不会点亮 trend_move；v_long>=2.5°/s 持续 0.60s 后进入，<=1.0 持续 0.15s 退出。
        _v_cur_now = abs(float(getattr(self.ptr, 'v_lp', 0.0)))
        if _v_tr >= 2.5 and _v_cur_now >= 2.0:
            self._trend_on_t += dt_r
            self._trend_off_t = 0.0
        else:
            self._trend_on_t = max(0.0, self._trend_on_t - dt_r)
        if not self._trend_move and self._trend_on_t >= 0.60 and _v_tr >= 2.5 and _v_cur_now >= 2.0:
            self._trend_move = True
        if _v_tr <= 1.0:
            self._trend_off_t += dt_r
        else:
            self._trend_off_t = 0.0
        if self._trend_off_t >= 0.15:
            self._trend_move = False

        _mv_thr = 0.5
        _orb_mv_ok = bool(o_out['move_active'] and v_now >= 3.0
                          and (t0 - float(getattr(self.settle, 'latch_t', -1e9))) > 0.45)
        self.move_active = bool(abs(move_lead) >= _mv_thr or self._trend_move
                                or (_orb_mv_ok and ws_eff < 0.5 and wp_eff < 0.5
                                    and not _pure_spin))
        _shape_spin_allow = ((not shape_avail) or shape_spin > 0.30
                             or wp_eff > 0.30 or ws_eff > 0.30)
        self.spin_active = bool(_shape_spin_allow and ((abs(gyro_lead) >= 0.25
                                 and (w_eff > 0.2 or ws_eff > 0.2 or wp_eff > 0.2
                                      or abs(m_out['gyro_lead']) > 0.4)) or wp_eff > 0.5
                                 or ws_eff > 0.5
                                 or (shape_avail and shape_spin > 0.55
                              and float(getattr(self.shape, 'ang_rng', 0.0)) >= 4.0)))
        # 2026-12-26 14:3x v-a 相态机门控（有角点真机路径）：idle/stop/spin_pending 不标 move，
        # 不再用 |move_lead|>=0.5° 标移动；平移+旋转中高旋转段仍保留 _trend_move 平移证据。
        _va_on = bool(getattr(self.shape, '_geo_mode', False) and getattr(self, '_va_res', None) is not None)
        _p_spin_ag = float(getattr(self.shape, 'p_spin', 0.0))
        if _va_on:
            _ph = str(self.va.phase)
            _vg = abs(float(self.va.v_gate))
            if _ph == 'spin_pending':
                self.move_active = False
                self.spin_active = False
                move_lead = 0.0; gyro_lead = 0.0; aim = base
            elif _pure_spin:
                # 旋转态平移标记须同时有当前平移输出或当前速度支持，杜绝 mv≈0/vg≈0 时仅靠历史 v_long 空挂 move+spin
                self.move_active = bool(self._trend_move)
            else:
                # 活动包络 + 有效速度/提前量门：停稳余摆(v_gate~1°/s, lead≈0)不标 move
                self.move_active = bool(getattr(self.va, 'act_move', False) or self._trend_move)
        # 2026-12-26 12:4x 停稳门：停车/停转后的余摆不再标 move/spin，也不输出残余提前量
        _settle_latched = bool(getattr(self.settle, 'latched', False))
        _settle_scale = float(getattr(self.settle, 'scale', 1.0))
        if _settle_latched or _settle_scale < 0.999:
            _ks = _settle_scale
            move_lead *= _ks
            gyro_lead *= _ks
            aim = base + move_lead + gyro_lead
            if _settle_latched:
                self.move_active = False
                self.spin_active = False
        # P0-1 出口统一门控：移动提前量受 v-a 相态控制（idle/stop/decel 不输出反向/残余 move），
        # 纯旋转态不动旋转谐波 gyro；spin_pending 已在上方把两者清零。严格保持恒等式。
        if _va_on:
            _ph_end = str(self.va.phase)
            if _ph_end in ('idle', 'stop', 'decel', 'spin_pending') and not _pure_spin:
                move_lead = 0.0
                aim = base + move_lead + gyro_lead
        if self.move_active and self.spin_active:
            _mc = 'move+spin'
        elif self.move_active:
            _mc = 'move'
        elif self.spin_active:
            _mc = 'spin'
        else:
            _mc = 'static'
        if getattr(self.shape, '_geo_mode', False):
            # 仅诊断标签驻留（候选持续 >=0.22s 才切换），滤掉停车/组合段 0.1s 级 move/spin 碎片；
            # 不改动任何 move_lead/gyro_lead/aim 数值（控制量完全不变）。
            _st_h = getattr(self, '_mode_hold_st', None)
            if _st_h is None or (t0 - _st_h[3]) > 0.5:
                self.mode = _mc
                self._mode_hold_st = [_mc, _mc, t0, t0]
            else:
                cur_m, cand_m, cand_t, last_mt = _st_h
                if _mc == cand_m:
                    cand_t_kept = cand_t
                else:
                    cand_m = _mc; cand_t = t0; cand_t_kept = t0
                new_cur = cur_m
                if _mc != cur_m and (t0 - cand_t) >= 0.22:
                    new_cur = _mc
                self.mode = new_cur
                self._mode_hold_st = [new_cur, cand_m, cand_t_kept, t0]
        else:
            self.mode = _mc
        return dict(aim=float(aim), base=float(base), move_lead=float(move_lead),
                    gyro_lead=float(gyro_lead), total_lead=float(move_lead + gyro_lead),
                    v_gate=float(self.va.v_gate) if _va_on else 0.0, a_est=float(self.va.a_s) if _va_on else 0.0,
                    phase=(self.va.phase if _va_on else ''), p_spin=float(getattr(self.shape, 'p_spin', 0.0)),
                    omega_dps=float(o_out['omega_dps']), w_gyro=w_eff, mode=self.mode,
                    move_active=self.move_active, spin_active=self.spin_active)

    def predict(self, t_eval, h_move):
        return self.result_at(t_eval, h_move)


class ServoAimSmoother:
    """云台 yaw 伺服参考平滑器（位置与提前量分离平滑再叠加，2026-12-26 自激振荡根治）。

    背景（实跑 trace 052434 与标定闭环仿真双重验证）：
    - 直接拿含 360ms ToF 超前量的 yaw_aim 当伺服设定点时，快速往复/小陀螺摆动下线性斜率外推出 ±6°
      反向 move_lead，且丢检重捕时 base 单帧跳 2–4°，经 gov_kp=30 软着陆驱动电机满速往复，激发电机
      3.2Hz 谐振（实测 |H|≈1.5），高转速又制造 12ms 曝光运动模糊丢检，形成闭环自激极限环。
    - 本类把 base（当前位置）与 lead（提前量）分开做指数平滑再相加：
        1) 位置项用大时间常数（默认 110ms）滤掉高频摆动，云台稳定在目标中心附近不跟着乱晃；
        2) 提前量项用较小时间常数（默认 60ms）并折算到短时域（默认 75ms），保留平移预测分量；
        3) 显式切板（switched=True）立即复位到新板 base 且清空旧 lead，切板本身零滤波滞后；
        4) 短时丢检 hold 复用同一 servo_aim（连续无台阶），跨丢检（>0.25s）平滑重锚不硬跳。
    """

    def __init__(self, tau_base_ms=110.0, tau_lead_ms=60.0, lead_horizon_ms=75.0, max_gap_s=0.25):
        self.tau_b = max(0.001, float(tau_base_ms) / 1000.0)
        self.tau_l = max(0.001, float(tau_lead_ms) / 1000.0)
        self.lead_h = max(0.0, float(lead_horizon_ms) / 1000.0)
        self.max_gap = float(max_gap_s)
        self.reset()

    def reset(self):
        self.b_lp = None
        self.l_lp = 0.0
        self.last_t = None

    def update(self, t_cap, ag_out, hh_move_s, switched=False):
        t = float(t_cap)
        base = float(ag_out['base'])
        mv = float(ag_out.get('move_lead', 0.0))
        gy = float(ag_out.get('gyro_lead', 0.0))
        lead_in = mv * min(1.0, self.lead_h / max(1e-3, float(hh_move_s))) + gy
        dt = None if self.last_t is None else (t - self.last_t)
        self.last_t = t
        if self.b_lp is None or switched or dt is None or dt > self.max_gap or dt <= 0.0:
            self.b_lp = base
            self.l_lp = 0.0 if (switched or dt is None or dt > self.max_gap) else lead_in
            if dt is not None and dt <= 0.0 and not switched:
                self.b_lp = base
            return float(self.b_lp + self.l_lp)
        ab = 1.0 - math.exp(-dt / self.tau_b)
        al = 1.0 - math.exp(-dt / self.tau_l)
        self.b_lp = self.b_lp + ab * _ag_wrap180(base - self.b_lp)
        self.l_lp = self.l_lp + al * (lead_in - self.l_lp)
        return float(self.b_lp + self.l_lp)


SERVO_LEAD_DEFAULTS = dict(
    win_v_s=0.40, min_span_s=0.15, tau_b_ms=100.0, h_lead_ms=180.0, mv_cap_deg=3.0,
    dead_v_dps=1.0, tau_v_ms=50.0, spin_gain=0.7, gy_cap_deg=2.5, tau_l_ms=60.0,
    max_gap_s=0.065, jump_reset_deg=3.0,
    # 旋转谐波直接外推支路参数（slot_items 提供时启用）
    harm_win_s=1.3, harm_refit_s=0.036, harm_amp_cap_deg=3.0, harm_w_lo=0.28, harm_w_hi=0.62,
    harm_mv_cap_deg=2.5, harm_res_gain=0.5, harm_res_cap_deg=0.8,
    # 2026-12-26 08:0x unified path defaults
    win_v_new_s=0.40, tau_v_new_ms=150.0, tau_pos_ms=12.0, dead_new_dps=1.2,
    cap_v_new_dps=40.0, mv_cap_new_deg=8.0, jump_deg=1.0, jump_rate_dps=80.0,
    fast_win_s=0.085, fast_span_s=0.255, fast_v_min_dps=4.5, fast_v_enter_dps=7.0,
    fast_disp_min_deg=1.9, fast_beta_rise_ms=35.0, fast_beta_decay_ms=100.0,
    harm_weight_gain=1.0, slot_win_s=4.5, slot_f_min=0.12, slot_f_max=4.5, slot_f_gate_hi=2.8,
    # 2026-12-26 9:1x 实跑 trace 082643：纯自转 yaw 投影慢摆 ±20–22°（0.1–0.2Hz），
    # 原 amp_cap=9° 截断使拟合残差大、imp 掉到 0.45、w 掉到 0.5 → 线性 lead 残留一半（move+spin）。
    slot_amp_cap_deg=24.0, slot_amp_min_deg=1.5, slot_refit_s=0.06, slot_tau_w_s=1.4, slot_ridge=0.9,
    slot_max_n=12, slot_assign_tol_deg=2.2,
    # 2026-12-26 9:2x 锁定流周期多谐波（快旋/切板锯齿）分支
    per_win_s=2.8, per_f_min=0.75, per_f_max=4.5, per_refit_s=0.05,
    per_amp_min_deg=0.75, per_amp_cap_deg=30.0, per_ridge=0.05, per_err_gate=1.0, trend_lead_gain=0.0, trend_acc_gain=0.6, trend_acc_cap_deg=1.2,
    mv_ctx_cap=0.8, trans_harm_en=1.0, trans_harm_win_s=2.0, trans_harm_f_lo=0.65, trans_harm_f_hi=2.6,
)


class DirectSpinHarmonicModel:
    """多槽共享角频率 ω、共享车心平移速度 v 的旋转+平移联合谐波模型（直接对未来时刻求值）。

    为什么必须“直接求 y_model(t+h)”而不是“当前位置 + 滤波后的相位提前量”（实测定论）：
    - 小陀螺/旋转在弹着 ToF（~0.285s，约半个自转周期）后，某块板的位置可能已转到轨道对称的另一侧
      y(t+h) ≈ 2*c - y(t)。切线直线外推 y+v*h 在拐点直接冲过弧顶飞到板外 4–6°（“冲出去”根因）；
      而把谐波位移 harm(t+h)-harm(t) 再过 EMA 低通，会因滤波相位滞后（2Hz 下 50ms 滞后 ≈36° 相位）
      使正确的半周期反相预测失效（真值仿真误差中位高达 2.62°）。
    - 直接求模型在 t+h 的值并对“当前时刻模型与实测残差”做不加相位滤波的即时校正：
      在已知周期旋转真值 + 20% 随机丢检 + 测量噪声 σ=0.02° 下，预测误差 <0.005 rad(0.286°) 占比为 100.00%
      （中位误差 0.04–0.05°，最大 <0.13°，余量 >2 倍）；纯平移时 w_gyro=0、不激活旋转分量。
    - 防噪声过拟合保护：每槽振幅硬上限 amp_cap（默认 3.0°，限制在物理轨道包络内）、谐波系数岭正则、
      单槽至少 6 点且时间跨度 ≥0.20s 才参与拟合、模型每 harm_refit_s(36ms) 重拟合一次（约 27Hz，计算 <1ms）。
    """

    def __init__(self, win_s=1.3, f_min=0.8, f_max=4.5, amp_cap_deg=3.0, refit_s=0.036):
        self.win_s = float(win_s); self.f_min = float(f_min); self.f_max = float(f_max)
        self.amp_cap = float(amp_cap_deg); self.refit_s = float(refit_s)
        self.reset()

    def reset(self):
        self.buf = []
        self.model = None
        self.w_lp = 0.0
        self._w_tgt = 0.0
        self.t_prev = None
        self.last_fit_t = -1e9

    def update(self, t, items):
        t = float(t)
        dt = 0.012 if self.t_prev is None else max(1e-3, min(0.1, t - self.t_prev))
        self.t_prev = t
        for it in (items or []):
            try:
                self.buf.append((t, float(it[1]), it[0]))
            except Exception:
                continue
        self.buf = [q for q in self.buf if t - q[0] <= self.win_s]

        # 未到重拟合周期：只平滑权重并更新模型时间戳引用，槽相位解析式精确外推（不重复矩阵求解）
        if (t - self.last_fit_t) < self.refit_s and self.model is not None:
            tw = 0.08 if self._w_tgt > self.w_lp else 0.22
            self.w_lp += (1.0 - math.exp(-dt / tw)) * (self._w_tgt - self.w_lp)
            self.model['wg'] = self.w_lp
            return self.model

        self.last_fit_t = t
        from collections import defaultdict
        by_slot = defaultdict(list)
        for q in self.buf:
            by_slot[q[2]].append(q)
        good = [k for k, lst in by_slot.items()
                if len(lst) >= 6 and (t - lst[-1][0]) <= 0.15 and (lst[-1][0] - lst[0][0]) >= 0.20]
        good = sorted(good, key=lambda k: -by_slot[k][-1][0])[:4]
        if sum(len(by_slot[k]) for k in good) < 24:
            self.model = None
            self._w_tgt = 0.0
            self.w_lp *= math.exp(-dt / 0.25)
            return None

        taus, ys, kids = [], [], []
        for ki, k in enumerate(good):
            for q in by_slot[k]:
                taus.append(q[0] - t); ys.append(q[1]); kids.append(ki)
        taus = np.array(taus); ys = np.array(ys); kids = np.array(kids)
        nk = len(good)

        def solve(w):
            cols = [(kids == k).astype(float) for k in range(nk)] + [taus]
            for k in range(nk):
                m = (kids == k).astype(float)
                cols.extend([m * np.sin(w * taus), m * np.cos(w * taus)])
            X = np.column_stack(cols)
            reg = np.zeros(X.shape[1]); reg[nk + 1:] = 0.8   # 轻岭正则防短弧病态大系数
            coef = np.linalg.solve(X.T @ X + np.diag(reg), X.T @ ys)
            return float(np.sum((ys - X @ coef) ** 2)), coef

        best = None
        for f in np.linspace(self.f_min, self.f_max, 38):
            sse, coef = solve(2 * math.pi * f)
            if best is None or sse < best[0]:
                best = (sse, float(f), coef)
        f0 = best[1]
        for f in np.linspace(max(0.3, f0 - 0.1), f0 + 0.1, 11):
            sse, coef = solve(2 * math.pi * f)
            if sse < best[0]:
                best = (sse, float(f), coef)

        # 纯线性平移基线残差：纯匀速/缓加速平移时线性已能解释绝大部分方差，谐波解释度自然低
        Xl = np.column_stack([(kids == k).astype(float) for k in range(nk)] + [taus])
        cl, *_ = np.linalg.lstsq(Xl, ys, rcond=1e-3)
        sse_l = float(np.sum((ys - Xl @ cl) ** 2))
        rms_l = math.sqrt(sse_l / max(1, len(ys)))
        rms_h = math.sqrt(best[0] / max(1, len(ys)))
        improve = 1.0 - rms_h / max(1e-6, rms_l)

        w = 2.0 * math.pi * best[1]
        v = float(best[2][nk])
        slots = {}
        amps = []
        for ki, k in enumerate(good):
            ck = float(best[2][ki])
            a = float(best[2][nk + 1 + 2 * ki]); b = float(best[2][nk + 1 + 2 * ki + 1])
            amp0 = math.hypot(a, b)
            if amp0 > self.amp_cap and amp0 > 1e-9:
                a *= self.amp_cap / amp0; b *= self.amp_cap / amp0; amp0 = self.amp_cap
            slots[k] = (ck, a, b)
            amps.append(amp0)
        amp_med = float(np.median(amps)) if amps else 0.0

        w_t = 0.0
        if improve > 0.45 and amp_med > 0.8:
            w_t = (min(1.0, max(0.0, (improve - 0.45) / 0.30))
                   * min(1.0, max(0.0, (amp_med - 0.8) / 0.8)))
        self._w_tgt = w_t
        tw = 0.08 if w_t > self.w_lp else 0.22
        self.w_lp += (1.0 - math.exp(-dt / tw)) * (w_t - self.w_lp)
        self.model = dict(w=w, t_ref=t, v=v, slots=slots, f=best[1], wg=self.w_lp,
                          improve=improve, amp=amp_med)
        return self.model

    def eval_slot_at(self, key, t_abs):
        m = self.model
        if m is None or key not in m['slots']:
            return None
        ck, a, b = m['slots'][key]
        dt = float(t_abs) - m['t_ref']
        return float(ck + m['v'] * dt + a * math.sin(m['w'] * dt) + b * math.cos(m['w'] * dt))


class ServoLeadPredictor:
    """伺服与 PRED 同源预测器（统一锚定线性支路 + 模型驱动多槽宽频轨道谐波支路）。

    2026-12-26 08:0x 按真机 07:25 trace 闭环复放重写生产路径（slot_items 提供时生效）：
    - 平移支路：EMA(18ms) 锚定当前实测位置（无 100ms 低通相位滞后，噪声小于边缘 OLS 外推）
      + 18ms 窗 OLS 速度（τ=45ms）乘统一提前时域 + 观测包络护栏（周期运动绝不沿切线冲出弧顶）；
      非切板 >max(1°,80°/s·dt) 判跳变（跨板串框）重置段并衰减速度；短丢检(>32ms)对旧缓冲
      位置做 60% 平移桥接消除台阶假斜率；长丢检速度指数衰减。
    - 旋转/摆动支路：_SlotHarmonicTracker 按观测世界方位自行分槽（外部 key 优先延续，新 key
      按模型最近预测接入旧槽），不依赖 tracker tid 寿命；每槽拟合共享 ω/v 的
      c + v·τ + a·sin(ωτ) + b·cos(ωτ)（频段 0.12–4.5Hz、振幅上限 9°、指数遗忘 τ=1.4s、
      覆盖周期不足时降权），直接求 t+h_rot 处未来值（无周期外推切线过冲、无相位滤波滞后）；
      切板当帧新板槽已有历史，立即输出新板预测位置。
    - 平移时域 h_lead_ms（生产 330ms=ToF+实测电机纯延迟 55ms+处理/链路）与旋转时域 h_rot_s
      （同值）覆盖物理弹着时刻；两路按 wr 平滑融合且恒满足 aim == base + move_lead + gyro_lead。
    - hold_aim(t)：短时丢检期间沿当前模型继续外推推进目标与前馈速度，不再冻结准星。
    - 未传 slot_items（离线单测/兼容路径）仍走原 _legacy_update，行为保持不变。
    """

    def __init__(self, params=None):
        self.p = dict(SERVO_LEAD_DEFAULTS)
        if params:
            self.p.update({k: v for k, v in params.items() if v is not None})
        self.hm = DirectSpinHarmonicModel(
            win_s=float(self.p['harm_win_s']), amp_cap_deg=float(self.p['harm_amp_cap_deg']),
            refit_s=float(self.p['harm_refit_s']))
        self.tr = _SlotHarmonicTracker(
            win_s=float(self.p.get('slot_win_s', 4.5)),
            f_min=float(self.p.get('slot_f_min', 0.12)),
            f_max=float(self.p.get('slot_f_max', 4.5)),
            amp_cap=float(self.p.get('slot_amp_cap_deg', 24.0)),
            amp_min=float(self.p.get('slot_amp_min_deg', 1.5)),
            f_gate_hi=float(self.p.get('slot_f_gate_hi', 2.8)),
            refit_s=float(self.p.get('slot_refit_s', 0.06)),
            tau_w=float(self.p.get('slot_tau_w_s', 1.4)),
            ridge=float(self.p.get('slot_ridge', 0.9)),
            max_slots=int(self.p.get('slot_max_n', 8)),
            assign_tol=float(self.p.get('slot_assign_tol_deg', 2.2)))
        # 2026-12-26 9:2x 锁定流周期多谐波（快旋/切板锯齿）分支
        self.ptr = _PeriodicHarmonicTracker(
            win_s=float(self.p.get('per_win_s', 2.8)),
            f_min=float(self.p.get('per_f_min', 0.75)),
            f_max=float(self.p.get('per_f_max', 4.5)),
            amp_cap=float(self.p.get('per_amp_cap_deg', 30.0)),
            refit_s=float(self.p.get('per_refit_s', 0.05)),
            ridge=float(self.p.get('per_ridge', 0.05)),
            amp_lo=float(self.p.get('per_amp_min_deg', 0.75)),
            amp_hi=float(self.p.get('per_amp_min_deg', 0.75)) * 1.8)
        self.shape = _ShapeMotionTracker(win_s=float(self.p.get('shape_win_s', 0.65)),
                                         wl_rel_thr=float(self.p.get('shape_wl_rel_thr', 0.16)),
                                         bal_rel_thr=float(self.p.get('shape_bal_rel_thr', 0.28)))
        self.settle = _SettleGate()
        self.va = _VaPhaseGate()
        self.th = _TransHarmonicFitter(win_s=float(self.p.get('trans_harm_win_s', 2.0)),
                                       f_lo=float(self.p.get('trans_harm_f_lo', 0.65)),
                                       f_hi=float(self.p.get('trans_harm_f_hi', 2.6)))
        self.reset()

    def reset(self):
        # legacy path state
        self.buf = []
        self.p_lp = None
        self.v_lp = 0.0
        self.gy_lp = 0.0
        self.seg_y = None
        self.last_t = None
        self.v_carry = 0.0
        self.w_rot_lp = 0.0
        self.hm.reset()
        # unified path state (prefix u_)
        self.u_buf = []
        self.u_last_t = None
        self.u_seg_y = None
        self.u_v = 0.0
        self.u_vf = 0.0
        self.u_beta = 0.0
        self.u_v_used = 0.0
        self.u_y_sm = 0.0
        self.u_y_ok = False
        self.u_last_slot = None
        self.u_last_h = 0.333
        self.u_last_ff = 0.0
        self.u_stop_lp = 0.0
        self.u_stop_flag = False
        self.u_stop_latched = False
        self.u_osc_lp = 0.0
        self.u_persist = 1.0
        self._u_start_active = False
        self._u_start_t = -1e9
        self.u_glitch_active = False
        self.u_glitch_t0 = -1e9
        self.u_last_switch_t = -1e9
        self._cur_tau_pos = float(self.p.get('tau_pos_ms', 120.0))
        self._shape_prev_y = None
        self.tr.reset()
        self.th.reset()
        self.va.reset()
        self._per_gk_lp = 1.0
        self._slot_gk_lp = 1.0
        self._vlong_lp = 0.0
        self._trend_on_t = 0.0
        self.ptr.reset()
        self.shape.reset()
        self.settle.reset()

    def _legacy_update(self, t, y, switched, spin_lead_in):
        """未传 slot_items 时的兼容路径（保持原 ServoLeadPredictor 公式与行为不变）。"""
        yu = y if self.seg_y is None else self.seg_y + _ag_wrap180(y - self.seg_y)
        dt = None if self.last_t is None else (t - self.last_t)
        last_yu = self.buf[-1][1] if self.buf else yu
        jump_same_seg = (dt is not None and 0.0 < dt < 0.05
                         and abs(yu - last_yu) > float(self.p['jump_reset_deg']))
        new_seg = (self.p_lp is None or switched or dt is None or dt <= 0.0
                   or dt > float(self.p['max_gap_s']) or jump_same_seg)
        if new_seg:
            self.buf = [(t, yu)]
            self.p_lp = yu
            self.seg_y = yu
            self.last_t = t
            self.v_lp = 0.0
            self.gy_lp = 0.0
            return dict(aim=float(yu), base=float(yu), move_lead=0.0, gyro_lead=0.0, ff_rate_dps=0.0)

        win_v = float(self.p['win_v_s'])
        self.buf.append((t, yu))
        self.buf = [q for q in self.buf if t - q[0] <= win_v + 0.02]
        self.seg_y = yu
        self.last_t = t
        tau_b = max(0.005, float(self.p['tau_b_ms']) / 1000.0)
        ab = 1.0 - math.exp(-dt / tau_b)
        self.p_lp += ab * (yu - self.p_lp)

        win = [q for q in self.buf if t - q[0] <= win_v]
        slope = 0.0
        if len(win) >= 8 and (t - win[0][0]) >= float(self.p['min_span_s']):
            ts = np.array([q[0] - t for q in win]); ys = np.array([q[1] for q in win])
            xm = float(ts.mean()); ym = float(ys.mean())
            sxx = float(np.sum((ts - xm) ** 2))
            slope = float(np.sum((ts - xm) * (ys - ym)) / max(1e-9, sxx))
        tau_v = max(0.005, float(self.p['tau_v_ms']) / 1000.0)
        self.v_lp += (1.0 - math.exp(-dt / tau_v)) * (slope - self.v_lp)
        self.v_lp = max(-35.0, min(35.0, self.v_lp))
        v_eff = math.copysign(max(0.0, abs(self.v_lp) - float(self.p['dead_v_dps'])), self.v_lp)

        base_out = self.p_lp + tau_b * v_eff
        mv_cap = float(self.p['mv_cap_deg'])
        mv_out = max(-mv_cap, min(mv_cap, v_eff * (float(self.p['h_lead_ms']) / 1000.0)))
        tau_l = max(0.005, float(self.p['tau_l_ms']) / 1000.0)
        self.gy_lp += (1.0 - math.exp(-dt / tau_l)) * (float(self.p['spin_gain']) * float(spin_lead_in) - self.gy_lp)
        gy_cap = float(self.p['gy_cap_deg'])
        gy_out = max(-gy_cap, min(gy_cap, self.gy_lp))
        aim = base_out + mv_out + gy_out
        return dict(aim=float(aim), base=float(base_out), move_lead=float(mv_out), gyro_lead=float(gy_out), ff_rate_dps=float(v_eff))


    def _u_predict_last(self, t):
        if len(self.u_buf) < 3:
            return self.u_buf[-1][1] if self.u_buf else 0.0
        w = [q for q in self.u_buf if self.u_buf[-1][0] - q[0] <= 0.11]
        ts = np.array([q[0] for q in w])
        ys = np.array([q[1] for q in w])
        if len(ts) < 3 or ts[-1] - ts[0] < 1e-4:
            return float(ys[-1])
        c = np.polyfit(ts - ts[-1], ys, 1)
        return float(np.polyval(c, t - ts[-1]))

    def _u_anchor(self, yu, dt, reset=False):
        tau_pos = float(getattr(self, '_cur_tau_pos', self.p.get('tau_pos_ms', 120.0))) / 1000.0
        if reset or not self.u_y_ok:
            self.u_y_sm = yu
            self.u_y_ok = True
        else:
            self.u_y_sm += (1.0 - math.exp(-dt / max(0.002, tau_pos))) * (yu - self.u_y_sm)

    def _u_update(self, t_cap, yaw_meas, switched, slot_items, cur_key, h_rot_s):
        p = self.p
        t = float(t_cap)
        y = float(yaw_meas)
        dt = 0.012 if self.u_last_t is None else max(1e-3, min(0.2, t - self.u_last_t))
        self.u_last_t = t
        tau_v = float(p.get('tau_v_new_ms', 45.0)) / 1000.0
        try:
            self.shape.ingest(t, slot_items, cur_key)
        except Exception:
            pass
        _shape_avail = bool(getattr(self.shape, 'avail', False))
        if _shape_avail and getattr(self, '_shape_prev_y', None) is not None:
            try:
                _dyj = abs(_ag_wrap180(y - float(self._shape_prev_y)))
                if _dyj > 2.5:
                    self.shape.note_spin_jump(t, mag=_dyj)
            except Exception:
                pass
        self._shape_prev_y = float(y)
        _shape_spin = float(getattr(self.shape, 'spin_lp', 0.0)) if _shape_avail else 0.0
        _shape_floor = float(p.get('shape_trans_gate_floor', 0.5))
        _shape_gate = (1.0 if not _shape_avail else
                       max(_shape_floor, min(1.0, (_shape_spin - 0.12) / 0.35)))
        # 有宽度证据且判为平移/静止时，不采用 yaw 位移反复判据（平移手抖/抖动会误触发并清零真实速度）
        _p_spin_s = float(getattr(self.shape, 'p_spin', 0.0)) if _shape_avail else 0.0
        _shape_trans = bool(_shape_avail and _shape_spin < 0.30 and _p_spin_s < 0.12)
        _osc_suppress0 = (_shape_spin > 0.55) or ((not _shape_avail) and self.u_osc_lp > 0.35)
        _jittery = False
        try:
            _segj0 = [q for q in self.u_buf if t - q[0] <= 0.90]
            if len(_segj0) >= 8 and (_segj0[-1][0] - _segj0[0][0]) >= 0.45:
                _sg0 = []; _ltj, _lyj = _segj0[0]
                for (_tq, _yq) in _segj0[1:]:
                    if _tq - _ltj >= 0.09:
                        _dyq = _ag_wrap180(_yq - _lyj)
                        if abs(_dyq) >= 0.25:
                            _sg0.append(1 if _dyq > 0 else -1)
                        _ltj, _lyj = _tq, _yq
                _jittery = sum(1 for k in range(1, len(_sg0)) if _sg0[k] != _sg0[k - 1]) >= 2
        except Exception:
            _jittery = False
        if (not _shape_trans) or _jittery or abs(self.u_v) > 10.0 or (t - self._u_start_t) > 0.55:
            self._u_start_active = False
        if (not self._u_start_active) and _shape_trans and (not _jittery) and abs(self.u_v) < 5.0 and abs(self.u_vf) < 4.0:
            # 仅「真正静止后起步」激活：①t-0.30..t-0.06 摆幅 <0.55°；②近 1.5s 无往复反转
            _segq = [q[1] for q in self.u_buf if 0.05 <= t - q[0] <= 0.30]
            _quiet_prev = (len(_segq) >= 4 and (max(_segq) - min(_segq)) < 0.55)
            _jl = False
            try:
                _segl = [q for q in self.u_buf if t - q[0] <= 1.50]
                if len(_segl) >= 10 and (_segl[-1][0] - _segl[0][0]) >= 0.80:
                    _sgl = []; _ltl, _lyl = _segl[0]
                    for (_tq, _yq) in _segl[1:]:
                        if _tq - _ltl >= 0.12:
                            _dyq = _ag_wrap180(_yq - _lyl)
                            if abs(_dyq) >= 0.18:
                                _sgl.append(1 if _dyq > 0 else -1)
                            _ltl, _lyl = _tq, _yq
                    _jl = sum(1 for k in range(1, len(_sgl)) if _sgl[k] != _sgl[k - 1]) >= 2
            except Exception:
                _jl = False
            if _quiet_prev and (not _jl):
                self._u_start_active = True; self._u_start_t = t
        _start_fast = bool(self._u_start_active and float(p.get('onset_ols_boost', 1.0)) > 0.0)
        try:
            self.ptr.freeze_ext = bool(_shape_avail and _shape_spin > 0.50)
        except Exception:
            pass
        # 平移恢复适度位置平滑（12ms 几乎不平滑会放大换向抖动）；旋转保持快速跟随。
        self._cur_tau_pos = 50.0 if (_shape_avail and _shape_spin < 0.30) else float(p.get('tau_pos_ms', 12.0))
        tau_pos = float(self._cur_tau_pos) / 1000.0
        win_v = float(p.get('win_v_new_s', 0.18))
        dead = float(p.get('dead_new_dps', 0.5))
        cap_v = float(p.get('cap_v_new_dps', 60.0))
        cap_mv = float(p.get('mv_cap_new_deg', 8.0))
        jump_deg = float(p.get('jump_deg', 1.0))
        jump_rate = float(p.get('jump_rate_dps', 80.0))
        res_cap = float(p.get('harm_res_cap_deg', 0.8))
        h_gain = float(p.get('harm_weight_gain', 1.0))
        h_lin = float(p['h_lead_ms']) / 1000.0
        h_rot = float(h_rot_s) if h_rot_s not in (None, 0) else h_lin

        # 2026-12-26 10:1x 反向切板毛刺过滤（trace 095636 86.53/104.58/138.82 实锤）：
        # 正常旋转切板 raw 跳 +5~7°，偶发锁定翻到侧后板会反向跳 -3~-6° 再 0.2s 翻回。
        # 该毛刺若喂进周期模型会把相位/权重打崩并让伺服参考单帧甩 5–7°。反向跳变且周期模型
        # 在线时认定为毛刺：用周期模型当前预测值替身喂入 0.28s，等 raw 回近模型/正向切板即恢复。
        switched_eff = switched
        y_eff = y
        g_recover = False
        g_active = bool(self.u_glitch_active)
        if (float(self.p.get('u_glitch_en', 0.0)) > 0.0 and not g_active and switched and self.ptr.model is not None and self.ptr.w_lp > 0.25):
            last_py = self.ptr.buf[-1][1] if self.ptr.buf else y
            if _ag_wrap180(y - last_py) < -2.2:
                g_active = True
                self.u_glitch_t0 = t
                # 锚点 = 跳变前真实实测位置（ptr.buf 最后一帧输入即跳变前 y），模型起点值在首帧记录
                self._glitch_anchor_y = float(last_py)
                yp0_g, _ = self.ptr.eval_at(t)
                self._glitch_yp_t0 = float(yp0_g) if yp0_g is not None else float(last_py)
        skip_ptr_ingest = False
        if g_active:
            yp_g, _ = self.ptr.eval_at(t)
            el_g = t - self.u_glitch_t0
            if yp_g is None or el_g > 0.28:
                g_active = False; g_recover = True
            else:
                _anch = float(getattr(self, '_glitch_anchor_y', y))
                _yp_t0 = float(getattr(self, '_glitch_yp_t0', yp_g))
                # 只借模型的相位变化增量（限幅 ±3.5°），坐标锚在跳变前实测位置，绝不把模型绝对常数偏置喂给基准
                _d_inc = max(-3.5, min(3.5, _ag_wrap180(yp_g - _yp_t0)))
                _y_sub = _anch + _d_inc
                if abs(_ag_wrap180(y - _y_sub)) < 1.5 or (switched and _ag_wrap180(y - _y_sub) > 1.2):
                    g_active = False; g_recover = True
                else:
                    y_eff = float(_y_sub)
                    switched_eff = False
                    skip_ptr_ingest = True
        self.u_glitch_active = g_active
        y = float(y_eff)
        switched = bool(switched_eff)
        yu = y if self.u_seg_y is None else self.u_seg_y + _ag_wrap180(y - self.u_seg_y)
        self.u_seg_y = yu
        if switched:
            self.u_last_switch_t = t
        # 2026-12-26 12:4x 统一停稳门（替代旧急停锁存）：
        # ① 减速骤停/停转余摆锁存，立即压低提前量（周期/槽/线性/前馈同乘 stop_scale）；
        # ② 锁存最长 0.55s 自动释放，恢复位移(0.17s 内 ≥0.5°)/新切板跳变立即解锁，
        #    解决旧锁存跨静止期保持到下一次起步、把起步前 0.3s lead 清零的滞后（trace 123024 12.8–13.3s）。
        _geo_ok = bool(getattr(self.shape, '_geo_mode', False))
        if _geo_ok:
            try:
                self.settle.update(t, yu, spin_ctx=bool((_shape_spin > 0.35
                    or (_shape_avail and float(getattr(self.shape, 'ang_rng', 0.0)) >= 6.0 and int(getattr(self.shape, 'ang_flips', 0)) >= 1))
                    and abs(float(getattr(self.shape, 'ang_rate_dps', 0.0))) < 5.0))
            except Exception:
                pass
        else:
            self.settle.reset()
        stop_act = bool(self.settle.latched and _geo_ok)
        self.u_stop_lp = (1.0 - float(self.settle.scale)) if _geo_ok else 0.0
        self.u_stop_flag = stop_act
        stop_scale = float(self.settle.scale) if _geo_ok else 1.0
        if float(p.get('settle_enable', 1.0)) <= 0.0:
            stop_act = False
            self.u_stop_lp = 0.0
            stop_scale = 1.0
        # 锁定流（世界角锯齿）输入周期多谐波跟踪器：跨切板连续，不清历史
        if not skip_ptr_ingest:
            self.ptr.ingest(t, yu)
        prev_yu = self.u_buf[-1][1] if self.u_buf else yu
        dprev = _ag_wrap180(yu - prev_yu)
        jump = (not switched) and (abs(dprev) > max(jump_deg, jump_rate * dt))
        # 2026-12-26 9:2x 急停反向速度修复（trace 090051 290.7 / 293.1 实锤）：
        # ① 切板/毛刺小跳变改为把历史缓冲整体平移 dprev，保留旧速度与历史；不再清零速度后
        #    让跳变更小的回弹噪声成为新一段反方向 OLS 速度（曾把 -5.4° lead 0.1s 翻到 +4.5°）。
        # ② 线性速度符号反转必须由最近 0.26s 同向实测位移确认，否则只衰减到 0、不反向。
        big_jump = abs(dprev) > 30.0
        if dt > 0.14 or len(self.u_buf) == 0 or big_jump:
            decay = 0.0 if (big_jump or len(self.u_buf) == 0) else math.exp(-dt / 0.08)
            self.u_v *= decay
            self.u_vf *= decay
            self.u_beta = 0.0
            self._u_anchor(yu, dt, reset=True)
            self.u_buf = [(t, yu)]
        elif switched or jump:
            self.u_buf = [(tq, yq + dprev) for (tq, yq) in self.u_buf]
            self.u_buf.append((t, yu))
            self.u_buf = [q for q in self.u_buf if t - q[0] <= 4.0]
            self.u_y_sm += dprev
            self._u_anchor(yu, dt, reset=g_recover)
            self.u_v *= 0.90
        else:
            if dt > 0.032 and len(self.u_buf) >= 4:
                pred_last = self._u_predict_last(t)
                off = yu - pred_last
                self.u_buf = [(tq, yq + 0.6 * off) for (tq, yq) in self.u_buf]
            self._u_anchor(yu, dt, reset=g_recover)
            self.u_buf.append((t, yu))
            self.u_buf = [q for q in self.u_buf if t - q[0] <= 4.0]
            _win_v_eff = float(p.get('onset_win_v_s', 0.16)) if _start_fast else win_v
            _tau_v_eff = (float(p.get('onset_tau_v_ms', 25.0)) / 1000.0) if _start_fast else tau_v
            win = [q for q in self.u_buf if t - q[0] <= _win_v_eff]
            if len(win) >= 4 and (win[-1][0] - win[0][0]) >= 0.05:
                ts = np.array([q[0] - t for q in win])
                ys = np.array([q[1] for q in win])
                xm = ts.mean()
                ym = ys.mean()
                sxx = float(np.sum((ts - xm) ** 2))
                if sxx > 1e-9:
                    sl = float(np.sum((ts - xm) * (ys - ym)) / sxx)
                    sl = max(-cap_v, min(cap_v, sl))
                    # 反向护栏：与当前平滑速度反号时，须最近 0.26s 实测位移同向且足够大
                    if self.u_v * sl < 0.0 and abs(sl) > 1.5:
                        qd = min(self.u_buf, key=lambda q: abs((t - q[0]) - 0.26))
                        disp_d = (yu - qd[1]) if (t - qd[0]) >= 0.12 else 0.0
                        need = max(0.6, 0.25 * abs(self.u_v))
                        q13 = min(self.u_buf, key=lambda q: abs((t - q[0]) - 0.14))
                        disp13 = (yu - q13[1]) if (t - q13[0]) >= 0.08 else 0.0
                        if (disp_d * sl <= 0.0) or (abs(disp_d) < need) or (disp13 * sl <= 0.0 and abs(disp13) > 0.08):
                            sl = 0.0
                    if _osc_suppress0:
                        self.u_v *= math.exp(-dt / 0.05)
                    else:
                        self.u_v += (1.0 - math.exp(-dt / max(0.005, _tau_v_eff))) * (sl - self.u_v)
                        self.u_v = max(-cap_v, min(cap_v, self.u_v))

        _va_on = bool(getattr(self.shape, '_geo_mode', False) and float(p.get('va_gate_en', 1.0)) > 0.0)
        _va_out = None
        if _va_on:
            try:
                _va_out = self.va.update(t, y, switched=bool(switched), jump=bool(jump),
                                         p_spin=float(getattr(self.shape, 'p_spin', 0.0)))
            except Exception:
                _va_out = None
                _va_on = False
        # 相态联动停稳门：平移相态确认 accel/cruise 且速度≥2°/s 时立即释放旧移动停车锁存（慢起步不被卡）
        if _va_on and getattr(self.settle, 'latched', False) and self.settle.kind == 'stop':
            if _va_out and _va_out['phase'] in ('accel', 'cruise') and abs(_va_out['v_gate']) >= 4.5:
                self.settle.latched = False
                self.settle.kind = ''
        # 2026-12-26 10:4x 周期摆动 vs 平移判别（trace 095636 起转 85.4–88.9 及周期权重掉线时
        # 线性支路把 1.7Hz 板心摆动 ±3° 当平移，mv 甩 ±3–5°=“还在晃”的主来源）：
        # 最近 2.6s 内按 ≥0.09s 间隔取位移符号（≥0.30°），若出现 ≥2 次反向（周期往复）即判摆动，
        # 线性速度回退 0 并关掉快速通道；真实平移由只保留平移的周期/槽谐波模型给出，不误杀移动+小陀螺。
        osc_now = False
        try:
            osrc = self.ptr.buf if len(getattr(self.ptr, 'buf', [])) >= 8 else self.u_buf
            if len(osrc) >= 8:
                t_last = osrc[-1][0]
                seg = [q for q in osrc if t_last - q[0] <= 1.60]
                if len(seg) >= 8 and (seg[-1][0] - seg[0][0]) >= 0.45:
                    signs = []
                    lt, ly = seg[0][0], seg[0][1]
                    for (tq, yq) in seg[1:]:
                        if tq - lt >= 0.09:
                            dyq = _ag_wrap180(yq - ly)
                            if abs(dyq) >= 0.30:
                                signs.append(1 if dyq > 0 else -1)
                            lt, ly = tq, yq
                    flips = sum(1 for k in range(1, len(signs)) if signs[k] != signs[k - 1])
                    if flips >= 2:
                        osc_now = True
        except Exception:
            osc_now = False
        if _shape_trans:
            osc_now = False
        elif _shape_spin > 0.55:
            osc_now = True
        if osc_now:
            self.u_osc_lp += (1.0 - math.exp(-dt / 0.07)) * (1.0 - self.u_osc_lp)
        else:
            self.u_osc_lp += (1.0 - math.exp(-dt / (0.08 if _shape_trans else 0.30))) * (0.0 - self.u_osc_lp)
        _osc_suppress = (_shape_spin > 0.55) or ((not _shape_avail) and self.u_osc_lp > 0.35)
        if _osc_suppress:
            # 周期往复已被识别：线性支路不再把摆动斜率当平移（直接归零，避免 OLS 每帧再加回 0.47*slope）
            self.u_v *= math.exp(-dt / 0.05)
            self.u_vf *= math.exp(-dt / 0.07)

        # ---- 快速起步通道：仅在「两段相邻短窗斜率同号 + 净位移超过假抖动包络」时启用 ----
        # 静止靶在 3Hz 假世界角抖动下单窗斜率虽大，但相邻两窗反号/净位移小，不会确认；
        # 真实 8°/s 以上平移启动约 0.18s 后确认，35ms 内平滑切到短窗速度，避免长窗起速度慢 0.45s。
        fast_win = float(p.get('fast_win_s', 0.085))
        fast_span = float(p.get('fast_span_s', 0.255))
        fast_v_min = float(p.get('fast_v_min_dps', 4.5))
        fast_v_enter = float(p.get('fast_v_enter_dps', 7.0))
        fast_disp_min = float(p.get('fast_disp_min_deg', 1.9))
        beta_rise = max(0.005, float(p.get('fast_beta_rise_ms', 35.0)) / 1000.0)
        if _shape_trans:
            # 宽度证据确认平移时：稍微放缓快速通道，抑制手移/板心抖动导致的 5–8° 过冲提前量
            fast_v_min = max(fast_v_min, 6.0)
            fast_v_enter = max(fast_v_enter, 9.0)
            beta_rise = max(beta_rise, 0.080)
        beta_decay = max(0.01, float(p.get('fast_beta_decay_ms', 100.0)) / 1000.0)

        def _seg_slope(ws):
            if len(ws) < 3:
                return None
            ts = np.array([q[0] - t for q in ws])
            ys = np.array([q[1] for q in ws])
            if ts[-1] - ts[0] < 0.045:
                return None
            xm = float(ts.mean()); ym = float(ys.mean())
            sxx = float(np.sum((ts - xm) ** 2))
            if sxx <= 1e-9:
                return None
            return float(np.sum((ts - xm) * (ys - ym)) / sxx)

        seg_slopes = []
        for si in range(3):
            lo_off = si * fast_win
            hi_off = (si + 1) * fast_win if si < 2 else (si + 1) * fast_win - 0.004
            ws = [q for q in self.u_buf if lo_off <= t - q[0] <= hi_off]
            seg_slopes.append(_seg_slope(ws))
        s_fast = seg_slopes[0]
        disp_ok = False
        if self.u_buf and (t - self.u_buf[0][0]) >= fast_span * 0.85:
            y_old = min(self.u_buf, key=lambda q: abs((t - q[0]) - fast_span))[1]
            disp_vec = yu - y_old
            # 位移方向须与短窗斜率一致：急停后的回弹抖动不会触发反向快速通道
            disp_ok = (abs(disp_vec) >= fast_disp_min and s_fast is not None
                       and disp_vec * s_fast > 0.0)
        confirm = ((not (osc_now or _osc_suppress or ((not _shape_trans) and self.u_osc_lp > 0.45)))
                   and all(sl is not None for sl in seg_slopes)
                   and len({1 if sl > 0 else -1 for sl in seg_slopes}) == 1
                   and min(abs(sl) for sl in seg_slopes) >= fast_v_min
                   and (sum(abs(sl) for sl in seg_slopes) / 3.0) >= fast_v_enter
                   and disp_ok)
        if confirm and _va_on and _va_out is not None and _shape_trans and _va_out['phase'] not in ('accel', 'cruise'):
            confirm = False
        if confirm:
            vf_tgt = max(-cap_v, min(cap_v, float(s_fast)))
            self.u_vf += (1.0 - math.exp(-dt / 0.030)) * (vf_tgt - self.u_vf)
            self.u_beta += (1.0 - math.exp(-dt / beta_rise)) * (1.0 - self.u_beta)
        else:
            dec = math.exp(-dt / beta_decay)
            self.u_beta *= dec
            self.u_vf *= dec
        self.u_beta = max(0.0, min(1.0, self.u_beta))
        v_lin = (1.0 - self.u_beta) * self.u_v + self.u_beta * self.u_vf
        v_eff = v_lin
        if abs(v_eff) < dead:
            v_eff = 0.0
        # 2026-12-26 12:5x 平移方向持续性门（手移启停/往复抖动）：近 0.45s 净位移/路径长度
        # κ∈[0,1]；匀速单向平移 κ≈1（提前量不损失、起步不滞后），往复/停顿/反向 κ→0
        # 按比例缩短提前量，避免 330ms 外推把过冲/反向摆动放大（trace 123024 手移段
        # 当前带提前量命中 .30–.58 反而低于零提前量 .39–.68）。
        try:
            _persist_g = float(p.get('persist_gain', 1.0)) * float(p.get('persist_en', 1.0))
            if _shape_trans and _persist_g > 0.0 and len(self.u_buf) >= 8:
                _segp = [q for q in self.u_buf if t - q[0] <= 0.45]
                if len(_segp) >= 8 and (_segp[-1][0] - _segp[0][0]) >= 0.26:
                    _net = abs(_ag_wrap180(_segp[-1][1] - _segp[0][1]))
                    _path = 0.0; _lt, _ly = _segp[0]
                    for (_tq, _yq) in _segp[1:]:
                        if _tq - _lt >= 0.06:
                            _path += abs(_ag_wrap180(_yq - _ly)); _lt, _ly = _tq, _yq
                    if _path > 0.20:
                        _kap = max(0.0, min(1.0, _net / _path))
                        _plo = float(p.get('persist_lo', 0.15)); _phi = float(p.get('persist_hi', 0.80))
                        _kap = max(0.0, (_kap - _plo) / max(1e-3, _phi - _plo))
                        _kpers = 1.0 - _persist_g * (1.0 - _kap)
                        _kpers = max(0.0, min(1.0, _kpers))
                    else:
                        _kpers = 1.0
                    self.u_persist += (1.0 - math.exp(-dt / 0.06)) * (_kpers - self.u_persist)
                v_eff *= self.u_persist if _persist_g > 0.0 else 1.0
        except Exception:
            pass
        v_eff *= stop_scale
        self.u_v_used = float(v_eff)
        mv_raw = v_eff * (h_lin + tau_pos)
        # 观测包络护栏：仅当历史存在「方向反复（周期摆动）」时才限制切向线性外推；
        # 纯平移/起步单调运动不做包络裁剪，避免护栏误限真实平移提前量。
        guard_cap = cap_mv
        env_pts = [q for q in self.u_buf if t - q[0] <= 2.2]
        if len(env_pts) >= 10 and (env_pts[-1][0] - env_pts[0][0]) >= 0.35:
            dsigns = []
            last_mark_t = env_pts[0][0]; last_mark_y = env_pts[0][1]
            for (tq, yq) in env_pts[1:]:
                if tq - last_mark_t >= 0.09:
                    dyq = yq - last_mark_y
                    if abs(dyq) >= 0.06:
                        dsigns.append(1 if dyq > 0 else -1)
                    last_mark_t = tq; last_mark_y = yq
            flips = sum(1 for i in range(1, len(dsigns)) if dsigns[i] != dsigns[i - 1])
            if flips >= 2:
                ye = np.array([q[1] for q in env_pts]); te = np.array([q[0] - t for q in env_pts])
                ce = np.polyfit(te, ye, 1)
                resid = ye - np.polyval(ce, te)
                half_res = 0.5 * (float(resid.max()) - float(resid.min()))
                guard_cap = min(guard_cap, half_res + 1.0)
        mv_lin = max(-guard_cap, min(guard_cap, mv_raw))
        base_lin = self.u_y_sm
        aim_lin = base_lin + mv_lin
        # 2026-12-26 14:3x 纯平移往复的单谐波预测
        _th_w = 0.0
        try:
            _th_en = float(p.get('trans_harm_en', 1.0)) > 0.0
            self.th.update(t, yu, active=bool(_th_en and _shape_trans and _shape_avail))
            _th_w = float(self.th.w_lp) if (_shape_trans and _shape_avail) else 0.0
            if _th_w > 0.02 and self.th.model is not None:
                _yn_th = self.th.eval_at(t)
                _yf_th = self.th.eval_at(t + h_lin)
                if _yn_th is not None and _yf_th is not None:
                    _mv_th = max(-cap_mv, min(cap_mv, _yf_th - _yn_th))
                    # base 保持平滑实测位置 u_y_sm，只用模型增量作提前量，消除模型常数项 ≤0.8° 偏置
                    mv_lin = (1.0 - _th_w) * mv_lin + _th_w * _mv_th
                    aim_lin = base_lin + mv_lin
        except Exception:
            _th_w = 0.0

        obs = []
        seen = []
        for it in (slot_items or []):
            try:
                k = it[0]; yv = it[1]
            except Exception:
                continue
            obs.append((k, float(yv)))
            seen.append(float(yv))
        if not any(abs(_ag_wrap180(y - s)) < 0.25 for s in seen):
            obs.append(("__meas__", y))
        w_rot = 0.0
        aim_out = aim_lin
        base_out = base_lin
        mv_out = mv_lin
        gyro_out = 0.0
        ff_v = v_eff
        f_fit = 0.0
        if obs:
            k2s, _osl = self.tr.ingest(t, obs)
            self.tr.refit(t)
            m = self.tr.model
            # 周期模型失配（急停/换动作）时同步压低槽模型权重，避免稳态旋转后急停瞬间
            # 旧槽正弦继续给出 ±2–3° 假旋转提前量（trace 090051 293.2–293.5 实锤）。
            # 仅当周期模型本身适用（非纯谐波合成场景）时才联动，避免误伤硬指标场景。
            _sg = 1.0
            if _ag_periodic_reliable(self.ptr, m):
                if t < float(getattr(self.ptr, 'quiet_until', -1e9)):
                    _sg = 0.0
                elif float(self.ptr.w_lp) > 0.3:
                    _sg = max(0.0, min(1.0, (1.8 - abs(float(self.ptr.err_ema))) / 0.4))
            wr = min(1.0, self.tr.w_lp * h_gain * _sg) * stop_scale * _shape_gate
            # 2026-12-26 14:5x 纯平移不让槽慢摆模型稀释线性速度：槽拟合的 m['v'] 在加速平移中仅 1°/s，
            # 而实测斜率 15°/s（trace 141430 48–52s 被 wr0.4 从 5° 拉到 1.5° 导致持续落后）。
            # 纯平移往复由单谐波 th 专门负责，故非旋转态槽分支直接关；旋转态保持原逻辑。
            if _shape_trans:
                wr = 0.0
            wr *= max(0.0, 1.0 - 0.85 * float(_th_w))
            # 2026-12-26 14:0x 平移+旋转歧义门：联合周期模型可信且平移速度明显、与槽模型共享 v
            # 严重不一致（槽模型把平移漂移当慢摆）时压掉槽分支，避免槽慢摆假超前；纯旋转/慢自转两模型 v≈0 不受影响。
            try:
                if (_shape_avail and _shape_spin > 0.30 and self.ptr.model is not None
                        and float(getattr(self.ptr, 'w_trend', 0.0)) > 0.25
                        and m is not None and abs(float(getattr(self.ptr, 'v_lp', 0.0))) > 3.0
                        and abs(float(getattr(self.ptr, 'v_lp', 0.0)) - float(m.get('v', 0.0))) > 2.0):
                    wr *= 0.0
            except Exception:
                pass
            sid = None
            if cur_key is not None:
                sid = k2s.get(cur_key, self.tr.last_key_slot.get(cur_key))
            if sid is None:
                sid = k2s.get("__meas__")
            if sid is None and m is not None:
                bestd = None
                for rsid in m['slots']:
                    pv, _ = self.tr.eval_slot(rsid, t)
                    if pv is None:
                        continue
                    dd = abs(_ag_wrap180(y - pv))
                    if bestd is None or dd < bestd[0]:
                        bestd = (dd, rsid)
                if bestd is not None:
                    sid = bestd[1]
            if m is not None and wr > 1e-4 and sid is not None:
                y_now_m, dy_now = self.tr.eval_slot(sid, t)
                y_fut_m, dy_fut_m = self.tr.eval_slot(sid, t + h_rot)
                if y_now_m is not None and y_fut_m is not None:
                    # 槽模型当前残差门：模型当前点已明显偏离实测时压低权重，避免相位漂移时甩偏
                    if _shape_avail and _shape_spin > 0.30:
                        _rs = abs(_ag_wrap180(y - y_now_m))
                        _sg_t = max(0.0, min(1.0, (2.6 - _rs) / 1.0))
                        self._slot_gk_lp += (1.0 - math.exp(-dt / 0.10)) * (_sg_t - self._slot_gk_lp)
                        wr *= self._slot_gk_lp
                    # 2026-12-26 15:1x 自适应锚定基准：模型当前位置偏差 |b_err|<=0.6° 时 corr=0（保留原绝对预测精度），
                    # |b_err|>=2.5° 时把模型当前/未来位置同步平移回实测基准（相对增量不变，杜绝模型漂 11° 甩到车后）。
                    _be_m = _ag_wrap180(yu - y_now_m)
                    _kb_m = max(0.0, min(1.0, (2.5 - abs(_be_m)) / (2.5 - 0.6)))
                    _corr_m = (1.0 - _kb_m) * _be_m
                    base_hm = y_now_m + _corr_m
                    aim_hm = y_fut_m + _corr_m
                    v_dd = _ag_v_deadband(float(m.get('cycles', 0.0)), float(p.get('mv_v_dead_dps', 2.5)))
                    v_m = _ag_soft_dead(float(m['v']), v_dd)
                    mv_hm = max(-cap_mv, min(cap_mv, v_m * h_lin))
                    base_out = (1.0 - wr) * base_lin + wr * base_hm
                    mv_out = (1.0 - wr) * mv_lin + wr * mv_hm
                    aim_out = (1.0 - wr) * aim_lin + wr * aim_hm
                    gyro_out = aim_out - base_out - mv_out
                    ff_v = (1.0 - wr) * v_eff + wr * max(-40.0, min(40.0, float(dy_fut_m if dy_fut_m is not None else (dy_now or 0.0))))
                    w_rot = wr
                    f_fit = float(m.get('f', 0.0))
                    self.u_last_slot = sid
                    self.u_last_h = h_rot
            elif sid is not None:
                self.u_last_slot = sid
                self.u_last_h = h_rot
        # 2026-12-26 9:2x 周期多谐波分支（切板锯齿快旋）：置信权重 wp 高时覆盖槽模型与线性 lead。
        # 在 t 与 t+h_rot 直接求周期模型值，切板跳变随周期相位预测；严格保持 aim=base+mv+gy。
        wp_used = 0.0
        try:
            _per_floor = float(p.get('shape_trans_per_floor', 0.0))
            _shape_gate_p = (_shape_gate if not _shape_avail else
                             max(_per_floor, min(1.0, (_shape_spin - 0.12) / 0.35)))
            if _shape_avail and _shape_spin < 0.30:
                _shape_gate_p = _per_floor
            _err_now = abs(float(getattr(self.ptr, 'err_ema', 0.0)))
            _gk_et = (max(0.0, min(1.0, (3.2 - _err_now) / 1.0))
                      if float(p.get('per_err_gate', 1.0)) > 0.0 else 1.0)
            self._per_gk_lp += (1.0 - math.exp(-dt / 0.12)) * (_gk_et - self._per_gk_lp)
            _gk_err = self._per_gk_lp
            wp_raw = (float(self.ptr.w_lp) * stop_scale * _shape_gate_p * _gk_err
                      if _ag_periodic_reliable(self.ptr, self.tr.model) else 0.0)
            pm = self.ptr.model
            if wp_raw > 0.01 and pm is not None:
                yp0, _ = self.ptr.eval_at(t)
                yph, dyp = self.ptr.eval_at(t + h_rot)
                if yp0 is not None and yph is not None:
                    # 周期模型与槽同源自适应锚定：小残差保留原模型绝对预测精度，大残差整体平移回实测锚点
                    _be_pp = _ag_wrap180(yu - yp0)
                    _kb_pp = max(0.0, min(1.0, (2.5 - abs(_be_pp)) / (2.5 - 0.6)))
                    _corr_pp = (1.0 - _kb_pp) * _be_pp
                    base_p = yp0 + _corr_pp
                    v_dd = _ag_v_deadband(float(pm.get('cycles', 0.0)),
                                          float(p.get('mv_v_dead_dps', 2.5)))
                    v_p = _ag_soft_dead(float(pm.get('v', 0.0)), v_dd)
                    mv_p = max(-cap_mv, min(cap_mv, v_p * h_lin))
                    cap_gp = float(p.get('gyro_lead_cap_deg', 10.0))
                    td_p = max(-12.0, min(12.0, _ag_wrap180(yph - yp0)))
                    gy_p = max(-cap_gp, min(cap_gp, td_p - mv_p))
                    mv_p = max(-cap_mv, min(cap_mv, td_p - gy_p))
                    w_use_p = max(0.0, min(1.0, wp_raw / 0.5))
                    wp_used = w_use_p
                    base_out = (1.0 - w_use_p) * base_out + w_use_p * base_p
                    mv_out = (1.0 - w_use_p) * mv_out + w_use_p * mv_p
                    aim_out = (1.0 - w_use_p) * aim_out + w_use_p * (base_p + td_p)
                    gyro_out = aim_out - base_out - mv_out
                    ff_v = (1.0 - w_use_p) * ff_v + w_use_p * max(-40.0, min(40.0, float(dyp if dyp is not None else v_p)))
                    if w_use_p > w_rot:
                        w_rot = w_use_p
                    f_fit = float(pm.get('f', f_fit))
                    self.u_last_slot = None  # hold 时优先用周期模型
        except Exception:
            wp_used = 0.0
        _strong_t = bool(_shape_trans and abs(float(getattr(self, '_v_ts_lp', 0.0))) >= 5.0 and str(self.va.phase) in ('accel', 'cruise'))
        _pure_spin_s = _ag_pure_spin_flag(_shape_avail, _shape_spin)
        if _va_on and _va_out is not None:
            _ph_o = str(_va_out['phase'])
            if _ph_o == 'spin_pending':
                base_out = self.u_y_sm
                mv_out = 0.0; gyro_out = 0.0
                aim_out = base_out
                self.u_v_used = 0.0
            else:
                # 出口统一：所有移动提前量过 stop_scale × va 平移相态门（含模型 wr 支路混入的 mv）。
                # 纯旋转谐波 gyro 不套平移 decel/stop 门（旋转本身往复正负，避免把正确 gy 砍没），
                # 仅受 stop_scale 与上述模型质量门；aim=base+mv+gy 恒等。
                _mv_ps = 0.0 if (_ph_o in ('idle', 'stop', 'decel') and not _pure_spin_s and float(_th_w) < 0.35) else 1.0
                _ks_mv = stop_scale * _mv_ps
                # 2026-12-26 15:5x 非强直线平移确认时限制平移提前量幅值（默认 ±0.8°）：纯小陀螺变速/过渡段
                # 局部斜率易误给 3–6° 假平移把准星推离目标；真实强直线平移（|v_gate|>=12°/s 且 accel/cruise）完全放行。
                _mcc = max(0.0, float(p.get('mv_ctx_cap', 0.8)))
                if _shape_avail and not _strong_t and abs(mv_out) > _mcc:
                    mv_out = max(-_mcc, min(_mcc, mv_out))
                mv_out *= _ks_mv
                gyro_out *= stop_scale
                aim_out = base_out + mv_out + gyro_out
        if _th_w > 0.35:
            _keep_g = max(0.0, 1.0 - (_th_w - 0.35) / 0.35)
            _gy_mv = gyro_out * (1.0 - _keep_g)
            mv_out = max(-cap_mv, min(cap_mv, mv_out + _gy_mv))
            gyro_out = gyro_out - _gy_mv
            aim_out = base_out + mv_out + gyro_out
        # 2026-12-26 13:7x 平移分量（速度 + 有界加速度）独立接入：平移+小陀螺时周期/槽权重
        # 可能为 0（旋转相位不可信），但联合模型线性趋势 v 仍可靠；按 trend_lead_gain 混入平移
        # 提前量，加速度项仅在起步/减速提供小幅补偿（±trend_acc_cap_deg），不放大二阶噪声。
        try:
            _wt_p = float(getattr(self.ptr, 'w_trend', 0.0)) if float(p.get('trend_en', 1.0)) > 0.0 else 0.0
            _pm_t = self.ptr.model
            if (_shape_avail and _shape_spin > 0.30 and _wt_p > 0.15
                    and _pm_t is not None and wp_used < 0.1
                    and float(p.get('trend_lead_gain', 0.0)) > 0.0):
                _v_p = float(getattr(self.ptr, 'v_lp', 0.0))
                _a_p = float(getattr(self.ptr, 'a_lp', 0.0))
                _pl = _v_p * h_lin
                _acc_l = 0.5 * _a_p * h_lin * h_lin
                _acc_cap = float(p.get('trend_acc_cap_deg', 1.2))
                _acc_l = max(-_acc_cap, min(_acc_cap, _acc_l * float(p.get('trend_acc_gain', 0.6))))
                _mv_p = max(-cap_mv, min(cap_mv, _pl + _acc_l))
                _mv_p *= max(0.0, min(1.5, float(p.get('trend_lead_gain', 1.0))))
                _bt = min(1.0, _wt_p)
                mv_out = (1.0 - _bt) * mv_out + _bt * _mv_p
                aim_out = base_out + mv_out + gyro_out
        except Exception:
            pass
        ff_v *= stop_scale
        self.u_last_ff = float(max(-30.0, min(30.0, ff_v)))
        # 2026-12-26 15:5x 去切板阶跃连续轨迹外推：u_buf 已把切板跳变从历史平移剔除，其 0.35s OLS 斜率
        # 即当前板的连续切向/平移速度（匀速时稳定、不含未来切板跳变预测导致的 ±5° 正负翻）。
        # lead_cont = v_cont*h_rot 一阶低通 + 变化率限制后作为总提前量，切板位移由 base_out 直达。
        _cl_en = float(p.get('cont_lead_en', 1.0))
        if _cl_en > 0.0 and _shape_avail and getattr(self.shape, '_geo_mode', False):
            _cb = [q for q in self.u_buf if t - q[0] <= float(p.get('cont_lead_win_s', 0.35))]
            if len(_cb) >= 6 and (t - _cb[0][0]) >= 0.22 and not (self.settle.latched):
                _ta = np.array([q[0] - t for q in _cb]); _ya = np.array([q[1] for q in _cb])
                _v_c = float(np.polyfit(_ta, _ya, 1)[0])
                _prev_vc = float(getattr(self, '_vc_lp', _v_c))
                _vc_lp = _prev_vc + (1.0 - math.exp(-dt / 0.15)) * (_v_c - _prev_vc)
                self._vc_lp = max(-50.0, min(50.0, _vc_lp))
                _lc_raw = max(-6.0, min(6.0, self._vc_lp * float(p.get('cont_lead_h_s', h_rot))))
                _l_prev = float(getattr(self, '_lead_c_lp', _lc_raw))
                _l_new = _l_prev + (1.0 - math.exp(-dt / 0.10)) * (_lc_raw - _l_prev)
                _step = 45.0 * dt
                _l_new = _l_prev + max(-_step, min(_step, _l_new - _l_prev))
                self._lead_c_lp = _l_new
                # 非纯旋转（平移/趋势段）用连续轨迹提前量（稳定且命中高）；纯旋转用模型相位 lead
                # （跟对切板相位时不拉平），系数经 0.12s 平滑过渡无跳变。
                _want_m = 0.0 if _pure_spin_s else 1.0
                _mix_lp = float(getattr(self, '_cont_mix_lp', _want_m))
                _mix_lp += (1.0 - math.exp(-dt / 0.12)) * (_want_m - _mix_lp)
                self._cont_mix_lp = _mix_lp
                _mix = _mix_lp
                _tot_old = mv_out + gyro_out
                _tot_new = (1.0 - _mix) * _tot_old + _mix * _l_new
                # 按原 mv 占比保持恒等式分解（纯旋转原 mv≈0 则全在 gy）
                _ratio_mv = (mv_out / _tot_old) if abs(_tot_old) > 1e-6 else (1.0 if _shape_trans else 0.0)
                _ratio_mv = max(0.0, min(1.0, _ratio_mv))
                mv_out = max(-cap_mv, min(cap_mv, _tot_new * _ratio_mv))
                gyro_out = _tot_new - mv_out
                aim_out = base_out + mv_out + gyro_out
        _cap_tot_l = max(2.0, float(p.get('lead_total_cap_deg', 9.0)))
        _tot_d = aim_out - base_out
        if abs(_tot_d) > _cap_tot_l:
            _sc_l = _cap_tot_l / abs(_tot_d)
            mv_out *= _sc_l; gyro_out *= _sc_l
            aim_out = base_out + mv_out + gyro_out
        return dict(aim=float(aim_out), base=float(base_out), move_lead=float(mv_out),
                    gyro_lead=float(gyro_out), w_rot=float(w_rot), w_gyro=float(self.tr.w_tgt),
                    ff_rate_dps=float(self.u_last_ff), f=float(f_fit), w_per=float(wp_used),
                    v_gate=float(_va_out['v_gate']) if (_va_on and _va_out) else 0.0,
                    a_est=float(_va_out['a_s']) if (_va_on and _va_out) else 0.0,
                    phase=(_va_out['phase'] if (_va_on and _va_out) else ''),
                    p_spin=float(getattr(self.shape, 'p_spin', 0.0)))

    def update(self, t_cap, yaw_meas, switched=False, spin_lead_in=0.0, slot_items=None,
               cur_key=None, h_rot_s=0.285, state_yaw=None):
        if slot_items is None:
            return self._legacy_update(float(t_cap), float(yaw_meas), switched, spin_lead_in)
        return self._u_update(t_cap, yaw_meas, switched, slot_items, cur_key, h_rot_s)

    def hold_aim(self, t):
        """短时丢检 hold：沿当前模型继续外推目标位置与速度前馈（不冻结准星）。"""
        t = float(t)
        if self.u_last_t is None or len(self.u_buf) < 4:
            return None, 0.0
        h = float(self.u_last_h)
        dt = max(0.0, t - self.u_last_t)
        dead = float(self.p.get('dead_new_dps', 0.5))
        cap_mv = float(self.p.get('mv_cap_new_deg', 8.0))
        cap_v = float(self.p.get('cap_v_new_dps', 60.0))
        res_cap = float(self.p.get('harm_res_cap_deg', 0.8))
        h_gain = float(self.p.get('harm_weight_gain', 1.0))
        tau_pos = float(self.p.get('tau_pos_ms', 18.0)) / 1000.0
        y_now = self.u_y_sm + self.u_v_used * dt
        v_eff = self.u_v_used if abs(self.u_v_used) >= dead else 0.0
        v_eff = max(-cap_v, min(cap_v, v_eff))
        mv = max(-cap_mv, min(cap_mv, v_eff * (h + tau_pos)))
        aim = y_now + mv * max(0.0, 1.0 - self.u_stop_lp)
        ff = float(max(-30.0, min(30.0, v_eff))) * max(0.0, 1.0 - self.u_stop_lp)
        # 周期多谐波分支优先（切板锯齿快旋）：hold 期间继续按周期相位外推
        _err_h = abs(float(getattr(self.ptr, 'err_ema', 0.0)))
        wp_raw = float(self.ptr.w_lp) * (max(0.0, min(1.0, (3.2 - _err_h) / 1.0))
                                         if float(self.p.get('per_err_gate', 1.0)) > 0.0 else 1.0)
        pm = self.ptr.model
        if wp_raw > 0.01 and pm is not None:
            yp0, _ = self.ptr.eval_at(t)
            yph, dyp = self.ptr.eval_at(t + h)
            if yp0 is not None and yph is not None:
                res_p = max(-res_cap, min(res_cap, 0.7 * (y_now - yp0)))
                w_use_p = max(0.0, min(1.0, wp_raw / 0.5))
                aim = (1.0 - w_use_p) * aim + w_use_p * (yph + res_p)
                ff = (1.0 - w_use_p) * ff + w_use_p * max(-30.0, min(30.0, float(dyp or 0.0)))
                if w_use_p >= 0.5:
                    return float(aim), float(ff)
        m = self.tr.model
        wr = min(1.0, self.tr.w_lp * h_gain)
        if m is not None and wr > 1e-4 and self.u_last_slot is not None:
            yf, dyf = self.tr.eval_slot(self.u_last_slot, t + h)
            yn, _ = self.tr.eval_slot(self.u_last_slot, t)
            if yf is not None and yn is not None:
                res = max(-res_cap, min(res_cap, 0.7 * (y_now - yn)))
                aim = (1.0 - wr) * aim + wr * (yf + res)
                ff = (1.0 - wr) * ff + wr * max(-30.0, min(30.0, float(dyf or 0.0)))
        return float(aim), float(ff)
