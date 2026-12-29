"""上位机 yaw/pitch 目标平滑：卡尔曼（CV）/ alpha-beta + 跳变拒绝 + 限速。"""

from __future__ import annotations
import math


def wrap180(a: float) -> float:
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


class KalmanSmoother:
    """二维 CV（匀速）卡尔曼滤波：[角度 θ, 角速度 ω]，单位 deg / deg/s。

    相对旧 alpha-beta（固定增益）：
      - 增益随 dt 与协方差自适应：70 fps 短 dt 下同样 ×1 更新，不发散；
      - 输出后验角速度 ω̂ 用于高频发送线程在检测帧之间连续外推（不再 80 ms 台阶）；
      - 新息门限（|innov|>max_jump 或 NIS>gate_chi2）拒绝跳变/换板；
        连续 reacquire_frames 帧指向同一新角才重捕（保留旧逻辑防隔板乱跳）。

    时间语义：update(meas, t_meas) 的 t_meas 是**测量时刻**（真机=曝光中点 t_cap，
    不是帧交付时刻）；predict(t_eff) 给出指令生效时刻 t_eff 的预测角。
    """
    def __init__(self, q_acc_dps2=250.0, r_meas_deg=0.20, max_jump_deg=12.0,
                 reacquire_frames=4, max_rate_dps=600.0, lead_rate_gate_dps=2.0,
                 deadband_deg=0.0, gate_chi2=16.0, init_rate_var=900.0,
                 max_extrap_s=0.25, gate_confirm_frames=2,
                 reacquire_tol_deg=2.0, reacquire_min_frames=2):
        self.q = max(1.0, float(q_acc_dps2))
        self.r = max(1e-3, float(r_meas_deg))
        self.max_jump = float(max_jump_deg)
        # 重捕需连续 ≥2 帧且各帧互相一致（|z - cand| <= reacquire_tol_deg）才承认新目标，
        # 防两块板（~5.7°）交替测量被误累计成“稳定新目标”。
        self.reacquire = max(int(reacquire_min_frames), int(reacquire_frames))
        self.reacquire_tol = max(0.1, float(reacquire_tol_deg))
        self.max_rate = float(max_rate_dps)
        self.lead_rate_gate = float(lead_rate_gate_dps)
        self.deadband = float(deadband_deg)
        self.gate_chi2 = float(gate_chi2)
        self.init_rate_var = float(init_rate_var)
        self.max_extrap_s = float(max_extrap_s)
        self.gate_confirm = max(1, int(gate_confirm_frames))
        self.reset()

    def reset(self):
        self.yaw = None          # 后验角度（t 时刻）
        self.rate = 0.0          # 后验角速度 deg/s
        self.last_t = None
        self.p00 = self.p01 = self.p11 = 0.0
        self.reject = 0
        self.reacquired = 0
        self.accepted = 0
        self.cand = None
        self.cand_cnt = 0
        self.last_raw = None
        self.last_innov = None
        self.last_nis = None
        self._gate_on = 0
        self._init_cov()

    def _init_cov(self):
        self.p00 = self.r * self.r
        self.p01 = 0.0
        self.p11 = self.init_rate_var

    def _snap(self, meas_deg, t):
        self.yaw = wrap180(meas_deg)
        self.rate = 0.0
        self.last_t = t
        self._gate_on = 0
        self._init_cov()
        self.reject = 0
        self.cand = None
        self.cand_cnt = 0

    def _reacquire_to(self, meas_deg, t):
        """连续多帧一致的新目标：切到新角度，但**不清角速度、不重初始化协方差**。

        与旧 ``_snap`` 的区别：旧逻辑把 rate 清 0 + 协方差重设成初始大值，重捕瞬间
        位置/速度一起阶跃，下一帧又把速度估大 → 输出 5°+ 硬跳后回弹。这里只平移角度
        到新目标、保留原角速度（同一转塔上两块板的运动连续）与已收敛协方差，位置跃变
        交给发送端每帧步进限幅（CommandSender.max_step_deg）平滑吃掉。
        """
        self.yaw = wrap180(meas_deg)
        # 2026-12-24 P1：重捕后清掉旧角速度并关闭外推门控，避免旧目标速度把新目标推过头
        self.rate = 0.0
        self.last_t = t
        self._gate_on = 0
        self.reject = 0
        self.cand = None
        self.cand_cnt = 0

    def update(self, meas_deg: float, t_meas: float, r_scale: float = 1.0) -> float:
        """注入一帧角度测量（时刻 t_meas），返回后验角度。

        r_scale：本帧测量噪声放大倍数（≥1；小/远/旋转靶 bbox 高度噪声大时由调用方放大，
        让 KF 更信预测、少跟单帧噪声；默认 1.0 与原行为一致）。
        """
        self.last_raw = meas_deg
        z = wrap180(float(meas_deg))
        if self.yaw is None:
            self._snap(z, t_meas)
            self.accepted += 1
            return self.yaw
        dt = float(t_meas) - float(self.last_t)
        if dt <= 0.0:
            return self.yaw
        dt_c = min(max(dt, 0.002), 0.25)
        q2 = self.q * self.q
        # ---- predict ----
        # 长间隙（hold/丢检后重捕，dt>100ms）：清掉陈旧角速度，避免 0.25s 上限外推放大旧速率；
        # 只清速率，不动位置/协方差（不是 soft_reset）。
        if dt > 0.10:
            self.rate = 0.0
        pred = wrap180(self.yaw + self.rate * dt_c)
        p00 = self.p00 + 2.0 * dt_c * self.p01 + dt_c * dt_c * self.p11 + q2 * dt_c ** 3 / 3.0
        p01 = self.p01 + dt_c * self.p11 + q2 * dt_c * dt_c / 2.0
        p11 = self.p11 + q2 * dt_c
        innov = wrap180(z - pred)
        r_eff = self.r * max(0.1, float(r_scale))
        S = p00 + r_eff * r_eff
        nis = (innov * innov) / max(S, 1e-12)
        self.last_innov = innov
        self.last_nis = nis
        # ---- 跳变/离群门限 ----
        if abs(innov) > self.max_jump or nis > self.gate_chi2:
            self.reject += 1
            self.yaw = pred
            self.rate *= 0.9
            self._gate_on = 0
            self.p00, self.p01, self.p11 = p00, p01, p11
            self.last_t = t_meas
            if self.cand is None or abs(wrap180(z - self.cand)) > self.reacquire_tol:
                self.cand = z
                self.cand_cnt = 1
            else:
                self.cand = wrap180(self.cand + 0.5 * wrap180(z - self.cand))  # 候选均值
                self.cand_cnt += 1
            if self.cand_cnt >= self.reacquire:
                self._reacquire_to(self.cand, t_meas)
                self.reacquired += 1
                self.accepted += 1
            return self.yaw
        self.reject = 0
        self.cand = None
        self.cand_cnt = 0
        if abs(innov) < self.deadband:
            innov = 0.0
        # ---- update ----
        k0 = p00 / S
        k1 = p01 / S
        self.yaw = wrap180(pred + k0 * innov)
        self.rate = max(-self.max_rate, min(self.max_rate, self.rate + k1 * innov))
        self.p00 = max(1e-9, p00 - k0 * p00)
        self.p01 = p01 * (1.0 - k0)
        self.p11 = max(1e-9, p11 - k1 * p01)
        self.last_t = t_meas
        self.accepted += 1
        if abs(self.rate) >= self.lead_rate_gate:
            self._gate_on += 1
        else:
            self._gate_on = 0
        return self.yaw

    def soft_reset(self, meas_deg: float, t_meas: float):
        """重捕/切换：状态切到新测量，保留旧输出由发送端限速滑过去。"""
        self._snap(meas_deg, t_meas)
        self.last_raw = meas_deg

    def predict(self, t_eff: float) -> float | None:
        """预测 t_eff 时刻角度；角速度低于门限时不外推（静止目标不放大噪声）。"""
        if self.yaw is None:
            return None
        if self.last_t is None:
            return self.yaw
        dt = max(0.0, min(float(t_eff) - float(self.last_t), self.max_extrap_s))
        if abs(self.rate) < self.lead_rate_gate:
            return self.yaw
        return wrap180(self.yaw + self.rate * dt)

    def rate_for_extrap(self) -> float:
        """发送端帧间外推用的角速度（已过门限，且连续 gate_confirm 帧确认，防通断翻转）。"""
        if abs(self.rate) >= self.lead_rate_gate and self._gate_on >= self.gate_confirm:
            return self.rate
        return 0.0

    def status(self):
        return {"yaw": self.yaw, "rate": self.rate, "reject": self.reject,
                "reacquired": self.reacquired, "last_raw": self.last_raw,
                "accepted": self.accepted, "p_yaw": self.p00,
                "innov": self.last_innov, "nis": self.last_nis}


class YawSmoother:
    def __init__(self, alpha=0.35, beta=0.08, lead_s=0.02,
                 max_jump_deg=12.0, reacquire_frames=4,
                 max_step_deg=4.0, deadband_deg=0.05, max_rate_dps=180.0,
                 lead_rate_gate_dps=5.0):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.lead_s = float(lead_s)
        self.max_jump = float(max_jump_deg)
        self.reacquire = int(reacquire_frames)
        self.max_step = float(max_step_deg)
        self.deadband = float(deadband_deg)
        self.max_rate = float(max_rate_dps)
        self.lead_rate_gate = float(lead_rate_gate_dps)
        self.reset()

    def reset(self):
        self.yaw = None
        self.rate = 0.0
        self.last_t = None
        self.last_out = None
        self.last_raw = None
        self.reject = 0
        self.reacquired = 0
        self.cand = None
        self.cand_cnt = 0

    def update(self, meas_deg: float, t: float, lead_s=None) -> float:
        self.last_raw = meas_deg
        if self.yaw is None or self.last_t is None:
            self.yaw = wrap180(meas_deg)
            self.last_out = self.yaw
            self.last_t = t
            self.reject = 0
            return self.last_out
        dt = t - self.last_t
        if dt <= 0:
            return self.last_out
        dt = min(max(dt, 0.002), 0.2)
        pred = wrap180(self.yaw + self.rate * dt)
        innov = wrap180(meas_deg - pred)

        # 大跳变：先拒绝；只有“连续 N 帧都指向同一个新目标”才重捕。
        # 多块装甲板按 conf 乱跳时，候选会不断重置，从而保持锁定，不会来回甩。
        if abs(innov) > self.max_jump:
            self.reject += 1
            if self.cand is None or abs(wrap180(meas_deg - self.cand)) > self.max_jump:
                self.cand = wrap180(meas_deg)
                self.cand_cnt = 1
            else:
                self.cand_cnt += 1
            if self.cand_cnt < self.reacquire:
                self.rate *= 0.85
                self.last_t = t
                return self.last_out
            self.yaw = self.cand
            self.rate = 0.0
            self.reject = 0
            self.cand = None
            self.cand_cnt = 0
            self.reacquired += 1
            self.last_out = self.yaw
            self.last_t = t
            return self.last_out
        self.reject = 0
        self.cand = None
        self.cand_cnt = 0
        if abs(innov) < self.deadband:
            innov = 0.0

        self.yaw = wrap180(pred + self.alpha * innov)
        r = self.rate + self.beta * innov / dt
        self.rate = max(-self.max_rate, min(self.max_rate, r))
        lead = self.lead_s if lead_s is None else float(lead_s)
        # 静态目标/角速度很小时不要加 lead，否则 rate 估计噪声会被放大成抖动
        if abs(self.rate) >= self.lead_rate_gate:
            out = wrap180(self.yaw + self.rate * lead)
        else:
            out = self.yaw

        # 斜率限制：每帧最多变化 max_step，避免阶跃
        d = wrap180(out - self.last_out)
        if d > self.max_step:
            d = self.max_step
        elif d < -self.max_step:
            d = -self.max_step
        out = wrap180(self.last_out + d)
        self.last_out = out
        self.last_t = t
        return out

    def soft_reset(self, meas_deg: float, t: float):
        """重捕时把内部目标切到新测量，但保留 last_out，让斜率限制继续生效（避免一帧大跳）。"""
        self.yaw = wrap180(meas_deg)
        self.rate = 0.0
        self.last_t = t
        self.reject = 0
        self.cand = None
        self.cand_cnt = 0
        self.last_raw = meas_deg
        if self.last_out is None:
            self.last_out = self.yaw

    def status(self):
        return {"yaw": self.yaw, "rate": self.rate, "reject": self.reject,
                "reacquired": self.reacquired, "last_raw": self.last_raw}
