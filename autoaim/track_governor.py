"""三态跟踪治理器 + 误差自适应增益（2026-12-25）。

解决"响应快"与"不乱飞"的矛盾：快只放在**有观测且误差可收敛**时，
无观测或大偏差时主动降带宽、冻结指令，不允许无观测时继续外推/积分放大。

三态状态机（见 README / 测试图注）：
  TRACK  有观测：完整增益 + 允许前馈/预测
  COAST  丢检 1..coast_frames 帧或丢失 ≤ coast_s：锁存速度并衰减（前馈 ×0.6），
         不外推、不累加积分
  LOST   超过阈值（或显式 force_lost）：冻结（不发新指令）、清速度/积分；
         必须连续 reacquire_frames 帧有观测才回 TRACK（防单帧误检触发大跳）

自适应增益：按角度误差大小分三档（小误差保原增益求稳、大误差放开步长求快）：
  |e| ≤ mid_err       -> (kp_scale=1.0, step_scale=1.0)   原增益：精稳、贴死区
  mid_err < |e| ≤ far -> (mid_kp, mid_step)               中误差：提 kp 缩短滞后
  |e| > far           -> (far_kp, far_step)               大误差（重捕/换板）：最大步长
"""

from __future__ import annotations

TRACK = "TRACK"
COAST = "COAST"
LOST = "LOST"
STATES = (TRACK, COAST, LOST)

# 各态允许的前馈/外推比例与过程噪声比例（供 KF / lead 门控使用）
LEAD_SCALE = {TRACK: 1.0, COAST: 0.6, LOST: 0.0}
Q_SCALE = {TRACK: 1.0, COAST: 0.5, LOST: 0.3}


class TrackingGovernor:
    def __init__(self, coast_frames: int = 3, coast_s: float = 0.12,
                 reacquire_frames: int = 3, enabled: bool = True):
        self.coast_frames = max(0, int(coast_frames))
        self.coast_s = max(0.0, float(coast_s))
        self.reacquire_frames = max(1, int(reacquire_frames))
        self.enabled = bool(enabled)
        self.state = TRACK
        self.miss_frames = 0
        self.hit_streak = 0
        self.last_detect_t = None
        self.just_reacquired = False     # 仅 LOST->TRACK 的第一帧为 True（需要 soft_reset）

    def reset(self):
        self.state = TRACK
        self.miss_frames = 0
        self.hit_streak = 0
        self.last_detect_t = None
        self.just_reacquired = False

    def update(self, detected: bool, t: float) -> str:
        self.just_reacquired = False
        if not self.enabled:
            self.state = TRACK
            return self.state
        if detected:
            self.miss_frames = 0
            self.last_detect_t = float(t)
            if self.state == TRACK:
                self.hit_streak = 0
            elif self.state == COAST:
                # 短肯丢检后恢复：立即回 TRACK，不需要重捕确认，也不 soft_reset
                self.state = TRACK
                self.hit_streak = 0
            else:  # LOST
                self.hit_streak += 1
                if self.hit_streak >= self.reacquire_frames:
                    self.state = TRACK
                    self.hit_streak = 0
                    self.just_reacquired = True
        else:
            self.hit_streak = 0
            self.miss_frames += 1
            lost_s = (0.0 if self.last_detect_t is None
                      else max(0.0, float(t) - float(self.last_detect_t)))
            if self.state == TRACK:
                self.state = COAST
            if self.state == COAST and (self.miss_frames > self.coast_frames
                                        or lost_s > self.coast_s):
                self.state = LOST
        return self.state

    def force_lost(self):
        """保持窗口结束/显式丢目标：立即 LOST（清速度，等重捕确认）。"""
        self.state = LOST
        self.miss_frames = 0
        self.hit_streak = 0
        self.just_reacquired = False

    def lead_scale(self) -> float:
        if not self.enabled:
            return 1.0
        return LEAD_SCALE.get(self.state, 1.0)

    def q_scale(self) -> float:
        if not self.enabled:
            return 1.0
        return Q_SCALE.get(self.state, 1.0)

    def as_dict(self) -> dict:
        return {"state": self.state, "miss_frames": self.miss_frames,
                "hit_streak": self.hit_streak}


def gain_scales(err_deg, mid_err: float = 0.6, far_err: float = 3.0,
                mid_kp: float = 1.6, mid_step: float = 2.0,
                far_kp: float = 2.1, far_step: float = 4.0):
    """误差自适应增益：返回 (kp_scale, step_scale)。err=None 时给原增益。"""
    if err_deg is None:
        return 1.0, 1.0
    e = abs(float(err_deg))
    if e <= mid_err:
        return 1.0, 1.0
    if e <= far_err:
        return float(mid_kp), float(mid_step)
    return float(far_kp), float(far_step)


def damping_term(err_deg, prev_err_deg, kd: float, prev_filt: float = 0.0,
                 alpha: float = 0.5, limit: float = 1.0):
    """增量式 PID 的 D 项（误差变化速率阻尼）。

    返回 (d_deg, filt_new)。u = kp*e + d + ff：
      - 误差在快速缩小（正在接近目标）→ d<0，提前刹车，压过冲/阻尼振动；
      - 误差在扩大（目标跑开）→ d>0，加一把力助追；
      - 一阶低通 alpha 抑制检测噪声；限幅 ±limit 度/拍，防单帧跳变或换板踢一脚。
    prev_err_deg=None（首拍/重捕/退出 TRACK）时输出 0 并清滤波。
    """
    if prev_err_deg is None or kd <= 0.0:
        return 0.0, 0.0
    de = float(err_deg) - float(prev_err_deg)
    filt = (1.0 - float(alpha)) * float(prev_filt) + float(alpha) * de
    return max(-limit, min(limit, float(kd) * filt)), filt
