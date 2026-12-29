from __future__ import annotations
import math
from dataclasses import dataclass


@dataclass
class GateDecision:
    fire: bool
    reason: str
    heat: float
    shots: int
    sustain_hint: bool
    sustain_required: bool = False
    heat_after: float = 0.0
    heat_headroom: float = 0.0
    is_maintenance: bool = False
    # hit_window 诊断（gate_mode=firmware 时保持默认 0，不影响原有字段/构造调用）
    gate_mode: str = "firmware"
    miss_w_mm: float = 0.0
    miss_h_mm: float = 0.0
    half_w_mm: float = 0.0
    half_h_mm: float = 0.0


class FireGate:
    """2027 规则发射门控（与 C++ rmoss_auto_aim/fire_gate.hpp 语义对齐）。

    判定顺序固定：
      enabled → armed → launcher_ready → weak → permanent_overheat → soft_overheat
      → cooldown → mcu_ready → feedback_fresh → has_target/want_fire → aligned → heat_budget
    原因码与 C++ 对齐：ok/disabled/launcher_locked/weak/permanent_overheat/soft_overheat/
    cooldown/not_settled/no_target/heat_budget（Python 额外保留 not_armed/mcu_not_ready/
    feedback_stale 三个更细的原因，供上位机诊断）。
    deny 不消耗令牌；软超限锁存到热量归零；永久超限当局锁存。

    gate_mode（config: fire.gate_mode，默认 firmware = 历史行为）：
      * firmware：调用方给 ``aligned`` 布尔（固件 at_target 语义：编码器 vs 下发指令 ≤0.1°）。
        25 Hz 阶梯指令下运动目标的 |编码器−指令| 呈 rate×(0~40 ms) 锯齿，该判据对动目标几乎恒 N。
      * hit_window：调用方改用 ``update_hit_window(...)``，传“预测 impact 时刻脱靶量 (mm)”
        与“半板 + 弹丸半径 (mm)”限值；本类只把 ``aligned`` 判据替换为
        ``|miss_w| <= half_w 且 |miss_h| <= half_h``。其余安全门顺序/原因码/热量/10 Hz 量化
        **完全不变**（安全红线：未 enabled / 未 armed / launcher_locked / weak / 过温 /
        cooldown / MCU 未就绪 / 反馈不新鲜 / 无目标 → 一律 deny，与 firmware 模式逐条一致）。
    """

    def __init__(self, cfg):
        self.gate_mode = str(cfg.get("gate_mode", "firmware") or "firmware").strip().lower()
        if self.gate_mode not in ("firmware", "hit_window"):
            raise ValueError(f"fire.gate_mode must be 'firmware' or 'hit_window', "
                             f"got {cfg.get('gate_mode')!r}")
        self.q0 = float(cfg.get("heat_q0", 300))
        self.q2 = float(cfg.get("heat_q2", 500))
        self.cool = float(cfg.get("cool_per_s", 100))
        self.shot_heat = float(cfg.get("shot_heat", 100))
        self.sustain_s = float(cfg.get("sustain_s", 4.0))
        self.tol = float(cfg.get("pitch_tol_deg", 0.05))
        self.tol_yaw = float(cfg.get("yaw_tol_deg", self.tol))
        self.fresh_s = float(cfg.get("feedback_fresh_s", 0.5))
        self.cooldown_s = float(cfg.get("cooldown_s", 0.0))
        self.quantize_10hz = bool(cfg.get("quantize_10hz", True))
        self.heat_margin = float(cfg.get("heat_margin", 0.0))
        self.heat = 0.0
        self.shots = 0
        self.launches = 0
        self.last_t = -1.0
        self.last_shot_t = -1e9
        self.last_launch_t = -1e9
        self.soft = False
        self.perm = False
        self.heat_acc = 0.0
        self.weak = False
        self.launcher_ready = True

    # ---- 状态输入（可由话题/测试注入）----
    def set_weak(self, v):
        self.weak = bool(v)

    def set_launcher_ready(self, v):
        self.launcher_ready = bool(v)

    def inject_heat(self, q):
        self.heat = max(0.0, float(q))
        self._latches()

    def _latches(self):
        if self.heat > self.q2 + 1e-9:
            self.perm = True
        elif self.heat > self.q0 + 1e-9:
            self.soft = True
        if self.heat <= 0.0:
            self.soft = False

    def tick(self, now):
        if self.heat <= 0.0:
            self.heat = 0.0
        else:
            dt = now - self.last_t
            if dt > 0.0:
                if self.quantize_10hz:
                    per_tick = self.cool / 10.0
                    self.heat_acc += dt * 10.0
                    ticks = int(math.floor(self.heat_acc + 1e-9))
                    cooled = 0.0
                    if ticks > 0:
                        self.heat_acc -= ticks
                        cooled = per_tick * ticks
                else:
                    cooled = self.cool * dt
                self.heat = max(0.0, self.heat - cooled)
        self.last_t = now
        self._latches()

    def sustain_age(self, now):
        if self.last_shot_t < -1e8:
            return 1e9
        return now - self.last_shot_t

    def sustain_required(self, now):
        return self.sustain_age(now) >= self.sustain_s

    def heat_budget_ok(self):
        return self.heat + self.shot_heat <= self.q0 + self.heat_margin + 1e-9

    def heat_headroom(self):
        room = self.q0 + self.heat_margin - self.heat
        return math.floor(room / self.shot_heat) if room > 0 else 0

    def note_launch_ok(self, now):
        """出膛确认（launch_ok）：launches 以它计，不用开火命令数代替。"""
        self.launches += 1
        self.last_launch_t = now

    def _chain(self, now, enabled, armed, mcu_ready, fresh, want_fire,
               aligned_check, weak=None, launcher_ready=None, has_target=True, diag=None):
        """固定顺序的安全链；``aligned_check`` 是唯一的“对准判据”插槽（返回 bool）。

        两种 gate_mode 只替换 ``aligned_check``，其余逐行相同 —— 安全门不许被旁路。
        """
        if self.last_t < 0:
            self.last_t = now
        self.tick(now)
        if weak is not None:
            self.weak = bool(weak)
        if launcher_ready is not None:
            self.launcher_ready = bool(launcher_ready)
        sustain_age = self.sustain_age(now)
        sustain = sustain_age > self.sustain_s
        headroom = self.heat_headroom()
        extra = dict(diag or {})

        def deny(reason):
            return GateDecision(False, reason, self.heat, self.shots, sustain,
                                sustain_required=sustain, heat_after=self.heat,
                                heat_headroom=headroom, **extra)

        if not enabled:
            return deny("disabled")
        if not armed:
            return deny("not_armed")
        if not self.launcher_ready:
            return deny("launcher_locked")
        if self.weak:
            return deny("weak")
        if self.perm:
            return deny("permanent_overheat")
        if self.soft:
            return deny("soft_overheat")
        if now - self.last_shot_t < self.cooldown_s - 1e-9:
            return deny("cooldown")
        if not mcu_ready:
            return deny("mcu_not_ready")
        if not fresh:
            return deny("feedback_stale")
        if not has_target or not want_fire:
            return deny("no_target")
        if not aligned_check():
            return deny("not_settled")
        if not self.heat_budget_ok():
            return deny("heat_budget")
        self.heat += self.shot_heat
        self.shots += 1
        self.last_shot_t = now
        self._latches()
        return GateDecision(True, "ok", self.heat, self.shots, sustain,
                            sustain_required=sustain, heat_after=self.heat,
                            heat_headroom=self.heat_headroom(), **extra)

    def update(self, now, aligned, enabled, armed, mcu_ready, fresh, want_fire,
               weak=None, launcher_ready=None, has_target=True):
        """历史接口（gate_mode=firmware）：aligned 由调用方按固件 at_target 语义给出。"""
        return self._chain(now, enabled, armed, mcu_ready, fresh, want_fire,
                           lambda: bool(aligned), weak=weak, launcher_ready=launcher_ready,
                           has_target=has_target, diag={"gate_mode": self.gate_mode})

    def update_hit_window(self, now, enabled, armed, mcu_ready, fresh, want_fire,
                          miss_w_mm, miss_h_mm, half_w_mm, half_h_mm,
                          weak=None, launcher_ready=None, has_target=True):
        """命中窗口判据（gate_mode=hit_window）：只替换 aligned，安全门与 update() 逐条一致。

        判据（调用方负责用“预测 impact 时刻脱靶量”口径算出 miss_*）：
            |miss_w_mm| <= half_w_mm 且 |miss_h_mm| <= half_h_mm
        其中 half_* = 装甲半宽/半高 + 弹丸半径（可再乘安全裕度系数）。
        物理依据：25 Hz 阶梯指令下“编码器−指令”锯齿 = rate×(0~40 ms)，属正常跟踪滞后；
        固定 0.1° 会把正常滞后当脱靶（运动目标恒 N），而命中窗口按“是否真会漏出板面”判断。
        安全前置：与 update() 相同（enabled/armed/launcher/weak/过温/cooldown/MCU/新鲜度/目标）。
        """
        diag = {"gate_mode": "hit_window", "miss_w_mm": float(miss_w_mm),
                "miss_h_mm": float(miss_h_mm), "half_w_mm": float(half_w_mm),
                "half_h_mm": float(half_h_mm)}
        inside = (abs(float(miss_w_mm)) <= float(half_w_mm) + 1e-9
                  and abs(float(miss_h_mm)) <= float(half_h_mm) + 1e-9)
        return self._chain(now, enabled, armed, mcu_ready, fresh, want_fire,
                           lambda: inside, weak=weak, launcher_ready=launcher_ready,
                           has_target=has_target, diag=diag)

    def note_shot(self, now):
        """兼容旧调用：外部已确认发弹时补记热量（不重复加时不要调）。"""
        self.heat += self.shot_heat
        self.last_shot_t = now
        self.shots += 1
        self._latches()


class PowerInterlock:
    def __init__(self, cfg):
        self.cap = float(cfg.get("cap_w", 50))
        self.buf_max = float(cfg.get("buffer_j", 60))
        self.pre = float(cfg.get("pre_s", 0.12))
        self.fire = float(cfg.get("fire_s", 0.04))
        self.post = float(cfg.get("post_s", 0.18))
        self.limit = float(cfg.get("chassis_limit_in_window", 5))
        self.buf = self.buf_max
        self.left = 0.0
        self.last = -1.0
        self.windows = 0
        self.blackouts = 0
        self._black = False

    def on_shot(self):
        self.left = self.pre + self.fire + self.post
        self.windows += 1

    def update(self, now, chassis_draw):
        if self.last >= 0:
            dt = max(0.0, now - self.last)
            if self.left > 0:
                self.left = max(0.0, self.left - dt)
            lim = self.limit if self.left > 0 else self.cap
            excess = chassis_draw - lim
            if excess > 0:
                self.buf -= excess * dt
                if self.buf <= 0:
                    self.buf = 0
                    if not self._black:
                        self.blackouts += 1
                    self._black = True
            else:
                self.buf = min(self.buf_max, self.buf + (lim - chassis_draw) * dt)
                if self.buf > 1:
                    self._black = False
        self.last = now
        return self.cap if self.left <= 0 else self.limit, self.buf, self.left > 0, self._black
