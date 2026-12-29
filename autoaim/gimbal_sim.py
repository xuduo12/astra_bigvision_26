"""云台跟随仿真：二阶轴模型 + 延迟/限速/死区/编码器量化 + PD/前馈跟随器。

用途：
  - 离线验证跟随控制参数（阶跃/匀速/正弦），输出误差 p95、调节时间、超调等指标
  - 实机测试包内作为「云台跟随」阶段：无硬件也能量化跟随能力与延迟
  - 与 SerialLink dry MCU（一阶限速 300°/s）互补：这里给更真实的二阶响应
"""
from __future__ import annotations
import json
import math
import os
from collections import deque
from dataclasses import dataclass, asdict, field


@dataclass
class GimbalParams:
    wn: float = 28.0              # 自然频率 rad/s（云台带宽 ~4.5 Hz）
    zeta: float = 0.9             # 阻尼比（略欠阻尼，允许小超调）
    max_rate_deg_s: float = 720.0 # 最大角速度
    latency_s: float = 0.008      # 指令/反馈纯延迟
    deadband_deg: float = 0.015   # 静摩擦死区
    encoder_res_deg: float = 0.01 # 编码器量化（15B 协议 0.01°）
    tol_deg: float = 0.05         # 到位容差（火控 0.05°）


class GimbalAxisSim:
    def __init__(self, p: GimbalParams):
        self.p = p
        self.angle = 0.0
        self.rate = 0.0
        self._q = deque()

    def step(self, cmd_deg, dt):
        # 纯延迟：长度 = latency/dt 的移位寄存器
        self._q.append(cmd_deg)
        n = max(0, int(round(self.p.latency_s / max(dt, 1e-6))))
        if n == 0:
            cmd_d = self._q.popleft()
        elif len(self._q) <= n:
            cmd_d = self._q[0]
        else:
            cmd_d = self._q.popleft()
        err = cmd_d - self.angle
        if abs(err) <= self.p.deadband_deg and abs(self.rate) < 1e-6:
            self.rate = 0.0
        else:
            w = 2.0 * math.pi * self.p.wn / (2.0 * math.pi)  # wn 已是 rad/s
            acc = w * w * err - 2.0 * self.p.zeta * w * self.rate
            self.rate += acc * dt
            max_rate = self.p.max_rate_deg_s
            self.rate = max(-max_rate, min(max_rate, self.rate))
            self.angle += self.rate * dt
        return self.measured

    @property
    def measured(self):
        """编码器量化后的反馈值（内部状态保持连续，避免量化累积成速率偏差）。"""
        q = self.p.encoder_res_deg
        return round(self.angle / q) * q


class GimbalSim:
    """双轴云台仿真（含状态位：bit0 ready、bit2 firing、0x10 settled）。"""

    def __init__(self, params=None):
        self.p = params or GimbalParams()
        self.yaw = GimbalAxisSim(self.p)
        self.pitch = GimbalAxisSim(self.p)
        self.cmd_yaw = 0.0
        self.cmd_pitch = 0.0
        self.firing_until = -1.0

    def command(self, yaw_deg, pitch_deg):
        self.cmd_yaw, self.cmd_pitch = float(yaw_deg), float(pitch_deg)

    def step(self, dt, now=None):
        y = self.yaw.step(self.cmd_yaw, dt)
        p = self.pitch.step(self.cmd_pitch, dt)
        status = 1
        if now is not None and now < self.firing_until:
            status |= 2
        if abs(y - self.cmd_yaw) <= self.p.tol_deg and abs(p - self.cmd_pitch) <= self.p.tol_deg:
            status |= 0x10
        return y, p, status


@dataclass
class FollowMetrics:
    scenario: str
    n: int = 0
    err_p95_deg: float = 0.0
    err_max_deg: float = 0.0
    err_mean_deg: float = 0.0
    settle_time_s: float = 0.0
    overshoot_pct: float = 0.0
    steady_err_deg: float = 0.0
    latency_ms: float = 0.0
    passed: bool = False
    trace_file: str = ""


class GimbalFollower:
    """位置指令 + PD 校正 + 目标角速度前馈（抑制匀速/正弦跟随滞后）。

    云台轴本身是二阶无静差对象（cmd 阶跃 → 角度收敛到 cmd），因此积分项不是必需；
    默认 ki=0 避免瞬态积分饱和导致的慢漂移（整定结果：step settle≈0.13 s / 超调 0%，
    track 60°/s p95=0.05°，sine 0.5 Hz±15° p95=0.094°）。若现场需消静差可加小 ki，
    已带输出饱和抗积分饱和与积分限幅。
    """

    def __init__(self, kp=2.0, ki=0.0, kd=0.05, ff_gain=1.0, int_limit=30.0,
                 rate_limit_deg_s=720.0, lead_s=0.07):
        self.kp, self.ki, self.kd, self.ff = kp, ki, kd, ff_gain
        self.int_limit = int_limit
        self.rate_limit = rate_limit_deg_s
        self.lead_s = float(lead_s)
        self.ie = 0.0
        self.prev_err = 0.0

    def compute(self, target_deg, target_rate_dps, actual_deg, actual_rate_dps, dt):
        err = target_deg - actual_deg
        d_err = (err - self.prev_err) / max(dt, 1e-4)
        self.prev_err = err
        # 前馈：目标角速度 × 等效滞后（延迟 + 二阶系统相位滞后 2ζ/wn）
        u = (target_deg + self.lead_s * self.ff * target_rate_dps
             + self.kp * err + self.ki * self.ie + self.kd * d_err)
        sat = abs(u) > self.rate_limit
        # 抗积分饱和：输出饱和且误差同向时冻结积分
        if not (sat and err * u > 0.0):
            self.ie = max(-self.int_limit, min(self.int_limit, self.ie + err * dt))
        return max(-self.rate_limit, min(self.rate_limit, u))


def _target(scenario, t, rate_dps=60.0, amp_deg=15.0, freq_hz=0.5, step_deg=20.0):
    if scenario == "step":
        return (step_deg if t >= 0.1 else 0.0), 0.0
    if scenario == "track":
        return rate_dps * t, rate_dps
    if scenario == "sine":
        w = 2 * math.pi * freq_hz
        return amp_deg * math.sin(w * t), amp_deg * w * math.cos(w * t)
    raise ValueError(f"unknown scenario {scenario}")


def simulate_follow(scenario="track", duration_s=2.0, dt=0.002, params=None,
                    follower=None, trace_path="", **kw):
    """闭环仿真：目标运动 → follower 产生指令 → 云台二阶模型响应 → 指标。"""
    p = params or GimbalParams()
    sim = GimbalSim(p)
    f = follower or GimbalFollower()
    rows = []
    errs = []
    step_errs = []
    t = 0.0
    last_out_t = None
    peak = 0.0
    step_target = kw.get("step_deg", 20.0)
    # 初始对准 0
    while t < duration_s - 1e-9:
        ty, tr = _target(scenario, t, **{k: v for k, v in kw.items() if k != "step_deg"})
        ay = sim.yaw.measured
        ar = sim.yaw.rate
        cmd = f.compute(ty, tr, ay, ar, dt)
        sim.command(cmd, 0.0)
        y, _p, st = sim.step(dt, t)
        # 因果对齐：step 后状态对应 t+dt，误差与 t+dt 的目标比较（消除半步时序差）
        ty_next, _tr2 = _target(scenario, t + dt,
                                **{k: v for k, v in kw.items() if k != "step_deg"})
        e = ty_next - y
        errs.append(e)
        if scenario == "step" and t >= 0.1:
            step_errs.append(e)
            peak = max(peak, y)
            # 调节时间按「最后一次离开容差带」定义（之后一直保持在带内）
            if abs(e) > p.tol_deg:
                last_out_t = t
        rows.append({"t": round(t, 4), "target_yaw": round(ty_next, 4), "cmd_yaw": round(cmd, 4),
                     "actual_yaw": round(y, 4), "rate": round(ar, 3), "err": round(e, 4),
                     "status": st})
        t += dt
    if trace_path:
        os.makedirs(os.path.dirname(trace_path) or ".", exist_ok=True)
        with open(trace_path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    # 跟随指标剔除前 0.2 s 启动瞬态（step 场景从阶跃时刻起算）
    warm = int(0.2 / dt) if scenario != "step" else int(0.1 / dt)
    abs_e = [abs(x) for x in errs[warm:]] or [0.0]
    m = FollowMetrics(scenario=scenario, n=len(abs_e))
    m.err_mean_deg = round(sum(abs_e) / max(1, len(abs_e)), 4)
    m.err_max_deg = round(max(abs_e), 4)
    s = sorted(abs_e)
    m.err_p95_deg = round(s[min(len(s) - 1, max(0, int(math.ceil(0.95 * len(s))) - 1))], 4)
    if scenario == "step":
        if last_out_t is None:
            m.settle_time_s = 0.0
        elif last_out_t >= duration_s - 2 * dt:
            m.settle_time_s = -1.0          # 直到结束仍超出容差带
        else:
            m.settle_time_s = round(last_out_t + dt - 0.1, 4)
        m.overshoot_pct = round(max(0.0, (peak - step_target) / max(1e-6, step_target)) * 100.0, 3)
        m.steady_err_deg = round(sum(step_errs[-int(0.2 / dt):]) / max(1, int(0.2 / dt)), 4) \
            if step_errs else 0.0
        m.passed = (0 <= m.settle_time_s <= 0.5) and m.overshoot_pct <= 15.0
    else:
        # 匀速/正弦跟随：滞后误差 p95 ≤ 0.1°
        m.passed = m.err_p95_deg <= 0.1
    m.trace_file = trace_path
    return m, rows


def write_metrics(path, metrics):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(metrics), f, ensure_ascii=False, indent=2)
    return path
