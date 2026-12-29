"""上位机 → C 板 高频指令发送器（默认 60 Hz 帧触发，要求 ≥60 Hz）。

背景：检测/解算在 60–70 fps 下约 11–15 ms，但若只在每帧检测完成后发一次指令，
12.5 Hz 曝光时下行只有 12.5 Hz。这里用独立线程发送：默认「帧触发」——
主循环 publish_track() 每来一帧新后验就立刻发一次，不按独立定时器空转重发，
从而避免发送节拍与帧节拍不同步产生的拍频（|f_send − f_frame| 频点会把
0.1–0.3° 的帧间噪声调制成 30+ Hz / 6 Hz 的抖动）。帧间停止变化的保持由
heartbeat（默认 50 ms，远小于固件 300 ms 看门狗）维持链路。

若需要旧行为可传 frame_sync=False（固定节拍 send_hz）。

去抖：
  - deadband_deg（默认 0.03°）：相对上一帧实际下发值，yaw/pitch 变化小于死区时
    沿用旧值，吞掉静止目标下 KF 残余的 0.02–0.05° 微抖；目标真正运动时每帧
    变化 > 死区，不受影响；
  - slew_dps：换板/重捕阶跃限速（540°/s）；
  - max_step_deg（默认 1.4°/帧 @60Hz，按实际发送 dt 折算为 84°/s 等效角速度）：逐帧
    步进限幅——即使 KF 重捕/切板在单帧内给出 5°+ 跳变，C 板收到的指令也只会每帧
    最多移动 max_step_deg，把阶跃摊成 ~4-5 帧（~70ms）的平滑斜坡；
  - pitch_lowpass_tau_s（默认 0.05 s，60Hz 下 α≈0.28）：pitch 一阶低通限带宽——只限幅值
    不限带宽会把 ±2° 帧间噪声折成 15–30 Hz 方波激励云台 pitch 环；yaw 噪声小默认 τ=0
    （保留响应速度）。可用 yaw_lowpass_tau_s 打开；
  - pitch_deadband_deg（默认 0.12°）：pitch 轴单独死区（yaw 0.03°），压静止/小板的残余噪声；
  - 基线保持：clear() 不清 _last_*_out，hold/重捕后仍从上次实际下发值按限幅斜坡过去，
    不再出现 clear 后首帧绕过限幅的 4–7° 直接跳变（基线仅在 start()/reset 清空）。

安全：
  - fire 恒为 False（本模块写死 link.send(yaw, pitch, False, 0)）；
  - 目标丢失超过 hold 窗口后由主循环 clear()，本线程立即停发 → 固件 300 ms 看门狗回中。
"""
from __future__ import annotations
import math
import threading
import time

from .yaw_filter import wrap180


class CommandSender:
    """固定节拍或帧触发下发线程；线程安全，主循环只 publish_* 快照。

    快照（与主循环同一时间语义，避免二次提前）:
      track: 后验状态挂在测量时刻 t_meas（真机=曝光中点 t_cap）；
             每个 tick 在 now 时刻取目标时刻
                 t_eff = max(t_meas + lead_min, now + link_delay)
             从后验角速度 ω̂ 线性外推到 t_eff（dt 截断在 [0, max_extrap_s]）。
             pitch 额外加 pitch_bias（弹道补偿在帧间保持恒定，距离 EMA 变化慢）。
      hold : (yaw, pitch) 固定重复（丢目标短时保持）。
      clear: 不发任何帧。
    """

    def __init__(self, link, send_hz=100.0, link_delay_s=0.010,
                 max_extrap_s=0.12, slew_dps=540.0, pitch_limits=(-14.0, 23.0),
                 log=None, frame_sync=True, deadband_deg=0.03, heartbeat_ms=50.0,
                 max_step_deg=0.0, pitch_deadband_deg=None,
                 yaw_lowpass_tau_s=0.0, pitch_lowpass_tau_s=0.05):
        self.link = link
        self.send_hz = max(1.0, float(send_hz))
        self.period = 1.0 / self.send_hz
        self.link_delay_s = max(0.0, float(link_delay_s))
        self.max_extrap_s = max(0.0, float(max_extrap_s))
        self.slew_dps = float(slew_dps)
        self.pitch_limits = pitch_limits
        self.frame_sync = bool(frame_sync)
        self.deadband_deg = max(0.0, float(deadband_deg))
        self.max_step_deg = max(0.0, float(max_step_deg))
        self.pitch_deadband_deg = (self.deadband_deg if pitch_deadband_deg is None
                                   else max(0.0, float(pitch_deadband_deg)))
        self.yaw_lowpass_tau_s = max(0.0, float(yaw_lowpass_tau_s))
        self.pitch_lowpass_tau_s = max(0.0, float(pitch_lowpass_tau_s))
        self.heartbeat_ms = max(20.0, float(heartbeat_ms))
        self.heartbeat_s = self.heartbeat_ms / 1000.0
        self.log = log or (lambda *a: None)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._seq = 0
        self._mode = "idle"
        self._yaw = self._pitch = 0.0
        self._yaw_rate = self._pitch_rate = 0.0
        self._t_meas = 0.0
        self._lead_y_s = self._lead_p_s = 0.0
        self._pitch_bias = 0.0
        self._hold_yaw = self._hold_pitch = 0.0
        self._stop = threading.Event()
        self._th = None
        # stats
        self.sent = 0
        self.skipped_idle = 0
        self.send_errors = 0
        self.measured_hz = 0.0
        self.last_interval_ms = 0.0
        self.max_interval_ms = 0.0
        self._last_sent_t = None
        self._last_yaw_out = None
        self._last_pitch_out = None
        self._ended_t = None
        # 实际下发值（供 trace / 时序图记录，与限幅前的目标命令区分）
        self.last_sent_yaw = None
        self.last_sent_pitch = None
        self.last_sent_wall = None

    # ---------------- 主循环接口 ----------------
    def publish_track(self, t_meas, yaw, yaw_rate, pitch, pitch_rate,
                      lead_y_s=0.0, lead_p_s=0.0, pitch_bias=0.0):
        """发布后验状态（测量时刻 t_meas、角度/角速度）；帧触发模式立即唤醒发送。"""
        with self._lock:
            self._mode = "track"
            self._t_meas = float(t_meas)
            self._yaw = wrap180(float(yaw))
            self._yaw_rate = float(yaw_rate)
            self._pitch = float(pitch)
            self._pitch_rate = float(pitch_rate)
            self._lead_y_s = max(0.0, float(lead_y_s))
            self._lead_p_s = max(0.0, float(lead_p_s))
            self._pitch_bias = float(pitch_bias)
            self._seq += 1
        self._wake.set()

    def publish_hold(self, yaw, pitch):
        with self._lock:
            self._mode = "hold"
            self._hold_yaw = wrap180(float(yaw))
            self._hold_pitch = float(pitch)
            self._seq += 1
        self._wake.set()

    def clear(self):
        """停发。保留 _last_*_out 基线：下次 publish_track 仍从上次实际下发值按
        限幅/低通斜坡过去（hold/重捕后不再出现首帧直接 4–7° 跳变）。"""
        with self._lock:
            self._mode = "idle"
            self._seq += 1
        self._wake.set()

    def reset_baseline(self, yaw=0.0, pitch=0.0):
        """重置下发基线。clear() 不调用；hold 超时（C 板看门狗已回中）后重捕时
        把基线设为回中值（默认 0），让新目标按 max_step 从 0 平滑爬坡，而不是从
        上一轮遗留的绝对目标（如 0.77 rad）瞬间发出。"""
        with self._lock:
            self._last_yaw_out = None if yaw is None else wrap180(float(yaw))
            self._last_pitch_out = None if pitch is None else float(pitch)

    def sent_cmd(self):
        """返回最近一次实际发出的 (yaw, pitch, wall_time)；未发送过返回 None。"""
        with self._lock:
            if self.last_sent_yaw is None or self.last_sent_pitch is None:
                return None
            return self.last_sent_yaw, self.last_sent_pitch, self.last_sent_wall

    # ---------------- 线程 ----------------
    def start(self):
        if self._th is not None:
            return self
        self._stop.clear()
        target = self._run_framed if self.frame_sync else self._run
        self._th = threading.Thread(target=target, name="cmd-tx", daemon=True)
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._th is not None:
            self._th.join(timeout=1.0)
            self._th = None

    def _command_now(self, now):
        with self._lock:
            mode = self._mode
            if mode == "hold":
                return self._hold_yaw, self._hold_pitch
            if mode != "track":
                return None
            t_now = float(now) + self.link_delay_s
            t_eff_y = max(self._t_meas + self._lead_y_s, t_now)
            dt_y = max(0.0, min(self.max_extrap_s, t_eff_y - self._t_meas))
            if self._yaw_rate:
                yaw = wrap180(self._yaw + self._yaw_rate * dt_y)
            else:
                yaw = self._yaw
            t_eff_p = max(self._t_meas + self._lead_p_s, t_now)
            dt_p = max(0.0, min(self.max_extrap_s, t_eff_p - self._t_meas))
            pitch = self._pitch + self._pitch_rate * dt_p + self._pitch_bias
            lo, hi = self.pitch_limits
            pitch = max(lo, min(hi, pitch))
            return yaw, pitch

    def _slew(self, yaw, pitch, dt_since_last):
        if self._last_yaw_out is None or self.slew_dps <= 0.0 or dt_since_last <= 0.0:
            return yaw, pitch
        limit = self.slew_dps * min(dt_since_last, 0.1)
        dy = wrap180(yaw - self._last_yaw_out)
        if dy > limit:
            yaw = wrap180(self._last_yaw_out + limit)
        elif dy < -limit:
            yaw = wrap180(self._last_yaw_out - limit)
        dp = pitch - self._last_pitch_out
        if dp > limit:
            pitch = self._last_pitch_out + limit
        elif dp < -limit:
            pitch = self._last_pitch_out - limit
        return yaw, pitch

    def _deadband(self, yaw, pitch):
        """静止微抖死区：相对上一帧实际下发值，变化小于阈值则沿用旧值（分轴阈值）。"""
        if self._last_yaw_out is None:
            return yaw, pitch
        if self.deadband_deg > 0.0 and abs(wrap180(yaw - self._last_yaw_out)) < self.deadband_deg:
            yaw = self._last_yaw_out
        if (self.pitch_deadband_deg > 0.0
                and abs(pitch - self._last_pitch_out) < self.pitch_deadband_deg):
            pitch = self._last_pitch_out
        return yaw, pitch

    def _lowpass(self, yaw, pitch, dt_since_last):
        """一阶低通限带宽：yaw/pitch 各自 tau（0=关闭，直通）；输出相对上一帧实际值。"""
        if self._last_yaw_out is None or dt_since_last <= 0.0:
            return yaw, pitch
        if self.yaw_lowpass_tau_s > 0.0:
            a_y = 1.0 - math.exp(-dt_since_last / self.yaw_lowpass_tau_s)
            a_y = min(1.0, max(0.0, a_y))
            yaw = wrap180(self._last_yaw_out + a_y * wrap180(yaw - self._last_yaw_out))
        if self.pitch_lowpass_tau_s > 0.0:
            a_p = 1.0 - math.exp(-dt_since_last / self.pitch_lowpass_tau_s)
            a_p = min(1.0, max(0.0, a_p))
            pitch = self._last_pitch_out + a_p * (pitch - self._last_pitch_out)
        return yaw, pitch

    def _step_limit(self, yaw, pitch, dt_since_last):
        """逐帧步进限幅：单次下发相对上一帧实际值最多移动 max_step_deg（按 60Hz 折算）。"""
        if self.max_step_deg <= 0.0 or self._last_yaw_out is None:
            return yaw, pitch
        # 60Hz 为基准步长；dt 过小（连发/心跳）至少 0.5 帧、过大最多 3 帧，防抖又防卡
        if dt_since_last > 0.0:
            k = max(0.5, min(3.0, dt_since_last * 60.0))
        else:
            k = 1.0
        lim = self.max_step_deg * k
        dy = wrap180(yaw - self._last_yaw_out)
        if dy > lim:
            yaw = wrap180(self._last_yaw_out + lim)
        elif dy < -lim:
            yaw = wrap180(self._last_yaw_out - lim)
        dp = pitch - self._last_pitch_out
        if dp > lim:
            pitch = self._last_pitch_out + lim
        elif dp < -lim:
            pitch = self._last_pitch_out - lim
        return yaw, pitch

    def _emit(self):
        now_wall = time.time()
        cmd = self._command_now(now_wall)
        if cmd is None:
            if self._ended_t is None:
                self._ended_t = time.perf_counter()
            self.skipped_idle += 1
            return False
        yaw, pitch = cmd
        # 2026-12-24: 首次下发（_last_*_out 为 None，步进/斜坡限幅会被整个跳过）时，
        # 用 C 板当前有效反馈作基线，否则首帧会把 pitch_cmd−state 的整段差值
        # （如 23.0°−13.19°=9.8°=0.17 rad）一帧发出；seed 后按 max_step 逐帧爬坡。
        if self._last_yaw_out is None or self._last_pitch_out is None:
            try:
                st = self.link.state() if hasattr(self.link, "state") else None
            except Exception:
                st = None
            if st is not None and getattr(st, "valid", False):
                if (self._last_yaw_out is None
                        and getattr(st, "yaw_deg", None) is not None):
                    self._last_yaw_out = wrap180(float(st.yaw_deg))
                if (self._last_pitch_out is None
                        and getattr(st, "pitch_deg", None) is not None):
                    self._last_pitch_out = float(st.pitch_deg)
        perf = time.perf_counter()
        dt_last = (perf - self._last_sent_t) if self._last_sent_t is not None else 0.0
        # 帧间隔限幅：间隙（hold/丢检后重捕、心跳）不放大单步——超过 20ms 按 20ms 折算，
        # 保证重捕后也是从上次实际下发值按 ~60Hz 斜坡过去，而不是补一个 4°+ 的台阶。
        dt_filt = min(max(dt_last, 0.0), 0.02)
        yaw_o, pitch_o = self._slew(yaw, pitch, min(dt_last, 0.1))
        yaw_o, pitch_o = self._step_limit(yaw_o, pitch_o, dt_filt)
        yaw_o, pitch_o = self._deadband(yaw_o, pitch_o)
        yaw_o, pitch_o = self._lowpass(yaw_o, pitch_o, dt_filt)
        try:
            self.link.send(yaw_o, pitch_o, False, 0, force=True)
            self.sent += 1
            if self._last_sent_t is not None and dt_last > 0.0:
                self.last_interval_ms = dt_last * 1000.0
                if dt_last < 0.5:
                    self.max_interval_ms = max(self.max_interval_ms, self.last_interval_ms)
                    inst_hz = 1.0 / dt_last
                    self.measured_hz = (inst_hz if self.measured_hz <= 0.0
                                        else 0.9 * self.measured_hz + 0.1 * inst_hz)
            self._last_sent_t = perf
            self._last_yaw_out, self._last_pitch_out = yaw_o, pitch_o
            with self._lock:
                self.last_sent_yaw, self.last_sent_pitch = yaw_o, pitch_o
                self.last_sent_wall = now_wall
            self._ended_t = None
            return True
        except Exception as e:
            self.send_errors += 1
            if self.send_errors <= 3:
                self.log("CommandSender send error:", type(e).__name__, e)
            return False

    def _run_framed(self):
        """帧触发：每次 publish 立刻发一次新快照；心跳保活（默认 50 ms）。"""
        last_seq = -1
        next_hb = time.perf_counter()
        while not self._stop.is_set():
            with self._lock:
                mode = self._mode
                seq = self._seq
            if mode not in ("track", "hold"):
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            now_p = time.perf_counter()
            if seq != last_seq or now_p >= next_hb:
                self._emit()
                last_seq = seq
                next_hb = time.perf_counter() + self.heartbeat_s
            else:
                tmo = next_hb - time.perf_counter()
                self._wake.wait(min(max(tmo, 0.0), 0.05))
                self._wake.clear()

    def _run(self):
        next_t = time.perf_counter()
        while not self._stop.is_set():
            self._emit()
            next_t += self.period
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0.0:
                self._stop.wait(sleep_s)
            elif sleep_s < -5.0 * self.period:
                next_t = time.perf_counter()

    def stats(self):
        return {"send_hz_target": round(self.send_hz, 2),
                "frame_sync": self.frame_sync,
                "deadband_deg": round(self.deadband_deg, 3),
                "pitch_deadband_deg": round(self.pitch_deadband_deg, 3),
                "yaw_lowpass_tau_s": round(self.yaw_lowpass_tau_s, 4),
                "pitch_lowpass_tau_s": round(self.pitch_lowpass_tau_s, 4),
                "max_step_deg": round(self.max_step_deg, 3),
                "heartbeat_ms": round(self.heartbeat_ms, 1),
                "sent": int(self.sent),
                "measured_hz": round(self.measured_hz, 2),
                "last_interval_ms": round(self.last_interval_ms, 3),
                "max_interval_ms": round(self.max_interval_ms, 3),
                "skipped_idle": int(self.skipped_idle),
                "send_errors": int(self.send_errors)}
