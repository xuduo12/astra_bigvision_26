from __future__ import annotations
import glob
import math
import threading
import time
from collections import deque
from statistics import median
from .types import GimbalState
from .protocol import (encode_target, encode_target_v13, stream_parser,
                       stream_parser_v13, stream_parser_auto, FLAG_DELTA_RESYNC)


def _wrap180(deg):
    """角度回绕到 [-180, 180)。"""
    return (float(deg) + 180.0) % 360.0 - 180.0


def _wrap_pi_deg(a):
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


def _interp_states(t0, s0, t1, s1, tq):
    import copy as _copy
    out = _copy.copy(s1)
    dt = float(t1) - float(t0)
    if dt <= 1e-6:
        out.yaw_deg, out.pitch_deg = float(s1.yaw_deg), float(s1.pitch_deg)
        return out
    f = max(0.0, min(1.0, (float(tq) - float(t0)) / dt))
    out.yaw_deg = _wrap_pi_deg(float(s0.yaw_deg) + f * _wrap_pi_deg(float(s1.yaw_deg) - float(s0.yaw_deg)))
    out.pitch_deg = float(s0.pitch_deg) + f * (float(s1.pitch_deg) - float(s0.pitch_deg))
    return out


def copy_extrap(t0, s0, t1, s1, tq):
    import copy as _copy
    out = _copy.copy(s1)
    dt = float(t1) - float(t0)
    if dt > 1e-4:
        ext = max(-0.025, min(0.025, (float(tq) - float(t1)))) if tq > t1 else 0.0
        if tq < t1:
            # before first sample: bounded linear backward extrapolation <=25ms
            ext = max(-0.025, float(tq) - float(t1))
        else:
            ext = min(0.025, float(tq) - float(t1))
        dy = _wrap_pi_deg(float(s1.yaw_deg) - float(s0.yaw_deg)) / dt
        dp = (float(s1.pitch_deg) - float(s0.pitch_deg)) / dt
        out.yaw_deg = _wrap_pi_deg(float(s1.yaw_deg) + dy * ext)
        out.pitch_deg = float(s1.pitch_deg) + dp * ext
    return out


class SerialLinkError(RuntimeError):
    """串口打开/写入/重连失败（供上层区分串口问题与其他异常）。"""


def _resolve_port(port):
    """port=auto/空：按 by-id/ttyACM/ttyUSB 找第一个；显式路径原样返回；找不到返回 None。"""
    if port and port not in ("auto", "AUTO", ""):
        return port
    for pat in ("/dev/serial/by-id/*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        xs = sorted(glob.glob(pat))
        if xs:
            return xs[0]
    return None


class McuClock:
    """mcu_ms u16 回绕展开 + 主机↔MCU 偏移/残差统计（教科书 7.11）。"""

    def __init__(self, window=32):
        self.window = int(window)
        self.last_raw = None
        self.wraps = 0
        self.unwrapped = 0
        self.offsets = deque(maxlen=self.window)
        self.offset_ms = 0.0
        self.rms_ms = 0.0

    def push(self, raw, host_t):
        raw = int(raw) & 0xFFFF
        if self.last_raw is not None and raw < self.last_raw and (self.last_raw - raw) > 32768:
            self.wraps += 1
        self.last_raw = raw
        self.unwrapped = self.wraps * 65536 + raw
        mcu_s = self.unwrapped / 1000.0
        self.offsets.append(host_t - mcu_s)
        med = median(self.offsets)
        self.offset_ms = med * 1000.0
        if len(self.offsets) >= 2:
            self.rms_ms = (sum((o - med) ** 2 for o in self.offsets) / len(self.offsets)) ** 0.5 * 1000.0
        else:
            self.rms_ms = 0.0
        return self.unwrapped, self.rms_ms


class SerialLink:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dry = bool(cfg.get("dry_run", True))
        self.port_cfg = cfg.get("port", "/dev/ttyACM0")
        self.device = self.port_cfg
        self.auto_port = str(self.port_cfg).strip().lower() in ("auto", "")
        # 2026-12-24：CH340 掉线后会在 ttyUSB0/ttyUSB1 间重枚举。auto 端口打开时
        # 轮询等设备出现（最多 open_wait_s 秒），运行期 EIO 自动重连 + 丢弃旧增量基线。
        self.open_wait_s = float(cfg.get("open_wait_s", 8.0)) if self.auto_port else 0.0
        self.reconnect = bool(cfg.get("reconnect", True))
        self.reconnect_wait_s = float(cfg.get("reconnect_wait_s", 1.0))
        self.baud = int(cfg.get("baud", 115200))
        self.protocol = cfg.get("protocol", "v13")
        # 线上角度单位：rad=1e-4 rad/LSB（默认，2026-12-23 新协议）；
        # deg=0.01°/LSB（旧固件兼容开关，C 板固件未同步升级时用）
        self.angle_unit = str(cfg.get("angle_unit", "rad")).strip().lower()
        # 2026-12-25 增 deg1000：0.001°/LSB（可选兼容档，非本机单位；实测 C 板仍是 rad×1e-4，勿在 live 配置切 deg1000）
        if self.angle_unit not in ("rad", "deg", "deg1000"):
            raise ValueError(f"serial.angle_unit must be 'rad'/'deg'/'deg1000', got {self.angle_unit!r}")
        # 角度语义：delta=线上发相对上一帧指令的增量 Δ（2026-12-24 默认，C 板需累加）；
        # abs=绝对目标角（旧固件/回退）。差分只在 SerialLink 出口做，调用方仍传绝对角（度）。
        self.angle_mode = str(cfg.get("angle_mode", "delta")).strip().lower()
        if self.angle_mode not in ("delta", "abs"):
            raise ValueError(f"serial.angle_mode must be 'delta' or 'abs', got {self.angle_mode!r}")
        # 2026-12-24: C 板 0x81 的 pitch 反馈当前按 deg×1000 打包，主机按 rad×1e-4 解码会放大
        # 5.72958×（66.1° 实为 11.5°）。临时在主机侧乘 0.1745329 还原真实俯仰，避免 PnP 把
        # 世界 pitch 算出 69–84° 后 pitch_cmd 饱和 23°；电控改回 rad×1e-4 后把此值改回 1.0。
        self.state_pitch_scale = float(cfg.get("state_pitch_scale", 1.0))
        # 2026-12-24 P3：C 板 pitch 下发同样按 deg×1000 解包（与 0x81 反馈同源），主机按
        # rad×1e-4 编码的 Δpitch 会被缩成 0.17453×（实测 cmd 变 17°、反馈只动 3.3°）。
        # 下发前乘 1/0.1745329=5.72958 抵消；电控固件改为 rad×1e-4 后把此值改回 1.0。
        self.pitch_tx_scale = float(cfg.get("pitch_tx_scale", 1.0))
        # 停发超过该间隔（< C 板 300ms 看门狗）下一帧带 RESYNC，以 0 为基准重同步
        self.delta_resync_s = float(cfg.get("delta_resync_s", 0.25))
        self._last_abs_yaw = 0.0
        self._last_abs_pitch = 0.0
        self._have_last_abs = False
        self._last_tx_ok = -1.0
        self.send_hz = float(cfg.get("send_hz", 25.0))
        # 双帧冲刷：每帧连续写两遍同一帧（28B 单次 write，无间隙）。用于对抗 C 板固件
        # UART DMA 按 40B 盲扫 offset 14 残留旧帧覆盖新目标（Astra v1.3 已知缺陷）。
        self.double_send = bool(cfg.get("double_send", False))
        self.last_tx = -1.0
        self.dropped = 0
        self.fire_sent_at = -1.0
        self.ser = None
        self._state = GimbalState()
        self._history = deque(maxlen=300)   # (host_stamp, GimbalState) 100Hz 最近 3s
        # 按 MCU 硬件采样时刻映射到主机时间轴的插值专用序列：(t_sample_host, GimbalState)。
        # 消除 ser.read 成簇返回多帧时同一 now 被打到多个包（dt_now≈0 但角度不同）及 USB 延迟抖动
        # 对 state_linear_at 线性插值自变量造成的误差（真机 trace 050016：运动期 yaw_raw 0.23° 假抖动根源）。
        self._history_mcu = deque(maxlen=300)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = None
        self.sent = 0
        self.seq = 0
        self.launches = []
        self.clock = McuClock()
        self.rx_frames = 0
        self.rx_errors = 0
        self.reconnects = 0
        self._reopen_lock = threading.Lock()
        self._last_reopen_try = -1.0
        self._rx_stamp = -1.0          # 最近一次收到有效 0x81 状态帧的主机时间
        self._connected_at = -1.0      # 最近一次打开/重连成功时间（判状态新鲜用）
        # dry MCU
        self.dy = self.dp = 0.0
        self.gy = self.gp = 0.0
        self.goal_y = self.goal_p = 0.0
        self.last_cmd = -1.0
        self.fire_last = False
        self.firing_until = -1.0
        self.fault = 0
        self.last_step = -1.0

    def _try_open_serial(self):
        """解析端口并打开；返回 ((ser, dev), None) 或 (None, 错误描述)。"""
        import serial
        dev = _resolve_port(self.port_cfg)
        if dev is None:
            return None, ("未找到串口设备（已检查 /dev/serial/by-id/*、/dev/ttyACM*、"
                          "/dev/ttyUSB*）；请确认 USB-TTL 已插好")
        try:
            ser = serial.Serial(dev, self.baud, timeout=0.02)
            return (ser, dev), None
        except Exception as e:
            return None, f"{dev}: {type(e).__name__}: {e}"

    def open(self):
        if self.dry:
            self._state = GimbalState(True, 0.0, 0.0, 1, 0, 0, time.time(), time.time())
            return self
        deadline = time.time() + max(0.0, self.open_wait_s)
        last_err = ""
        while True:
            got, err = self._try_open_serial()
            if got is not None:
                self.ser, self.device = got
                self._connected_at = time.time()
                break
            last_err = err or "未知错误"
            if time.time() >= deadline:
                raise SerialLinkError(
                    f"无法打开串口（port={self.port_cfg!r}，等待 {self.open_wait_s:.1f}s）：{last_err}")
            time.sleep(0.2)
        self._th = threading.Thread(target=self._reader, daemon=True)
        self._th.start()
        return self

    def _reconnect(self, wait_s=0.0):
        """串口掉线（EIO/设备重枚举）后重新解析端口并打开；成功返回 True。

        重连成功后丢弃增量基线：C 板可能已看门狗回中，下一帧用新收到的
        状态帧作基线重同步，避免把旧目标的 Δ 叠到回中后的累加器上。
        """
        if self.dry or not self.reconnect:
            return False
        with self._reopen_lock:
            now = time.time()
            if now - self._last_reopen_try < 0.5:
                return False
            self._last_reopen_try = now
            deadline = now + max(0.0, wait_s)
            while True:
                got, _err = self._try_open_serial()
                if got is not None:
                    ser, dev = got
                    old, self.ser, self.device = self.ser, ser, dev
                    self.reconnects += 1
                    self._connected_at = time.time()
                    self.reset_delta_baseline()
                    self._last_tx_ok = -1.0
                    if old is not None:
                        try:
                            old.close()
                        except Exception:
                            pass
                    return True
                if time.time() >= deadline:
                    return False
                time.sleep(0.2)

    def _reader(self):
        u = self.angle_unit
        feed = {"v13": stream_parser_v13, "v15": stream_parser,
                "auto": stream_parser_auto}.get(self.protocol, stream_parser_v13)(u)
        err_streak = 0
        while not self._stop.is_set():
            ser = self.ser
            if ser is None:
                time.sleep(0.02)
                continue
            try:
                data = ser.read(256)
            except Exception:
                self.rx_errors += 1
                err_streak += 1
                if err_streak >= 3 and not self.dry:
                    if self._reconnect(wait_s=self.reconnect_wait_s):
                        err_streak = 0
                time.sleep(0.02)
                continue
            err_streak = 0
            for st in feed(data):
                now = time.time()
                unwrapped, rms = self.clock.push(st.mcu_ms, now)
                self.rx_frames += 1
                with self._lock:
                    self._rx_stamp = now
                    # 协议层状态帧为弧度（1e-4 rad/LSB），内部控制/日志继续用度
                    self._state = GimbalState(True, math.degrees(st.yaw_rad),
                                              math.degrees(st.pitch_rad) * self.state_pitch_scale,
                                              st.status,
                                              st.fault, st.mcu_ms, now, now,
                                              unwrapped, rms, st.seq)
                    self._history.append((now, self._state))
                    t_smp = (float(unwrapped) + float(self.clock.offset_ms)) / 1000.0
                    if self._history_mcu and t_smp - self._history_mcu[-1][0] > 0.5:
                        # MCU 重启/时间戳大幅跳变：清旧序列防跨断层插值
                        self._history_mcu.clear()
                    if not self._history_mcu or t_smp > self._history_mcu[-1][0] + 1e-4:
                        self._history_mcu.append((t_smp, self._state))

    def state(self):
        if self.dry:
            self._dry_step(time.time())
        with self._lock:
            return self._state

    def state_at(self, host_stamp):
        """取离图像时间戳最近的 MCU 状态（解决高转速下用“当前状态”算绝对角带来的滞后）。"""
        if self.dry:
            return self.state()
        with self._lock:
            hist = list(self._history)
        if not hist:
            return self.state()
        return min(hist, key=lambda kv: abs(kv[0] - host_stamp))[1]

    def state_linear_at(self, host_stamp):
        """按图像时间戳在相邻两帧 0x81 编码器状态间做线性插值（角度 unwrap 处理跨 ±180°）。

        优先使用按 MCU 采样时刻映射的均匀时间轴 _history_mcu（避免 USB/串口批量收包把多个包压在同一
        主机 now 上导致插值斜率失真）；未攒够 5 个 MCU 样本时回退原 _history（与既有测试完全兼容）。
        state_at 保持最近邻语义不变；超出历史末端按末段斜率最多外推 25ms。
        """
        if self.dry:
            return self.state()
        with self._lock:
            hist = list(self._history_mcu) if len(self._history_mcu) >= 5 else list(self._history)
        if not hist:
            return self.state()
        return self._interp_hist_list(hist, host_stamp)

    @staticmethod
    def _interp_hist_list(hist, host_stamp):
        if len(hist) == 1 or host_stamp <= hist[0][0]:
            return hist[0][1] if host_stamp <= hist[0][0] else copy_extrap(hist[-2][0], hist[-2][1], hist[-1][0], hist[-1][1], host_stamp)
        if host_stamp >= hist[-1][0]:
            return copy_extrap(hist[-2][0], hist[-2][1], hist[-1][0], hist[-1][1], host_stamp)
        lo, hi = 0, len(hist) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if hist[mid][0] <= host_stamp:
                lo = mid
            else:
                hi = mid
        return _interp_states(hist[lo][0], hist[lo][1], hist[hi][0], hist[hi][1], host_stamp)

    def _dry_step(self, now):
        if self.last_cmd > 0 and now - self.last_cmd > 0.3:
            self.goal_y = self.goal_p = 0.0
            self.gy = self.gp = 0.0
            self.fault = 3
        dt = 0.01 if self.last_step < 0 else max(1e-3, min(0.1, now - self.last_step))
        self.last_step = now
        max_step = 300.0 * dt

        def step(cur, goal):
            d = max(-max_step, min(max_step, goal - cur))
            return cur + d

        self.gy = step(self.gy, self.goal_y)
        self.gp = step(self.gp, self.goal_p)
        status = 1 | (2 if now < self.firing_until else 0)
        if abs(self.gy - self.goal_y) <= 0.5 and abs(self.gp - self.goal_p) <= 0.5 and self.fault == 0:
            status |= 0x10
        raw_ms = int(now * 1000) & 0xFFFF
        unwrapped, rms = self.clock.push(raw_ms, now)
        with self._lock:
            self._state = GimbalState(True, self.gy, self.gp, status, self.fault,
                                      raw_ms, now, now, unwrapped, rms, self.seq)

    def reset_delta_baseline(self):
        """丢弃增量基线：下一帧带 RESYNC 以绝对目标（相对 0）重同步。"""
        self._have_last_abs = False
        self._last_abs_yaw = 0.0
        self._last_abs_pitch = 0.0

    def _mark_sent(self, yaw, pitch, now):
        self._last_tx_ok = now
        if self.angle_mode == "delta":
            self._last_abs_yaw = float(yaw)
            self._last_abs_pitch = float(pitch)
            self._have_last_abs = True

    def send(self, yaw, pitch, fire=False, flags=0, force=False):
        now = time.time()
        interval = 1.0 / max(1.0, self.send_hz)
        if not fire and not force and self.last_tx > 0 and now - self.last_tx < interval:
            self.dropped += 1
            return False
        self.last_tx = now
        # seq 只在写入成功后提交（2026-12-24：原来写前自增，EIO 时 tx_seq 继续涨而
        # sent 冻结，日志/trace 两套口径对不上）
        seq = (self.seq + 1) & 0xFF
        # 角度语义：入参始终是绝对目标角（度）；delta 模式下转换为相对上一帧指令的增量
        out_flags = int(flags) & 0xFF
        if self.angle_mode == "delta":
            gap = (now - self._last_tx_ok) if self._last_tx_ok > 0 else float("inf")
            if (not self._have_last_abs
                    or (self.delta_resync_s > 0.0 and gap > self.delta_resync_s)):
                # 首帧 / 停发超过重同步间隔：优先用 C 板当前反馈状态作基准，
                # 避免 C 板未实现 RESYNC 清零时把绝对目标叠加到旧累加器上。
                st_b = self._state
                # 2026-12-24：状态帧必须在本次打开/重连之后收到（否则是断线前的陈旧反馈，
                # C 板可能已看门狗回中，用它当基线会把旧目标差值当 Δ 发出去）
                fresh = (self._connected_at <= 0.0
                         or self._rx_stamp >= self._connected_at - 1e-6)
                if (not self._have_last_abs and st_b is not None
                        and getattr(st_b, "valid", False) and fresh
                        and getattr(st_b, "yaw_deg", None) is not None
                        and getattr(st_b, "pitch_deg", None) is not None):
                    base_y = float(st_b.yaw_deg)
                    base_p = float(st_b.pitch_deg)
                    # 载荷是相对当前状态的 Δ，不是相对 0 的绝对角，不置 RESYNC
                    # 2026-12-24: pitch 也必须用当前反馈作基线（原来 base_p=0，首帧会把
                    # pitch_cmd=23° 当 Δ 发出 = 0.401 rad，即识别到时甩出 0.4 rad 的来源）
                elif not self.dry and not fresh:
                    # 刚打开/重连，还没收到新的 0x81：丢弃本帧等状态帧到达，
                    # 不退回 base=0（C 板未实现 RESYNC 清零时会整段跳变）
                    raise SerialLinkError("等待串口状态帧，尚未完成增量基线同步")
                else:
                    base_y = base_p = 0.0
                    out_flags |= FLAG_DELTA_RESYNC
            else:
                base_y, base_p = self._last_abs_yaw, self._last_abs_pitch
            send_yaw = _wrap180(yaw - base_y)
            send_pitch = (pitch - base_p) * self.pitch_tx_scale
        else:
            send_yaw, send_pitch = float(yaw), float(pitch) * self.pitch_tx_scale
        if self.dry:
            if self.angle_mode == "delta":
                if out_flags & FLAG_DELTA_RESYNC:
                    self.goal_y = self.goal_p = 0.0
                # 模拟 C 板累加器：goal = goal + Δ（与绝对目标等价）
                self.goal_y = _wrap180(self.goal_y + send_yaw)
                # dry 模式模拟 C 板物理响应：线上 raw 被 C 板按 deg×1000 解包，
                # 乘 pitch_tx_scale 补偿后实际目标增量回到 host 度（= send_pitch / tx_scale）
                self.goal_p = self.goal_p + send_pitch / (self.pitch_tx_scale if self.pitch_tx_scale else 1.0)
            else:
                self.goal_y, self.goal_p = yaw, pitch
            self.last_cmd = now
            self.fault = 0
            if fire and not self.fire_last:
                self.firing_until = now + 0.04
                self.launches.append(now + 0.165)
            self.fire_last = fire
            self._dry_step(now)
            self._mark_sent(yaw, pitch, now)
            self.sent += 1
            return True
        # 入参为度（内部控制口径），协议层统一按弧度传；线上按哪个比例编码由 angle_unit 决定
        # rad：1e-4 rad/LSB（默认）；deg：0.01°/LSB（旧固件兼容）
        send_yaw_rad, send_pitch_rad = math.radians(send_yaw), math.radians(send_pitch)
        if self.protocol == "v15":
            frame = encode_target(send_yaw_rad, send_pitch_rad, fire, out_flags, seq,
                                  unit=self.angle_unit)
        else:
            frame = encode_target_v13(send_yaw_rad, send_pitch_rad, fire, out_flags, seq,
                                      unit=self.angle_unit)
        if self.double_send:
            frame = frame + frame
        ser = self.ser
        try:
            if ser is None:
                raise SerialLinkError("串口未打开")
            ser.write(frame)
        except Exception as e:
            # 2026-12-24：CH340 EIO（ttyUSB 重枚举/掉线）不再静默失败：
            # 尝试重连（换到新设备节点），成功则本帧丢弃并由下一帧用新状态重同步；
            # 无论成败都抛出，让 CommandSender 不把本帧计入 sent/不推进 _last_out。
            if not self.dry and self.reconnect:
                if self._reconnect(wait_s=self.reconnect_wait_s):
                    raise SerialLinkError(
                        f"串口已重连到 {self.device}，丢弃本帧等下一帧重同步（原错误: {type(e).__name__}: {e}）")
            raise
        self.seq = seq
        self._mark_sent(yaw, pitch, now)
        self.sent += 1
        return True

    def send_delta(self, dyaw_deg, dpitch_deg, fire=False, flags=0):
        """直接发送指定增量（度），不做上帧目标差值，用于视觉居中伺服（bumpless）。
        首帧用本次连接后收到的最新 0x81 反馈作基线（不盲发跳变）。"""
        if self.angle_mode == "delta" and not self._have_last_abs:
            with self._lock:
                st_b = self._state
                fresh = (self._connected_at <= 0.0
                         or self._rx_stamp >= self._connected_at - 1e-6)
                if (st_b is not None and getattr(st_b, "valid", False) and fresh
                        and getattr(st_b, "yaw_deg", None) is not None
                        and getattr(st_b, "pitch_deg", None) is not None):
                    self._last_abs_yaw = float(st_b.yaw_deg)
                    self._last_abs_pitch = float(st_b.pitch_deg)
                    self._have_last_abs = True
                else:
                    return False
        if self.angle_mode == "delta":
            with self._lock:
                ty = _wrap180(self._last_abs_yaw + float(dyaw_deg))
                tp = self._last_abs_pitch + float(dpitch_deg)
            return self.send(ty, tp, fire=fire, flags=flags, force=True)
        return self.send(float(dyaw_deg), float(dpitch_deg), fire=fire, flags=flags, force=True)

    def close(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=1)
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
