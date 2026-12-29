"""HIL 故障注入与虚拟 MCU（教科书 10.3：I1–I8 八类注入 + 竞赛模式 fire 位审计）。

无硬件可复现：用 pty 虚拟串口跑真实 SerialLink 读线程/协议解析/看门狗；
VirtualMcu 在 pty 主机侧按 15B 协议回状态帧，并可按故障模式破坏链路。
"""
from __future__ import annotations
import math
import os
import pty
import random
import select
import threading
import time

from .protocol import (encode_state, encode_target, decode_target, decode_state, crc16,
                       stream_parser, FRAME_LEN, FLAG_DELTA_RESYNC)
from .gimbal_sim import GimbalSim, GimbalParams


def _wrap180(deg):
    return (float(deg) + 180.0) % 360.0 - 180.0

FAULTS = ("normal", "silence", "bad_crc", "truncated", "resync", "wrong_cmd",
          "garbage", "fault_bit", "no_ready", "stale", "wrap_ms")


class PtyPair:
    def __init__(self):
        self.master, self.slave = pty.openpty()
        self.slave_name = os.ttyname(self.slave)

    def close(self):
        for fd in (self.master, self.slave):
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class VirtualMcu:
    """pty 主机侧虚拟 MCU：读 0x01 目标帧 → 云台二阶模型 → 写 0x81 状态帧。"""

    def __init__(self, master_fd, fault="normal", start_ms=0, rate_hz=100.0,
                 gimbal_params=None, seed=0):
        self.fd = master_fd
        self.fault = fault
        self.start_ms = int(start_ms)
        self.period = 1.0 / float(rate_hz)
        self.sim = GimbalSim(gimbal_params or GimbalParams())
        self.rng = random.Random(seed)
        self._stop = threading.Event()
        self._th = None
        self.seq = 0
        self.t0 = 0.0
        self.ms = self.start_ms
        self.rx_targets = 0
        self.fire_targets = 0
        self.cmd_yaw = 0.0
        self.cmd_pitch = 0.0
        self._last_seq = -1
        self.rx_parse = self._make_parser()
        self._first_sent = False

    def _make_parser(self):
        buf = bytearray()

        def feed(data):
            nonlocal buf
            buf += data
            out = []
            while True:
                i = buf.find(b"\xAA\x55")
                if i < 0:
                    if len(buf) > 1:
                        del buf[:-1]
                    break
                if i > 0:
                    del buf[:i]
                if len(buf) < FRAME_LEN:
                    break
                d = decode_target(bytes(buf[:FRAME_LEN]))
                if d is not None:
                    out.append(d)
                    del buf[:FRAME_LEN]
                else:
                    del buf[:1]
            return out

        return feed

    def start(self):
        self.t0 = time.time()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def _loop(self):
        last = time.time()
        while not self._stop.is_set():
            now = time.time()
            # 1) 读主机发来的目标帧
            try:
                r, _, _ = select.select([self.fd], [], [], 0.002)
                if r:
                    data = os.read(self.fd, 4096)
                    for yaw_rad, pitch_rad, fire, flags, seq in self.rx_parse(data):
                        # 与 C 板增量协议一致：同 SEQ 重复帧（double_send 双写）只应用一次
                        if seq == self._last_seq:
                            continue
                        self._last_seq = seq
                        self.rx_targets += 1
                        # 协议帧为弧度增量；云台模型/角度内部用度；flags bit3=累加器清零重同步
                        if flags & FLAG_DELTA_RESYNC:
                            self.cmd_yaw = self.cmd_pitch = 0.0
                        self.cmd_yaw = _wrap180(self.cmd_yaw + math.degrees(yaw_rad))
                        self.cmd_pitch = self.cmd_pitch + math.degrees(pitch_rad)
                        if fire:
                            self.fire_targets += 1
            except OSError:
                break
            # 2) 云台模型推进
            dt = max(1e-3, min(0.05, now - last))
            last = now
            self.sim.command(self.cmd_yaw, self.cmd_pitch)
            yaw, pitch, status = self.sim.step(dt, now - self.t0)
            self.ms = (self.start_ms + int((now - self.t0) * 1000.0)) & 0xFFFF
            self.seq = (self.seq + 1) & 0xFF
            yaw_rad, pitch_rad = math.radians(yaw), math.radians(pitch)
            frame = encode_state(yaw_rad, pitch_rad, status, 0, self.ms, self.seq)
            # 3) 按故障模式写回
            f = self.fault
            if f == "silence":
                pass
            elif f == "stale":
                if not self._first_sent:
                    self._write(frame)
                    self._first_sent = True
            elif f == "bad_crc":
                self._write(frame[:-2] + bytes([frame[-2] ^ 0xFF, frame[-1] ^ 0xFF]))
            elif f == "truncated":
                self._write(frame[:7])
            elif f == "resync":
                self._write(frame[:7] + frame)
            elif f == "wrong_cmd":
                self._write(encode_target(yaw_rad, pitch_rad, False, 0, self.seq))
            elif f == "garbage":
                noise = bytes(self.rng.randrange(256) for _ in range(8)) + b"\xAA\x55\x81\x00"
                self._write(noise + frame)
            elif f == "fault_bit":
                self._write(encode_state(yaw_rad, pitch_rad, status, 3, self.ms, self.seq))
            elif f == "no_ready":
                self._write(encode_state(yaw_rad, pitch_rad, 0, 0, self.ms, self.seq))
            else:  # normal / wrap_ms
                self._write(frame)
            time.sleep(self.period)

    def _write(self, data):
        try:
            os.write(self.fd, data)
        except OSError:
            pass

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=1.0)


def pty_serial_cfg(slave_name):
    # VirtualMcu 模拟的是 15B CRC 协议（与 test_hil 一致），显式指定 v15
    return {"dry_run": False, "port": slave_name, "baud": 115200, "protocol": "v15"}
