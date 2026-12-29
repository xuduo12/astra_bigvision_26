"""C 板串口协议（v13 14B / v15 15B）：角度字段在线上为定点 int16，单位可切换。

帧布局：AA55|CMD|SEQ|LEN=8|8B payload|(CRC16 或 0xFF)。
- v13（Astra v1.3 协议 1，默认）：整帧 14B，无 CRC，帧尾 0xFF；
- v15（旧 gordon_gimbal_abs_v1）：整帧 15B，CRC16-CCITT-FALSE。
角度编码（2026-12-23 起默认弧度，unit="rad"）：
  int16 = round(rad / 1e-4)，即 1 LSB = 0.0001 rad ≈ 0.00573°；
  量程 ±3.2767 rad（约 ±187.7°），yaw 在 ±π 回绕、pitch 限幅在主机侧完成。
角度语义（2026-12-24 起默认增量，serial.angle_mode: delta）：
  下行 0x01 的 yaw/pitch 字段为「相对上一帧指令的增量 Δ」而不是绝对目标角；
  C 板侧累加：goal_yaw = wrap(goal_yaw + Δyaw)，goal_pitch += Δpitch。
  flags bit3（FLAG_DELTA_RESYNC=0x08）置位表示「先把累加目标清零，再应用本帧 Δ」，
  用于首帧/停发超时后的重同步（此时本帧 Δ 等于绝对目标角）；同值心跳 Δ=0 不漂移。
  兼容开关 serial.angle_mode: abs 可退回绝对目标角语义（旧固件）。
兼容旧固件（unit="deg"，1 LSB = 0.01°，与迁移前逐字节一致）：
  仅在新主机 + 未升级 C 板固件时作为过渡开关使用（config serial.angle_unit: deg）。
注意：主机内部控制/滤波/日志仍用度，仅在 SerialLink 进出串口时做
      degree ↔ radian 转换；协议层对外（入参/StateFrame）一律是弧度，
      unit 只决定“弧度换算成哪个定点比例上串口”，angle_mode 的差分在 SerialLink 做。
"""
from __future__ import annotations
import math
import struct
from dataclasses import dataclass

FRAME_LEN = 15
CMD_TARGET = 0x01
CMD_STATE = 0x81
# flags bit3：增量语义重同步（先把 C 板累加目标清零，再应用本帧 Δ；仅 angle_mode=delta 用）
FLAG_DELTA_RESYNC = 0x08

# 角度定点编码：1 LSB = 1e-4 rad（与旧 0.01° 同量级，分辨率约 0.00573°）
RAD_LSB = 1e-4
DEG_LSB = 0.01          # 旧固件比例：1 LSB = 0.01°，仅 unit="deg" 兼容模式
# 2026-12-25 实测（follow_20261225_222953）：C 板上下行 pitch/yaw 原始值 = 物理角(度)×1000，
# 即 0.001°/LSB（1 LSB=1e-3 deg），不是 rad×1e-4。用 rad 解码会把角度放大 5.7296×
# （10.9° 读成 62.5° → PnP/仿真对准全错、sim 0 命中）；发送侧也被 C 板按 ×1000 误读。
DEG1000_LSB = 0.001
ANGLE_UNITS = ("rad", "deg", "deg1000")
INT16_MIN = -32768
INT16_MAX = 32767


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def rad_to_i16(rad: float) -> int:
    """弧度 → int16 定点（1e-4 rad/LSB），四舍五入并饱和钳位。"""
    return max(INT16_MIN, min(INT16_MAX, int(round(float(rad) / RAD_LSB))))


def i16_to_rad(raw: int) -> float:
    """int16 定点 → 弧度。"""
    return int(raw) * RAD_LSB


def _check_unit(unit: str) -> str:
    if unit not in ANGLE_UNITS:
        raise ValueError(f"angle unit must be one of {ANGLE_UNITS}, got {unit!r}")
    return unit


def _deg_lsb(unit: str) -> float:
    return DEG1000_LSB if unit == "deg1000" else DEG_LSB


def angle_to_raw(rad: float, unit: str = "rad") -> int:
    """弧度 → 线上 int16 定点。rad: 1e-4 rad/LSB；deg: 0.01°/LSB（旧固件）；deg1000: 0.001°/LSB。"""
    _check_unit(unit)
    if unit in ("deg", "deg1000"):
        return max(INT16_MIN, min(INT16_MAX,
                   int(round(math.degrees(float(rad)) / _deg_lsb(unit)))))
    return rad_to_i16(rad)


def raw_to_angle(raw: int, unit: str = "rad") -> float:
    """线上 int16 定点 → 弧度（对外统一弧度；deg/deg1000 先按各自 °/LSB 还原再转弧度）。"""
    _check_unit(unit)
    if unit in ("deg", "deg1000"):
        return math.radians(int(raw) * _deg_lsb(unit))
    return i16_to_rad(raw)


def _frame(cmd: int, seq: int, payload: bytes) -> bytes:
    body = bytes([cmd, seq & 0xFF, len(payload)]) + payload
    return b"\xAA\x55" + body + struct.pack("<H", crc16(body))


def encode_target(yaw_rad: float, pitch_rad: float, fire: bool, flags: int, seq: int,
                  unit: str = "rad") -> bytes:
    payload = struct.pack("<hhBBH", angle_to_raw(yaw_rad, unit), angle_to_raw(pitch_rad, unit),
                          1 if fire else 0, flags & 0xFF, 0)
    return _frame(CMD_TARGET, seq, payload)


def encode_state(yaw_rad: float, pitch_rad: float, status: int, fault: int, mcu_ms: int,
                 seq: int = 0, unit: str = "rad") -> bytes:
    """MCU→主机状态帧（0x81，弧度）；供虚拟 MCU / pty 故障注入测试使用。"""
    payload = struct.pack("<hhBBH", angle_to_raw(yaw_rad, unit), angle_to_raw(pitch_rad, unit),
                          status & 0xFF, fault & 0xFF, int(mcu_ms) & 0xFFFF)
    return _frame(CMD_STATE, seq, payload)


@dataclass
class StateFrame:
    yaw_rad: float
    pitch_rad: float
    status: int
    fault: int
    mcu_ms: int
    seq: int = 0


def decode_state(frame: bytes, unit: str = "rad") -> StateFrame | None:
    if len(frame) != FRAME_LEN or frame[:2] != b"\xAA\x55":
        return None
    if frame[4] != 8 or frame[2] != CMD_STATE:
        return None
    if crc16(frame[2:13]) != struct.unpack("<H", frame[13:15])[0]:
        return None
    yaw, pitch, status, fault, mcu = struct.unpack("<hhBBH", frame[5:13])
    return StateFrame(raw_to_angle(yaw, unit), raw_to_angle(pitch, unit),
                      status, fault, mcu, frame[3])


def decode_target(frame: bytes, unit: str = "rad"):
    """解码 0x01 目标帧（审计/测试用）：返回 (yaw_rad, pitch_rad, fire, flags, seq) 或 None。"""
    if len(frame) != FRAME_LEN or frame[:2] != b"\xAA\x55":
        return None
    if frame[4] != 8 or frame[2] != CMD_TARGET:
        return None
    if crc16(frame[2:13]) != struct.unpack("<H", frame[13:15])[0]:
        return None
    yaw, pitch, fire, flags, _ = struct.unpack("<hhBBH", frame[5:13])
    return raw_to_angle(yaw, unit), raw_to_angle(pitch, unit), bool(fire), flags, frame[3]


def stream_parser(unit: str = "rad"):
    _check_unit(unit)
    buf = bytearray()

    def feed(data: bytes):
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
            cand = bytes(buf[:FRAME_LEN])
            st = decode_state(cand, unit)
            if st is not None:
                out.append(st)
                del buf[:FRAME_LEN]
            else:
                del buf[:1]
        return out

    return feed


# ====================== Astra v1.3 (firmware 2026-12) ======================
# 协议 1 平射：AA55 | CMD | SEQ | LEN=8 | 8B | 0xFF，整帧 14B，无 CRC。
FRAME_LEN_V13 = 14
TAIL_V13 = 0xFF
CMD_REVERSE = 0x02
CMD_REVERSE_STATE = 0x82


def encode_target_v13(yaw_rad, pitch_rad, fire, flags, seq, unit: str = "rad"):
    body = bytes([CMD_TARGET, seq & 0xFF, 8]) + struct.pack(
        "<hhBBH", angle_to_raw(yaw_rad, unit), angle_to_raw(pitch_rad, unit),
        1 if fire else 0, flags & 0xFF, 0)
    return b"\xAA\x55" + body + bytes([TAIL_V13])


def decode_state_v13(frame: bytes, unit: str = "rad"):
    if len(frame) != FRAME_LEN_V13 or frame[:2] != b"\xAA\x55":
        return None
    if frame[2] != CMD_STATE or frame[4] != 8 or frame[13] != TAIL_V13:
        return None
    yaw, pitch, status, fault, mcu = struct.unpack("<hhBBH", frame[5:13])
    # 2026-12-24: 之前漏填 frame[3]（SEQ），StateFrame.seq 恒为默认 0，导致日志/排查误判
    return StateFrame(raw_to_angle(yaw, unit), raw_to_angle(pitch, unit), status, fault, mcu,
                      frame[3])


def encode_reverse_v13(action, duration_ms, duty_permille, nonce, flags, seq):
    payload = struct.pack("<BHHBB", action & 0xFF, duration_ms & 0xFFFF,
                          duty_permille & 0xFFFF, nonce & 0xFF, flags & 0xFF) + b"\x00"
    body = bytes([CMD_REVERSE, seq & 0xFF, 8]) + payload
    return b"\xAA\x55" + body + bytes([TAIL_V13])


def decode_reverse_state_v13(frame: bytes):
    if len(frame) != FRAME_LEN_V13 or frame[:2] != b"\xAA\x55":
        return None
    if frame[2] != CMD_REVERSE_STATE or frame[4] != 8 or frame[13] != TAIL_V13:
        return None
    action, nonce, result, state = frame[5], frame[6], frame[7], frame[8]
    detail = struct.unpack("<H", frame[9:11])[0]
    return {"action": action, "nonce": nonce, "result": result, "state": state, "detail": detail}


def stream_parser_v13(unit: str = "rad"):
    _check_unit(unit)
    buf = bytearray()

    def feed(data: bytes):
        nonlocal buf
        buf += data
        out = []
        while True:
            i = buf.find(b"\xAA\x55")
            if i < 0:
                # 保留末尾单个 0xAA：可能是跨 read 边界的帧头首字节
                if len(buf) > 1:
                    del buf[:-1]
                break
            if i > 0:
                del buf[:i]
            if len(buf) < FRAME_LEN_V13:
                break
            f = bytes(buf[:FRAME_LEN_V13])
            st = decode_state_v13(f, unit)
            if st:
                out.append(st)
                del buf[:FRAME_LEN_V13]
                continue
            # 不是 v13（可能是 15B 或坏帧）：只丢 1 字节重新找头
            del buf[:1]
        return out
    return feed


def stream_parser_auto(unit: str = "rad"):
    """同时兼容 15B CRC 与 14B v1.3；优先 CRC15（校验更强）。"""
    _check_unit(unit)
    buf = bytearray()

    def feed(data: bytes):
        nonlocal buf
        buf += data
        out = []
        while True:
            i = buf.find(b"\xAA\x55")
            if i < 0:
                if len(buf) > 1:
                    buf.clear()
                break
            if i > 0:
                del buf[:i]
            if len(buf) >= FRAME_LEN:
                f15 = bytes(buf[:FRAME_LEN])
                st15 = decode_state(f15, unit)
                if st15:
                    out.append(st15)
                    del buf[:FRAME_LEN]
                    continue
            if len(buf) >= FRAME_LEN_V13:
                f13 = bytes(buf[:FRAME_LEN_V13])
                st13 = decode_state_v13(f13, unit)
                if st13:
                    out.append(st13)
                    del buf[:FRAME_LEN_V13]
                    continue
            if len(buf) < FRAME_LEN:
                break
            del buf[:1]
        return out
    return feed
