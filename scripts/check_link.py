#!/usr/bin/env python3
"""C 板（Astra v1.3）↔ 主机 USB-TTL 链路体检。

默认只被动监听 C 板 0x81 状态帧（14B 协议 AA55|CMD|SEQ|LEN=8|8B|FF），
不发任何目标帧、不驱动云台/发射；确认“能连上 + 能读通”后再用 --echo-state
发“回显当前状态”的目标帧（fire=0，目标=当前反馈角）验证主机→C 板方向。

下行 0x01 角度字段为增量 Δ（相对上一帧指令，C 板侧累加）；首帧带 flags bit3
（RESYNC=0x08）以 0 为基准重同步，同值保活发 Δ=0。

用法（在 Bruce 仓库根目录）：
  python3 scripts/check_link.py --list              # 列串口（by-id / VID:PID / 位置）
  python3 scripts/check_link.py                     # 被动监听 6 s（只读）
  python3 scripts/check_link.py --seconds 10
  python3 scripts/check_link.py --echo-state 3      # 先读 1s，再回显当前状态 3s
  python3 scripts/check_link.py --step-test         # 上档自瞄小步进：yaw +2° / pitch +1° 再回原位
                                                    # （验证 who-is-who 与方向符号；需清场、操作手在场）

退出码：0=PASS，1=FAIL，2=用法/打开失败。
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import statistics as S
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autoaim.protocol import (encode_target_v13, stream_parser_v13,  # noqa: E402
                              FLAG_DELTA_RESYNC)

HEADER = ("0x81 状态帧：AA 55 81 SEQ 08 | yaw(i16) pitch(i16) status u8 fault u8 mcu_ms u16 | FF"
          "  —— 角度单位见 --unit（默认 1e-4 rad/LSB；旧固件用 --unit deg 即 0.01°/LSB）；"
          " 下行 0x01 为增量 Δ（首帧 flags bit3=RESYNC，以 0 为基准发目标）")
# 线上角度单位（--unit 覆盖）：rad=1e-4 rad/LSB（新协议默认）；deg=0.01°/LSB（旧固件兼容）
_UNIT = "rad"
PINS_HINT = ("接线核对：C 板 USART6 TX=PG14 → USB-TTL RXD；RX=PG9 ← USB-TTL TXD；GND 共地；"
             "115200 8N1；模块 TXD/RXD 是交叉接法。")


def _byid():
    out = []
    for p in sorted(glob.glob("/dev/serial/by-id/*")):
        try:
            out.append((p, os.path.realpath(p)))
        except OSError:
            out.append((p, "?"))
    return out


def list_ports() -> int:
    print("== /dev/serial/by-id ==")
    b = _byid()
    if not b:
        print("  (空)")
    for p, real in b:
        print(f"  {p} -> {real}")
    print("== pyserial comports ==")
    try:
        from serial.tools import list_ports as lp
        cs = list(lp.comports())
    except Exception as e:  # pragma: no cover
        cs = []
        print("  list_ports 不可用:", e)
    if not cs:
        print("  (空)")
    for c in cs:
        print(f"  {c.device}  VID:PID={c.vid:04x}:{c.pid:04x}" if c.vid is not None
              else f"  {c.device}  VID:PID=?", end="")
        print(f"  {c.description}  {c.hwid}")
    print("== /dev/ttyUSB* /dev/ttyACM* ==")
    xs = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    print("  " + (" ".join(xs) if xs else "(空)"))
    if not b and not xs:
        print("\n未发现任何 USB 串口。检查：lsusb | grep -i -E '1a86|ch34|cp21|ftdi'；"
              "dmesg | tail；USB 线是否支持数据；重装后是否枚举成 ttyUSB1。")
    return 0


def resolve_port(arg: str) -> str | None:
    if arg and arg not in ("auto", "AUTO"):
        return arg
    for pat in ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*"):
        xs = sorted(glob.glob(pat))
        if xs:
            return xs[0]
    return None


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _stats(frames, t_start: float):
    """frames: [(mono_t, StateFrame)]。"""
    dur = frames[-1][0] - frames[0][0] if len(frames) > 1 else 0.0
    n = len(frames)
    hz = (n - 1) / dur if dur > 0 else 0.0
    # mcu_ms 解绕（u16）+ 帧间丢帧
    wraps = 0
    prev = None
    gaps = []
    mu0 = mu1 = None
    for t, st in frames:
        raw = int(st.mcu_ms) & 0xFFFF
        if prev is not None and raw < prev and (prev - raw) > 32768:
            wraps += 1
        u = wraps * 65536 + raw
        if mu0 is None:
            mu0 = u
        mu1 = u
        prev = raw
    for i in range(1, n):
        gaps.append((frames[i][1].mcu_ms - frames[i - 1][1].mcu_ms) & 0xFFFF
                    if (frames[i][1].mcu_ms - frames[i - 1][1].mcu_ms) & 0xFFFF < 32768
                    else 0)
    mcu_ms_per_s = ((mu1 - mu0) / dur) if (dur > 0 and mu0 is not None and mu1 is not None) else 0.0
    bursts = sum(1 for g in gaps if g > 25)
    big_gaps = sum(1 for g in gaps if g > 100)
    yaws = [math.degrees(st.yaw_rad) for _, st in frames]
    pitches = [math.degrees(st.pitch_rad) for _, st in frames]
    dy = [abs(_wrap(yaws[i] - yaws[i - 1])) for i in range(1, len(yaws))]
    dp = [abs(pitches[i] - pitches[i - 1]) for i in range(1, len(pitches))]
    return {
        "n": n, "dur": dur, "hz": hz, "mcu_ms_per_s": mcu_ms_per_s, "miss_gt25ms": bursts,
        "gaps_gt100ms": big_gaps,
        "yaw_med": S.median(yaws) if yaws else float("nan"),
        "pitch_med": S.median(pitches) if pitches else float("nan"),
        "yaw_std": S.pstdev(yaws) if len(yaws) > 1 else 0.0,
        "pitch_std": S.pstdev(pitches) if len(pitches) > 1 else 0.0,
        "dy_max": max(dy) if dy else 0.0, "dp_max": max(dp) if dp else 0.0,
    }


def _describe(frames) -> None:
    from collections import Counter
    c_status = Counter(int(st.status) for _, st in frames)
    c_fault = Counter(int(st.fault) for _, st in frames)
    print("  status 分布：" + ", ".join(f"0x{k:02x}×{v}" for k, v in c_status.most_common(6)))
    print("  fault  分布：" + ", ".join(f"{k}×{v}" for k, v in c_fault.most_common(6)))
    print("    bit 说明：status bit0=ready bit1=firing bit2=fault bit3=armed bit4=at_target；"
          "fault 0=none 3=comm_timeout")


def passive(ser, parser, seconds: float, label: str = "被动监听"):
    t0 = time.monotonic()
    raw_n = 0
    frames = []
    t_last_read = time.monotonic()
    while time.monotonic() - t0 < seconds:
        n_wait = getattr(ser, "in_waiting", 0) or 1
        try:
            data = ser.read(n_wait)
        except Exception as e:
            print(f"  读取异常: {e}")
            break
        if not data:
            time.sleep(0.001)
            continue
        raw_n += len(data)
        t_last_read = time.monotonic()
        for st in parser(data):
            frames.append((t_last_read, st))
    dur = time.monotonic() - t0
    print(f"\n== {label}: {seconds:.1f}s，共收 {raw_n} 字节（{raw_n / max(dur, 1e-3):.0f} B/s），"
          f"有效 0x81 帧 {len(frames)}")
    if frames:
        s = _stats(frames, t0)
        print(f"  帧率 {s['hz']:.1f} Hz（C 板状态周期 10ms，正常 ~50–100 Hz）；"
              f"mcu_ms 走时 {s['mcu_ms_per_s']:.0f} ms/s（正常≈1000）；"
              f"帧间隔>25ms {s['miss_gt25ms']} 次，>100ms {s['gaps_gt100ms']} 次")
        print(f"  yaw  中位 {s['yaw_med']:+.2f}° std {s['yaw_std']:.3f}° 单步max {s['dy_max']:.3f}°")
        print(f"  pitch 中位 {s['pitch_med']:+.2f}° std {s['pitch_std']:.3f}° 单步max {s['dp_max']:.3f}°")
        _describe(frames)
    return frames, raw_n



def _drive(ser, ty: float, tp: float, seconds: float, send_hz: float, double: bool,
           base=(0.0, 0.0), resync: bool = False):
    """按固定频率把累加目标推到 (ty, tp)（fire=0，增量协议），回收状态帧列表。

    base: 上一段结束时的绝对目标（C 板累加器末值）；首帧/停发后置 resync=True，
    首帧带 flags bit3 并以 (ty, tp) 作为相对 0 的 Δ。返回 (states, (ty, tp))。
    """
    parser = stream_parser_v13(_UNIT)
    states = []
    seq = int(time.time()) & 0xFF
    intv = 1.0 / max(1.0, send_hz)
    t_end = time.monotonic() + seconds
    next_t = time.monotonic()
    last_y, last_p = float(base[0]), float(base[1])
    first = True
    while time.monotonic() < t_end:
        now = time.monotonic()
        if now >= next_t:
            seq = (seq + 1) & 0xFF
            if first and resync:
                dy, dp, flags = float(ty), float(tp), FLAG_DELTA_RESYNC
            else:
                dy, dp, flags = _wrap(ty - last_y), tp - last_p, 0
            first = False
            last_y, last_p = float(ty), float(tp)
            fr = encode_target_v13(math.radians(dy), math.radians(dp), False, flags, seq,
                                   unit=_UNIT)
            if double:
                fr = fr + fr
            try:
                ser.write(fr)
            except Exception:
                pass
            next_t += intv
            if next_t < now - intv:
                next_t = now + intv
        n_wait = getattr(ser, "in_waiting", 0) or 1
        try:
            data = ser.read(n_wait)
        except Exception:
            data = b""
        if data:
            states.extend(parser(data))
        else:
            time.sleep(0.001)
    return states, (last_y, last_p)


def _tail_med(states, attr: str) -> float:
    """取尾段中位数，返回度（协议层属性为弧度）。"""
    xs = [math.degrees(getattr(st, attr)) for st in states[-max(1, len(states) // 4):]]
    return S.median(xs) if xs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description="C 板 ↔ USB-TTL 链路体检（默认被动只读，不发控制帧）")
    ap.add_argument("--port", default="auto", help="串口设备（默认 auto：优先 /dev/serial/by-id/*，其次 ttyUSB*/ttyACM*）")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--list", action="store_true", help="列出当前串口设备后退出")
    ap.add_argument("--seconds", type=float, default=6.0, help="被动监听秒数（默认 6）")
    ap.add_argument("--echo-state", type=float, default=0.0, metavar="SEC",
                    help="被动读数后，发“回显当前状态”的目标帧 SEC 秒（fire=0；仅两方向都验证时用）")
    ap.add_argument("--send-hz", type=float, default=60.0, help="回显测试发送频率（默认 60，同正式链路）")
    ap.add_argument("--no-double-send", action="store_true", help="回显测试不发双帧（默认双帧 28B，同 config）")
    ap.add_argument("--step-test", action="store_true",
                    help="上档自瞄小步进测试（yaw +2°/pitch +1° 后回原位，fire=0；验证通道与符号）")
    ap.add_argument("--step-yaw", type=float, default=2.0, help="yaw 步进角度（默认 +2°）")
    ap.add_argument("--step-pitch", type=float, default=1.0, help="pitch 步进角度（默认 +1°）")
    ap.add_argument("--unit", choices=("rad", "deg", "deg1000"), default="rad",
                    help="线上角度单位：rad=1e-4 rad/LSB（默认，新固件）；deg=0.01°/LSB（旧固件兼容）")
    a = ap.parse_args()
    global _UNIT
    _UNIT = a.unit

    if a.list:
        return list_ports()

    import serial
    port = resolve_port(a.port)
    if not port:
        print("FAIL: 未发现任何串口设备（/dev/serial/by-id/* 或 /dev/ttyUSB*/ttyACM* 均为空）。")
        print("  " + PINS_HINT)
        return 1
    print("使用串口:", port, f"(baud={a.baud})")
    for p in _byid():
        if p[1] == os.path.realpath(port):
            print(f"  by-id: {p[0]}")
    if not os.access(port, os.R_OK | os.W_OK):
        print(f"FAIL: 当前用户无权读写 {port}（检查 dialout 组 / ls -l）。")
        return 1

    try:
        ser = serial.Serial(port, a.baud, timeout=0.05)
    except Exception as e:
        print(f"FAIL: 打开 {port} 失败: {e}")
        print("  若被占用先停掉 live_simfire / follow_test（pgrep -af autoaim.live_）；"
              "若刚重插导致 ttyUSB 改号，用 --list 确认。")
        return 1
    try:
        try:
            ser.reset_input_buffer()
        except Exception:
            pass
        parser = stream_parser_v13(_UNIT)
        frames, raw_n = passive(ser, parser, a.seconds, "被动监听（只读，不发指令）")
        ok_rx = False
        if frames:
            s = _stats(frames, 0.0)
            ok_rx = (len(frames) >= 20 and s["hz"] >= 20.0
                     and 800.0 <= s["mcu_ms_per_s"] <= 1150.0
                     and s["gaps_gt100ms"] <= max(1, int(0.05 * len(frames))))
            if s["gaps_gt100ms"]:
                print(f"  ⚠ 出现 {s['gaps_gt100ms']} 次 >100ms 断流（检查 CH340/USB 接触/线长/供电）。")
            faults = {int(st.fault) for _, st in frames}
            note = ""
            if faults == {3}:
                note = ("  （fault 全为 3=comm_timeout：被动模式主机没发目标帧，属预期；"
                        "下一步用 --echo-state 验证下行与在线状态）")
            print("  判定 RX:", "PASS" if ok_rx else "FAIL", note)
        else:
            print("  判定 RX: FAIL —— 未解析到任何有效 0x81 帧。")
            if raw_n == 0:
                print("  → 一个字节都没收到。核对：" + PINS_HINT)
                print("    · USB-TTL 的 RXD 是否接在 C 板 PG14(TX)？模块供电/共地？")
                print("    · 是否接错 USART（本固件 miniPC 用 USART6：PG14/PG9）？")
                print("    · 换个 USB 口/线，或 lsusb 看模块是否被识别；dmesg | tail 看是否 ttyUSB1。")
            else:
                print(f"  → 收到 {raw_n} 字节但没有合法帧：检查波特率(115200 8N1)、是否 TX/RX 接反/半双工、"
                      "或收到的是别的固件协议（非 v13 14B）。")
                print("  可抓原始字节：stty -F " + port + " 115200 raw -echo; xxd -l 128 " + port)

        rc = 0 if ok_rx else 1

        if a.echo_state > 0:
            if not frames:
                print("\n跳过 --echo-state：RX 未读到状态，无法对齐当前目标。")
                return 2
            st0 = frames[-1][1]
            ty, tp = round(math.degrees(st0.yaw_rad), 2), round(math.degrees(st0.pitch_rad), 2)
            # 固件解析限位：yaw ±90、pitch -30..45（实际控制环更窄）；当前状态本身应在合法范围内
            ty = max(-89.0, min(89.0, ty))
            tp = max(-29.0, min(44.0, tp))
            print("\n== 回显测试：发送目标=当前反馈（fire=0，不请求武装） ==")
            print(f"  目标 yaw={ty:+.2f}° pitch={tp:+.2f}° 持续 {a.echo_state:.1f}s @ {a.send_hz:g}Hz"
                  f"{'' if a.no_double_send else '（双帧 28B）'}")
            print("  增量协议：首帧 flags bit3=RESYNC 发累计目标（相对 0），后续 Δ=0 保活。")
            print("  安全提示：目标=当前角度，云台应保持不动；若上档自瞄模式导致转动，立即 Ctrl-C 或停发。")
            seq = 0
            t_end = time.monotonic() + a.echo_state
            next_send = time.monotonic()
            intv = 1.0 / max(1.0, a.send_hz)
            echo_frames = []
            sent = 0
            tx_err = 0
            parser2 = stream_parser_v13(_UNIT)
            t_echo0 = time.monotonic()
            prev_y, prev_p = 0.0, 0.0
            first_tx = True
            while time.monotonic() < t_end:
                now = time.monotonic()
                if now >= next_send:
                    seq = (seq + 1) & 0xFF
                    if first_tx:
                        dy, dp, flags = ty, tp, FLAG_DELTA_RESYNC
                        first_tx = False
                    else:
                        dy, dp, flags = _wrap(ty - prev_y), tp - prev_p, 0
                    prev_y, prev_p = ty, tp
                    frame = encode_target_v13(math.radians(dy), math.radians(dp), False, flags, seq,
                                              unit=_UNIT)
                    if not a.no_double_send:
                        frame = frame + frame
                    try:
                        ser.write(frame)
                        sent += 1
                    except Exception:
                        tx_err += 1
                    next_send += intv
                    if next_send < now - intv:
                        next_send = now + intv
                n_wait = getattr(ser, "in_waiting", 0) or 1
                try:
                    data = ser.read(n_wait)
                except Exception:
                    data = b""
                if data:
                    for st in parser2(data):
                        echo_frames.append(st)
                else:
                    time.sleep(0.001)
            print(f"  已发目标帧 {sent}（{sent / max(a.echo_state, 1e-6):.1f} Hz），写失败 {tx_err}；"
                  f"期间收回状态帧 {len(echo_frames)}")
            if not echo_frames:
                print("  判定 TX/RX: FAIL —— 发目标帧期间没收到状态帧（固件未在跑/断流）。")
                return 1
            # 用第一帧到最后一帧看在线判据
            last_n = min(len(echo_frames), max(6, int(1.0 * a.send_hz)))
            tail = echo_frames[-last_n:]
            ready = sum(1 for st in tail if (int(st.status) & 0x01))
            fault0 = sum(1 for st in tail if int(st.fault) == 0)
            at = sum(1 for st in tail if (int(st.status) & 0x10))
            ey = [abs(_wrap(math.degrees(st.yaw_rad) - ty)) for st in tail]
            ep = [abs(math.degrees(st.pitch_rad) - tp) for st in tail]
            ey.sort(); ep.sort()
            print(f"  尾段 {len(tail)} 帧：ready(bit0) {ready}，fault=0 {fault0}，at_target(bit4) {at}")
            print(f"  尾段 |state−target| 中位：yaw {ey[len(ey)//2]:.3f}°  pitch {ep[len(ep)//2]:.3f}°"
                  f"（最大 yaw {ey[-1]:.2f}° pitch {ep[-1]:.2f}°）")
            ok_tx = ready >= max(1, int(0.5 * len(tail))) and fault0 >= max(1, int(0.5 * len(tail)))
            print("  判定 下行/在线:", "PASS" if ok_tx else "FAIL")
            ok_final = ok_tx
            if ok_tx:
                if at >= max(1, int(0.5 * len(tail))) and ey[len(ey)//2] <= 0.3 and ep[len(ep)//2] <= 0.3:
                    print("  判定 at_target/回显一致: PASS")
                else:
                    print("  判定 at_target/回显一致: WARN —— 在线已通但残差/到位位不满。"
                          "若此时非上档自瞄模式，pitch 由遥控器接管属正常；若期望回显，检查限位/符号/模式。")
            else:
                print("  → C 板收到帧才会 ready 且 fault 从 3 变 0；仍失败说明 PC→MCU 方向不通："
                      "检查 USB-TTL TXD→PG9(RX)、GND、波特率 115200、或 C 板未在跑/被别的程序占用。")
            rc = 0 if (ok_rx and ok_final) else 1

        if a.step_test:
            if not frames:
                print("\n跳过 --step-test：未读到状态帧。")
                return 2
            base = frames[-1][1]
            by, bp = math.degrees(base.yaw_rad), math.degrees(base.pitch_rad)
            sy, sp = float(a.step_yaw), float(a.step_pitch)
            ty1, tp1 = max(-89.0, min(89.0, by + sy)), max(-29.0, min(44.0, bp))
            ty2, tp2 = by, max(-29.0, min(44.0, bp + sp))
            print("\n== 小步进映射测试（fire=0；需左拨杆上档自瞄，清场/操作手在场） ==")
            print(f"  基准 state: yaw={by:+.2f}° pitch={bp:+.2f}°；"
                  f"先 yaw 指令 {ty1:+.2f}°（Δ{sy:+.2f}°）1.2s，再 pitch 指令 {tp2:+.2f}°（Δ{sp:+.2f}°）1.2s，再回原位 0.6s")
            print("  注意观察：指令 pitch 增大时枪管应【上抬】（固件约定上正下负）。3 秒后开始…", flush=True)
            for i in (3, 2, 1):
                print(f"  {i}…", flush=True)
                time.sleep(1.0)
            dbl = not a.no_double_send
            base = (0.0, 0.0)
            s1, base = _drive(ser, ty1, bp, 1.2, a.send_hz, dbl, base=base, resync=True)
            s2, base = _drive(ser, by, tp2, 1.2, a.send_hz, dbl, base=base)
            s3, base = _drive(ser, by, bp, 0.6, a.send_hz, dbl, base=base)
            if not s1 or not s2:
                print("  步进期间没收到状态帧：检查 C 板是否在跑 / 串口是否被抢占。")
                return 1
            y1 = _tail_med(s1, "yaw_rad"); p2 = _tail_med(s2, "pitch_rad")
            y3 = _tail_med(s3, "yaw_rad"); p3 = _tail_med(s3, "pitch_rad")
            dy = y1 - by; dp = p2 - bp
            print(f"  yaw 段尾 state yaw={y1:+.2f}° → Δ={dy:+.2f}°（指令 {sy:+.2f}°）")
            print(f"  pitch 段尾 state pitch={p2:+.2f}° → Δ={dp:+.2f}°（指令 {sp:+.2f}°）")
            print(f"  回原位尾 state yaw={y3:+.2f}° pitch={p3:+.2f}°（基准 {by:+.2f}/{bp:+.2f}）")
            ok_st = True
            for name, cmd, d, tol in (("yaw", sy, dy, 0.25), ("pitch", sp, dp, 0.25)):
                if abs(d) < tol * abs(cmd):
                    print(f"  {name}: WARN 未见跟随（Δ={d:+.2f}°）——左拨杆是否在上档自瞄(s0=状态2)？遥控是否接管？")
                    ok_st = False
                elif d * cmd < 0:
                    print(f"  {name}: FAIL 方向相反（指令 {cmd:+.2f}° → state Δ={d:+.2f}°）——上位机/固件符号或接线与英雄不一致！")
                    ok_st = False
                else:
                    print(f"  {name}: PASS 方向同号（Δ/指令={d / cmd:.2f}）")
            if sp != 0:
                print("  pitch 物理方向请人工确认：指令 +° 时枪管上抬=与英雄一致；若下压（即使 state Δ>0），"
                      "说明该机 pitch 正方向与上位机假设相反，需改 pnp/下发符号或核对编码器接线。")
            if not ok_st:
                rc = 1
        return rc
    finally:
        try:
            ser.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
