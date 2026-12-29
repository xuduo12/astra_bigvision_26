#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三态跟踪治理 + 误差自适应增益 + 旋转/移动分离预测 的离线回归（2026-12-25）。

覆盖：
1) TrackingGovernor：TRACK->COAST->LOST 转移、COAST 恢复无需重捕确认、
   LOST->TRACK 需连续 reacquire_frames 帧、just_reacquired 仅在 LOST->TRACK 置位、
   lead_scale / q_scale 映射、force_lost；
2) gain_scales：小/中/大误差三档（含 None 与边界）；
3) MotionPredictor 分离：
   - 纯自转（中心不动、残差 5°@6Hz）→ spin 活跃且 f≈6Hz、move lead≈0；
   - 纯平移（yaw 匀速 15°/s）→ move rate≈15°/s、spin lead≈0；
   - 静止 → spin/move 均不活跃、提前量为 0；
   - 合成（自转+平移）相干长度内回溯误差有界；
4) 协议比例安全阀 _check_serial_scale_guard：默认拒绝 0.17453/5.7296，--allow 放行；
5) 命令行默认：governor 开、coast 3 帧/0.12 s、重捕 3 帧、自适应增益开、分离预测开、ff=0.6；
6) plot_session.plot_prediction 能对含 pred 字段的 trace 生成图 3。

全部为离线数值/合成，不连接任何硬件，不启动相机/串口。
"""
from __future__ import annotations

import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog                                            # noqa: E402
from autoaim.track_governor import (TrackingGovernor, gain_scales,  # noqa: E402
                                    TRACK, COAST, LOST)
from autoaim.motion_prediction import MotionPredictor              # noqa: E402

LOG = None


def test_governor():
    g = TrackingGovernor(coast_frames=3, coast_s=0.12, reacquire_frames=3)
    assert g.state == TRACK
    t = 0.0
    for i in range(5):
        t += 0.015
        g.update(True, t)
    LOG.check("有观测保持 TRACK", g.state == TRACK and not g.just_reacquired)
    # 丢 1 帧 → COAST（前馈 0.6、q 0.5），不是 LOST
    t += 0.015
    g.update(False, t)
    LOG.check("丢 1 帧 -> COAST，前馈/过程噪声降档",
              g.state == COAST and abs(g.lead_scale() - 0.6) < 1e-9
              and abs(g.q_scale() - 0.5) < 1e-9)
    # COAST 中单帧恢复 → 直接 TRACK，且不 soft_reset
    t += 0.015
    g.update(True, t)
    LOG.check("COAST 单帧恢复 -> TRACK（不重捕确认、不 soft_reset）",
              g.state == TRACK and not g.just_reacquired)
    # 连续丢 4 帧 → LOST（>coast_frames=3）
    states = []
    for _ in range(4):
        t += 0.015
        g.update(False, t)
        states.append(g.state)
    LOG.check("连续丢 4 帧 -> LOST（冻结：前馈 0、q 0.3）",
              states[:3] == [COAST, COAST, COAST] and g.state == LOST
              and g.lead_scale() == 0.0 and abs(g.q_scale() - 0.3) < 1e-9,
              f"states={states} now={g.state}")
    # LOST 后单帧/两帧观测不够，必须连续 3 帧
    seq = []
    for _ in range(2):
        t += 0.015
        g.update(True, t)
        seq.append((g.state, g.just_reacquired))
    t += 0.015
    g.update(True, t)
    seq.append((g.state, g.just_reacquired))
    LOG.check("LOST 需连续 3 帧观测才回 TRACK（第 3 帧 just_reacquired=True）",
              seq == [(LOST, False), (LOST, False), (TRACK, True)], str(seq))
    # coast_s 超时（低帧率时帧数没超但时间超）
    g2 = TrackingGovernor(coast_frames=10, coast_s=0.12, reacquire_frames=3)
    t2 = 0.0
    g2.update(True, t2)
    for _ in range(3):
        t2 += 0.05
        g2.update(False, t2)
    LOG.check("丢检 3 帧但已过 0.15s > coast_s=0.12 -> LOST", g2.state == LOST)
    g2.force_lost()
    LOG.check("force_lost 后状态锁定 LOST、待重捕计数清零",
              g2.state == LOST and g2.hit_streak == 0 and not g2.just_reacquired)
    # 关闭 = 恒 TRACK / 1.0
    g3 = TrackingGovernor(enabled=False)
    g3.update(False, 0.0)
    LOG.check("governor 关闭时恒 TRACK 且前馈比例 1.0",
              g3.state == TRACK and g3.lead_scale() == 1.0 and g3.q_scale() == 1.0)


def test_gain():
    LOG.check("|e|<=0.6° 用原增益（小误差求稳）", gain_scales(0.3) == (1.0, 1.0))
    LOG.check("0.6<|e|<=3° 用中误差档", gain_scales(1.5) == (1.6, 2.0)
              and gain_scales(-2.9) == (1.6, 2.0))
    LOG.check("|e|>3° 用大误差档（重捕/换板放开步长）", gain_scales(8.0) == (2.1, 4.0))
    LOG.check("err=None 退化原增益", gain_scales(None) == (1.0, 1.0))
    LOG.check("边界 0.6 / 3.0 归入低一档",
              gain_scales(0.6) == (1.0, 1.0) and gain_scales(3.0) == (1.6, 2.0))


def _run_stream(fn, seconds=3.0, fps=67.0, noise=0.15, params=None, seed=7):
    mp = MotionPredictor(params)
    rnd = random.Random(seed)
    dt = 1.0 / fps
    rows = []
    t = 0.0
    while t < seconds:
        y, p, d = fn(t)
        y += rnd.gauss(0.0, noise)
        p += rnd.gauss(0.0, noise * 0.7)
        out = mp.update(y, p, d, t, 0.035, 0.035)
        rows.append((t, out))
        t += dt
    return rows


def test_prediction_separation():
    # 1) 纯自转：中心固定，残差 5°@6Hz
    rows = _run_stream(lambda t: (5.0 * math.sin(2 * math.pi * 6.0 * t), 0.0, 4.0))
    tail = rows[int(len(rows) * 0.5):]
    sp_act = sum(1 for _, o in tail if o.spin_active) / len(tail)
    freqs = sorted(o.spin_freq_hz for _, o in tail if o.spin_mode == "phase" and o.spin_freq_hz > 0)
    amps = sorted(o.spin_amp_deg for _, o in tail if o.spin_mode == "phase")
    mv_lead = max(abs(o.move_yaw_deg) for _, o in tail)
    LOG.check("纯自转：spin 相位拟合主导且识别到 ~6 Hz",
              sp_act > 0.9 and freqs and abs(freqs[len(freqs) // 2] - 6.0) <= 0.3
              and abs(amps[len(amps) // 2] - 5.0) <= 0.6,
              f"act={sp_act:.2f} f={freqs[len(freqs)//2] if freqs else None} amp={amps[len(amps)//2] if amps else None}")
    LOG.check("纯自转下 move 提前量≈0（不把自转当平移）", mv_lead < 0.35, f"max|move_y|={mv_lead:.3f}°")
    spin_lead_abs = sorted(abs(o.spin_yaw_deg) for _, o in tail)
    LOG.check("纯自转有非零 spin 提前量且被限幅在 ±3°",
              0.3 < spin_lead_abs[len(spin_lead_abs) // 2] <= 3.0 + 1e-6,
              f"median|spin_y|={spin_lead_abs[len(spin_lead_abs)//2]:.3f}°")
    # 2) 纯平移：yaw 匀速 15°/s
    rows = _run_stream(lambda t: (15.0 * t, 0.0, 4.0))
    tail = rows[int(len(rows) * 0.5):]
    rates = sorted(o.move_rate_yaw for _, o in tail)
    mv_act = sum(1 for _, o in tail if o.move_active) / len(tail)
    spin_lead = max(abs(o.spin_yaw_deg) for _, o in tail)
    LOG.check("纯平移：move 速率≈15°/s 且活跃（spin 不误报）",
              mv_act > 0.95 and abs(rates[len(rates) // 2] - 15.0) <= 1.0 and spin_lead < 0.3,
              f"rate={rates[len(rates)//2]:.2f} act={mv_act:.2f} spin_lead={spin_lead:.3f}")
    # 3) 静止
    rows = _run_stream(lambda t: (0.0, 0.0, 4.0))
    tail = rows[int(len(rows) * 0.5):]
    LOG.check("静止靶：spin/move 均不活跃、提前量≈0",
              all(not o.spin_active and not o.move_active for _, o in tail)
              and max(abs(o.move_yaw_deg) + abs(o.spin_yaw_deg) for _, o in tail) < 0.05)
    # 4) 合成：平移(1 m/s 横向) + 自转(5°@6Hz)，回溯误差有界
    def both(t):
        return (math.degrees(math.atan(1.0 * t / 4.0)) + 5.0 * math.sin(2 * math.pi * 6.0 * t), 2.0, 4.0)
    rows = _run_stream(both, seconds=4.0)
    tail = rows[int(len(rows) * 0.5):]
    ts = [t for t, _ in tail]
    e_spin, e_move = [], []
    for i, (t, o) in enumerate(tail):
        target = t + 0.035
        j = min(range(len(tail)), key=lambda k: abs(ts[k] - target))
        if abs(ts[j] - target) > 0.03:
            continue
        e_spin.append(o.spin_yaw_deg - (tail[j][1].resid_yaw - o.resid_yaw))
        e_move.append(o.move_yaw_deg - (tail[j][1].center_yaw - o.center_yaw))
    rms = lambda v: math.sqrt(sum(x * x for x in v) / len(v)) if v else 9.9
    LOG.check("合成运动：分离后回溯误差有界（spin RMS<3.5°, move RMS<1.0°）",
              rms(e_spin) < 3.5 and rms(e_move) < 1.0,
              f"spin_rms={rms(e_spin):.2f} move_rms={rms(e_move):.2f}")
    # 5) reset_spin 清相位（换板/丢检不把旧相位带到新目标）
    mp = MotionPredictor()
    for i in range(20):
        mp.update(5.0 * math.sin(2 * math.pi * 6.0 * i / 67.0), 0.0, 4.0, i / 67.0, 0.035, 0.035)
    before = mp.spin.active
    mp.reset_spin()
    LOG.check("reset_spin 清空相位拟合状态", before and not mp.spin.active and not mp.spin.buf)


def test_serial_guard():
    from autoaim.live_simfire import _check_serial_scale_guard
    ok = True
    try:
        _check_serial_scale_guard({"state_pitch_scale": 1.0, "pitch_tx_scale": 1.0}, False)
    except SystemExit:
        ok = False
    LOG.check("协议安全阀：scale=1.0/1.0 放行", ok)
    raised = False
    try:
        _check_serial_scale_guard({"state_pitch_scale": 0.1745329252,
                                   "pitch_tx_scale": 5.7295779513}, False)
    except SystemExit:
        raised = True
    LOG.check("协议安全阀：0.17453/5.7296 默认拒绝启动（封死 pitch 放大 5.73x 事故）", raised)
    allowed = True
    try:
        _check_serial_scale_guard({"state_pitch_scale": 0.1745329252,
                                   "pitch_tx_scale": 5.7295779513}, True)
    except SystemExit:
        allowed = False
    LOG.check("协议安全阀：显式 --allow-pitch-scale-comp 才放行", allowed)
    bad_nan = False
    try:
        _check_serial_scale_guard({"state_pitch_scale": "oops"}, False)
    except SystemExit:
        bad_nan = True
    LOG.check("协议安全阀：非数值/NaN 同样拒绝", bad_nan)


def test_cli_defaults():
    from autoaim.live_simfire import _build_parser
    a = _build_parser().parse_args([])
    LOG.check("CLI 默认：governor 开 / coast 3 帧 0.12s / 重捕 3 帧",
              a.governor and a.coast_frames == 3 and abs(a.coast_s - 0.12) < 1e-9
              and a.reacquire_frames == 3)
    LOG.check("CLI 默认：自适应增益开（0.6°/3.0°；kp 1.4/1.7；step 1.6/2.5 —— 2026-12-25 夜收敛档位防自激）",
              a.gain_adaptive and abs(a.gain_mid_err - 0.6) < 1e-9
              and abs(a.gain_far_err - 3.0) < 1e-9
              and abs(a.gain_mid_kp_scale - 1.4) < 1e-9 and abs(a.gain_far_kp_scale - 1.7) < 1e-9
              and abs(a.gain_mid_step_scale - 1.6) < 1e-9 and abs(a.gain_far_step_scale - 2.5) < 1e-9)
    LOG.check("CLI 默认：分离预测开 + 前馈 0.6；回退开关存在",
              a.pred_split and abs(a.pred_ff_scale - 0.6) < 1e-9
              and a.allow_pitch_scale_comp is False)
    a2 = _build_parser().parse_args(["--no-governor", "--no-pred-split",
                                     "--no-gain-adaptive", "--allow-pitch-scale-comp"])
    LOG.check("A/B 回退与放行开关可解析",
              (not a2.governor) and (not a2.pred_split) and (not a2.gain_adaptive)
              and a2.allow_pitch_scale_comp)


def test_plot_prediction():
    from scripts import plot_session as PS
    rows = [{"type": "meta", "trace_v": 2, "session_id": "t_gov"}]
    mp = MotionPredictor()
    for i in range(120):
        t = i / 67.0
        y = math.degrees(math.atan(1.0 * t / 4.0)) + 5.0 * math.sin(2 * math.pi * 6.0 * t)
        p = mp.update(y, 2.0, 4.0, t, 0.035, 0.035)
        rows.append({"type": "frame", "t": round(t, 4), "dets": 1,
                     "yaw_raw": y, "pitch_raw": 2.0, "state_yaw": y, "state_pitch": 2.0,
                     "yaw_cmd": y, "pitch_cmd": 2.0, "gov": TRACK,
                     "pred": {"move_y": p.move_yaw_deg, "move_p": p.move_pitch_deg,
                              "spin_y": p.spin_yaw_deg, "spin_p": p.spin_pitch_deg,
                              "move_ry": p.move_rate_yaw, "move_rp": p.move_rate_pitch,
                              "spin_ry": p.spin_rate_yaw, "spin_rp": p.spin_rate_pitch,
                              "ctr_y": p.center_yaw, "ctr_p": p.center_pitch,
                              "res_y": p.resid_yaw, "res_p": p.resid_pitch,
                              "dist_rate": p.dist_rate, "hy_s": p.horizon_y_s,
                              "hp_s": p.horizon_p_s, "spin_on": p.spin_active,
                              "spin_mode": p.spin_mode, "spin_hz": p.spin_freq_hz,
                              "spin_amp": p.spin_amp_deg, "spin_r2": p.spin_r2,
                              "move_on": p.move_active}})
    # 真实 trace 中 pred 只在 pose 有效的帧出现（miss 帧无 pred），
    # 回溯对齐必须用“帧下标 vs pts 子序列下标”分别处理（曾越界 IndexError）。
    for k in range(0, len(rows), 7):
        if k > 0 and isinstance(rows[k].get("pred"), dict):
            rows[k]["pred"] = None
    d = tempfile.mkdtemp(prefix="aa_predplot_")
    tr = os.path.join(d, "t.jsonl")
    with open(tr, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = os.path.join(d, "p3.png")
    meta, frames, shots = PS.load_trace(tr)
    PS.plot_prediction(meta, frames, out, "t_gov")
    ok = os.path.exists(out) and os.path.getsize(out) > 20000
    LOG.check("图 3：含 pred 字段的 trace 能生成预测指标图（两张面板+统计）", ok,
              f"size={os.path.getsize(out) if os.path.exists(out) else 0}")
    # 旧 trace（无 pred）也要出图并提示，不抛异常
    rows2 = [{"type": "frame", "t": i / 50.0, "dets": 1} for i in range(30)]
    tr2 = os.path.join(d, "old.jsonl")
    with open(tr2, "w", encoding="utf-8") as f:
        for r in rows2:
            f.write(json.dumps(r) + "\n")
    out2 = os.path.join(d, "p3_old.png")
    PS.plot_prediction({"session_id": "old"}, rows2, out2, "old")
    LOG.check("图 3：旧 trace（无 pred）降级出图并提示，不抛异常",
              os.path.exists(out2) and os.path.getsize(out2) > 10000)


def test_angle_unit_rad_physical():
    """2026-12-25 22:47 实测复核：C 板线角 = rad×1e-4（1 LSB=0.0057296°），不是 deg×1000。

    证据（trace follow_20261225_224709，deg1000 配置下）：
      t=13.03→13.79 目标像素 v 434.6→308.8px（fy=1301 → 相机真实俯仰变化 5.54°），
      同段 raw 状态只变 870 LSB：rad 解码=4.98°（吻合）、deg1000 解码=0.87°（差 6 倍）。
      且平衡点 raw≈11000 在 rad 口径=63°（旧 rad 跑机稳定命中同一姿态），deg1000 只显示 11°。
    把 deg1000 当物理单位会让下发增量×5.73、状态读数÷5.73：俯仰环增益 5.73 倍，顶到机械限位（抬头）。
    """
    import math as _m
    from autoaim import protocol as PR
    # 1) 协议层兼容开关本身没问题：deg1000 只做纯编解码
    LOG.check("protocol deg1000 编解码：10.9° → raw=10900 → 10.9°（仅兼容开关，非本机单位）",
              PR.angle_to_raw(_m.radians(10.9), "deg1000") == 10900
              and abs(_m.degrees(PR.raw_to_angle(10900, "deg1000")) - 10.9) < 1e-6)
    # 2) 物理单位判定：同一段真实运动（视觉测得 Δ俯仰 5.54°，raw 变化 870 LSB）
    dvis, draw = 5.54, 870
    d_rad = _m.degrees(draw * 1e-4)                 # rad×1e-4 解码（物理正确）
    d_deg1000 = _m.degrees(PR.raw_to_angle(draw, "deg1000"))
    LOG.check("单位判定：raw 870 LSB 对应真实俯仰 5.54°（rad 解码 4.98°≈真值，deg1000 仅 0.87°）",
              abs(d_rad - dvis) < 0.8 and abs(d_deg1000 - dvis) > 4.0,
              f"rad={d_rad:.2f}° deg1000={d_deg1000:.2f}° vis={dvis}°")
    # 3) rad 口径下“下发 1 host 度 → raw 174/175 → 状态回读 1°”，闭环增益=1
    raw_cmd = PR.angle_to_raw(_m.radians(2.0), "rad")
    back = _m.degrees(PR.raw_to_angle(raw_cmd, "rad"))
    LOG.check("rad 口径闭环增益=1：host 2° → raw 349 → 回读 1.999°",
              raw_cmd == 349 and abs(back - 2.0) < 0.01, f"raw={raw_cmd} back={back:.3f}°")
    # 4) v13 目标帧 rad：pitch 2° → raw=349（14B，AA55 开头 FF 结尾）
    frame = PR.encode_target_v13(0.0, _m.radians(2.0), False, 0, 1, unit="rad")
    raw_y, raw_p = struct.unpack_from("<hh", frame, 5)
    LOG.check("v13 目标帧 rad：2° → raw_pitch=349（14B，AA55 开头 FF 结尾）",
              raw_y == 0 and raw_p == 349 and len(frame) == 14
              and frame[:2] == b"\xAA\x55" and frame[-1] == 0xFF,
              f"len={len(frame)} raw_y={raw_y} raw_p={raw_p}")
    # 5) v13 状态帧 rad：raw_pitch=10908 → 62.5°（真机平衡点姿态），status=5/fault=5 透传
    st_frame = (b"\xAA\x55" + bytes([0x81, 1, 8])
                + struct.pack("<hhBBH", 1000, 10908, 5, 5, 123) + b"\xFF")
    stf = PR.decode_state_v13(st_frame, unit="rad")
    LOG.check("v13 状态帧 rad：raw_pitch=10908 → 62.5°（status=5/fault=5 透传）",
              stf is not None and abs(_m.degrees(stf.pitch_rad) - 62.5) < 0.05
              and stf.status == 5 and stf.fault == 5, f"stf={stf}")
    # 6) 配置必须回 rad；scale=1.0；主机 pitch 软限位不能截断 62.5° 平衡点
    import yaml as _y
    cfg = _y.safe_load(open(os.path.join(ROOT, "config", "competition_live.yaml"), encoding="utf-8"))
    ser = cfg["serial"]
    LOG.check("competition_live.yaml: angle_unit=rad 且 state/tx scale=1.0",
              ser.get("angle_unit") == "rad"
              and abs(float(ser.get("state_pitch_scale", 1.0)) - 1.0) < 1e-9
              and abs(float(ser.get("pitch_tx_scale", 1.0)) - 1.0) < 1e-9,
              f"unit={ser.get('angle_unit')} sps={ser.get('state_pitch_scale')} pts={ser.get('pitch_tx_scale')}")
    import re as _re
    _src = open(os.path.join(ROOT, "autoaim", "live_simfire.py"), encoding="utf-8").read()
    _m_lim = _re.search(r"^PITCH_SOFT_LIMIT_DEG\s*=\s*\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)", _src, _re.M)
    _lim = (float(_m_lim.group(1)), float(_m_lim.group(2))) if _m_lim else (0.0, 0.0)
    _m_ylim = _re.search(r"^YAW_SOFT_LIMIT_DEG\s*=\s*\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)", _src, _re.M)
    _ylim = (float(_m_ylim.group(1)), float(_m_ylim.group(2))) if _m_ylim else (0.0, 0.0)
    LOG.check("绝对角协议限幅：pitch 目标∈[18.3,73.4]°（机械[15.94,76.05]°内留余量，含平衡点 60.7~63°）；yaw∈[-48.1,45.8]°（机械[-50.06,47.86]°内）",
              abs(_lim[0] - 18.33) < 0.05 and abs(_lim[1] - 73.34) < 0.05
              and _lim[0] > 15.94 and _lim[1] < 76.05 and _lim[0] < 62.2 < _lim[1]
              and abs(_ylim[0] - (-48.13)) < 0.05 and abs(_ylim[1] - 45.84) < 0.05
              and _ylim[0] > -50.06 and _ylim[1] < 47.86,
              f"pitch={_lim} yaw={_ylim}")
    # 7) SerialLink 两种兼容开关都接受（dry_run，不碰串口）
    from autoaim.serial_link import SerialLink
    ok = True
    for u in ("rad", "deg1000"):
        try:
            lk = SerialLink({"dry_run": True, "protocol": "v13", "angle_unit": u, "send_hz": 100})
            lk.close()
        except Exception:
            ok = False
    LOG.check("SerialLink 接受 angle_unit=rad / deg1000", ok)


def test_pid_and_rotation_vs_move():
    """2026-12-25 用户实测两点：旋转被误判为移动 / 过冲呈阻尼振动需加 D（PID）。"""
    from autoaim.track_governor import damping_term
    d1, f1 = damping_term(2.0, 4.0, 0.7)      # 误差缩小（接近）→ D<0 刹车
    d2, f2 = damping_term(5.0, 3.0, 0.7)      # 误差扩大（目标跑开）→ D>0 助推
    d3, _ = damping_term(4.0, 4.0, 0.7)
    d4, _ = damping_term(50.0, 0.0, 0.7, limit=1.0)  # 单拍限幅
    LOG.check("PID D 项：误差缩小→负（刹车）、扩大→正（助推）、d(e)=0→0、限幅 ±1°",
              d1 < 0 and d2 > 0 and abs(d3) < 1e-9 and abs(d4) <= 1.0 + 1e-9,
              f"d1={d1:+.3f} d2={d2:+.3f} d3={d3:.3f} d4={d4:.2f}")
    LOG.check("D 项首拍/退出 TRACK（prev=None）输出 0 不踢",
              damping_term(3.0, None, 0.7) == (0.0, 0.0))

    # 旋转（单板 1.5 Hz = 540°/s）应识别为 spin，不应算 move
    rows = _run_stream(lambda t: (5.0 * math.sin(2 * math.pi * 1.5 * t), 0.0, 4.0), seconds=6.0)
    tail = rows[int(len(rows) * 0.55):]
    sp_act = sum(1 for _, o in tail if o.spin_active) / len(tail)
    mv_act = sum(1 for _, o in tail if o.move_active) / len(tail)
    freqs = sorted(o.spin_freq_hz for _, o in tail if o.spin_mode == "phase" and o.spin_freq_hz > 0)
    mlead = sorted(abs(o.move_yaw_deg) for _, o in tail)
    LOG.check("旋转（1.5 Hz 单板）判为 spin 不判 move：spin 活跃>90%、f≈1.5 Hz、|move lead| p95<0.10°",
              sp_act > 0.9 and freqs and abs(freqs[len(freqs) // 2] - 1.5) <= 0.1
              and mv_act < 0.35 and mlead[int(len(mlead) * 0.95)] < 0.10,
              f"spin={sp_act:.2f} move={mv_act:.2f} f={freqs[len(freqs)//2] if freqs else None} "
              f"moveLeadP95={mlead[int(len(mlead)*0.95)]:.3f}")

    # 平移（匀速 15°/s 线性扫过）应判为 move 不判 spin
    rows = _run_stream(lambda t: (15.0 * max(0.0, t - 0.5), 0.0, 4.0), seconds=4.0)
    tail = rows[int(len(rows) * 0.55):]
    sp_act = sum(1 for _, o in tail if o.spin_active) / len(tail)
    mv_act = sum(1 for _, o in tail if o.move_active) / len(tail)
    rates = sorted(o.move_rate_yaw for _, o in tail)
    LOG.check("平移（15°/s）判为 move 不判 spin：move 活跃>90%、速率≈15°/s、spin 活跃<10%",
              mv_act > 0.9 and abs(rates[len(rates) // 2] - 15.0) <= 1.0 and sp_act < 0.10,
              f"spin={sp_act:.2f} move={mv_act:.2f} rate={rates[len(rates)//2]:.2f}")

    # 慢速平移摆动 0.3 Hz 不应被当成旋转
    rows = _run_stream(lambda t: (12.0 * math.sin(2 * math.pi * 0.3 * t), 0.0, 4.0), seconds=8.0)
    tail = rows[int(len(rows) * 0.55):]
    sp_act = sum(1 for _, o in tail if o.spin_active) / len(tail)
    LOG.check("慢平移摆动 0.3 Hz 不被误判为 spin（活跃<15%，半周期拟合门限 0.92 周期）",
              sp_act < 0.15, f"spin={sp_act:.2f}")

    # PID 仿真：外环二阶/延迟对象，kp=0.294 + 延迟，D 项消除 20% 过冲
    def _sim(kd, kp=0.294, alpha=0.35, delay=1, ticks=160, target=10.0, lim=2.0):
        goals, g, p, e_prev, d_f, xs = [], 0.0, 0.0, None, 0.0, []
        for k in range(ticks):
            e = target - p
            d = 0.0
            if kd > 0 and e_prev is not None:
                d_f = 0.5 * d_f + 0.5 * (e - e_prev)
                d = max(-1.0, min(1.0, kd * d_f))
            e_prev = e
            g += max(-lim, min(lim, kp * e + d))
            goals.append(g)
            p += alpha * ((goals[k - delay] if k >= delay else 0.0) - p)
            xs.append(p)
        return (max(xs) - target) / target * 100.0
    _over0 = _sim(0.0); _over7 = _sim(0.7)
    LOG.check("PID 仿真：kp=0.294 + 1 拍延迟时，无 D 过冲>10%，加 D(0.7) 过冲≈0",
              _over0 > 10.0 and _over7 < 2.0, f"over_kd0={_over0:.1f}% over_kd0.7={_over7:.1f}%")
    # CLI 默认 center-kd=0.12（超前时间系数；旧 0.7 在 22Hz 下发+90ms 延时下 4.4Hz 自激，2026-12-25 实测）
    from autoaim.live_simfire import _build_parser
    a = _build_parser().parse_args([])
    LOG.check("CLI 默认 --center-kd=0.12 / --center-send-hz=100（PID 的 D；0 可回退纯 P 增量）",
              abs(a.center_kd - 0.12) < 1e-9 and abs(a.center_send_hz - 100.0) < 1e-9)


def main():
    global LOG
    LOG = TestLog("test_governor_prediction")
    test_governor()
    test_gain()
    test_prediction_separation()
    test_serial_guard()
    test_cli_defaults()
    test_plot_prediction()
    test_angle_unit_rad_physical()
    test_pid_and_rotation_vs_move()
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())
