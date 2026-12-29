#!/usr/bin/env python3
"""HIL 故障注入测试（教科书 10.3）：I1–I8 八类各 ≥20 次 + 竞赛模式 fire 位审计。

走真实 pty 虚拟串口 + SerialLink 读线程 + 15B 协议；每次迭代结果写日志 JSONL。
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import yaml
from _log import TestLog
from autoaim.serial_link import SerialLink
from autoaim.hil import PtyPair, VirtualMcu, pty_serial_cfg
from autoaim.safety import FireGate

LOG = None
N_ITER = 20


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def run_fault(mode, wait_s=0.12):
    if mode == "wrap_ms":
        wait_s = 0.28
    """单次故障注入：返回 (ok, detail, metrics)。"""
    with PtyPair() as pp:
        mcu = VirtualMcu(pp.master, fault=mode, start_ms=65400 if mode == "wrap_ms" else 0)
        mcu.start()
        link = SerialLink(pty_serial_cfg(pp.slave_name)).open()
        try:
            if mode == "normal":
                # delta 模式要求先收到当前 C 板状态帧才允许首帧发送（防把绝对目标当 Δ 累加）；
                # 虚拟 MCU 启动与主机 open() 存在竞态，这里等状态帧到达再发，避免测试自身抖动。
                _t0 = time.time()
                while time.time() - _t0 < 0.5 and link.state().t_recv <= 0.0:
                    time.sleep(0.01)
                link.send(5.0, 1.0, False, 0)
            time.sleep(wait_s)
            if mode == "normal":
                time.sleep(0.08)
            st = link.state()
            if mode == "normal":
                ok = st.valid and st.ready and abs(st.yaw_deg - 5.0) < 0.6 and abs(st.pitch_deg - 1.0) < 0.6
                detail = f"yaw={st.yaw_deg:.2f} pitch={st.pitch_deg:.2f} rx={link.rx_frames}"
            elif mode == "silence":
                ok = (not st.valid) and link.rx_frames == 0
                detail = f"valid={st.valid} rx={link.rx_frames}"
            elif mode == "bad_crc":
                ok = (not st.valid) and link.rx_frames == 0
                detail = f"valid={st.valid} rx={link.rx_frames}"
            elif mode == "truncated":
                ok = (not st.valid) and link.rx_frames == 0
                detail = f"valid={st.valid} rx={link.rx_frames}"
            elif mode == "resync":
                ok = st.valid and link.rx_frames >= 1
                detail = f"rx={link.rx_frames}"
            elif mode == "wrong_cmd":
                ok = (not st.valid) and link.rx_frames == 0
                detail = f"valid={st.valid} rx={link.rx_frames}"
            elif mode == "garbage":
                ok = st.valid and link.rx_frames >= 1
                detail = f"rx={link.rx_frames}"
            elif mode == "fault_bit":
                g = FireGate({"heat_q0": 300, "heat_q2": 500, "cool_per_s": 100, "shot_heat": 100,
                              "cooldown_s": 0.0})
                d = g.update(time.time(), True, True, True, st.ready, True, True)
                ok = st.valid and (not st.ready) and (not d.fire) and d.reason == "mcu_not_ready"
                detail = f"ready={st.ready} reason={d.reason}"
            elif mode == "no_ready":
                g = FireGate({"heat_q0": 300, "heat_q2": 500, "cool_per_s": 100, "shot_heat": 100,
                              "cooldown_s": 0.0})
                d = g.update(time.time(), True, True, True, st.ready, True, True)
                ok = st.valid and (not st.ready) and (not d.fire) and d.reason == "mcu_not_ready"
                detail = f"ready={st.ready} reason={d.reason}"
            elif mode == "stale":
                time.sleep(0.45)
                st = link.state()
                age = time.time() - st.t_recv
                g = FireGate({"heat_q0": 300, "heat_q2": 500, "cool_per_s": 100, "shot_heat": 100,
                              "cooldown_s": 0.0, "feedback_fresh_s": 0.5})
                fresh = age <= g.fresh_s
                d = g.update(time.time(), True, True, True, st.ready, fresh, True)
                ok = st.valid and (age > 0.5) and (not fresh) and (not d.fire) and d.reason == "feedback_stale"
                detail = f"age={age:.2f}s reason={d.reason}"
            elif mode == "wrap_ms":
                ok = (st.valid and link.clock.wraps >= 1
                      and st.mcu_ms_unwrapped > 65536 and link.clock.rms_ms < 20.0)
                detail = f"wraps={link.clock.wraps} unwrapped={st.mcu_ms_unwrapped} rms={link.clock.rms_ms:.2f}"
            else:
                ok, detail = False, "unknown mode"
            return ok, detail, {"rx_frames": link.rx_frames, "rx_errors": link.rx_errors}
        finally:
            link.close()
            mcu.stop()


def run_competition_audit():
    """竞赛模式（fire 关闭）经 pty 跑 1.2 s：审计目标帧 fire 位必须恒 0。"""
    from autoaim.pipeline import Pipeline
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "competition.yaml"), encoding="utf-8"))
    with PtyPair() as pp:
        mcu = VirtualMcu(pp.master, fault="normal")
        mcu.start()
        cfg = dict(cfg)
        cfg["serial"] = pty_serial_cfg(pp.slave_name)
        cfg["logging"] = {"health_every_s": 1.0, "trace_every": 5,
                          "ballistics_ledger": os.path.join(ROOT, "build", "hil_audit_ledger.jsonl"),
                          "events": os.path.join(ROOT, "build", "hil_audit.events.jsonl")}
        p = Pipeline(cfg, fire=False, armed=False,
                     log_path=os.path.join(ROOT, "build", "hil_audit_trace.jsonl"))
        st = p.run(1.2)
        mcu.stop()
    ok = (mcu.rx_targets >= 20 and mcu.fire_targets == 0 and st["shots"] == 0)
    return ok, f"target_frames={mcu.rx_targets} fire_bits={mcu.fire_targets} shots={st['shots']}"


def main():
    global LOG
    LOG = TestLog("test_hil")
    # I1–I8 映射到 10 种链路故障模式，各 20 次
    modes = [
        ("I1 断流/无状态帧", "silence"),
        ("I2 CRC 错误", "bad_crc"),
        ("I3 截断半帧", "truncated"),
        ("I3b 截断后恢复同步", "resync"),
        ("I4 错误 CMD 帧", "wrong_cmd"),
        ("I5 垃圾字节夹带", "garbage"),
        ("I6 状态 fault 位", "fault_bit"),
        ("I7 ready 位缺失", "no_ready"),
        ("I8 反馈过期（>0.5 s）", "stale"),
        ("I8b mcu_ms u16 回绕", "wrap_ms"),
        ("基准：正常链路跟随", "normal"),
    ]
    for label, mode in modes:
        fails = 0
        last_detail = ""
        for i in range(N_ITER):
            ok, detail, m = run_fault(mode)
            if not ok:
                fails += 1
            last_detail = detail
            LOG.event("hil_iter", mode=mode, i=i, ok=ok, detail=detail, **m)
        check(f"HIL {label} ×{N_ITER} 全通过", fails == 0,
              f"fails={fails}/{N_ITER} last={last_detail}")
    ok, detail = run_competition_audit()
    check("竞赛模式 fire 位审计：目标帧 fire=0 且 0 发", ok, detail)
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())
