#!/usr/bin/env python3
"""真实栈命中率缺陷整改单测（config-gated，默认行为不变）。

覆盖 docs/analysis/league/REAL_STACK_FIXES.md 的三条修复：
  F1 `predictor.lead_mode`：full（默认/旧行为）vs tof（只含飞行时间，物理自洽）；
     - full 的 t_lead = pre_fire+launch_delay+t_tof，tof 的 t_lead = t_tof，差 = 0.287 s；
     - 1 m/s@3 m 动目标：full 过提前 0.287·ω ≈ 5.5°（≈288 mm @3 m）→ 脱靶；tof 预测脱靶 ≈ 0。
  F2 `pnp.gimbal_time`：proc（默认/旧行为）vs exp（曝光时刻 state_at；无历史回退 proc 且记事件）；
  F3 `fire.gate_mode`：firmware（默认/旧行为，at_target 0.1°）vs hit_window
     （预测 impact 脱靶量 ≤ 半板+弹丸半径）；安全门（enabled/armed/launcher/weak/过温/
     cooldown/MCU/新鲜度/heat_budget）在 hit_window 路径逐条保留。
外加：competition.yaml 旧默认不回归 + competition_live.yaml 显式启用开关 + fire 安全红线不变。

日志：tests/_log.py（AA_TEST_LOG_DIR 可重定向）。
"""
from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import yaml

from _log import TestLog
from autoaim.ballistics import Ballistics
from autoaim.pipeline import Pipeline, predict_hit_window, pnp_gimbal_state
from autoaim.predictor import Predictor, Track
from autoaim.safety import FireGate
from autoaim.serial_link import SerialLink
from autoaim.types import GimbalState

LOG = None


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def load(rel):
    return yaml.safe_load(open(os.path.join(ROOT, rel), encoding="utf-8"))


def make_ball():
    """与 competition_live.yaml 一致的 42 mm 弹道（pre_fire=0.122 + launch_delay=0.165）。"""
    return Ballistics(16.0, 0.0043965, 9.81, 0.165, pre_fire_s=0.122)


def live_like_cfg(distance=3.0):
    """competition_live.yaml（tof/exp/hit_window）换成本机可跑的合成源/dry 串口。"""
    cfg = copy.deepcopy(load("config/competition_live.yaml"))
    cfg["camera"]["driver"] = "synthetic"
    cfg["detector"]["backend"] = "threshold"
    cfg["detector"].update({"color": "red", "min_area": 80})
    cfg["serial"]["dry_run"] = True
    cfg["serial"].pop("port", None)
    cfg["pnp"]["yaw_sign"] = 1.0         # 合成相机用 +1 约定（实车 -1.0 不变）
    cfg["trajectory"]["synthetic_inject"] = True
    cfg["world"] = {"yaw_deg": 0.0, "distance_m": distance, "yaw_rate_dps": 0.0}
    return cfg


def moving_track(distance=3.0, v_perp=1.0):
    """1 m/s 横移目标在正前方的航迹（ω = v/d rad/s）。"""
    omega = math.degrees(v_perp / distance)
    return Track(valid=True, yaw_deg=0.0, pitch_deg=0.0, yaw_rate=omega, pitch_rate=0.0,
                 distance_m=distance, dist_rate=0.0, stamp=0.0)


# ---------------------------------------------------------------- F1 lead 口径
def test_f1_lead_mode():
    LOG.line("\n--- F1 predict.lead_mode：full vs tof ---")
    ball = make_ball()
    delay = ball.pre_fire_s + ball.delay
    tr = moving_track(3.0, 1.0)          # dist_rate=0 → 两种口径的飞行时间相同，只差固定延迟
    p_full = Predictor(ball)
    p_tof = Predictor(ball, lead_mode="tof")
    a_full, a_tof = p_full.solve(tr), p_tof.solve(tr)
    check("F1 默认 lead_mode=full（不传参保持旧行为）", p_full.lead_mode == "full", p_full.lead_mode)
    check("F1 tof 口径 t_lead_s = 飞行时间（不含开火延迟）",
          abs(a_tof.t_lead_s - a_tof.t_tof_s) < 1e-9 and a_tof.lead_mode == "tof",
          f"t_lead={a_tof.t_lead_s:.4f} t_tof={a_tof.t_tof_s:.4f}")
    check("F1 full 口径 t_lead_s = pre_fire+launch_delay+飞行时间",
          abs(a_full.t_lead_s - (delay + a_full.t_tof_s)) < 1e-9,
          f"t_lead={a_full.t_lead_s:.4f} delay={delay:.3f} t_tof={a_full.t_tof_s:.4f}")
    delta = a_full.t_lead_s - a_tof.t_lead_s
    check("F1 t_lead 差值 = pre_fire+launch_delay = 0.287 s",
          abs(delta - delay) < 1e-6 and abs(delta - 0.287) < 1e-6, f"Δ={delta:.6f} s")
    check("F1 t_impact_s 与 lead 口径无关（都是 0.287+t_tof 的完整账本）",
          abs(a_full.t_impact_s - (delay + a_full.t_tof_s)) < 1e-9
          and abs(a_tof.t_impact_s - (delay + a_tof.t_tof_s)) < 1e-9,
          f"impact(full/tof)={a_full.t_impact_s:.4f}/{a_tof.t_impact_s:.4f}")

    # 动目标：瞄准点 yaw 差异 = ω·(pre_fire+launch_delay)
    omega = tr.yaw_rate
    expect = omega * delay
    got = a_full.yaw_deg - a_tof.yaw_deg
    check("F1 1 m/s@3 m 动目标 full 比 tof 多提前 ω·0.287 ≈ 5.5°",
          abs(got - expect) < 1e-6 and 5.3 < got < 5.6,
          f"Δyaw={got:+.3f}° (ω={omega:.2f}°/s)")

    # 物理自洽性：稳态跟踪时编码器指向 ≈ 当前解算（云台在跟指令）；判据把它与
    # “目标 tof 后方向 + 弹道抬角”比较（开火延迟段云台与目标同步前移、D 项相消）：
    # 对 3 m、1 m/s 目标，tof 的预测 impact 脱靶 ≈ 0，full 的预测脱靶 = d·tan(ω·0.287)≈288 mm。
    ball_ = make_ball()
    half_w = 66.9 + 21.25
    half_h = 26.04 + 21.25
    # 用 aim 解算出膛时刻枪口方向（云台继续跟踪 → 出膛方向 = aim + ω·delay）
    st_tof = GimbalState(True, a_tof.yaw_deg, a_tof.pitch_deg, 1, 0, 0, 0.3, 0.3)
    hit_tof = predict_hit_window(tr, a_tof, st_tof, ball_, 66.9, 26.04, 21.25,
                                 scale=1.0, corr=(0.0, 0.0))
    st_full = GimbalState(True, a_full.yaw_deg, a_full.pitch_deg, 1, 0, 0, 0.3, 0.3)
    hit_full = predict_hit_window(tr, a_full, st_full, ball_, 66.9, 26.04, 21.25,
                                  scale=1.0, corr=(0.0, 0.0))
    check("F1 物理自洽：tof 的 impact 预测脱靶 ≈ 0 → 命中窗口内",
          hit_tof.valid and hit_tof.inside and abs(hit_tof.miss_w_mm) < 1.0,
          f"miss=({hit_tof.miss_w_mm:+.2f},{hit_tof.miss_h_mm:+.2f}) mm "
          f"window=({hit_tof.half_w_mm:.1f},{hit_tof.half_h_mm:.1f})")
    check("F1 物理自洽：full 的 impact 预测脱靶 = d·tan(ω·0.287) ≈ 288 mm → 命中窗口外",
          hit_full.valid and not hit_full.inside
          and abs(abs(hit_full.miss_w_mm) - 1000.0 * 3.0 * math.tan(math.radians(expect))) < 1.0,
          f"miss_w={hit_full.miss_w_mm:+.1f} mm (window±{hit_full.half_w_mm:.1f})")

    # 配置注入：live 配置 tof / 旧配置 full
    cfg_live = load("config/competition_live.yaml")
    p = Pipeline(live_like_cfg(), log_path="/tmp/aa_aimfix_lead.jsonl", mode="follow")
    check("F1 config 注入：competition_live.yaml → predictor.lead_mode=tof",
          cfg_live["predictor"].get("lead_mode") == "tof" and p.predictor.lead_mode == "tof",
          f"cfg={cfg_live['predictor'].get('lead_mode')} pipeline={p.predictor.lead_mode}")


# ---------------------------------------------------------------- F2 PnP 云台角时刻
def test_f2_pnp_gimbal_time():
    LOG.line("\n--- F2 pnp.gimbal_time：proc vs exp（曝光时刻 state_at）---")
    proc = GimbalState(True, 99.0, 9.0, 1, 0, 0, time.time(), time.time())
    t0 = 100.0
    st0 = GimbalState(True, 10.0, 1.0, 1, 0, 0, 0, t0, t0)
    st1 = GimbalState(True, 12.29, 1.0, 1, 0, 0, 0, t0 + 0.12, t0 + 0.12)

    link = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 25})
    link.dry = False                       # 模拟实车读线程：允许 state_at 查历史
    link._history = deque([(t0, st0), (t0 + 0.12, st1)], maxlen=300)

    gst, src, reason = pnp_gimbal_state(link, t0 + 0.002, proc, "proc")
    check("F2 proc（默认）：直接用处理时刻状态",
          src == "proc" and gst is proc, f"src={src} yaw={gst.yaw_deg}")

    gst, src, reason = pnp_gimbal_state(link, t0 + 0.002, proc, "exp", 0.25)
    check("F2 exp：取离曝光时刻最近的云台状态（10.0°@t0，而非处理时刻 99.0°）",
          src == "exp" and abs(gst.yaw_deg - 10.0) < 1e-9,
          f"src={src} yaw={gst.yaw_deg:.2f} reason={reason!r}")
    gst2, src2, _ = pnp_gimbal_state(link, t0 + 0.118, proc, "exp", 0.25)
    check("F2 exp：帧时刻靠近后一状态时取 12.29°（20 ms 内角差用得上）",
          src2 == "exp" and abs(gst2.yaw_deg - 12.29) < 1e-9, f"yaw={gst2.yaw_deg:.3f}")

    # 1 m/s@3 m（ω=19.1°/s）帧龄 120 ms：proc 与 exp 的目标角差 ≈ 2.29° ≈ 120 mm @3 m
    age_diff = abs(st1.yaw_deg - st0.yaw_deg)
    check("F2 帧龄 120 ms 的云台角差 = ω·帧龄 ≈ 2.29°（proc 会把它混进目标角）",
          abs(age_diff - 2.29) < 1e-6 and abs(math.tan(math.radians(age_diff)) * 3000.0 - 120.0) < 1.0,
          f"Δ={age_diff:.2f}° → {math.tan(math.radians(age_diff))*3000.0:.1f} mm @3 m")

    link2 = SerialLink({"dry_run": True})
    gst, src, reason = pnp_gimbal_state(link2, t0, proc, "exp", 0.25)
    check("F2 exp 无历史：回退 state() 且不崩（reason=no_history）",
          src == "proc_fallback" and reason == "no_history" and gst is proc,
          f"src={src} reason={reason}")
    gst, src, reason = pnp_gimbal_state(link, t0 + 2.0, proc, "exp", 0.25)
    check("F2 exp 历史样本超过 gimbal_max_age_s：回退 proc（reason=stale）",
          src == "proc_fallback" and reason.startswith("stale:"), f"src={src} reason={reason}")
    gst, src, reason = pnp_gimbal_state(object(), t0, proc, "exp", 0.25)
    check("F2 exp 对象无历史属性：回退 proc 且不崩（reason=no_history）",
          src == "proc_fallback" and reason == "no_history", f"src={src}")

    cfg_live = load("config/competition_live.yaml")
    cfg_live = live_like_cfg()
    p = Pipeline(cfg_live, fire=False, armed=False, mode="follow",
                 log_path="/tmp/aa_aimfix_gimbal.jsonl")
    check("F2 config 注入：competition_live.yaml → pnp.gimbal_time=exp",
          p.pnp_gimbal_time == "exp", p.pnp_gimbal_time)
    stats = p.run(1.2)
    ev = [json.loads(line) for line in
          open(os.path.splitext(p.log_path)[0] + ".events.jsonl", encoding="utf-8")]
    fallbacks = [r for r in ev if r.get("event") == "pnp_gimbal_fallback"]
    check("F2 实跑(dry 串口无历史)：exp 回退 proc 且只记一次事件，控制环不中断",
          stats["pnp_gimbal_fallback"] > 0 and len(fallbacks) == 1
          and stats["det_frames"] > 0,
          f"fallback={stats['pnp_gimbal_fallback']} events={len(fallbacks)} "
          f"det_frames={stats['det_frames']}")
    check("F2 exp 回退时仍走处理时刻角：pnp_gimbal_exp=0（有历史才计数）",
          stats["pnp_gimbal_exp"] == 0, f"exp={stats['pnp_gimbal_exp']}")


# ---------------------------------------------------------------- F3 命中窗口门控
def test_f3_hit_window():
    LOG.line("\n--- F3 fire.gate_mode：firmware vs hit_window（半板+弹丸半径）---")
    ball = make_ball()
    tr = moving_track(3.0, 1.0)          # ω=19.1°/s
    omega = tr.yaw_rate
    p_tof = Predictor(ball, lead_mode="tof")
    aim = p_tof.solve(tr)
    half_w_mm, half_h_mm = 66.9 + 21.25, 26.04 + 21.25

    # 跟踪滞后 0.3° → 15.7 mm（板内）；滞后 2.0° → 104.7 mm（脱靶）
    def _check(miss_deg, label):
        st = GimbalState(True, aim.yaw_deg + miss_deg, aim.pitch_deg, 1, 0, 0, 0.3, 0.3)
        return predict_hit_window(tr, aim, st, ball, 66.9, 26.04, 21.25, corr=(0.0, 0.0))

    hw_in = _check(0.3, "in")
    check("F3 预测脱靶 15.7 mm ≤ 半板+弹丸半径 88.2 mm → 允许开火（窗口内）",
          hw_in.inside and abs(hw_in.miss_w_mm - 15.7) < 0.5,
          f"miss={hw_in.miss_w_mm:+.1f}mm window={hw_in.half_w_mm:.1f}mm")
    hw_out = _check(2.0, "out")
    check("F3 预测脱靶 104.7 mm > 88.2 mm → 拒绝开火（窗口外）",
          (not hw_out.inside) and abs(hw_out.miss_w_mm - 104.7) < 0.5,
          f"miss={hw_out.miss_w_mm:+.1f}mm window={hw_out.half_w_mm:.1f}mm")

    # 判据数值：firmware at_target 0.1° 在 25 Hz 锯齿 rate×(0~40 ms) 下的发弹机会，
    # vs hit_window（1 m/s@3 m 锯齿最大 40 mm < 88 mm）。60 个均匀相位机会：
    max_lag = omega * 0.04                          # 0.764°
    firmware_ok = 0
    window_ok = 0
    for i in range(60):
        lag = max_lag * (i + 0.5) / 60.0            # 均匀相位锯齿
        if abs(lag) <= 0.1:                          # 固件 at_target 0.1°（pitch 轴无误差）
            firmware_ok += 1
        miss_mm = 3000.0 * math.tan(math.radians(lag))
        if abs(miss_mm) <= half_w_mm:
            window_ok += 1
    check("F3 60 个开火机会：firmware(at_target 0.1°)只放行 8 发（≈rate×40ms 锯齿不可达）",
          firmware_ok == 8, f"firmware={firmware_ok}/60, max锯齿={max_lag:.3f}°")
    check("F3 60 个开火机会：hit_window 放行 60 发（锯齿最大 40 mm < 88 mm）",
          window_ok == 60, f"hit_window={window_ok}/60")

    # FireGate.update_hit_window：窗口内允许、窗口外 not_settled
    cfg = {"heat_q0": 300, "heat_q2": 500, "cool_per_s": 100, "shot_heat": 100,
           "cooldown_s": 0.0, "quantize_10hz": True, "gate_mode": "hit_window"}
    g = FireGate(cfg)
    d = g.update_hit_window(0.0, True, True, True, True, True,
                            hw_in.miss_w_mm, hw_in.miss_h_mm, hw_in.half_w_mm, hw_in.half_h_mm)
    check("F3 FireGate：窗口内 + 安全门齐 → fire/ok",
          d.fire and d.reason == "ok" and d.gate_mode == "hit_window",
          f"{d.fire}/{d.reason} miss=({d.miss_w_mm:.1f},{d.miss_h_mm:.1f})")
    g2 = FireGate(cfg)
    d2 = g2.update_hit_window(0.0, True, True, True, True, True,
                              hw_out.miss_w_mm, hw_out.miss_h_mm,
                              hw_out.half_w_mm, hw_out.half_h_mm)
    check("F3 FireGate：窗口外 → not_settled（不发弹）",
          (not d2.fire) and d2.reason == "not_settled", f"{d2.fire}/{d2.reason}")

    # 安全门逐条保留（每项都压过命中窗口）
    def one(cfg_extra=None, **kw):
        c = dict(cfg)
        c.update(cfg_extra or {})
        gg = FireGate(c)
        if "heat" in kw:
            gg.inject_heat(kw.pop("heat"))
        args = dict(enabled=True, armed=True, mcu_ready=True, fresh=True, want_fire=True)
        if "shot_at" in kw:
            gg.last_shot_t = kw.pop("shot_at")
        args.update(kw)
        return gg.update_hit_window(0.0, args["enabled"], args["armed"], args["mcu_ready"],
                                    args["fresh"], args["want_fire"], 0.0, 0.0, 88.15, 47.29,
                                    weak=args.get("weak", False),
                                    launcher_ready=args.get("launcher_ready", True))
    doors = [
        ("enabled=False → disabled", one(enabled=False), "disabled"),
        ("armed=False → not_armed", one(armed=False), "not_armed"),
        ("launcher_ready=False → launcher_locked", one(launcher_ready=False), "launcher_locked"),
        ("weak → weak", one(weak=True), "weak"),
        ("permanent_overheat → permanent_overheat", one(heat=600), "permanent_overheat"),
        ("soft_overheat → soft_overheat", one(heat=350), "soft_overheat"),
        ("cooldown → cooldown", one(cfg_extra={"cooldown_s": 1.0}, shot_at=0.0), "cooldown"),
        ("mcu_ready=False → mcu_not_ready", one(mcu_ready=False), "mcu_not_ready"),
        ("fresh=False → feedback_stale", one(fresh=False), "feedback_stale"),
        ("want_fire=False → no_target", one(want_fire=False), "no_target"),
        ("heat_budget → heat_budget", one(heat=250), "heat_budget"),
    ]
    bad = [f"{label}:{d.reason}" for label, d, want in doors if d.fire or d.reason != want]
    check("F3 hit_window 路径保留全部安全门（11 项：enabled/armed/launcher/weak/过温×2/"
          "cooldown/MCU/新鲜度/无目标/热量预算）", not bad, "; ".join(bad) or "全部按序拒绝")

    # 10 Hz 量化冷却（与 C++/旧 update 相同，hit_window 只是换 aligned 判据）
    gq = FireGate(cfg)
    gq.inject_heat(100.0)
    gq.last_t = 0.0
    gq.tick(0.05)
    h1 = gq.heat
    gq.tick(0.10)
    check("F3 hit_window 不改变 10 Hz 量化冷却（+50 ms 不冷、+100 ms 冷 10 热量）",
          abs(h1 - 100.0) < 1e-6 and abs(gq.heat - 90.0) < 1e-6,
          f"h1={h1} h2={gq.heat}")

    # 配置注入 + 实跑：live-like（tof/exp/hit_window）+ 合成静止 3 m
    check("F3 config 注入：competition_live.yaml → fire.gate_mode=hit_window",
          load("config/competition_live.yaml")["fire"].get("gate_mode") == "hit_window")
    p = Pipeline(live_like_cfg(), fire=True, armed=True, mode="auto",
                 log_path="/tmp/aa_aimfix_hitwin.jsonl")
    stats = p.run(3.0)
    check("F3 实跑：安全门齐 + 窗口内 → 至少 1 发（settle 用 hit_window 判定）",
          stats["shots"] >= 1 and stats["hit_window_checks"] > 0
          and stats["hit_window_pass"] >= 3 and stats["settle_max"] >= 3,
          f"shots={stats['shots']} checks={stats['hit_window_checks']} "
          f"pass={stats['hit_window_pass']} settle_max={stats['settle_max']}")
    ev = [json.loads(line) for line in
          open(os.path.splitext(p.log_path)[0] + ".events.jsonl", encoding="utf-8")]
    fires = [r for r in ev if r.get("event") == "fire"]
    ok_fire = bool(fires) and all(
        r.get("gate_mode") == "hit_window" and r.get("lead_mode") == "tof"
        and abs(r.get("miss_w_mm", 1e9)) <= r.get("half_w_mm", 0.0) + 1e-6
        and abs(r.get("miss_h_mm", 1e9)) <= r.get("half_h_mm", 0.0) + 1e-6
        for r in fires)
    check("F3 fire 事件含 gate_mode/lead_mode/预测脱靶量，且每发都在窗口内",
          ok_fire, f"n={len(fires)} " +
          (f"miss=({fires[0]['miss_w_mm']},{fires[0]['miss_h_mm']})/"
           f"({fires[0]['half_w_mm']},{fires[0]['half_h_mm']})" if fires else ""))


# ---------------------------------------------------------------- 默认行为回归
def test_default_unchanged():
    LOG.line("\n--- 默认行为回归：competition.yaml 旧默认不变 + 安全红线不变 ---")
    dry = load("config/competition.yaml")
    live = load("config/competition_live.yaml")
    check("默认配置不含新开关（competition.yaml 保持旧默认）",
          "gate_mode" not in dry["fire"] and "gimbal_time" not in dry["pnp"]
          and "lead_mode" not in dry["predictor"],
          f"fire.gate_mode={dry['fire'].get('gate_mode')} "
          f"pnp.gimbal_time={dry['pnp'].get('gimbal_time')} "
          f"predictor.lead_mode={dry['predictor'].get('lead_mode')}")

    ball = make_ball()
    tr = moving_track(3.0, 1.0)
    a = Predictor(ball).solve(tr)
    check("默认 Predictor：lead_mode=full，t_lead 含 pre_fire+launch_delay（历史数值不变）",
          a.lead_mode == "full" and abs(a.t_lead_s - (0.287 + a.t_tof_s)) < 1e-9,
          f"t_lead={a.t_lead_s:.4f}")

    cfg = dry
    p = Pipeline(cfg, fire=False, armed=False, mode="follow",
                 log_path="/tmp/aa_aimfix_default.jsonl")
    check("默认 Pipeline：proc 云台角 / firmware 门控 / full 提前量（3 个开关均回退旧行为）",
          p.pnp_gimbal_time == "proc" and p.fire_gate_mode == "firmware"
          and p.predictor.lead_mode == "full",
          f"{p.pnp_gimbal_time}/{p.fire_gate_mode}/{p.predictor.lead_mode}")
    check("默认 Pipeline：FireGate 走历史 update() 路径（gate_mode=firmware）",
          p.gate.gate_mode == "firmware", p.gate.gate_mode)

    # 安全红线：fire.enabled 仍为 false；--fire/--armed/热量/新鲜度/冷却参数一字不改
    safe_keys = {"enabled": False, "heat_q0": 300, "heat_q2": 500, "cool_per_s": 100,
                 "shot_heat": 100, "sustain_s": 4.0, "feedback_fresh_s": 0.5,
                 "cooldown_s": 1.0, "quantize_10hz": True,
                 "pitch_tol_deg": 0.1, "yaw_tol_deg": 0.1}
    bad = {k: (live["fire"].get(k), v) for k, v in safe_keys.items()
           if live["fire"].get(k) != v}
    check("安全红线：competition_live.yaml fire.enabled=false 且 --fire/--armed/看门狗相关参数"
          "一字节未改", not bad, f"bad={bad}")

    # live 开关只有三处新增（不覆盖其它默认值）
    live_keys = (live["fire"].get("gate_mode"), live["pnp"].get("gimbal_time"),
                 live["predictor"].get("lead_mode"))
    check("competition_live.yaml 显式启用 tof/exp/hit_window（且 fire.enabled=false）",
          live_keys == ("hit_window", "exp", "tof") and live["fire"]["enabled"] is False,
          f"{live_keys} enabled={live['fire']['enabled']}")

    # 未 armed / fire.enabled=false 时 hit_window 也不发弹（安全门优先级高于窗口）
    p2 = Pipeline(live_like_cfg(), fire=False, armed=False, mode="auto",
                  log_path="/tmp/aa_aimfix_safe.jsonl")
    s2 = p2.run(1.2)
    check("安全回归：hit_window 开启但未 --fire/--armed → 0 发", s2["shots"] == 0, str(s2["shots"]))
    p3 = Pipeline(live_like_cfg(), fire=True, armed=True, mode="follow",
                  log_path="/tmp/aa_aimfix_follow.jsonl")
    s3 = p3.run(1.2)
    check("安全回归：follow 模式（hit_window 开启）→ 0 发，原因码 follow_mode",
          s3["shots"] == 0 and any(r.reason == "follow_mode" for r in p3.trace),
          f"shots={s3['shots']}")


def main():
    global LOG
    LOG = TestLog("test_aim_fixes")
    test_f1_lead_mode()
    test_f2_pnp_gimbal_time()
    test_f3_hit_window()
    test_default_unchanged()
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())
