#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sim-only 核对工具（P0-2）：真实发弹事件（C 板 fire feedback）驱动的逐发回放。

用途（Bruce 上，仓库根目录）：
  /opt/autoaim-gpu-venv/bin/python tools/sim_replay_check.py --selftest
  /opt/autoaim-gpu-venv/bin/python tools/sim_replay_check.py \
      --trace /tmp/xxx_trace.jsonl [--fire-events /path/fire_events.jsonl] [--out out.json]

做什么
------
1. 读 trace（`type=meta/frame/shot`）与真实 `fire_events.jsonl`：
   - 发弹时刻取 C 板反馈边沿 `fire_fb_on`/`fire_fb_off`（文件里没有 fb_on 时回退到
     trace frame 的 `status & 2` 边沿，与 capture_recorder._extract_trace_fire 同规则）；
   - `fire_cmd_on/off`（或 `fire_cmd` 采样）单独统计，不参与判定时刻。
2. 发弹瞬间的云台指向取 trace 中最近一帧的真实反馈 `state_yaw`/`state_pitch`
   （回退 `yaw_cmd`/`pitch_cmd`），俯仰按 `sim_pitch_level_deg - pitch` 转为仰角。
3. 几何/相位：距离、方位取 trace 观测中位数（可用 --distance/--azimuth 覆盖），
   运动用 `SimFireEngine.anchor_motion(观测序列)` 锚定到真实靶姿态（与 P0-3 同一实现）。
4. 逐发调用 `replay_shot()`（真实发弹时刻 + 真实云台指向直接判定，绕开冷却/量化/solve 覆写）。
5. 空推（连续 `fb_on` 中间无 `fb_off`，或脉宽 < --dry-push-min-pulse-s）单列计数，
   不计入命中率分母。

不读取也不修改任何 live 文件；产出全部为 sim 数值。
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import statistics
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autoaim.simfire import SimFireConfig, SimFireEngine  # noqa: E402

DEF_PITCH_LEVEL = 61.9
DEF_MUZZLE_FWD = 0.155
DEF_MUZZLE_UP = 0.10
DEF_MAX_FRAME_GAP = 0.25
DEF_DRY_PUSH_PULSE = 0.05
DEF_OBS_PAD_S = 8.0
DEF_OBS_PRE_S = 2.0      # 逐发局部锚定窗口 half-width 秒（发弹前后各 pre 秒）；覆盖 >=6 个板周期
DEF_NATIVE_MATCH_S = 0.6
# 方位锚点：优先取静止段（ag_mode=static）yaw_raw 中位——旋转段云台含提前量，
# 会把全局中位整体拉偏（021209：全局 8.24° vs 静止 3.70°），污染静止发次几何。
DEF_STATIC_ANCHOR_MIN = 20
# P0-1：003643 静态段（t=5..85s 每 20 帧，290 样本；v0=12/k=0.0047718，
# cfg distance=3.253/azimuth=5.38 取 trace 观测中位）实测云台指向回放：
# level=61.9 时 v_mm 中位 -253.8，66.8 时 +1.2 → 零点约 66.78，基准差 +4.9°。
DEF_PITCH_BIAS_DEG = 4.9
# P2-e：发弹事件时刻相对“真实出膛时刻”的系统偏置（秒，负=事件偏晚，需回拨）。
# 默认 0（不改变既有行为）；视觉目视标注帧取的是弹丸已进入可辨位置的帧，晚于出膛，
# 由会话级配置显式给出（config/sim_reality_sessions.json: visual_fire_time_bias_s）。
DEF_FIRE_TIME_BIAS_S = 0.0


# P2-g：回放默认（兜底）弹道口径 = 实弹标定 12.0/0.0047718，仅当 CLI 与会话/trace meta 均未给出口径时使用。
# 优先级：--v0/--k-drag > 会话 sim_ballistics > meta.simfire.v0/k_drag > 本兜底。
# 与 SimFireConfig 独立运行默认（simfire_ballistics.json v0=16.0，绑定 tests/test_simfire.py 3b）分离，
# 切回放兜底不改 simfire 默认，3b 不受影响。数值单一来源：config/simfire_ballistics.json replay_v0/replay_k_drag。
_DEF_REPLAY_V0 = 12.0
_DEF_REPLAY_K_DRAG = 0.0047718


def _replay_ballistics_defaults():
    v0, k, src = _DEF_REPLAY_V0, _DEF_REPLAY_K_DRAG, "builtin-real-ballistics"
    try:
        with open(os.path.join(ROOT, "config", "simfire_ballistics.json"), encoding="utf-8") as fh:
            raw = json.load(fh)
        if _f(raw.get("replay_v0")) is not None:
            v0 = float(raw["replay_v0"])
        if _f(raw.get("replay_k_drag")) is not None:
            k = float(raw["replay_k_drag"])
        src = "config/simfire_ballistics.json"
    except Exception:
        pass
    return v0, k, src


def _f(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _argv_val(argv, flag):
    """从 meta.argv 取 --flag value / --flag=value。"""
    if not argv:
        return None
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if isinstance(a, str) and a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def _median(vals):
    v = [float(x) for x in vals if x is not None]
    return float(statistics.median(v)) if v else None


# --------------------------------------------------------------------------- trace
def load_trace(path):
    meta = {}
    frames = []
    native_shots = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            t = r.get("type")
            if t == "meta":
                meta = r
            elif t == "frame":
                frames.append(r)
            elif t == "shot":
                native_shots.append(r)
    return meta, frames, native_shots


def load_events(path):
    out = []
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


# --------------------------------------------------------------------------- fire events
def edges_to_pulses(edges, min_pulse_s=DEF_DRY_PUSH_PULSE):
    """(wall, 'on'|'off') 边沿序列 → 脉冲列表；连续 on 无 off / 过窄脉冲标记空推。"""
    pulses = []
    cur = None
    for w, kind in sorted(edges, key=lambda x: x[0]):
        if kind == "on":
            if cur is None:
                cur = {"t_on": float(w), "t_off": None, "retrigger_t": []}
            else:
                cur["retrigger_t"].append(float(w))
        elif cur is not None:
            cur["t_off"] = float(w)
            pulses.append(cur)
            cur = None
    if cur is not None:
        pulses.append(cur)
    for p in pulses:
        w = None if p["t_off"] is None else float(p["t_off"]) - p["t_on"]
        p["width_s"] = None if w is None else round(w, 4)
        p["dry_push"] = bool(p["retrigger_t"]) or (w is not None and w < float(min_pulse_s))
    return pulses


def pulses_from_events(events, min_pulse_s=DEF_DRY_PUSH_PULSE):
    """显式事件行 → (fb_pulses, cmd_pulses, counts)。"""
    fb_edges, cmd_edges = [], []
    n_cmd_samples = 0
    for e in events:
        ty = e.get("type")
        w = _f(e.get("wall", e.get("t")))
        if w is None:
            continue
        if ty in ("fire_fb_on", "fire_fb_off"):
            fb_edges.append((w, "on" if ty == "fire_fb_on" else "off"))
        elif ty in ("fire_cmd_on", "fire_cmd_off"):
            cmd_edges.append((w, "on" if ty == "fire_cmd_on" else "off"))
        elif ty == "fire_cmd":
            n_cmd_samples += 1
    counts = {"n_fb_edges": len(fb_edges), "n_cmd_edges": len(cmd_edges),
              "n_cmd_samples": n_cmd_samples}
    return (edges_to_pulses(fb_edges, min_pulse_s),
            edges_to_pulses(cmd_edges, min_pulse_s), counts)


def pulses_from_trace_status(frames, min_pulse_s=DEF_DRY_PUSH_PULSE):
    """trace frame `status` bit1 边沿（与 capture_recorder._extract_trace_fire 同规则）。"""
    edges = []
    last = None
    for f in frames:
        st = f.get("status")
        if st is None:
            continue
        try:
            firing = bool(int(st) & 2)
        except Exception:
            continue
        if firing != last:
            w = _f(f.get("wall"))
            if w is None:
                continue
            edges.append((w, "on" if firing else "off"))
            last = firing
    return edges_to_pulses(edges, min_pulse_s)


# --------------------------------------------------------------------------- config
def build_config(meta, frames, args):
    sf = meta.get("simfire") or {}
    argv = meta.get("argv") or []
    level = args.pitch_level_deg
    base_level = level
    bias = float(getattr(args, "pitch_bias_deg", DEF_PITCH_BIAS_DEG))
    if level is None:
        base_level = _f(_argv_val(argv, "--sim-pitch-level-deg")) or DEF_PITCH_LEVEL
        level = base_level + bias
    dists = [_f(f.get("distance_m")) for f in frames if _f(f.get("distance_m"))]
    yaws = [_f(f.get("yaw_raw")) for f in frames
            if f.get("pose_ok") and _f(f.get("yaw_raw")) is not None]
    static_yaws = [_f(f.get("yaw_raw")) for f in frames
                   if str(f.get("ag_mode") or "").lower() == "static"
                   and f.get("pose_ok") and _f(f.get("yaw_raw")) is not None]
    use_static_az = len(static_yaws) >= DEF_STATIC_ANCHOR_MIN
    obs_d = _median(dists)
    cam_off = float(sf.get("cam_offset_m", 0.10))
    armor_r = float(sf.get("armor_radius_m", 0.35))
    # 观测距离是 相机→板心；引擎 distance_m 是转轴→靶机中心 → +cam_offset +armor_radius
    dist_from_obs = None if obs_d is None else obs_d + cam_off + armor_r
    distance = args.distance if args.distance is not None else (
        dist_from_obs if dist_from_obs is not None else _f(sf.get("distance_m")) or 3.0)
    if args.azimuth is not None:
        azimuth = args.azimuth
    elif use_static_az:
        azimuth = _median(static_yaws)
    elif yaws:
        azimuth = _median(yaws)
    else:
        azimuth = _f(sf.get("azimuth_deg")) or 0.0
    spin = args.spin if args.spin is not None else (_f(sf.get("spin_dps")) or 0.0)
    rv0, rk, rsrc = _replay_ballistics_defaults()
    meta_v0, meta_k = _f(sf.get("v0")), _f(sf.get("k_drag"))
    if args.v0 is not None or args.k_drag is not None:
        v0 = float(args.v0) if args.v0 is not None else (meta_v0 if meta_v0 is not None else rv0)
        k_drag = float(args.k_drag) if args.k_drag is not None else (meta_k if meta_k is not None else rk)
        bal_src = "cli"
    elif meta_v0 is not None or meta_k is not None:
        v0 = meta_v0 if meta_v0 is not None else rv0
        k_drag = meta_k if meta_k is not None else rk
        bal_src = "trace_meta"
    else:
        v0, k_drag, bal_src = rv0, rk, rsrc
    cfg = SimFireConfig(
        plate=str(sf.get("plate", "small")),
        distance_m=float(distance), azimuth_deg=float(azimuth),
        spin_dps=float(spin), n_plates=int(sf.get("n_plates", 4)),
        armor_radius_m=float(sf.get("armor_radius_m", 0.35)),
        armor_height_m=float(sf.get("armor_height_m", 0.30)),
        pivot_height_m=float(sf.get("pivot_height_m", 0.35)),
        v0=v0, k_drag=k_drag,
        g=float(sf.get("g", 9.81)),
        launch_delay_s=float(sf.get("launch_delay_s", 0.165)),
        pre_fire_s=float(sf.get("pre_fire_s", 0.122)),
        quantize_s=float(sf.get("quantize_s", 0.1)),
        cooldown_s=float(sf.get("cooldown_s", 1.0)),
        muzzle_forward_m=float(args.muzzle_forward_m),
        muzzle_up_m=float(args.muzzle_up_m),
        aim_sigma_yaw_deg=0.0, aim_sigma_pitch_deg=0.0, v0_sigma=0.0,
    )
    info = {
        "pitch_level_deg": float(level),
        "pitch_level_base_deg": None if base_level is None else float(base_level),
        "pitch_bias_deg": 0.0 if args.pitch_level_deg is not None else bias,
        "distance_m": float(distance),
        "azimuth_deg": float(azimuth), "spin_dps_meta": float(spin),
        "obs_distance_m": None if obs_d is None else round(obs_d, 4),
        "cam_offset_m": cam_off, "armor_radius_m": armor_r,
        "distance_source": "cli" if args.distance is not None else (
            "trace_obs_median+cam_offset+armor_radius" if dists else "meta"),
        "azimuth_source": "cli" if args.azimuth is not None else (
            "trace_obs_static_median" if use_static_az else
            ("trace_obs_median" if yaws else "meta")),
        "azimuth_static_n": len(static_yaws),
        "azimuth_all_median_deg": None if not yaws else round(_median(yaws), 4),
        "muzzle_forward_m": float(args.muzzle_forward_m), "muzzle_up_m": float(args.muzzle_up_m),
        "v0": cfg.v0, "k_drag": cfg.k_drag, "plate": cfg.plate, "n_plates": int(cfg.n_plates),
        "ballistics_source": bal_src, "replay_ballistics_default": [rv0, rk],
    }
    return cfg, info


# --------------------------------------------------------------------------- replay
def _frame_index(frames):
    rows = []
    for f in frames:
        w = _f(f.get("wall"))
        if w is None:
            t = _f(f.get("t"))
            if t is None:
                continue
            w = t
        rows.append((w, f))
    rows.sort(key=lambda x: x[0])
    return [r[0] for r in rows], [r[1] for r in rows]


def _frame_before(walls, frames, wall, max_gap_s):
    """最近一帧：优先 ≤ wall 且间隔 ≤ max_gap_s；否则其后最近一帧（记录为负 dt）。"""
    i = bisect.bisect_right(walls, wall) - 1
    if i >= 0 and wall - walls[i] <= max_gap_s:
        return walls[i], frames[i]
    j = i + 1
    if 0 <= j < len(walls) and walls[j] - wall <= max_gap_s:
        return walls[j], frames[j]
    return None, None


def anchor_engine(eng, frames, t_lo, t_hi, max_samples=400, started=None):
    """用 trace 观测（yaw_raw + distance_m）锚定引擎世界运动（同 P0-3 anchor_motion）。

    观测时刻取成像曝光时刻：优先 frame.t_cap（相对 started），缺 t_cap 回退 frame.t。
    帧处理时刻 t 含 age_ms（实测 ~70 ms）的相机/管线延迟，直接用会把锚定相位滞后同量级。
    """
    obs = []
    for f in frames:
        if not f.get("pose_ok"):
            continue
        tt = _f(f.get("t"))
        if started is not None:
            tc = _f(f.get("t_cap"))
            if tc is not None:
                tt = float(tc) - float(started)
        yy = _f(f.get("yaw_raw"))
        if tt is None or yy is None or tt < t_lo or tt > t_hi:
            continue
        ob = {"t": tt, "yaw_deg": yy}
        dd = _f(f.get("distance_m"))
        if dd is not None:
            ob["distance_m"] = dd
        obs.append(ob)
    if not obs:
        return {"applied": False, "reason": "no_obs_in_window"}
    if len(obs) > max_samples:
        step = len(obs) / float(max_samples)
        obs = [obs[min(len(obs) - 1, int(i * step))] for i in range(max_samples)]
    obs.sort(key=lambda o: o["t"])
    return eng.anchor_motion(obs, source="trace_obs")


def replay_check(trace_path, fire_events_path=None, args=None):
    args = args or _default_args()
    meta, frames, native_shots = load_trace(trace_path)
    n_native = len(native_shots)
    if not frames:
        raise SystemExit("trace has no frame rows: %s" % trace_path)
    started = _f(meta.get("started_wall"))
    if started is None:
        started = min(w for w in (_f(f.get("wall")) for f in frames) if w is not None)
    cfg, cfg_info = build_config(meta, frames, args)
    level = cfg_info["pitch_level_deg"]
    walls, frows = _frame_index(frames)

    # ---- 发弹事件：优先真实 fire_events.jsonl 的 fb 边沿；否则 trace status 边沿
    ev_meta = {"file": fire_events_path, "source": None, "fallback_reason": None}
    fb_pulses, cmd_pulses = [], []
    if fire_events_path:
        events = load_events(fire_events_path)
        fb_file, cmd_pulses, counts = pulses_from_events(events, args.dry_push_min_pulse_s)
        ev_meta.update(counts)
        if fb_file:
            fb_pulses, ev_meta["source"] = fb_file, "fire_events_file:fire_fb_on"
        else:
            ev_meta["fallback_reason"] = "no_fire_fb_on_in_file"
    if not fb_pulses:
        fb_pulses = pulses_from_trace_status(frames, args.dry_push_min_pulse_s)
        ev_meta["source"] = ev_meta["source"] or "trace_frame_status_bit1"
    if not fb_pulses:
        return {"tool": "sim_replay_check", "trace": trace_path, "error": "no fire_fb_on events",
                "fire_events": ev_meta}

    # P2-e：出膛时刻偏置（负=事件偏晚→回拨），在取帧/指向/判定之前整体平移脉冲
    bias = float(getattr(args, "fire_time_bias_s", DEF_FIRE_TIME_BIAS_S) or 0.0)
    if bias:
        for p in fb_pulses:
            p["t_on"] = float(p["t_on"]) + bias
            if p["t_off"] is not None:
                p["t_off"] = float(p["t_off"]) + bias
            if p["retrigger_t"]:
                p["retrigger_t"] = [float(t) + bias for t in p["retrigger_t"]]
    ev_meta["fire_time_bias_s"] = round(bias, 6)

    # ---- 引擎 + 运动锚定（窗口 = 首末发弹 ± pad）
    eng = SimFireEngine(cfg, t0_wall=started)
    t_first = fb_pulses[0]["t_on"] - started
    t_last = fb_pulses[-1]["t_on"] - started
    t_pad = min(max(0.0, t_first), float(args.obs_pad_s))
    anchor = {"applied": False, "reason": "disabled"}
    if args.align_motion:
        anchor = anchor_engine(eng, frames, t_first - t_pad, t_last + float(args.obs_pad_s),
                               started=started)

    # ---- 逐发回放
    shots = []
    last_local = None
    for k, p in enumerate(fb_pulses, 1):
        dry = bool(p["dry_push"])
        row = {"i": k, "t_on_rel": round(p["t_on"] - started, 4),
               "t_on_wall": round(p["t_on"], 6), "t_off_rel": None,
               "pulse_s": p["width_s"], "dry_push": dry,
               "retrigger_on": len(p["retrigger_t"])}
        if p["t_off"] is not None:
            row["t_off_rel"] = round(p["t_off"] - started, 4)
        fw, f = _frame_before(walls, frows, p["t_on"], args.max_frame_gap_s)
        if f is None:
            row.update({"evaluated": False, "reason": "no_frame_within_gap"})
            shots.append(row)
            continue
        if args.pitch_source == "cmd":
            yaw = _f(f.get("yaw_cmd")); yaw = yaw if yaw is not None else _f(f.get("state_yaw"))
            pitch = _f(f.get("pitch_cmd")); pitch = pitch if pitch is not None else _f(f.get("state_pitch"))
            src = "cmd"
        else:
            yaw = _f(f.get("state_yaw")); yaw = yaw if yaw is not None else _f(f.get("yaw_cmd"))
            pitch = _f(f.get("state_pitch")); pitch = pitch if pitch is not None else _f(f.get("pitch_cmd"))
            src = "state"
        if yaw is None or pitch is None:
            row.update({"evaluated": False, "reason": "no_pointing_in_frame"})
            shots.append(row)
            continue
        elev = level - pitch
        dist = _f(f.get("distance_m"))
        # 出膛时刻基准取成像曝光时刻（frame.t_cap）：发弹帧的 wall/stamp 含 age_ms(~70ms)
        # 的相机+管线延迟；缺 t_cap 时回退事件 wall。
        f_cap = _f(f.get("t_cap"))
        offset = (f_cap - fw) if f_cap is not None else (p["t_on"] - fw)
        row.update({"evaluated": True, "pointing_src": src, "frame_dt_s": round(fw - p["t_on"], 4),
                    "yaw_deg": round(yaw, 4), "pitch_meas_deg": round(pitch, 4),
                    "pitch_elev_deg": round(elev, 4),
                    "distance_m": None if dist is None else round(dist, 4)})
        if dry:
            # 空推：只计数，不出膛、不进命中率分母
            row["skipped_launch"] = True
            shots.append(row)
            continue
        if args.align_motion:
            # 逐发局部锚定：用该发附近观测（前 obs_pre_s / 后 obs_pad_s）重估 ω/相位/中心，
            # 适应靶机分段变换（如 021209 先静止后旋转）
            t_rel = p["t_on"] - started
            la = anchor_engine(eng, frames, t_rel - float(args.obs_pre_s),
                               t_rel + float(args.obs_pre_s), started=started)
            row["anchor_local"] = {
                "applied": bool(la.get("applied")), "omega_dps": la.get("omega_dps"),
                "static": la.get("static"), "fit_rms_deg": la.get("fit_rms_deg"),
                "concentration": la.get("concentration"),
                "center": la.get("center")}
            if la.get("applied"):
                last_local = la
        rec = eng.replay_shot(fw, yaw, elev, distance_m=dist, gate="fire_fb_on",
                              t_fire_offset_s=offset)
        row.update({"hit_touch": bool(rec["hit_touch"]), "hit_strict": bool(rec["hit_strict"]),
                    "crossed": bool(rec["crossed"]), "failure": rec["failure"],
                    "plate_hit_index": int(rec["plate_hit_index"]),
                    "u_mm": rec["impact"]["u_mm"], "v_mm": rec["impact"]["v_mm"],
                    "tof_s": rec["impact"]["tof_s"], "t_fire_rel": round(rec["t_fire"], 4)})
        shots.append(row)

    # ---- 与 trace 原生 shot（live solve_launch_angles 的判定）逐发对账
    nd = _native_diff(shots, native_shots, started,
                      float(getattr(args, "native_match_s", DEF_NATIVE_MATCH_S)))
    fired = [s for s in shots if s.get("evaluated") and not s.get("dry_push")]
    n_hit = sum(1 for s in fired if s.get("hit_touch"))
    n_strict = sum(1 for s in fired if s.get("hit_strict"))
    failures = {}
    for s in fired:
        failures[s.get("failure", "?")] = failures.get(s.get("failure", "?"), 0) + 1
    n_dry = sum(1 for s in shots if s.get("dry_push"))
    summary = {
        "n_fb_on_topics": len(fb_pulses),
        "n_dry_push": n_dry,
        "n_cmd_pulses": len(cmd_pulses),
        "n_shots_evaluated": len(fired),
        "n_hit_touch": n_hit,
        "n_hit_strict": n_strict,
        "hit_touch_pct": (round(100.0 * n_hit / len(fired), 2) if fired else None),
        "hit_strict_pct": (round(100.0 * n_strict / len(fired), 2) if fired else None),
        "failures": failures,
        "n_native_sim_shots_in_trace": int(n_native),
    }
    return {
        "tool": "sim_replay_check",
        "trace": trace_path, "session_id": meta.get("session_id"),
        "started_wall": started, "fire_events": ev_meta,
        "config": cfg_info, "motion_anchor": anchor,
        "motion_anchor_last_local": last_local,
        "dry_push_rule": "retrigger fire_fb_on without fb_off, or pulse width < %.3fs"
                         % float(args.dry_push_min_pulse_s),
        "summary": summary, "native_diff": nd["summary"], "shots": shots,
    }


def _native_diff(shots, native_shots, started, match_s):
    """逐发匹配时间最近的原生 shot，输出真实指向回放 vs live 解算判定的差异。"""
    nats = []
    for n in native_shots:
        w = _f(n.get("wall"))
        if w is None:
            tf = _f(n.get("t_fire"))
            w = None if tf is None or started is None else started + tf
        if w is not None:
            nats.append((w, n))
    nats.sort(key=lambda x: x[0])
    dyaw, delev, du, dv, dts = [], [], [], [], []
    n_match = n_agree = 0
    for r in shots:
        if not r.get("evaluated") or r.get("dry_push") or "u_mm" not in r:
            continue
        w = _f(r.get("t_on_wall"))
        if w is None or not nats:
            continue
        nw, n = min(nats, key=lambda x: abs(x[0] - w))
        if abs(nw - w) > match_s:
            continue
        npt = n.get("point_at_fire") or {}
        ny = _f(npt.get("yaw_deg"))
        npitch = _f(npt.get("pitch_deg"))
        nimp = n.get("impact") or {}
        nu, nv = _f(nimp.get("u_mm")), _f(nimp.get("v_mm"))
        nat = {"t_rel": round(nw - started, 4), "dt_s": round(w - nw, 4),
               "hit_touch": bool(n.get("hit_touch")), "failure": n.get("failure"),
               "u_mm": nu, "v_mm": nv}
        if ny is not None and r.get("yaw_deg") is not None:
            dy = float(r["yaw_deg"]) - ny
            nat["dyaw_deg"] = round(dy, 4)
            dyaw.append(abs(dy))
        if npitch is not None and r.get("pitch_elev_deg") is not None:
            de = float(r["pitch_elev_deg"]) - npitch
            nat["delev_deg"] = round(de, 4)
            delev.append(abs(de))
        if nu is not None and r.get("u_mm") is not None:
            t = float(r["u_mm"]) - nu
            nat["du_mm"] = round(t, 2)
            du.append(abs(t))
        if nv is not None and r.get("v_mm") is not None:
            t = float(r["v_mm"]) - nv
            nat["dv_mm"] = round(t, 2)
            dv.append(abs(t))
        agree = bool(r.get("hit_touch")) == bool(n.get("hit_touch"))
        nat["hit_agree"] = agree
        n_agree += int(agree)
        n_match += 1
        dts.append(abs(w - nw))
        r["native"] = nat

    def med(v):
        return None if not v else round(float(statistics.median(v)), 4)

    return {"summary": {
        "n_native_shots": len(native_shots),
        "n_matched": n_match,
        "n_unmatched": len([r for r in shots if r.get("evaluated")
                            and not r.get("dry_push") and "native" not in r]),
        "match_window_s": match_s,
        "median_dt_s": med(dts),
        "median_abs_dyaw_deg": med(dyaw),
        "median_abs_delev_deg": med(delev),
        "median_abs_du_mm": med(du),
        "median_abs_dv_mm": med(dv),
        "hit_agree": n_agree,
        "hit_agree_pct": (round(100.0 * n_agree / n_match, 2) if n_match else None),
        "note": "native point_at_fire is live solve_launch_angles output; diffs = replay_real - native",
    }}


def _default_args():
    return argparse.Namespace(
        pitch_level_deg=None, distance=None, azimuth=None, spin=None,
        v0=None, k_drag=None, muzzle_forward_m=DEF_MUZZLE_FWD, muzzle_up_m=DEF_MUZZLE_UP,
        max_frame_gap_s=DEF_MAX_FRAME_GAP, dry_push_min_pulse_s=DEF_DRY_PUSH_PULSE,
        pitch_source="state", align_motion=True, obs_pad_s=DEF_OBS_PAD_S,
        obs_pre_s=DEF_OBS_PRE_S,
        pitch_bias_deg=DEF_PITCH_BIAS_DEG, native_match_s=DEF_NATIVE_MATCH_S,
        fire_time_bias_s=DEF_FIRE_TIME_BIAS_S)


# --------------------------------------------------------------------------- selftest
def selftest():
    import numpy as np
    from autoaim.aim_optimized import solve_launch_angles
    from autoaim.ballistics import Ballistics

    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print("[selftest] %-46s %s %s" % (name, "PASS" if cond else "FAIL", detail))

    # --- 合成 trace：3 m 单板静止，真实发弹用 status bit1 表达（3 次，第 3 次偏 6°）
    level = DEF_PITCH_LEVEL
    v0, k_drag = 12.0, 0.0047718
    r_cfg = 0.255
    eng0 = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, azimuth_deg=0.0,
                                       spin_dps=0.0, n_plates=1, armor_radius_m=r_cfg,
                                       v0=v0, k_drag=k_drag,
                                       muzzle_forward_m=0.0, muzzle_up_m=0.0))
    ball = Ballistics(v0=v0, k_drag=k_drag)
    center = eng0.plate_state_at(0.0)["plates"][0]["center"]
    yaw0, pitch0, _ = solve_launch_angles(np.asarray(center, float), eng0.pivot, ball, exact=True)
    dist_obs = float(np.linalg.norm(np.asarray(center, float) - eng0.pivot)) - 0.10
    t0 = 1798400000.0
    dt = 1.0 / 130.0
    pulses_t = [(0.8, 1.0, 0.0), (1.6, 1.8, 0.0), (2.4, 2.6, 6.0)]
    rows = []
    meta_row = {"type": "meta", "started_wall": t0, "session_id": "selftest",
                "argv": ["--sim-pitch-level-deg", str(level)],
                "simfire": {"plate": "small", "distance_m": 3.0, "azimuth_deg": 0.0,
                            "spin_dps": 0.0, "n_plates": 1, "armor_radius_m": r_cfg,
                            "armor_height_m": 0.30, "pivot_height_m": 0.35,
                            "v0": v0, "k_drag": k_drag, "launch_delay_s": 0.165,
                            "pre_fire_s": 0.122, "quantize_s": 0.1, "cooldown_s": 1.0}}
    n_fr = int(3.0 / dt)
    for i in range(n_fr):
        t = round(i * dt, 5)
        fir = any(a <= t < b for a, b, _ in pulses_t)
        aim_off = 0.0
        for a, b, off in pulses_t:
            if a <= t < b + 0.05:
                aim_off = off
        rows.append({"type": "frame", "i": i, "t": t, "wall": t0 + t, "pose_ok": True,
                     "status": 3 if fir else 1,
                     "yaw_raw": yaw0, "yaw_cmd": yaw0 + aim_off,
                     "state_yaw": yaw0 + aim_off,
                     "state_pitch": level - pitch0, "pitch_cmd": level - pitch0,
                     "distance_m": dist_obs})
    tmp = tempfile.mkdtemp(prefix="sim_replay_selftest_")
    tr = os.path.join(tmp, "trace.jsonl")
    native_row = {"type": "shot", "t_fire": 0.8, "wall": t0 + 0.8,
                  "point_at_fire": {"yaw_deg": yaw0, "pitch_deg": pitch0},
                  "impact": {"u_mm": 0.0, "v_mm": 0.0}, "hit_touch": True,
                  "failure": None, "distance_m": 3.0}
    with open(tr, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(meta_row, ensure_ascii=False) + "\n")
        fh.write(json.dumps(native_row, ensure_ascii=False) + "\n")
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    args = _default_args()
    args.pitch_level_deg = level       # 自测用绝对水平零位，不走 003643 +2.4° 偏置
    args.muzzle_forward_m, args.muzzle_up_m = 0.0, 0.0
    rep = replay_check(tr, None, args)
    s = rep["summary"]
    chk("status-edge pulses = 3", s["n_fb_on_topics"] == 3, str(s["n_fb_on_topics"]))
    chk("evaluated 3, dry_push 0", s["n_shots_evaluated"] == 3 and s["n_dry_push"] == 0,
        "eval=%s dry=%s" % (s["n_shots_evaluated"], s["n_dry_push"]))
    chk("2 hit_touch + 1 miss (6 deg yaw off)", s["n_hit_touch"] == 2,
        "hits=%s failures=%s" % (s["n_hit_touch"], s["failures"]))
    chk("motion anchored static on static target",
        rep["motion_anchor"].get("applied") and rep["motion_anchor"].get("static") is True,
        str(rep["motion_anchor"].get("omega_obs_dps")))
    chk("geometry derived from trace obs (d = obs+cam+r)",
        abs(rep["config"]["distance_m"] - 3.0) < 5e-3 and abs(rep["config"]["azimuth_deg"] - yaw0) < 1e-3,
        "dist=%r az=%r yaw0=%r" % (rep["config"]["distance_m"], rep["config"]["azimuth_deg"], yaw0))

    # --- 显式 fire_events.jsonl：2 个正常 fb_on/off + 1 个窄脉冲空推 + 1 次连续 fb_on
    ev = []
    base = t0
    for k, (a, b) in enumerate([(0.0, 0.24), (2.05, 2.29)]):
        ev.append({"type": "fire_fb_on", "wall": base + a})
        ev.append({"type": "fire_fb_off", "wall": base + b})
    ev.append({"type": "fire_fb_on", "wall": base + 2.5})
    ev.append({"type": "fire_fb_off", "wall": base + 2.52})       # width 0.02 < 0.05 -> dry
    ev.append({"type": "fire_fb_on", "wall": base + 2.6})
    ev.append({"type": "fire_fb_on", "wall": base + 2.65})        # retrigger -> dry
    ev.append({"type": "fire_fb_off", "wall": base + 2.9})
    ev.append({"type": "fire_cmd_on", "wall": base + 0.0})
    ev.append({"type": "fire_cmd_off", "wall": base + 0.3})
    evp = os.path.join(tmp, "fire_events.jsonl")
    with open(evp, "w", encoding="utf-8") as fh:
        for e in ev:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    rep2 = replay_check(tr, evp, args)
    s2 = rep2["summary"]
    chk("file source used (fire_fb_on)", rep2["fire_events"]["source"] == "fire_events_file:fire_fb_on",
        str(rep2["fire_events"]["source"]))
    chk("file: 4 fb pulses, 2 dry_push, 2 evaluated",
        s2["n_fb_on_topics"] == 4 and s2["n_dry_push"] == 2 and s2["n_shots_evaluated"] == 2,
        "pulses=%s dry=%s eval=%s" % (s2["n_fb_on_topics"], s2["n_dry_push"], s2["n_shots_evaluated"]))
    chk("file: cmd pulses counted separately",
        s2["n_cmd_pulses"] == 1 and rep2["fire_events"]["n_cmd_edges"] == 2,
        "cmd_pulses=%s" % s2["n_cmd_pulses"])
    chk("file: hit_touch pct over non-dry only", s2["hit_touch_pct"] == 100.0,
        str(s2["hit_touch_pct"]))
    chk("file: dry rows flagged, not launched",
        all(r.get("dry_push") and r.get("skipped_launch") for r in rep2["shots"] if r["dry_push"]))

    # --- 文件无 fb_on（如仅 fire_cmd/fb_off）→ 回退 trace status
    evp2 = os.path.join(tmp, "fire_events_nofb.jsonl")
    with open(evp2, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "fire_fb_off", "wall": base - 1.0}) + "\n")
        fh.write(json.dumps({"type": "fire_cmd", "wall": base}) + "\n")
    rep3 = replay_check(tr, evp2, args)
    chk("fallback to trace status when file has no fb_on",
        rep3["fire_events"].get("fallback_reason") == "no_fire_fb_on_in_file"
        and rep3["fire_events"]["source"] == "trace_frame_status_bit1"
        and rep3["summary"]["n_fb_on_topics"] == 3,
        str(rep3["fire_events"].get("source")))

    # --- 俯仰口径：state_pitch = level - elev 才命中；若误用 pitch_raw(≈level-pitch) 不应命中
    rep4 = replay_check(tr, None, args)
    chk("pitch elevation = level - state_pitch", rep4["summary"]["n_hit_touch"] == 2)
    nd = rep4.get("native_diff", {})
    chk("native shot diff matched", nd.get("n_native_shots") == 1 and nd.get("n_matched", 0) >= 1
        and nd.get("median_abs_dyaw_deg") is not None and nd.get("median_abs_delev_deg") is not None,
        str({k: nd.get(k) for k in ("n_matched", "median_abs_dyaw_deg", "median_abs_delev_deg")}))
    # 默认（不带 --pitch-level-deg）在 meta 水平零位上叠加 003643 校准偏置 +4.9°
    rep5 = replay_check(tr, None, _default_args())
    chk("003643 pitch bias applied by default",
        abs(rep5["config"]["pitch_level_deg"] - (level + DEF_PITCH_BIAS_DEG)) < 1e-6
        and abs(rep5["config"]["pitch_bias_deg"] - DEF_PITCH_BIAS_DEG) < 1e-6,
        "level=%r bias=%r" % (rep5["config"]["pitch_level_deg"], rep5["config"]["pitch_bias_deg"]))
    # 方位锚点：旋转段含提前量（yaw_raw 偏 +5°）时，优先取静止段中位，不被全局中位污染
    fr_az = [{"pose_ok": True, "ag_mode": "static" if i < 25 else "spin",
              "yaw_raw": 3.7 if i < 25 else 8.7, "distance_m": 3.0} for i in range(100)]
    _cfg_az, info_az = build_config({}, fr_az, _default_args())
    chk("azimuth anchored to static segment (spin lead ignored)",
        abs(info_az["azimuth_deg"] - 3.7) < 1e-6
        and info_az["azimuth_source"] == "trace_obs_static_median",
        "az=%r src=%s all_med=%r" % (info_az["azimuth_deg"], info_az["azimuth_source"],
                                     info_az["azimuth_all_median_deg"]))
    # P2-e：事件时间偏置把第 3 发（t=2.4, 原偏 6° 脱靶）回拨到 t=2.15，指向随之取回正帧 → 命中
    args_b = _default_args()
    args_b.pitch_level_deg = level
    args_b.muzzle_forward_m, args_b.muzzle_up_m = 0.0, 0.0
    args_b.fire_time_bias_s = -0.25
    rep6 = replay_check(tr, None, args_b)
    s6 = rep6["summary"]
    r3 = [r for r in rep6["shots"] if r["i"] == 3][0]
    chk("fire_time_bias shifts event earlier and re-picks pointing",
        s6["n_hit_touch"] == 3 and abs(r3["t_on_rel"] - 2.15) < 1e-6
        and abs(rep6["fire_events"]["fire_time_bias_s"] + 0.25) < 1e-9,
        "hits=%s t3=%s bias=%s" % (s6["n_hit_touch"], r3["t_on_rel"],
                                   rep6["fire_events"].get("fire_time_bias_s")))
    # P2-g：回放兜底口径=实弹 12/0.0047718（meta/CLI 均无时）；meta 给口径则 meta 优先；单测 3b 的 simfire 默认不变
    cfgb, infob = build_config({}, [], _default_args())
    cfgb2, infob2 = build_config({"simfire": {"v0": 15.0, "k_drag": 0.0043965}}, [], _default_args())
    ab = _default_args(); ab.v0 = 12.5
    cfgb3, infob3 = build_config({"simfire": {"v0": 15.0, "k_drag": 0.0043965}}, [], ab)
    chk("replay ballistics fallback=real, meta/cli override",
        abs(cfgb.v0 - 12.0) < 1e-9 and abs(cfgb.k_drag - 0.0047718) < 1e-12
        and infob.get("ballistics_source") != "trace_meta"
        and abs(cfgb2.v0 - 15.0) < 1e-9 and infob2.get("ballistics_source") == "trace_meta"
        and abs(cfgb3.v0 - 12.5) < 1e-9 and infob3.get("ballistics_source") == "cli",
        "fallback=%s/%s src=%s; meta=%s src=%s; cli=%s src=%s" % (
            cfgb.v0, cfgb.k_drag, infob.get("ballistics_source"), cfgb2.v0,
            infob2.get("ballistics_source"), cfgb3.v0, infob3.get("ballistics_source")))
    return 0 if ok else 1


# --------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description="sim-only: real fire-event driven replay check")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--fire-events", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pitch-level-deg", type=float, default=None)
    ap.add_argument("--pitch-bias-deg", type=float, default=DEF_PITCH_BIAS_DEG)
    ap.add_argument("--fire-time-bias-s", type=float, default=DEF_FIRE_TIME_BIAS_S,
                    help="发弹事件时刻偏置（秒，负=事件偏晚→出膛回拨）")
    ap.add_argument("--native-match-s", type=float, default=DEF_NATIVE_MATCH_S)
    ap.add_argument("--distance", type=float, default=None)
    ap.add_argument("--azimuth", type=float, default=None)
    ap.add_argument("--spin", type=float, default=None)
    ap.add_argument("--v0", type=float, default=None)
    ap.add_argument("--k-drag", type=float, default=None)
    ap.add_argument("--muzzle-forward-m", type=float, default=DEF_MUZZLE_FWD)
    ap.add_argument("--muzzle-up-m", type=float, default=DEF_MUZZLE_UP)
    ap.add_argument("--max-frame-gap-s", type=float, default=DEF_MAX_FRAME_GAP)
    ap.add_argument("--dry-push-min-pulse-s", type=float, default=DEF_DRY_PUSH_PULSE)
    ap.add_argument("--pitch-source", choices=("state", "cmd"), default="state")
    ap.add_argument("--no-align-motion", dest="align_motion", action="store_false")
    ap.add_argument("--obs-pad-s", type=float, default=DEF_OBS_PAD_S)
    ap.add_argument("--obs-pre-s", type=float, default=DEF_OBS_PRE_S)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.trace:
        rep = replay_check(a.trace, a.fire_events, a)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                json.dump(rep, fh, ensure_ascii=False, indent=1)
        if not a.quiet or not a.out:
            print(json.dumps({k: rep[k] for k in rep if k != "shots"}, ensure_ascii=False, indent=1))
            for r in rep.get("shots", []):
                print("  shot %2d t=%7.3f pulse=%s dry=%s yaw=%s elev=%s hit=%s fail=%s nat=%s"
                      % (r["i"], r["t_on_rel"], r.get("pulse_s"), r.get("dry_push"),
                         r.get("yaw_deg"), r.get("pitch_elev_deg"),
                         r.get("hit_touch"), r.get("failure"),
                         None if "native" not in r else
                         ("hit=%s du=%s dv=%s" % (r["native"].get("hit_touch"),
                          r["native"].get("du_mm"), r["native"].get("dv_mm")))))
        if rep.get("error"):
            rc |= 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
