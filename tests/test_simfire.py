#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""``autoaim/simfire.py``（真机 dry-run 模拟发弹引擎）单元测试。

覆盖：
1) 配置校验（未知靶面/板数非法直接拒）；
2) 世界几何：单板静止 3 m 板心位置/法向与 league_sim 4 板/单板模型一致；
3) 静止靶：理想出膛角（Ballistics + solve_launch_angles）两口径均 hit_touch+hit_strict；
   pitch 偏 +2° / yaw 偏 +5° → 穿板但脱靶（crossed_plane_miss，u/v 量级正确）；
4) 相位对齐：用旋转后某一帧板心观测反演相位，对齐后模型板心 = 观测板心（<2 mm）；
   几何不自洽（距离差 0.85 m）必须拒绝，不污染相位；
5) 发弹时序：10 Hz 量化（决策 0 → t_fire 0.3 s）、冷却 1.0 s、到点才出膛；
6) 4 板小陀螺：540°/s 下对“当前正对板”直瞄多脱靶（跟不上旋转），
   扫描提前角能找到 hit_touch（命中口径对运动旋转板有效）；全部 4 板可选；
7) 统计 summary：字段齐全、计数与逐发记录一致、JSON 可序列化；flush 结算待发弹。

全部为纯软件 sim 数值，不是实弹数据。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)              # deploy/autoaim_competition
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog                                        # noqa: E402
from autoaim.aim_optimized import solve_launch_angles          # noqa: E402
from autoaim.ballistics import Ballistics                       # noqa: E402
from autoaim.simfire import (                                   # noqa: E402
    SIMFIRE_VERSION, SimFireConfig, SimFireEngine, percentile)

LOG = None


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def _ball(cfg: SimFireConfig) -> Ballistics:
    return Ballistics(v0=cfg.v0, k_drag=cfg.k_drag, g=cfg.g,
                      launch_delay_s=cfg.launch_delay_s, pre_fire_s=cfg.pre_fire_s)


def _obs_from_center(eng: SimFireEngine, center: np.ndarray, cfg: SimFireConfig):
    """由板心世界坐标构造一帧“理想 PnP 观测” (yaw, pitch, dist)。"""
    d = np.asarray(center, float) - eng.pivot
    yaw = math.degrees(math.atan2(-d[0], d[1]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    dist = float(np.linalg.norm(d)) - cfg.cam_offset_m
    return yaw, pitch, dist


def run():
    global LOG
    LOG = TestLog("test_simfire")

    # ---- 1) 配置校验 ----
    bad = 0
    for kw in ({"plate": "huge"}, {"n_plates": 5}, {"distance_m": 0.2}):
        try:
            SimFireConfig(**kw)
        except ValueError:
            bad += 1
    check("config validation rejects unknown plate / bad n_plates / tiny distance", bad == 3,
          f"rejected={bad}/3")

    # ---- 2) 世界几何：单板静止 3 m ----
    cfg = SimFireConfig(plate="small", distance_m=3.0, spin_dps=0.0, n_plates=1)
    eng = SimFireEngine(cfg, t0_wall=100.0)
    p0 = eng.plate_state_at(0.0)["plates"][0]
    r_cfg = cfg.armor_radius_m
    ok_geo = (abs(p0["center"][0]) < 1e-9 and
              abs(p0["center"][1] - (3.0 - r_cfg)) < 1e-6 and
              abs(p0["center"][2] - cfg.armor_height_m) < 1e-9 and
              p0["normal"][1] < -0.999)
    check("static single plate geometry: center=(0,D-R,H), normal faces camera", ok_geo,
          f"center={np.round(p0['center'], 4)} normal={np.round(p0['normal'], 3)}")
    ok_align_static = eng.align_observation(0.0, 0.0, 2.55, 100.0)
    check("static align marks aligned (phase-free)", ok_align_static and eng.phase_aligned,
          f"ok={ok_align_static} aligned={eng.phase_aligned}")

    # ---- 3) 静止靶：理想出膛角命中，偏置脱靶 ----
    ball = _ball(cfg)
    target = p0["center"]
    yaw_e, pitch_e, _ = solve_launch_angles(target, eng.pivot, ball, exact=True)
    yaw_a, pitch_a, _ = solve_launch_angles(target, eng.pivot, ball, exact=False)

    def _shoot(yy, pp, cfg_=cfg, decide=100.0, launch_at=100.4):
        e = SimFireEngine(cfg_, t0_wall=100.0)
        r = e.request_shot(decide, yy, pp)
        ev = e.update(launch_at, yy, pp)
        return e, r, ev

    e1, r1, ev1 = _shoot(yaw_e, pitch_e)
    s1 = e1.shots[0] if e1.shots else {}
    check("static ideal exact launch: hit_touch & hit_strict",
          bool(s1.get("hit_touch")) and bool(s1.get("hit_strict")) and
          abs(s1.get("impact", {}).get("u_mm", 99)) < 2.0 and
          abs(s1.get("impact", {}).get("v_mm", 99)) < 3.0,
          f"impact={s1.get('impact')} failure={s1.get('failure')}")
    e2, _, _ = _shoot(yaw_a, pitch_a)
    s2 = e2.shots[0] if e2.shots else {}
    check("static ideal approx launch: hit_touch", bool(s2.get("hit_touch")),
          f"impact={s2.get('impact')}")

    e3, _, _ = _shoot(yaw_e, pitch_e + 2.0)
    s3 = e3.shots[0] if e3.shots else {}
    ok3 = (not s3.get("hit_touch")) and s3.get("crossed") and \
        s3.get("failure") == "crossed_plane_miss" and s3["impact"]["v_mm"] > 60.0
    check("static pitch +2deg: crossed but miss (v_mm>60, crossed_plane_miss)", ok3,
          f"impact={s3.get('impact')} failure={s3.get('failure')}")

    e4, _, _ = _shoot(yaw_e + 5.0, pitch_e)
    s4 = e4.shots[0] if e4.shots else {}
    ok4 = (not s4.get("hit_touch")) and s4.get("failure") == "crossed_plane_miss" and \
        s4["impact"]["u_mm"] > 150.0
    check("static yaw +5deg: crossed but miss (u_mm>150, +yaw=left maps to +u)", ok4,
          f"impact={s4.get('impact')} failure={s4.get('failure')}")

    # ---- 3b) 出膛俯仰补偿：视线角 + 弹道表 → 出膛角；直瞄不补偿必低 ~200 mm ----
    from autoaim.live_simfire import fire_pitch_with_comp
    rel_t = np.asarray(target, float) - np.asarray(eng.pivot, float)
    dh_t = float(np.hypot(rel_t[0], rel_t[1]))
    yaw_los = math.degrees(math.atan2(-rel_t[0], rel_t[1]))
    pitch_los = math.degrees(math.atan2(rel_t[2], dh_t))
    d_cam = float(np.linalg.norm(rel_t)) - float(cfg.cam_offset_m)
    p_comp = fire_pitch_with_comp(yaw_los, pitch_los, d_cam, eng.pivot,
                                  cfg.cam_offset_m, ball)
    e5, _, _ = _shoot(yaw_los, p_comp)
    s5 = e5.shots[0] if e5.shots else {}
    e6, _, _ = _shoot(yaw_los, pitch_los)
    s6 = e6.shots[0] if e6.shots else {}
    v_los = float((s6.get("impact") or {}).get("v_mm", 0.0))
    ok_comp = (bool(s5.get("hit_touch")) and abs(p_comp - pitch_e) < 0.05 and
               (s6.get("hit_touch") is False) and -200.0 < v_los < -100.0)
    check("pitch comp: LOS+table ≈ ideal pitch (hit_touch); LOS-only lands >100mm low",
          ok_comp, f"p_comp={p_comp:.3f} pitch_e={pitch_e:.3f} "
                   f"imp_comp={s5.get('impact')} imp_los={s6.get('impact')}")

    # ---- 4) 4 板相位对齐 ----
    cfg4 = SimFireConfig(plate="small", distance_m=3.0, spin_dps=540.0, n_plates=4)
    e4m = SimFireEngine(cfg4, t0_wall=100.0)
    st0 = e4m.plate_state_at(0.0)["plates"]
    ok_sp = all(abs(st0[k]["index"] - k) == 0 for k in range(4))
    c_centers = np.array([p["center"] for p in st0])
    ok_sp4 = ok_sp and abs(c_centers[1][0] - 0.35) < 1e-6 and abs(c_centers[2][1] - 3.35) < 1e-6
    check("spin4: 4 plates 90deg apart (plate1 +x, plate2 back)", ok_sp4,
          f"centers={np.round(c_centers, 3).tolist()}")

    tau_obs = 0.37
    base = SimFireEngine(cfg4, t0_wall=100.0)
    p_obs = base.plate_state_at(tau_obs)["plates"][2]["center"]
    yaw_o, pitch_o, dist_o = _obs_from_center(base, p_obs, cfg4)
    e_al = SimFireEngine(cfg4, t0_wall=100.0)
    ok_al = e_al.align_observation(yaw_o, pitch_o, dist_o, 100.0 + tau_obs)
    p_after = e_al.plate_state_at(tau_obs)["plates"][2]["center"]
    err_mm = float(np.linalg.norm(p_after - p_obs)) * 1000.0
    check("spin4 phase alignment: model plate center == observed (<2 mm)",
          ok_al and e_al.phase_aligned and err_mm < 2.0,
          f"ok={ok_al} shift={e_al.phase_shift_s:+.4f}s resid={e_al.phase_last_resid_deg} "
          f"err={err_mm:.3f}mm")

    e_bad = SimFireEngine(cfg4, t0_wall=100.0)
    ok_bad = e_bad.align_observation(yaw_o, pitch_o, dist_o - 0.85, 100.0 + tau_obs)
    check("spin4 phase alignment rejects inconsistent radius (no pollution)",
          (not ok_bad) and (not e_bad.phase_aligned) and e_bad.phase_shift_s == 0.0 and
          "armor_radius" in e_bad.last_align_reject,
          f"ok={ok_bad} reason={e_bad.last_align_reject}")

    # 多帧观测（含噪声）递推平均后仍在 1° 内
    rng = np.random.default_rng(1)
    e_noisy = SimFireEngine(cfg4, t0_wall=100.0)
    for i in range(20):
        tau_i = 0.1 * i
        c_i = e_noisy.plate_state_at(tau_i)["plates"][1]["center"]
        yo, po, do = _obs_from_center(e_noisy, c_i, cfg4)
        e_noisy.align_observation(yo + float(rng.normal(0, 0.08)),
                                  po + float(rng.normal(0, 0.08)),
                                  do + float(rng.normal(0, 0.01)), 100.0 + tau_i)
    c_last = e_noisy.plate_state_at(1.9)["plates"][1]["center"]
    c_true = base.plate_state_at(1.9)["plates"][1]["center"]
    err_n = float(np.linalg.norm(c_last - c_true)) * 1000.0
    check("spin4 noisy 20-obs alignment: plate center error < 5 mm",
          e_noisy.phase_aligned and err_n < 5.0,
          f"err={err_n:.2f}mm resid={e_noisy.phase_last_resid_deg}")

    # ---- 5) 发弹时序：10 Hz 量化 + 冷却 ----
    e_t = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=0.0, n_plates=1),
                        t0_wall=100.0)
    r = e_t.request_shot(100.0, 0.0, 0.0)
    ok_t = (r is not None and abs(r["t_launch"] - 0.287) < 1e-9 and
            abs(r["t_fire"] - 0.3) < 1e-9)
    check("schedule: decision 0 -> t_launch=0.287, t_fire=0.3 (10 Hz grid)", ok_t,
          f"t_launch={r['t_launch'] if r else None} t_fire={r['t_fire'] if r else None}")
    ev_early = e_t.update(100.2, 0.0, 0.0)
    ok_early = len(ev_early) == 0 and len(e_t.shots) == 0 and len(e_t.pending) == 1
    ev_due = e_t.update(100.3, 0.0, 0.0)
    ok_due = len(ev_due) == 1 and len(e_t.shots) == 1 and not e_t.pending
    check("launch only when tau>=t_fire", ok_early and ok_due,
          f"early={len(ev_early)} due={len(ev_due)} shots={len(e_t.shots)}")
    r2 = e_t.request_shot(100.5, 0.0, 0.0)
    r3 = e_t.request_shot(100.99, 0.0, 0.0)
    ok_cd = r2 is None and r3 is None and e_t.can_decide(101.0)
    r4 = e_t.request_shot(101.0, 0.0, 0.0)
    ok_cd2 = r4 is not None and abs(r4["t_fire"] - 1.3) < 1e-9
    check("cooldown 1.0 s blocks early decisions; next t_fire=1.3", ok_cd and ok_cd2,
          f"r2={r2} r3={r3} r4_tfire={r4['t_fire'] if r4 else None}")
    n_before = len(e_t.shots)
    fl = e_t.flush()
    check("flush settles pending shot", len(fl) == 1 and len(e_t.shots) == n_before + 1,
          f"flushed={len(fl)}")

    # ---- 6) 4 板小陀螺：旋转板命中口径 ----
    cfg_sp = SimFireConfig(plate="small", distance_m=3.0, spin_dps=540.0, n_plates=4,
                           cooldown_s=1.07)
    e_sp = SimFireEngine(cfg_sp, t0_wall=100.0)
    # 6a) 对“当前正对板”直瞄（无提前）：扫 1 个自转周期（决策间隔 1.07 s，共 12 发）
    front = e_sp.plate_state_at(0.3)["plates"][0]["center"]
    y_f, p_f, _ = solve_launch_angles(front, e_sp.pivot, _ball(cfg_sp), exact=True)
    frm = 0.0
    shots_direct = []
    while frm < 12.0:
        t_dec = 100.0 + frm
        if e_sp.can_decide(t_dec):
            e_sp.request_shot(t_dec, y_f, p_f)
        out = e_sp.update(t_dec + 0.4, y_f, p_f)
        shots_direct.extend(out)
        frm += 0.4
    # 把剩余待发弹结算（若有）
    shots_direct.extend(e_sp.flush())
    n_d = len(shots_direct)
    k_d = sum(1 for s in shots_direct if s["hit_touch"])
    check("spin4 540dps direct aim at current front plate: fires but mostly misses (can't follow spin)",
          n_d >= 10 and k_d < n_d,
          f"shots={n_d} hits_touch={k_d} failures="
          f"{ {f: sum(1 for s in shots_direct if s['failure'] == f) for f in set(s['failure'] for s in shots_direct)} }")

    # 6b) 固定出膛时刻 t_fire=0.3，用相位对齐模型扫描 yaw 提前角 → 必须能找到命中
    e_scan = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=540.0,
                                         n_plates=4), t0_wall=100.0)
    # 按 h=0 相位（plate0 正对）
    hits_scan = []
    reasons_scan = set()
    for dyaw in np.arange(-30.0, 30.01, 0.5):
        e = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=540.0,
                                        n_plates=4), t0_wall=100.0)
        target0 = np.array([0.0, 3.0 - 0.35, cfg_sp.armor_height_m])
        y0, p0, _ = solve_launch_angles(target0, e.pivot, _ball(cfg_sp), exact=True)
        e.request_shot(100.0, y0 + float(dyaw), p0)
        e.update(100.4, y0 + float(dyaw), p0)
        s = e.shots[0]
        reasons_scan.add(s["failure"])
        if s["hit_touch"]:
            hits_scan.append((float(dyaw), s))
    ok_scan = len(hits_scan) >= 1 and all(0 <= s["plate_hit_index"] < 4 for _, s in hits_scan)
    check("spin4 scanning lead yaw finds hit_touch on rotating plate (plate_hit_index 0..3)",
          ok_scan, f"hits={len(hits_scan)} reasons={sorted(reasons_scan)} "
                   f"example_dyaw={hits_scan[0][0] if hits_scan else None}")

    # ---- 7) 统计 summary ----
    e_sum = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=0.0,
                                        n_plates=1), t0_wall=100.0)
    for k in range(3):
        e_sum.request_shot(100.0 + k * 1.0, yaw_e + (0.0 if k < 2 else 8.0), pitch_e)
        e_sum.update(100.0 + k * 1.0 + 0.4, yaw_e + (0.0 if k < 2 else 8.0), pitch_e)
    sm = e_sum.summary()
    ok_sum = (sm["n_shots"] == 3 and sm["n_hits_touch"] == 2 and
              abs(sm["hit_pct"] - 66.67) < 0.01 and
              sm["failure_counts"].get("crossed_plane_miss", 0) == 1 and
              sm["cep50_mm"] is not None and sm["cep90_mm"] is not None and
              sm["simfire_v"] == SIMFIRE_VERSION and
              "NOT real shots" in sm["note"] and
              sm["phase"]["aligned"] in (False, True))
    js = json.dumps({"summary": sm, "shots": [e_sum.serialize_shot(s) for s in e_sum.shots]})
    ok_js = isinstance(js, str) and len(js) > 200
    check("summary: n=3 hits=2 (66.67%), failure counts, CEP, JSON serializable",
          ok_sum and ok_js, f"n={sm['n_shots']} hits={sm['n_hits_touch']} "
                           f"pct={sm['hit_pct']} cep50={sm['cep50_mm']}")
    ok_pct = abs(percentile([1, 2, 3, 4], 50) - 2.5) < 1e-9 and percentile([], 50) == 0.0
    check("percentile helper linear interpolation", ok_pct)

    # ---- 8) live_simfire 程序：合成源端到端（双窗口渲染 + 扩展 trace + 安全红线）----
    import subprocess
    import tempfile
    import shutil
    import json as _json
    tmp = tempfile.mkdtemp(prefix="simfire_test_")
    try:
        trace_p = os.path.join(tmp, "trace.jsonl")
        rec_p = os.path.join(tmp, "rec.mp4")
        log_p = os.path.join(tmp, "detail.log")
        cmd = [sys.executable, "-m", "autoaim.live_simfire",
               "--config", "config/competition_live.yaml", "--source", "synthetic",
               "--detector", "threshold", "--seconds", "2.6", "--no-display",
               "--sim-spin", "0", "--sim-plates", "1", "--sim-distance", "3.515",
               "--sim-cooldown", "1.0", "--trace", trace_p, "--record", rec_p,
               "--log", log_p, "--session-id", "20261222_small_3m_0_static_80ms_r01"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=90)
        ok_rc = p.returncode == 0
        rows = []
        if os.path.exists(trace_p):
            with open(trace_p, encoding="utf-8") as fh:
                rows = [_json.loads(l) for l in fh if l.strip()]
        types = {}
        for r in rows:
            types[r.get("type")] = types.get(r.get("type"), 0) + 1
        frames = [r for r in rows if r.get("type") == "frame"]
        shots_r = [r for r in rows if r.get("type") == "shot"]
        FRAME_KEYS = ["type", "i", "video_frame", "wall", "t", "stamp", "loop_ms", "mode",
                      "dets", "pose_ok", "det_list", "lock", "lock_switch", "distance_m",
                      "yaw_raw", "pitch_raw", "yaw_cmd", "pitch_cmd", "lat_ms", "state_yaw",
                      "state_pitch", "dyaw", "dpitch", "status", "at_target", "fault", "tx",
                      "exp_us", "mean", "fps"]
        meta0 = rows[0] if rows else {}
        ok_trace = (bool(rows) and meta0.get("type") == "meta" and
                    meta0.get("trace_v") == 2 and "simfire" in meta0 and "smooth" in meta0)
        ok_frames = (types.get("frame", 0) >= 10 and
                     all(all(k in frames[0] for k in FRAME_KEYS) for _ in [0]) and
                     all(k in frames[0].get("ext", {}) for k in
                         ("trace_v", "det_list", "pose", "timing", "smooth", "state", "sim")) and
                     frames[0]["ext"]["det_list"] and
                     frames[0]["ext"]["det_list"][0].get("corners") is not None)
        ok_shots = (types.get("shot", 0) >= 2 and all(
            k in shots_r[0] for k in ("shot_id", "t_fire", "t_impact", "impact", "hit_touch",
                                      "hit_strict", "failure", "point_at_fire", "traj")) and
            shots_r[0]["failure"] in ("hit_touch", "crossed_plane_miss", "no_front_crossing"))
        summ = {}
        if os.path.exists(os.path.join(tmp, "simfire_summary.json")):
            with open(os.path.join(tmp, "simfire_summary.json"), encoding="utf-8") as fh:
                summ = _json.load(fh)
        ok_sum = (summ.get("n_shots", 0) >= 2 and "NOT real shots" in summ.get("note", ""))
        ok_rec = os.path.exists(rec_p) and os.path.getsize(rec_p) > 1000
        check("live_simfire e2e synthetic: rc=0, trace_v2 meta+frames+shots, summary, record",
              ok_rc and ok_trace and ok_frames and ok_shots and ok_sum and ok_rec,
              f"rc={p.returncode} types={types} sum={summ.get('n_shots')} "
              f"stderr_tail={p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ''}")

        # 双窗口视图渲染：形状/类型/包含关键文本区域不崩
        from autoaim.live_simfire import render_fire_view
        ev = SimFireEngine(SimFireConfig(plate="small", distance_m=3.0, spin_dps=540.0,
                                         n_plates=4), t0_wall=100.0)
        for k in range(4):
            ev.request_shot(100.0 + k * 1.07, 0.0, 2.0)
            ev.update(100.0 + k * 1.07 + 0.4, 0.0, 2.0)
        view = render_fire_view(ev, 4.2, session_id="SID")
        ok_view = (isinstance(view, np.ndarray) and view.shape == (690, 1080, 3) and
                   view.dtype == np.uint8 and int(view.max()) > 100)
        check("render_fire_view: 1080x690 BGR uint8 non-blank", ok_view,
              f"shape={getattr(view, 'shape', None)}")

        # 安全红线静态检查：live_simfire 的串口发送恒为 fire=False
        src_txt = open(os.path.join(ROOT, "autoaim", "live_simfire.py"),
                       encoding="utf-8").read()
        ok_safe = ("link.send(yaw_cmd, pitch_cmd, False," in src_txt and
                   "link.send(yaw_cmd, pitch_cmd, True" not in src_txt)
        check("live_simfire safety: serial send hardcoded fire=False", ok_safe)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rc = 0 if LOG.fail_n == 0 else 1
    LOG.finish()
    return rc


if __name__ == "__main__":
    raise SystemExit(run())
