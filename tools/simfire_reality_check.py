#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sim-only 三会话真实性对账工具（P2）。

用途（Bruce 上，仓库根目录）：
  /opt/autoaim-gpu-venv/bin/python tools/simfire_reality_check.py --selftest
  /opt/autoaim-gpu-venv/bin/python tools/simfire_reality_check.py \
      --ground-truth config/sim_reality_sessions.json \
      --out /tmp/sim_reality_report.json --table-out /tmp/sim_reality_report.txt

做什么
------
1. 读 `config/sim_reality_sessions.json`（真枪可见发弹/命中基线，sim-only 配置）。
2. 对每个会话调用 `sim_replay_check.replay_check()` 得到“真实云台指向回放命中集合”：
   - 有 C 板 `status&2` / `fire_fb_on` 边沿的会话（021209、035640）逐发回放；
   - 没有发弹事件的会话（003643 为 DRY-RUN，trace status 恒 1）标记
     `blocked_no_fire_events`，只列出视觉基线行，不伪造模拟结果。
3. 输出逐发对照表（JSON + 可选文本表）：
   - 每发：发弹时刻、脉宽、空推标记、ag_mode、观测 yaw_raw/distance、
     模拟 hit_touch/failure/u_mm/v_mm、真枪标签（若有）、是否一致；
   - 会话级：模拟命中集合 vs 真枪命中集合/计数（按 static/spin 分段）。
4. 只读 trace；不读取也不修改任何 live 文件，不启进程。
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_sibling(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


src = _load_sibling("sim_replay_check")

DEF_GT = os.path.join(ROOT, "config", "sim_reality_sessions.json")


def _f(v):
    return src._f(v)


def _mode_of(ag_mode):
    if ag_mode is None:
        return "unknown"
    s = str(ag_mode).lower()
    if "spin" in s:
        return "spin"
    if "static" in s:
        return "static"
    return "other"


def _median(vals):
    v = [float(x) for x in vals if x is not None]
    return float(statistics.median(v)) if v else None


def load_gt(path):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if not isinstance(d, dict) or "sessions" not in d:
        raise SystemExit("bad ground-truth file: %s" % path)
    return d


def shot_context(trace_path, wall_list, max_gap_s=0.25):
    """每个发弹时刻最近一帧的观测上下文（只读）。返回 [(wall, frame_dict_or_None)]。"""
    meta, frames, _ = src.load_trace(trace_path)
    walls, frows = src._frame_index(frames)
    out = []
    for w in wall_list:
        fw, f = src._frame_before(walls, frows, w, max_gap_s)
        ctx = None
        if f is not None:
            ctx = {
                "ag_mode": _mode_of(f.get("ag_mode")),
                "ag_mode_raw": f.get("ag_mode"),
                "yaw_raw_deg": _f(f.get("yaw_raw")),
                "obs_distance_m": _f(f.get("distance_m")),
                "frame_dt_s": round(fw - w, 4),
            }
        out.append(ctx)
    return out


def resolve_visual_events(gt, root=ROOT):
    """会话级视觉发弹事件文件（sim-only，P2-b）→ 绝对路径；未配置/不存在返回 None。"""
    rel = (gt or {}).get("visual_fire_events")
    if not rel:
        return None
    path = rel if os.path.isabs(rel) else os.path.join(root, rel)
    return path if os.path.exists(path) else None


def session_args(base_args, gt):
    """按会话覆盖弹道口径（003643 trace meta 为旧 nominal v0=15，实弹标定 12.0/0.0047718）
    与视觉发弹事件时刻偏置（P2-e）。"""
    a = copy.copy(base_args)
    sb = (gt or {}).get("sim_ballistics") or {}
    if sb.get("v0") is not None:
        a.v0 = float(sb["v0"])
    if sb.get("k_drag") is not None:
        a.k_drag = float(sb["k_drag"])
    fb = (gt or {}).get("visual_fire_time_bias_s")
    if fb is not None:
        a.fire_time_bias_s = float(fb)
    return a


def replay_session(trace_path, args=None, fire_events_path=None):
    """封装 replay_check：有发弹事件则回放，无则返回 error 结构（不抛异常）。"""
    a = args or src._default_args()
    try:
        return src.replay_check(trace_path, fire_events_path, a)
    except SystemExit as exc:
        return {"tool": "sim_replay_check", "trace": trace_path, "error": str(exc)}
    except Exception as exc:  # pragma: no cover - 防御性
        return {"tool": "sim_replay_check", "trace": trace_path,
                "error": "%s: %s" % (type(exc).__name__, exc)}


def compare_session(name, gt, rep, ctx_list=None, cfg=None):
    """把单会话基线（gt）与回放结果（rep）合成逐发对照表 + 集合对比。

    ctx_list: 与 gt['shot_indices'] 顺序一致的发弹时刻观测上下文列表（可为 None）。
    """
    gt = gt or {}
    hit_idx = list(gt.get("hit_indices") or [])
    miss_idx = list(gt.get("miss_indices") or [])
    label = {}
    for i in hit_idx:
        label[int(i)] = "hit"
    for i in miss_idx:
        label[int(i)] = "miss"

    result = {
        "session": name,
        "ground_truth": {
            "trace": gt.get("trace"),
            "visual_window_rel_s": gt.get("visual_window_rel_s"),
            "real_fire_events": gt.get("real_fire_events"),
            "n_visible": gt.get("n_visible"),
            "n_hit": gt.get("n_hit"),
            "n_miss": gt.get("n_miss"),
            "hit_split": gt.get("hit_split"),
            "n_dry_push": gt.get("n_dry_push"),
            "hit_set_labels": sorted(label),
            "label_source": gt.get("label_source"),
            "visual_fire_time_bias_s": gt.get("visual_fire_time_bias_s"),
        },
        "sim": None,
        "compare": None,
        "rows": [],
        "status": None,
        "config": cfg,
    }

    if rep is None or rep.get("error") or "shots" not in rep:
        err = None if rep is None else rep.get("error")
        result["status"] = "blocked_no_fire_events" if (err and "no fire_fb_on" in str(err)) else "blocked"
        result["sim"] = {"error": err, "evaluated": False}
        if label:
            for i in sorted(label):
                result["rows"].append({"i": i, "gt_label": label[i], "sim_hit_touch": None,
                                       "note": "sim not replayed (%s)" % result["status"]})
        result["compare"] = {
            "comparable": False,
            "reason": "trace 无发弹事件（%s），模拟命中集合无法与真枪逐发对齐" % err,
            "gt_hit_set": sorted(i for i in label if label[i] == "hit"),
            "sim_hit_set": None,
        }
        return result

    shots = rep.get("shots") or []
    result["status"] = "replayed"
    sim_hit_set = []
    sim_static_hits = 0
    sim_spin_hits = 0
    n_eval = 0
    for k, s in enumerate(shots):
        ctx = ctx_list[k] if (ctx_list is not None and k < len(ctx_list)) else None
        mode = (ctx or {}).get("ag_mode") or "unknown"
        row = {
            "i": s.get("i", k + 1),
            "t_on_rel": s.get("t_on_rel"),
            "pulse_s": s.get("pulse_s"),
            "dry_push": bool(s.get("dry_push")),
            "evaluated": bool(s.get("evaluated")),
            "ag_mode": mode,
            "obs_yaw_raw_deg": (ctx or {}).get("yaw_raw_deg"),
            "obs_distance_m": (ctx or {}).get("obs_distance_m"),
            "sim_hit_touch": s.get("hit_touch") if s.get("evaluated") else None,
            "sim_failure": s.get("failure") if s.get("evaluated") else None,
            "u_mm": s.get("u_mm"),
            "v_mm": s.get("v_mm"),
            "gt_label": label.get(int(s.get("i", k + 1))),
        }
        if s.get("evaluated") and not s.get("dry_push"):
            n_eval += 1
            if s.get("hit_touch"):
                sim_hit_set.append(int(row["i"]))
                if mode == "static":
                    sim_static_hits += 1
                elif mode == "spin":
                    sim_spin_hits += 1
        if row["gt_label"] is not None:
            row["agree"] = (bool(row["sim_hit_touch"]) == (row["gt_label"] == "hit"))
        result["rows"].append(row)

    result["sim"] = {
        "n_pulses": len(shots),
        "n_evaluated": n_eval,
        "n_dry_push": sum(1 for s in shots if s.get("dry_push")),
        "n_hit_touch": len(sim_hit_set),
        "sim_hit_set": sim_hit_set,
        "sim_static_hits": sim_static_hits,
        "sim_spin_hits": sim_spin_hits,
        "summary": rep.get("summary"),
        "config": rep.get("config"),
        "motion_anchor": rep.get("motion_anchor"),
    }

    comp = {"comparable": True, "gt_hit_set": sorted(i for i in label if label[i] == "hit") if label else None,
            "sim_hit_set": sim_hit_set}
    if label:
        tp = fp = fn = tn = 0
        for row in result["rows"]:
            g = row.get("gt_label")
            if g is None or row.get("sim_hit_touch") is None:
                continue
            sh = bool(row["sim_hit_touch"])
            gh = (g == "hit")
            if sh and gh:
                tp += 1
            elif sh and not gh:
                fp += 1
            elif not sh and gh:
                fn += 1
            else:
                tn += 1
        n = tp + fp + fn + tn
        comp.update({
            "mode": "per_shot_labels",
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n_paired": n,
            "n_agree": tp + tn,
            "agreement_pct": round(100.0 * (tp + tn) / n, 2) if n else None,
            "hit_set_exact": sorted(sim_hit_set) == comp["gt_hit_set"],
            "false_positive_shots": [r["i"] for r in result["rows"]
                                     if r.get("gt_label") == "miss" and r.get("sim_hit_touch")],
            "false_negative_shots": [r["i"] for r in result["rows"]
                                     if r.get("gt_label") == "hit" and r.get("sim_hit_touch") is False],
        })
    else:
        hs = gt.get("hit_split")
        comp.update({
            "mode": "aggregate_only",
            "note": "该会话无逐发真枪标签（%s）；按命中数/分段计数对比" % (gt.get("label_source") or "n/a"),
            "sim_hit_count": len(sim_hit_set),
            "gt_hit_count": gt.get("n_hit"),
            "hit_count_match": (gt.get("n_hit") is not None and len(sim_hit_set) == int(gt.get("n_hit"))),
        })
        if hs:
            comp["sim_hit_split"] = {"static": sim_static_hits, "spin": sim_spin_hits}
            comp["gt_hit_split"] = hs
            comp["hit_split_match"] = (sim_static_hits == int(hs.get("static", -1))
                                       and sim_spin_hits == int(hs.get("spin", -1)))
    comp["flags"] = _flags(name, gt, result, comp)
    result["compare"] = comp
    return result


def _flags(name, gt, result, comp):
    flags = []
    sim = result["sim"] or {}
    hs = gt.get("hit_split")
    if hs and comp.get("mode") == "aggregate_only":
        s = comp.get("sim_hit_split") or {}
        if s.get("spin", 0) and not int(hs.get("spin", 0)):
            flags.append("sim 在旋转段有 %d 中，而真枪旋转段 0 中（真枪命中全在静态）" % s["spin"])
        if int(hs.get("static", 0)) and not s.get("static", 0):
            flags.append("真枪静态 %d 中，sim 静态 0 中（几何/配置需按发核对）" % int(hs["static"]))
    cfg = (sim.get("config") or {})
    if result["rows"] and cfg.get("azimuth_deg") is not None:
        st = [r["obs_yaw_raw_deg"] for r in result["rows"]
              if r.get("ag_mode") == "static" and r.get("obs_yaw_raw_deg") is not None]
        sp = [r["obs_yaw_raw_deg"] for r in result["rows"]
              if r.get("ag_mode") == "spin" and r.get("obs_yaw_raw_deg") is not None]
        if st and sp:
            dst = abs(_median(st) - float(cfg["azimuth_deg"]))
            dsp = abs(_median(sp) - float(cfg["azimuth_deg"]))
            if dst > 1.0 and dst > 2.0 * max(1e-6, dsp):
                flags.append("全局 cfg.azimuth=%.2f° 由 spin 段观测中位主导；static 段观测中位 %.2f°（差 %.2f°），"
                             "静态发次回放几何被污染" % (cfg["azimuth_deg"], _median(st), dst))
    gt_win = (gt.get("visual_window_rel_s") or None)
    if gt_win and result["rows"]:
        ts = [r.get("t_on_rel") for r in result["rows"] if r.get("t_on_rel") is not None]
        if ts and (min(ts) < gt_win[0] - 5 or max(ts) > gt_win[1] + 5):
            flags.append("collision")
    return flags


def run_all(gt_path, sessions=None, args=None):
    gt = load_gt(gt_path)
    a = args or src._default_args()
    out = {"tool": "simfire_reality_check", "ground_truth_file": gt_path, "sessions": {}}
    for name, g in gt.get("sessions", {}).items():
        if sessions and name not in sessions:
            continue
        trace = g.get("trace")
        fe = resolve_visual_events(g)
        rep = replay_session(trace, session_args(a, g), fe) if trace and os.path.exists(trace) else {
            "error": "trace missing: %s" % trace}
        # 逐发观测上下文（仅回放成功时提供）
        ctx_list = None
        if rep and not rep.get("error") and rep.get("shots"):
            walls = [_f(s.get("t_on_wall")) for s in rep["shots"]]
            ctx_list = shot_context(trace, [w for w in walls if w is not None])
        rec = compare_session(name, g, rep, ctx_list, (rep or {}).get("config"))
        out["sessions"][name] = rec
    return out


def render_table(report):
    lines = []
    for name, rec in report["sessions"].items():
        gt = rec["ground_truth"]
        lines.append("== %s  [%s] ==" % (name, rec["status"]))
        lines.append("  GT: visible=%s hit=%s miss=%s split=%s dry=%s window=%s" % (
            gt.get("n_visible"), gt.get("n_hit"), gt.get("n_miss"),
            gt.get("hit_split"), gt.get("n_dry_push"), gt.get("visual_window_rel_s")))
        comp = rec.get("compare") or {}
        lines.append("  compare: %s" % json.dumps({k: comp.get(k) for k in (
            "mode", "gt_hit_set", "sim_hit_set", "tp", "fp", "fn", "tn", "n_paired", "n_agree",
            "agreement_pct", "hit_set_exact", "sim_hit_count", "gt_hit_count", "hit_count_match",
            "sim_hit_split", "gt_hit_split", "hit_split_match", "false_positive_shots",
            "false_negative_shots") if k in comp}, ensure_ascii=False))
        for fl in comp.get("flags") or []:
            lines.append("  FLAG: %s" % fl)
        lines.append("   i  t_on_rel  pulse   dry  mode    obsYaw  obsDist  simHit fail                   u_mm    v_mm  gt")
        for r in rec["rows"]:
            def fmt(v, spec="%s"):
                return "-" if v is None else (spec % v)
            lines.append("  %2s  %7s  %5s  %4s  %-6s  %6s  %6s  %5s  %-20s  %6s  %6s  %s" % (
                r.get("i"), fmt(r.get("t_on_rel"), "%.3f"), fmt(r.get("pulse_s"), "%.3f"),
                "Y" if r.get("dry_push") else "n", r.get("ag_mode", "-"),
                fmt(r.get("obs_yaw_raw_deg"), "%.2f"), fmt(r.get("obs_distance_m"), "%.3f"),
                fmt(r.get("sim_hit_touch")), str(r.get("sim_failure") or "-")[:20],
                fmt(r.get("u_mm"), "%.1f"), fmt(r.get("v_mm"), "%.1f"),
                r.get("gt_label") or ("(sim miss)" if r.get("sim_hit_touch") is False else
                                      ("(sim hit)" if r.get("sim_hit_touch") else "-"))))
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- selftest
def selftest():
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print("[selftest] %-52s %s %s" % (name, "PASS" if cond else "FAIL", detail))

    # 1) 逐发标签对比
    gt = {"hit_indices": [1, 3], "miss_indices": [2, 4], "n_visible": 4, "n_hit": 2,
          "n_miss": 2, "label_source": "synthetic"}
    shots = [
        {"i": 1, "t_on_rel": 1.0, "pulse_s": 0.2, "dry_push": False, "evaluated": True,
         "hit_touch": True, "failure": "hit_touch", "u_mm": 0.0, "v_mm": 10.0},
        {"i": 2, "t_on_rel": 2.0, "pulse_s": 0.2, "dry_push": False, "evaluated": True,
         "hit_touch": False, "failure": "crossed_plane_miss", "u_mm": 100.0, "v_mm": 5.0},
        {"i": 3, "t_on_rel": 3.0, "pulse_s": 0.2, "dry_push": False, "evaluated": True,
         "hit_touch": False, "failure": "crossed_plane_miss", "u_mm": -110.0, "v_mm": 2.0},
        {"i": 4, "t_on_rel": 4.0, "pulse_s": 0.2, "dry_push": False, "evaluated": True,
         "hit_touch": False, "failure": "crossed_plane_miss", "u_mm": 130.0, "v_mm": 1.0},
    ]
    rep = {"shots": shots, "summary": {}, "config": {"azimuth_deg": 0.0},
           "motion_anchor": {}}
    ctx = [{"ag_mode": "static", "yaw_raw_deg": 0.0, "obs_distance_m": 3.0}] * 4
    rec = compare_session("t1", gt, rep, ctx, rep["config"])
    c = rec["compare"]
    chk("per-shot: tp/fp/fn/tn = 1/0/1/2", (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 0, 1, 2),
        str((c["tp"], c["fp"], c["fn"], c["tn"])))
    chk("per-shot: complete-pair-processed = 4", c["n_paired"] == 4 and c["n_agree"] == 3,
        "paired=%s agree=%s" % (c["n_paired"], c["n_agree"]))
    chk("per-shot: hit_set mismatch flagged",
        c["hit_set_exact"] is False and c["false_negative_shots"] == [3],
        str(c["false_negative_shots"]))

    # 2) 空推不计入分母
    shots2 = [dict(shots[0]), dict(shots[1])]
    shots2.append({"i": 3, "t_on_rel": 3.0, "pulse_s": 0.01, "dry_push": True,
                   "evaluated": True, "hit_touch": True, "failure": "hit_touch",
                   "u_mm": 0.0, "v_mm": 0.0})
    rep2 = {"shots": shots2, "summary": {}, "config": {}, "motion_anchor": {}}
    rec2 = compare_session("t2", {"hit_indices": [1], "miss_indices": [2], "n_hit": 1,
                                  "n_visible": 2}, rep2, None, None)
    chk("dry_push excluded from sim hit set",
        rec2["sim"]["sim_hit_set"] == [1] and rec2["sim"]["n_dry_push"] == 1
        and rec2["sim"]["n_evaluated"] == 2,
        "hit_set=%s eval=%s" % (rec2["sim"]["sim_hit_set"], rec2["sim"]["n_evaluated"]))

    # 3) 仅聚合基线（021209 型）
    gt3 = {"n_visible": 22, "n_hit": 4, "n_miss": 18, "hit_split": {"static": 4, "spin": 0},
           "label_source": "handoff"}
    shots3 = [
        {"i": 1, "dry_push": False, "evaluated": True, "hit_touch": False,
         "failure": "miss", "u_mm": -100.0, "v_mm": 0.0},
        {"i": 5, "dry_push": False, "evaluated": True, "hit_touch": True,
         "failure": "hit_touch", "u_mm": -50.0, "v_mm": 10.0},
    ]
    ctx3 = [{"ag_mode": "static", "yaw_raw_deg": 3.6, "obs_distance_m": 3.2},
            {"ag_mode": "spin", "yaw_raw_deg": 8.2, "obs_distance_m": 3.2}]
    rep3 = {"shots": shots3, "summary": {}, "config": {"azimuth_deg": 8.2}, "motion_anchor": {}}
    rec3 = compare_session("t3", gt3, rep3, ctx3, rep3["config"])
    c3 = rec3["compare"]
    chk("aggregate: mode & counts (sim 1 vs gt 4)",
        c3["mode"] == "aggregate_only" and c3["sim_hit_count"] == 1
        and c3["gt_hit_count"] == 4 and c3["hit_count_match"] is False,
        "mode=%s sim=%s gt=%s" % (c3["mode"], c3["sim_hit_count"], c3["gt_hit_count"]))
    chk("aggregate: split mismatch flagged",
        c3["hit_split_match"] is False and c3["sim_hit_split"] == {"static": 0, "spin": 1},
        str(c3["sim_hit_split"]))
    chk("aggregate: static geometry contamination flagged",
        any("azimuth" in f for f in c3["flags"]), str(c3["flags"]))

    # 4) 无发弹事件 → blocked，只输出 GT 行
    gt4 = {"hit_indices": [3, 5], "miss_indices": [1, 2], "n_visible": 4, "n_hit": 2,
           "n_miss": 2, "label_source": "figure"}
    rec4 = compare_session("t4", gt4, {"error": "no fire_fb_on events"}, None, None)
    chk("blocked: no_fire_events status", rec4["status"] == "blocked_no_fire_events")
    chk("blocked: GT rows preserved and hit set reported",
        len(rec4["rows"]) == 4 and rec4["compare"]["gt_hit_set"] == [3, 5]
        and rec4["compare"]["comparable"] is False, str(rec4["compare"]["gt_hit_set"]))
    # 5) 视觉发弹事件解析（P2-b）：相对路径命中 / 缺失回退 None
    import tempfile
    base = src._default_args()
    a5 = session_args(base, {"sim_ballistics": {"v0": 12.0, "k_drag": 0.0047718}})
    chk("per-session sim_ballistics override (base untouched)",
        a5.v0 == 12.0 and a5.k_drag == 0.0047718 and base.v0 is None and base.k_drag is None,
        "v0=%r k=%r" % (a5.v0, a5.k_drag))
    a6 = session_args(base, {"visual_fire_time_bias_s": -0.13})
    chk("per-session visual_fire_time_bias override (base untouched)",
        a6.fire_time_bias_s == -0.13 and base.fire_time_bias_s == 0.0,
        "bias=%r base=%r" % (a6.fire_time_bias_s, base.fire_time_bias_s))
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "ev.jsonl"), "w", encoding="utf-8") as fh:
            fh.write('{"type":"fire_fb_on","wall":1.0}\n')
        chk("visual_fire_events: resolved to existing path",
            resolve_visual_events({"visual_fire_events": "ev.jsonl"}, td) == os.path.join(td, "ev.jsonl"))
        chk("visual_fire_events: missing path -> None (fallback to trace status)",
            resolve_visual_events({"visual_fire_events": "nope.jsonl"}, td) is None
            and resolve_visual_events({}, td) is None)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="sim-only: three-session reality reconciliation")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ground-truth", default=DEF_GT)
    ap.add_argument("--sessions", default=None, help="comma separated subset, e.g. 003643,021209,035640")
    ap.add_argument("--out", default=None)
    ap.add_argument("--table-out", default=None)
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.ground_truth and (a.out or a.table_out or a.sessions):
        sess = [s.strip() for s in a.sessions.split(",") if s.strip()] if a.sessions else None
        rep = run_all(a.ground_truth, sess)
        txt = render_table(rep)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                json.dump(rep, fh, ensure_ascii=False, indent=1)
        if a.table_out:
            with open(a.table_out, "w", encoding="utf-8") as fh:
                fh.write(txt + "\n")
        if not a.out or not a.table_out:
            print(txt)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
