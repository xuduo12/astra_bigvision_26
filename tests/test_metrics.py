#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指标复算链单测（SESSION_PIPELINE_CONTRACT v1 §6/§7.1）。

覆盖：
1) autoaim/metrics.py 纯计算：百分位/线性插值、合成 trace 正常值、空帧、全 pose_ok=false、
   字段缺失（输出 null 而不是 0）、锁定切换与连续性、settle/overshoot 构造序列、CEP 已知值、
   板面边界闭区间、门禁 PASS/FAIL。
2) tools/analyze_session.py CLI：trace 优先、1 Hz 文本回退、产出 analysis.txt/metrics.json/metrics.csv、
   CSV 列与模板完全一致、退出码 0/2/3、--all 汇总与坏会话 WARN 跳过。
3) 真实历史日志回归：logs/nuc_20261221/{static,dynamic,highfps,balanced}_test.log 以 1 Hz 回退复算，
   数值与现有 tools/analyze_live_log.py 对齐（该工具不输出 hit，hit 用累计/粗口径核对）。

写法与 tests/test_all.py 一致：每项 [PASS]/[FAIL]，失败退出非零，可独立运行：
    python3 tests/test_metrics.py
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)          # AA_ROOT = deploy/autoaim_competition
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog
from autoaim import metrics as M

LOG = None
TMP_DIRS = []


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def approx(a, b, tol=1e-6):
    try:
        return a is not None and abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def close(a, b, tol):
    return a is not None and abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------
# 合成帧 helpers
# ---------------------------------------------------------------------------

def _mk_frame(i, t, *, wall=None, pose=False, dets=0, lock=None, dyaw=None,
              dpitch=None, dist=None, lat=None, loop_ms=None, have_lock=True):
    f = {
        "pose_ok": pose,
        "dets": dets,
        "t": float(t),
        "wall": float(wall if wall is not None else 1000.0 + t),
        "loop_ms": loop_ms,
        "dyaw": dyaw,
        "dpitch": dpitch,
        "distance_m": dist,
        "lat_ms": lat,
        "exp_us": 80000.0,
    }
    if have_lock:
        f["lock"] = lock
    return f


def _settle_frames():
    """构造：先 0.5 s 无目标，再出现目标，dyaw +5°→0 收敛后反向超调到 -1.2°。"""
    frames = []
    for i in range(5):  # t=0.0..0.4，无目标
        frames.append(_mk_frame(i, round(i * 0.1, 3), pose=False, dets=0, lock=None))
    seq = [5.0, 4.0, 3.0, 2.0, 1.0, 0.4, 0.3, 0.2, 0.1, 0.0, -1.2, -0.6, -0.2, 0.0, 0.1]
    for k, dy in enumerate(seq):
        i = 5 + k
        frames.append(_mk_frame(i, round(i * 0.1, 3), pose=True, dets=1,
                                lock=1 if i < 18 else 2, dyaw=dy, dpitch=0.0,
                                dist=3.0, lat=45.0, loop_ms=100.0 if i else None))
    return frames


def _trace_jsonl(frames, meta=None):
    lines = [json.dumps(meta or {
        "type": "meta", "trace_v": 1, "session_id": "synthetic_trace",
        "started_wall": 1000.0, "started_iso": "2026-12-22T10:00:00+08:00",
        "profile": "static", "source": "synthetic", "camera": {"fps_actual": 10.0},
        "ballistics": {"bias_pitch_deg": 0.0},
    }, ensure_ascii=False)]
    for f in frames:
        row = dict(f)
        row["type"] = "frame"
        lines.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(lines) + "\n"


def _meta(sid, target_type="small_armor", distance=3.0, motion="static"):
    return {
        "session_id": sid,
        "date": "2026-12-22T10:00:00+08:00",
        "operator": "tester",
        "safety_officer": "tester",
        "target": {"type": target_type, "color": "red", "distance_m": distance,
                   "yaw_deg": 0.0, "pitch_deg": 0.0, "motion": motion},
        "lighting": {"extra_light": False, "lux_estimate": None},
        "camera": {"exposure_us": 80000, "fps_actual": None},
        "software": {"firmware_hex": "v1.3-test"},
        "notes": "",
    }


def _write_session(sdir, *, frames=None, trace_meta=None, detail_text=None, meta=None):
    os.makedirs(os.path.join(sdir, "logs"), exist_ok=True)
    if trace_meta is not None or frames is not None:
        with open(os.path.join(sdir, "logs", "live_follow.trace.jsonl"), "w",
                  encoding="utf-8") as fh:
            fh.write(_trace_jsonl(frames or [], trace_meta))
    if detail_text is not None:
        with open(os.path.join(sdir, "logs", "live_follow_detail.log"), "w",
                  encoding="utf-8") as fh:
            fh.write(detail_text)
    if meta is not None:
        with open(os.path.join(sdir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False)


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools", "analyze_session.py"), *args],
        cwd=ROOT, capture_output=True, text=True)


def _new_tmp(prefix="aa_metrics_test_"):
    d = tempfile.mkdtemp(prefix=prefix, dir=tempfile.gettempdir())
    TMP_DIRS.append(d)
    return d


def _load_metrics(sdir):
    with open(os.path.join(sdir, "metrics.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _template_header():
    path = os.path.join(REPO, "docs", "plan", "templates", "metrics_template.csv")
    with open(path, encoding="utf-8") as fh:
        return fh.readline().strip()


# ---------------------------------------------------------------------------
# 1. 基础统计
# ---------------------------------------------------------------------------

def test_percentile():
    check("百分位：空样本 → None", M.percentile([], 50.0) is None)
    check("百分位：单样本 → 自身", M.percentile([7.5], 90.0) == 7.5)
    check("百分位：P50 线性插值 [1,2,3,4] → 2.5", approx(M.percentile([1, 2, 3, 4], 50), 2.5))
    check("百分位：P90 [1,2,3,4] → 3.7", approx(M.percentile([1, 2, 3, 4], 90), 3.7))
    check("百分位：P0/P100 → 端点",
          approx(M.percentile([3, 1, 2], 0), 1.0) and approx(M.percentile([3, 1, 2], 100), 3.0))
    check("百分位：q 越界被夹紧", approx(M.percentile([10, 20], -5), 10.0)
          and approx(M.percentile([10, 20], 150), 20.0))
    check("RMS：空 → None、[3,4] → sqrt(12.5)",
          M.rms([]) is None and approx(M.rms([3, 4]), math.sqrt(12.5)))
    check("标准差：总体 ddof=0 [0,10,20,30,40] → sqrt(200)",
          approx(M.std([0, 10, 20, 30, 40]), math.sqrt(200)))


# ---------------------------------------------------------------------------
# 2. 合成 trace 正常值
# ---------------------------------------------------------------------------

def test_synthetic_normal():
    frames = [
        _mk_frame(0, 0.0, pose=False, dets=0),
        _mk_frame(1, 0.6, pose=False, dets=0),
        _mk_frame(2, 0.7, pose=True, dets=2, lock=1, dyaw=1.0, dpitch=0.2,
                  dist=3.0, lat=40.0, loop_ms=100.0),
        _mk_frame(3, 0.8, pose=True, dets=2, lock=1, dyaw=-2.0, dpitch=-0.2,
                  dist=3.0, lat=50.0, loop_ms=100.0),
        _mk_frame(4, 0.9, pose=True, dets=1, lock=2, dyaw=0.0, dpitch=0.0,
                  dist=3.0, lat=60.0, loop_ms=100.0),
        _mk_frame(5, 1.0, pose=True, dets=1, lock=2, dyaw=0.0, dpitch=0.0,
                  dist=3.0, lat=None, loop_ms=100.0),
    ]
    m = M.compute_metrics(frames, mode="static", plate="auto", provenance="trace",
                          session_meta=_meta("s"))
    check("合成 trace：n_frames=6", m["n_frames"] == 6)
    check("合成 trace：hit_pct_frame=4/6*100", approx(m["hit_pct_frame"], 100.0 * 4 / 6))
    check("合成 trace：duration=max(t)=1.0", approx(m["duration_s"], 1.0))
    check("合成 trace：no_det_gap=0.6+median(loop)=0.1 → 0.7",
          approx(m["no_det_gap_max_s"], 0.7))
    check("合成 trace：lock_switch_count=1（首次上锁不计，T1→T2 计 1）",
          m["lock_switch_count"] == 1, str(m["lock_switch_count"]))
    check("合成 trace：lock_target_switch_count=1", m["lock_target_switch_count"] == 1)
    check("合成 trace：lock_max_hold=0.1、continuity=10%",
          approx(m["lock_max_hold_s"], 0.1) and approx(m["lock_continuity_pct"], 10.0))
    check("合成 trace：dyaw rms=sqrt(5/4)、max=2",
          approx(m["dyaw_rms_deg"], math.sqrt(5.0 / 4.0)) and approx(m["dyaw_max_deg"], 2.0))
    check("合成 trace：dpitch rms=sqrt(0.08/4)、max=0.2",
          approx(m["dpitch_rms_deg"], math.sqrt(0.08 / 4.0)) and approx(m["dpitch_max_deg"], 0.2))
    check("合成 trace：aim_rms=sqrt(5.08/4)、aim_max=2",
          approx(m["aim_rms_deg"], math.sqrt(5.08 / 4.0)) and approx(m["aim_max_deg"], 2.0))
    check("合成 trace：fps_real=(6-1)/1.0=5", approx(m["fps_real"], 5.0))
    check("合成 trace：lat mean=50、p95=59",
          approx(m["lat_ms_mean"], 50.0) and approx(m["lat_ms_p95"], 59.0))
    check("合成 trace：target 事件 1 个但未收敛（settle_s=null）",
          m.get("n_target_events") == 1 and m["settle_s"] is None
          and m["settle_n_unsettled"] == 1,
          f"events={m.get('n_target_events')} unsettled={m['settle_n_unsettled']}")
    check("合成 trace：虚拟落点 4 帧，板面 small 命中 3/4=75%",
          m["n_impact_frames"] == 4 and approx(m["plate_hit_pct"], 75.0),
          f"n={m['n_impact_frames']} hit={m['plate_hit_pct']}")
    check("合成 trace：plate=small 133.797×52.081（auto 读 meta）",
          approx(m["plate_w_mm"], 133.797) and approx(m["plate_h_mm"], 52.081))
    check("合成 trace：无 NaN/Inf",
          all(not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))
              for v in m.values() if isinstance(v, float)))
    gate = M.evaluate_gate(m, "static")
    check("合成 trace：static 门禁 FAIL（hit<95）", gate["status"] == "FAIL")
    return m


# ---------------------------------------------------------------------------
# 3. 边界：空帧 / 全 pose_ok=false / 字段缺失
# ---------------------------------------------------------------------------

def test_empty_and_degenerate():
    m = M.compute_metrics([], mode="static", provenance="trace")
    check("空帧：n_frames=0 且命中/误差/落点全部 null",
          m["n_frames"] == 0 and m["hit_pct_frame"] is None and m["dyaw_rms_deg"] is None
          and m["settle_s"] is None and m["cep50_mm"] is None and m["fps_real"] is None)
    check("空帧：duration_s=null", m["duration_s"] is None)
    gate = M.evaluate_gate(m, "static")
    check("空帧：门禁 FAIL（无实际值不能判 PASS）", gate["status"] == "FAIL"
          and all(i["status"] == "FAIL" for i in gate["items"]))

    bad = [_mk_frame(i, round(i * 0.1, 3), pose=False, dets=0, loop_ms=100.0)
           for i in range(11)]
    m = M.compute_metrics(bad, mode="static", provenance="trace")
    check("全 pose_ok=false：hit=0%（有样本时 0 是真实值）",
          approx(m["hit_pct_frame"], 0.0))
    check("全 pose_ok=false：gap=1.0+0.1=1.1 s", approx(m["no_det_gap_max_s"], 1.1),
          str(m["no_det_gap_max_s"]))
    check("全 pose_ok=false：n_det_zero_runs=1", m["n_det_zero_runs"] == 1)
    check("全 pose_ok=false：static 门禁 FAIL", M.evaluate_gate(m, "static")["status"] == "FAIL")

    minimal = [{"pose_ok": True, "t": float(i), "wall": 2000.0 + i} for i in range(3)]
    m = M.compute_metrics(minimal, mode="static", provenance="trace",
                          session_meta=_meta("m"))
    check("字段缺失：hit 仍可算（pose_ok 存在）", approx(m["hit_pct_frame"], 100.0))
    check("字段缺失：dyaw/dpitch/lat 全部 null（不是 0）",
          m["dyaw_rms_deg"] is None and m["dpitch_rms_deg"] is None
          and m["lat_ms_mean"] is None and m["aim_rms_deg"] is None)
    check("字段缺失：lock 字段缺失 → 锁定指标 null",
          m["lock_switch_count"] is None and m["lock_max_hold_s"] is None
          and m["lock_continuity_pct"] is None)
    check("字段缺失：无距离/角速度 → 虚拟落点 null",
          m["n_impact_frames"] == 0 and m["cep50_mm"] is None)
    check("字段缺失：fps_real 用 wall 跨度 (3-1)/2=1.0",
          approx(m["fps_real"], 1.0), str(m["fps_real"]))


# ---------------------------------------------------------------------------
# 4. 锁定切换 / 连续性
# ---------------------------------------------------------------------------

def test_lock_switching():
    locks = [None, 1, 1, 1, 2, 2, None, None, 3, 3]
    frames = [_mk_frame(i, float(i), pose=True, dets=1, lock=locks[i],
                        dyaw=0.0, dpitch=0.0, dist=3.0) for i in range(len(locks))]
    m = M.compute_metrics(frames, mode="static", provenance="trace")
    # 变化：None→1 首次上锁不计；1→2、2→None、None→3 共 3 次
    check("锁定：相邻变化 3 次（含丢失/重捕，首次上锁不计）",
          m["lock_switch_count"] == 3, str(m["lock_switch_count"]))
    check("锁定：纯目标切换 2 次（T1→T2、T2→T3）",
          m["lock_target_switch_count"] == 2, str(m["lock_target_switch_count"]))
    check("锁定：最长连续保持 2.0 s", approx(m["lock_max_hold_s"], 2.0))
    check("锁定：连续性 2/9=22.22%", approx(m["lock_continuity_pct"], 200.0 / 9.0))
    check("锁定：distinct=3", m["lock_distinct_count"] == 3)


# ---------------------------------------------------------------------------
# 5. settle / overshoot 构造序列
# ---------------------------------------------------------------------------

def test_settle_overshoot():
    frames = _settle_frames()
    m = M.compute_metrics(frames, mode="static", provenance="trace",
                          session_meta=_meta("s"))
    check("settle：1 个目标出现事件", m.get("n_target_events") == 1, str(m.get("n_target_events")))
    check("settle：事件 t=0.5，首次进 ±0.5° 且持续≥0.3s → settle=0.5 s",
          approx(m["settle_s"], 0.5), str(m["settle_s"]))
    check("settle：n_events=1、min=max=0.5", m["settle_n_events"] == 1
          and approx(m["settle_min_s"], 0.5) and approx(m["settle_max_s"], 0.5))
    check("overshoot：进入前 sign0=+、后向峰值 -1.2° → 0.7°",
          approx(m["overshoot_deg"], 0.7), str(m["overshoot_deg"]))
    check("overshoot：n_events=1、max=0.7、approach≈5",
          m["overshoot_n_events"] == 1 and approx(m["overshoot_max_deg"], 0.7)
          and approx(m["overshoot_approach_median_deg"], 5.0))

    # 不收敛：dyaw 一直 2°，永远进不了 ±0.5°
    nev = [_mk_frame(i, round(i * 0.1, 3), pose=False, dets=0) for i in range(5)]
    nev += [_mk_frame(5 + k, round((5 + k) * 0.1, 3), pose=True, dets=1, lock=1,
                      dyaw=2.0, dpitch=2.0, dist=3.0) for k in range(10)]
    m2 = M.compute_metrics(nev, mode="static", provenance="trace")
    check("settle：不收敛 → settle_s=null 且 unsettled=1",
          m2["settle_s"] is None and m2["settle_n_unsettled"] == 1
          and m2["overshoot_deg"] is None)


# ---------------------------------------------------------------------------
# 6. CEP 已知值 / 板面边界
# ---------------------------------------------------------------------------

def test_cep_and_plate():
    radii = [0.0, 10.0, 20.0, 30.0, 40.0]
    frames = []
    for i, r in enumerate(radii):
        dyaw = math.degrees(math.atan(r / 1000.0))  # d=1 m → x=1000*tan(dyaw)=r mm
        frames.append(_mk_frame(i, round(i * 0.1, 3), pose=True, dets=1, lock=1,
                                dyaw=dyaw, dpitch=0.0, dist=1.0, lat=30.0, loop_ms=100.0))
    m = M.compute_metrics(frames, mode="static", provenance="trace",
                          session_meta=_meta("cep"))
    # 线性插值：n=5，P50 pos=2.0→20；P90 pos=3.6→30+0.6*10=36
    check("CEP：半径 [0,10,20,30,40] → CEP50=20", approx(m["cep50_mm"], 20.0, 1e-6),
          str(m["cep50_mm"]))
    check("CEP：半径 [0,10,20,30,40] → CEP90=36", approx(m["cep90_mm"], 36.0, 1e-6),
          str(m["cep90_mm"]))
    check("CEP：impact_x 均值=20、sx=sqrt(200)、sy=0",
          approx(m["impact_x_mm"], 20.0, 1e-6)
          and approx(m["impact_2d_std_mm"]["sx"], math.sqrt(200.0), 1e-6)
          and approx(m["impact_2d_std_mm"]["sy"], 0.0, 1e-6))
    check("CEP：小靶面全命中 100%（x≤40mm、y=0）", approx(m["plate_hit_pct"], 100.0))

    hw, hh = 133.797 / 2.0, 52.081 / 2.0
    pts = [{"x_mm": hw, "y_mm": hh}]                       # 恰在边界：算命中
    check("板面：|x|=w/2 ∧ |y|=h/2（闭区间）算命中",
          M.plate_hit_mask(pts, 133.797, 52.081) == [True])
    pts2 = [{"x_mm": hw + 1e-6, "y_mm": 0.0},
            {"x_mm": 0.0, "y_mm": hh + 1e-6},
            {"x_mm": hw, "y_mm": hh}]
    s = M.summarize_impacts(pts2, 133.797, 52.081)
    check("板面：超出边界 1e-6 即不命中 → 1/3=33.33%",
          s["plate_hit_pct"] is not None and close(s["plate_hit_pct"], 100.0 / 3.0, 1e-9),
          str(s["plate_hit_pct"]))


# ---------------------------------------------------------------------------
# 7. 门禁 PASS/FAIL
# ---------------------------------------------------------------------------

def test_gate():
    ok_static = {"hit_pct_frame": 99.0, "dyaw_rms_deg": 0.1, "dpitch_rms_deg": 0.1,
                 "no_det_gap_max_s": 0.2}
    g = M.evaluate_gate(ok_static, "static")
    check("门禁：static PASS（hit=99,dyaw=.1,dpitch=.1,gap=.2）", g["status"] == "PASS"
          and len(g["items"]) == 4 and g["gate"] == "G1/G2")
    bad_static = dict(ok_static, hit_pct_frame=90.0)
    g = M.evaluate_gate(bad_static, "static")
    check("门禁：static FAIL（hit=90<95），逐项状态可读",
          g["status"] == "FAIL" and g["items"][0]["status"] == "FAIL"
          and g["items"][1]["status"] == "PASS")
    ok_dyn = {"hit_pct_frame": 85.0, "dyaw_rms_deg": 1.0, "aim_max_deg": 2.5}
    g = M.evaluate_gate(ok_dyn, "dynamic")
    check("门禁：dynamic PASS（G3，hit=85,dyaw=1.0,max=2.5）", g["status"] == "PASS"
          and g["gate"] == "G3")
    g = M.evaluate_gate({"hit_pct_frame": 79.0, "dyaw_rms_deg": 1.0, "aim_max_deg": 2.5},
                        "dynamic")
    check("门禁：dynamic FAIL（hit=79<80）", g["status"] == "FAIL")
    g = M.evaluate_gate({"hit_pct_frame": 85.0, "dyaw_rms_deg": 2.0, "aim_max_deg": 3.1},
                        "balanced")
    check("门禁：balanced 复用 G3（dyaw/max 超限 → FAIL）", g["status"] == "FAIL"
          and g["items"][1]["status"] == "FAIL" and g["items"][2]["status"] == "FAIL")
    g = M.evaluate_gate({"hit_pct_frame": None, "dyaw_rms_deg": 0.1,
                         "dpitch_rms_deg": 0.1, "no_det_gap_max_s": 0.1}, "static")
    check("门禁：实际值 null → FAIL（不把缺值当 0 蒙混）", g["status"] == "FAIL")


# ---------------------------------------------------------------------------
# 8. 解析器
# ---------------------------------------------------------------------------

def test_parsers():
    text = ('{"type":"meta","trace_v":1}\n'
            'not json\n'
            '{"type":"frame","i":0,"t":0.0,"wall":10.0,"pose_ok":true,"dets":1,'
            '"lock":"T3","dyaw":0.5,"dpitch":-0.2,"distance_m":3.0,"lat_ms":42,"loop_ms":null}\n')
    p = M.parse_trace_text(text)
    check("解析 trace：meta/帧/坏行计数正确",
          p["meta"].get("trace_v") == 1 and len(p["frames"]) == 1 and p["skipped"] == 1)
    f = p["frames"][0]
    check("解析 trace：字段归一化（lock='T3'→3，loop_ms=null）",
          f["lock"] == 3 and f["loop_ms"] is None and approx(f["dyaw"], 0.5))
    try:
        M.parse_trace_text('{"type":"frame","i":0}\n')
        ok = False
    except M.TraceFormatError:
        ok = True
    check("解析 trace：首行非 meta → TraceFormatError", ok)

    detail = ('camera actual_fps 49.9 requested_fps 50.0\n'
              't=1.1 frames=18 dets=0 hit=0% mode=full mean=36 exp=20000.0us dist=0.00 '
              'yaw_raw=None yaw_cmd=None pitch_raw=None pitch_cmd=None lat=None lock=None '
              'ranks=[] state=(+89.88,+13.75) dyaw=None dpitch=None status=0x00 at=N fault=3 tx=0\n'
              't=2.1 frames=36 dets=2 hit=50% mode=roi mean=36 exp=20000.0us dist=3.10 '
              'yaw_raw=1.0 yaw_cmd=1.2 pitch_raw=0.5 pitch_cmd=0.6 lat=41.5ms lock=T2 '
              'ranks=[] state=(+0.90,+0.40) dyaw=+0.30 dpitch=+0.20 status=0x11 at=Y fault=0 tx=1\n')
    d = M.parse_detail_log_text(detail)
    check("解析 1 Hz 文本：行数/末行累计 hit/相机 fps",
          d["n_rows"] == 2 and approx(d["last_hit_pct"], 50.0)
          and approx(d["fps_actual"], 49.9))
    f0, f1 = d["frames"]
    check("解析 1 Hz 文本：pose_ok=dets>0、None 值归一化为 null",
          f0["pose_ok"] is False and f0["dyaw"] is None and f0["lock"] is None
          and f1["pose_ok"] is True and f1["lock"] == 2 and approx(f1["lat_ms"], 41.5)
          and approx(f1["distance_m"], 3.10))
    check("解析 1 Hz 文本：dist=0 视为无效距离（null）", f0["distance_m"] is None)


# ---------------------------------------------------------------------------
# 9. CLI：trace 优先 + 产出 + CSV 列 + metrics.json 结构
# ---------------------------------------------------------------------------

def test_cli_trace():
    d = _new_tmp()
    sdir = os.path.join(d, "trace_sess")
    frames = _settle_frames()
    _write_session(sdir, frames=frames, trace_meta={
        "type": "meta", "trace_v": 1, "session_id": "20261222_small_3m_0_static_80ms_r01",
        "started_wall": 1000.0, "started_iso": "2026-12-22T10:00:00+08:00",
        "profile": "static", "source": "synthetic", "camera": {"fps_actual": 10.0},
        "ballistics": {"bias_pitch_deg": 0.0}, "git_rev": "testrev",
    }, meta=_meta("20261222_small_3m_0_static_80ms_r01"))
    p = _run_cli("--session", sdir, "--plate", "auto")
    check("CLI trace：退出码 0", p.returncode == 0, p.stdout[-400:] + p.stderr[-400:])
    doc = _load_metrics(sdir)
    check("CLI trace：provenance=trace、n_frames=20",
          doc["provenance"] == "trace" and doc["n_frames"] == 20)
    check("CLI trace：metrics.json 含 definitions/assumptions/meta/plate",
          "definitions" in doc and "assumptions" in doc and "meta" in doc and "plate" in doc)
    check("CLI trace：definitions 覆盖全部契约指标",
          all(k in doc["definitions"] for k in M.CONTRACT_METRIC_KEYS))
    check("CLI trace：assumptions 明确【推断】虚拟落点公式与“不是实弹”",
          any("【推断】" in a and "tan(dyaw" in a for a in doc["assumptions"])
          and any("不是实弹" in a for a in doc["assumptions"]))
    check("CLI trace：settle=0.5s、overshoot=0.7° 进入 metrics.json",
          approx(doc["metrics"]["settle_s"], 0.5)
          and approx(doc["metrics"]["overshoot_deg"], 0.7))
    check("CLI trace：门禁逐项打印到 stdout",
          "hit_pct_frame" in p.stdout and "[PASS]" in p.stdout or "[FAIL]" in p.stdout)
    with open(os.path.join(sdir, "logs", "analysis.txt"), encoding="utf-8") as fh:
        report = fh.read()
    check("CLI trace：analysis.txt 中文报告含【实测】/【推断】/门禁/假设",
          "【实测】" in report and "【推断】" in report and "门禁判定" in report
          and "假设与限制" in report and "provenance=trace" in report)
    with open(os.path.join(sdir, "metrics.csv"), encoding="utf-8") as fh:
        header = fh.readline().strip()
        rows = fh.read().strip().splitlines()
    check("CLI trace：metrics.csv 列与模板完全一致", header == _template_header(),
          header)
    check("CLI trace：metrics.csv 单行", len(rows) == 1)
    check("CLI trace：CSV settle/overshoot 列有值",
          rows and rows[0].split(",")[14] not in ("", "None") if rows else False)
    return sdir


# ---------------------------------------------------------------------------
# 10. CLI 退出码 / --all
# ---------------------------------------------------------------------------

def test_cli_exit_codes():
    d = _new_tmp()
    p = _run_cli("--session", os.path.join(d, "nope"))
    check("CLI 退出码：session 不存在 → 2", p.returncode == 2, str(p.returncode))
    empty = os.path.join(d, "empty")
    os.makedirs(os.path.join(empty, "logs"))
    p = _run_cli("--session", empty)
    check("CLI 退出码：无 trace 无 detail → 2", p.returncode == 2, str(p.returncode))
    noframes = os.path.join(d, "noframes")
    _write_session(noframes, frames=[], trace_meta={"type": "meta", "trace_v": 1},
                   meta=_meta("noframes"))
    p = _run_cli("--session", noframes)
    check("CLI 退出码：trace 只有 meta 无帧 → 3", p.returncode == 3, str(p.returncode))
    badtrace = os.path.join(d, "badtrace")
    _write_session(badtrace, frames=[], trace_meta=None, meta=_meta("badtrace"))
    with open(os.path.join(badtrace, "logs", "live_follow.trace.jsonl"), "w",
              encoding="utf-8") as fh:
        fh.write("garbage\n")
    with open(os.path.join(badtrace, "logs", "live_follow_detail.log"), "w",
              encoding="utf-8") as fh:
        fh.write("t=1.0 frames=10 dets=1 hit=100% mode=roi mean=10 exp=1000us dist=3.00 "
                 "yaw_raw=0 yaw_cmd=0 pitch_raw=0 pitch_cmd=0 lat=None lock=T1 ranks=[] "
                 "state=(+0.00,+0.00) dyaw=+0.10 dpitch=+0.10 status=0x11 at=Y fault=0 tx=1\n")
    p = _run_cli("--session", badtrace, "--mode", "static")
    check("CLI：坏 trace 自动退回 1 Hz 文本（退出码 0）", p.returncode == 0, str(p.returncode))
    check("CLI：回退 provenance=text_log_1hz",
          _load_metrics(badtrace)["provenance"] == "text_log_1hz")

    # --all：1 好 + 1 坏（只有 meta 没日志）→ 退出 0，metrics_all.csv 1 行数据
    root = os.path.join(d, "data")
    good = os.path.join(root, "2026-12-22", "good")
    bad = os.path.join(root, "2026-12-22", "bad")
    os.makedirs(os.path.join(good, "logs"))
    os.makedirs(os.path.join(bad, "logs"))
    with open(os.path.join(good, "logs", "live_follow_detail.log"), "w",
              encoding="utf-8") as fh:
        fh.write("t=1.0 frames=10 dets=1 hit=100% mode=roi mean=10 exp=1000us dist=3.00 "
                 "yaw_raw=0 yaw_cmd=0 pitch_raw=0 pitch_cmd=0 lat=10.0ms lock=T1 ranks=[] "
                 "state=(+0.00,+0.00) dyaw=+0.10 dpitch=+0.10 status=0x11 at=Y fault=0 tx=1\n")
    with open(os.path.join(good, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(_meta("20261222_small_3m_0_static_80ms_r01"), fh)
    with open(os.path.join(bad, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(_meta("20261222_small_3m_0_static_80ms_r02"), fh)
    p = _run_cli("--all", "--root", root)
    agg = os.path.join(root, "metrics_all.csv")
    check("CLI --all：退出码 0，坏会话 WARN 跳过", p.returncode == 0 and "WARN" in p.stderr,
          f"rc={p.returncode}")
    check("CLI --all：生成 metrics_all.csv 且仅 1 行数据",
          os.path.isfile(agg)
          and len(open(agg, encoding="utf-8").read().strip().splitlines()) == 2)
    check("CLI --all：汇总表打印到 stdout", "[汇总]" in p.stdout)
    p = _run_cli("--all", "--root", os.path.join(d, "no_such_root"))
    check("CLI --all：root 不存在 → 2", p.returncode == 2, str(p.returncode))
    emptyroot = os.path.join(d, "emptyroot")
    os.makedirs(emptyroot)
    p = _run_cli("--all", "--root", emptyroot)
    check("CLI --all：无 meta.json → 3", p.returncode == 3, str(p.returncode))


# ---------------------------------------------------------------------------
# 11. 真实历史日志回归（1 Hz 回退，与 tools/analyze_live_log.py 对齐）
# ---------------------------------------------------------------------------

REAL_CASES = [
    # (日志名, mode, 期望末行累计 hit%, 期望 dyaw_rms, 期望 dpitch_rms, 期望 gap, 期望 1Hz 粗口径 hit%)
    ("static_test", "static", 100.0, 0.0595, 0.0435, 0.0, 100.0),
    ("dynamic_test", "dynamic", 10.0, 7.3359, 1.4581, 23.7, 8.6207),
    ("highfps_test", "dynamic", 64.0, 5.9090, 4.8120, 6.2, 62.0690),
    ("balanced_test", "balanced", 30.0, 2.2833, 2.8657, 8.3, 30.0),
]


def _analyze_live_log(path, mode):
    """调用现有 tools/analyze_live_log.py 取它打印的 dyaw/dpitch rms 与 gap（回归对照）。"""
    p = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools", "analyze_live_log.py"),
         "--log", path, "--mode", mode],
        cwd=ROOT, capture_output=True, text=True)
    out = p.stdout
    gap = re.search(r"no-det gap max=([0-9.]+)s", out)
    dy = re.search(r"dyaw n=\d+ mean=[-+0-9.]+ rms=([0-9.]+)", out)
    dp = re.search(r"dpitch n=\d+ mean=[-+0-9.]+ rms=([0-9.]+)", out)
    return {
        "gap": float(gap.group(1)) if gap else None,
        "dyaw": float(dy.group(1)) if dy else None,
        "dpitch": float(dp.group(1)) if dp else None,
        "rc": p.returncode,
    }


def test_real_log_regression():
    base = os.path.join(ROOT, "logs", "nuc_20261221")
    d = _new_tmp()
    results = {}
    template = _template_header()
    for name, mode, hit_exp, dyaw_exp, dpitch_exp, gap_exp, hit_det_exp in REAL_CASES:
        src = os.path.join(base, name + ".log")
        if not os.path.isfile(src):
            check(f"真实日志回归 {name}：日志存在", False, src)
            continue
        sdir = os.path.join(d, name)
        detail = open(src, encoding="utf-8", errors="ignore").read()
        sid = f"20261221_large_3m_0_{'static' if mode == 'static' else 'x1'}_80ms_r01"
        _write_session(sdir, detail_text=detail,
                       meta=_meta(sid, target_type="large_armor",
                                  motion="static" if mode == "static" else "x1"))
        p = _run_cli("--session", sdir, "--mode", mode, "--plate", "auto")
        if p.returncode != 0:
            check(f"真实日志回归 {name}：CLI 退出码 0", False, p.stderr[-400:])
            continue
        doc = _load_metrics(sdir)
        m = doc["metrics"]
        results[name] = (m, doc)
        check(f"真实日志回归 {name}：hit_pct_frame={hit_exp:g}%（末行累计逐帧口径）",
              close(m["hit_pct_frame"], hit_exp, 0.01),
              f"got {m['hit_pct_frame']}")
        check(f"真实日志回归 {name}：hit_pct_det≈{hit_det_exp:.2f}%（dets>0 行粗口径，与文档/analyze_live_log 口径一致）",
              close(m["hit_pct_det"], hit_det_exp, 0.02), f"got {m['hit_pct_det']}")
        check(f"真实日志回归 {name}：dyaw_rms≈{dyaw_exp}°",
              close(m["dyaw_rms_deg"], dyaw_exp, 0.002), f"got {m['dyaw_rms_deg']}")
        check(f"真实日志回归 {name}：dpitch_rms≈{dpitch_exp}°",
              close(m["dpitch_rms_deg"], dpitch_exp, 0.002), f"got {m['dpitch_rms_deg']}")
        check(f"真实日志回归 {name}：no_det_gap≈{gap_exp}s",
              close(m["no_det_gap_max_s"], gap_exp, 1e-6), f"got {m['no_det_gap_max_s']}")
        check(f"真实日志回归 {name}：provenance=text_log_1hz、n_frames={len(detail.strip().splitlines())} 行中 t= 行数",
              doc["provenance"] == "text_log_1hz"
              and doc["n_frames"] == sum(1 for ln in detail.splitlines() if ln.startswith("t=")))
        # 与现有 tools/analyze_live_log.py 数值直接对照
        ref = _analyze_live_log(src, "dynamic")
        check(f"真实日志回归 {name}：与 analyze_live_log.py 一致（dyaw {ref['dyaw']} / dpitch {ref['dpitch']} / gap {ref['gap']}）",
              ref["rc"] == 0
              and close(m["dyaw_rms_deg"], ref["dyaw"], 0.006)
              and close(m["dpitch_rms_deg"], ref["dpitch"], 0.006)
              and close(m["no_det_gap_max_s"], ref["gap"], 0.006))
        with open(os.path.join(sdir, "metrics.csv"), encoding="utf-8") as fh:
            header = fh.readline().strip()
        check(f"真实日志回归 {name}：CSV 列与模板一致", header == template)
        with open(os.path.join(sdir, "logs", "analysis.txt"), encoding="utf-8") as fh:
            report = fh.read()
        check(f"真实日志回归 {name}：报告显著标注 1 Hz 回退 + 虚拟落点【推断】",
              "1 Hz 文本回退" in report and "【推断】" in report
              and "provenance=text_log_1hz" in report)

    # 已知门禁结论：static PASS；dynamic/highfps/balanced FAIL
    if "static_test" in results:
        check("真实日志回归：static_test 门禁 PASS",
              results["static_test"][1]["gate"]["status"] == "PASS")
    for name in ("dynamic_test", "highfps_test", "balanced_test"):
        if name in results:
            check(f"真实日志回归：{name} 门禁 FAIL",
                  results[name][1]["gate"]["status"] == "FAIL")
    return results


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    global LOG
    LOG = TestLog("test_metrics")
    try:
        test_percentile()
        test_synthetic_normal()
        test_empty_and_degenerate()
        test_lock_switching()
        test_settle_overshoot()
        test_cep_and_plate()
        test_gate()
        test_parsers()
        test_cli_trace()
        test_cli_exit_codes()
        test_real_log_regression()
    finally:
        for d in TMP_DIRS:
            shutil.rmtree(d, ignore_errors=True)
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())