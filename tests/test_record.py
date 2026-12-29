#!/usr/bin/env python3
"""录制数据链测试：session_id 解析 / meta 生成合并 / verify_session 门禁 / live_follow 录视频。

独立可跑：python3 tests/test_record.py（仓库风格 [PASS]/[FAIL]，失败非零）。
覆盖契约 docs/plan/SESSION_PIPELINE_CONTRACT.md §2/§3/§4/§5/§7.2/§7.3 的录制侧。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # AA_ROOT = deploy/autoaim_competition
TOOLS = os.path.join(ROOT, "tools")
REPO_ROOT = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, HERE)
sys.path.insert(0, TOOLS)
sys.path.insert(0, ROOT)

from _log import TestLog                            # noqa: E402
import session_meta as SM                           # noqa: E402

LOG = None
PY = sys.executable
CONFIG = "config/competition_live.yaml"
SID7 = "20261222_large_3m_0_static_80ms_r01"
SID8 = "20261222_small_3m_+15_p10_x1_20ms_r02"
FRAME_KEYS = ["type", "i", "video_frame", "wall", "t", "stamp", "loop_ms", "mode", "dets",
              "pose_ok", "det_list", "lock", "lock_switch", "distance_m", "yaw_raw",
              "pitch_raw", "yaw_cmd", "pitch_cmd", "lat_ms", "state_yaw", "state_pitch",
              "dyaw", "dpitch", "status", "at_target", "fault", "tx", "exp_us", "mean", "fps"]
META_KEYS = ["trace_v", "session_id", "started_wall", "started_iso", "argv", "config",
             "config_sha256", "source", "profile", "camera", "intrinsics", "armor",
             "ballistics", "git_rev", "record_fps_mode", "record_fps_used"]


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def run(args, timeout=120):
    return subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True,
                          text=True, timeout=timeout)


def _write_video(path, n, fps=20, w=320, h=240):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"cannot open test writer {path}")
    for i in range(n):
        img = np.full((h, w, 3), 30, np.uint8)
        cv2.putText(img, f"F{i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (210, 210, 210), 2)
        vw.write(img)
    vw.release()


def _write_trace(path, sid, n, dt=0.05, start_wall=1766400000.123, vf=None,
                 meta_extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {"type": "meta", "trace_v": 1, "session_id": sid,
            "started_wall": start_wall,
            "started_iso": "2026-12-22T10:00:00.123+08:00",
            "camera": {"width": 640, "height": 640, "offset_x": 320, "offset_y": 192,
                       "exposure_us": 80000, "gain": 16, "fps_requested": 0,
                       "fps_actual": 49.9}}
    if meta_extra:
        meta.update(meta_extra)
    rows = [meta]
    for i in range(n):
        w = start_wall + 0.02 + i * dt
        rows.append({"type": "frame", "i": i,
                     "video_frame": (vf[i] if vf is not None else i),
                     "wall": round(w, 6), "t": round(w - start_wall, 6),
                     "stamp": round(w, 6), "loop_ms": round(dt * 1000, 3),
                     "mode": "roi", "dets": 1, "pose_ok": True,
                     "det_list": [{"id": 1, "conf": 1.0, "bbox": [100, 100, 50, 30]}],
                     "lock": 1, "lock_switch": False, "distance_m": 3.0,
                     "yaw_raw": 0.1, "pitch_raw": 0.1, "yaw_cmd": None, "pitch_cmd": None,
                     "lat_ms": 1.0, "state_yaw": None, "state_pitch": None,
                     "dyaw": None, "dpitch": None, "status": None,
                     "at_target": False, "fault": None, "tx": None,
                     "exp_us": 80000, "mean": 28.0, "fps": 20.0})
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def _make_session(base, sid=SID7, n=60, fps=20):
    """合成一个「内容齐全」的 session（视频/trace/meta/logs/metrics），供 verify 用。"""
    d = os.path.join(base, "2026-12-22", sid)
    for sub in ("raw", "logs"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    _write_video(os.path.join(d, "raw", "video.mp4"), n, fps=fps)
    _write_trace(os.path.join(d, "logs", "live_follow.trace.jsonl"), sid, n,
                 dt=((n / fps) - 0.05) / max(1, n - 1))
    meta = {
        "session_id": sid,
        "date": "2026-12-22T10:00:00+08:00",
        "operator": "Alice",
        "safety_officer": "Bob",
        "target": {"type": SM.TARGET_MAP[sid.split("_")[1]], "color": "red",
                   "distance_m": float(sid.split("_")[2].rstrip("m")),
                   "yaw_deg": 0.0, "pitch_deg": 0.0, "motion": "static (0 m/s)"},
        "lighting": {"extra_light": False, "lux_estimate": None, "notes": "lab"},
        "camera": {"model": "MER-139-210U3C", "roi": [640, 640, 320, 192],
                   "exposure_us": 80000, "gain": 16, "fps_requested": 0,
                   "fps_actual": 49.9},
        "software": {"repo_commit": "abc1234", "live_follow_args": "-m autoaim.live_follow",
                     "firmware_hex": "unknown", "firmware_source": "unknown"},
        "files": {"video": "raw/video.mp4", "log": "logs/live_follow.log",
                  "detail": "logs/live_follow_detail.log",
                  "trace": "logs/live_follow.trace.jsonl",
                  "analysis": "logs/analysis.txt"},
        "notes": "",
    }
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(d, "logs", "live_follow.log"), "w", encoding="utf-8") as fh:
        fh.write("camera actual_fps 49.9 requested_fps 0\n")
        fh.write("source daheng serial True fast False exposure 80000 gain 16 yaw_sign -1.0\n")
    with open(os.path.join(d, "logs", "live_follow_detail.log"), "w", encoding="utf-8") as fh:
        for i in range(max(1, n // 40)):
            fh.write(f"t={i + 1}.0 frames={n} dets=1 hit=100% mode=roi mean=28 "
                     f"exp=80000us dist=3.00 yaw_raw=0.10 yaw_cmd=0.10 pitch_raw=0.10 "
                     f"pitch_cmd=0.10 lat=1.0ms lock=T1 ranks=[] \n")
    with open(os.path.join(d, "logs", "analysis.txt"), "w", encoding="utf-8") as fh:
        fh.write("[analysis stub] G1/G2\n")
    with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"session_id": sid, "provenance": "trace", "n_frames": n,
                   "definitions": {}, "assumptions": []}, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(d, "metrics.csv"), "w", encoding="utf-8") as fh:
        fh.write("session_id,target,distance_m\n")
    with open(os.path.join(d, "notes.md"), "w", encoding="utf-8") as fh:
        fh.write("")
    return d


def _copy_session(src, base, new_sid=None):
    sid = new_sid or os.path.basename(src)
    dst = os.path.join(base, "2026-12-22", sid)
    shutil.copytree(src, dst)
    return dst


def _verify(session):
    return run([PY, os.path.join(TOOLS, "verify_session.py"), "--session", session])


# ---------------------------------------------------------------- 1. session_id
def test_session_id():
    print("\n=== session_id 解析（契约 §2）===", flush=True)
    info = SM.parse_session_id(SID7)
    check("sid 7-token：large→large_armor / 3m / yaw0 / static",
          info["target_type"] == "large_armor" and info["distance_m"] == 3.0
          and info["yaw_deg"] == 0.0 and info["pitch_deg"] == 0.0
          and info["motion_token"] == "static" and info["n_tokens"] == 7,
          str({k: info[k] for k in ("target_type", "distance_m", "yaw_deg",
                                    "motion_token", "n_tokens")}))
    check("sid 7-token：exposure 80ms→80000us / date_dir",
          info["exposure_us"] == 80000 and info["date_dir"] == "2026-12-22"
          and info["run"] == "r01", f"{info['exposure_us']}us {info['date_dir']}")
    info8 = SM.parse_session_id(SID8)
    check("sid 8-token：+15 / p10 / x1(1.0 m/s) / 20ms",
          info8["target_type"] == "small_armor" and info8["yaw_deg"] == 15.0
          and info8["pitch_deg"] == 10.0 and info8["motion_speed_mps"] == 1.0
          and info8["exposure_us"] == 20000 and info8["n_tokens"] == 8,
          f"yaw={info8['yaw_deg']} pitch={info8['pitch_deg']} "
          f"motion={info8['motion_speed_mps']} tokens={info8['n_tokens']}")
    neg = SM.parse_session_id("20261222_large_5m_-15_m10_dual_65ms_r03")
    check("sid：-15 / m10 / dual（非匀速→speed None）",
          neg["yaw_deg"] == -15.0 and neg["pitch_deg"] == -10.0
          and neg["motion_token"] == "dual" and neg["motion_speed_mps"] is None,
          f"yaw={neg['yaw_deg']} pitch={neg['pitch_deg']} motion={neg['motion_token']}")
    invalid = [
        "20261222_large_3m_0_80ms_r01",                       # 6 token
        "20261222_large_3m_0_static_80ms_r01_extra",          # 9 token
        "20261222_medium_3m_0_static_80ms_r01",               # target 非法
        "20261222_large_3.5m_0_static_80ms_r01",              # 距离非整数米
        "20261222_large_3m_15_static_80ms_r01",               # yaw 非零缺符号
        "20261222_large_3m_0_x10_static_80ms_r01",            # pitch 格式错（多一段）
        "20261222_large_3m_0_x3_80ms_r01",                    # motion 非法
        "20261222_large_3m_0_static_80us_r01",                # exposure 单位非法
        "20261222_large_3m_0_static_80ms_r1",                 # run 非法
        "20261322_large_3m_0_static_80ms_r01",                # 日期非法
    ]
    bad = []
    for sid in invalid:
        try:
            SM.parse_session_id(sid)
            bad.append(sid)
        except SM.SidError:
            pass
    check(f"sid 非法样本全部拒绝（{len(invalid)} 个）", not bad, f"漏判: {bad}")
    p = run([PY, os.path.join(TOOLS, "session_meta.py"), "--session",
             os.path.join(tempfile.gettempdir(), "20261222_medium_3m_0_static_80ms_r01"),
             "--validate"])
    check("session_meta --validate 非法 sid → 非零退出 + 期望格式提示",
          p.returncode != 0 and "期望格式" in (p.stdout + p.stderr)
          and "7 或 8" in (p.stdout + p.stderr),
          f"rc={p.returncode} out={(p.stderr or p.stdout).strip()[:160]}")


# ---------------------------------------------------------------- 2. meta.json
def test_session_meta(base):
    print("\n=== session_meta：生成 + 合并保留人工字段（契约 §4）===", flush=True)
    sid = SID7
    d = os.path.join(base, "2026-12-22", sid)
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    _write_trace(os.path.join(d, "logs", "live_follow.trace.jsonl"), sid, 3,
                 meta_extra={"git_rev": "abc1234", "config_sha256": "deadbeef",
                             "profile": "static",
                             "argv": ["-m", "autoaim.live_follow", "--seconds", "4"]})
    p = run([PY, os.path.join(TOOLS, "session_meta.py"), "--session", d,
             "--profile", "static"])
    check("session_meta 生成 meta.json 退出 0", p.returncode == 0,
          (p.stderr or p.stdout).strip()[-200:])
    mp = os.path.join(d, "meta.json")
    meta = json.load(open(mp, encoding="utf-8")) if os.path.isfile(mp) else {}
    check("meta：session_id/date 自动填（date 取 trace started_iso）",
          meta.get("session_id") == sid and meta.get("date") == "2026-12-22T10:00:00.123+08:00",
          f"session_id={meta.get('session_id')} date={meta.get('date')}")
    tgt = meta.get("target") or {}
    check("meta：target type/distance/yaw/pitch/motion 由 sid 解析",
          tgt.get("type") == "large_armor" and tgt.get("distance_m") == 3.0
          and tgt.get("yaw_deg") == 0.0 and tgt.get("pitch_deg") == 0.0
          and "static" in str(tgt.get("motion")),
          f"target={tgt}")
    cam = meta.get("camera") or {}
    sw = meta.get("software") or {}
    check("meta：camera 从 trace 填（exposure/gain/fps_actual/roi）",
          cam.get("exposure_us") == 80000 and cam.get("gain") == 16
          and cam.get("fps_actual") == 49.9 and cam.get("roi") == [640, 640, 320, 192],
          f"camera={cam}")
    check("meta：software git rev / config sha256 / firmware",
          sw.get("repo_commit") == "abc1234" and sw.get("config_sha256") == "deadbeef"
          and str(sw.get("firmware_hex")) != "",
          f"repo={sw.get('repo_commit')} sha={sw.get('config_sha256')} "
          f"fw={sw.get('firmware_hex')}")
    files = meta.get("files") or {}
    check("meta：files.* 五个相对路径齐全",
          all(isinstance(files.get(k), str) and files.get(k) for k in
              ("video", "log", "detail", "trace", "analysis")),
          str(files))
    tpl_path = os.path.join(REPO_ROOT, "docs/plan/templates/session_meta.example.json")
    if os.path.isfile(tpl_path):
        tpl = json.load(open(tpl_path, encoding="utf-8"))
        missing_top = [k for k in tpl if k not in meta]
        nested_ok = all(k in (meta.get(section) or {}) for section in
                        ("target", "lighting", "camera", "software", "files")
                        for k in tpl.get(section, {}))
        check("meta 结构与 docs/plan/templates/session_meta.example.json 一致",
              not missing_top and nested_ok, f"missing_top={missing_top} nested_ok={nested_ok}")
    else:
        check("meta 结构模板存在（跳过：docs/plan 不在部署包）", True, "skip")

    # 人工字段保留 + 自动字段刷新
    meta["operator"] = "Alice"
    meta["safety_officer"] = "Bob"
    meta["target"]["color"] = "red"
    meta["target"]["pitch_deg"] = 10.0          # sid 无 pitch token → 人工值应保留
    meta["lighting"] = {"extra_light": True, "lux_estimate": 320, "notes": "light on"}
    meta["notes"] = "hand-written note"
    json.dump(meta, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    p2 = run([PY, os.path.join(TOOLS, "session_meta.py"), "--session", d])
    meta2 = json.load(open(mp, encoding="utf-8"))
    check("meta 合并：保留 operator/safety_officer/color/lighting/notes",
          p2.returncode == 0 and meta2.get("operator") == "Alice"
          and meta2.get("safety_officer") == "Bob"
          and meta2["target"].get("color") == "red"
          and meta2["lighting"].get("extra_light") is True
          and meta2["lighting"].get("lux_estimate") == 320
          and meta2.get("notes") == "hand-written note",
          f"operator={meta2.get('operator')} color={meta2['target'].get('color')} "
          f"light={meta2['lighting']}")
    check("meta 合并：sid 无 pitch token 时保留人工 pitch=10",
          meta2["target"].get("pitch_deg") == 10.0, str(meta2["target"].get("pitch_deg")))
    check("meta 合并：自动字段仍来自 sid（type/distance/motion）",
          meta2["target"].get("type") == "large_armor"
          and meta2["target"].get("distance_m") == 3.0
          and "static" in str(meta2["target"].get("motion")),
          str(meta2["target"]))

    # distance 不一致 → 非零退出
    meta2["target"]["distance_m"] = 5.0
    json.dump(meta2, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    p3 = run([PY, os.path.join(TOOLS, "session_meta.py"), "--session", d])
    check("meta：距离与 sid 不一致（5m vs 3m）→ 非零退出 + 明确报错",
          p3.returncode != 0 and "不一致" in (p3.stdout + p3.stderr),
          f"rc={p3.returncode} {(p3.stderr or '').strip()[:160]}")


# ---------------------------------------------------------------- 3. verify
def test_verify(base):
    print("\n=== verify_session：合成 session 通过 + 三类破坏必须 FAIL（契约 §7.2）===",
          flush=True)
    good = _make_session(base)
    p = _verify(good)
    check("verify：内容齐全的合成 session → G5 PASS（rc=0）",
          p.returncode == 0 and "G5 PASS" in p.stdout,
          f"rc={p.returncode} tail={p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''}")
    check("verify：firmware_hex=unknown 只 WARN 不 FAIL",
          "[WARN] meta.software.firmware_hex" in p.stdout,
          "WARN line" if "[WARN] meta.software.firmware_hex" in p.stdout else "missing warn")

    # 破坏 1：视频帧数不符
    d1 = _copy_session(good, os.path.join(base, "broken_video"), "20261222_large_3m_0_static_80ms_r01")
    _write_video(os.path.join(d1, "raw", "video.mp4"), 45, fps=20)
    p1 = _verify(d1)
    check("verify：视频帧数 45 != trace 60 → FAIL（rc=1）",
          p1.returncode == 1 and "视频帧数" in p1.stdout,
          f"rc={p1.returncode}")

    # 破坏 2：meta 缺人工字段
    d2 = _copy_session(good, os.path.join(base, "broken_meta"), "20261222_large_3m_0_static_80ms_r01")
    m2 = json.load(open(os.path.join(d2, "meta.json"), encoding="utf-8"))
    m2["operator"] = ""
    m2["target"]["color"] = ""
    json.dump(m2, open(os.path.join(d2, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    p2 = _verify(d2)
    check("verify：meta.operator/target.color 为空 → FAIL（rc=1）",
          p2.returncode == 1 and "meta.operator" in p2.stdout
          and "target.color" in p2.stdout, f"rc={p2.returncode}")

    # 破坏 3：trace video_frame 不连续（删中间一帧）
    d3 = _copy_session(good, os.path.join(base, "broken_trace"), "20261222_large_3m_0_static_80ms_r01")
    tp = os.path.join(d3, "logs", "live_follow.trace.jsonl")
    lines = [ln for ln in open(tp, encoding="utf-8")]
    with open(tp, "w", encoding="utf-8") as fh:
        for ln in lines:
            row = json.loads(ln)
            if row.get("video_frame") == 30:
                continue           # 删掉第 30 帧 → 0..29,31..59
            fh.write(ln)
    p3 = _verify(d3)
    check("verify：trace video_frame 不连续 → FAIL（rc=1）",
          p3.returncode == 1 and "video_frame 不连续" in p3.stdout, f"rc={p3.returncode}")

    # 破坏 4：缺 metrics.json（分析未跑）
    d4 = _copy_session(good, os.path.join(base, "broken_metrics"), "20261222_large_3m_0_static_80ms_r01")
    os.remove(os.path.join(d4, "metrics.json"))
    p4 = _verify(d4)
    check("verify：缺 metrics.json → FAIL（rc=1）+ 提示跑 analyze_session",
          p4.returncode == 1 and "metrics.json 不存在" in p4.stdout
          and "analyze_session" in p4.stdout, f"rc={p4.returncode}")


# ---------------------------------------------------------------- 3b. 容器 fps 校正
def test_fps_rewrite(base):
    print("\n=== 录制帧率兜底：容器 fps 重封装 + trace meta 重写 ===", flush=True)
    from autoaim.live_follow import TraceWriter, _rewrite_video_fps
    d = os.path.join(base, "rewrite")
    os.makedirs(d, exist_ok=True)
    video = os.path.join(d, "video.mp4")
    _write_video(video, 40, fps=20)
    ok = _rewrite_video_fps(video, 10.0)
    cap = cv2.VideoCapture(video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    check("_rewrite_video_fps：40 帧 20fps → 10fps（帧数不变、时长翻倍）",
          ok and n == 40 and abs(fps - 10.0) < 0.01 and abs(n / fps - 4.0) < 0.1,
          f"ok={ok} frames={n} fps={fps:.2f} duration={n / fps if fps else 0:.2f}")
    tp = os.path.join(d, "trace.jsonl")
    tw = TraceWriter(tp, {"trace_v": 1, "session_id": "x", "record_fps_used": 20.0})
    tw.frame({"type": "frame", "i": 0, "video_frame": 0, "wall": 1.0})
    tw.frame({"type": "frame", "i": 1, "video_frame": 1, "wall": 1.1})
    tw.close()
    tw.meta["record_fps_used"] = 10.0
    rok = tw.rewrite_meta()
    rows = [json.loads(ln) for ln in open(tp, encoding="utf-8") if ln.strip()]
    check("TraceWriter.rewrite_meta：只改首行 meta，frame 行保留",
          rok and rows[0]["record_fps_used"] == 10.0 and len(rows) == 3
          and rows[1]["video_frame"] == 0,
          f"rok={rok} rows={len(rows)}")


# ---------------------------------------------------------------- 4. e2e 录视频
def test_live_follow_e2e(base):
    print("\n=== live_follow 合成相机 4 s 端到端（实测帧率 + trace + overlay）===", flush=True)
    sid = "20261222_large_3m_0_static_80ms_r01"
    d = os.path.join(base, "e2e")
    os.makedirs(os.path.join(d, "raw"), exist_ok=True)
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    video = os.path.join(d, "raw", "video.mp4")
    trace = os.path.join(d, "logs", "live_follow.trace.jsonl")
    detail = os.path.join(d, "logs", "live_follow_detail.log")
    t0 = time.time()
    p = run([PY, "-m", "autoaim.live_follow", "--config", CONFIG,
             "--source", "synthetic", "--detector", "threshold",
             "--no-display", "--seconds", "4",
             "--record", video, "--trace", trace,
             "--session-id", sid, "--profile", "static", "--log", detail], timeout=120)
    elapsed = time.time() - t0
    check("live_follow 4 s 合成录制退出 0", p.returncode == 0,
          f"rc={p.returncode} stderr={p.stderr.strip()[-300:]}")
    check("live_follow 单次录制耗时 < 30 s", elapsed < 30, f"{elapsed:.1f}s")

    raw = open(trace, encoding="utf-8").read() if os.path.isfile(trace) else ""
    rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    meta = rows[0] if rows else {}
    frames = [r for r in rows[1:] if r.get("type") == "frame"]
    check("trace 首行 type=meta 且字段齐全（契约 §3.1）",
          meta.get("type") == "meta" and all(k in meta for k in META_KEYS),
          f"missing={[k for k in META_KEYS if k not in meta]}")
    check("trace meta：session_id/config_sha256(64hex)/git_rev/record_fps",
          meta.get("session_id") == sid
          and isinstance(meta.get("config_sha256"), str)
          and re.fullmatch(r"[0-9a-f]{64}", meta.get("config_sha256") or "") is not None
          and meta.get("git_rev") and meta.get("record_fps_mode") == "measured"
          and (meta.get("record_fps_used") or 0) > 0,
          f"sid={meta.get('session_id')} sha={(meta.get('config_sha256') or '')[:8]} "
          f"rev={meta.get('git_rev')} fps={meta.get('record_fps_used')}")
    cam_meta = meta.get("camera") or {}
    check("trace meta：camera/intrinsics/armor/ballistics 齐全",
          all(cam_meta.get(k) is not None for k in
              ("width", "height", "offset_x", "offset_y", "exposure_us", "gain",
               "fps_requested"))
          and all((meta.get("intrinsics") or {}).get(k) is not None for k in
                  ("fx", "fy", "cx", "cy"))
          and all((meta.get("armor") or {}).get(k) is not None for k in ("width_m", "height_m"))
          and all((meta.get("ballistics") or {}).get(k) is not None for k in
                  ("v0", "k_drag", "g", "launch_delay_s", "pre_fire_s")),
          f"camera={cam_meta}")
    check("trace 无 'None' 字符串（缺值必须是 null）", '"None"' not in raw,
          "含 \"None\"" if '"None"' in raw else "ok")
    check("frame 行数 250–420（≈4 s 控制环帧数）", 250 <= len(frames) <= 420, f"{len(frames)}")
    vfs = [r.get("video_frame") for r in frames]
    check("video_frame 从 0 连续递增、全部非 null",
          vfs == list(range(len(frames))),
          f"n={len(frames)} first={vfs[:3]} last={vfs[-3:]} nulls={vfs.count(None)}")
    check("frame 行字段齐全（契约 §3.2，30 字段）",
          all(all(k in frames[0] for k in FRAME_KEYS) for _ in (0,)),
          f"missing={[k for k in FRAME_KEYS if k not in frames[0]]}")
    walls = [r.get("wall") for r in frames]
    check("frame.wall / t 单调不减；首帧 loop_ms=null",
          all(walls[i] >= walls[i - 1] for i in range(1, len(walls)))
          and frames[0].get("loop_ms") is None
          and all(r.get("i") == idx for idx, r in enumerate(frames)),
          f"span={walls[-1] - walls[0]:.3f}s" if walls else "no frames")
    n_pose = sum(1 for r in frames if r.get("pose_ok"))
    check("合成靶 4 s 内 PnP 有效帧 ≥90%（pose_ok 口径）",
          n_pose / max(1, len(frames)) >= 0.9, f"{n_pose}/{len(frames)}")
    check("无串口：yaw_cmd/dyaw 全为 null（安全语义）",
          all(r.get("yaw_cmd") is None and r.get("dyaw") is None for r in frames),
          "non-null found" if any(r.get("yaw_cmd") is not None for r in frames) else "all null")

    # 视频：帧数/时长/fps 对齐（关键回归：硬编码 20 fps 会写出 14.8 s）
    cap = cv2.VideoCapture(video)
    vfps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    vcount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok_v, _ = cap.read()
    top = None
    if ok_v:
        for _ in range(60):                     # 读到 ~1 s 处
            ok_v, fr = cap.read()
            if not ok_v:
                break
        top = fr.copy() if ok_v else None
    cap.release()
    dur = vcount / vfps if vfps else 0.0
    check("视频可解且帧数 == trace frame 行数",
          vcount > 0 and vcount == len(frames), f"video={vcount} trace={len(frames)}")
    check("视频时长 3.6–4.4 s（回归：不得是硬编码 20 fps 的 14.8 s）",
          3.6 <= dur <= 4.4, f"duration={dur:.3f}s fps={vfps:.2f}")
    span = walls[-1] - walls[0]
    check("视频时长 vs trace wall 跨度误差 ≤5%",
          span > 0 and abs(dur - span) / span <= 0.05,
          f"duration={dur:.3f}s span={span:.3f}s err={abs(dur - span) / span * 100:.2f}%")
    check("视频写入帧率 = 实测 fps（meta.record_fps_used 与容器一致 ±5%）",
          vfps > 0 and abs(vfps - float(meta.get("record_fps_used") or 0)) / vfps <= 0.05,
          f"container={vfps:.2f} meta={meta.get('record_fps_used')}")
    # overlay：左上角应有 ASCII 文字（合成底图 mean~28，文字是高亮像素）
    if top is not None:
        bright = int((top[0:90, 0:340].max(axis=2) > 170).sum())
        has_sid = "SESSION" in raw
        check("视频帧已烧 overlay（左上高亮文字像素 ≥100）", bright >= 100,
              f"bright_px={bright} (trace 文本含 SESSION={has_sid})")
    else:
        check("视频帧已烧 overlay", False, "无法解码抽帧")
    # 1 Hz 文本日志字段不变（老工具/工作台依赖）
    log_txt = open(detail, encoding="utf-8").read() if os.path.isfile(detail) else ""
    t_lines = [ln for ln in log_txt.splitlines() if ln.startswith("t=")]
    required = ["t=", "frames=", "dets=", "hit=", "mode=", "mean=", "exp=", "dist=",
                "yaw_raw=", "yaw_cmd=", "pitch_raw=", "pitch_cmd=", "lat=", "lock=", "ranks="]
    check("1 Hz 文本日志 t= 行字段/格式不变（老分析工具兼容）",
          bool(t_lines) and all(all(k in t_lines[-1] for k in required) for _ in (0,)),
          f"t_lines={len(t_lines)} last={t_lines[-1][:120] if t_lines else ''}")
    check("stdout 打印 video_frames / duration_s / record_fps（契约 §5）",
          "video_frames=" in p.stdout and "duration_s=" in p.stdout
          and "record_fps=" in p.stdout,
          (p.stdout.strip().splitlines() or [""])[-1][:160])


def main():
    global LOG
    LOG = TestLog("test_record")
    base = tempfile.mkdtemp(prefix="aa_test_record_")
    try:
        test_session_id()
        test_session_meta(base)
        test_verify(base)
        test_fps_rewrite(base)
        test_live_follow_e2e(base)
        total = time.time() - LOG.start
        check("整个测试耗时 < 90 s", total < 90, f"{total:.1f}s")
    finally:
        shutil.rmtree(base, ignore_errors=True)
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())