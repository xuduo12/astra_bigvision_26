#!/usr/bin/env python3
"""G5 录制门禁：校验 session 目录的视频 / 日志 / trace / meta / metrics 一一对应。

用法（契约 §7.2）：
    python3 tools/verify_session.py --session <AA_ROOT>/data/2026-12-22/<sid>

检查项：①目录与文件齐全 ②meta 必填项 + distance 与 session_id 一致
③trace 首行 meta / frame 行数 / video_frame 连续 ④视频可解、帧数==trace
video_frame 数、时长与 wall 跨度误差 ≤5% ⑤metrics.json 存在且 n_frames 对齐。
逐项打印 PASS/WARN/FAIL；任一 FAIL 退出码 1 并给修复建议。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AA_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from session_meta import EXPECTED_FORMAT, SidError, parse_session_id  # noqa: E402

REQUIRED_FILES = [
    ("meta.json", "元数据"),
    ("notes.md", "现场备注（可空文件）"),
    ("raw/video.mp4", "带框图"),
    ("logs/live_follow.log", "程序 stdout"),
    ("logs/live_follow_detail.log", "1 Hz 文本日志"),
    ("logs/live_follow.trace.jsonl", "逐帧 trace"),
    ("logs/analysis.txt", "分析报告"),
    ("metrics.json", "机读指标"),
    ("metrics.csv", "指标 CSV"),
]
REQUIRED_META_FILES = ["video", "log", "detail", "trace", "analysis"]
DURATION_TOL = 0.05


class Report:
    def __init__(self):
        self.pass_n = 0
        self.warn_n = 0
        self.fail_n = 0
        self.fixes = []

    def ok(self, msg):
        self.pass_n += 1
        print(f"[PASS] {msg}", flush=True)

    def warn(self, msg, fix=None):
        self.warn_n += 1
        print(f"[WARN] {msg}", flush=True)
        if fix:
            self.fixes.append(fix)

    def fail(self, msg, fix=None):
        self.fail_n += 1
        print(f"[FAIL] {msg}", flush=True)
        if fix:
            self.fixes.append(fix)

    def section(self, title):
        print(f"\n--- {title} ---", flush=True)

    def done(self):
        ok = self.fail_n == 0
        print(f"\n[verify] G5 {'PASS' if ok else 'FAIL'} — "
              f"{self.pass_n} PASS / {self.warn_n} WARN / {self.fail_n} FAIL", flush=True)
        if not ok:
            print("[verify] 修复建议（按顺序处理后重跑 verify_session）:", flush=True)
            seen = set()
            for fix in self.fixes:
                if fix not in seen:
                    seen.add(fix)
                    print(f"  - {fix}", flush=True)
        return 0 if ok else 1


def _fnum(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _get(d, *keys):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _probe_video(path):
    """优先 cv2 读帧数/fps；拿不到再用 ffprobe / 逐帧解码。返回 dict 或 None。"""
    info = {"count": None, "fps": None, "width": None, "height": None, "backend": None}
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            fps = _fnum(cap.get(cv2.CAP_PROP_FPS))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None
            info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or None
            info["fps"] = fps if fps and fps > 0 else None
            info["count"] = n if n > 0 else None
            if info["fps"] is None or info["count"] is None:
                # 解码一遍拿真实帧数（mp4v 的 container metadata 偶尔不可靠）
                n_dec = 0
                while True:
                    ok, _ = cap.read()
                    if not ok:
                        break
                    n_dec += 1
                if n_dec > 0:
                    info["count"] = n_dec
            cap.release()
            if info["count"] and info["fps"]:
                info["backend"] = "cv2"
                return info
    except Exception:
        pass
    # ffprobe（可选）
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            p = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,duration",
                 "-of", "json", path],
                capture_output=True, text=True, timeout=15)
            if p.returncode == 0:
                st = (json.loads(p.stdout or "{}").get("streams") or [{}])[0]
                num, _, den = (st.get("avg_frame_rate") or "0/1").partition("/")
                fps = _fnum(num) / _fnum(den) if _fnum(num) and _fnum(den) else None
                n = int(st["nb_frames"]) if st.get("nb_frames") else None
                if n is None and fps and st.get("duration"):
                    n = int(round(float(st["duration"]) * fps))
                info.update(fps=fps, count=n, width=st.get("width"),
                            height=st.get("height"), backend="ffprobe")
                if info["count"] and info["fps"]:
                    return info
        except Exception:
            pass
    return None


def check_layout(rep, session):
    rep.section("① 目录 / 文件齐全（契约 §1）")
    missing = [rel for rel, _ in REQUIRED_FILES if not os.path.isfile(os.path.join(session, rel))]
    if missing:
        rep.fail(f"缺少 {len(missing)} 个必需文件：{', '.join(missing)}",
                 "补齐文件；录制用 scripts/record_session.sh（trace/日志/分析/指标应一次产出）")
    else:
        rep.ok(f"必需文件齐全（{len(REQUIRED_FILES)}/{len(REQUIRED_FILES)}）")
    raw_frames = os.path.join(session, "raw", "frames")
    if os.path.isdir(raw_frames):
        rep.ok("raw/frames/ 存在（可选抽样帧）")
    return {rel: os.path.isfile(os.path.join(session, rel)) for rel, _ in REQUIRED_FILES}


def check_meta(rep, session, sid_info):
    rep.section("② meta 必填项 + distance 一致性（契约 §4）")
    path = os.path.join(session, "meta.json")
    try:
        meta = _load_json(path)
        if not isinstance(meta, dict):
            raise ValueError("not a JSON object")
    except Exception as e:
        rep.fail(f"meta.json 无法解析：{e}", "重新运行 tools/session_meta.py 生成，再手填人工字段")
        return None

    sid = os.path.basename(session)
    got_sid = _get(meta, "session_id")
    if not got_sid:
        rep.fail("meta.session_id 缺失", "运行 tools/session_meta.py --session <dir>")
    elif str(got_sid) != sid:
        rep.fail(f"meta.session_id={got_sid!r} 与目录名 {sid!r} 不一致",
                 "以目录名为准修正 meta.session_id（session_meta.py 会覆盖）")
    else:
        rep.ok(f"meta.session_id = {sid}")

    for key, label in (("operator", "操作者"), ("safety_officer", "安全员")):
        v = meta.get(key)
        if isinstance(v, str) and v.strip():
            rep.ok(f"meta.{key} = {v!r}")
        else:
            rep.fail(f"meta.{key} 缺失/为空（{label}必填）",
                     f"在 meta.json 填 {key}（真实姓名/代号）")

    tgt = meta.get("target") or {}
    ttype = tgt.get("type")
    if ttype in ("large_armor", "small_armor"):
        if ttype != sid_info["target_type"]:
            rep.fail(f"meta.target.type={ttype!r} 与 session_id 的 "
                     f"{sid_info['target_type']!r} 不一致",
                     "以 session_id 为准修正 target.type")
        else:
            rep.ok(f"meta.target.type = {ttype}")
    else:
        rep.fail(f"meta.target.type={ttype!r} 非法（只允许 large_armor / small_armor）",
                 "运行 session_meta.py 或手填 target.type")
    color = tgt.get("color")
    if isinstance(color, str) and color.strip():
        rep.ok(f"meta.target.color = {color!r}")
    else:
        rep.fail("meta.target.color 缺失/为空（红/蓝必须人工填）",
                 "填 target.color = red / blue")
    dist = _fnum(tgt.get("distance_m"))
    if dist is None:
        rep.fail("meta.target.distance_m 缺失或非数字",
                 "填 target.distance_m（米），必须与 session_id 一致")
    elif abs(dist - sid_info["distance_m"]) > 0.1:
        rep.fail(f"meta.target.distance_m={dist:g} 与 session_id 距离 "
                 f"{sid_info['distance_m']:g} m 不一致（容差 ±0.1 m）",
                 "以卷尺实测为准修正目录名或 target.distance_m")
    else:
        rep.ok(f"meta.target.distance_m = {dist:g} m（与 session_id 一致）")
    for key in ("yaw_deg", "pitch_deg"):
        v = _fnum(tgt.get(key))
        if v is None:
            rep.fail(f"meta.target.{key} 缺失或非数字",
                     "运行 session_meta.py 重新生成（yaw/pitch 来自 session_id）")
        else:
            rep.ok(f"meta.target.{key} = {v:g}")
    motion = tgt.get("motion")
    if isinstance(motion, str) and motion.strip():
        rep.ok(f"meta.target.motion = {motion!r}")
    else:
        rep.fail("meta.target.motion 缺失/为空", "运行 session_meta.py 重新生成")

    extra = _get(meta, "lighting", "extra_light")
    if isinstance(extra, bool):
        rep.ok(f"meta.lighting.extra_light = {extra}（bool）")
    else:
        rep.fail("meta.lighting.extra_light 缺失或不是 bool（无补光也要写 false）",
                 "填 lighting.extra_light = false / true")

    exp = _fnum(_get(meta, "camera", "exposure_us"))
    if exp is None or exp <= 0:
        rep.fail("meta.camera.exposure_us 缺失/非正数",
                 "运行 session_meta.py 重新生成（从 trace meta 自动填）")
    else:
        rep.ok(f"meta.camera.exposure_us = {exp:g} us")

    commit = _get(meta, "software", "repo_commit")
    if isinstance(commit, str) and commit.strip() and commit.strip() != "unknown":
        rep.ok(f"meta.software.repo_commit = {commit.strip()}")
    else:
        rep.fail("meta.software.repo_commit 缺失/为空/unknown",
                 "在部署包内 git rev-parse --short HEAD 并填回；或设置 AA_GIT_REV 后重跑 session_meta")
    fw = _get(meta, "software", "firmware_hex")
    if isinstance(fw, str) and fw.strip() and fw.strip() != "unknown":
        rep.ok(f"meta.software.firmware_hex = {fw.strip()[:16]}…")
    else:
        rep.warn("meta.software.firmware_hex = unknown（待核：固件版本/hex 未归档）",
                 "把固件 zip/hex 放进 AA_ROOT/firmware/ 后重跑 session_meta，或在 meta 中手填")

    files = meta.get("files") or {}
    missing_key = [k for k in REQUIRED_META_FILES
                   if not (isinstance(files.get(k), str) and files.get(k).strip())]
    if missing_key:
        rep.fail(f"meta.files 缺少键：{', '.join(missing_key)}",
                 "运行 session_meta.py 重新生成 files.*（契约 §1 相对路径）")
    else:
        bad = [k for k in REQUIRED_META_FILES
               if not os.path.isfile(os.path.join(session, files[k]))]
        if bad:
            rep.fail(f"meta.files 指向的文件不存在：{', '.join(bad)}",
                     "检查文件落盘路径与 meta.files.* 是否一致")
        else:
            rep.ok(f"meta.files.* 全部存在（{len(REQUIRED_META_FILES)} 项）")
    if not (isinstance(meta.get("notes"), str) and "notes" in meta):
        rep.warn("meta.notes 缺失", "补 notes 字段（可空字符串）")
    return meta


def check_trace(rep, session, sid_info):
    rep.section("③ trace 首行 meta / frame 行数 / video_frame 连续（契约 §3）")
    path = os.path.join(session, "logs", "live_follow.trace.jsonl")
    if not os.path.isfile(path):
        rep.fail("logs/live_follow.trace.jsonl 不存在",
                 "录制时加 --trace <session>/logs/live_follow.trace.jsonl")
        return None
    rows = []
    bad_lines = []
    try:
        with open(path, encoding="utf-8") as fh:
            for no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    bad_lines.append(no)
    except Exception as e:
        rep.fail(f"trace 读取失败：{e}", "检查文件编码/权限")
        return None
    if bad_lines:
        rep.fail(f"trace 有 {len(bad_lines)} 行不是合法 JSON（行号 {bad_lines[:5]}）",
                 "重录；trace 必须一行一个 JSON 对象")
    if not rows:
        rep.fail("trace 为空", "重录并确认 --trace 路径正确")
        return None
    meta = rows[0]
    if not isinstance(meta, dict) or meta.get("type") != "meta":
        rep.fail("trace 首行不是 type=meta", "契约 §3：首行必须是 meta")
    else:
        rep.ok("trace 首行 type=meta")
        if meta.get("trace_v") == 1:
            rep.ok("trace_v = 1")
        elif meta.get("trace_v") is None:
            rep.warn("trace_v 缺失（旧版本 trace？）", "重录以写入 trace_v=1")
        else:
            rep.warn(f"trace_v = {meta.get('trace_v')!r}（当前契约 v1）")
        if meta.get("started_wall") is None:
            rep.fail("trace meta 缺少 started_wall", "重录（live_follow --trace）")
        else:
            rep.ok(f"trace meta started_wall = {_fnum(meta.get('started_wall'))}")
        if str(meta.get("session_id") or "") != os.path.basename(session):
            rep.warn(f"trace meta.session_id={meta.get('session_id')!r} 与目录名不一致",
                     "录制命令加 --session-id <sid>")
        else:
            rep.ok("trace meta.session_id 与目录名一致")
    frames = []
    nonframe = 0
    for row in rows[1:]:
        if isinstance(row, dict) and row.get("type") == "frame":
            frames.append(row)
        else:
            nonframe += 1
    if nonframe:
        rep.fail(f"trace 中有 {nonframe} 行不是 type=frame", "trace 只允许 meta + frame 行")
    else:
        rep.ok(f"frame 行数 = {len(frames)}（总行数 {len(rows)} = 1 meta + {len(frames)} frame）")
    if not frames:
        rep.fail("trace 没有 frame 行", "重录")
        return {"meta": meta, "n_frames": 0, "video_frames": 0, "wall_span": None}
    vfs = [r.get("video_frame") for r in frames]
    n_null = sum(1 for v in vfs if v is None)
    if n_null:
        rep.fail(f"有 {n_null} 帧 video_frame=null（录制会话每帧都应写入视频）",
                 "重录；未写视频的帧不该出现在录制 trace 里")
    nn = [v for v in vfs if v is not None]
    try:
        nn_int = [int(v) for v in nn]
    except (TypeError, ValueError):
        nn_int = []
        rep.fail("video_frame 存在非整数", "重录")
    if nn_int and nn_int == list(range(len(nn_int))):
        rep.ok(f"video_frame 连续 0..{len(nn_int) - 1}")
    elif nn_int:
        rep.fail(f"video_frame 不连续（共 {len(nn_int)} 个，最大 {max(nn_int)}；"
                 f"前 10 个 {nn_int[:10]}）", "重录；video_frame 必须从 0 连续递增")
    walls = [_fnum(r.get("wall")) for r in frames]
    if any(w is None for w in walls):
        rep.fail("frame.wall 缺失/非数字", "重录")
        wall_span = None
    else:
        mono = all(walls[i] >= walls[i - 1] for i in range(1, len(walls)))
        if mono:
            rep.ok("frame.wall 单调不减")
        else:
            rep.fail("frame.wall 非单调", "重录；检查系统时钟回跳")
        wall_span = walls[-1] - walls[0] if len(walls) > 1 else 0.0
    ii = [r.get("i") for r in frames]
    try:
        ii_int = [int(v) for v in ii]
    except (TypeError, ValueError):
        ii_int = []
    if ii_int and ii_int == list(range(len(ii_int))):
        rep.ok(f"控制环帧号 i 连续 0..{len(ii_int) - 1}")
    elif ii_int and all(ii_int[k] < ii_int[k + 1] for k in range(len(ii_int) - 1)):
        rep.warn(f"i 单调递增但有跳号（首 {ii_int[0]} / 末 {ii_int[-1]}，共 {len(ii_int)} 行）",
                 "正常（控制环丢帧）；确认 video_frame 仍连续即可")
    else:
        rep.fail("frame.i 不是单调递增", "重录")
    n_video = len(nn_int) if nn_int else 0
    return {"meta": meta, "n_frames": len(frames), "video_frames": n_video,
            "wall_span": wall_span, "vfs": nn_int}


def check_video(rep, session, trace_info):
    rep.section("④ 视频可解 / 帧数对齐 / 时长 vs wall 跨度（契约 §5）")
    path = os.path.join(session, "raw", "video.mp4")
    if not os.path.isfile(path):
        rep.fail("raw/video.mp4 不存在", "录制时加 --record <session>/raw/video.mp4")
        return
    info = _probe_video(path)
    if info is None:
        rep.fail("视频无法解码（cv2/ffprobe 都失败）",
                 "确认 raw/video.mp4 完整；NUC 上装 opencv-python 或 ffprobe")
        return
    rep.ok(f"视频可解：{info['width']}x{info['height']} fps={info['fps']:.3f} "
           f"frames={info['count']}（{info['backend']}）")
    n_video = info["count"]
    if trace_info and trace_info["video_frames"]:
        if n_video == trace_info["video_frames"]:
            rep.ok(f"视频帧数 {n_video} == trace video_frame 数 {trace_info['video_frames']}")
        else:
            rep.fail(f"视频帧数 {n_video} != trace video_frame 数 "
                     f"{trace_info['video_frames']}",
                     "重录；确认录制时没有丢帧/中断，且 trace 与视频同一次运行")
    else:
        rep.warn("trace 无可用 video_frame，跳过帧数对齐")
    span = trace_info.get("wall_span") if trace_info else None
    if span is None or span <= 0:
        rep.warn("trace 无有效 wall 跨度，跳过时长一致性检查")
        return
    duration = _fnum(n_video) / info["fps"] if info["fps"] else None
    if duration is None:
        rep.fail("无法由帧数/fps 计算视频时长", "检查视频容器 fps 元数据")
        return
    err = abs(duration - span) / span
    if err <= DURATION_TOL:
        rep.ok(f"视频时长 {duration:.3f}s vs wall 跨度 {span:.3f}s："
               f"误差 {err * 100:.2f}% ≤ {DURATION_TOL * 100:.0f}%")
    else:
        rep.fail(f"视频时长 {duration:.3f}s 与 wall 跨度 {span:.3f}s 误差 "
                 f"{err * 100:.2f}% > {DURATION_TOL * 100:.0f}%",
                 "重录；检查录制帧率是否按实测 fps（--record-fps 0）写入")


def check_metrics(rep, session, trace_info):
    rep.section("⑤ metrics.json 存在且 n_frames 对齐（契约 §6/§7.1）")
    path = os.path.join(session, "metrics.json")
    if not os.path.isfile(path):
        rep.fail("metrics.json 不存在",
                 "运行 python3 tools/analyze_session.py --session <dir>")
        return
    try:
        metrics = _load_json(path)
        if not isinstance(metrics, dict):
            raise ValueError("not a JSON object")
    except Exception as e:
        rep.fail(f"metrics.json 无法解析：{e}", "重跑 analyze_session.py")
        return
    rep.ok("metrics.json 可解析")
    n = metrics.get("n_frames")
    if n is None:
        rep.fail("metrics.json 缺少 n_frames 字段", "重跑 analyze_session.py（契约 §6）")
    elif trace_info and int(n) != trace_info["n_frames"]:
        rep.fail(f"metrics.n_frames={n} != trace frame 数 {trace_info['n_frames']}",
                 "重跑 analyze_session.py（可能读到了旧 trace/旧日志）")
    else:
        rep.ok(f"metrics.n_frames = {n}（与 trace 一致）")
    prov = metrics.get("provenance")
    if prov and prov != "trace":
        rep.warn(f"metrics.provenance={prov!r}（非 trace，指标精度退化为 1 Hz 文本日志）",
                 "确认 trace 存在后重跑 analyze_session.py")
    elif prov == "trace":
        rep.ok("metrics.provenance = trace")


def main(argv=None):
    ap = argparse.ArgumentParser("verify_session", description="G5 录制门禁")
    ap.add_argument("--session", required=True, help="session 目录")
    a = ap.parse_args(argv)
    session = os.path.abspath(os.path.expanduser(a.session)).rstrip(os.sep)
    rep = Report()
    print(f"[verify] session = {session}", flush=True)
    if not os.path.isdir(session):
        rep.fail(f"session 目录不存在：{session}", "检查路径 / 先跑 scripts/record_session.sh")
        return rep.done()
    sid = os.path.basename(session)
    try:
        sid_info = parse_session_id(sid)
        rep.ok(f"session_id 合法：{sid}（{sid_info['n_tokens']} token，"
               f"target={sid_info['target_type']}，{sid_info['distance_m']:g} m）")
    except SidError as e:
        rep.fail(f"目录名不是合法 session_id：{e}",
                 f"按契约 §2 重命名目录：{EXPECTED_FORMAT}")
        sid_info = None

    check_layout(rep, session)
    if sid_info is not None:
        check_meta(rep, session, sid_info)
    trace_info = check_trace(rep, session, sid_info)
    check_video(rep, session, trace_info)
    check_metrics(rep, session, trace_info)
    return rep.done()


if __name__ == "__main__":
    raise SystemExit(main())