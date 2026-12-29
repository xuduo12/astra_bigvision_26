#!/usr/bin/env python3
"""按接口契约生成 / 合并 session 的 meta.json。

用法（契约 §7.3 由 scripts/record_session.sh 调用）：
    python3 tools/session_meta.py --session <AA_ROOT>/data/2026-12-22/<sid> [--profile static]
    python3 tools/session_meta.py --session <dir> --validate     # 只校验 session_id，不写文件

- session_id 严格按 docs/plan/SESSION_PIPELINE_CONTRACT.md §2 解析（7 或 8 token）；
  非法直接非零退出并打印期望格式。
- meta.json 已存在时**合并**：自动字段（session_id/date/camera/software/files/target 的
  type/distance/yaw/motion）刷新，人工字段（operator/safety_officer/lighting/notes/
  target.color/pitch 等）保留。
- target.distance_m 必须与 session_id 的距离一致（±0.1 m），否则报错退出。
- 固件 sha256：扫 AA_ROOT/firmware 下 *.zip/*.hex，没有就写 "unknown"（verify 会 WARN）。
"""
from __future__ import annotations

import argparse
import copy
import datetime
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

AA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TARGET_MAP = {"large": "large_armor", "small": "small_armor"}
# motion token → (速度 m/s，人体可读文本；None=非匀速/轮换)
MOTION_MAP = {
    "static": (0.0, "static (0 m/s)"),
    "x05": (0.5, "x05 (0.5 m/s lateral)"),
    "x1": (1.0, "x1 (1.0 m/s lateral)"),
    "x2": (2.0, "x2 (2.0 m/s lateral)"),
    "y03": (0.3, "y03 (0.3 m/s longitudinal)"),
    "dual": (None, "dual (two-plate alternate)"),
}
DATE_RE = re.compile(r"^\d{8}$")
DIST_RE = re.compile(r"^(\d+)m$")
YAW_RE = re.compile(r"^(0|[+-]\d+)$")
PITCH_RE = re.compile(r"^([pm])(\d+)$")
EXP_RE = re.compile(r"^(\d+)ms$")
RUN_RE = re.compile(r"^r\d{2}$")
DEFAULT_CAMERA_MODEL = "MER-139-210U3C"
EXPECTED_FORMAT = ("<YYYYMMDD>_<large|small>_<N>m_<0|+deg|-deg>[_<pDEG|mDEG>]_"
                   "<static|x05|x1|x2|y03|dual>_<N>ms_rNN")

# 与 docs/plan/templates/session_meta.example.json 同构（部署包可能没有 docs/，故内置）
DEFAULT_META = {
    "session_id": "",
    "date": "",
    "operator": "",
    "safety_officer": "",
    "target": {
        "type": "",
        "color": "",
        "distance_m": None,
        "yaw_deg": None,
        "pitch_deg": None,
        "motion": "",
    },
    "lighting": {
        "extra_light": False,
        "lux_estimate": None,
        "notes": "",
    },
    "camera": {
        "model": DEFAULT_CAMERA_MODEL,
        "roi": [640, 640, 320, 192],
        "exposure_us": None,
        "gain": None,
        "fps_requested": 0,
        "fps_actual": None,
    },
    "software": {
        "repo_commit": "",
        "live_follow_args": "",
        "firmware_hex": "",
        "firmware_source": "",
        "config_sha256": "",
        "firmware_sha256": "",
    },
    "files": {
        "video": "raw/video.mp4",
        "log": "logs/live_follow.log",
        "detail": "logs/live_follow_detail.log",
        "trace": "logs/live_follow.trace.jsonl",
        "analysis": "logs/analysis.txt",
    },
    "notes": "",
    "profile": "",
}

FILES_LAYOUT = dict(DEFAULT_META["files"])


class SidError(ValueError):
    """session_id 不符合契约 §2。"""


class MetaError(ValueError):
    """meta 合并校验失败（如 distance 与 session_id 不一致）。"""


def _tokens(sid):
    return [t for t in str(sid).split("_")]


def parse_session_id(sid):
    """解析契约 §2 的 session_id，返回结构化字段；非法抛 SidError。"""
    if not sid or not str(sid).strip():
        raise SidError(f"空的 session_id；期望格式：{EXPECTED_FORMAT}")
    toks = _tokens(sid)
    if len(toks) not in (7, 8):
        raise SidError(f"session_id={sid!r} 有 {len(toks)} 个 token（_ 分隔），"
                       f"期望 7 或 8 个：{EXPECTED_FORMAT}")
    date_t, target_t, dist_t, yaw_t = toks[0], toks[1], toks[2], toks[3]
    pitch_t = toks[4] if len(toks) == 8 else None
    motion_t, exp_t, run_t = toks[-3], toks[-2], toks[-1]

    if not DATE_RE.match(date_t):
        raise SidError(f"date 段 {date_t!r} 不是 8 位数字 YYYYMMDD：{EXPECTED_FORMAT}")
    try:
        datetime.date(int(date_t[0:4]), int(date_t[4:6]), int(date_t[6:8]))
    except ValueError as e:
        raise SidError(f"date 段 {date_t!r} 不是合法日期：{e}") from e

    if target_t not in TARGET_MAP:
        raise SidError(f"target 段 {target_t!r} 非法，只允许 large / small：{EXPECTED_FORMAT}")
    m = DIST_RE.match(dist_t)
    if not m:
        raise SidError(f"distance 段 {dist_t!r} 非法，期望整数米 + m（如 3m）：{EXPECTED_FORMAT}")
    distance_m = float(int(m.group(1)))
    if distance_m <= 0:
        raise SidError(f"distance 段 {dist_t!r} 必须 > 0 m")
    if not YAW_RE.match(yaw_t):
        raise SidError(f"yaw 段 {yaw_t!r} 非法，期望 0 / +15 / -15（非零必须带符号）：{EXPECTED_FORMAT}")
    yaw_deg = float(int(yaw_t))

    pitch_deg = 0.0
    if pitch_t is not None:
        mp = PITCH_RE.match(pitch_t)
        if not mp:
            raise SidError(f"pitch 段 {pitch_t!r} 非法，期望 p<deg> / m<deg>（如 p10 / m10）："
                           f"{EXPECTED_FORMAT}")
        sign = 1.0 if mp.group(1) == "p" else -1.0
        pitch_deg = sign * float(int(mp.group(2)))
    if motion_t not in MOTION_MAP:
        raise SidError(f"motion 段 {motion_t!r} 非法，允许：{', '.join(MOTION_MAP)}："
                       f"{EXPECTED_FORMAT}")
    me = EXP_RE.match(exp_t)
    if not me:
        raise SidError(f"exposure 段 {exp_t!r} 非法，期望整数 + ms（如 80ms）：{EXPECTED_FORMAT}")
    exposure_ms = int(me.group(1))
    if exposure_ms <= 0:
        raise SidError(f"exposure 段 {exp_t!r} 必须 > 0 ms")
    if not RUN_RE.match(run_t):
        raise SidError(f"run 段 {run_t!r} 非法，期望 r + 两位序号（如 r01）：{EXPECTED_FORMAT}")

    motion_speed, motion_desc = MOTION_MAP[motion_t]
    return {
        "session_id": str(sid),
        "date": date_t,
        "date_dir": f"{date_t[0:4]}-{date_t[4:6]}-{date_t[6:8]}",
        "target_token": target_t,
        "target_type": TARGET_MAP[target_t],
        "distance_m": distance_m,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "pitch_token": pitch_t,
        "motion_token": motion_t,
        "motion_speed_mps": motion_speed,
        "motion_desc": motion_desc,
        "exposure_ms": exposure_ms,
        "exposure_us": exposure_ms * 1000,
        "run": run_t,
        "n_tokens": len(toks),
    }


def _sha256_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _git_rev():
    if os.environ.get("AA_GIT_REV"):
        return os.environ["AA_GIT_REV"].strip()
    try:
        p = subprocess.run(["git", "-C", AA_ROOT, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=3)
        rev = (p.stdout or "").strip()
        return rev if p.returncode == 0 and rev else ""
    except Exception:
        return ""


def _scan_firmware():
    """扫 AA_ROOT/firmware 下 *.zip/*.hex，取最新改动的一个算 sha256。"""
    cands = []
    fw_dir = os.path.join(AA_ROOT, "firmware")
    for pat in ("*.zip", "*.hex"):
        cands.extend(glob.glob(os.path.join(fw_dir, "**", pat), recursive=True))
    cands = [p for p in cands if os.path.isfile(p)]
    if not cands:
        return None, None
    newest = max(cands, key=os.path.getmtime)
    return _sha256_file(newest), os.path.relpath(newest, AA_ROOT)


def _local_iso_offsets():
    off = datetime.datetime.now().astimezone().strftime("%z")   # 例 +0800
    return (off[:3] + ":" + off[3:]) if len(off) == 5 else "+00:00"


def _read_trace_meta(session):
    path = os.path.join(session, "logs", "live_follow.trace.jsonl")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            line = fh.readline()
        row = json.loads(line)
        return row if isinstance(row, dict) and row.get("type") == "meta" else None
    except Exception:
        return None


def _read_live_log(session):
    """兼容旧包：从 live_follow.log 首行解析曝光/增益/实际帧率。"""
    info = {"exposure_us": None, "gain": None, "fps_requested": None,
            "fps_actual": None, "source": None}
    path = os.path.join(session, "logs", "live_follow.log")
    if not os.path.isfile(path):
        return info

    def _f(tok):
        try:
            return float(tok)
        except (TypeError, ValueError):
            return None

    try:
        for line in open(path, encoding="utf-8", errors="ignore"):
            m = re.search(r"camera actual_fps (\S+) requested_fps (\S+)", line)
            if m:
                info["fps_actual"] = _f(m.group(1))
                info["fps_requested"] = _f(m.group(2))
            m = re.search(r"^source (\S+) serial \S+ fast \S+ exposure (\S+) gain (\S+)", line)
            if m:
                info["source"] = m.group(1)
                info["exposure_us"] = _f(m.group(2))
                info["gain"] = _f(m.group(3))
    except Exception:
        pass
    return info


def _merge_defaults(existing):
    """把内置模板的缺省字段补进已有 meta（不覆盖已有值）。"""
    out = copy.deepcopy(existing) if isinstance(existing, dict) else {}
    for k, v in DEFAULT_META.items():
        if k not in out:
            out[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            for kk, vv in v.items():
                if kk not in out[k]:
                    out[k][kk] = copy.deepcopy(vv)
    return out


def build_meta(session, sid_info, profile="", existing=None,
               trace_meta=None, log_info=None):
    """生成/合并 meta dict（纯函数，便于测试）。"""
    trace_meta = trace_meta or {}
    log_info = log_info or {}
    meta = _merge_defaults(existing or {})

    sid = sid_info["session_id"]
    meta["session_id"] = sid
    tgt = meta["target"]
    tgt["type"] = sid_info["target_type"]

    # distance：已存在的人工值与 sid 不一致（>0.1 m）→ 报错，不静默覆盖
    old_dist = tgt.get("distance_m")
    if old_dist is not None:
        try:
            old_dist_f = float(old_dist)
        except (TypeError, ValueError):
            old_dist_f = None
        if old_dist_f is None:
            raise MetaError(f"meta.target.distance_m={old_dist!r} 不是数字")
        if abs(old_dist_f - sid_info["distance_m"]) > 0.1:
            raise MetaError(
                f"meta.target.distance_m={old_dist} 与 session_id 距离 "
                f"{sid_info['distance_m']:g} m 不一致（容差 ±0.1 m）；"
                f"请改目录名或修正 meta.json")
    tgt["distance_m"] = sid_info["distance_m"]
    tgt["yaw_deg"] = sid_info["yaw_deg"]
    # pitch：session_id 带 pitch token 时以 sid 为准；否则保留人工填入的 pitch
    if sid_info.get("pitch_token"):
        tgt["pitch_deg"] = sid_info["pitch_deg"]
    elif tgt.get("pitch_deg") is None:
        tgt["pitch_deg"] = 0.0
    tgt["motion"] = sid_info["motion_desc"]
    tgt["motion_token"] = sid_info["motion_token"]
    if tgt.get("color") is None:
        tgt["color"] = ""

    # date：优先 trace 的真实开始时刻；否则沿用同一天的已有值，再否则用 sid 日期
    tm = trace_meta or {}
    started_iso = tm.get("started_iso")
    if started_iso:
        meta["date"] = started_iso
    elif not str(meta.get("date") or "").startswith(sid_info["date_dir"]):
        meta["date"] = f"{sid_info['date_dir']}T00:00:00{_local_iso_offsets()}"

    # camera：trace（权威）> live_follow.log > 已有 > sid 曝光
    cam = meta["camera"]
    tcam = tm.get("camera") or {}
    model = cam.get("model") or DEFAULT_CAMERA_MODEL
    width = tcam.get("width") if tcam.get("width") is not None else None
    height = tcam.get("height") if tcam.get("height") is not None else None
    if width is None or height is None:
        old_roi = cam.get("roi") or [640, 640, 0, 0]
        width = width if width is not None else old_roi[0]
        height = height if height is not None else old_roi[1]
    ox = tcam.get("offset_x")
    oy = tcam.get("offset_y")
    old_roi = cam.get("roi") or [width, height, 0, 0]
    ox = ox if ox is not None else old_roi[2]
    oy = oy if oy is not None else old_roi[3]
    cam["model"] = model
    cam["roi"] = [int(width), int(height), int(ox), int(oy)]
    exposure = tcam.get("exposure_us")
    if exposure is None:
        exposure = log_info.get("exposure_us")
    if exposure is None:
        exposure = cam.get("exposure_us")
    if exposure is None:
        exposure = sid_info["exposure_us"]
    cam["exposure_us"] = exposure
    gain = tcam.get("gain")
    if gain is None:
        gain = log_info.get("gain")
    if gain is None:
        gain = cam.get("gain")
    cam["gain"] = gain
    fps_req = tcam.get("fps_requested")
    if fps_req is None:
        fps_req = log_info.get("fps_requested")
    cam["fps_requested"] = fps_req if fps_req is not None else cam.get("fps_requested", 0)
    fps_act = tcam.get("fps_actual")
    if fps_act is None:
        fps_act = log_info.get("fps_actual")
    cam["fps_actual"] = fps_act

    # software：git rev / config sha / firmware sha / live_follow args
    sw = meta["software"]
    rev = (tm.get("git_rev") or "").strip()
    if not rev or rev == "unknown":
        rev = (meta.get("software") or {}).get("repo_commit") or _git_rev()
    sw["repo_commit"] = rev or ""
    argv = tm.get("argv")
    if isinstance(argv, list) and argv:
        sw["live_follow_args"] = " ".join(str(v) for v in argv)
    elif not sw.get("live_follow_args"):
        sw["live_follow_args"] = ""
    cfg_sha = tm.get("config_sha256")
    if not cfg_sha:
        cfg_name = tm.get("config") or "config/competition_live.yaml"
        cfg_path = cfg_name if os.path.isabs(cfg_name) else os.path.join(AA_ROOT, cfg_name)
        cfg_sha = _sha256_file(cfg_path) or ""
    sw["config_sha256"] = cfg_sha
    fw_sha, fw_src = _scan_firmware()
    if fw_sha:
        sw["firmware_hex"] = fw_sha
        sw["firmware_sha256"] = fw_sha
        sw["firmware_source"] = fw_src or ""
    else:
        fw_hex = sw.get("firmware_hex") or ""
        sw["firmware_hex"] = fw_hex if fw_hex else "unknown"
        sw["firmware_sha256"] = sw.get("firmware_sha256") or sw["firmware_hex"]
        sw["firmware_source"] = sw.get("firmware_source") or "unknown"

    # files：固定相对路径（契约 §1）
    meta["files"] = dict(FILES_LAYOUT)
    meta["profile"] = profile or meta.get("profile") or ""

    if meta.get("notes") is None:
        meta["notes"] = ""
    if meta.get("operator") is None:
        meta["operator"] = ""
    if meta.get("safety_officer") is None:
        meta["safety_officer"] = ""
    lig = meta["lighting"]
    if lig.get("extra_light") is None:
        lig["extra_light"] = False
    return meta


def _session_dir(arg):
    p = os.path.abspath(os.path.expanduser(arg))
    return p.rstrip(os.sep) or p


def main(argv=None):
    ap = argparse.ArgumentParser("session_meta")
    ap.add_argument("--session", required=True, help="session 目录（目录名即 session_id）")
    ap.add_argument("--profile", default="", help="参数组 static|dynamic|balanced（写入 meta.profile）")
    ap.add_argument("--validate", action="store_true", help="只解析校验 session_id，不写 meta.json")
    ap.add_argument("--json", action="store_true", help="stdout 打印生成的 meta JSON")
    a = ap.parse_args(argv)

    session = _session_dir(a.session)
    sid = os.path.basename(session)
    try:
        sid_info = parse_session_id(sid)
    except SidError as e:
        print(f"[session_meta] ERROR: {e}", file=sys.stderr)
        print(f"[session_meta] 期望格式（7 或 8 个 _ 分隔 token）: {EXPECTED_FORMAT}",
              file=sys.stderr)
        return 2

    date_parent = os.path.basename(os.path.dirname(session))
    if date_parent and date_parent != sid_info["date_dir"]:
        print(f"[session_meta] WARN: 目录父级 {date_parent!r} != session_id 日期目录 "
              f"{sid_info['date_dir']!r}（契约 §1）", file=sys.stderr)

    if a.validate:
        print(f"[session_meta] OK session_id={sid} tokens={sid_info['n_tokens']} "
              f"date={sid_info['date_dir']} target={sid_info['target_type']} "
              f"distance={sid_info['distance_m']:g}m yaw={sid_info['yaw_deg']:g} "
              f"pitch={sid_info['pitch_deg']:g} motion={sid_info['motion_token']} "
              f"exposure={sid_info['exposure_ms']}ms run={sid_info['run']}")
        return 0

    if not os.path.isdir(session):
        print(f"[session_meta] ERROR: session 目录不存在: {session}", file=sys.stderr)
        return 2
    meta_path = os.path.join(session, "meta.json")
    existing = None
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                existing = json.load(fh)
        except Exception as e:
            print(f"[session_meta] ERROR: 已有 meta.json 无法解析（{e}）；"
                  f"请修复或删除后重跑", file=sys.stderr)
            return 3
    trace_meta = _read_trace_meta(session)
    log_info = _read_live_log(session)
    try:
        meta = build_meta(session, sid_info, profile=a.profile, existing=existing,
                          trace_meta=trace_meta, log_info=log_info)
    except MetaError as e:
        print(f"[session_meta] ERROR: {e}", file=sys.stderr)
        return 3

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    n_manual = sum(1 for k in ("operator", "safety_officer") if not str(meta.get(k) or "").strip())
    n_manual += 0 if meta["target"].get("color") else 1
    print(f"[session_meta] wrote {meta_path}")
    print(f"[session_meta] session={sid} target={meta['target']['type']} "
          f"distance={meta['target']['distance_m']:g}m yaw={meta['target']['yaw_deg']:g} "
          f"pitch={meta['target']['pitch_deg']:g} motion={meta['target']['motion']}")
    print(f"[session_meta] camera exposure_us={meta['camera'].get('exposure_us')} "
          f"gain={meta['camera'].get('gain')} fps_actual={meta['camera'].get('fps_actual')}")
    print(f"[session_meta] software commit={meta['software'].get('repo_commit') or '?'} "
          f"config_sha256={(meta['software'].get('config_sha256') or '?')[:12]} "
          f"firmware={(meta['software'].get('firmware_source') or '?')}")
    if n_manual:
        print(f"[session_meta] TODO 人工补填 {n_manual} 项：operator / safety_officer / "
              f"target.color（verify_session 会判 FAIL）")
    if a.json:
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())