#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线指标计算库（SESSION_PIPELINE_CONTRACT v1 §6）。

设计约束：
- **纯计算**：不访问文件系统、不读时钟做业务判定（``analyzed_at`` 由调用方传入）；
  输入 = 已解析的帧 dict 列表（trace frame 行或 1 Hz 文本回退行）+ 可选 meta dict，
  输出 = dict。方便单测与离线复算。
- **缺值用 None（JSON null），不用 0 冒充**：没有样本的指标输出 null；有样本但值确实是 0
  才输出 0。
- **百分位自实现**：线性插值（``pos=(n-1)*q/100`` 后相邻秩插值，与 numpy 默认 linear 等价），
  确定性、不依赖 numpy 版本差异。
- 口径以 ``docs/plan/SESSION_PIPELINE_CONTRACT.md`` §6 为准，本模块的 ``METRIC_DEFINITIONS``
  把每条指标的精确公式写死，metrics.json 会原样带出（可审计）。

用法::

    from autoaim import metrics as M
    parsed = M.parse_trace_text(text)               # {"meta","frames","skipped",...}
    res = M.compute_metrics(parsed["frames"], trace_meta=parsed["meta"],
                            provenance="trace", mode="static")
    gate = M.evaluate_gate(res, "static")
    doc = M.build_metrics_document(session_id="...", metrics=res, gate=gate, ...)
    print(M.render_report(doc))
    row = M.build_csv_row(doc)
"""
from __future__ import annotations

import json
import math
import re
import statistics
from datetime import datetime, timedelta, timezone

SCHEMA = "autoaim-metrics/1"
CST = timezone(timedelta(hours=8))

#: 靶面尺寸（mm）。small 为官方 GLB 值；large 220×110 待核，meta 可覆盖。
PLATE_SIZES_MM = {
    "small": (133.797, 52.081),
    "large": (220.0, 110.0),
}
PLATE_SOURCES = {
    "small": "small 标称 133.797×52.081 mm（官方 GLB）",
    "large": "large 标称 220×110 mm（【待核】，meta 可覆盖）",
}

#: metrics.csv 列顺序，必须与 docs/plan/templates/metrics_template.csv 完全一致。
CSV_COLUMNS = [
    "session_id", "target", "distance_m", "angle_deg", "motion", "exposure_us",
    "fps_actual", "hit_pct", "no_det_gap_s", "lock_switch_count", "dyaw_rms_deg",
    "dyaw_max_deg", "dpitch_rms_deg", "dpitch_max_deg", "settle_s", "overshoot_deg",
    "impact_cep50_mm", "impact_cep90_mm", "plate_hit_pct", "notes",
]

#: 门禁（契约 §7.1 / 交接文档 §5.3）。
#: static 对照 G1/G2；dynamic / balanced 对照 G3。
GATE_SPECS = {
    "static": {
        "gate": "G1/G2",
        "label": "静态（G1/G2）",
        "items": [
            ("hit_pct_frame", ">=", 95.0, "%"),
            ("dyaw_rms_deg", "<=", 0.2, "°"),
            ("dpitch_rms_deg", "<=", 0.2, "°"),
            ("no_det_gap_max_s", "<=", 0.5, "s"),
        ],
    },
    "dynamic": {
        "gate": "G3",
        "label": "动态（G3）",
        "items": [
            ("hit_pct_frame", ">=", 80.0, "%"),
            ("dyaw_rms_deg", "<=", 1.5, "°"),
            ("aim_max_deg", "<=", 3.0, "°"),
        ],
    },
}
GATE_SPECS["balanced"] = GATE_SPECS["dynamic"]

#: 指标定义（写进 metrics.json 的 definitions，口径可审计）。
METRIC_DEFINITIONS = {
    "hit_pct_frame": "100 * #{pose_ok=true} / n_frames（trace 逐帧口径；pose_ok 缺失的帧按未命中计）；"
                     "1 Hz 文本回退取末行累计 hit=NN%（该累计值由程序逐帧计数，精确；无 hit 字段时退回 dets>0 行占比）",
    "hit_pct_logged": "1 Hz 文本日志最后一行累计 hit=NN% 的值（交叉校验；缺失为 null）",
    "hit_pct_det": "100 * #{dets>0} / n_frames（逐帧检出口径；1 Hz 文本回退时为 dets>0 行占比，即文档中的粗口径 hit%）",
    "no_det_gap_max_s": "连续 pose_ok=false 段的最大时长 = wall(last)-wall(first) + median(loop_ms)/1000；"
                        "文本回退无 loop_ms，仅用相邻 dets=0 行 t 差（低估）",
    "n_det_zero_frames": "dets=0 的帧数",
    "n_det_zero_runs": "连续 dets=0 的段数",
    "lock_switch_count": "相邻帧 lock 值变化次数；首次 None→T# 上锁不计；T#→None 丢失、None→T# 重捕、T#→其他 T# 均计",
    "lock_target_switch_count": "只统计 T#→其他 T# 的目标切换次数（不含丢失/重捕，诊断用）",
    "lock_max_hold_s": "同一非空 lock 值最长连续时长（s）",
    "lock_continuity_pct": "lock_max_hold_s / duration_s * 100（会话时长占比，%）",
    "dyaw_rms_deg": "sqrt(mean(dyaw^2))，dyaw 非空样本（deg）",
    "dyaw_max_deg": "max(|dyaw|)，dyaw 非空样本（deg）",
    "dpitch_rms_deg": "sqrt(mean(dpitch^2))，dpitch 非空样本（deg）",
    "dpitch_max_deg": "max(|dpitch|)，dpitch 非空样本（deg）",
    "aim_rms_deg": "sqrt(mean(dyaw^2 + dpitch^2))，仅取两轴同时非空的帧（deg）",
    "aim_max_deg": "max(dyaw_max_deg, dpitch_max_deg)（deg；任一轴无样本则为 null）",
    "settle_s": "目标出现事件到首次 |dyaw|≤0.5° ∧ |dpitch|≤0.5° 且此后连续 ≥0.3 s 成立的时间中位数（s）；"
                "目标出现 = pose_ok 由 false→true 且此前无目标 ≥0.5 s",
    "settle_min_s": "上述 settle 时间的最小值（s）",
    "settle_max_s": "上述 settle 时间的最大值（s）",
    "settle_n_events": "成功收敛的事件数",
    "settle_n_unsettled": "目标出现但未在数据末尾前满足收敛条件的事件数",
    "overshoot_deg": "逐事件超调中位数：进入 ±0.5° 前 dyaw 主符号 sign0；进入后 2 s 内 B=max(0,max(-sign0*dyaw))；"
                     "overshoot=max(0,B-0.5°)（deg）",
    "overshoot_max_deg": "逐事件超调最大值（deg）",
    "overshoot_n_events": "可计算超调的事件数",
    "fps_real": "trace: (n_frames-1)/(wall_last-wall_first) Hz；文本回退: (frames_last-frames_first)/(t_last-t_first) 估计值",
    "lat_ms_mean": "非空 lat_ms 均值（ms）",
    "lat_ms_p95": "非空 lat_ms 的 P95（线性插值，ms）",
    "impact_x_mm": "逐帧虚拟落点 x=1000*d*tan(dyaw+bias_yaw) 的算术平均（mm，signed 系统偏差）【推断】",
    "impact_y_mm": "逐帧虚拟落点 y=1000*d*tan(dpitch+bias_pitch) 的算术平均（mm，signed 系统偏差）【推断】",
    "impact_2d_std_mm": "逐帧虚拟落点 (x,y) 的总体标准差 {sx, sy}（mm，ddof=0）【推断】",
    "impact_r_mean_mm": "逐帧虚拟落点半径 r=hypot(x,y) 的均值（mm）【推断】",
    "cep50_mm": "落点半径 r 的 P50（线性插值，mm）【推断】",
    "cep90_mm": "落点半径 r 的 P90（线性插值，mm）【推断】",
    "n_impact_frames": "可计算虚拟落点的帧数（dyaw/dpitch/distance_m 同时非空且 distance>0）",
    "plate_hit_pct": "|x|≤plate_w/2 ∧ |y|≤plate_h/2 的帧比例（%，闭区间，等号算命中）【推断】",
    "plate_w_mm": "本次判定所用板面宽（mm）",
    "plate_h_mm": "本次判定所用板面高（mm）",
    "impact_bias_yaw_deg": "虚拟落点 yaw 偏置（deg，来自 meta.ballistics.bias_yaw_deg，缺省 0）",
    "impact_bias_pitch_deg": "虚拟落点 pitch 偏置（deg，来自 meta.ballistics.bias_pitch_deg，缺省 0）",
    "median_loop_ms": "loop_ms 中位数（ms；文本回退无此列时为 null）",
    "median_distance_m": "distance_m 中位数（m）",
    "exposure_us_median": "帧级 exp_us 中位数（us；文本回退从 exp=NNNus 解析）",
    "duration_s": "会话时长：trace 用 wall_last-started_wall（无则 max(t)）；文本回退用 max(t)（s）",
    "n_frames": "帧数（trace 为 type=frame 行数；文本回退为 t= 行数）",
}

# 必须出现的契约指标键（保持固定顺序，方便报告与测试）。
CONTRACT_METRIC_KEYS = [
    "hit_pct_frame", "hit_pct_logged", "no_det_gap_max_s",
    "lock_switch_count", "lock_max_hold_s", "lock_continuity_pct",
    "dyaw_rms_deg", "dyaw_max_deg", "dpitch_rms_deg", "dpitch_max_deg",
    "settle_s", "overshoot_deg", "fps_real", "lat_ms_mean", "lat_ms_p95",
    "impact_x_mm", "impact_y_mm", "impact_2d_std_mm", "cep50_mm", "cep90_mm",
    "plate_hit_pct", "plate_w_mm", "plate_h_mm", "aim_rms_deg",
]

_NONE_STRINGS = {"", "none", "null", "nan", "?", "-", "n/a", "na"}


class TraceFormatError(ValueError):
    """trace.jsonl 结构非法（首行不是 type=meta 等）。"""


# ---------------------------------------------------------------------------
# 基础统计（确定性，不依赖 numpy）
# ---------------------------------------------------------------------------

def _num(v):
    """宽松数值转换：None / bool / 非数字字符串 → None。"""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        s = v.strip()
        if s.lower() in _NONE_STRINGS:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _int(v):
    f = _num(v)
    return None if f is None else int(round(f))


def percentile(values, q):
    """线性插值百分位（q∈[0,100]）；空样本返回 None。

    实现与 numpy percentile(method='linear') 等价：
    pos=(n-1)*q/100，取 floor/ceil 两秩线性插值。
    """
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    q = max(0.0, min(100.0, float(q)))
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] + (vals[hi] - vals[lo]) * frac


def rms(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def mean(values):
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def std(values):
    """总体标准差（ddof=0）：整段会话帧视为总体；空样本 None，单样本 0.0。"""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def max_abs(values):
    vals = [abs(float(v)) for v in values if v is not None]
    return max(vals) if vals else None


def _vals(frames, key):
    out = []
    for f in frames:
        v = _num(f.get(key)) if isinstance(f, dict) else None
        if v is not None:
            out.append(v)
    return out


def _frame_time(f):
    """帧时间：优先 wall（epoch s），否则 t（相对 s）。"""
    w = _num(f.get("wall"))
    if w is not None:
        return w
    return _num(f.get("t"))


# ---------------------------------------------------------------------------
# 解析：trace.jsonl / 1 Hz 文本日志（纯字符串处理，无文件访问）
# ---------------------------------------------------------------------------

def _lock_value(v):
    """lock 归一化成 int；None / 'None' / 0 / 非法 → None。"""
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        i = int(round(float(v)))
        return i if i > 0 else None
    s = str(v).strip()
    if s.upper().startswith("T"):
        s = s[1:]
    try:
        i = int(round(float(s)))
    except ValueError:
        return None
    return i if i > 0 else None


def _normalize_trace_frame(raw):
    """trace frame 行 → 统一的帧 dict（只保留计算需要的字段）。"""
    f = {
        "pose_ok": raw.get("pose_ok") if isinstance(raw.get("pose_ok"), bool) else None,
        "dets": _int(raw.get("dets")),
        "t": _num(raw.get("t")),
        "wall": _num(raw.get("wall")),
        "loop_ms": _num(raw.get("loop_ms")),
        "dyaw": _num(raw.get("dyaw")),
        "dpitch": _num(raw.get("dpitch")),
        "distance_m": _num(raw.get("distance_m")),
        "lat_ms": _num(raw.get("lat_ms")),
        "exp_us": _num(raw.get("exp_us")),
    }
    # lock：只有原始行里真的有这个 key 才记录（用于区分“字段缺失”和“未锁定”）。
    if "lock" in raw:
        f["lock"] = _lock_value(raw.get("lock"))
    d = f["distance_m"]
    if d is not None and d <= 0:
        f["distance_m"] = None
    return f


def parse_trace_text(text):
    """解析 live_follow.trace.jsonl 文本，返回 dict。

    返回：{"meta": dict, "frames": [frame...], "skipped": n, "n_lines": n}
    首行必须是 type=meta，否则抛 TraceFormatError；坏行计入 skipped（不静默丢失）。
    """
    meta = None
    frames = []
    skipped = 0
    n_lines = 0
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        n_lines += 1
        try:
            obj = json.loads(s)
        except (ValueError, TypeError):
            skipped += 1
            continue
        if not isinstance(obj, dict):
            skipped += 1
            continue
        typ = obj.get("type")
        if typ == "meta":
            if meta is None:
                meta = obj
            else:
                skipped += 1
        elif typ == "frame":
            frames.append(_normalize_trace_frame(obj))
        else:
            skipped += 1
    if meta is None:
        raise TraceFormatError("trace 首行不是 type=meta（或 meta 行缺失）")
    return {"meta": meta, "frames": frames, "skipped": skipped, "n_lines": n_lines}


_TOKEN_CACHE = {}


def _token(line, key):
    """按 ``key=value`` 从 1 Hz 文本行抓一个 token（value 到空白为止）。"""
    pat = _TOKEN_CACHE.get(key)
    if pat is None:
        pat = re.compile(r"(?:^|\s)" + re.escape(key) + r"=([^\s]+)")
        _TOKEN_CACHE[key] = pat
    m = pat.search(line)
    return m.group(1) if m else None


def _parse_detail_line(line):
    """解析一行 ``t=...`` 的 1 Hz 文本日志。格式见 live_follow.py 的 log(...)。"""
    tm = _token(line, "t")
    if tm is None:
        return None
    try:
        t = float(tm)
    except ValueError:
        return None

    def num(key, strip=""):
        v = _token(line, key)
        if v is None or v.lower() in _NONE_STRINGS:
            return None
        if strip and v.endswith(strip):
            v = v[: -len(strip)]
        try:
            return float(v)
        except ValueError:
            return None

    def intval(key):
        v = _token(line, key)
        if v is None:
            return None
        try:
            return int(round(float(v)))
        except ValueError:
            return None

    dets = intval("dets")
    f = {
        "pose_ok": (dets > 0) if dets is not None else None,  # 1 Hz 回退：dets>0 作为目标存在代理
        "dets": dets,
        "t": t,
        "wall": None,
        "loop_ms": None,
        "frames_total": intval("frames"),
        "hit_pct_cum": None,
        "distance_m": num("dist"),
        "dyaw": num("dyaw"),
        "dpitch": num("dpitch"),
        "lat_ms": None,
        "exp_us": num("exp", strip="us"),
    }
    hit = _token(line, "hit")
    if hit is not None and hit.endswith("%"):
        try:
            f["hit_pct_cum"] = float(hit[:-1])
        except ValueError:
            f["hit_pct_cum"] = None
    lat = _token(line, "lat")
    if lat is not None and lat.lower() not in _NONE_STRINGS:
        lat = lat[:-2] if lat.endswith("ms") else lat
        try:
            f["lat_ms"] = float(lat)
        except ValueError:
            f["lat_ms"] = None
    if "lock" in line:
        f["lock"] = _lock_value(_token(line, "lock"))
    d = f["distance_m"]
    if d is not None and d <= 0:
        f["distance_m"] = None
    return f


def parse_detail_log_text(text):
    """解析 1 Hz 文本日志（live_follow_detail.log），返回 dict。

    返回：{"frames": [...], "last_hit_pct": float|None, "n_rows": n,
           "prefix": [非 t= 行（最多 40 行）], "fps_actual": float|None}
    非 ``t=`` 开头的行（告警/FATAL 等）跳过并保留前缀，便于在报告里溯源。
    """
    frames = []
    prefix = []
    last_hit = None
    fps_actual = None
    for line in (text or "").splitlines():
        s = line.rstrip()
        if not s.startswith("t="):
            if len(prefix) < 40:
                prefix.append(s)
            m = re.search(r"camera\s+actual_fps\s+([0-9.]+)", s)
            if m:
                fps_actual = _num(m.group(1))
            continue
        f = _parse_detail_line(s)
        if f is None:
            continue
        frames.append(f)
        if f.get("hit_pct_cum") is not None:
            last_hit = f["hit_pct_cum"]
    return {"frames": frames, "last_hit_pct": last_hit, "n_rows": len(frames),
            "prefix": prefix, "fps_actual": fps_actual}


# ---------------------------------------------------------------------------
# 靶面 / 虚拟落点
# ---------------------------------------------------------------------------

def resolve_plate(plate_mode="auto", session_meta=None, trace_meta=None):
    """决定本次判定用的靶面尺寸。

    plate_mode: "small" / "large" / "auto"（auto 读 meta.target.type）。
    优先 meta 覆盖：session_meta.target.plate_w_mm/plate_h_mm 或 session_meta.plate.w_mm/h_mm。
    返回 dict：{plate, plate_w_mm, plate_h_mm, plate_source, nominal_mm, warnings}
    """
    warnings = []
    session_meta = session_meta or {}
    target = session_meta.get("target") or {}
    ptype = str(target.get("type") or "").strip().lower()

    if plate_mode == "auto":
        if ptype in ("large_armor", "large"):
            name = "large"
        elif ptype in ("small_armor", "small"):
            name = "small"
        else:
            name = "small"
            warnings.append("--plate auto 无法从 meta.target.type 判定靶型（meta 缺失或 type 非法），按 small 处理【待核】")
    elif plate_mode in ("small", "large"):
        name = plate_mode
    else:
        name = "small"
        warnings.append(f"--plate={plate_mode!r} 非法，按 small 处理")

    nominal = PLATE_SIZES_MM[name]
    w, h = float(nominal[0]), float(nominal[1])
    source = PLATE_SOURCES[name]

    def _override(d, keys):
        for key in keys:
            val = _num(d.get(key)) if isinstance(d, dict) else None
            if val is not None and val > 0:
                return val
        return None

    w2 = _override(target, ("plate_w_mm", "plate_width_mm"))
    h2 = _override(target, ("plate_h_mm", "plate_height_mm"))
    nw = _override(session_meta.get("plate") or {}, ("w_mm", "width_mm", "plate_w_mm"))
    nh = _override(session_meta.get("plate") or {}, ("h_mm", "height_mm", "plate_h_mm"))
    if w2 is None:
        w2 = nw
    if h2 is None:
        h2 = nh
    if w2 is not None and h2 is not None:
        w, h = float(w2), float(h2)
        source = f"meta 覆盖 {w:g}×{h:g} mm（标称 {nominal[0]:g}×{nominal[1]:g}）"
    elif name == "large":
        warnings.append("large 靶面 220×110 mm 为【待核】值，且 meta 未覆盖 plate_w_mm/plate_h_mm；请按实测装甲板修正")

    return {
        "plate": name,
        "plate_w_mm": w,
        "plate_h_mm": h,
        "plate_source": source,
        "nominal_mm": [float(nominal[0]), float(nominal[1])],
        "warnings": warnings,
    }


def impact_points(frames, bias_yaw_deg=0.0, bias_pitch_deg=0.0):
    """逐帧虚拟落点【推断】：x=1000*d*tan(dyaw+bias_yaw)，y=1000*d*tan(dpitch+bias_pitch)。

    仅当 dyaw / dpitch / distance_m 同时非空且 distance_m>0 时产生一个点。
    """
    pts = []
    by = float(bias_yaw_deg or 0.0)
    bp = float(bias_pitch_deg or 0.0)
    for f in frames:
        dy = _num(f.get("dyaw"))
        dp = _num(f.get("dpitch"))
        d = _num(f.get("distance_m"))
        if dy is None or dp is None or d is None or d <= 0:
            continue
        x = 1000.0 * d * math.tan(math.radians(dy + by))
        y = 1000.0 * d * math.tan(math.radians(dp + bp))
        pts.append({"x_mm": x, "y_mm": y})
    return pts


def plate_hit_mask(points, plate_w_mm, plate_h_mm):
    """板面命中掩码：|x|≤w/2 ∧ |y|≤h/2（闭区间，等号算命中）。"""
    hw = float(plate_w_mm) / 2.0
    hh = float(plate_h_mm) / 2.0
    return [abs(float(p["x_mm"])) <= hw and abs(float(p["y_mm"])) <= hh for p in points]


def summarize_impacts(points, plate_w_mm, plate_h_mm):
    """虚拟落点汇总【推断】：均值偏差 / 2D 总体标准差 / CEP / 板面命中率。"""
    n = len(points)
    if n == 0:
        return {
            "impact_x_mm": None, "impact_y_mm": None,
            "impact_2d_std_mm": None, "impact_r_mean_mm": None,
            "cep50_mm": None, "cep90_mm": None,
            "plate_hit_pct": None, "n_impact_frames": 0,
        }
    xs = [float(p["x_mm"]) for p in points]
    ys = [float(p["y_mm"]) for p in points]
    rs = [math.hypot(x, y) for x, y in zip(xs, ys)]
    hits = plate_hit_mask(points, plate_w_mm, plate_h_mm)
    return {
        "impact_x_mm": sum(xs) / n,
        "impact_y_mm": sum(ys) / n,
        "impact_2d_std_mm": {"sx": std(xs), "sy": std(ys)},
        "impact_r_mean_mm": sum(rs) / n,
        "cep50_mm": percentile(rs, 50.0),
        "cep90_mm": percentile(rs, 90.0),
        "plate_hit_pct": 100.0 * sum(1 for b in hits if b) / n,
        "n_impact_frames": n,
    }


# ---------------------------------------------------------------------------
# 事件：目标出现 / 收敛 / 超调
# ---------------------------------------------------------------------------

SETTLE_TOL_DEG = 0.5
SETTLE_HOLD_S = 0.3
OVERSHOOT_WINDOW_S = 2.0
TARGET_GAP_S = 0.5


def target_events(frames, min_absent_s=TARGET_GAP_S):
    """目标出现事件：pose_ok 由 false→true 且此前无目标 ≥min_absent_s。

    返回 [{"index": i, "t": t, "prior_no_target_s": 时长}, ...]
    """
    events = []
    first_time = None
    last_target_time = None
    for i, f in enumerate(frames):
        tm = _frame_time(f)
        if first_time is None:
            first_time = tm
        if f.get("pose_ok") is True:
            prev = frames[i - 1].get("pose_ok") if i > 0 else None
            if prev is not True:
                ref = last_target_time if last_target_time is not None else first_time
                absent = (tm - ref) if (tm is not None and ref is not None) else None
                if absent is not None and absent >= float(min_absent_s) - 1e-9:
                    events.append({"index": i, "t": tm, "prior_no_target_s": absent})
            last_target_time = tm
    return events


def _settle_condition(f, tol=SETTLE_TOL_DEG):
    dy = _num(f.get("dyaw"))
    dp = _num(f.get("dpitch"))
    return (dy is not None and dp is not None
            and abs(dy) <= tol + 1e-12 and abs(dp) <= tol + 1e-12)


def _find_settle_entry(frames, cond, start_idx, hold_s=SETTLE_HOLD_S):
    """从 start_idx 起找首个“条件成立且持续 ≥hold_s”的连续段，返回 (entry_idx, hold_s)。"""
    n = len(frames)
    k = max(0, int(start_idx))
    while k < n:
        if not cond[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and cond[j + 1]:
            j += 1
        t0 = _frame_time(frames[k])
        t1 = _frame_time(frames[j])
        if t0 is not None and t1 is not None and (t1 - t0) >= float(hold_s) - 1e-9:
            return k, t1 - t0
        if j >= n - 1:
            return None, None
        k = j + 1
    return None, None


def _overshoot_for_event(frames, event, entry_idx, tol=SETTLE_TOL_DEG,
                         window_s=OVERSHOOT_WINDOW_S):
    """单事件超调：见 METRIC_DEFINITIONS['overshoot_deg']。无法判定符号时返回 None。"""
    i = int(event["index"])
    k = int(entry_idx)
    pre = []
    for f in frames[i:k]:
        dy = _num(f.get("dyaw"))
        if dy is not None:
            pre.append(dy)
    if not pre:
        return None
    m = sum(pre) / len(pre)
    if m > 0:
        sign0 = 1.0
    elif m < 0:
        sign0 = -1.0
    else:
        nz = [v for v in pre if abs(v) > 1e-12]
        if not nz:
            return None
        sign0 = 1.0 if nz[-1] > 0 else -1.0
    t_entry = _frame_time(frames[k])
    if t_entry is None:
        return None
    post = []
    for f in frames[k:]:
        tm = _frame_time(f)
        if tm is None:
            continue
        if tm > t_entry + float(window_s) + 1e-9:
            break
        dy = _num(f.get("dyaw"))
        if dy is not None:
            post.append(dy)
    if not post:
        return None
    b = max(0.0, max(-sign0 * v for v in post))
    return {
        "overshoot_deg": max(0.0, b - tol),
        "B_deg": b,
        "sign0": sign0,
        "approach_deg": max(abs(v) for v in pre),
    }


def settle_and_overshoot(frames):
    """返回 (settle_stats, overshoot_stats, events, details)。"""
    events = target_events(frames)
    cond = [_settle_condition(f) for f in frames]
    settles = []
    overs = []
    details = []
    unresolved = 0
    for ev in events:
        k, hold = _find_settle_entry(frames, cond, ev["index"])
        if k is None:
            unresolved += 1
            continue
        settle_s = None
        t_ev = ev["t"]
        t_entry = _frame_time(frames[k])
        if t_ev is not None and t_entry is not None:
            settle_s = t_entry - t_ev
        detail = {"event": ev, "entry_index": k, "hold_s": hold, "settle_s": settle_s}
        if settle_s is not None:
            settles.append(settle_s)
        ov = _overshoot_for_event(frames, ev, k)
        if ov is not None:
            overs.append(ov)
            detail["overshoot"] = ov
        details.append(detail)

    settle_stats = {
        "settle_s": statistics.median(settles) if settles else None,
        "settle_min_s": min(settles) if settles else None,
        "settle_max_s": max(settles) if settles else None,
        "settle_n_events": len(settles),
        "settle_n_unsettled": unresolved,
    }
    ov_vals = [o["overshoot_deg"] for o in overs]
    overshoot_stats = {
        "overshoot_deg": statistics.median(ov_vals) if ov_vals else None,
        "overshoot_max_deg": max(ov_vals) if ov_vals else None,
        "overshoot_n_events": len(ov_vals),
        "overshoot_approach_median_deg": statistics.median(
            [o["approach_deg"] for o in overs]) if overs else None,
    }
    return settle_stats, overshoot_stats, events, details


# ---------------------------------------------------------------------------
# 锁定连续性
# ---------------------------------------------------------------------------

def lock_metrics(frames):
    """锁定相关指标；trace 帧里完全没有 lock 字段时全部为 None。"""
    has_lock_field = any(isinstance(f, dict) and "lock" in f for f in frames)
    if not has_lock_field:
        return {
            "lock_switch_count": None,
            "lock_target_switch_count": None,
            "lock_max_hold_s": None,
            "lock_continuity_pct": None,
            "lock_distinct_count": None,
        }
    lk = [f.get("lock") for f in frames]
    n = len(lk)

    switches = 0
    acquired = lk[0] is not None if n else False
    for i in range(1, n):
        prev, cur = lk[i - 1], lk[i]
        if cur == prev:
            if cur is not None:
                acquired = True
            continue
        if prev is None and cur is not None and not acquired:
            acquired = True  # 首次上锁，不计切换
        else:
            switches += 1
            if cur is not None:
                acquired = True

    target_switches = 0
    prev_id = None
    for cur in lk:
        if cur is None:
            continue
        if prev_id is not None and cur != prev_id:
            target_switches += 1
        prev_id = cur

    best_hold = 0.0
    i = 0
    while i < n:
        val = lk[i]
        j = i
        while j + 1 < n and lk[j + 1] == val:
            j += 1
        if val is not None:
            t0 = _frame_time(frames[i])
            t1 = _frame_time(frames[j])
            if t0 is not None and t1 is not None:
                best_hold = max(best_hold, t1 - t0)
        i = j + 1

    duration = _session_duration_s(frames)
    continuity = None
    if duration is not None and duration > 0:
        continuity = 100.0 * best_hold / duration

    return {
        "lock_switch_count": switches,
        "lock_target_switch_count": target_switches,
        "lock_max_hold_s": best_hold,
        "lock_continuity_pct": continuity,
        "lock_distinct_count": len({v for v in lk if v is not None}),
    }


# ---------------------------------------------------------------------------
# 时长 / 帧率
# ---------------------------------------------------------------------------

def _session_duration_s(frames, started_wall=None):
    """会话时长：trace 用 wall_last-started_wall；否则 max(t)；否则 wall 跨度。"""
    tvals = [v for v in (_num(f.get("t")) for f in frames) if v is not None]
    walls = [v for v in (_num(f.get("wall")) for f in frames) if v is not None]
    if started_wall is not None and walls:
        d = max(walls) - float(started_wall)
        if d > 0:
            return d
    if tvals:
        # t 按契约是 wall-started_wall（相对会话开始），最后一行 t 即会话时长估计。
        d = max(tvals)
        if d > 0:
            return d
    if len(walls) >= 2:
        d = max(walls) - min(walls)
        if d > 0:
            return d
    return None


def fps_real_metric(frames, provenance="trace"):
    n = len(frames)
    if n < 2:
        return None
    if provenance == "text_log_1hz":
        counters = [v for v in (_num(f.get("frames_total")) for f in frames) if v is not None]
        tvals = [v for v in (_num(f.get("t")) for f in frames) if v is not None]
        if len(counters) >= 2 and len(tvals) >= 2 and (max(tvals) - min(tvals)) > 0:
            return (counters[-1] - counters[0]) / (max(tvals) - min(tvals))
    w0 = _num(frames[0].get("wall"))
    w1 = _num(frames[-1].get("wall"))
    if w0 is not None and w1 is not None and (w1 - w0) > 0:
        return (n - 1) / (w1 - w0)
    return None


# ---------------------------------------------------------------------------
# 主计算入口
# ---------------------------------------------------------------------------

def compute_metrics(frames, *, mode="static", plate="auto", provenance="trace",
                    trace_meta=None, session_meta=None, started_wall=None,
                    logged_hit_pct=None):
    """计算契约 §6 的全部指标，返回 dict（含 extras；缺值 None）。

    frames: 已解析帧列表（trace 或文本回退，见 parse_* 函数）。
    logged_hit_pct: 1 Hz 文本日志最后一行累计 hit%；文本回退时与 hit_pct_frame 相同。
    """
    frames = list(frames or [])
    n = len(frames)
    trace_meta = trace_meta or {}
    session_meta = session_meta or {}
    if started_wall is None:
        started_wall = _num(trace_meta.get("started_wall"))

    plate_info = resolve_plate(plate, session_meta, trace_meta)
    res = {"n_frames": n, "provenance": provenance, "mode": mode}
    res["plate"] = plate_info["plate"]
    res["plate_w_mm"] = plate_info["plate_w_mm"]
    res["plate_h_mm"] = plate_info["plate_h_mm"]
    res["plate_source"] = plate_info["plate_source"]

    duration = _session_duration_s(frames, started_wall=started_wall)
    res["duration_s"] = duration

    # --- 检出率 ---
    # 文本回退没有 pose_ok：契约要求用日志末行累计 hit=NN%（该累计值本身是逐帧计数）。
    pose_vals = [f.get("pose_ok") for f in frames if isinstance(f.get("pose_ok"), bool)]
    if provenance == "text_log_1hz" and logged_hit_pct is not None:
        res["hit_pct_frame"] = float(logged_hit_pct)
    elif pose_vals and n:
        res["hit_pct_frame"] = 100.0 * sum(1 for v in pose_vals if v) / n
    else:
        res["hit_pct_frame"] = None
    if logged_hit_pct is not None:
        res["hit_pct_logged"] = float(logged_hit_pct)
    else:
        res["hit_pct_logged"] = None

    det_vals = [f.get("dets") for f in frames if isinstance(f.get("dets"), int)]
    if det_vals and n:
        res["hit_pct_det"] = 100.0 * sum(1 for v in det_vals if v > 0) / n
    else:
        res["hit_pct_det"] = None

    # --- 无检测最大间隔 ---
    loop_vals = _vals(frames, "loop_ms")
    med_loop = statistics.median(loop_vals) if loop_vals else None
    res["median_loop_ms"] = med_loop
    has_pose = any(isinstance(f.get("pose_ok"), bool) for f in frames)
    det_zero_frames = sum(1 for f in frames if f.get("dets") == 0)
    res["n_det_zero_frames"] = det_zero_frames if det_vals else None
    if not has_pose or n == 0:
        res["no_det_gap_max_s"] = None
        res["n_det_zero_runs"] = None
    else:
        add = (med_loop / 1000.0) if med_loop is not None else 0.0
        runs = []
        det_runs = 0
        i = 0
        while i < n:
            if frames[i].get("pose_ok") is False:
                j = i
                while j + 1 < n and frames[j + 1].get("pose_ok") is False:
                    j += 1
                t0 = _frame_time(frames[i])
                t1 = _frame_time(frames[j])
                if t0 is not None and t1 is not None:
                    runs.append((t1 - t0) + add)
                i = j + 1
            else:
                i += 1
        if frames and frames[0].get("dets") == 0:
            det_runs += 1
        for i in range(1, n):
            if frames[i].get("dets") == 0 and frames[i - 1].get("dets") != 0:
                det_runs += 1
        res["no_det_gap_max_s"] = max(runs) if runs else 0.0
        res["n_det_zero_runs"] = det_runs if det_vals else None

    # --- 锁定 ---
    res.update(lock_metrics(frames))

    # --- 跟随误差 ---
    dy = _vals(frames, "dyaw")
    dp = _vals(frames, "dpitch")
    res["dyaw_rms_deg"] = rms(dy)
    res["dyaw_max_deg"] = max_abs(dy)
    res["dpitch_rms_deg"] = rms(dp)
    res["dpitch_max_deg"] = max_abs(dp)
    pairs = []
    for f in frames:
        a = _num(f.get("dyaw"))
        b = _num(f.get("dpitch"))
        if a is not None and b is not None:
            pairs.append((a, b))
    res["aim_rms_deg"] = (math.sqrt(sum(a * a + b * b for a, b in pairs) / len(pairs))
                          if pairs else None)
    if res["dyaw_max_deg"] is not None and res["dpitch_max_deg"] is not None:
        res["aim_max_deg"] = max(res["dyaw_max_deg"], res["dpitch_max_deg"])
    else:
        res["aim_max_deg"] = None

    # --- settle / overshoot ---
    settle_stats, overshoot_stats, events, _ = settle_and_overshoot(frames)
    res.update(settle_stats)
    res.update(overshoot_stats)
    res["n_target_events"] = len(events)

    # --- 帧率 / 延迟 ---
    res["fps_real"] = fps_real_metric(frames, provenance=provenance)
    lat = _vals(frames, "lat_ms")
    res["lat_ms_mean"] = mean(lat)
    res["lat_ms_p95"] = percentile(lat, 95.0)
    res["n_lat_samples"] = len(lat)

    # --- 虚拟落点【推断】 ---
    ballistics = (session_meta.get("ballistics") or trace_meta.get("ballistics") or {}) \
        if isinstance(session_meta.get("ballistics") or trace_meta.get("ballistics") or {}, dict) else {}
    bias_yaw = _num(ballistics.get("bias_yaw_deg"))
    bias_pitch = _num(ballistics.get("bias_pitch_deg"))
    bias_yaw = 0.0 if bias_yaw is None else bias_yaw
    bias_pitch = 0.0 if bias_pitch is None else bias_pitch
    res["impact_bias_yaw_deg"] = bias_yaw
    res["impact_bias_pitch_deg"] = bias_pitch
    pts = impact_points(frames, bias_yaw, bias_pitch)
    res.update(summarize_impacts(pts, plate_info["plate_w_mm"], plate_info["plate_h_mm"]))

    # --- 其他诊断 ---
    dists = _vals(frames, "distance_m")
    res["median_distance_m"] = statistics.median(dists) if dists else None
    exps = _vals(frames, "exp_us")
    res["exposure_us_median"] = statistics.median(exps) if exps else None
    res["n_pose_ok_frames"] = sum(1 for v in pose_vals if v)
    res["warnings"] = list(plate_info["warnings"])
    return res


# ---------------------------------------------------------------------------
# 门禁
# ---------------------------------------------------------------------------

def _cmp(actual, op, threshold):
    if actual is None:
        return False
    if op == ">=":
        return actual >= threshold
    if op == "<=":
        return actual <= threshold
    raise ValueError(f"unsupported op {op!r}")


def evaluate_gate(metrics, mode="static"):
    """门禁评估：逐项返回 PASS/FAIL + 实际值（契约 §7.1）。"""
    mode = mode if mode in GATE_SPECS else "static"
    spec = GATE_SPECS[mode]
    items = []
    for name, op, thr, unit in spec["items"]:
        actual = metrics.get(name)
        ok = _cmp(actual, op, float(thr))
        items.append({
            "metric": name,
            "op": op,
            "threshold": float(thr),
            "actual": actual,
            "unit": unit,
            "status": "PASS" if ok else "FAIL",
        })
    return {
        "mode": mode,
        "gate": spec["gate"],
        "label": spec["label"],
        "status": "PASS" if all(i["status"] == "PASS" for i in items) else "FAIL",
        "items": items,
    }


# ---------------------------------------------------------------------------
# 文档 / 人读报告 / CSV 行
# ---------------------------------------------------------------------------

def _extract_meta(session_meta, trace_meta):
    session_meta = session_meta or {}
    trace_meta = trace_meta or {}
    target = session_meta.get("target") or {}
    camera = session_meta.get("camera") or {}
    software = session_meta.get("software") or {}
    out = {
        "session_id": session_meta.get("session_id") or trace_meta.get("session_id"),
        "date": session_meta.get("date") or trace_meta.get("started_iso"),
        "operator": session_meta.get("operator"),
        "safety_officer": session_meta.get("safety_officer"),
        "target": target,
        "camera": camera,
        "software": software,
        "trace": {
            "trace_v": trace_meta.get("trace_v"),
            "started_wall": trace_meta.get("started_wall"),
            "started_iso": trace_meta.get("started_iso"),
            "argv": trace_meta.get("argv"),
            "config": trace_meta.get("config"),
            "config_sha256": trace_meta.get("config_sha256"),
            "source": trace_meta.get("source"),
            "profile": trace_meta.get("profile"),
            "camera": trace_meta.get("camera"),
            "intrinsics": trace_meta.get("intrinsics"),
            "armor": trace_meta.get("armor"),
            "ballistics": trace_meta.get("ballistics"),
            "git_rev": trace_meta.get("git_rev"),
            "record_fps_mode": trace_meta.get("record_fps_mode"),
            "record_fps_used": trace_meta.get("record_fps_used"),
        },
    }
    if out["session_id"] is None:
        out["session_id"] = trace_meta.get("session_id")
    return out


def _pending_checks(doc):
    out = []
    meta = doc.get("meta") or {}
    sm = meta.get("software") or {}
    if not meta.get("operator"):
        out.append("meta.operator 未填（交接要求）")
    if not meta.get("safety_officer"):
        out.append("meta.safety_officer 未填（交接要求）")
    fw = sm.get("firmware_hex")
    if not fw or str(fw).strip().lower() in ("", "unknown", "待核"):
        out.append("meta.software.firmware_hex 未填或 unknown【待核】")
    if not meta.get("target"):
        out.append("meta.target 缺失：靶型/距离/角度/运动待补【待核】")
    metrics = doc.get("metrics") or {}
    n_events = metrics.get("n_target_events") or 0
    if n_events == 0:
        out.append("未识别到目标出现事件（检查 trace pose_ok / 文本 dets 序列；静态已锁定的会话此处预期为空）")
    elif (metrics.get("settle_n_events") or 0) == 0:
        out.append(f"有 {n_events} 个目标出现事件但均未在数据末尾前满足收敛判据"
                   "（|dyaw|/|dpitch|≤0.5° 且持续 ≥0.3 s）")
    if (metrics.get("n_impact_frames") or 0) == 0:
        out.append("无有效 dyaw/dpitch/distance 样本，虚拟落点不可算")
    if (metrics.get("hit_pct_logged") is not None and metrics.get("hit_pct_frame") is not None
            and doc.get("provenance") == "trace"
            and abs(metrics["hit_pct_logged"] - metrics["hit_pct_frame"]) > 5.0):
        out.append(f"trace 与文本日志 hit 交叉校验偏差 >5%（{metrics['hit_pct_frame']:.1f}% vs "
                   f"{metrics['hit_pct_logged']:.1f}%），检查两者是否同一次会话")
    # 技术 WARN 也进“待核”，按键去重，避免与上面的条目重复。
    for w in doc.get("warnings") or []:
        if w not in out:
            out.append(w)
    return out


def build_assumptions(provenance="trace", plate_info=None, metrics=None):
    """返回假设列表（中文，写进 metrics.json 的 assumptions）。"""
    a = []
    a.append("口径优先级：有 logs/live_follow.trace.jsonl 用 trace（逐帧，provenance=trace）；"
             "否则退回 1 Hz 文本日志（provenance=text_log_1hz，粗粒度）。")
    if provenance == "text_log_1hz":
        a.append("1 Hz 文本回退：hit_pct_frame 取日志最后一行累计 hit=NN%（该累计值由程序按帧计数，"
                 "是逐帧精确的）；no_det_gap_max_s 用相邻 dets=0 行 t 差（未加 median(loop_ms)，"
                 "低估，最多少算约一行时长）；settle/overshoot 时间分辨率仅 1 Hz（偏粗）。")
    a.append("缺值一律输出 null（JSON null），不用 0 冒充；RMS/均值只在非空样本上计算，分母为有效样本数。")
    a.append("百分位（lat_ms_p95、CEP50/CEP90）为自实现线性插值：排序后 pos=(n-1)*q/100，"
             "在相邻秩间线性插值（与 numpy 默认 linear 等价，不依赖 numpy 版本）。")
    a.append("settle/overshoot 事件：pose_ok 由 false→true 且此前无目标 ≥0.5 s 记一次目标出现；"
             "settle 取该帧到首次 |dyaw|≤0.5° ∧ |dpitch|≤0.5° 且此后连续 ≥0.3 s 成立的时间；"
             "settle_s 报中位数，另报 min/max/n_events。")
    a.append("overshoot 符号约定：sign0 = 进入 ±0.5° 前可用 dyaw 的均值符号（均值为 0 时取进入前"
             "最后一个非零 dyaw 的符号）；B = max(0, 进入后 2 s 内 max(-sign0*dyaw))；"
             "overshoot = max(0, B-0.5°)；报 median/max/n_events。")
    a.append("锁定口径：lock_switch_count 计相邻帧 lock 值变化次数，首次 None→T# 上锁不计"
             "（T#→None 丢失、None→T# 重捕、T#→其他 T# 均计）；lock_target_switch_count 只计 T#→其他 T#。"
             "lock_continuity_pct = 同一非空 lock 值最长连续时长 / duration_s。")
    a.append("【推断】虚拟落点（不是实弹命中率）：x = 1000·d·tan(dyaw + bias_yaw)，"
             "y = 1000·d·tan(dpitch + bias_pitch)，d=distance_m（m），输出 mm；"
             "忽略弹道下坠补偿、飞行期目标运动、标定/时间同步误差；仅用于两周内无实弹时比较集中率，"
             "与实弹命中率的偏差须随报告一起交接，不得冒充实弹数据。")
    a.append("impact_x_mm / impact_y_mm 为逐帧虚拟落点 x/y 的算术平均（signed 系统偏差）；"
             "impact_2d_std_mm 为 (x,y) 的总体标准差 sx/sy（ddof=0，整段会话帧视为总体）。")
    a.append("板面命中：|x| ≤ plate_w/2 且 |y| ≤ plate_h/2 记为命中（闭区间，等号算命中；不额外加浮点容差）。")
    if plate_info:
        pw = plate_info.get("plate_w_mm")
        ph = plate_info.get("plate_h_mm")
        a.append(f"靶面尺寸：{plate_info.get('name')} "
                 f"{_fmt(pw, 3)}×{_fmt(ph, 3)} mm（来源：{plate_info.get('source')}）；"
                 "small 133.797×52.081 为官方 GLB；large 220×110 待核，meta 可覆盖。")
    a.append("aim_rms_deg = sqrt(mean(dyaw²+dpitch²))，只取两轴同时非空的帧；"
             "aim_max_deg = max(dyaw_max_deg, dpitch_max_deg)（任一轴无样本则为 null）。")
    a.append("trace 的 pose_ok 是命中率唯一帧口径；dets 只用于附加的逐帧检出率 hit_pct_det，不参与门禁。")
    return a


def build_metrics_document(*, session_id, metrics, gate, mode, provenance,
                           session_meta=None, trace_meta=None, inputs=None,
                           warnings=None, analyzed_at=None):
    """组装 metrics.json 文档（含 definitions/assumptions/provenance/n_frames/meta）。"""
    warnings = list(warnings or []) + list(metrics.get("warnings") or [])
    plate_info = {
        "name": metrics.get("plate"),
        "plate_w_mm": metrics.get("plate_w_mm"),
        "plate_h_mm": metrics.get("plate_h_mm"),
        "source": metrics.get("plate_source"),
        "nominal_mm": list(PLATE_SIZES_MM.get(metrics.get("plate"), ())),
    }
    doc = {
        "schema": SCHEMA,
        "session_id": session_id,
        "analyzed_at": analyzed_at or datetime.now(CST).isoformat(timespec="seconds"),
        "provenance": provenance,
        "n_frames": metrics.get("n_frames"),
        "duration_s": metrics.get("duration_s"),
        "mode": mode,
        "gate": gate,
        "metrics": metrics,
        "plate": plate_info,
        "definitions": dict(METRIC_DEFINITIONS),
        "assumptions": build_assumptions(provenance, plate_info, metrics),
        "meta": _extract_meta(session_meta, trace_meta),
        "inputs": inputs or {},
        "warnings": warnings,
    }
    doc["pending_checks"] = _pending_checks(doc)
    return doc


def _fmt(v, nd=3):
    """报告/CSV 数值格式化：None→'null'（报告）/''（CSV 用 _fmt_csv）。"""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "null"
    if f == 0:
        return "0"
    s = f"{f:.{nd}f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _fmt_csv(v, nd=3):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return ""
    if f == 0:
        return "0"
    s = f"{f:.{nd}f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _gate_lines(gate):
    lines = []
    for it in gate.get("items", []):
        actual = it.get("actual")
        unit = it.get("unit") or ""
        act = "null" if actual is None else f"{_fmt(actual, 3)} {unit}".strip()
        lines.append(f"[{it['status']}] {it['metric']} {it['op']} {_fmt(it['threshold'], 3)} "
                     f"{unit} → 实际 {act}")
    return lines


def render_report(doc):
    """渲染中文人读报告（logs/analysis.txt）。"""
    met = doc.get("metrics") or {}
    gate = doc.get("gate") or {}
    meta = doc.get("meta") or {}
    plate = doc.get("plate") or {}
    inputs = doc.get("inputs") or {}
    L = []
    add = L.append
    add("=" * 78)
    add("  跟随指标分析报告（autoaim 重装自瞄 · 离线复算）")
    add("=" * 78)
    add(f"session_id  : {doc.get('session_id')}")
    add(f"生成时间    : {doc.get('analyzed_at')}")
    add(f"数据来源    : {doc.get('provenance')}")
    if doc.get("provenance") == "trace":
        add("              trace 逐帧口径（provenance=trace），命中率/间隔/settle 均为逐帧值")
    else:
        add("              ⚠ 1 Hz 文本回退（provenance=text_log_1hz）：粗粒度！")
        add("              hit 取末行累计值；无检测间隔按相邻 dets=0 行 t 差（低估）；")
        add("              settle/overshoot 分辨率仅 1 Hz（偏粗）；建议补录 trace 后复算。")
    add(f"模式/门禁   : {doc.get('mode')} → {gate.get('gate')}（{gate.get('label')}）")
    add(f"帧数/时长   : {doc.get('n_frames')} 帧 / {_fmt(doc.get('duration_s'), 3)} s")
    add(f"门禁结论    : {gate.get('status')}")
    for key, label in (("trace", "trace"), ("detail_log", "detail"), ("meta", "meta")):
        if inputs.get(key):
            add(f"输入 {label:<8}: {inputs.get(key)}")
    add("")

    add("-" * 78)
    add("一、门禁判定（逐项）")
    add("-" * 78)
    for line in _gate_lines(gate):
        add("  " + line)
    add("")

    add("-" * 78)
    add("二、指标（【实测】= 日志实测复算；【推断】= 虚拟落点，不等于实弹命中率）")
    add("-" * 78)
    add("  [检出率 / 锁定连续性]")
    if doc.get("provenance") == "trace":
        hit_note = "pose_ok 帧口径"
    else:
        hit_note = "文本末行累计 hit（逐帧计数）"
    add(f"  【实测】hit_pct_frame      = {_fmt(met.get('hit_pct_frame'), 2)} %"
        f"（{hit_note}，n={_fmt(met.get('n_frames'))}）")
    add(f"  【实测】hit_pct_logged     = {_fmt(met.get('hit_pct_logged'), 2)} %（文本日志末行累计 hit，交叉校验）")
    add(f"  【实测】hit_pct_det        = {_fmt(met.get('hit_pct_det'), 2)} %（dets>0 帧/行占比）")
    add(f"  【实测】no_det_gap_max_s   = {_fmt(met.get('no_det_gap_max_s'), 3)} s"
        f"（dets=0 帧数 {_fmt(met.get('n_det_zero_frames'))}）")
    add(f"  【实测】lock_switch_count  = {_fmt(met.get('lock_switch_count'))} 次"
        f"（其中 T#→其他 T# 的目标切换 {_fmt(met.get('lock_target_switch_count'))} 次）")
    add(f"  【实测】lock_max_hold_s    = {_fmt(met.get('lock_max_hold_s'), 3)} s")
    add(f"  【实测】lock_continuity_pct= {_fmt(met.get('lock_continuity_pct'), 2)} %")
    add("")
    add("  [跟随误差 / 延迟 / 帧率]")
    add(f"  【实测】dyaw_rms_deg       = {_fmt(met.get('dyaw_rms_deg'), 3)} °（max {_fmt(met.get('dyaw_max_deg'), 3)} °）")
    add(f"  【实测】dpitch_rms_deg     = {_fmt(met.get('dpitch_rms_deg'), 3)} °（max {_fmt(met.get('dpitch_max_deg'), 3)} °）")
    add(f"  【实测】aim_rms_deg        = {_fmt(met.get('aim_rms_deg'), 3)} °"
        f"（aim_max {_fmt(met.get('aim_max_deg'), 3)} °）")
    add(f"  【实测】lat_ms_mean/p95    = {_fmt(met.get('lat_ms_mean'), 2)} / {_fmt(met.get('lat_ms_p95'), 2)} ms"
        f"（n={_fmt(met.get('n_lat_samples'))}）")
    add(f"  【实测】fps_real           = {_fmt(met.get('fps_real'), 2)} Hz")
    add("")
    add("  [收敛 / 超调]（事件 = 目标出现：pose_ok false→true 且此前无目标 ≥0.5 s）")
    add(f"  【实测】settle_s           = {_fmt(met.get('settle_s'), 3)} s（中位数；"
        f"min {_fmt(met.get('settle_min_s'), 3)} / max {_fmt(met.get('settle_max_s'), 3)}；"
        f"事件 {_fmt(met.get('settle_n_events'))}，未收敛 {_fmt(met.get('settle_n_unsettled'))}）")
    add(f"  【实测】overshoot_deg      = {_fmt(met.get('overshoot_deg'), 3)} °（中位数；"
        f"max {_fmt(met.get('overshoot_max_deg'), 3)}；事件 {_fmt(met.get('overshoot_n_events'))}）")
    add("")
    add("  [虚拟落点]（【推断】公式：x=1000·d·tan(dyaw+bias_yaw)，y=1000·d·tan(dpitch+bias_pitch)；")
    add("   小角近似/忽略弹道下坠与飞行期目标运动；仅用于集中率比较，不是实弹命中率）")
    add(f"  靶面         : {plate.get('name')} {_fmt(plate.get('plate_w_mm'), 3)}×"
        f"{_fmt(plate.get('plate_h_mm'), 3)} mm（{plate.get('source')}）")
    add(f"  bias_yaw/bias_pitch = {_fmt(met.get('impact_bias_yaw_deg'), 3)} / "
        f"{_fmt(met.get('impact_bias_pitch_deg'), 3)} °；有效落点帧 {_fmt(met.get('n_impact_frames'))}")
    add(f"  【推断】impact_x_mm / impact_y_mm = {_fmt(met.get('impact_x_mm'), 3)} / "
        f"{_fmt(met.get('impact_y_mm'), 3)} mm（signed 均值偏差）")
    std2 = met.get("impact_2d_std_mm") or {}
    add(f"  【推断】impact_2d_std_mm  = sx {_fmt(std2.get('sx'), 3)} / sy {_fmt(std2.get('sy'), 3)} mm")
    add(f"  【推断】cep50_mm / cep90_mm = {_fmt(met.get('cep50_mm'), 3)} / {_fmt(met.get('cep90_mm'), 3)} mm"
        f"（r_mean {_fmt(met.get('impact_r_mean_mm'), 3)} mm）")
    add(f"  【推断】plate_hit_pct     = {_fmt(met.get('plate_hit_pct'), 2)} %（|x|≤w/2 ∧ |y|≤h/2，闭区间）")
    add("")

    add("-" * 78)
    add("三、假设与限制")
    add("-" * 78)
    for i, a in enumerate(doc.get("assumptions") or [], 1):
        add(f"  {i}. {a}")
    add("")

    add("-" * 78)
    add("四、待核")
    add("-" * 78)
    pending = doc.get("pending_checks") or []
    if pending:
        for i, p in enumerate(pending, 1):
            add(f"  {i}. {p}")
    else:
        add("  （无）")
    add("")

    add("-" * 78)
    add("五、定义（与 metrics.json definitions 一致）")
    add("-" * 78)
    for k, v in (doc.get("definitions") or {}).items():
        add(f"  - {k}: {v}")
    add("")
    add("=" * 78)
    add("说明：本报告由 tools/analyze_session.py 生成；指标口径见 docs/plan/SESSION_PIPELINE_CONTRACT.md §6。")
    return "\n".join(L) + "\n"


def build_csv_row(doc):
    """按 metrics_template.csv 的列生成一行（dict，键序 = CSV_COLUMNS）。"""
    met = doc.get("metrics") or {}
    meta = doc.get("meta") or {}
    target = meta.get("target") or {}
    camera = meta.get("camera") or {}
    gate = doc.get("gate") or {}
    name = target.get("type") or met.get("plate")
    distance = target.get("distance_m")
    if distance is None:
        distance = met.get("median_distance_m")
    angle = target.get("yaw_deg")
    motion = target.get("motion") or doc.get("mode")
    exposure = camera.get("exposure_us")
    if exposure is None:
        exposure = met.get("exposure_us_median")
    fps_actual = camera.get("fps_actual")
    if fps_actual is None:
        fps_actual = met.get("fps_real")
    notes = (f"gate={gate.get('status')}; provenance={doc.get('provenance')}; "
             f"mode={doc.get('mode')}; plate={met.get('plate')}")
    row = {
        "session_id": doc.get("session_id") or "",
        "target": name if name is not None else "",
        "distance_m": _fmt_csv(distance, 2),
        "angle_deg": _fmt_csv(angle, 2),
        "motion": motion if motion is not None else "",
        "exposure_us": _fmt_csv(exposure, 0),
        "fps_actual": _fmt_csv(fps_actual, 2),
        "hit_pct": _fmt_csv(met.get("hit_pct_frame"), 2),
        "no_det_gap_s": _fmt_csv(met.get("no_det_gap_max_s"), 3),
        "lock_switch_count": _fmt_csv(met.get("lock_switch_count"), 0),
        "dyaw_rms_deg": _fmt_csv(met.get("dyaw_rms_deg"), 3),
        "dyaw_max_deg": _fmt_csv(met.get("dyaw_max_deg"), 3),
        "dpitch_rms_deg": _fmt_csv(met.get("dpitch_rms_deg"), 3),
        "dpitch_max_deg": _fmt_csv(met.get("dpitch_max_deg"), 3),
        "settle_s": _fmt_csv(met.get("settle_s"), 3),
        "overshoot_deg": _fmt_csv(met.get("overshoot_deg"), 3),
        "impact_cep50_mm": _fmt_csv(met.get("cep50_mm"), 2),
        "impact_cep90_mm": _fmt_csv(met.get("cep90_mm"), 2),
        "plate_hit_pct": _fmt_csv(met.get("plate_hit_pct"), 2),
        "notes": notes,
    }
    return {k: row[k] for k in CSV_COLUMNS}