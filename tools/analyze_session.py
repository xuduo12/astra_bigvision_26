#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复算一次录制 session 的跟随/命中率指标（SESSION_PIPELINE_CONTRACT v1 §7.1）。

用法::

    python3 tools/analyze_session.py --session <AA_ROOT>/data/2026-12-22/<sid> \
        [--mode static|dynamic|balanced] [--plate small|large|auto]
    python3 tools/analyze_session.py --all --root <AA_ROOT>/data

口径：
- 优先读 ``<session>/logs/live_follow.trace.jsonl``（逐帧，provenance=trace）；
- 否则退回 ``<session>/logs/live_follow_detail.log``（1 Hz 文本，provenance=text_log_1hz，
  粗粒度：hit 取末行累计、gap 用 dets=0 行 t 差（低估）、settle/overshoot 仅 1 Hz 分辨率）。

产出（写入 session 目录）：
- ``logs/analysis.txt``  中文人读报告（门禁逐项 PASS/FAIL + 假设 + 待核）
- ``metrics.json``       机读（含 metrics/definitions/assumptions/provenance/n_frames/meta）
- ``metrics.csv``        单行，列与 docs/plan/templates/metrics_template.csv 完全一致

``--all``：扫描 ``<root>/**/meta.json`` 逐个复算，坏会话 WARN 跳过，写 ``<root>/metrics_all.csv``
并打印汇总表。

退出码：0 正常（门禁 FAIL 也算 0）；2 缺文件（session/日志）；3 无有效帧；
1 内部异常（契约外，仅用于不静默吞错）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # AA_ROOT
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autoaim import metrics as M  # noqa: E402

TRACE_NAME = os.path.join("logs", "live_follow.trace.jsonl")
DETAIL_NAME = os.path.join("logs", "live_follow_detail.log")
META_NAME = "meta.json"

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_MISSING = 2
EXIT_NO_FRAMES = 3

MODES = ("static", "dynamic", "balanced")


def _read_text(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def _load_json(path):
    """读 JSON；不存在/解析失败返回 (None, error_str)。"""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return json.load(fh), None
    except FileNotFoundError:
        return None, "文件不存在"
    except (ValueError, OSError) as e:
        return None, f"{type(e).__name__}: {e}"


def _resolve_mode(cli_mode, session_meta, trace_meta):
    """模式优先级：--mode > trace.meta.profile > meta.profile > meta.target.motion > static。"""
    if cli_mode:
        return cli_mode, "--mode"
    for src, holder in (("trace.meta.profile", trace_meta), ("meta.profile", session_meta)):
        p = (holder or {}).get("profile")
        if isinstance(p, str) and p.strip().lower() in MODES:
            return p.strip().lower(), src
    motion = ((session_meta or {}).get("target") or {}).get("motion")
    if isinstance(motion, str) and motion.strip():
        m = motion.strip().lower()
        return ("static", "meta.target.motion") if m == "static" else ("dynamic", "meta.target.motion")
    return "static", "默认（未提供 --mode 且 meta 无 profile/motion）"


def _collect(session_dir, mode_override, plate_mode):
    """解析一个 session 目录并计算指标；返回 (doc, warnings, trace_meta, provenance)。

    缺文件抛 FileNotFoundError（调用方转退出码 2）；无有效帧抛 ValueError（退出码 3）。
    """
    session_dir = os.path.abspath(session_dir)
    if not os.path.isdir(session_dir):
        raise FileNotFoundError(f"session 目录不存在: {session_dir}")

    trace_path = os.path.join(session_dir, TRACE_NAME)
    detail_path = os.path.join(session_dir, DETAIL_NAME)
    meta_path = os.path.join(session_dir, META_NAME)
    has_trace = os.path.isfile(trace_path)
    has_detail = os.path.isfile(detail_path)
    if not has_trace and not has_detail:
        raise FileNotFoundError(
            f"缺少日志：{TRACE_NAME} 与 {DETAIL_NAME} 都不存在（session={session_dir}）")

    session_meta, meta_err = _load_json(meta_path) if os.path.isfile(meta_path) else (None, "文件不存在")
    session_meta = session_meta if isinstance(session_meta, dict) else None
    warnings = []
    if session_meta is None:
        warnings.append(f"meta.json 不可读/缺失（{meta_err}）：靶型/距离/操作者等字段待补【待核】")

    trace_meta = None
    frames = []
    provenance = None
    skipped = 0
    trace_err = None
    if has_trace:
        text = _read_text(trace_path)
        try:
            parsed = M.parse_trace_text(text)
            trace_meta = parsed["meta"]
            frames = parsed["frames"]
            skipped = parsed["skipped"]
            if frames:
                provenance = "trace"
            else:
                trace_err = "trace 无 type=frame 行"
        except M.TraceFormatError as e:
            trace_err = str(e)
        if trace_err:
            warnings.append(f"trace 不可用（{trace_err}），尝试 1 Hz 文本回退")
        elif skipped:
            warnings.append(f"trace 有 {skipped} 行无法解析（已跳过），请检查录制端写入")

    logged_hit = None
    detail_info = None
    if provenance is None:
        if not has_detail:
            raise ValueError(f"无有效帧（trace 不可用且缺少 {DETAIL_NAME}）")
        detail_info = M.parse_detail_log_text(_read_text(detail_path))
        frames = detail_info["frames"]
        if not frames:
            raise ValueError(f"无有效帧：{DETAIL_NAME} 中没有 t= 行")
        provenance = "text_log_1hz"
        logged_hit = detail_info["last_hit_pct"]
        warnings.append("1 Hz 文本回退（provenance=text_log_1hz）：粗粒度，建议补录 trace 后复算")
    else:
        # trace 优先时，若文本日志也在，用末行累计 hit 做交叉校验（契约 §6 hit_pct_logged）。
        if has_detail:
            try:
                detail_info = M.parse_detail_log_text(_read_text(detail_path))
                logged_hit = detail_info["last_hit_pct"]
            except OSError as e:  # pragma: no cover - 权限类异常
                warnings.append(f"读取 detail 日志交叉校验失败: {e}")

    mode, mode_src = _resolve_mode(mode_override, session_meta, trace_meta)
    if mode_src == "默认（未提供 --mode 且 meta 无 profile/motion）":
        warnings.append("未指定 --mode 且 meta 无 profile/target.motion，按 static 门禁评估【待核】")

    started_wall = None
    if trace_meta:
        started_wall = M._num(trace_meta.get("started_wall"))
    metrics = M.compute_metrics(
        frames, mode=mode, plate=plate_mode, provenance=provenance,
        trace_meta=trace_meta, session_meta=session_meta, started_wall=started_wall,
        logged_hit_pct=logged_hit)
    gate = M.evaluate_gate(metrics, mode)

    session_id = None
    if session_meta:
        session_id = session_meta.get("session_id")
    if not session_id and trace_meta:
        session_id = trace_meta.get("session_id")
    if not session_id:
        session_id = os.path.basename(os.path.normpath(session_dir))
        warnings.append(f"meta/trace 均无 session_id，用目录名 {session_id!r}")

    inputs = {
        "session_dir": session_dir,
        "trace": trace_path if has_trace else None,
        "detail_log": detail_path if has_detail else None,
        "meta": meta_path if os.path.isfile(meta_path) else None,
        "mode_source": mode_src,
    }
    if detail_info:
        inputs["detail_rows"] = detail_info.get("n_rows")
        inputs["detail_fps_actual"] = detail_info.get("fps_actual")
        if detail_info.get("prefix"):
            inputs["detail_prefix"] = detail_info["prefix"][:10]
    doc = M.build_metrics_document(
        session_id=session_id, metrics=metrics, gate=gate, mode=mode,
        provenance=provenance, session_meta=session_meta, trace_meta=trace_meta,
        inputs=inputs, warnings=warnings)
    return doc


def _write_session_outputs(session_dir, doc):
    session_dir = os.path.abspath(session_dir)
    logs_dir = os.path.join(session_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    paths = {
        "analysis": os.path.join(logs_dir, "analysis.txt"),
        "metrics_json": os.path.join(session_dir, "metrics.json"),
        "metrics_csv": os.path.join(session_dir, "metrics.csv"),
    }
    with open(paths["analysis"], "w", encoding="utf-8") as fh:
        fh.write(M.render_report(doc))
    try:
        with open(paths["metrics_json"], "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
        row = M.build_csv_row(doc)
        with open(paths["metrics_csv"], "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(M.CSV_COLUMNS)
            writer.writerow([row.get(c, "") for c in M.CSV_COLUMNS])
    except (TypeError, ValueError) as e:
        # 序列化失败不能伪装成“无有效帧（退出码 3）”，交给 main 归为内部错误（1）。
        raise RuntimeError(f"metrics 序列化失败（不可序列化/NaN？）: {e}") from e
    return paths


def _write_aggregate_csv(root, docs):
    path = os.path.join(os.path.abspath(root), "metrics_all.csv")
    rows = [M.build_csv_row(d) for d in docs]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(M.CSV_COLUMNS)
        for row in rows:
            writer.writerow([row.get(c, "") for c in M.CSV_COLUMNS])
    return path


def _print_result(doc):
    met = doc.get("metrics") or {}
    gate = doc.get("gate") or {}
    inputs = doc.get("inputs") or {}
    print(f"[session]  {inputs.get('session_dir')}")
    print(f"[source]   provenance={doc.get('provenance')} frames={doc.get('n_frames')} "
          f"duration={M._fmt(doc.get('duration_s'), 3)}s mode={doc.get('mode')}"
          f"（来源 {inputs.get('mode_source')}） plate={met.get('plate')}")
    print(f"[gate]     {doc.get('mode')} → {gate.get('gate')}（{gate.get('label')}）: {gate.get('status')}")
    for line in M._gate_lines(gate):
        print("  " + line)
    for w in doc.get("warnings") or []:
        print(f"[WARN]     {w}")


def _print_summary_table(docs):
    if not docs:
        print("[汇总] 无成功会话")
        return
    header = f"{'session_id':<44} {'mode':<9} {'prov':<13} {'hit%':>7} {'dyaw':>8} {'gap':>7} {'gate':>5}"
    print("")
    print("[汇总] " + header)
    print("[汇总] " + "-" * len(header))
    n_pass = 0
    for d in docs:
        met = d.get("metrics") or {}
        gate = d.get("gate") or {}
        if gate.get("status") == "PASS":
            n_pass += 1
        sid = str(d.get("session_id") or "")[:44]
        prov = str(d.get("provenance") or "")
        print(f"[汇总] {sid:<44} {str(d.get('mode')):<9} {prov:<13} "
              f"{M._fmt(met.get('hit_pct_frame'), 1):>7} {M._fmt(met.get('dyaw_rms_deg'), 3):>8} "
              f"{M._fmt(met.get('no_det_gap_max_s'), 2):>7} {str(gate.get('status')):>5}")
    n_fail = len(docs) - n_pass
    print(f"[汇总] {len(docs)} 个会话：{n_pass} PASS / {n_fail} FAIL（FAIL 也算正常复算，退出码 0）")


def _analyze_and_write(session_dir, mode, plate):
    doc = _collect(session_dir, mode_override=mode, plate_mode=plate)
    paths = _write_session_outputs(session_dir, doc)
    _print_result(doc)
    print(f"[written]  analysis={paths['analysis']} metrics={paths['metrics_json']} "
          f"csv={paths['metrics_csv']}")
    return doc


def _discover_sessions(root):
    root = os.path.abspath(root)
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        if META_NAME in filenames:
            found.append(dirpath)
    found.sort()
    return found


def _run_all(root, mode, plate):
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        print(f"[ERROR] --root 目录不存在: {root}", file=sys.stderr)
        return EXIT_MISSING
    sessions = _discover_sessions(root)
    if not sessions:
        print(f"[WARN] {root} 下没有找到任何 <session>/meta.json，无法复算", file=sys.stderr)
        return EXIT_NO_FRAMES

    docs = []
    for sdir in sessions:
        try:
            docs.append(_analyze_and_write(sdir, mode, plate))
        except FileNotFoundError as e:
            print(f"[WARN] 跳过 {sdir}: {e}", file=sys.stderr)
        except ValueError as e:
            print(f"[WARN] 跳过 {sdir}: {e}", file=sys.stderr)
        except Exception as e:  # 单个坏会话不能拖垮 --all
            print(f"[WARN] 跳过 {sdir}: {type(e).__name__}: {e}", file=sys.stderr)

    if not docs:
        print("[WARN] 所有会话都无法复算", file=sys.stderr)
        return EXIT_NO_FRAMES

    _print_summary_table(docs)
    agg = _write_aggregate_csv(root, docs)
    print(f"[written]  aggregate={agg}")
    return EXIT_OK


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="复算 session 跟随/命中率指标（SESSION_PIPELINE_CONTRACT v1 §7.1）")
    ap.add_argument("--session", help="session 目录（data/<date>/<session_id>）")
    ap.add_argument("--all", action="store_true", help="扫描 --root 下全部 meta.json 逐个复算")
    ap.add_argument("--root", help="--all 的根目录（默认 AA_ROOT/data）")
    ap.add_argument("--mode", choices=list(MODES), help="门禁模式（默认从 trace.profile / meta 推断）")
    ap.add_argument("--plate", choices=["small", "large", "auto"], default="auto",
                    help="靶面尺寸（默认 auto：读 meta.target.type）")
    args = ap.parse_args(argv)

    try:
        if args.all:
            root = args.root or os.path.join(ROOT, "data")
            return _run_all(root, args.mode, args.plate)
        if not args.session:
            ap.print_usage(sys.stderr)
            print("[ERROR] 必须给 --session <dir> 或 --all --root <dir>", file=sys.stderr)
            return EXIT_MISSING
        _analyze_and_write(args.session, args.mode, args.plate)
        return EXIT_OK
    except FileNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return EXIT_MISSING
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return EXIT_NO_FRAMES
    except Exception:  # pragma: no cover - 内部错误不静默
        traceback.print_exc()
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())