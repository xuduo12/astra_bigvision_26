#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2026-12-22 Bruce 真机 trace → 仿真标定摘要（纯离线分析，不连相机/串口）。

输入：live_simfire trace_v2 JSONL（默认今天的 5 个会话；缺失自动跳过）。
输出：out/real_calib_20261222.json + out/real_calib_20261222.md

提取并对照仿真口径：
  - 曝光/增益/请求帧率 vs 实测帧率、loop_ms、画面 mean；
  - 视觉延迟分解：lat_ms（帧交付→PnP 完成）、age_ms（曝光中点→完成）、
    capture_offset=stamp−t_cap（≈ exp/2 + 读出）；对照 league_sim 的 t_proc = t_exp+exp+latency；
  - 在视场/跟踪检测率 proxy（dets>0 / (dets>0 or hold)）与 DetectionModel 预测对照；
  - PnP 原始角噪声（锁定段 yaw_raw/pitch_raw 的 std 与帧间差 p95）；
  - 幽灵帧/指令失配证据：|state−tx| 持续偏大且 state 冻结、at_target 判据失真。
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as S
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

TRACES = [
    "/tmp/followdoc2/bruce_follow_20261222_194215_trace.jsonl",
    "/tmp/followdoc3/bruce_follow_20261222_203746_trace.jsonl",
    "/tmp/follow2124/trace.jsonl",
    "/tmp/follow2159/bruce_follow_20261222_215901_trace.jsonl",
    "/tmp/follow2200/bruce_follow_20261222_220047_trace.jsonl",
]


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1)))]


def _std(xs):
    return S.pstdev(xs) if len(xs) > 1 else 0.0


def _wrap(d):
    d = (d + 180.0) % 360.0 - 180.0
    return d


def _load(path):
    meta, frames = None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("type") == "meta":
                meta = r
            elif r.get("type") == "frame":
                frames.append(r)
    return meta or {}, frames


def analyze(path):
    meta, fr = _load(path)
    if not fr:
        return None
    n = len(fr)
    cam = meta.get("camera") or {}
    dets = [int(r.get("dets") or 0) for r in fr]
    in_view_proxy = [r for r in fr if (r.get("dets") or 0) > 0 or r.get("hold")]
    det_frames = sum(1 for d in dets if d > 0)
    pdet_proxy = det_frames / max(1, len(in_view_proxy))
    mean = [r["mean"] for r in fr if r.get("mean") is not None]
    exp = [r["exp_us"] for r in fr if r.get("exp_us") is not None]
    lat = [r["lat_ms"] for r in fr if r.get("lat_ms") is not None]
    age = [r["age_ms"] for r in fr if r.get("age_ms") is not None]
    fps = [r["fps"] for r in fr if r.get("fps") is not None]
    loop = [r["loop_ms"] for r in fr if r.get("loop_ms") is not None]
    cap_off = [1000.0 * (r["stamp"] - r["t_cap"]) for r in fr
               if r.get("stamp") and r.get("t_cap")]
    lead = [r["lead_y_ms"] for r in fr if r.get("lead_y_ms") is not None]

    # 锁定/静止段 PnP 原始角噪声（只取 dets==1 & pose_ok & ROI 跟踪 & 距离 2.5–5 m）
    seg = [r for r in fr if (r.get("dets") or 0) == 1 and r.get("pose_ok")
           and r.get("mode") == "roi" and r.get("distance_m") is not None
           and 2.5 <= float(r["distance_m"]) <= 5.0]
    yr = [r["yaw_raw"] for r in seg if r.get("yaw_raw") is not None]
    pr = [r["pitch_raw"] for r in seg if r.get("pitch_raw") is not None]
    dists = [r["distance_m"] for r in seg if r.get("distance_m") is not None]

    def _jump_p95(v):
        if len(v) < 3:
            return None
        d = sorted(abs(v[i + 1] - v[i]) for i in range(len(v) - 1))
        return d[int(0.95 * (len(d) - 1))]

    # 幽灵帧/指令-反馈失配：state 与 tx 差 >2° (yaw) 或 >1.5° (pitch) 的连续段
    def _mismatch():
        bad = []
        for r in fr:
            ty, tp = r.get("tx_yaw"), r.get("tx_pitch")
            sy, sp = r.get("state_yaw"), r.get("state_pitch")
            if None in (ty, tp, sy, sp):
                bad.append(False)
                continue
            bad.append(abs(_wrap(float(sy) - float(ty))) > 2.0 or abs(float(sp) - float(tp)) > 1.5)
        runs, cur = [], 0
        for b in bad + [False]:
            if b:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        return {"frames": sum(1 for b in bad if b), "frac": round(sum(1 for b in bad if b) / n, 3),
                "longest_run_frames": max(runs) if runs else 0,
                "runs_ge_05s": sum(1 for x in runs if x >= 25)}

    mm = _mismatch()

    # 与 DetectionModel 对照（静态小装甲 3.8m，零模糊）
    model_p = None
    try:
        from autoaim.detection_model import DetectionModel, FrameGeom
        if mean:
            m0 = float(S.median(mean))
            exp0 = float(S.median(exp) or 15000.0) / 1e6
            fx = float((meta.get("intrinsics") or {}).get("fx", 1301.3619))
            w_m = float((meta.get("armor") or {}).get("width_m", 0.133797))
            h_m = float((meta.get("armor") or {}).get("height_m", 0.052081))
            d = 3.81
            g = FrameGeom(corners_px=None, distance_m=d, plate_w_px=fx * w_m / d,
                          plate_h_px=fx * h_m / d, v_perp_mps=0.0, omega_radps=0.0,
                          mean=m0, exposure_s=exp0, fx=fx)
            model_p = round(float(DetectionModel().predict(g).p_det), 3)
    except Exception:
        pass

    return {
        "session": meta.get("session_id") or os.path.basename(os.path.dirname(path)),
        "trace": path,
        "frames": n,
        "duration_s": round(float(fr[-1].get("t") or 0), 2),
        "exposure_us_median": S.median(exp) if exp else None,
        "gain": cam.get("gain"),
        "fps_requested": cam.get("fps_requested"),
        "fps_measured_p50": round(S.median(fps), 2) if fps else None,
        "loop_ms_p50": round(S.median(loop), 2) if loop else None,
        "loop_ms_p95": round(_pct(loop, 0.95), 2) if loop else None,
        "mean_p50": round(S.median(mean), 2) if mean else None,
        "mean_p5": round(_pct(mean, 0.05), 2) if mean else None,
        "mean_p95": round(_pct(mean, 0.95), 2) if mean else None,
        "det_frames_frac": round(det_frames / n, 4),
        "in_view_proxy_frac": round(len(in_view_proxy) / n, 4),
        "pdet_inview_proxy": round(pdet_proxy, 3),
        "pdet_model_static": model_p,
        "pose_ok_frac": round(sum(1 for r in fr if r.get("pose_ok")) / n, 4),
        "lat_ms_p50": round(S.median(lat), 2) if lat else None,
        "lat_ms_p95": round(_pct(lat, 0.95), 2) if lat else None,
        "age_ms_p50": round(S.median(age), 2) if age else None,
        "age_ms_p95": round(_pct(age, 0.95), 2) if age else None,
        "capture_offset_ms_p50": round(S.median(cap_off), 2) if cap_off else None,
        "readout_est_ms": round(S.median(cap_off) - (S.median(exp) or 0) / 2000.0, 2)
        if cap_off and exp else None,
        "lead_ms_p50": round(S.median(lead), 2) if lead else None,
        "locked_seg_frames": len(seg),
        "raw_yaw_std_deg": round(_std(yr), 3) if yr else None,
        "raw_pitch_std_deg": round(_std(pr), 3) if pr else None,
        "raw_yaw_jump_p95_deg": round(_jump_p95(yr), 3) if yr else None,
        "raw_pitch_jump_p95_deg": round(_jump_p95(pr), 3) if pr else None,
        "dist_p50_m": round(S.median(dists), 3) if dists else None,
        "dist_std_m": round(_std(dists), 3) if dists else None,
        "ghost_mismatch": mm,
    }


def main():
    rows = []
    for p in TRACES:
        if os.path.exists(p):
            r = analyze(p)
            if r:
                rows.append(r)
    if not rows:
        print("no traces found")
        return 1
    out = {"date": "2026-12-22", "platform": "Bruce (RTX 4060 Laptop, ONNX CUDA)",
           "note": "real trace metrics; detection pdet_model_static is simulation model value",
           "sessions": rows}
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    jp = os.path.join(ROOT, "out", "real_calib_20261222.json")
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    lines = ["# 2026-12-22 真机 trace 标定摘要（实测）", "",
             "> 真机字段 = 实测（Bruce，Daheng 640×640 ROI，15 ms @60 fps，gain 16，ONNX CUDA）；",
             "> `pdet_model_static` 为仿真检测模型在该 mean 下的预测值（对照用）。", "",
             "| 会话 | 帧/时长 | mean p50 | fps p50 | lat p50 | age p50 | 读出估 ms | 检出帧% | 在视场检出 proxy | 模型 p_det | PnP pose% | yaw_raw std | pitch_raw std | 幽灵失配% |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['session']} | {r['frames']}/{r['duration_s']}s | {r['mean_p50']} | "
            f"{r['fps_measured_p50']} | {r['lat_ms_p50']} | {r['age_ms_p50']} | "
            f"{r['readout_est_ms']} | {100*r['det_frames_frac']:.1f}% | {r['pdet_inview_proxy']} | "
            f"{r['pdet_model_static']} | {100*r['pose_ok_frac']:.1f}% | "
            f"{r['raw_yaw_std_deg']} | {r['raw_pitch_std_deg']} | "
            f"{100*r['ghost_mismatch']['frac']:.1f}% |")
    lines += ["", "## 标定结论（写入仿真参数）", "",
              "- 相机 profile：`exposure_ms=15`、`fps=60`、`latency_ms=11.5`、`mean_per_ms=1.5`、`frame_readout_s=0.001` "
              "（t_proc=t_exp+15ms+11.5ms ≈ 实测 stamp→PnP 完成 26–27 ms；age=lat+7.9≈19 ms）。", ""]
    mp = os.path.join(ROOT, "out", "real_calib_20261222.md")
    with open(mp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n输出: {jp} / {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
