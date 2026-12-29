#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真车视觉前端离线基准（写实装甲板 + 曝光模糊）。

对多组「像素速度 × 曝光时长」合成匀速运动写实装甲板序列，对比三种模式：
  baseline : 原检测链路（未处理模糊帧，直接底层检测器）
  refine   : live_deblur 分级 A 档 —— 仅角点 50% 上升沿 + TLS 直线拟合精修
  deblur   : live_deblur 分级 B 档 —— 曝光感知 ROI 去模糊（RL）+ 角点精修

全部离线数值与合成图像，不连接相机/串口/机器人；用于真车迁移前离线标定
``detector.live_deblur`` 的 ``min_blur_px`` / ``max_blur_px`` 门限与预期收益。

用法：
  python3 tools/live_vision_bench.py
  python3 tools/live_vision_bench.py --speeds 120,300,600 --exposures 5,10,20,40 \
      --frames 12 --json /tmp/live_vision_bench.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from autoaim import deblur as DB                                    # noqa: E402
from autoaim import real_vision as RV                               # noqa: E402
from autoaim.types import Detection, Frame                          # noqa: E402

BG = (30, 32, 36)


def _canon(q):
    q = np.asarray(q, np.float64).reshape(4, 2)
    s, d = q[:, 0] + q[:, 1], q[:, 0] - q[:, 1]
    return np.array([q[int(np.argmin(s))], q[int(np.argmax(d))],
                     q[int(np.argmax(s))], q[int(np.argmin(d))]], float)


def _rms(q, truth):
    if q is None or truth is None:
        return None
    return DB.quad_rms_error(_canon(q), _canon(truth))


def _quad_at(cx, cy, w, h):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], float)


def make_sequence(speed=300.0, exp_s=0.02, n=10, fps=60.0, angle_deg=0.0,
                  W=640, H=480, plate_w=128.0, plate_h=50.0, noise=1.5, seed=7):
    """合成匀速运动写实装甲板的曝光模糊序列（曝光中点 = 帧时刻）。"""
    rng = np.random.default_rng(int(seed))
    ang = math.radians(float(angle_deg))
    vx, vy = speed * math.cos(ang), speed * math.sin(ang)
    psf = DB.motion_psf(speed * exp_s, angle_deg)
    t0 = 0.10
    x0, y0 = W * 0.28, H * 0.50
    frames, truths = [], []
    for k in range(int(n)):
        t = t0 + k / float(fps)
        cx, cy = x0 + vx * (t - t0), y0 + vy * (t - t0)
        q = _quad_at(cx, cy, plate_w, plate_h)
        sharp = np.empty((H, W, 3), np.uint8)
        sharp[:] = BG
        DB.render_plate(sharp, q, idx=4)
        img = DB.apply_blur(sharp, psf)
        if noise > 0:
            img = np.clip(img.astype(np.float32) + rng.normal(0.0, noise, img.shape),
                          0, 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)
        frames.append(Frame(img, stamp=100.0 + t, t_capture=t, exposure_s=exp_s))
        truths.append(q)
    return frames, truths


class _Base:
    """底层检测器替身：直接调用图像域亮度检测（写实板/模糊板可检出）。"""

    version_info = {"backend": "quad_bench", "imgsz": 0}

    def __init__(self):
        self.last_infer_ms = 0.0

    def detect(self, frame):
        t0 = time.perf_counter()
        q = DB.detect_plate_quad(frame.image, 14.0)
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        if q is None:
            return []
        x0, y0 = float(q[:, 0].min()), float(q[:, 1].min())
        x1, y1 = float(q[:, 0].max()), float(q[:, 1].max())
        return [Detection((x0, y0, x1 - x0, y1 - y0), 0.9, 0, q.astype(np.float32),
                          frame.stamp, time.perf_counter(), color="red", num="5")]


def _summ(rms_list, metas=None, stats=None, n_frames=0):
    vals = [v for v in rms_list if v is not None]
    det_n = len(vals)
    out = {
        "det_rate": round(det_n / max(n_frames, 1), 3),
        "rms_mean": round(float(np.mean(vals)), 3) if vals else None,
        "rms_p90": round(float(np.percentile(vals, 90)), 3) if vals else None,
    }
    if stats is not None:
        out["applied"] = int(stats.get("applied", 0))
        out["refined"] = int(stats.get("refined", 0))
        out["errors"] = int(stats.get("errors", 0))
        n = max(1, int(stats.get("frames", 0)))
        out["mean_total_ms"] = round(float(stats.get("_sum_total", 0.0)) / n, 2)
        out["mean_deblur_ms"] = round(float(stats.get("_sum_deblur", 0.0)) / n, 2)
    return out


def run_case(speed, exp_ms, n_frames, fps, W, H, plate_w, plate_h, seed, angle,
             rl_iters=6):
    exp_s = float(exp_ms) / 1000.0
    frames, truths = make_sequence(speed=speed, exp_s=exp_s, n=n_frames, fps=fps,
                                   angle_deg=angle, W=W, H=H, plate_w=plate_w,
                                   plate_h=plate_h, seed=seed)
    cfg = dict(enable=True, deblur=True, mode="rl", rl_iters=int(rl_iters), nsr=0.02,
               exposure="uniform", min_blur_px=1.2, max_blur_px=24.0, max_age_s=0.20,
               max_speed_px_s=6000.0, roi_margin=0.65, roi_pad_px=20.0, min_roi_px=40,
               refine_corners=True, refine_min_edge_px=24.0, refine_half_width=6.0,
               refine_max_shift_px=6.0, refine_max_area_ratio=1.25, default_exposure_s=0.0)
    rows = {}
    # baseline
    base = _Base()
    rms_b, t0 = [], time.perf_counter()
    for f, q in zip(frames, truths):
        ds = base.detect(f)
        rms_b.append(_rms(ds[0].corners, q) if ds else None)
    rows["baseline"] = _summ(rms_b, n_frames=len(frames))
    rows["baseline"]["mean_total_ms"] = round((time.perf_counter() - t0) * 1000.0
                                              / len(frames), 2)
    # refine / deblur
    for name, deblur_on in (("refine", False), ("deblur", True)):
        c = dict(cfg)
        c["deblur"] = deblur_on
        vc = RV.LiveVisionConfig.from_dict(c)
        det = RV.DeblurDetector(_Base(), vc)
        rms, td_sum = [], 0.0
        for f, q in zip(frames, truths):
            ds = det.detect(f)
            rms.append(_rms(ds[0].corners, q) if ds else None)
            td_sum += float(det.last_meta.get("deblur_ms", 0.0))
        s = det.summary()
        s["_sum_deblur"] = td_sum
        s["_sum_total"] = s.get("mean_total_ms", 0.0) * s.get("frames", 0)
        rows[name] = _summ(rms, stats=s, n_frames=len(frames))
    return {"speed_px_s": speed, "exposure_ms": exp_ms,
            "blur_px": round(speed * exp_s, 2),
            "frames": len(frames), "modes": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description="live_deblur 离线基准（写实装甲板）")
    ap.add_argument("--speeds", default="150,300,500", help="像素速度列表 px/s")
    ap.add_argument("--exposures", default="5,10,20,40", help="曝光时长列表 ms")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--plate-w", type=float, default=128.0)
    ap.add_argument("--plate-h", type=float, default=50.0)
    ap.add_argument("--angle-deg", type=float, default=0.0)
    ap.add_argument("--rl-iters", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", default="", help="写 JSON 报告路径")
    a = ap.parse_args(argv)
    speeds = [float(x) for x in a.speeds.split(",") if x.strip()]
    exps = [float(x) for x in a.exposures.split(",") if x.strip()]
    cases = []
    t0 = time.time()
    print(f"=== live_vision_bench  plate={a.plate_w:.0f}x{a.plate_h:.0f}px "
          f"frames={a.frames} fps={a.fps:g} angle={a.angle_deg:g}° ===")
    hdr = (f"{'exp_ms':>6} {'blur_px':>7} {'mode':<9} {'det':>6} {'rms':>7} "
           f"{'p90':>7} {'appl':>4} {'ref':>4} {'deblur_ms':>9} {'total_ms':>8}")
    for sp in speeds:
        print(f"\n-- speed={sp:g} px/s --")
        print(hdr)
        for e in exps:
            r = run_case(sp, e, a.frames, a.fps, a.width, a.height, a.plate_w,
                         a.plate_h, a.seed, a.angle_deg, rl_iters=a.rl_iters)
            cases.append(r)
            for mode in ("baseline", "refine", "deblur"):
                m = r["modes"][mode]
                print(f"{e:6.1f} {r['blur_px']:7.1f} {mode:<9} {m['det_rate']:6.3f} "
                      f"{m['rms_mean'] if m['rms_mean'] is not None else float('nan'):7.2f} "
                      f"{m['rms_p90'] if m['rms_p90'] is not None else float('nan'):7.2f} "
                      f"{m.get('applied', '-'):>4} {m.get('refined', '-'):>4} "
                      f"{m.get('mean_deblur_ms', 0.0):9.2f} {m.get('mean_total_ms', 0.0):8.2f}")
    out = {"generated_wall": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "config": vars(a), "elapsed_s": round(time.time() - t0, 2), "cases": cases}
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
        print(f"\njson -> {a.json}")
    print(f"done in {out['elapsed_s']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
