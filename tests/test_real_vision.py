#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真机视觉前端（autoaim/real_vision.py）离线单元测试。

覆盖：
1) 配置解析（LiveVisionConfig.from_dict）：默认值 / 非法值收敛 / 字符串布尔；
2) 开关包装（maybe_wrap_detector）：默认关闭原样返回（零包装），开启才包；
3) 接通现有检测器：``build_detector`` 在 live_deblur.enable=false 时返回原类型；
4) 曝光感知 ROI 去模糊：合成“写实装甲板 + 匀速运动 + 曝光模糊”序列，
   验证第 3 帧起进入 applied、ROI 坐标/原点映射正确、角点精度不劣于基线；
5) 门控与回退：disabled / no_exposure / no_prior / too_sharp / too_blur /
   stale_prior / error（反卷积异常回退原帧检测）；
6) 角点直线拟合精修：写实板偏移初值可收敛、小目标/NaN 守卫、面积/凸性守卫。

全部为离线数值与合成图像，不连接任何相机/串口/机器人。
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

try:
    import cv2
except Exception:            # pragma: no cover
    cv2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog                                            # noqa: E402
from autoaim import deblur as DB                                   # noqa: E402
from autoaim import real_vision as RV                              # noqa: E402
from autoaim.types import Detection, Frame                         # noqa: E402

LOG = None
BG = (30, 32, 36)


def _canon(q):
    """按图像几何排成 TL,TR,BR,BL（检测器输出可能是其循环移位）。"""
    q = np.asarray(q, np.float64).reshape(4, 2)
    s, d = q[:, 0] + q[:, 1], q[:, 0] - q[:, 1]
    return np.array([q[int(np.argmin(s))], q[int(np.argmax(d))],
                     q[int(np.argmax(s))], q[int(np.argmin(d))]], float)


def _rms(q, truth):
    if q is None or truth is None:
        return None
    return DB.quad_rms_error(_canon(q), _canon(truth))


def _plate_quad_c(cx, cy, w=128.0, h=50.0):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], float)


def _make_seq(n=10, fps=60.0, exp_s=0.02, vx=300.0, vy=0.0,
              W=640, H=480, blur_exp_s=None, noise=1.5, seed=7):
    """合成匀速运动写实装甲板的曝光模糊序列（曝光中点 = 帧时刻）。"""
    rng = np.random.default_rng(seed)
    blur_exp = float(exp_s if blur_exp_s is None else blur_exp_s)
    speed = math.hypot(vx, vy)
    ang = math.degrees(math.atan2(vy, vx)) if speed > 0 else 0.0
    psf = DB.motion_psf(speed * blur_exp, ang)
    t0 = 0.10
    frames, truths = [], []
    for k in range(n):
        t = t0 + k / fps
        cx = 160.0 + vx * (t - t0)
        cy = 240.0 + vy * (t - t0)
        q = _plate_quad_c(cx, cy)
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


class _QuadBase:
    """测试用底层检测器：直接用图像域亮度检测器（写实板/模糊板可检出）。"""

    version_info = {"backend": "quad_test", "imgsz": 0}

    def __init__(self):
        self.calls = 0
        self.last_infer_ms = 0.0
        self.last_frame = None
        self.last_quad = None

    def detect(self, frame):
        t0 = time.perf_counter()
        self.calls += 1
        self.last_frame = frame
        q = DB.detect_plate_quad(frame.image, 14.0)
        self.last_quad = q
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        if q is None:
            return []
        x0, y0 = float(q[:, 0].min()), float(q[:, 1].min())
        x1, y1 = float(q[:, 0].max()), float(q[:, 1].max())
        return [Detection((x0, y0, x1 - x0, y1 - y0), 0.9, 0, q.astype(np.float32),
                          frame.stamp, time.perf_counter(), color="red", num="5")]


def _cfg(**kw):
    c = dict(enable=True, deblur=True, mode="rl", rl_iters=6, nsr=0.02, exposure="uniform",
             min_blur_px=1.2, max_blur_px=12.0, max_age_s=0.20,
             max_speed_px_s=6000.0, roi_margin=0.65, roi_pad_px=20.0,
             min_roi_px=40, refine_corners=True, refine_min_edge_px=24.0,
             refine_half_width=6.0, refine_max_shift_px=6.0,
             refine_max_area_ratio=1.25, refine_after_deblur=False,
             default_exposure_s=0.0)
    c.update(kw)
    return RV.LiveVisionConfig.from_dict(c)


# ---------------------------------------------------------------------------
def test_config_and_wrap():
    c = RV.LiveVisionConfig()
    LOG.check("默认配置：enable=False（安全基线）且 rl/uniform",
              c.enable is False and c.mode == "rl" and c.exposure == "uniform",
              f"enable={c.enable} mode={c.mode} exposure={c.exposure}")
    p = RV.LiveVisionConfig.from_dict({
        "enable": "true", "mode": "WIENER", "nsr": "-1", "rl_iters": "0",
        "exposure": "CODED", "code": "a25", "min_blur_px": -2, "max_blur_px": 0.5,
        "max_age_s": 0, "max_speed_px_s": -5, "min_roi_px": 2,
        "refine_corners": "off", "refine_min_edge_px": 1,
        "refine_half_width": 0.1, "refine_max_shift_px": 0,
        "refine_max_area_ratio": 1.0, "default_exposure_s": -1,
    })
    LOG.check("配置解析：字符串布尔/大小写/数值上下界收敛",
              p.enable is True and p.mode == "wiener" and p.nsr == 0.0
              and p.rl_iters == 1 and p.exposure == "coded" and p.code == "a25"
              and p.min_blur_px == 0.0 and p.max_blur_px >= p.min_blur_px
              and p.max_age_s >= 1e-3 and p.max_speed_px_s >= 1.0
              and p.min_roi_px >= 8 and p.refine_corners is False
              and p.refine_min_edge_px >= 4.0 and p.refine_half_width >= 1.5
              and p.refine_max_shift_px >= 0.5 and p.refine_max_area_ratio >= 1.02
              and p.default_exposure_s == 0.0,
              f"mode={p.mode} nsr={p.nsr} iters={p.rl_iters} exp={p.exposure} "
              f"minB={p.min_blur_px} maxB={p.max_blur_px} age={p.max_age_s} "
              f"roi={p.min_roi_px} refine={p.refine_corners}")
    q = RV.LiveVisionConfig.from_dict({"mode": "bogus", "exposure": "xyz",
                                       "enable": "maybe"})
    LOG.check("配置解析：非法枚举回退默认（rl/uniform/enable=False）",
              q.enable is False and q.mode == "rl" and q.exposure == "uniform",
              f"enable={q.enable} mode={q.mode} exposure={q.exposure}")

    base = _QuadBase()
    LOG.check("包装：未提供 live_deblur 配置 → 原样返回同一对象",
              RV.maybe_wrap_detector(base, {}) is base
              and RV.maybe_wrap_detector(base, {"live_deblur": {"enable": False}}) is base)
    wrapped = RV.maybe_wrap_detector(base, {"live_deblur": {"enable": True, "mode": "rl"}})
    vi = getattr(wrapped, "version_info", {})
    LOG.check("包装：enable=true 才包成 DeblurDetector 并透传 version_info",
              isinstance(wrapped, RV.DeblurDetector) and vi.get("backend") == "quad_test"
              and vi.get("live_deblur", {}).get("mode") == "rl"
              and vi.get("live_deblur", {}).get("enable") is True,
              f"type={type(wrapped).__name__} live_deblur={vi.get('live_deblur')}")

    # build_detector 在默认关闭时不改变检测器类型
    from autoaim.detector import ThresholdDetector, build_detector
    d = build_detector({"backend": "threshold", "color": "red", "min_area": 60})
    LOG.check("build_detector：cold config（无 live_deblur）返回原检测器",
              isinstance(d, ThresholdDetector))
    d2 = build_detector({"backend": "threshold", "color": "red",
                         "live_deblur": {"enable": False}})
    LOG.check("build_detector：live_deblur.enable=false 不包装",
              isinstance(d2, ThresholdDetector))
    d3 = build_detector({"backend": "threshold", "color": "red",
                         "live_deblur": {"enable": True}})
    LOG.check("build_detector：live_deblur.enable=true 包装为 DeblurDetector",
              isinstance(d3, RV.DeblurDetector))


def test_cli_override():
    dc = {}
    RV.apply_cli_override(dc, "")
    LOG.check("CLI 覆盖：空串不修改配置", dc == {})
    RV.apply_cli_override(dc, "refine")
    ld = dc["live_deblur"]
    LOG.check("CLI 覆盖 refine：enable=true / deblur=false / refine_corners=true",
              ld == {"enable": True, "deblur": False, "refine_corners": True}, str(ld))
    RV.apply_cli_override(dc, "deblur")
    LOG.check("CLI 覆盖 deblur：enable=true / deblur=true",
              ld["enable"] is True and ld["deblur"] is True and ld["refine_corners"] is True,
              str(ld))
    RV.apply_cli_override(dc, "off")
    LOG.check("CLI 覆盖 off：enable=false", ld["enable"] is False, str(ld))
    try:
        RV.apply_cli_override(dc, "bogus")
        bad_ok = False
    except ValueError:
        bad_ok = True
    LOG.check("CLI 覆盖：非法模式抛 ValueError", bad_ok)


def test_disabled_passthrough():
    frames, _ = _make_seq(n=2, vx=300.0, exp_s=0.02)
    base = _QuadBase()
    det = RV.DeblurDetector(base, _cfg(enable=False))
    out = det.detect(frames[0])
    LOG.check("关闭态直通：detect 调底层一次、元数据 applied=False/reason=disabled",
              base.calls == 1 and det.last_meta["applied"] is False
              and det.last_meta["reason"] == "disabled" and len(out) == 1,
              f"calls={base.calls} meta={det.last_meta}")
    LOG.check("关闭态直通：底层收到原帧对象（零裁剪/零变换）",
              base.last_frame is frames[0],
              f"origin={getattr(base.last_frame, 'origin', None)}")


def test_roi_deblur_sequence():
    if cv2 is None:
        LOG.check("真机前端测试需要 cv2", False, "cv2 不可用")
        return
    frames, truths = _make_seq(n=10, fps=60.0, exp_s=0.02, vx=300.0)

    # 基线：同一批原始模糊帧直接过底层检测器，得到去模糊前角点误差
    base0 = _QuadBase()
    base_rms = []
    for f, q in zip(frames, truths):
        ds0 = base0.detect(f)
        base_rms.append(_rms(ds0[0].corners, q) if ds0 else None)

    base = _QuadBase()
    det = RV.DeblurDetector(base, _cfg())
    rows = []
    for f, q in zip(frames, truths):
        ds = det.detect(f)
        meta = dict(det.last_meta)
        rms = (_rms(ds[0].corners, q)
               if ds and ds[0].corners is not None else None)
        rows.append((ds, meta, rms))

    applied = [r for r in rows if r[1]["applied"]]
    reasons = [r[1]["reason"] for r in rows]
    LOG.check("前两帧缺速度先验（no_prior），第 3 帧起进入去模糊（applied）",
              reasons[0] in ("no_prior", "no_exposure")
              and reasons[1] in ("no_prior",) and len(applied) >= 7,
              f"reasons={reasons}")
    LOG.check("每帧都有检出（序列 10/10）",
              all(len(r[0]) >= 1 for r in rows),
              f"dets={[len(r[0]) for r in rows]}")
    LOG.check("ROI 去模糊全部成功（errors=0、applied=计数一致）",
              det.stats["errors"] == 0 and det.stats["applied"] == len(applied),
              f"stats={det.summary()}")
    blurs = [r[1]["blur_px"] for r in applied]
    angs = [r[1]["angle_deg"] for r in applied]
    LOG.check("估计模糊长度≈速度×曝光（300 px/s × 0.02 s = 6 px，容差 ±1.5）",
              bool(blurs) and all(4.5 <= b <= 7.5 for b in blurs),
              f"blur_px={[round(b, 2) for b in blurs]}")
    LOG.check("估计运动方向≈水平（|angle| ≤ 3°）",
              bool(angs) and all(abs(a) <= 3.0 for a in angs),
              f"angle_deg={[round(a, 2) for a in angs]}")
    # ROI 原点映射：底层处理的是裁剪 ROI 子帧，origin = ROI 左上角，尺寸 = ROI 大小
    sub = base.last_frame
    last_meta = rows[-1][1]
    LOG.check("反卷积帧不做 50% 上升沿精修（refine_after_deblur=false）：仅前两帧未复原时精修",
              det.stats["refined"] == 2 and last_meta["refined"] == 0,
              f"refined={det.stats['refined']} last_refined={last_meta['refined']}")
    roi = last_meta["roi"]
    H, W = frames[-1].image.shape[:2]
    ok_sub = (sub is not None and sub.image.shape[0] == roi[3] - roi[1]
              and sub.image.shape[1] == roi[2] - roi[0]
              and tuple(sub.origin) == (float(roi[0]), float(roi[1])))
    LOG.check("ROI 映射：底层收到裁剪子帧且 origin/尺寸与 meta.roi 一致",
              ok_sub, f"roi={roi} sub_shape={None if sub is None else sub.image.shape}")
    # 角点精度：去模糊 + 直线精修后的整幅坐标角点不劣于原始模糊基线
    rms_app = [r[2] for r in applied if r[2] is not None]
    rms_base = [v for v in base_rms[2:] if v is not None]
    mean_app = float(np.mean(rms_app)) if rms_app else None
    mean_base = float(np.mean(rms_base)) if rms_base else None
    LOG.check("整幅坐标角点 RMS 有界（≤ 4 px）",
              mean_app is not None and mean_app <= 4.0,
              f"after={None if mean_app is None else round(mean_app, 3)} px")
    LOG.check("去模糊+精修后角点不劣于原始模糊基线（≤ 基线×1.10）",
              mean_app is not None and mean_base is not None
              and mean_app <= mean_base * 1.10,
              f"base={None if mean_base is None else round(mean_base, 3)} → "
              f"after={None if mean_app is None else round(mean_app, 3)} px")
    s = det.summary()
    LOG.check("统计摘要：frames/applied/mean_total_ms/mean_deblur_ms/last 齐全",
              s.get("frames") == len(frames) and s.get("applied") == len(applied)
              and s.get("mean_total_ms", 0) > 0 and s.get("last", {}).get("roi") is not None,
              f"frames={s.get('frames')} applied={s.get('applied')} "
              f"mean_total={s.get('mean_total_ms')} mean_deblur={s.get('mean_deblur_ms')}")


def test_refine_only_stage():
    """分级放量 A 档：deblur=false 不裁剪/不改图，只做角点直线精修。"""
    frames, truths = _make_seq(n=3, exp_s=0.02, seed=5)
    base = _QuadBase()
    det = RV.DeblurDetector(base, _cfg(deblur=False))
    outs = [det.detect(f) for f in frames]
    rms = [_rms(o[0].corners, q) for o, q in zip(outs, truths) if o]
    LOG.check("仅精修档（deblur=false）：全部跳过图像复原（reason=deblur_off）",
              det.stats["applied"] == 0 and det.last_meta["reason"] == "deblur_off"
              and det.stats["skipped"].get("deblur_off") == len(frames),
              f"applied={det.stats['applied']} reason={det.last_meta['reason']} "
              f"skipped={det.stats['skipped']}")
    LOG.check("仅精修档：底层仍收到原帧（未裁剪），精修生效且角点误差有界",
              base.last_frame is frames[-1] and det.stats["refined"] >= len(frames)
              and all(v is not None and v <= 4.0 for v in rms),
              f"refined={det.stats['refined']} rms={[None if v is None else round(v, 2) for v in rms]}")


def test_gates_and_fallback():
    # 无曝光信息 → no_exposure
    frames, _ = _make_seq(n=4, exp_s=0.02)
    for f in frames:
        f.exposure_s = 0.0
    det = RV.DeblurDetector(_QuadBase(), _cfg())
    for f in frames:
        det.detect(f)
    LOG.check("门控：帧无曝光时长 → no_exposure 且未触发去模糊",
              det.last_meta["reason"] == "no_exposure" and det.stats["applied"] == 0,
              f"reason={det.last_meta['reason']} skipped={det.stats['skipped']}")

    # 模糊太小 → too_sharp
    frames, _ = _make_seq(n=4, exp_s=0.002, blur_exp_s=0.002)
    det = RV.DeblurDetector(_QuadBase(), _cfg())
    for f in frames:
        det.detect(f)
    LOG.check("门控：模糊 0.6 px < min_blur_px → too_sharp（不做无谓复原）",
              det.last_meta["reason"] == "too_sharp" and det.stats["applied"] == 0,
              f"reason={det.last_meta['reason']} skipped={det.stats['skipped']}")

    # 模糊过大 → too_blur（图仍清晰 6 px，仅曝光时长写成 60 ms 触发过大门限）
    frames, _ = _make_seq(n=4, exp_s=0.02)
    for f in frames:
        f.exposure_s = 0.06
    det = RV.DeblurDetector(_QuadBase(), _cfg())
    for f in frames:
        det.detect(f)
    LOG.check("门控：blur=18 px > max_blur_px → too_blur（回退原检测）",
              det.last_meta["reason"] == "too_blur" and det.stats["applied"] == 0
              and det.stats["errors"] == 0,
              f"reason={det.last_meta['reason']} skipped={det.stats['skipped']}")

    # 先验过期 → stale_prior
    frames, _ = _make_seq(n=4, exp_s=0.02)
    det = RV.DeblurDetector(_QuadBase(), _cfg())
    for i, f in enumerate(frames):
        if i == 3:
            f.t_capture = 0.10 + 3 / 60.0 + 0.5
            f.stamp = 100.0 + f.t_capture
        det.detect(f)
    LOG.check("门控：帧间隔 0.5 s > max_age_s → stale_prior",
              det.last_meta["reason"] == "stale_prior" and det.stats["applied"] == 1,
              f"reason={det.last_meta['reason']} applied={det.stats['applied']} "
              f"skipped={det.stats['skipped']}")

    # 反卷积异常 → error 回退到底层对原帧检测（结果仍返回）
    frames, truths = _make_seq(n=4, exp_s=0.02)
    orig_rl = DB.richardson_lucy

    def _boom(*a, **k):
        raise RuntimeError("rl boom")

    DB.richardson_lucy = _boom
    try:
        det = RV.DeblurDetector(_QuadBase(), _cfg())
        outs = [det.detect(f) for f in frames]
    finally:
        DB.richardson_lucy = orig_rl
    rms_after = _rms(outs[-1][0].corners, truths[-1]) if outs[-1] else None
    LOG.check("异常回退：RL 抛异常 → reason=error、errors≥1、仍返回原帧检测",
              det.stats["errors"] >= 1 and det.last_meta["applied"] is False
              and det.last_meta["reason"] == "error"
              and "RuntimeError" in det.last_meta.get("error", "")
              and all(len(o) >= 1 for o in outs) and rms_after is not None,
              f"errors={det.stats['errors']} reason={det.last_meta['reason']} "
              f"err={det.last_meta.get('error')} rms={rms_after}")


def test_refine_corners_guards():
    if cv2 is None:
        LOG.check("角点精修测试需要 cv2", False, "cv2 不可用")
        return
    # 写实板 + 6 px 运动模糊，给偏 1.8 px 的初始四边形，直线拟合应更接近真值
    frames, truths = _make_seq(n=1, exp_s=0.02, seed=11)
    img, truth = frames[0].image, truths[0]
    q_init = truth + np.array([1.6, 1.4], float)
    q_new, why = RV.refine_corners_line_fit(img, q_init, _cfg())
    e0 = _rms(q_init, truth)
    e1 = _rms(q_new, truth) if q_new is not None else None
    LOG.check("角点精修：模糊板上偏移初值被拉近真值（RMS 下降）",
              q_new is not None and why == "ok" and e1 is not None and e1 < e0,
              f"why={why} rms {e0:.3f} → {None if e1 is None else round(e1, 3)} px")

    qs = _plate_quad_c(100.0, 100.0, 20.0, 10.0)
    r_small, why_small = RV.refine_corners_line_fit(img, qs, _cfg())
    LOG.check("角点精修守卫：短边 < refine_min_edge_px → small（跳过）",
              r_small is None and why_small == "small", f"why={why_small}")
    bad = truth.copy()
    bad[0, 0] = float("nan")
    r_bad, why_bad = RV.refine_corners_line_fit(img, bad, _cfg())
    LOG.check("角点精修守卫：NaN 角点 → invalid", r_bad is None and why_bad == "invalid",
              f"why={why_bad}")

    # 面积守卫 / 凸性守卫：通过替换 deblur.refine_quad_lines 返回异常四边形
    orig = DB.refine_quad_lines
    ctr = truth.mean(axis=0)
    try:
        g = _cfg(refine_max_shift_px=100.0)
        DB.refine_quad_lines = lambda im, q, half_width=6.0, **k: ctr + (truth - ctr) * 1.5
        ra, wa = RV.refine_corners_line_fit(img, truth, g)
        # 凹四边形：把 BL 挪进三角形 TL-TR-BR 内（面积比 0.47 落在放宽的守卫内，但非凸）
        g = _cfg(refine_max_shift_px=200.0, refine_max_area_ratio=3.0)
        dent = truth.copy()
        dent[3] = truth[2] + np.array([-18.0, -10.0], float)
        DB.refine_quad_lines = lambda im, q, half_width=6.0, **k: dent
        rc, wc = RV.refine_corners_line_fit(img, truth, g)
    finally:
        DB.refine_quad_lines = orig
    LOG.check("角点精修守卫：面积突变 → area_guard；非凸/绕序错 → convex_guard",
              ra is None and wa == "area_guard" and rc is None and wc == "convex_guard",
              f"area={wa} convex={wc}")


def main():
    global LOG
    LOG = TestLog("test_real_vision")
    test_config_and_wrap()
    test_cli_override()
    test_disabled_passthrough()
    test_roi_deblur_sequence()
    test_refine_only_stage()
    test_gates_and_fallback()
    test_refine_corners_guards()
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())
