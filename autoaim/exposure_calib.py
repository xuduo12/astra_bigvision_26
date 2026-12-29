"""启动前自动调曝光：先测画面平均亮度，迭代曝光时间到目标亮度后固定。

背景（2026-12-22）：v3 为保 60 fps 把曝光写死 15 ms + 增益 16，但现场无补光时
画面 mean≈23（过暗），检测明显变差；此前 80 ms 时 mean≈160、识别正常。
本模块在启动时只做一次闭环调整（真机大恒相机），选定合适曝光后整个会话固定，
并回写 cfg["camera"]["exposure_us"]，使相机曝光中点/前馈/ trace 记录一致。
"""
from __future__ import annotations

import time
import numpy as np


def _image_mean(img):
    if img is None:
        return None
    try:
        return float(np.asarray(img).mean())
    except Exception:
        return None


def _sample_mean(cam, n_flush=2, n_avg=3, stop_evt=None):
    """丢弃 n_flush 帧（曝光切换后的在途旧帧），再平均 n_avg 帧画面亮度。"""
    vals = []
    for i in range(n_flush + n_avg):
        if stop_evt is not None and stop_evt.is_set():
            break
        try:
            f = cam.read()
        except Exception:
            f = None
        if f is None:
            continue
        if i >= n_flush:
            m = _image_mean(getattr(f, "image", None))
            if m is not None:
                vals.append(m)
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def calibrate_exposure(cam, cam_cfg, target_mean=110.0, exp_min=2000.0, exp_max=80000.0,
                       tol=10.0, max_iters=7, log=None, stop_evt=None,
                       gain_max=None):
    """闭环调整大恒相机曝光使画面平均亮度接近 target_mean。

    返回 dict：exposure_us / mean / target_mean / converged / steps / skipped。
    不可调（非大恒 / 无 ExposureTime）时返回 skipped=True 且不改 cfg。
    """
    res = {"exposure_us": float(cam_cfg.get("exposure_us", 0.0) or 0.0),
           "gain": float(cam_cfg.get("gain", 0.0) or 0.0),
           "mean": None, "target_mean": float(target_mean), "tol": float(tol),
           "converged": False, "skipped": True, "steps": [], "gain_steps": []}
    dev = getattr(cam, "cam", None)
    feat = getattr(dev, "ExposureTime", None) if dev is not None else None
    if feat is None:
        return res
    try:
        if not feat.is_implemented():
            return res
    except Exception:
        # 某些 fake/驱动无 is_implemented：仍尝试 set
        pass

    def _log(*parts):
        if log is not None:
            try:
                log("exposure_calib", *parts)
            except Exception:
                pass

    # 强制手动曝光（避免自动曝光把设定值改掉）
    try:
        gx = getattr(cam, "gx", None)
        if gx is not None and hasattr(dev, "ExposureAuto"):
            dev.ExposureAuto.set(gx.GxAutoEntry.OFF)
        if gx is not None and hasattr(dev, "GainAuto"):
            dev.GainAuto.set(gx.GxAutoEntry.OFF)
    except Exception as e:
        _log("set auto off fail", type(e).__name__, str(e))

    exp_min = max(100.0, float(exp_min))
    exp_max = max(exp_min, float(exp_max))
    target_mean = max(1.0, float(target_mean))
    cur = float(cam_cfg.get("exposure_us", 0.0) or 0.0)
    if cur <= 0:
        cur = min(exp_max, max(exp_min, 15000.0))
    cur = max(exp_min, min(exp_max, cur))

    try:
        feat.set(float(cur))
    except Exception as e:
        _log("initial set fail", type(e).__name__, str(e))
        res["skipped"] = False
        return res

    steps = []
    for it in range(max_iters + 1):
        if stop_evt is not None and stop_evt.is_set():
            break
        m = _sample_mean(cam, n_flush=2, n_avg=3, stop_evt=stop_evt)
        if m is None:
            _log(f"iter {it}: no frame (exp={cur:.0f}us)")
            break
        steps.append({"exposure_us": round(cur, 1), "mean": round(m, 2)})
        _log(f"iter {it}: exp={cur:.0f}us mean={m:.1f} (target={target_mean:.0f}±{tol:.0f})")
        if abs(m - target_mean) <= tol:
            break
        if it >= max_iters:
            break
        ratio = target_mean / max(m, 1.0)
        ratio = max(0.35, min(2.2, ratio))
        new = round((cur * ratio) / 100.0) * 100.0
        if abs(new - cur) < 300.0:
            new = cur + (1000.0 if m < target_mean else -1000.0)
        new = max(exp_min, min(exp_max, new))
        if abs(new - cur) < 1e-6:
            break
        cur = new
        try:
            feat.set(float(cur))
        except Exception as e:
            _log(f"set {cur:.0f}us fail", type(e).__name__, str(e))
            break

    res["skipped"] = False
    if not steps:
        res["exposure_us"] = cur
        return res
    best = min(steps, key=lambda s: abs(s["mean"] - target_mean))
    best_exp = float(best["exposure_us"])
    best_mean = float(best["mean"])
    # 若最优是中间测过的点，把相机与配置切回该点
    if abs(best_exp - cur) > 1e-6:
        try:
            feat.set(best_exp)
        except Exception as e:
            _log(f"restore best {best_exp:.0f}us fail", type(e).__name__, str(e))
    cam_cfg["exposure_us"] = best_exp
    res["exposure_us"] = best_exp
    res["mean"] = best_mean
    res["steps"] = steps

    # ---- P2（2026-12-24）：曝光已顶到上限仍偏暗（现场无补光，mean≈50 vs 目标 110）时 ----
    # 自动提升大恒相机 Gain（dB），亮度≈10^(G/20)，避免把曝光拉过 10ms 导致 100fps 掉帧。
    gain_feat = getattr(dev, "Gain", None) if dev is not None else None
    gain_steps = []
    if gain_max is None:
        try:
            gain_max = float(cam_cfg.get("gain_calib_max", 24.0))
        except Exception:
            gain_max = 24.0
    gain_max = max(0.0, float(gain_max))
    try:
        gm_feat = getattr(dev, "GainMax", None) if dev is not None else None
        if gm_feat is not None and (not hasattr(gm_feat, "is_implemented") or gm_feat.is_implemented()):
            g_cap = float(gm_feat.get())
            if g_cap > 0.0:
                gain_max = min(gain_max, g_cap)
    except Exception:
        pass
    try:
        gain_ok = gain_feat is not None and (not hasattr(gain_feat, "is_implemented")
                                             or gain_feat.is_implemented())
    except Exception:
        gain_ok = gain_feat is not None
    if gain_ok and best_mean < target_mean - tol and best_exp >= exp_max * 0.98:
        g_cur = float(cam_cfg.get("gain", 0.0) or 0.0)
        if g_cur <= 0.0:
            try:
                g_cur = float(gain_feat.get())
            except Exception:
                g_cur = 0.0
        gain_steps.append({"gain": round(g_cur, 2), "mean": round(best_mean, 2)})
        g_best, m_best = g_cur, best_mean
        g_lo, g_hi = g_cur, None          # 低于目标的档 / 高于目标的档（括号二分）
        for _gi in range(4):
            if stop_evt is not None and stop_evt.is_set():
                break
            if abs(m_best - target_mean) <= tol or g_lo >= gain_max - 0.2:
                break
            if g_hi is None:
                need_db = 20.0 * np.log10(max(target_mean, 1.0) / max(m_best, 1.0))
                g_new = min(gain_max, max(g_best + 1.0, g_best + 1.15 * float(need_db)))
            else:
                g_new = 0.5 * (g_lo + g_hi)
            g_new = round(g_new * 2.0) / 2.0
            if g_new <= g_lo + 0.2 or (g_hi is not None and g_new >= g_hi - 0.2):
                break
            if g_new > gain_max:
                g_new = gain_max
            try:
                gain_feat.set(float(g_new))
            except Exception as e:
                _log("set gain fail", type(e).__name__, str(e))
                break
            m_new = _sample_mean(cam, n_flush=2, n_avg=3, stop_evt=stop_evt)
            if m_new is None:
                break
            gain_steps.append({"gain": round(g_new, 2), "mean": round(m_new, 2)})
            _log(f"gain iter: gain={g_new:.1f}dB mean={m_new:.1f} (target={target_mean:.0f}±{tol:.0f})")
            if abs(m_new - target_mean) < abs(m_best - target_mean):
                g_best, m_best = g_new, m_new
            if m_new < target_mean - tol:
                g_lo = max(g_lo, g_new)
            elif m_new > target_mean + tol:
                g_hi = g_new if g_hi is None else min(g_hi, g_new)
            else:
                break
        # 选最接近目标的增益档并写回相机
        sel_gain = min(gain_steps, key=lambda s: abs(s["mean"] - target_mean))
        g_best, m_best = float(sel_gain["gain"]), float(sel_gain["mean"])
        try:
            gain_feat.set(float(g_best))
        except Exception:
            pass
        cam_cfg["gain"] = g_best
        res["gain"] = g_best
        best_mean = m_best
        _log(f"selected gain={g_best:.1f}dB mean={m_best:.1f}")
    res["gain_steps"] = gain_steps
    res["mean"] = best_mean
    res["converged"] = bool(abs(best_mean - target_mean) <= tol)
    _log(f"selected exposure={best_exp:.0f}us gain={res['gain']:.1f}dB mean={best_mean:.1f} "
         f"converged={'Y' if res['converged'] else 'N'} (target={target_mean:.0f}±{tol:.0f})")
    return res
