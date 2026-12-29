#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图像域去模糊预处理（autoaim/deblur.py）单元测试。

覆盖：
1) 运动模糊核（PSF）：归一化、方向性、零长度退化；
2) 卷积模糊与反卷积复原（Wiener / Richardson-Lucy）：边缘锐度回升；
3) 完整流水线：曝光平均 → 复原 → 图像域角点检出，角点误差对比；
4) 闭环接入：开启去模糊后检出率不降、残余模糊下降、结果可复现；
5) 回归保护：关闭去模糊时闭环结果与历史基线一致（随机流不变）。

全部为离线数值，不连接任何硬件。
"""
from __future__ import annotations

import copy
import math
import os
import sys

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
from autoaim import hero_physics as HP                             # noqa: E402
from autoaim import league_sim as L                                # noqa: E402
from autoaim.hero_sim import HeroLeagueSimulator                   # noqa: E402

LOG = None


def _plate_quad(x0=40.0, y0=60.0, w=60.0, h=40.0):
    return np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], float)


def _moving_quads(disp_px=8.0, steps=5, **kw):
    q0 = _plate_quad(**kw)
    return [q0 + np.array([disp_px * k / steps, 0.0]) for k in range(steps + 1)]


# ---------------------------------------------------------------------------
def test_psf():
    k = DB.motion_psf(9.0, 30.0)
    LOG.check("PSF 归一化（元素和 = 1）", abs(float(k.sum()) - 1.0) < 1e-9,
              f"sum={k.sum():.9f} shape={k.shape}")
    LOG.check("PSF 尺寸为奇数且与长度匹配", k.shape[0] == 9 and k.shape[0] % 2 == 1,
              f"shape={k.shape}")
    k0 = DB.motion_psf(0.0, 0.0)
    LOG.check("零长度模糊 → 单位核", k0.shape == (1, 1) and abs(float(k0[0, 0]) - 1.0) < 1e-12)
    # 方向性：点被线状核模糊后应沿运动方向拉长（主轴方向 + 展长量）
    img = np.zeros((61, 61, 3), np.uint8)
    img[30, 30] = 255
    for ang, want in ((0.0, (1.0, 0.0)), (90.0, (0.0, 1.0)), (45.0, (0.707, 0.707))):
        b = DB.apply_blur(img, DB.motion_psf(12.0, ang))
        w = b[:, :, 2].astype(float)
        ys, xs = np.mgrid[0:61, 0:61]
        wsum = max(w.sum(), 1e-9)
        cx = float((xs * w).sum() / wsum) - 30.0
        cy = float((ys * w).sum() / wsum) - 30.0
        vxx = float(((xs - 30.0 - cx) ** 2 * w).sum() / wsum)
        vyy = float(((ys - 30.0 - cy) ** 2 * w).sum() / wsum)
        vxy = float(((xs - 30.0 - cx) * (ys - 30.0 - cy) * w).sum() / wsum)
        # 主轴方向（最大特征值对应的特征向量）
        tr = vxx + vyy
        det = vxx * vyy - vxy * vxy
        disc = max(tr * tr / 4 - det, 0.0) ** 0.5
        l1 = tr / 2 + disc
        l2 = tr / 2 - disc
        if abs(vxy) > 1e-12:
            ax = np.array([l1 - vyy, vxy])
        else:
            ax = np.array([1.0, 0.0]) if vxx >= vyy else np.array([0.0, 1.0])
        ax = ax / (np.linalg.norm(ax) or 1.0)
        if ax @ np.array(want) < 0:
            ax = -ax
        dot = float(ax @ np.array(want))
        LOG.check(f"PSF 方向 {ang:.0f}°：拖尾主轴方向正确", dot > 0.99,
                  f"axis=({ax[0]:+.3f},{ax[1]:+.3f}) dot={dot:.4f}")
        elong = float((l1 / l2) ** 0.5) if l2 > 1e-9 else 99.0
        LOG.check(f"PSF 方向 {ang:.0f}°：沿运动方向拉长（长短轴比 > 2）", elong > 2.0,
                  f"ratio={elong:.2f}")


def test_deconv():
    # 清晰的竖直边缘 → 卷积模糊 → 反卷积复原
    img = np.zeros((80, 80, 3), np.uint8)
    img[:, 40:, :] = (30, 40, 200)      # 红色装甲板（BGR），红色显著度才有梯度
    psf = DB.motion_psf(8.0, 0.0)
    blur = DB.apply_blur(img, psf)
    wien = DB.wiener_deconv(blur, psf, 0.02)
    rl = DB.richardson_lucy(blur, psf, 10)
    s0, s1, s2 = (DB.sharpness(x) for x in (img, blur, wien))
    LOG.check("卷积模糊使边缘变糊（锐度下降）", s1 < 0.6 * s0,
              f"sharp {s0:.1f} → {s1:.1f}")
    LOG.check("Wiener 反卷积后锐度回升", s2 > 1.6 * s1, f"{s1:.1f} → {s2:.1f}")
    LOG.check("Richardson-Lucy 反卷积后锐度回升",
              DB.sharpness(rl) > 1.5 * s1, f"{s1:.1f} → {DB.sharpness(rl):.1f}")
    # 复原后的边缘宽度应小于模糊图（取跨越竖直边缘的四边形）
    q = np.array([[40.0, 10.0], [60.0, 10.0], [60.0, 70.0], [40.0, 70.0]])
    wb = DB._median_width(DB.edge_profiles(blur, q, half_width=12.0), "w50")
    wr = DB._median_width(DB.edge_profiles(np.clip(wien, 0, 255).astype(np.uint8), q, half_width=12.0), "w50")
    LOG.check("复原后等效边缘宽度小于模糊图", (wr is not None and wb is not None and wr < wb),
              f"blur {wb} → restore {wr}")


def test_pipeline():
    quads = _moving_quads(disp_px=10.0)
    truth = quads[len(quads) // 2]
    pipe = DB.DeburPipeline(DB.DeburConfig(mode="rl", nsr=0.02, noise_sigma=2.0))
    res = pipe.process(quads, truth, idx=3, rng=np.random.default_rng(7))
    LOG.check("流水线处理成功", bool(res.get("ok")), f"keys={sorted(res.keys())[:6]}")
    LOG.check("测得运动模糊长度 ≈ 设定位移", abs(res["blur_len_px"] - 10.0) < 1.5,
              f"blur_len={res['blur_len_px']:.2f} px")
    LOG.check("运动方向 ≈ 0°（水平）", abs(res["psf_deg"]) < 8.0,
              f"psf={res['psf_deg']:.2f}°")
    LOG.check("原始模糊图可检出装甲板", bool(res["found_blur"]))
    LOG.check("复原图可检出装甲板", bool(res["found_restore"]))
    LOG.check("复原后角点误差小于模糊图",
              res["rms_restore_px"] is not None and res["rms_blur_px"] is not None
              and res["rms_restore_px"] < res["rms_blur_px"],
              f"RMS {res['rms_blur_px']} → {res['rms_restore_px']} px")
    LOG.check("复原后等效模糊受控（写实纹理板波动 ≤ +20%）",
              res["blur50_restore"] is not None and res["blur50_blur"] is not None
              and res["blur50_restore"] <= res["blur50_blur"] * 1.20,
              f"blur50 {res['blur50_blur']} → {res['blur50_restore']} px")
    LOG.check("复原后画面未被破坏（清晰度不显著下降）",
              res["sharp_restore"] > 0.75 * res["sharp_blur"],
              f"sharp {res['sharp_blur']} → {res['sharp_restore']}")
    # 小位移时不应把画面弄坏
    small = pipe.process(_moving_quads(disp_px=1.0), _moving_quads(disp_px=1.0)[2], idx=3,
                         rng=np.random.default_rng(7))
    LOG.check("小位移（1 px）时复原图仍可检出", bool(small["found_restore"]))


# ---------------------------------------------------------------------------
def _run_scn(deblur: bool, exposure_ms: float = 15.0, seconds: float = 6.0,
             motion: str = "spin4_144", plates: int = 4, controller: str = "optimized"):
    scn = L.ScenarioConfig(
        motion=motion, distance_m=3.0, plate="small", seed=0, duration_s=seconds,
        exposure_ms=exposure_ms, fps=60.0, latency_ms=11.5, mean_per_ms=1.5,
        frame_readout_s=0.001, plates=plates, deblur=deblur, deblur_mode="rl")
    cfg = copy.deepcopy(L.load_control_config())
    trace = {"frames": [], "shots": []}
    sim = HeroLeagueSimulator(scn, cfg, controller_kind=controller, trace=trace,
                              spec=HP.HeroRobotSpec())
    res = sim.run()
    return res, trace


def _deblur_stats(trace):
    rms_b, rms_r, b50_b, b50_r, p_b, p_r, n = [], [], [], [], [], [], 0
    for fr in trace["frames"]:
        for _k, ev in (fr.get("eval") or {}).items():
            d = ev.get("deblur")
            if not d or "quads" not in d:
                continue
            n += 1
            if d.get("rms_blur_px") is not None:
                rms_b.append(d["rms_blur_px"])
            if d.get("rms_restore_px") is not None:
                rms_r.append(d["rms_restore_px"])
            b50_b.append(d.get("blur50_blur") or 0.0)
            b50_r.append(d.get("blur50_restore") or 0.0)
            p_b.append(d.get("p_det_blur") or 0.0)
            p_r.append(d.get("p_det_restore") or 0.0)
    return {"n": n, "rms_b": rms_b, "rms_r": rms_r, "b50_b": b50_b, "b50_r": b50_r,
            "p_b": p_b, "p_r": p_r}


def test_closed_loop():
    res0, tr0 = _run_scn(False)
    res1, tr1 = _run_scn(True)
    st = _deblur_stats(tr1)
    LOG.check("去模糊开启后产生了图像域处理记录", st["n"] > 50, f"frames={st['n']}")
    LOG.check("闭环结果含 deblur 汇总", bool(res1.get("deblur", {}).get("on")),
              f"summary={res1.get('deblur')}")
    if st["n"]:
        LOG.check("复原后角点 RMS 低于模糊图",
                  np.mean(st["rms_r"]) < np.mean(st["rms_b"]),
                  f"{np.mean(st['rms_b']):.2f} → {np.mean(st['rms_r']):.2f} px")
        LOG.check("复原后等效模糊下降",
                  np.mean(st["b50_r"]) < np.mean(st["b50_b"]),
                  f"{np.mean(st['b50_b']):.1f} → {np.mean(st['b50_r']):.1f} px")
        LOG.check("复原后标定检出率不低",
                  np.mean(st["p_r"]) >= np.mean(st["p_b"]) - 1e-6,
                  f"p_det {np.mean(st['p_b']):.3f} → {np.mean(st['p_r']):.3f}")
    LOG.check("去模糊后视场内检出率不低于基线",
              res1["det_rate_inview"] >= res0["det_rate_inview"] - 1e-9,
              f"{res0['det_rate_inview']:.3f} → {res1['det_rate_inview']:.3f}")
    LOG.check("命中数不下降", res1["hits_touch"] >= res0["hits_touch"] - 1,
              f"{res0['hits_touch']}/{res0['shots']} → {res1['hits_touch']}/{res1['shots']}")
    # 确定性
    res1b, _ = _run_scn(True)
    d1 = {k: v for k, v in res1.items() if k != "wall_time_s"}
    d2 = {k: v for k, v in res1b.items() if k != "wall_time_s"}
    LOG.check("开启去模糊后同 seed 结果可复现", d1 == d2)


def test_baseline_unchanged():
    """关闭去模糊时随机流与历史基线一致（保证既有矩阵/报告不被影响）。"""
    res, _ = _run_scn(False, motion="static", plates=1, seconds=10.0)
    LOG.check("关闭去模糊：static 场景命中 10/10（回归保护）",
              res["hits_touch"] == 10 and res["shots"] == 10,
              f"{res['hits_touch']}/{res['shots']}")
    LOG.check("关闭去模糊：结果不含 deblur 记录",
              not res.get("deblur", {}).get("on", False))



# ---------------------------------------------------------------------------
# 写实装甲板贴图 + 可识别性
# ---------------------------------------------------------------------------
def test_armor_realism():
    """写实装甲板（深灰磨砂+倒角金属边+四角螺丝+白色编号+左右 LED 光晕）：
    贴图特征齐全，且清晰 / 运动模糊后都能被图像域检测器稳定识别。"""
    if cv2 is None:
        LOG.check("写实装甲板测试需要 cv2", False, "cv2 不可用")
        return
    from autoaim import armor_art as AA
    tex = AA.get_texture("red", 5, 2.57, 0)
    bgra = tex["bgra"].astype(np.float64)
    a = bgra[:, :, 3] > 128
    rgb = bgra[:, :, :3]                       # BGR
    lum = 0.114 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.299 * rgb[:, :, 2]
    n_a = max(float(a.sum()), 1.0)
    dark = float(((lum < 95) & a).sum() / n_a)
    white = float(((rgb[:, :, 0] > 150) & (rgb[:, :, 1] > 150) & (rgb[:, :, 2] > 150)
                   & a).sum() / n_a)
    orange = float(((rgb[:, :, 2] > 180) & (rgb[:, :, 1] > 40) & (rgb[:, :, 1] < 210)
                    & a).sum() / n_a)
    glow = tex["glow"]
    LOG.check("写实贴图：深灰磨砂面板占比高（≥0.5）", dark >= 0.5, f"dark={dark:.3f}")
    LOG.check("写实贴图：含白色中央编号（≥0.02）", white >= 0.02, f"white={white:.3f}")
    LOG.check("写实贴图：含橙红 LED 灯条（≥0.02）", orange >= 0.02, f"orange={orange:.3f}")
    LOG.check("写实贴图：LED 外溢光晕层非空", float(np.max(glow)) > 50.0,
              f"glow_max={float(np.max(glow)):.1f}")
    ok_png = all((AA.render_texture_png("red", 5, 2.57, k, 0) or b"")[:4] == b"\x89PNG"
                 for k in ("surface", "emissive", "rgba"))
    LOG.check("写实贴图导出：surface/emissive/rgba 均为 PNG", ok_png)
    # 清晰板：透视四边形绘制 → 图像域检出
    canvas = np.zeros((260, 520, 3), np.uint8)
    canvas[:] = (28, 30, 32)
    quad = np.array([[120.0, 80.0], [400.0, 72.0], [408.0, 175.0], [128.0, 188.0]])
    drew = AA.draw_plate(canvas, quad, idx=4)
    det = DB.detect_plate_quad(canvas, 14.0, quad) if drew else None
    e_sharp = DB.quad_rms_error(det, quad)
    LOG.check("写实装甲板（清晰）：可识别且角点 RMS < 2.5 px",
              bool(drew) and e_sharp is not None and e_sharp < 2.5,
              f"rms={e_sharp}")
    # 8 px 运动模糊：仍可识别
    quads = [quad + np.array([-4.0 + 2.0 * k, 0.0]) for k in range(5)]
    rend = DB.render_motion_blur(quads, quad, noise_sigma=1.5, idx=4,
                                 rng=np.random.default_rng(3))
    off = np.array([rend["crop"][0], rend["crop"][1]], float)
    det_b = DB.detect_plate_quad(rend["blur"], 14.0, quad - off)
    e_blur = (None if det_b is None
              else DB.quad_rms_error(det_b + off, quad))
    LOG.check("写实装甲板（8 px 运动模糊）：可识别且角点 RMS < 4 px",
              bool(det_b is not None) and e_blur is not None and e_blur < 4.0,
              f"rms={e_blur}")

def main():
    global LOG
    LOG = TestLog("test_deblur")
    try:
        test_psf()
        test_deconv()
        test_armor_realism()
        test_pipeline()
        test_registration()
        test_tps()
        test_dense_flow_and_spacetime()
        test_tps_in_burst()
        test_burst_pipeline()
        test_burst_in_closed_loop()
        test_closed_loop()
        test_baseline_unchanged()
    finally:
        pass
    return LOG.finish()




# ---------------------------------------------------------------------------
# 多帧配准 + 帧间光流复原
# ---------------------------------------------------------------------------
def _moving_burst(disp_frame=14.0, exp_disp=10.0, n=5, steps=4):
    """构造一个"平移靶"的多帧 burst（每帧自身的曝光拖尾 exp_disp px）。"""
    burst = []
    for j in range(-(n - 1), 1):
        base = 60 + j * disp_frame
        quads = [_plate_quad(x0=base + exp_disp * k / steps) for k in range(steps + 1)]
        truth = _plate_quad(x0=base + exp_disp * 0.5)
        burst.append({"quads": quads, "truth": truth})
    return burst, burst[-1]["truth"]


def test_registration():
    # 相似变换估计：纯平移应给出 scale≈1、theta≈0、平移量正确
    src = _plate_quad(x0=100.0)
    dst = _plate_quad(x0=137.0)
    S = DB.estimate_similarity(src, dst)
    M = DB.similarity_matrix(S)
    mapped = (M[:2, :2] @ src.T).T + np.asarray(M[:2, 2])[None, :]
    LOG.check("相似变换：纯平移的 scale≈1 / theta≈0",
              abs(S["scale"] - 1.0) < 1e-6 and abs(S["theta_deg"]) < 1e-6,
              f"scale={S['scale']:.6f} theta={S['theta_deg']:.4f}°")
    LOG.check("相似变换：平移量正确（37 px）",
              float(np.sqrt(np.mean(np.sum((mapped - dst) ** 2, axis=1)))) < 1e-6,
              f"t={S['t']}")
    # 缩放：目标整体放大 1.2 倍（宽高同时缩放 → 相似变换可精确拟合）
    S2 = DB.estimate_similarity(src, _plate_quad(x0=100.0, w=72.0, h=48.0))
    LOG.check("相似变换：能估出缩放比 1.2", abs(S2["scale"] - 1.2) < 1e-6,
              f"scale={S2['scale']:.6f}")
    # 帧间光流：把平移过的图光流对齐回参考图
    img = np.zeros((80, 120, 3), np.uint8)
    cv2.rectangle(img, (30, 20), (70, 60), DB.PLATE_BGR, -1)
    ref = np.roll(img, 9, axis=1)
    aligned, flow = DB.flow_align(img, ref)
    LOG.check("帧间光流：可用（返回流场）", flow is not None and flow.shape[:2] == img.shape[:2],
              f"flow shape={None if flow is None else flow.shape}")
    if flow is not None:
        LOG.check("帧间光流：主方向为水平且符号正确",
                  float(np.mean(flow[..., 0])) > 1.0
                  and abs(float(np.mean(flow[..., 1]))) < 0.6,
                  f"mean flow=({np.mean(flow[..., 0]):+.2f},{np.mean(flow[..., 1]):+.2f})")
        err_aligned = float(np.mean(np.abs(aligned[:, :, 2].astype(float)
                                           - ref[:, :, 2].astype(float))))
        err_raw = float(np.mean(np.abs(img[:, :, 2].astype(float)
                                       - ref[:, :, 2].astype(float))))
        LOG.check("帧间光流：对齐后残差小于未对齐", err_aligned < err_raw,
                  f"{err_raw:.1f} → {err_aligned:.1f}")


def test_burst_pipeline():
    burst, truth = _moving_burst()
    pipe = DB.DeburPipeline(DB.DeburConfig(mode="rl", nsr=0.02, noise_sigma=2.0))
    single = pipe.process(burst[-1]["quads"], truth, idx=1)
    res = pipe.process_burst(burst, truth, idx=1, rng=np.random.default_rng(5),
                              mode="multi", flow=False, exposure_ratio=10.0 / 14.0)
    LOG.check("多帧流水线处理成功", bool(res.get("ok")), f"mode={res.get('mode')}")
    LOG.check("多帧配准残差小（<1.5 px）",
              max(r["resid_px"] for r in res["regs"]) < 1.5,
              f"max resid={max(r['resid_px'] for r in res['regs']):.3f} px")
    LOG.check("多帧融合图可检出装甲板", bool(res["found_fused"]))
    LOG.check("多帧融合后角点误差不劣于单帧复原（容差 12%）",
              res["rms_fused_px"] is not None and single["rms_restore_px"] is not None
              and res["rms_fused_px"] <= single["rms_restore_px"] * 1.12,
              f"single {single['rms_restore_px']} → burst {res['rms_fused_px']} px")
    LOG.check("多帧融合后等效模糊下降",
              res["blur50_fused"] is not None and single["blur50_restore"] is not None
              and res["blur50_fused"] <= single["blur50_restore"] * 1.05,
              f"single {single['blur50_restore']} → burst {res['blur50_fused']} px")
    # 联合反卷积：同一帧重复输入时，等价于单帧 Wiener（nsr 缩小 K 倍）
    frames = [burst[-1]["quads"]]
    img = DB.render_motion_blur(frames[0], truth, noise_sigma=2.0, idx=1,
                                rng=np.random.default_rng(2))["blur"]
    psf = DB.motion_psf(10.0, 0.0)
    w1 = DB.wiener_deconv(img, psf, 0.02 / 3.0)   # 同核 K 帧 ⇒ 正则项等效 nsr/K
    wj = DB.multi_frame_wiener([img, img, img], [psf, psf, psf], 0.02)
    LOG.check("多帧联合反卷积：同核重复 K 帧时等效单帧 Wiener（nsr/K）",
              float(np.mean(np.abs(w1 - wj))) < 1.5,
              f"mean|Δ|={float(np.mean(np.abs(w1 - wj))):.3f}")
    # 离群帧剔除：人为插一个形状变化很大的帧
    bad = {"quads": [_plate_quad(x0=60.0 + 30.0 * k / 4, w=30.0) for k in range(5)],
           "truth": _plate_quad(x0=75.0, w=30.0)}
    burst2 = [bad] + burst
    res2 = pipe.process_burst(burst2, truth, idx=1, rng=np.random.default_rng(5),
                               mode="multi", flow=False, exposure_ratio=10.0 / 14.0,
                               max_scale_dev=0.08, max_resid_px=1.2)
    kept = res2.get("burst_kept", 0)
    LOG.check("离群帧（形状变化大）被剔除", kept is not None and kept < len(burst2),
              f"kept={kept}/{len(burst2)}")


def test_burst_in_closed_loop():
    scn = L.ScenarioConfig(
        motion="spin4_144", distance_m=3.0, plate="small", seed=0, duration_s=6.0,
        exposure_ms=15.0, fps=60.0, latency_ms=11.5, mean_per_ms=1.5,
        frame_readout_s=0.001, plates=4, deblur=True, deblur_mode="multi",
        deblur_burst=3, deblur_flow=True)
    cfg = copy.deepcopy(L.load_control_config())
    trace = {"frames": [], "shots": []}
    sim = HeroLeagueSimulator(scn, cfg, controller_kind="optimized", trace=trace,
                              spec=HP.HeroRobotSpec())
    res = sim.run()
    st = _deblur_stats(trace)
    LOG.check("闭环：多帧模式产生了 burst 记录", st["n"] > 50, f"frames={st['n']}")
    LOG.check("闭环：多帧模式检出率不低（≥0.95）", res["det_rate_inview"] >= 0.95,
              f"det_rate={res['det_rate_inview']:.3f}")
    if st["n"]:
        LOG.check("闭环：多帧模式角点 RMS 中位数 < 6 px",
                  float(np.median(st["rms_r"])) < 6.0,
                  f"median rms={float(np.median(st['rms_r'])):.2f} px")
    # 可复现
    trace2 = {"frames": [], "shots": []}
    sim2 = HeroLeagueSimulator(scn, cfg, controller_kind="optimized", trace=trace2,
                               spec=HP.HeroRobotSpec())
    res2 = sim2.run()
    d1 = {k: v for k, v in res.items() if k != "wall_time_s"}
    d2 = {k: v for k, v in res2.items() if k != "wall_time_s"}
    LOG.check("闭环：多帧模式同 seed 可复现", d1 == d2)




# ---------------------------------------------------------------------------
# 薄板样条（TPS）非刚性配准 + 曝光内 dense flow / 时空反卷积
# ---------------------------------------------------------------------------
def test_tps():
    q = np.array([[40.0, 60.0], [100.0, 60.0], [100.0, 100.0], [40.0, 100.0]])
    th = math.radians(6.0)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    ctr = q.mean(axis=0)
    dst = (q - ctr) @ R.T + ctr
    src_cp = DB.quad_control_points(q, 4)
    dst_cp = DB.quad_control_points(dst, 4)
    LOG.check("TPS 控制点：4 角 + 边缘采样（无重复点）",
              len(src_cp) == 16 and len(np.unique(np.round(src_cp, 6), axis=0)) == 16,
              f"n={len(src_cp)}")
    fit = DB.tps_fit(src_cp, dst_cp)
    mapped = DB.tps_apply(fit, src_cp)
    LOG.check("TPS 插值：控制点映射误差 ≈ 0",
              float(np.sqrt(np.mean(np.sum((mapped - dst_cp) ** 2, axis=1)))) < 1e-6,
              f"res={float(np.sqrt(np.mean(np.sum((mapped - dst_cp) ** 2, axis=1)))):.2e} px")
    # 形变验证：把板按目标四边形变形后，红色区域应落在目标位置
    img = np.zeros((180, 180, 3), np.uint8)
    img[:] = 40
    cv2.fillConvexPoly(img, np.round(q.reshape(-1, 1, 2)).astype(np.int32), DB.PLATE_BGR)
    out = DB.tps_warp(img, src_cp, dst_cp)
    red = out[:, :, 2] > 120
    if red.sum() > 0:
        ys, xs = np.nonzero(red)
        ox = int(np.floor(dst[:, 0].min())) - 6
        oy = int(np.floor(dst[:, 1].min())) - 6
        tx, ty = dst[:, 0] - ox, dst[:, 1] - oy
        LOG.check("TPS 形变：板体落到目标四边形位置（质心误差 < 1.5 px）",
                  abs(xs.mean() - tx.mean()) < 1.5 and abs(ys.mean() - ty.mean()) < 1.5,
                  f"Δ=({xs.mean() - tx.mean():+.2f},{ys.mean() - ty.mean():+.2f}) px")
    else:
        LOG.check("TPS 形变：板体落到目标四边形位置", False, "无红色像素")


def test_dense_flow_and_spacetime():
    # 构造一个已知"曝光内平移 10 px"的 burst，检验曝光内位移场重建
    disp_frame, exp_disp = 14.0, 10.0
    burst = []
    for j in range(-3, 1):
        base = 60 + j * disp_frame
        quads = [_plate_quad(x0=base + exp_disp * k / 4) for k in range(5)]
        burst.append({"quads": quads, "truth": _plate_quad(x0=base + exp_disp * 0.5)})
    pipe = DB.DeburPipeline(DB.DeburConfig(mode="rl", nsr=0.02, noise_sigma=2.0))
    entries = []
    crops = []
    for b in burst:
        r = DB.render_motion_blur([np.asarray(q, float) for q in b["quads"]],
                                  np.asarray(b["truth"], float), noise_sigma=2.0, idx=1,
                                  rng=np.random.default_rng(3))
        entries.append({"img": r["blur"], "det": DB.detect_plate_quad(r["blur"], 14.0),
                        "crop": r["crop"], "truth": np.asarray(b["truth"], float)})
        crops.append(r["crop"])
    fl = DB.estimate_intra_exposure_flow([e["img"] for e in entries], crops,
                                         exposure_ratio=exp_disp / disp_frame, ref=len(entries) - 1)
    LOG.check("曝光内 flow 重建：目标区位移为正（与运动方向一致）",
              fl["stats"]["mean"] > 1.0,
              f"mean={fl['stats']['mean']:.2f} px median={fl['stats']['median']:.2f} max={fl['stats']['max']:.2f}")
    LOG.check("曝光内 flow 重建：幅值被限幅（无背景噪声发散）",
              fl["stats"]["max"] < 60.0, f"max={fl['stats']['max']:.2f} px")
    # 时空反卷积：把拖尾沿重建流场拆开
    ref_img = entries[-1]["img"]
    st = DB.spacetime_deconv(ref_img, fl["flow"], samples=5, iters=4)
    LOG.check("时空反卷积：输出尺寸不变且锐度提升",
              st.shape == ref_img.shape and DB.sharpness(st) > DB.sharpness(ref_img),
              f"sharp {DB.sharpness(ref_img):.0f} → {DB.sharpness(st):.0f}")


def test_tps_in_burst():
    burst, truth = _moving_burst()
    pipe = DB.DeburPipeline(DB.DeburConfig(mode="rl", nsr=0.02, noise_sigma=2.0))
    res_sim = pipe.process_burst(burst, truth, idx=1, rng=np.random.default_rng(5),
                                  mode="multi", flow=False, exposure_ratio=10.0 / 14.0)
    pipe.cfg.reg = "tps"
    res_tps = pipe.process_burst(burst, truth, idx=1, rng=np.random.default_rng(5),
                                  mode="multi", flow=False, exposure_ratio=10.0 / 14.0)
    pipe.cfg.reg = "sim"
    LOG.check("TPS 配准在 burst 融合中不劣于相似变换",
              res_tps["rms_fused_px"] is not None and res_sim["rms_fused_px"] is not None
              and res_tps["rms_fused_px"] <= res_sim["rms_fused_px"] * 1.02,
              f"sim {res_sim['rms_fused_px']} → tps {res_tps['rms_fused_px']} px")
    pipe.cfg.reg = "sim"


if __name__ == "__main__":
    raise SystemExit(main())
