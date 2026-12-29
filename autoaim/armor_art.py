"""写实装甲板渲染（离线纯软件，不连接任何硬件）。

参考 RoboMaster 实拍装甲模块的构造，程序化生成可复用的"装甲板贴图"并做透视绘制：

* 深灰黑磨砂面板（阳极氧化金属微纹理、细划痕、污渍、四角倒角）；
* 四角内六角螺丝（金属渐变 + 沉孔阴影）；
* 中央大号白色编号（轻微做旧、细拉丝纹、边缘磨损）；
* 左右两条竖向 LED 灯条：暗色边框 + 六颗灯珠 + 暖色光晕（红队橙红 / 蓝队青蓝）；
* 外圈倒角金属高光边 + 轮廓遮罩（透明圆角/倒角区域）。

生成结果按 ``(team, number, aspect, seed)`` 缓存；对每个四边形通过透视
单应矩阵（带 2× 超采样）贴到画布上，并叠加独立的 LED 光晕层（可溢出板体）。
所有随机纹理都固定种子，保证仿真可复现。
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

try:                                                    # pragma: no cover
    import cv2
except Exception:                                       # pragma: no cover
    cv2 = None


# 队伍配色（RGB）：主灯色、核心高光色、光晕色
TEAM_PALETTES = {
    "red": {"led_core": (255, 240, 186), "led_mid": (255, 138, 48),
            "led_edge": (255, 68, 22), "halo": (255, 58, 24)},
    "blue": {"led_core": (214, 244, 255), "led_mid": (70, 176, 255),
             "led_edge": (22, 88, 255), "halo": (30, 96, 255)},
}

_CACHE: dict = {}
_CACHE_MAX = 48
TEX_W = 720                    # 板体（不含光晕留边）纹理宽度
PAD_FRAC = 0.075               # 光晕留边（相对板宽，保证贴图两轴同比例缩放）


def _lerp(c0, c1, t):
    t = float(max(0.0, min(1.0, t)))
    return tuple(float(a) + (float(b) - float(a)) * t for a, b in zip(c0, c1))


def _hexagon_screw(canvas, cx, cy, r, rng):
    """画一颗内六角沉头螺丝（BGR float 画布，坐标像素）。"""
    # 沉孔阴影 + 垫圈
    cv2.circle(canvas, (int(round(cx + 1.5)), int(round(cy + 2.0))),
               int(round(r * 1.08)), (10, 10, 11), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(round(cx)), int(round(cy))),
               int(round(r * 1.10)), (42, 42, 45), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(round(cx)), int(round(cy))),
               int(round(r)), (128, 130, 136), -1, lineType=cv2.LINE_AA)
    # 六角头（分面明暗）：从 0° 起 6 个扇形
    pts = np.array([[cx + r * math.cos(math.radians(60 * k + 15)),
                     cy + r * math.sin(math.radians(60 * k + 15))]
                    for k in range(6)], np.float32)
    cv2.fillConvexPoly(canvas, np.round(pts).astype(np.int32),
                       (150, 152, 158), lineType=cv2.LINE_AA)
    for k in range(6):
        a0 = pts[k]
        a1 = pts[(k + 1) % 6]
        tri = np.array([[cx, cy], a0, a1], np.int32)
        # 朝向光源（左上）的面更亮
        mx, my = (a0[0] + a1[0]) * 0.5 - cx, (a0[1] + a1[1]) * 0.5 - cy
        light = -(mx + my) / max(r * 1.6, 1e-6)
        shade = 120 + 58 * float(np.clip(light, -1, 1)) + rng.normal(0, 4)
        col = (float(np.clip(shade, 55, 205)),) * 3
        cv2.fillConvexPoly(canvas, tri, col, lineType=cv2.LINE_AA)
    # 内六角沉孔
    hr = r * 0.46
    hpts = np.array([[cx + hr * math.cos(math.radians(60 * k + 30)),
                      cy + hr * math.sin(math.radians(60 * k + 30))]
                     for k in range(6)], np.float32)
    cv2.fillConvexPoly(canvas, np.round(hpts).astype(np.int32),
                       (24, 25, 27), lineType=cv2.LINE_AA)
    hpts2 = np.array([[cx + hr * 0.82 * math.cos(math.radians(60 * k + 30)),
                       cy + hr * 0.82 * math.sin(math.radians(60 * k + 30))]
                      for k in range(6)], np.float32)
    cv2.fillConvexPoly(canvas, np.round(hpts2).astype(np.int32),
                       (14, 15, 16), lineType=cv2.LINE_AA)
    # 高光弧
    cv2.ellipse(canvas, (int(round(cx)), int(round(cy))),
                (int(round(r * 0.98)), int(round(r * 0.98))), 0, 195, 285,
                (205, 207, 212), max(1, int(round(r * 0.10))), lineType=cv2.LINE_AA)


def _draw_digit_mask(W, H, number, rng):
    """生成中央白色编号的 alpha 蒙版（float 0..1）与做旧纹理。"""
    txt = str(int(number))
    mask = np.zeros((H, W), np.float32)
    # 目标字高 ≈ 0.66H、字宽 ≤ 0.42W；Hershey Duplex 偏窄，自动求最大字号
    target_h = 0.78 * H
    target_w = 0.46 * W
    best = None
    for scale in np.linspace(1.0, 14.0, 53):
        th = max(1, int(round(scale * 3.1)))
        (tw, thh), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, float(scale), th)
        if thh <= target_h and tw <= target_w:
            best = (float(scale), th, tw, thh, base)
    if best is None:
        scale, th, tw, thh, base = 4.0, 12, 60, 80, 10
    else:
        scale, th, tw, thh, base = best
    x = int(round((W - tw) / 2.0))
    y = int(round((H + thh) / 2.0 - base * 0.15))
    cv2.putText(mask, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, 1.0, th,
                lineType=cv2.LINE_AA)
    # 拉丝纹（竖向）与轻微磨损
    brush = rng.normal(0, 1, (1, W)).astype(np.float32)
    brush = np.repeat(brush, H, axis=0)
    brush = cv2.GaussianBlur(brush, (0, 0), 0.6)
    wear = 1.0 - 0.07 * (brush > 0.8).astype(np.float32) * rng.uniform(0.4, 1.0)
    # 边缘轻微啃缺（做旧）
    noise = rng.normal(0, 1, (H, W)).astype(np.float32)
    edge_erode = cv2.GaussianBlur(mask, (0, 0), 1.3)
    erode = np.clip((edge_erode - 0.30) * 4.0, 0.0, 1.0)
    alpha = np.where(mask > 0.05, np.minimum(mask, erode + 0.55), 0.0) * wear
    return np.clip(alpha, 0.0, 1.0).astype(np.float32), brush


def _make_texture(team: str, number: int, aspect: float, seed: int) -> dict:
    rng = np.random.default_rng(int(seed) * 131 + int(number) * 17 + 7)
    pal = TEAM_PALETTES.get(team, TEAM_PALETTES["red"])
    W = TEX_W
    H = int(max(160, min(1100, round(W / max(0.7, float(aspect))))))
    pad_x = int(round(PAD_FRAC * W))
    pad_y = int(round(PAD_FRAC * H))
    FW, FH = W + 2 * pad_x, H + 2 * pad_y
    rx0, ry0 = pad_x, pad_y

    # ---------------- 板体轮廓（四角倒角八边形） ----------------
    c = 0.065 * H
    poly_l = np.array([
        (rx0 + c, ry0), (rx0 + W - c, ry0), (rx0 + W, ry0 + c),
        (rx0 + W, ry0 + H - c), (rx0 + W - c, ry0 + H),
        (rx0 + c, ry0 + H), (rx0, ry0 + H - c), (rx0, ry0 + c),
    ], np.float32)
    alpha_mask = np.zeros((FH, FW), np.uint8)
    cv2.fillPoly(alpha_mask, [np.round(poly_l).astype(np.int32)], 255,
                 lineType=cv2.LINE_AA)
    alpha = cv2.GaussianBlur(alpha_mask, (0, 0), 0.55).astype(np.float32) / 255.0

    # ---------------- 面板基底（深灰磨砂金属） ----------------
    rgb = np.zeros((FH, FW, 3), np.float32)
    yy, xx = np.mgrid[0:FH, 0:FW].astype(np.float32)
    # 渐变光照（左上略亮、右下略暗）
    gx = (xx - rx0) / max(W - 1, 1)
    gy = (yy - ry0) / max(H - 1, 1)
    shade = 1.0 + 0.10 - 0.20 * (0.55 * gx + 0.45 * gy)
    base = np.array([58.0, 60.0, 65.0], np.float32)      # RGB，深灰偏冷
    # 细颗粒 + 低屏污渍
    low = rng.normal(0, 1, (max(2, FH // 48), max(2, FW // 48))).astype(np.float32)
    low = cv2.resize(low, (FW, FH), interpolation=cv2.INTER_CUBIC)
    low = cv2.GaussianBlur(low, (0, 0), 2.5)
    grain = rng.normal(0, 1.35, (FH, FW)).astype(np.float32)
    # 横向拉丝
    brush = rng.normal(0, 1, (FH, 1)).astype(np.float32)
    brush = np.repeat(brush, FW, axis=1)
    brush = cv2.GaussianBlur(brush, (3, 3), 0.8)
    for ch in range(3):
        rgb[:, :, ch] = base[ch] * shade + low * (3.0 if ch else 2.5) \
            + grain * (1.0 if ch != 2 else 0.9) + brush * 1.15

    # 划痕（浅灰细线）
    scratch = np.zeros((FH, FW), np.float32)
    for _ in range(22):
        x0 = rng.uniform(rx0, rx0 + W)
        y0 = rng.uniform(ry0, ry0 + H)
        ln = rng.uniform(0.08, 0.45) * W
        ang = rng.uniform(-0.35, 0.35) + (math.pi * 0.5 if rng.random() < 0.25 else 0)
        x1 = x0 + math.cos(ang) * ln
        y1 = y0 + math.sin(ang) * ln
        cv2.line(scratch, (int(x0), int(y0)), (int(x1), int(y1)),
                 float(rng.uniform(0.10, 0.34)), int(rng.integers(1, 2)),
                 lineType=cv2.LINE_AA)
    rgb += scratch[:, :, None] * 42.0

    # 外圈倒角金属边（外层 3.2% 高度）：比面板稍亮，保留轮廓台阶
    bevel_w = max(4.0, 0.032 * H)
    inner_poly = np.array([
        (rx0 + c, ry0 + bevel_w), (rx0 + W - c, ry0 + bevel_w),
        (rx0 + W - bevel_w, ry0 + c),
        (rx0 + W - bevel_w, ry0 + H - c),
        (rx0 + W - c, ry0 + H - bevel_w),
        (rx0 + c, ry0 + H - bevel_w),
        (rx0 + bevel_w, ry0 + H - c),
        (rx0 + bevel_w, ry0 + c),
    ], np.float32)
    inner_mask = np.zeros((FH, FW), np.uint8)
    cv2.fillPoly(inner_mask, [np.round(inner_poly).astype(np.int32)], 255,
                 lineType=cv2.LINE_AA)
    rim = (alpha_mask.astype(np.float32) / 255.0) * (1.0 - inner_mask.astype(np.float32) / 255.0)
    rim = cv2.GaussianBlur(rim, (0, 0), 0.5)
    # 边缘金属明暗：左上亮、右下暗
    edge_light = np.clip(1.0 - (0.62 * gx + 0.38 * gy), 0, 1)
    rim_col = 68.0 + 24.0 * edge_light
    for ch in range(3):
        rgb[:, :, ch] = rgb[:, :, ch] * (1 - rim * 0.92) + (rim_col + (4 if ch == 2 else 0)) * rim * 0.92
    # 内侧倒角亮线（顶/左更亮）
    hi = np.zeros((FH, FW), np.float32)
    cv2.polylines(hi, [np.round(inner_poly).astype(np.int32)], True, 1.0,
                  max(1, int(round(0.004 * H))), lineType=cv2.LINE_AA)
    hi = cv2.GaussianBlur(hi, (0, 0), 0.7)
    hi_gain = 30.0 + 34.0 * np.clip(1.0 - (gx + gy) * 0.5, 0, 1)
    rgb += hi[:, :, None] * hi_gain[:, :, None]

    # 面板内凹浅框线（提升层次）
    inset = 0.085 * H
    box = np.array([
        (rx0 + inset + c * 0.3, ry0 + inset),
        (rx0 + W - inset - c * 0.3, ry0 + inset),
        (rx0 + W - inset, ry0 + inset + c * 0.3),
        (rx0 + W - inset, ry0 + H - inset - c * 0.3),
        (rx0 + W - inset - c * 0.3, ry0 + H - inset),
        (rx0 + inset + c * 0.3, ry0 + H - inset),
        (rx0 + inset, ry0 + H - inset - c * 0.3),
        (rx0 + inset, ry0 + inset + c * 0.3),
    ], np.float32)
    seam = np.zeros((FH, FW), np.float32)
    cv2.polylines(seam, [np.round(box).astype(np.int32)], True, 1.0,
                  max(1, int(round(0.003 * H))), lineType=cv2.LINE_AA)
    seam = cv2.GaussianBlur(seam, (0, 0), 0.8)
    rgb -= seam[:, :, None] * 16.0

    # ---------------- 四角螺丝 ----------------
    sr = 0.052 * H
    # ROI 合成螺丝（BGR→RGB）
    for (fx, fy) in ((0.105, 0.165), (0.895, 0.165), (0.895, 0.835), (0.105, 0.835)):
        sx, sy = rx0 + fx * W, ry0 + fy * H
        rr = sr * 1.35
        x0, y0 = max(0, int(sx - rr)), max(0, int(sy - rr))
        x1, y1 = min(FW, int(sx + rr) + 2), min(FH, int(sy + rr) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        _hexagon_screw(patch, sx - x0, sy - y0, sr, rng)
        # 仅替换螺丝圆盘内像素（含沉孔阴影），用掩膜区分（非零即绘制）
        mask_s = (np.max(patch, axis=2) > 0.5).astype(np.float32)
        mask_s = cv2.GaussianBlur(mask_s, (0, 0), 0.6)
        for ch in range(3):
            rgb[y0:y1, x0:x1, ch] = (
                rgb[y0:y1, x0:x1, ch] * (1 - mask_s)
                + patch[:, :, 2 - ch] * mask_s)

    # ---------------- 中央大号白色编号 ----------------
    digit_a, dbrush = _draw_digit_mask(W, H, number, rng)
    da = np.zeros((FH, FW), np.float32)
    da[ry0:ry0 + H, rx0:rx0 + W] = digit_a
    # 编号底影（右下偏移）
    Msh = np.float32([[1, 0, -2.0], [0, 1, -2.0]])
    shadow = cv2.warpAffine(da, Msh, (FW, FH)) * 0.42
    rgb *= (1 - shadow[:, :, None] * 0.65)
    # 白色编号颜色：略带冷灰 + 上下渐变 + 细拉丝
    digit_lum = 190.0 + 18.0 * (1 - np.clip((yy - ry0) / max(H, 1), 0, 1)) \
        + rng.normal(0, 1.1, (FH, FW)).astype(np.float32)
    digit_lum = np.clip(digit_lum, 120, 235)
    for ch, off in enumerate((2.0, 3.0, 6.0)):
        rgb[:, :, ch] = rgb[:, :, ch] * (1 - da) + (digit_lum + off) * da
    # 数字上极轻的做旧暗斑
    smudge = cv2.GaussianBlur(rng.normal(0, 1, (FH, FW)).astype(np.float32), (0, 0), 6.0)
    rgb -= (da * np.clip(smudge, 0, 2) * 8.0)[:, :, None]

    # ---------------- 左右 LED 灯条 + 光晕 ----------------
    glow = np.zeros((FH, FW, 3), np.float32)      # BGR 加色光晕
    led_energy = np.zeros((FH, FW), np.float32)
    bar_len = 0.66 * H
    bar_w = 0.085 * H
    for side_x in (0.088, 0.912):
        cx = rx0 + side_x * W
        cy = ry0 + 0.5 * H
        hw_, hl_ = bar_w * 0.5, bar_len * 0.5
        tip = hw_ * 0.62
        # 外壳（暗色凹槽）
        hw_o, hl_o = hw_ * 1.34, hl_ + hw_ * 0.40
        tip_o = tip * 1.25
        outer = np.array([
            [cx, cy - hl_o], [cx + hw_o, cy - hl_o + tip_o],
            [cx + hw_o, cy + hl_o - tip_o], [cx, cy + hl_o],
            [cx - hw_o, cy + hl_o - tip_o], [cx - hw_o, cy - hl_o + tip_o],
        ], np.float32)
        cv2.fillPoly(rgb, [np.round(outer).astype(np.int32)], (16, 17, 19),
                     lineType=cv2.LINE_AA)
        cv2.polylines(rgb, [np.round(outer).astype(np.int32)], True, (54, 55, 58),
                      max(1, int(round(0.006 * H))), lineType=cv2.LINE_AA)
        # 发光体（六边形灯条）内部渐变
        x0, x1 = int(cx - hw_ - 2), int(cx + hw_ + 3)
        y0, y1 = int(cy - hl_ - 2), int(cy + hl_ + 3)
        x0c, x1c = max(0, x0), min(FW, x1)
        y0c, y1c = max(0, y0), min(FH, y1)
        gx_, gy_ = np.meshgrid(np.arange(x0c, x1c, dtype=np.float32) + 0.5,
                               np.arange(y0c, y1c, dtype=np.float32) + 0.5)
        # 与竖直灯条的距离场（六边形近似：y 两端收尖）
        ty = np.abs(gy_ - cy) / max(hl_, 1.0)
        hw_y = hw_ * np.clip((1.0 - ty) / (hw_ * 0.62 / max(hl_, 1.0)), 0.0, 1.0)
        hw_y = np.where(ty <= 1.0, hw_y, 0.0)
        inside = np.clip((hw_y - np.abs(gx_ - cx)) / 1.6 + 0.5, 0.0, 1.0) \
            * np.clip((1.0 - ty) * hl_ / 1.6 + 0.5, 0.0, 1.0)
        # 6 颗灯珠的亮度调制 + 中心亮带
        bead = np.zeros_like(gx_)
        for b in range(6):
            by = cy + ((-0.5 + (b + 0.5) / 6.0) * bar_len * 0.86)
            bead += np.exp(-((gy_ - by) ** 2) / (2.0 * (bar_len * 0.055) ** 2))
        core = np.exp(-((gx_ - cx) ** 2) / (2.0 * (hw_ * 0.32) ** 2))
        intensity = np.clip(0.42 + 0.62 * bead + 0.42 * core, 0.0, 1.45) * inside
        # 颜色：高温白黄 → 橙红边
        cc = np.array(pal["led_core"], np.float32)
        cm = np.array(pal["led_mid"], np.float32)
        ce = np.array(pal["led_edge"], np.float32)
        t = np.clip(intensity / 1.15, 0, 1)[..., None]
        # 中心偏白、外缘偏橙红
        edge_mix = np.clip(np.abs(gx_ - cx) / max(hw_, 1.0), 0, 1)[..., None]
        col = cc * (0.30 + 0.70 * t) + cm * (0.70 - 0.35 * edge_mix) \
            - ce * (0.0 * t)
        col = np.clip(col, 0, 255)
        # 合成进 rgb（非线性的高亮：直接替换灯条区域）
        a_led = np.clip(inside, 0, 1)[..., None]
        rgb[y0c:y1c, x0c:x1c, :] = rgb[y0c:y1c, x0c:x1c, :] * (1 - a_led) \
            + col * 0.98 * a_led
        led_energy[y0c:y1c, x0c:x1c] += intensity
        # 面板上的光斑（灯条周围反射）
        _ = hw_

    # 光晕：两档高斯（在 1/4 分辨率上模糊再放大，显著降低大核高斯开销）
    halo_col = np.array(pal["halo"], np.float32)      # RGB
    ds = 4
    small_e = cv2.resize(led_energy, (max(2, FW // ds), max(2, FH // ds)),
                         interpolation=cv2.INTER_AREA)
    e_s = cv2.GaussianBlur(small_e, (0, 0), max(0.8, 0.030 * H / ds))
    e_b = cv2.GaussianBlur(small_e, (0, 0), max(2.0, 0.085 * H / ds))
    e_small = cv2.resize(e_s, (FW, FH), interpolation=cv2.INTER_LINEAR)
    e_big = cv2.resize(e_b, (FW, FH), interpolation=cv2.INTER_LINEAR)
    halo = (0.62 * e_small + 0.78 * e_big)
    add_rgb = np.clip(halo, 0, 1.9)[..., None] * halo_col[None, None, :] * 0.62
    rgb += add_rgb
    # 独立加色层（BGR 顺序）
    glow[:, :, 0] = add_rgb[:, :, 2]
    glow[:, :, 1] = add_rgb[:, :, 1]
    glow[:, :, 2] = add_rgb[:, :, 0]

    # 面板边缘轻微暗角
    vig = 1.0 - 0.16 * ((np.clip(np.abs(gx * 2 - 1), 0, 1) ** 3
                         + np.clip(np.abs(gy * 2 - 1), 0, 1) ** 3) * 0.5)
    rgb *= vig[:, :, None]

    # 轻度色调整理（避免过饱和）
    rgb = np.clip(rgb, 0, 255)
    bgr = rgb[:, :, ::-1].copy()
    alpha8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    bgra = np.dstack([bgr, alpha8.astype(np.float32)]) if False else \
        np.dstack([bgr.astype(np.uint8), alpha8])
    return {"bgra": np.ascontiguousarray(bgra), "glow": np.ascontiguousarray(glow),
            "W": W, "H": H, "FW": FW, "FH": FH, "pad_x": pad_x, "pad_y": pad_y,
            "aspect": float(aspect), "team": team,
            "number": int(number), "levels": {}}


def get_texture(team: str = "red", number: int = 1, aspect: float = 2.57,
                seed: int = 0) -> dict:
    """取（或生成）装甲板纹理（带缓存；宽高比按 0.2 步长分档避免逐帧重生成）。"""
    aspect = float(np.clip(round(float(aspect) * 5.0) / 5.0, 1.2, 3.0))
    key = (str(team), int(number), round(aspect, 2), int(seed))
    tex = _CACHE.get(key)
    if tex is None:
        tex = _make_texture(key[0], key[1], key[2], key[3])
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = tex
    return tex


def plate_aspect(quad: np.ndarray) -> float:
    """由四边形近似估计板宽高比（用于匹配贴图比例）。"""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    e = np.roll(q, -1, axis=0) - q
    w = 0.5 * (float(np.hypot(*e[0])) + float(np.hypot(*e[2])))
    h = 0.5 * (float(np.hypot(*e[1])) + float(np.hypot(*e[3])))
    return float(np.clip(w / max(h, 1e-6), 0.8, 4.0))


def _texture_level(tex: dict, want_w: int):
    """取宽度接近 ``want_w`` 的降采样贴图（加速小目标透视贴图）。"""
    full_w = tex["FW"]
    lv = tex["levels"]
    if want_w >= full_w:
        return tex["bgra"], tex["glow"], full_w, tex["FH"]
    # 归到 2 的幂档：96/160/256/384/512/768
    ladder = [96, 160, 256, 384, 512, 768, 1024]
    tw = min(ladder, key=lambda v: abs(v - want_w))
    key = tw
    if key not in lv:
        b = tex["bgra"]
        g = tex["glow"]
        fh, fw = b.shape[:2]
        th = max(8, int(round(fh * tw / float(fw))))
        bd = cv2.resize(b, (tw, th), interpolation=cv2.INTER_AREA)
        gd = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
        lv[key] = (np.ascontiguousarray(bd), np.ascontiguousarray(gd), tw, th)
    return lv[key]


def draw_plate(canvas: np.ndarray, quad: np.ndarray, idx: Optional[int] = None,
               team: str = "red", seed: int = 0, glow_gain: float = 0.95) -> bool:
    """把写实装甲板按透视贴到 canvas（BGR uint8）的 quad 位置。

    quad 顺序：左下、右下、右上、左上（与 PnP 物点一致）。
    """
    if cv2 is None:                                     # pragma: no cover
        return False
    q = np.asarray(quad, np.float64).reshape(4, 2)
    if not np.all(np.isfinite(q)):
        return False
    # 输入角点可能为顺时针或逆时针（仿真/检测两种约定）；按图像几何统一为
    # 左上、右上、右下、左下，保证贴图/数字始终正立
    sv = q[:, 0] + q[:, 1]
    dv = q[:, 0] - q[:, 1]
    q = np.array([q[int(np.argmin(sv))], q[int(np.argmax(dv))],
                  q[int(np.argmax(sv))], q[int(np.argmin(dv))]], np.float64)
    number = 1 if idx is None else int(idx) + 1
    # 物理板宽高比固定（透视压缩由四边形体现，不用投影后的宽高比去拉伸贴图）
    asp = 2.57
    tex = get_texture(team, number, asp, seed)
    FW, FH = tex["FW"], tex["FH"]
    k = float(FW) / float(tex["W"])
    ctr = q.mean(axis=0)
    qe = ctr[None, :] + (q - ctr[None, :]) * k
    x0 = int(math.floor(qe[:, 0].min())) - 2
    y0 = int(math.floor(qe[:, 1].min())) - 2
    x1 = int(math.ceil(qe[:, 0].max())) + 2
    y1 = int(math.ceil(qe[:, 1].max())) + 2
    ch, cw = canvas.shape[:2]
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(cw, x1), min(ch, y1)
    if x1c <= x0c or y1c <= y0c:
        return False
    rw, rh = x1c - x0c, y1c - y0c
    small = max(q[:, 0].max() - q[:, 0].min(),
                q[:, 1].max() - q[:, 1].min()) < 260
    ss = 2 if small else 1
    # 目标贴图分辨率 ≈ 输出像素的 2 倍（小目标超采样），避免每帧全尺寸重采样
    want_w = int(max(rw, rh) * ss * 2.4)
    bglevel, glevel, lw, lh = _texture_level(tex, want_w)
    src = np.float32([[0, 0], [lw, 0], [lw, lh], [0, lh]])
    dst = np.float32([qe[0] - [x0c, y0c], qe[1] - [x0c, y0c],
                      qe[2] - [x0c, y0c], qe[3] - [x0c, y0c]])
    if ss == 2:
        Ms = cv2.getPerspectiveTransform(src, dst * 2.0)
        wb = cv2.warpPerspective(bglevel, Ms, (rw * 2, rh * 2),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        wg = cv2.warpPerspective(glevel, Ms, (rw * 2, rh * 2),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        wb = cv2.resize(wb, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
        wg = cv2.resize(wg, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        Mh = cv2.getPerspectiveTransform(src, dst)
        wb = cv2.warpPerspective(bglevel, Mh, (rw, rh), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
        wg = cv2.warpPerspective(glevel, Mh, (rw, rh), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    a = wb[:, :, 3:4] / 255.0
    roi = canvas[y0c:y1c, x0c:x1c].astype(np.float32)
    out = roi * (1.0 - a) + wb[:, :, :3] * a + wg * float(glow_gain)
    canvas[y0c:y1c, x0c:x1c] = np.clip(out, 0, 255).astype(np.uint8)
    return True


def render_texture_png(team: str = "red", number: int = 1, aspect: float = 2.57,
                       kind: str = "surface", seed: int = 0) -> Optional[bytes]:
    """导出 PNG 字节：供 3D 视图书写 / 相机 2D 视图贴图 / 预览。

    kind = ``surface``（不透明合成到深色底的 RGB 贴图，3D 用）
           ``emissive``（发光部件自发光贴图，3D 用）
           ``rgba``（透明背景 + 光晕 alpha，2D 相机视图贴图用）
    """
    if cv2 is None:                                     # pragma: no cover
        return None
    tex = get_texture(team, number, aspect, seed)
    bgr = tex["bgra"][:, :, :3].astype(np.float32)
    a = tex["bgra"][:, :, 3].astype(np.float32)[:, :, None] / 255.0
    glow = tex["glow"].astype(np.float32)
    if kind == "emissive":
        lum = (0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2])
        bright = np.clip((lum - 120.0) / 100.0, 0.0, 1.0)[:, :, None]
        out = np.clip(bgr * bright * 0.9 + glow * 1.4, 0, 255)
        ok, buf = cv2.imencode(".png", out.astype(np.uint8))
    elif kind == "rgba":
        gm = np.max(glow, axis=2, keepdims=True)
        a_glow = np.clip(gm / 120.0, 0.0, 1.0)
        a_fin = np.clip(np.maximum(a, a_glow), 0.0, 1.0)
        dark_bg = np.array([22.0, 24.0, 27.0], np.float32)
        rgb = (bgr * a + glow + dark_bg[None, None, :] * (1 - a)) \
            / np.maximum(a_fin, 0.03)
        bgra = np.dstack([np.clip(rgb, 0, 255), a_fin * 255.0]).astype(np.uint8)
        ok, buf = cv2.imencode(".png", bgra)
    else:
        bg = np.array([22.0, 24.0, 27.0], np.float32)      # BGR
        out = bgr * a + bg[None, None, :] * (1 - a) + glow * 0.95
        ok, buf = cv2.imencode(".png", np.clip(out, 0, 255).astype(np.uint8))
    return buf.tobytes() if ok else None
