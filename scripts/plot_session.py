#!/usr/bin/env python3
"""跟随测试结束后，把 trace 画成两张时序图保存到桌面（纯 Pillow，不依赖 matplotlib）。

图 1：yaw / pitch —— 主机实际下发（tx_yaw/tx_pitch，经限幅/低通/死区） vs C 板反馈
      （state_yaw/state_pitch）；浅蓝虚线为限幅前目标（cmd_yaw/pitch_cmd，仅参考），
      灰为视觉原始测量 raw；附 跟随误差(实际下发 - state)；
      若 yaw 实际下发与反馈中位偏差 >2° 给出“疑似未进自瞄模式”告警。
图 2：每帧 dets / 1 s 检出比例；仿真发弹累计（出膛/命中/未中）；仿真命中率累计
      （hit_touch / 已到弹，附 hit_strict 虚线）。
图 3：预测分离指标 —— 旋转预测（spin：自转残差相位拟合/短窗斜率）与 移动预测（move：靶心
      低带宽漂移 + 距离速率）各自的提前量曲线、回溯预测误差曲线与统计（RMS / p50 / p95）。

用法： python3 scripts/plot_session.py --trace /tmp/bruce_follow_*.jsonl \
          --out-dir ~/桌面 --label follow_20261222_203746
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- 颜色 / 字体
C_CMD = (37, 99, 235)       # 主机实际下发
C_CMD_PRE = (147, 197, 253) # 限幅前目标（参考，虚线）
C_STATE = (220, 38, 38)     # C 板反馈
C_RAW = (148, 163, 184)     # 视觉测量
C_ERR_Y = (37, 99, 235)
C_ERR_P = (124, 58, 237)
C_DET = (100, 116, 139)
C_ROLL = (13, 148, 136)
C_SHOT = (37, 99, 235)
C_HIT = (22, 163, 74)
C_MISS = (220, 38, 38)
C_STRICT = (202, 138, 4)
C_GRID = (226, 232, 240)
C_AXIS = (71, 85, 105)
C_TEXT = (15, 23, 42)
C_DIM = (100, 116, 139)
C_HOLD = (254, 243, 199)
BG = (255, 255, 255)

_FONT_CANDIDATES = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ("/Library/Fonts/Arial Unicode.ttf", 0),
]
_FONT_CACHE = {}


def get_font(size: int) -> ImageFont.FreeTypeFont:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for path, idx in _FONT_CANDIDATES:
        if not os.path.exists(path):
            continue
        try:
            f = ImageFont.truetype(path, size, index=idx)
            _FONT_CACHE[size] = f
            return f
        except Exception:
            continue
    f = ImageFont.load_default()
    _FONT_CACHE[size] = f
    return f


# ---------------------------------------------------------------- 数据读取
def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def load_trace(path: str):
    meta = {}
    frames = []
    shots = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            typ = d.get("type")
            if typ == "meta":
                meta = d
            elif typ == "frame":
                frames.append(d)
            elif typ == "shot":
                shots.append(d)
    return meta, frames, shots


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def col(frames, key):
    out = []
    for r in frames:
        v = _num(r.get(key))
        if v is None and key in ("yaw_cmd", "pitch_cmd", "state_yaw", "state_pitch"):
            out.append(None)
        else:
            out.append(v)
    return out


def nice_step(span: float, target: int = 6) -> float:
    if span <= 0 or not math.isfinite(span):
        return 1.0
    raw = span / max(1, target)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= m * mag:
            return m * mag
    return 10.0 * mag


def fmt_val(v: float, nd: int) -> str:
    if abs(v) < 1e-12:
        v = 0.0
    s = f"{v:.{nd}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def text_size(draw, txt, font):
    try:
        b = draw.textbbox((0, 0), txt, font=font)
        return b[2] - b[0], b[3] - b[1]
    except Exception:
        return draw.textsize(txt, font=font)


def draw_dashed(draw, pts, color, width=2, dash=10, gap=6):
    if len(pts) < 2:
        return
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg <= 0:
            continue
        ux, uy = (x1 - x0) / seg, (y1 - y0) / seg
        pos = 0.0
        while pos < seg:
            a = pos
            b = min(seg, pos + dash)
            draw.line([(x0 + ux * a, y0 + uy * a), (x0 + ux * b, y0 + uy * b)],
                      fill=color, width=width)
            pos += dash + gap


def make_segments(xs, ys):
    """把含 None/NaN 的序列切成连续线段（每段 [(x,y),...]）。"""
    segs = []
    cur = []
    for x, y in zip(xs, ys):
        if x is None or y is None or not math.isfinite(x) or not math.isfinite(y):
            if len(cur) >= 2:
                segs.append(cur)
            cur = []
        else:
            cur.append((x, y))
    if len(cur) >= 2:
        segs.append(cur)
    return segs


class Panel:
    """一个坐标面板：数据区 (left, top, right, bottom)，支持右轴与图例。"""

    def __init__(self, draw, left, top, right, bottom, xlim, ylim, title,
                 ylabel="", y2lim=None, y2label="", xticks=True, y_nd=1, y2_nd=0,
                 time_ticks=None):
        self.d = draw
        self.L, self.T, self.R, self.B = left, top, right, bottom
        self.x0, self.x1 = float(xlim[0]), float(xlim[1])
        self.y0, self.y1 = float(ylim[0]), float(ylim[1])
        self.y2lim = y2lim
        self.y_nd, self.y2_nd = y_nd, y2_nd
        self.legend = []
        self._setup_locked = False
        self.xticks = xticks
        self.time_ticks = time_ticks

    def sx(self, x):
        return self.L + (x - self.x0) / max(1e-9, self.x1 - self.x0) * (self.R - self.L)

    def sy(self, y, axis=1):
        if axis == 2 and self.y2lim is not None:
            a, b = self.y2lim
            return self.B - (y - a) / max(1e-9, b - a) * (self.B - self.T)
        return self.B - (y - self.y0) / max(1e-9, self.y1 - self.y0) * (self.B - self.T)

    def shade(self, t0, t1, color=C_HOLD, alpha=150):
        if t1 <= t0:
            return
        a = max(self.x0, t0)
        b = min(self.x1, t1)
        if b <= a:
            return
        xa, xb = self.sx(a), self.sx(b)
        self.d.rectangle([xa, self.T, xb, self.B], fill=color + (alpha,))

    def hline(self, y, color=(148, 163, 184), width=1, dash=None, axis=1):
        yy = self.sy(y, axis)
        if dash:
            draw_dashed(self.d, [(self.L, yy), (self.R, yy)], color, width, dash, dash // 2)
        else:
            self.d.line([(self.L, yy), (self.R, yy)], fill=color, width=width)

    def line(self, xs, ys, color, width=3, label=None, dash=False, axis=1, step=False):
        pts = []
        for x, y in zip(xs, ys):
            if x is None or y is None:
                if len(pts) >= 2:
                    self._stroke(pts, color, width, dash)
                pts = []
            else:
                px, py = self.sx(x), self.sy(y, axis)
                if step and pts:
                    pts.append((px, pts[-1][1]))
                pts.append((px, py))
        if len(pts) >= 2:
            self._stroke(pts, color, width, dash)
        if label:
            self.legend.append((label, color, dash, width))

    def _stroke(self, pts, color, width, dash):
        if dash:
            draw_dashed(self.d, pts, color, width)
        else:
            try:
                self.d.line(pts, fill=color, width=width, joint="curve")
            except TypeError:
                self.d.line(pts, fill=color, width=width)

    def dots(self, xs, ys, color, r=4, axis=1):
        for x, y in zip(xs, ys):
            if x is None or y is None:
                continue
            px, py = self.sx(x), self.sy(y, axis)
            self.d.ellipse([px - r, py - r, px + r, py + r], fill=color)

    def vmarks(self, xs, y0, y1, color, width=1, axis=1):
        for x in xs:
            if x is None:
                continue
            px = self.sx(x)
            self.d.line([(px, self.sy(y0, axis)), (px, self.sy(y1, axis))],
                        fill=color, width=width)

    def add_legend_item(self, label, color, dash=False, width=3):
        self.legend.append((label, color, dash, width))

    def setup(self, title, ylabel="", y2label=""):
        d = self.d
        # 外框 + 网格
        d.rectangle([self.L, self.T, self.R, self.B], outline=C_AXIS, width=2)
        # X ticks
        span = self.x1 - self.x0
        xt = self.time_ticks
        if xt is None:
            cand = [0.5, 1, 2, 5, 10, 15, 20, 30, 60, 120, 300]
            step = next((s for s in cand if span / s <= 9), 600)
            xt = []
            v = math.ceil(self.x0 / step) * step
            while v <= self.x1 + 1e-9:
                xt.append(round(v, 6))
                v += step
        for v in xt:
            if v < self.x0 - 1e-9 or v > self.x1 + 1e-9:
                continue
            px = self.sx(v)
            d.line([(px, self.T), (px, self.B)], fill=C_GRID, width=1)
            if self.xticks:
                s = fmt_val(v, 1)
                w, h = text_size(d, s, get_font(18))
                d.text((px - w / 2, self.B + 6), s, fill=C_AXIS, font=get_font(18))
        # Y ticks (left)
        yspan = self.y1 - self.y0
        step = nice_step(yspan, 5)
        if self.y_nd == 0 and step < 1.0:
            step = 1.0
        v = math.ceil((self.y0 - 1e-12) / step) * step
        while v <= self.y1 + step * 1e-6:
            if v >= self.y0 - 1e-9:
                py = self.sy(v)
                d.line([(self.L, py), (self.R, py)], fill=C_GRID, width=1)
                s = fmt_val(v, self.y_nd)
                w, h = text_size(d, s, get_font(18))
                d.text((self.L - 8 - w, py - h / 2 - 2), s, fill=C_AXIS, font=get_font(18))
            v += step
        # Y ticks (right)
        if self.y2lim is not None:
            a, b = self.y2lim
            step2 = nice_step(b - a, 5)
            v = math.ceil((a - 1e-12) / step2) * step2
            while v <= b + step2 * 1e-6:
                if v >= a - 1e-9:
                    py = self.sy(v, 2)
                    s = fmt_val(v, self.y2_nd)
                    w, h = text_size(d, s, get_font(18))
                    d.text((self.R + 8, py - h / 2 - 2), s, fill=C_ROLL, font=get_font(18))
                v += step2
        # 标题（面板左上方）
        d.text((self.L, self.T - 40), title, fill=C_TEXT, font=get_font(24))
        # 轴标签
        if ylabel:
            f = get_font(19)
            tmp = Image.new("RGBA", (240, 30), (0, 0, 0, 0))
            td = ImageDraw.Draw(tmp)
            td.text((0, 0), ylabel, fill=C_AXIS, font=f)
            bb = td.textbbox((0, 0), ylabel, font=f)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tmp = tmp.crop((0, 0, tw + 2, th + 8)).rotate(90, expand=True)
            self._pasted = True
            return tmp, (16, (self.T + self.B) / 2 - tw / 2)
        return None, None

    def finish_axes(self, ylabels_img=None):
        d = self.d
        if ylabels_img is not None:
            for im, pos in ylabels_img:
                if im is not None:
                    self._imgs.append((im, pos))
        # 图例
        if self.legend:
            f = get_font(19)
            items = []
            total_w = 0
            hrow = 28
            for label, color, dash, width in self.legend:
                tw, _ = text_size(d, label, f)
                total_w = max(total_w, 44 + tw)
                items.append((label, color, dash, width, tw))
            box_w = total_w + 26
            box_h = hrow * len(items) + 14
            bx = self.L + 12
            by = self.T + 10
            d.rectangle([bx, by, bx + box_w, by + box_h], fill=(255, 255, 255, 232),
                        outline=(203, 213, 225), width=1)
            for i, (label, color, dash, width, tw) in enumerate(items):
                yy = by + 7 + i * hrow + 10
                if dash:
                    draw_dashed(d, [(bx + 10, yy), (bx + 38, yy)], color, width, 8, 5)
                else:
                    d.line([(bx + 10, yy), (bx + 38, yy)], fill=color, width=width)
                d.text((bx + 46, yy - 13), label, fill=C_TEXT, font=f)


class Figure:
    def __init__(self, width=1800, height=1500):
        self.W, self.H = width, height
        self.img = Image.new("RGB", (width, height), BG)
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        self.left, self.right = 108, width - 86

    def header(self, title, subtitle):
        d = self.draw
        d.text((44, 24), title, fill=C_TEXT, font=get_font(34))
        d.text((46, 74), subtitle, fill=C_DIM, font=get_font(20))

    def footer(self, text):
        d = self.draw
        d.text((46, self.H - 68), text, fill=C_DIM, font=get_font(18))

    def footer_bottom(self, text):
        d = self.draw
        d.text((46, self.H - 34), text, fill=C_DIM, font=get_font(17))

    def save(self, path):
        self.img.save(path, "PNG", optimize=True)


def _draw_panel(fig, top, height, xlim, ylim, title, ylabel="", y2lim=None, y2label="",
                y_nd=1, y2_nd=0, time_ticks=None, reserve_right=False):
    right = fig.W - (86 if y2lim is None and not reserve_right else 110)
    p = Panel(fig.draw, fig.left, top, right, top + height, xlim, ylim, title,
              ylabel=ylabel, y2lim=y2lim, y2label=y2label, y_nd=y_nd, y2_nd=y2_nd,
              time_ticks=time_ticks)
    yimg, ypos = p.setup(title, ylabel, y2label)
    return p


def _finish_panel(fig, p, ylabel_img=None):
    # 左侧竖排轴标签：直接旋转文字贴图
    if ylabel_img:
        im, pos = ylabel_img
        # rotate 后的图：坐标以 data 区计算
        fig.img.paste(im, (14, int((p.T + p.B) / 2 - im.size[1] / 2)), im)
    if p.y2lim is not None and p._y2label:
        fig._pending_y2 = (get_font(19), p)
    p.finish_axes(None)


def _panel_with_ylabel(fig, top, height, xlim, ylim, title, ylabel="", y2lim=None,
                       y2label="", y_nd=1, y2_nd=0):
    p = _draw_panel(fig, top, height, xlim, ylim, title, ylabel, y2lim, y2label,
                    y_nd, y2_nd)
    if ylabel:
        f = get_font(19)
        tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        tw = int(f.getlength(ylabel)) + 12
        th = 30
        tmp = Image.new("RGBA", (tw + 8, th + 6), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        td.text((2, 2), ylabel, fill=C_AXIS, font=f)
        rot = tmp.rotate(90, expand=True)
        return p, rot
    return p, None


def _paint_ylabel(fig, p, rot):
    if rot is not None:
        fig.img.paste(rot, (14, int((p.T + p.B) / 2 - rot.size[1] / 2)), rot)


def roll_true(windows, t, mask, span=1.0):
    """以每个时间点为右端点的 1 s 窗口内 True 的比例。"""
    xs, ys = [], []
    j = 0
    ones = 0
    n = len(t)
    for i in range(n):
        if mask[i]:
            ones += 1
        while j <= i and t[j] < t[i] - span:
            if mask[j]:
                ones -= 1
            j += 1
        cnt = i - j + 1
        xs.append(t[i])
        ys.append(100.0 * ones / cnt if cnt > 0 else None)
    return xs, ys


def merge_true_intervals(t, flags, min_len=1):
    out = []
    n = len(t)
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flags[j + 1]:
            j += 1
        if j - i + 1 >= min_len:
            out.append((t[i], t[j]))
        i = j + 1
    return out


# ---------------------------------------------------------------- 图 1：yaw / pitch
def plot_yaw_pitch(meta, frames, out_path, label, unit="rad"):
    if not frames:
        raise RuntimeError("trace 没有 frame 行，无法绘制")
    if unit not in ("deg", "rad"):
        raise ValueError(f"angle unit must be 'deg' or 'rad', got {unit!r}")
    rad_mode = unit == "rad"
    u_sym = "rad" if rad_mode else "°"
    k = (math.pi / 180.0) if rad_mode else 1.0
    period = (2.0 * math.pi) if rad_mode else 360.0
    half = math.pi if rad_mode else 180.0
    nd = 3 if rad_mode else 2

    def wrap(a: float) -> float:
        return (a + half) % period - half

    t = [_num(r.get("t")) for r in frames]
    # 去掉 t 为 None 的帧
    frames2 = [r for r, x in zip(frames, t) if x is not None]
    frames = frames2
    t = [x for x in t if x is not None]
    T = max(t) if t else 1.0

    def col_u(key):
        # trace 内角度均为度；rad 模式下统一换算成弧度
        return [None if v is None else v * k for v in col(frames, key)]

    cmd_y = col_u("yaw_cmd")
    state_y = col_u("state_yaw")
    raw_y = col_u("yaw_raw")
    cmd_p = col_u("pitch_cmd")
    state_p = col_u("state_pitch")
    raw_p = col_u("pitch_raw")
    tx_y = col_u("tx_yaw")
    tx_p = col_u("tx_pitch")
    has_tx = (any(v is not None for v in tx_y) and any(v is not None for v in tx_p))
    sent_y = tx_y if has_tx else cmd_y
    sent_p = tx_p if has_tx else cmd_p
    hold = [bool(r.get("hold")) for r in frames]

    # 2026-12-25：pitch 实际下发若长期停在限幅端点（+23°/−14°，host pitch_limits），
    # tx−反馈 反映的是限幅饱和而不是瞄准跟踪误差；实测（视觉残差 pitch_raw−state_pitch）
    # 并没有稳态误差。此时 pitch 误差改按 视觉目标−C板反馈 计，并在图中注明，不再误报稳态误差。
    def _pitch_clamp_artifact():
        # 注意 sent_p/raw_p/state_p 已按显示单位换算（rad 模式 ×π/180），阈值需同乘 k
        lim_hi, lim_lo, tol_sat, tol_dd = 23.0 * k, -14.0 * k, 0.05 * k, 3.0 * k
        v = [x for x in sent_p if x is not None]
        if len(v) < 20:
            return False
        sat = sum(1 for x in v
                  if abs(x - lim_hi) < tol_sat or abs(x - lim_lo) < tol_sat) / len(v)
        dd = sorted(abs(a_ - b_) for a_, b_ in zip(raw_p, state_p)
                    if a_ is not None and b_ is not None)
        if len(dd) < 20:
            return False
        return sat > 0.6 and dd[len(dd) // 2] < tol_dd
    pitch_clamped = bool(_pitch_clamp_artifact())

    def lim(*cols, default=((-0.02, 0.02) if rad_mode else (-1.0, 1.0)),
            pad=0.08, symmetric=False):
        vals = [v for c in cols for v in c if v is not None]
        if not vals:
            return default
        lo, hi = min(vals), max(vals)
        if symmetric:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        min_span = 0.035 if rad_mode else 0.2
        if hi - lo < min_span:
            mid = (hi + lo) / 2
            lo, hi = mid - min_span / 2, mid + min_span / 2
        sp = (hi - lo) * pad
        return (lo - sp, hi + sp)

    fig = Figure(1800, 1560)
    meta_s = meta.get("started_iso") or meta.get("session_id") or ""
    fig.header("跟随时序 ①：yaw / pitch —— 主机下发 vs C 板反馈"
               + ("（弧度 rad）" if rad_mode else ""),
               f"{label}   时长 {T:.1f} s   帧数 {len(frames)}   "
               + ("蓝实线=实际下发 tx，浅蓝虚线=限幅前目标 cmd，灰=视觉 raw，红=C板反馈 state；黄底=丢检保持(hold)"
                  if has_tx else
                  "蓝=主机下发 cmd，红=C板反馈 state，灰=视觉 raw；黄底=丢检保持(hold)（trace 无 tx 字段）")
               + (f"   ｜ 纵轴单位 {u_sym}（deg×π/180）" if rad_mode else ""))

    # 面板几何
    p1_top, h1 = 150, 360
    p2_top = p1_top + h1 + 86
    p3_top = p2_top + h1 + 86
    h3 = 300
    xlim = (0.0, T + max(0.2, T * 0.005))
    hold_int = merge_true_intervals(t, hold, min_len=2)

    y_nd_ang = 2 if rad_mode else 1
    y_nd_err = 3 if rad_mode else 2

    # --- Yaw
    p1, rot1 = _panel_with_ylabel(fig, p1_top, h1, xlim,
                                  lim(sent_y, cmd_y, state_y, raw_y),
                                  "Yaw：主机下发 vs C 板反馈",
                                  f"角度 ({u_sym})", y_nd=y_nd_ang)
    for a, b in hold_int:
        p1.shade(a, b)
    p1.line(t, raw_y, C_RAW, 2, "视觉测量 yaw_raw")
    if has_tx:
        p1.line(t, cmd_y, C_CMD_PRE, 2, "限幅前目标 yaw_cmd", dash=True)
    p1.line(t, sent_y, C_CMD, 3, "实际下发 tx_yaw" if has_tx else "主机下发 yaw_cmd")
    p1.line(t, state_y, C_STATE, 3, "C板反馈 state_yaw")

    # --- Pitch
    p2, rot2 = _panel_with_ylabel(fig, p2_top, h1, xlim,
                                  lim(sent_p, cmd_p, state_p, raw_p),
                                  "Pitch：主机下发 vs C 板反馈",
                                  f"角度 ({u_sym})", y_nd=y_nd_ang)
    for a, b in hold_int:
        p2.shade(a, b)
    p2.line(t, raw_p, C_RAW, 2, "视觉测量 pitch_raw")
    if has_tx:
        p2.line(t, cmd_p, C_CMD_PRE, 2, "限幅前目标 pitch_cmd", dash=True)
    p2.line(t, sent_p, C_CMD, 3, "实际下发 tx_pitch" if has_tx else "主机下发 pitch_cmd")
    p2.line(t, state_p, C_STATE, 3, "C板反馈 state_pitch")
    if pitch_clamped:
        p2.line(t, raw_p, C_HIT, 1, "pitch_raw（视觉瞄准目标，与 state 对比）")

    # --- 误差（实际下发 − 反馈）
    err_y = []
    err_p = []
    for cy_, sy_, cp_, sp_, rp_ in zip(sent_y, state_y, sent_p, state_p, raw_p):
        err_y.append(wrap(cy_ - sy_) if (cy_ is not None and sy_ is not None) else None)
        if pitch_clamped:
            err_p.append((rp_ - sp_) if (rp_ is not None and sp_ is not None) else None)
        else:
            err_p.append((cp_ - sp_) if (cp_ is not None and sp_ is not None) else None)
    err_title = ("跟随误差：yaw=实际下发−反馈；pitch=视觉残差 pitch_raw−state_pitch（tx 限幅饱和）"
                 if pitch_clamped else
                 ("跟随误差：实际下发 − C 板反馈" if has_tx
                  else "跟随误差：主机下发 − C 板反馈"))
    p3, rot3 = _panel_with_ylabel(fig, p3_top, h3, xlim, lim(err_y, err_p, symmetric=True),
                                  err_title, f"误差 ({u_sym})", y_nd=y_nd_err)
    for a, b in hold_int:
        p3.shade(a, b)
    p3.hline(0.0, color=(148, 163, 184), width=1)
    p3.line(t, err_y, C_ERR_Y, 2, "yaw 误差")
    p3.line(t, err_p, C_ERR_P, 2, "pitch 误差（视觉残差）" if pitch_clamped else "pitch 误差")

    # 粘贴竖排 y 标签 + 图例
    _paint_ylabel(fig, p1, rot1)
    _paint_ylabel(fig, p2, rot2)
    _paint_ylabel(fig, p3, rot3)
    p1.finish_axes()
    p2.finish_axes()
    p3.finish_axes()

    def stats(errs, sig=None):
        v = [e for e in errs if e is not None]
        if not v:
            return "无数据"
        a = sorted(abs(x) for x in v)
        p50 = a[len(a) // 2]
        p95 = a[min(len(a) - 1, int(round(0.95 * (len(a) - 1))))]
        mx = a[-1]
        return (f"|err| p50 {p50:.{nd}f}{u_sym} / p95 {p95:.{nd}f}{u_sym} / "
                f"max {mx:.{nd}f}{u_sym}")

    def med(v):
        s = sorted(v)
        return s[len(s) // 2] if s else None

    def max_step(vals, signed=True):
        out = 0.0
        for i in range(1, len(vals)):
            a, b = vals[i - 1], vals[i]
            if a is None or b is None:
                continue
            if t[i] is None or t[i - 1] is None or not (0.0 < t[i] - t[i - 1] <= 0.05):
                continue
            d = wrap(b - a) if signed else (b - a)
            out = max(out, abs(d))
        return out

    yv = [e for e in err_y if e is not None]
    pv = [e for e in err_p if e is not None]
    ym = med([abs(x) for x in yv])
    pm = med([abs(x) for x in pv])
    err_src = ("实际下发−反馈" if has_tx else "cmd−反馈")
    if pitch_clamped:
        err_src = "yaw 实际下发−反馈；pitch 视觉目标−反馈（tx 限幅饱和）"
    fig.footer(f"yaw: {stats(err_y)}    ｜    pitch: {stats(err_p)}    ｜    "
               f"误差={err_src}（含通信/执行滞后）")
    if pitch_clamped:
        fig.draw.text((46, fig.H - 104),
                      "注意：本轮 tx_pitch 长期停在限幅端点（+23°/−14° 饱和），tx−反馈差值是限幅假象，"
                      "并非实测稳态误差；pitch 误差改按 视觉目标 pitch_raw−C板反馈（实测瞄准残差）计算。",
                      fill=(190, 60, 20), font=get_font(17))
    warn = None
    thr = (math.radians(2.0) if rad_mode else 2.0)
    if len(yv) >= 20 and ym is not None and ym > thr:
        warn = (f"⚠ 自瞄模式疑似未生效：yaw 实际下发与 C 板反馈中位偏差 {ym:.{nd}f}{u_sym}"
                f"（pitch {pm:.{nd}f}{u_sym}）；请确认左拨杆上档/小陀螺——此时反馈不是对下发的响应")
    elif len(pv) >= 20 and pm is not None and pm > thr:
        warn = (f"⚠ 自瞄模式疑似未生效：pitch 实际下发与 C 板反馈中位偏差 {pm:.{nd}f}{u_sym}"
                f"；请确认左拨杆上档/小陀螺")
    if warn:
        fig.draw.text((46, fig.H - 106), warn, fill=(190, 60, 20), font=get_font(19))
    if has_tx:
        step_txt = (f"{math.radians(1.4):.4f} rad/帧" if rad_mode else "1.4°/帧")
        note = (f"实际下发单帧最大步：yaw {max_step(tx_y, True):.{nd}f}{u_sym}  "
                f"pitch {max_step(tx_p, False):.{nd}f}{u_sym}（60Hz 限幅 {step_txt}；pitch 另经 τ 低通）")
        fig.footer_bottom(note)
    fig.save(out_path)


# ---------------------------------------------------------------- 图 2：dets / 仿真
def plot_dets_simfire(meta, frames, shots, out_path, label):
    t = [_num(r.get("t")) for r in frames]
    frames = [r for r, x in zip(frames, t) if x is not None]
    t = [x for x in t if x is not None]
    T_frame = max(t) if t else 1.0
    dets = []
    hold = []
    for r in frames:
        v = r.get("dets")
        try:
            dets.append(float(v))
        except (TypeError, ValueError):
            dets.append(None)
        hold.append(bool(r.get("hold")))
    det_bits = [d is not None and d > 0 for d in dets]

    # 解析 shot 行
    sh = []
    for s in shots:
        launch = _num(s.get("t"))
        tf = _num(s.get("t_fire"))
        ti = _num(s.get("t_impact"))
        te = _num(s.get("end_t"))
        if launch is None:
            launch = tf
        if launch is None:
            continue
        off = (launch - tf) if tf is not None else 0.0
        arr = None
        if ti is not None:
            arr = launch + (ti - tf) if tf is not None else ti
        elif te is not None and tf is not None:
            arr = launch + (te - tf)
        hit = bool(s.get("hit_touch"))
        strict = bool(s.get("hit_strict"))
        cross = bool(s.get("crossed"))
        ok_arr = arr is not None and arr >= launch
        sh.append(dict(launch=launch, arr=arr if ok_arr else None, hit=hit,
                       strict=strict, crossed=cross,
                       failure=str(s.get("failure") or ""), raw=s))
    sh.sort(key=lambda x: x["launch"])
    tmax = T_frame
    for s in sh:
        tmax = max(tmax, s["launch"] + 0.05)
        if s["arr"] is not None:
            tmax = max(tmax, s["arr"] + 0.05)
    xlim = (0.0, max(0.5, tmax))

    # 图例里的 hold 不能用线，单独记
    fig = Figure(1800, 1360)
    n_shots = len(sh)
    n_hit = sum(1 for s in sh if s["hit"])
    n_strict = sum(1 for s in sh if s["strict"])
    rate = (100.0 * n_hit / n_shots) if n_shots else None
    fig.header("跟随时序 ②：dets / 仿真发弹 / 仿真命中率（sim only，非实弹）",
               f"{label}   时长 {T_frame:.1f} s   帧数 {len(frames)}   "
               f"仿真发弹 {n_shots}  命中 hit_touch {n_hit}"
               + (f" ({rate:.1f}%)" if rate is not None else "")
               + f"   hit_strict {n_strict}   （黄底=丢检保持 hold）")

    hold_int = merge_true_intervals(t, hold, min_len=2)
    left, right = 108, 1800 - 120

    # 面板 1：dets + 1s rolling
    p1 = Panel(fig.draw, left, 150, right, 150 + 320, xlim,
               (0.0, max(2.0, (max([d for d in dets if d is not None], default=1.0)) + 0.4)),
               "每帧检出数 dets 与 1 s 有检出比例",
               ylabel="dets（0/1/2）", y2lim=(0.0, 100.0), y2label="有检出比例 %",
               y_nd=0, y2_nd=0)
    for a, b in hold_int:
        p1.shade(a, b)
    p1.line(t, dets, C_DET, 2, "每帧 dets")
    roll_x, roll_y = roll_true(None, t, det_bits, span=1.0)
    p1.line(roll_x, roll_y, C_ROLL, 3, "1 s 有检出比例（右轴）", axis=2)
    p1.finish_axes()

    # 面板 2：仿真发弹累计
    p2_top = 150 + 320 + 92
    h2 = 300
    y_hi = max(1.0, float(n_shots)) * 1.10 + 0.5
    p2 = Panel(fig.draw, left, p2_top, right, p2_top + h2, xlim, (0.0, y_hi),
               "仿真发弹：累计出膛 / 累计命中 / 累计未中",
               ylabel="累计发数", y_nd=0)
    p2.setup("仿真发弹：累计出膛 / 累计命中（按到弹）/ 累计未中；底轴色标=每发结果（红=未中，绿=命中）")
    # 累计
    xs_launch, ys_launch = [xlim[0]], [0.0]
    for i, s in enumerate(sh, 1):
        xs_launch += [s["launch"], s["launch"]]
        ys_launch += [i - 1, i]
    xs_launch.append(xlim[1]); ys_launch.append(float(n_shots))
    p2.line(xs_launch, ys_launch, C_SHOT, 3, "累计出膛 shots", step=True)
    arrived = sorted([s for s in sh if s["arr"] is not None], key=lambda s: s["arr"])
    if arrived:
        xh, yh, xm, ym = [xlim[0]], [0.0], [xlim[0]], [0.0]
        ch = cm_ = 0
        prev_t = xlim[0]
        for s in arrived:
            xh.append(s["arr"]); yh.append(ch)
            xm.append(s["arr"]); ym.append(cm_)
            if s["hit"]:
                ch += 1
            else:
                cm_ += 1
            xh.append(s["arr"]); yh.append(ch)
            xm.append(s["arr"]); ym.append(cm_)
        xh.append(xlim[1]); yh.append(ch)
        xm.append(xlim[1]); ym.append(cm_)
        p2.line(xh, yh, C_HIT, 3, "累计命中 hit_touch（到弹）", step=True)
        p2.line(xm, ym, C_MISS, 2, "累计未中", dash=True, step=True)
    # 底轴每发结果色标
    for s in sh:
        col_ = C_HIT if s["hit"] else C_MISS
        p2.vmarks([s["launch"]], 0.0, y_hi * 0.055, col_, width=5)
    if n_shots == 0:
        msg = "本局没有模拟发弹（simfire 未触发）"
        f = get_font(26)
        w, h = text_size(fig.draw, msg, f)
        fig.draw.text(((p2.L + p2.R) / 2 - w / 2, (p2.T + p2.B) / 2 - h / 2),
                      msg, fill=C_DIM, font=f)
    else:
        pass
    p2.finish_axes()

    # 面板 3：累计命中率
    p3_top = p2_top + h2 + 92
    h3 = 300
    p3 = Panel(fig.draw, left, p3_top, right, p3_top + h3, xlim, (0.0, 100.0),
               "仿真命中率（累计已到弹）：hit_touch / arrived",
               ylabel="命中率 %", y_nd=0)
    p3.setup("仿真命中率（累计已到弹）：hit_touch / arrived（实线）；hit_strict 虚线")
    p3.hline(0.0, color=C_GRID, width=1)
    if arrived:
        xr, yr, xs_, ys_ = [xlim[0]], [None], [xlim[0]], [None]
        cin = ch = cs = 0
        last_r = last_s = None
        for s in arrived:
            # 到弹前用旧值
            xr.append(s["arr"]); yr.append(last_r if last_r is not None else None)
            cin += 1
            if s["hit"]:
                ch += 1
            if s["strict"]:
                cs += 1
            last_r = 100.0 * ch / cin
            last_s = 100.0 * cs / cin
            xr.append(s["arr"]); yr.append(last_r)
            xs_.append(s["arr"]); ys_.append(last_s)
        xr.append(xlim[1]); yr.append(last_r)
        xs_.append(xlim[1]); ys_.append(last_s)
        p3.line(xr, yr, C_HIT, 3, "累计命中率 hit_touch %")
        p3.line(xs_, ys_, C_STRICT, 2, "hit_strict %", dash=True)
        # 末值标注
        if last_r is not None:
            f = get_font(22)
            txt = f"最终 hit_touch {ch}/{cin} = {last_r:.1f}%   strict {cs}/{cin} = {last_s:.1f}%"
            tw, th = text_size(fig.draw, txt, f)
            fig.draw.text((p3.R - tw - 16, p3.T + 14), txt, fill=C_TEXT, font=f)
    else:
        msg = "尚无已到弹记录，无法计算命中率"
        f = get_font(26)
        w, h = text_size(fig.draw, msg, f)
        fig.draw.text(((p3.L + p3.R) / 2 - w / 2, (p3.T + p3.B) / 2 - h / 2),
                      msg, fill=C_DIM, font=f)
    p3.finish_axes()

    # 失败归因脚注
    from collections import Counter
    fails = Counter(s["failure"] for s in sh)
    ftxt = "失败归因：" + ("  ".join(f"{k}={v}" for k, v in sorted(fails.items())) if fails else "-")
    detail = (f"shots={n_shots}  hit_touch={n_hit} (占全部发数 {rate:.1f}%)  hit_strict={n_strict}"
              + f"  ｜  {ftxt}" if rate is not None else
              f"shots={n_shots}  无发弹记录  ｜  {ftxt}")
    fig.footer(detail)
    fig.footer_bottom("统计口径：hit_touch = 正面穿过装甲板且落点到板面矩形距离 ≤ 21.25 mm（42.5 mm 弹半径）；"
                      "hit_strict = 落点在板面矩形内。第 3 面板分母 = 累计已到弹数；仅仿真(sim)，非实弹。")
    fig.save(out_path)


# ---------------------------------------------------------------- 图 3：预测分离指标
C_SPIN = (234, 88, 12)       # 旋转预测（自转/小陀螺）橙
C_MOVE = (37, 99, 235)       # 移动预测（整体平移）蓝
C_ESPIN = (194, 65, 12)
C_EMOVE = (30, 64, 175)


def _pct(vals, q):
    v = sorted(x for x in vals if isinstance(x, (int, float)))
    if not v:
        return None
    i = min(len(v) - 1, max(0, int(round((len(v) - 1) * q))))
    return float(v[i])


def _med(vals):
    v = sorted(x for x in vals if isinstance(x, (int, float)))
    if not v:
        return None
    return float(v[len(v) // 2])


def _rms(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    if not v:
        return None
    return math.sqrt(sum(x * x for x in v) / len(v))


def plot_prediction(meta, frames, out_path, label):
    """图 3：旋转预测（spin）与移动预测（move）分开度量。

    字段来自 trace frame['pred']（live_simfire 2026-12-25 起记录）：
      spin_y/spin_p   旋转预测提前量（°）   move_y/move_p  移动预测提前量（°）
      spin_ry/spin_rp 旋转残差角速度（°/s） move_ry/move_rp 靶心漂移角速度（°/s）
      ctr_y/ctr_p     移动预测的靶心中心   res_y/res_p    旋转残差（raw − center）
    回溯误差：用 t+h 之后最近一帧的 center/res 变化量对比预测提前量：
      err_move = move_lead − (center(t+h) − center(t))
      err_spin = spin_lead − (resid(t+h) − resid(t))
    两路独立成链（autoaim/motion_prediction.py），指标也分开统计。
    """
    tt = [_num(r.get("t")) for r in frames]
    keep = [i for i, x in enumerate(tt) if x is not None]
    frames = [frames[i] for i in keep]
    t = [tt[i] for i in keep]
    T = max(t) if t else 1.0
    preds = [r.get("pred") if isinstance(r.get("pred"), dict) else None for r in frames]
    pts = [i for i, pr in enumerate(preds) if pr is not None]

    fig = Figure(1800, 1500)
    head_title = "跟随时序 ③：预测分离指标（旋转预测 spin vs 移动预测 move）"
    if not pts:
        fig.header(head_title, f"{label}   时长 {T:.1f} s   帧数 {len(frames)}")
        msg = "本 trace 没有分离预测字段（frame.pred）：请用 2026-12-25 之后版本重跑测试"
        f = get_font(28)
        w, h = text_size(fig.draw, msg, f)
        fig.draw.text(((1800 - w) / 2, 640), msg, fill=C_DIM, font=f)
        fig.footer("无 pred 字段（旧版本 trace）；预测分离逻辑见 autoaim/motion_prediction.py")
        fig.save(out_path)
        return

    def g(p, key):
        if p is None:
            return None
        v = p.get(key)
        return float(v) if isinstance(v, (int, float)) else None

    ser = {k: [g(p, k) for p in preds] for k in (
        "move_y", "move_p", "spin_y", "spin_p", "move_ry", "move_rp",
        "spin_ry", "spin_rp", "ctr_y", "ctr_p", "res_y", "res_p",
        "dist_rate", "hy_s", "hp_s", "spin_on", "move_on",
        "spin_hz", "spin_amp", "spin_r2")}
    spin_modes = [str(p.get("spin_mode") or "") if p else "" for p in preds]
    n_phase = sum(1 for m_ in spin_modes if m_ == "phase")
    n_slope = sum(1 for m_ in spin_modes if m_ == "slope")

    tp = [t[i] for i in pts]
    n_p = len(pts)
    # ---- 回溯：预测提前量 vs 之后实测变化
    import bisect
    e_spin_y, e_move_y, e_spin_p, e_move_p = [], [], [], []
    for pos, k in enumerate(pts):
        hy = ser["hy_s"][k]
        hp = ser["hp_s"][k]
        if hy is None or hy <= 0.0 or ser["ctr_y"][k] is None or ser["move_y"][k] is None:
            continue
        target_t = t[k] + hy
        j = bisect.bisect_left(tp, target_t)
        if j <= 0 or j >= len(tp):
            continue
        jj = j if abs(tp[j] - target_t) <= abs(tp[j - 1] - target_t) else j - 1
        if jj <= pos:            # 必须落在预测之后（tp 下标 != 帧下标）
            continue
        if abs(tp[jj] - target_t) > 0.06:
            continue
        jc = pts[jj]
        if ser["ctr_y"][jc] is not None and ser["res_y"][jc] is not None:
            e_move_y.append(ser["move_y"][k] - (ser["ctr_y"][jc] - ser["ctr_y"][k]))
            e_spin_y.append(ser["spin_y"][k] - (ser["res_y"][jc] - ser["res_y"][k]))
        if hp is not None and hp > 0.0 and ser["ctr_p"][k] is not None:
            tpp = t[k] + hp
            j2 = bisect.bisect_left(tp, tpp)
            if 0 < j2 < len(tp):
                jj2 = j2 if abs(tp[j2] - tpp) <= abs(tp[j2 - 1] - tpp) else j2 - 1
                if jj2 > pos and abs(tp[jj2] - tpp) <= 0.06 and ser["ctr_p"][pts[jj2]] is not None:
                    jc2 = pts[jj2]
                    if ser["res_p"][jc2] is not None:
                        e_move_p.append(ser["move_p"][k] - (ser["ctr_p"][jc2] - ser["ctr_p"][k]))
                        e_spin_p.append(ser["spin_p"][k] - (ser["res_p"][jc2] - ser["res_p"][k]))

    spin_act = 100.0 * sum(1 for i in pts if ser["spin_on"][i]) / max(1, n_p)
    move_act = 100.0 * sum(1 for i in pts if ser["move_on"][i]) / max(1, n_p)

    def f2(v, nd=2):
        return "—" if v is None else f"{v:.{nd}f}"

    sub = (f"{label}   时长 {T:.1f} s   帧数 {len(frames)}   预测帧 {n_p}   "
           f"旋转活跃 {spin_act:.0f}% / 移动活跃 {move_act:.0f}%   "
           f"（两路独立成链 autoaim/motion_prediction.py）")
    fig.header(head_title, sub)

    # 面板 1：提前量曲线
    def _lim(vals, pad=1.15, floor=0.4):
        vv = [abs(v) for v in vals if isinstance(v, (int, float))]
        m = max(floor, max(vv) * pad if vv else floor)
        return (-m, m)

    xlim = (0.0, max(0.5, T))
    p1 = _draw_panel(fig, 150, 320, xlim,
                     _lim([ser["spin_y"][i] for i in pts] + [ser["move_y"][i] for i in pts]
                          + [ser["spin_p"][i] for i in pts] + [ser["move_p"][i] for i in pts],
                          floor=0.5),
                     "① 预测提前量（模型输出）：spin 旋转 vs move 移动   yaw 实线 / pitch 虚线",
                     ylabel="提前量 deg", y_nd=2)
    p1.hline(0.0, color=C_GRID, width=1)
    p1.line(t, ser["spin_y"], C_SPIN, 3, "spin 旋转 lead yaw")
    p1.line(t, ser["move_y"], C_MOVE, 3, "move 移动 lead yaw")
    p1.line(t, ser["spin_p"], C_SPIN, 2, "spin 旋转 lead pitch（虚）", dash=True)
    p1.line(t, ser["move_p"], C_MOVE, 2, "move 移动 lead pitch（虚）", dash=True)
    p1.finish_axes()

    # 面板 2：回溯误差曲线
    err_lines = []
    if e_spin_y and e_move_y:
        # 用每帧的逐点误差（与面板 1 时间轴对齐的 pts 子序列）
        ey_s, ey_m, ep_s, ep_m = [], [], [], []
        for pos, k in enumerate(pts):
            hy = ser["hy_s"][k]
            if hy is None or hy <= 0.0:
                ey_s.append(None); ey_m.append(None); ep_s.append(None); ep_m.append(None)
                continue
            target_t = t[k] + hy
            j = bisect.bisect_left(tp, target_t)
            jj = None
            if 0 < j < len(tp):
                jj = j if abs(tp[j] - target_t) <= abs(tp[j - 1] - target_t) else j - 1
            if (jj is not None and jj > pos and abs(tp[jj] - target_t) <= 0.06
                    and ser["ctr_y"][pts[jj]] is not None):
                jc = pts[jj]
                ey_s.append(ser["spin_y"][k] - (ser["res_y"][jc] - ser["res_y"][k])
                            if ser["res_y"][jc] is not None else None)
                ey_m.append(ser["move_y"][k] - (ser["ctr_y"][jc] - ser["ctr_y"][k])
                            if ser["ctr_y"][jc] is not None else None)
            else:
                ey_s.append(None); ey_m.append(None)
            hp = ser["hp_s"][k]
            if hp is not None and hp > 0.0:
                tpp = t[k] + hp
                j2 = bisect.bisect_left(tp, tpp)
                jj2 = None
                if 0 < j2 < len(tp):
                    jj2 = j2 if abs(tp[j2] - tpp) <= abs(tp[j2 - 1] - tpp) else j2 - 1
                if (jj2 is not None and jj2 > pos and abs(tp[jj2] - tpp) <= 0.06
                        and ser["ctr_p"][pts[jj2]] is not None):
                    jc2 = pts[jj2]
                    ep_s.append(ser["spin_p"][k] - (ser["res_p"][jc2] - ser["res_p"][k])
                                if ser["res_p"][jc2] is not None else None)
                    ep_m.append(ser["move_p"][k] - (ser["ctr_p"][jc2] - ser["ctr_p"][k])
                                if ser["ctr_p"][jc2] is not None else None)
                else:
                    ep_s.append(None); ep_m.append(None)
            else:
                ep_s.append(None); ep_m.append(None)
        tx = [t[i] for i in pts]
        err_lines = (tx, ey_s, ey_m, ep_s, ep_m)
            # 面板 2
        p2 = _draw_panel(fig, 150 + 320 + 78, 320, xlim,
                         _lim(ey_s + ey_m + ep_s + ep_m, floor=0.3),
                         "② 回溯预测误差：预测提前量 − 之后实测变化（同一批帧，horizon=lead）",
                         ylabel="误差 deg", y_nd=2)
        p2.hline(0.0, color=C_GRID, width=1)
        p2.line(tx, ey_s, C_ESPIN, 3, "旋转误差 yaw 实线")
        p2.line(tx, ey_m, C_EMOVE, 3, "移动误差 yaw 实线")
        p2.line(tx, ep_s, C_ESPIN, 2, "旋转误差 pitch 虚线", dash=True)
        p2.line(tx, ep_m, C_EMOVE, 2, "移动误差 pitch 虚线", dash=True)
        p2.finish_axes()
    else:
        msg = "样本不足（无法对齐 t+lead 帧），本次只给预测提前量曲线"
        fig.draw.text((140, 560), msg, fill=C_DIM, font=get_font(24))

    # 指标文本块
    y0 = 150 + 320 + 78 + 320 + 78
    fh = get_font(23)
    fb = get_font(20)
    left_lines = [
        "【旋转预测 Spin（自转/小陀螺：中心去除后的残差 → 正弦相位拟合/短窗斜率）】",
        f"活跃帧占比 {spin_act:.1f}%   |ω_spin| yaw p50 {f2(_med([abs(x) for x in ser['spin_ry'] if isinstance(x, (int, float))]))}"
        f" / p95 {f2(_pct([abs(x) for x in ser['spin_ry'] if isinstance(x, (int, float))], 0.95))} °/s",
        f"|spin lead| yaw p50 {f2(_med([abs(x) for x in ser['spin_y'] if isinstance(x, (int, float))]))}°"
        f" / p95 {f2(_pct([abs(x) for x in ser['spin_y'] if isinstance(x, (int, float))], 0.95))}°",
        f"相位拟合 {n_phase} 帧 / 短窗斜率 {n_slope} 帧   f p50 {f2(_med([x for x in ser['spin_hz'] if isinstance(x, (int, float)) and x > 0]))} Hz"
        f"   amp p50 {f2(_med([x for x in ser['spin_amp'] if isinstance(x, (int, float)) and x > 0]))}°"
        f"   R2 p50 {f2(_med([x for x in ser['spin_r2'] if isinstance(x, (int, float)) and x > 0]))}",
        f"回溯误差 RMS  yaw {f2(_rms(e_spin_y), 3)}° / pitch {f2(_rms(e_spin_p), 3)}°"
        f"   p95|e| yaw {f2(_pct([abs(x) for x in e_spin_y], 0.95), 3)}°",
    ]
    right_lines = [
        "【移动预测 Move（整体平移/纵向：靶心低带宽 CV + 距离速率）】",
        f"活跃帧占比 {move_act:.1f}%   |v_center| yaw p50 {f2(_med([abs(x) for x in ser['move_ry'] if isinstance(x, (int, float))]))}"
        f" / p95 {f2(_pct([abs(x) for x in ser['move_ry'] if isinstance(x, (int, float))], 0.95))} °/s"
        f"   dist_rate p50 {f2(_med([x for x in ser['dist_rate'] if isinstance(x, (int, float))]))} m/s",
        f"|move lead| yaw p50 {f2(_med([abs(x) for x in ser['move_y'] if isinstance(x, (int, float))]))}°"
        f" / p95 {f2(_pct([abs(x) for x in ser['move_y'] if isinstance(x, (int, float))], 0.95))}°",
        f"回溯误差 RMS  yaw {f2(_rms(e_move_y), 3)}° / pitch {f2(_rms(e_move_p), 3)}°"
        f"   p95|e| yaw {f2(_pct([abs(x) for x in e_move_y], 0.95), 3)}°",
    ]
    yy = y0
    for ln in left_lines:
        fig.draw.text((60, yy), ln, fill=C_TEXT if ln.startswith("【") else C_DIM,
                      font=fh if ln.startswith("【") else fb)
        yy += 40
    yy = y0
    for ln in right_lines:
        fig.draw.text((940, yy), ln, fill=C_TEXT if ln.startswith("【") else C_DIM,
                      font=fh if ln.startswith("【") else fb)
        yy += 40

    fig.footer("预测口径：spin lead = δ(t+h)−δ(t)（相位拟合 a·sin+b·cos，f 网格 0.9–12 Hz、R²≥0.6、amp≥0.6°，"
               "不过门退回短窗斜率；上限 ±3°）；move lead = v_center×h（低带宽 CV，上限 ±8°）；total = move + spin")
    fig.footer_bottom("回溯误差 = 预测提前量 − (t+h 之后最近一帧的 center/res 实测变化)，"
                      "只统计能对齐（|Δt|≤60ms）的帧；两路分别衡量：越接近 0 越准（仅软件统计，非实弹）。")
    fig.save(out_path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out-dir", default=os.path.expanduser("~/桌面"))
    ap.add_argument("--label", default="")
    ap.add_argument("--prefix", default="跟随时序")
    ap.add_argument("--angle-unit", choices=("rad", "deg"), default="rad",
                    help="图 1 纵轴单位：rad（默认，与线上弧度协议一致）或 deg（旧度制图）")
    args = ap.parse_args()

    meta, frames, shots = load_trace(args.trace)
    label = args.label or meta.get("session_id") or os.path.basename(args.trace)
    # 去掉会话 ID 中不适合做文件名的字符
    safe = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(label))
    os.makedirs(args.out_dir, exist_ok=True)
    p1 = os.path.join(args.out_dir, f"{args.prefix}_{safe}_1_yaw_pitch.png")
    p2 = os.path.join(args.out_dir, f"{args.prefix}_{safe}_2_dets_simfire.png")
    p3 = os.path.join(args.out_dir, f"{args.prefix}_{safe}_3_prediction.png")
    plot_yaw_pitch(meta, frames, p1, label, unit=args.angle_unit)
    plot_dets_simfire(meta, frames, shots, p2, label)
    plot_prediction(meta, frames, p3, label)
    print(f"plots saved: {p1}")
    print(f"plots saved: {p2}")
    print(f"plots saved: {p3}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
