#!/usr/bin/env python3
"""实时跟随时序线（网页预览窗口 C：/view/c 用）：纯 Pillow，不依赖 matplotlib。

运行期间由 `_WebPreview.timeline_png()` 每秒调用一次：增量读取正在写的 trace（jsonl，
line-buffered 逐帧落盘），只画最近 window_s 秒：
  面板 1  yaw  (°) : 主机实际下发 tx_yaw（蓝） vs C 板反馈 state_yaw（红）
  面板 2  pitch(°) : 主机实际下发 tx_pitch（蓝） vs C 板反馈 state_pitch（红）
  面板 3  误差 (°) : yaw 误差 tx_yaw - state_yaw（黄），pitch 误差 tx_pitch - state_pitch（紫）
顶部状态行：会话标签 / 当前 trace 时间 / 曝光 / 实测帧率 / 检出率 / status / fault。

与 scripts/plot_session.py（结束后生成的全量静态图）口径一致：
  - 只需 type == "frame" 的行；字段缺失/None 断开折线（不插值、不补 0）；
  - 只作展示用，绝不写回 trace、不影响控制环（在主进程之外的 HTTP 线程里运行）。
"""
from __future__ import annotations

import io
import json
import math
import os
import threading

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- 配色（深色，配 /view/c 页面背景 #0b0f14）
BG = (11, 15, 20)
PANEL_BG = (17, 24, 39)
PANEL_BORDER = (51, 65, 85)
GRID = (35, 45, 62)
GRID_ZERO = (100, 116, 139)
TEXT = (226, 232, 240)
DIM = (148, 163, 184)
C_TX = (96, 165, 250)       # 主机下发 tx（蓝）
C_STATE = (248, 113, 113)   # C 板反馈 state（红）
C_ERR_Y = (250, 204, 21)    # yaw 误差（黄）
C_ERR_P = (167, 139, 250)   # pitch 误差（紫）
C_OK = (74, 222, 128)
C_WARN = (251, 191, 36)

_FONT_CANDIDATES = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ("/Library/Fonts/Arial Unicode.ttf", 0),
]
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}
_FONT_LOCK = threading.Lock()


def get_font(size: int):
    with _FONT_LOCK:
        f = _FONT_CACHE.get(size)
        if f is not None:
            return f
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


# ---------------------------------------------------------------- trace 增量读取
class TraceTail:
    """按文件增长增量读取 trace（只保留最近 maxlen 帧 + meta），线程安全。"""

    def __init__(self, path: str, maxlen: int = 9000):
        self.path = path
        self.maxlen = int(maxlen)
        self._off = 0
        self._rem = b""
        self._frames: list[dict] = []
        self._meta: dict = {}
        self._lock = threading.Lock()

    def poll(self) -> list[dict]:
        with self._lock:
            if not self.path:
                return []
            try:
                sz = os.path.getsize(self.path)
            except OSError:
                return list(self._frames)
            if sz < self._off:                      # trace 被重写/截断：重来
                self._off = 0
                self._rem = b""
                self._frames = []
                self._meta = {}
            if sz > self._off:
                try:
                    with open(self.path, "rb") as fh:
                        fh.seek(self._off)
                        data = fh.read()
                    self._off += len(data)
                except OSError:
                    return list(self._frames)
                data = self._rem + data
                lines = data.split(b"\n")
                self._rem = lines.pop()             # 最后一行可能未写完，留到下次
                for ln in lines:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        d = json.loads(ln)
                    except Exception:
                        continue
                    typ = d.get("type")
                    if typ == "meta":
                        self._meta = d
                    elif typ == "frame":
                        self._frames.append(d)
                if len(self._frames) > self.maxlen:
                    del self._frames[: len(self._frames) - self.maxlen]
            return list(self._frames)

    @property
    def meta(self) -> dict:
        with self._lock:
            return dict(self._meta)


# ---------------------------------------------------------------- 绘图基础
def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _nice_step(span: float, target: int = 6) -> float:
    if span <= 0 or not math.isfinite(span):
        return 1.0
    raw = span / max(1, target)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= m * mag:
            return m * mag
    return 10.0 * mag


def _fmt(v: float, nd: int = 2) -> str:
    if v is None:
        return "n/a"
    if abs(v) < 1e-12:
        v = 0.0
    s = f"{v:+.{nd}f}" if abs(v) >= 0.005 else f"{0.0:+.{nd}f}"
    return s


def _fmt_tick(v: float, nd: int) -> str:
    if abs(v) < 1e-12:
        v = 0.0
    s = f"{v:.{nd}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _text_w(draw, txt, font):
    try:
        b = draw.textbbox((0, 0), txt, font=font)
        return b[2] - b[0], b[3] - b[1]
    except Exception:
        return len(txt) * font.size * 0.6, font.size


def _segments(pts):
    segs, cur = [], []
    for x, y in pts:
        if x is None or y is None:
            if len(cur) >= 2:
                segs.append(cur)
            elif len(cur) == 1:
                segs.append(cur)
            cur = []
        else:
            cur.append((x, y))
    if cur:
        segs.append(cur)
    return segs


def _draw_panel(draw, box, title, series, xlim, unit="°", min_span=2.0, show_xticks=False,
                err_mode=False):
    """series: list of (label, color, [(t, v), ...])，v 可为 None。
    返回 (ymin, ymax)。"""
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=PANEL_BG, outline=PANEL_BORDER, width=1)
    # --- y 范围
    vals = [y for _, _, pts in series for x, y in pts if xlim[0] <= x <= xlim[1] and y is not None]
    if err_mode:
        vals.append(0.0)
    if not vals:
        draw.text((x0 + 12, y0 + 10), "（等待数据…）", font=get_font(15), fill=DIM)
        f = get_font(13)
        draw.text((x0 + 12, y0 + 8), title, font=get_font(15), fill=TEXT)
        return (-1.0, 1.0)
    vmin, vmax = min(vals), max(vals)
    span = max(vmax - vmin, min_span)
    pad = span * 0.10
    vmin -= pad
    vmax += pad
    if err_mode:
        lim = max(abs(vmin), abs(vmax))
        vmin, vmax = -lim, lim

    def sx(t):
        return x0 + (t - xlim[0]) / max(1e-9, xlim[1] - xlim[0]) * (x1 - x0 - 1)

    def sy(v):
        return y1 - (v - vmin) / (vmax - vmin) * (y1 - y0)

    # --- 网格 + y 轴刻度
    step = _nice_step(vmax - vmin, 5)
    if abs(step - round(step)) < 1e-9:
        nd = 0                                   # 整数刻度（2.5 之类的半步要带小数）
    elif abs(step * 10 - round(step * 10)) < 1e-9:
        nd = 1
    else:
        nd = 2
    v = math.ceil(vmin / step) * step
    ftick = get_font(12)
    while v <= vmax + step * 0.001:
        yy = sy(v)
        draw.line([(x0, yy), (x1, yy)], fill=GRID_ZERO if abs(v) < step * 0.01 else GRID, width=1)
        label = _fmt_tick(v, nd)
        tw, th = _text_w(draw, label, ftick)
        draw.text((x0 - 6 - tw, yy - th / 2 - 1), label, font=ftick, fill=DIM)
        v += step

    # --- x 轴时间网格
    tspan = xlim[1] - xlim[0]
    xstep = _nice_step(tspan, 6)
    tv = math.ceil(xlim[0] / xstep) * xstep
    while tv <= xlim[1] + 1e-9:
        xx = sx(tv)
        draw.line([(xx, y0), (xx, y1)], fill=GRID, width=1)
        if show_xticks:
            lab = f"{tv:.0f}s"
            tw, th = _text_w(draw, lab, ftick)
            draw.text((xx - tw / 2, y1 + 5), lab, font=ftick, fill=DIM)
        tv += xstep

    # --- 曲线
    for label, color, pts in series:
        sub = [(x, y) for x, y in pts if xlim[0] <= x <= xlim[1]]
        for seg in _segments(sub):
            xy = [(sx(x), sy(y)) for x, y in seg]
            if len(xy) == 1:
                px, py = xy[0]
                draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)
            else:
                draw.line(xy, fill=color, width=2)

    # --- 标题 + 图例
    f_title = get_font(15)
    draw.text((x0 + 10, y0 + 7), title, font=f_title, fill=TEXT)
    lx = x0 + 12
    ly = y0 + 30
    f_leg = get_font(12)
    for label, color, _pts in series:
        draw.line([(lx, ly + 6), (lx + 18, ly + 6)], fill=color, width=3)
        tw, th = _text_w(draw, label, f_leg)
        draw.text((lx + 23, ly), label, font=f_leg, fill=TEXT)
        lx += 23 + tw + 16

    # --- 最新值（面板右上角，右对齐）
    cur_vals = []
    for label, color, pts in series:
        last = None
        for x, y in reversed(pts):
            if y is not None:
                last = y
                break
        cur_vals.append((color, last))
    txt = "  ".join(f"{_fmt(v)}" for _, v in cur_vals)
    if cur_vals:
        tw, th = _text_w(draw, txt, get_font(15))
        draw.text((x1 - 10 - tw, y0 + 7), txt, font=get_font(15), fill=TEXT)
    return vmin, vmax


# ---------------------------------------------------------------- 主渲染
def render_timeline_png(frames, window_s: float = 60.0, label: str = "",
                        width: int = 1280, height: int = 800) -> bytes:
    """把最近 window_s 秒画成一张 PNG（bytes）。frames 为 trace 的 frame 行列表。"""
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    if not frames:
        draw.text((24, 24), "跟随时序（实时）  等待 trace 帧…", font=get_font(20), fill=TEXT)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()

    t_last = _num(frames[-1].get("t"))
    if t_last is None:
        t_last = 0.0
    t_first = _num(frames[0].get("t")) or 0.0
    t0 = max(t_first, t_last - max(5.0, float(window_s)))
    t1 = max(t_last, t0 + 1.0)
    win = [f for f in frames if (_num(f.get("t")) is not None and t0 <= _num(f.get("t")) <= t1)]

    # 折线数据：tx / state
    def pts(key, wrap=False):
        out = []
        for f in win:
            tt = _num(f.get("t"))
            v = _num(f.get(key))
            if wrap and v is not None:
                v = _wrap180(v)
            out.append((tt, v))
        return out

    tx_y, st_y = pts("tx_yaw", True), pts("state_yaw", True)
    tx_p, st_p = pts("tx_pitch"), pts("state_pitch")

    # 误差：按帧配对（同一帧两者都有效才画）
    def err_pts(a, b):
        out = []
        for f in win:
            tt = _num(f.get("t"))
            va, vb = _num(f.get(a)), _num(f.get(b))
            out.append((tt, _wrap180(va - vb) if (va is not None and vb is not None) else None))
        return out

    ey, ep = err_pts("tx_yaw", "state_yaw"), err_pts("tx_pitch", "state_pitch")

    # ---------------- 顶部状态行
    f_title = get_font(20)
    f_sub = get_font(13)
    title = "跟随时序（实时）"
    if label:
        title += f"  ·  {label}"
    draw.text((24, 12), title, font=f_title, fill=TEXT)

    last = win[-1] if win else frames[-1]
    exp = _num(last.get("exp_us"))
    det_win = [f for f in win if (_num(f.get("dets")) or 0) > 0]
    det_pct = (len(det_win) / len(win) * 100.0) if win else 0.0
    span = t1 - t0
    fps = (len(win) / span) if span > 0 else 0.0
    status = last.get("status")
    fault = last.get("fault")
    extra = f"t={t_last:6.1f}s   窗口 {window_s:.0f}s   fps≈{fps:.1f}   检出 {det_pct:.0f}%"
    if exp is not None:
        extra += f"   exp={exp:.0f}us"
    if status is not None:
        extra += f"   status=0x{int(status):02x}"
    if fault is not None:
        extra += f"   fault={int(fault)}"
    tw, th = _text_w(draw, extra, f_sub)
    draw.text((width - 20 - tw, 18), extra, font=f_sub, fill=DIM)

    # ---------------- 三个面板
    top = 46
    left = 74
    right = width - 20
    p_h = 240
    gap = 30
    e_h = 132
    yaw_box = (left, top, right, top + p_h)
    pitch_box = (left, top + p_h + gap, right, top + p_h + gap + p_h)
    err_box = (left, top + 2 * p_h + 2 * gap, right, top + 2 * p_h + 2 * gap + e_h)

    _draw_panel(draw, yaw_box, "yaw (°)", [
        ("主机下发 tx_yaw", C_TX, tx_y),
        ("C 板反馈 state_yaw", C_STATE, st_y),
    ], (t0, t1), show_xticks=False, min_span=2.0)

    _draw_panel(draw, pitch_box, "pitch (°)", [
        ("主机下发 tx_pitch", C_TX, tx_p),
        ("C 板反馈 state_pitch", C_STATE, st_p),
    ], (t0, t1), show_xticks=False, min_span=2.0)

    _draw_panel(draw, err_box, "跟随误差 (°) = tx - state", [
        ("yaw 误差", C_ERR_Y, ey),
        ("pitch 误差", C_ERR_P, ep),
    ], (t0, t1), show_xticks=True, min_span=1.0, err_mode=True)

    # 页脚
    foot = "图例：蓝=主机实际下发  · 红=C 板 0x81 反馈  · 黄/紫=误差；每秒刷新，结束后仍以桌面全量时序图为准"
    draw.text((24, height - 20), foot, font=get_font(11), fill=DIM)

    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False)
    return buf.getvalue()


__all__ = ["TraceTail", "render_timeline_png"]
