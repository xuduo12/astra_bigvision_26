#!/usr/bin/env python3
"""从 league_sim 的真实运行状态渲染“机载相机视角”帧与报告配图。

设计原则
--------
不是另写一套渲染引擎/示意图：每一帧都来自 ``LeagueSimulator`` 的一次真实闭环运行
（``run_scenario(..., trace=tr)`` 记录）：

- 当帧云台真实角 ``yaw_deg / pitch_deg``（GimbalSim 二阶动力学输出）
- 当帧目标真实位姿（4 块板的 center / normal / u / v；``motion.state(t)``）
- 检测模型对每块可见板的采样结果（检出/未检出、带噪角点、``p_det``、``blur_px``）
- 控制器当拍瞄准解（yaw/pitch/distance/t_impact/所选板号）
- 出膛弹丸的真实 RK4 弹道与命中判定（``hit_test_any_plate`` 的 u/v/hit_touch）

绘图用与仿真器**同一套**相机内外参与畸变投影（``project_world_points`` /
``project_points_camera``，640×640、fx=fy=1301.3619、k1/k2/p1/p2），所以装甲板在画面
里的像素位置/大小/透视与仿真器计算 FOV、命中窗口、p_det 时使用的几何逐位一致。

叠加层（HUD / 检出框 / 瞄准解 / 弹道投影 / 落点）是可视化标注；装甲板 LED 颜色、
夜空渐变背景是绘图样式（仿真器本身不建模颜色/纹理）。所有图可复算。

输出默认写到 docs/analysis/league/figures/。
用法::

    python3.11 tools/render_league_frames.py [--out-dir DIR] [--only rotation,shot_hit,...]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

AA_ROOT = Path(__file__).resolve().parents[1]
if str(AA_ROOT) not in sys.path:
    sys.path.insert(0, str(AA_ROOT))
from autoaim import league_sim as L  # noqa: E402

REPO_ROOT = AA_ROOT.parents[1]
FIG_DIR = REPO_ROOT / "docs" / "analysis" / "league" / "figures"

REF = {"exposure_ms": 20.0, "fps": 50.0, "latency_ms": 25.0, "pitch_mode": "auto",
       "pnp_gimbal": "exp", "predictor_lead_mode": "tof", "gate_mode": "hit_window",
       "v_perp_mode": "relative"}

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti SC",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 运行与选择
# ---------------------------------------------------------------------------
def run_trace(motion: str, dist: float, plate: str, seed: int, seconds: float,
              controller: str = "optimized", scn_kw: dict | None = None,
              controller_opts: dict | None = None):
    kw = dict(REF)
    if scn_kw:
        kw.update(scn_kw)
    scn = L.ScenarioConfig(duration_s=seconds, motion=motion, distance_m=float(dist),
                           plate=plate, seed=int(seed), **kw)
    tr = {"frames": [], "shots": []}
    res = L.run_scenario(scn, None, controller, controller_opts or {}, trace=tr)
    return scn, res, tr


def nearest_frame(frames, t: float):
    return min(frames, key=lambda f: abs(f["t"] - float(t)))


def pick_shot(trace, shot_id: int):
    for s in trace.get("shots", []):
        if int(s["shot_id"]) == int(shot_id):
            return s
    raise KeyError(f"shot {shot_id} not in trace")


# ---------------------------------------------------------------------------
# 单帧机载相机视图渲染（与仿真器同一套投影）
# ---------------------------------------------------------------------------
class FrameRenderer:
    def __init__(self, scn: L.ScenarioConfig, cfg: dict | None = None, dpi: int = 150):
        self.scn = scn
        self.cfg = cfg if cfg is not None else L.load_control_config()
        self.intr = dict(self.cfg["intrinsics"])
        self.ext_r = np.asarray(self.cfg["extrinsics"]["R"], float).reshape(3, 3)
        self.ext_t = np.asarray(self.cfg["extrinsics"]["t"], float).reshape(3)
        self.armor_w, self.armor_h = scn.armor_size()
        self.pivot = np.array([0.0, 0.0, float(scn.pivot_height_m)])
        self.W = int(self.intr.get("width", 640))
        self.H = int(self.intr.get("height", 640))
        self.cx = float(self.intr["cx"])
        self.cy = float(self.intr["cy"])
        self.dpi = int(dpi)

    # ---- 几何辅助 --------------------------------------------------------
    @staticmethod
    def _lookup(d, k):
        if k in d:
            return float(d[k])
        if str(k) in d:
            return float(d[str(k)])
        return -2.0

    def _cam_pts(self, pts_w, yaw, pitch):
        pts = np.atleast_2d(np.asarray(pts_w, float))
        robot = L.world_to_robot_batch(pts, self.pivot, yaw, pitch)
        return L.robot_to_camera_batch(robot, self.ext_r, self.ext_t)

    def _proj_pts(self, pts_w, yaw, pitch, min_z: float = 0.05):
        cam = self._cam_pts(pts_w, yaw, pitch)
        if np.any(cam[:, 2] <= min_z) or not np.all(np.isfinite(cam)):
            return None
        uv = L.project_points_camera(cam, self.intr)
        if not np.all(np.isfinite(uv)):
            return None
        return uv

    def _in_fov(self, px: np.ndarray) -> bool:
        m = 4.0
        c = np.asarray(px, float)
        return bool(np.all(c[:, 0] >= m) and np.all(c[:, 0] <= self.W - m)
                    and np.all(c[:, 1] >= m) and np.all(c[:, 1] <= self.H - m))

    @staticmethod
    def _plate_quad(c, u, v, w, h):
        hw, hh = w / 2.0, h / 2.0
        return np.array([c - hw * u - hh * v, c + hw * u - hh * v,
                         c + hw * u + hh * v, c - hw * u + hh * v], float)

    def plate_px(self, frame, k: int):
        yaw, pitch = float(frame["yaw_deg"]), float(frame["pitch_deg"])
        for pl in frame["plates"]:
            if int(pl["index"]) != int(k):
                continue
            c = np.array(pl["center"], float)
            u = np.array(pl["u"], float)
            v = np.array(pl["v"], float)
            quad = self._plate_quad(c, u, v, self.armor_w, self.armor_h)
            cam = self._cam_pts(quad, yaw, pitch)
            if np.any(cam[:, 2] <= 0.05):
                return None
            px = L.project_points_camera(cam, self.intr)
            if not np.all(np.isfinite(px)):
                return None
            return px
        return None

    # ---- 背景/标注 --------------------------------------------------------
    def _draw_background(self, ax, yaw: float, pitch: float):
        ys = np.linspace(0.0, 1.0, 256)[:, None, None]
        top = np.array([[[0.016, 0.020, 0.028]]])
        bot = np.array([[[0.046, 0.057, 0.073]]])
        grad = top + (bot - top) * ys
        ax.imshow(grad, extent=(0, self.W, self.H, 0), aspect="auto",
                  interpolation="bicubic", zorder=0)
        # 地平线（由仿真相机模型投影一条远处水平视线得到）+ 地面底色
        try:
            cam = L.camera_origin(self.pivot, yaw, pitch, self.ext_t)
            yr = math.radians(yaw)
            p_far = cam + 8000.0 * np.array([-math.sin(yr), math.cos(yr), 0.0])
            uv = self._proj_pts(p_far[None, :], yaw, pitch)
            if uv is not None:
                yh = float(uv[0, 1])
                if -self.H <= yh <= 2.0 * self.H:
                    ax.axhspan(yh, self.H + 400, color=(0.028, 0.036, 0.047),
                               alpha=0.92, zorder=0.4)
                    ax.axhline(yh, color=(0.12, 0.15, 0.20), lw=0.7, alpha=0.55,
                               zorder=0.5)
        except Exception:
            pass

    def _label(self, ax, x, y, s, *, color="#e5e7eb", size=7.0, ha="left", va="center",
               box=True, weight="normal"):
        kw = dict(fontsize=size, color=color, ha=ha, va=va, zorder=9.5, clip_on=True,
                  fontweight=weight)
        if box:
            kw["bbox"] = dict(facecolor=(0.0, 0.0, 0.0, 0.55), edgecolor="none",
                              boxstyle="round,pad=0.2")
        ax.text(x, y, s, **kw)

    # ---- 叠加元素 --------------------------------------------------------
    def _draw_plates(self, ax, frame, yaw, pitch):
        cam = L.camera_origin(self.pivot, yaw, pitch, self.ext_t)
        dots = frame.get("dots") or {}
        items = []
        for pl in frame["plates"]:
            k = int(pl["index"])
            c = np.array(pl["center"], float)
            u = np.array(pl["u"], float)
            v = np.array(pl["v"], float)
            dot = self._lookup(dots, k)
            dist = float(np.linalg.norm(c - cam))
            items.append((k, c, u, v, dot, dist))
        # 背面先画，正面远→近
        items.sort(key=lambda it: (1 if it[4] > 0.2 else 0, -it[5]))
        for k, c, u, v, dot, _dist in items:
            quad = self._plate_quad(c, u, v, self.armor_w, self.armor_h)
            cam_pts = self._cam_pts(quad, yaw, pitch)
            if np.any(cam_pts[:, 2] <= 0.05):
                continue
            px = L.project_points_camera(cam_pts, self.intr)
            if not np.all(np.isfinite(px)):
                continue
            if px[:, 0].max() < -120 or px[:, 0].min() > self.W + 120 or \
                    px[:, 1].max() < -120 or px[:, 1].min() > self.H + 120:
                continue
            front = dot > 0.2
            if front:
                shade = 0.45 + 0.55 * max(0.0, min(1.0, dot))
                fc = (0.11 + 0.10 * shade, 0.125 + 0.11 * shade, 0.155 + 0.13 * shade)
                ax.add_patch(Polygon(px, closed=True, facecolor=fc,
                                     edgecolor="#aab4c0", lw=0.9, alpha=0.98,
                                     zorder=3, joinstyle="round"))
                # 两条竖向 LED 灯条（按板面局部坐标 u/v 生成子四边形再投影，随透视变形）
                bw = 0.105 * self.armor_w
                bh = 0.41 * self.armor_h
                for uc in (-0.36 * self.armor_w, 0.36 * self.armor_w):
                    q = np.array([
                        c + (uc - bw / 2.0) * u - bh * v,
                        c + (uc + bw / 2.0) * u - bh * v,
                        c + (uc + bw / 2.0) * u + bh * v,
                        c + (uc - bw / 2.0) * u + bh * v,
                    ], float)
                    qc = self._cam_pts(q, yaw, pitch)
                    if np.any(qc[:, 2] <= 0.05):
                        continue
                    qpx = L.project_points_camera(qc, self.intr)
                    if not np.all(np.isfinite(qpx)):
                        continue
                    ax.add_patch(Polygon(qpx, closed=True,
                                         facecolor=(1.0, 0.30, 0.18, 0.28),
                                         edgecolor=(1.0, 0.45, 0.28, 0.35),
                                         lw=2.2, zorder=3.2))
                    ax.add_patch(Polygon(qpx, closed=True,
                                         facecolor=(1.0, 0.50, 0.36, 0.68 + 0.28 * dot),
                                         edgecolor="none", zorder=3.3))
                top_px = (px[2] + px[3]) / 2.0
                txt = f"#{k} 正对 {dot:.2f}" + ("" if self._in_fov(px) else " · 出视场")
                self._label(ax, float(top_px[0]), float(top_px[1]) - 5.0, txt,
                            color="#e8edf3", size=6.5, ha="center", va="bottom")
            else:
                ax.add_patch(Polygon(px, closed=True, facecolor=(0.035, 0.042, 0.052),
                                     edgecolor=(0.32, 0.37, 0.44), lw=0.8,
                                     ls=(0, (2.4, 1.8)), alpha=0.9, zorder=2.5))
                ctr = px.mean(axis=0)
                self._label(ax, float(ctr[0]), float(ctr[1]), f"#{k} 背",
                            color="#6b7280", size=6.0, ha="center", va="center")

    def _draw_detections(self, ax, frame):
        evs = frame.get("eval") or {}
        for ks in sorted(evs, key=lambda s: int(s)):
            ev = evs[ks]
            if not ev.get("detected") or not ev.get("det_corners_px"):
                continue
            k = int(ev.get("index", ks))
            dpx = np.asarray(ev["det_corners_px"], float)
            ax.add_patch(Polygon(dpx, closed=True, fill=False, edgecolor="#34d399",
                                 lw=1.35, zorder=6))
            bx1 = float(dpx[:, 0].max())
            by = float(dpx[:, 1].mean())
            self._label(ax, bx1 + 4.0, by, f"检出 #{k}", color="#6ee7b7", size=6.2,
                        ha="left", va="center", box=False)

    def _draw_aim(self, ax, frame, yaw, pitch, *, label=False):
        aim = frame.get("ctrl_aim") or {}
        if not aim.get("valid") or aim.get("yaw_deg") is None or aim.get("pitch_deg") is None:
            return
        fwd, _, _ = L.aim_basis(float(aim["yaw_deg"]), float(aim["pitch_deg"]))
        d = float(aim.get("distance_m") or 5.0)
        p = self.pivot + d * fwd
        uv = self._proj_pts(p[None, :], yaw, pitch)
        if uv is None:
            return
        u0, v0 = float(uv[0, 0]), float(uv[0, 1])
        if not (-150 <= u0 <= self.W + 150 and -150 <= v0 <= self.H + 150):
            return
        ax.plot([u0], [v0], marker="x", ms=6.0, mew=1.3, color="#fbbf24", zorder=7.5)
        if label:
            pi = aim.get("plate_index")
            txt = "瞄准解" + (f" →#{int(pi)}" if isinstance(pi, (int, float)) and int(pi) >= 0 else "")
            self._label(ax, u0 + 5.0, v0 - 3.0, txt, color="#fbbf24", size=6.2,
                        ha="left", va="bottom", box=False)

    def _draw_trajectory(self, ax, shot, yaw, pitch):
        pos = np.asarray(shot.get("traj_pos", []), float)
        tt = np.asarray(shot.get("traj_t", []), float)
        if pos.size == 0 or tt.size != len(pos):
            return
        h = shot.get("hit") or {}
        t_end = float(h["t_impact"]) if h.get("crossed") else float(shot["t_fire"]) + 0.5
        sel = tt <= t_end + 1e-4
        pos = pos[sel]
        if len(pos) < 4:
            return
        cam_pts = self._cam_pts(pos, yaw, pitch)
        good = cam_pts[:, 2] > 0.8
        if good.sum() < 4:
            return
        uv = L.project_points_camera(cam_pts[good], self.intr)
        if not np.all(np.isfinite(uv)):
            return
        ax.plot(uv[:, 0], uv[:, 1], ls=(0, (4, 2.2)), lw=1.05, color="#fb923c",
                alpha=0.9, zorder=6.5)

    def _impact_world(self, hit: dict):
        if not hit.get("crossed"):
            return None
        c = np.array(hit["plate_center"], float)
        u = np.array(hit.get("plate_u", [1.0, 0.0, 0.0]), float)
        v = np.array(hit.get("plate_v", [0.0, 0.0, 1.0]), float)
        return c + (float(hit["u_mm"]) / 1000.0) * u + (float(hit["v_mm"]) / 1000.0) * v

    def _draw_impact_marker(self, ax, shot, yaw, pitch, *, label=True):
        h = shot.get("hit") or {}
        q = self._impact_world(h)
        if q is None:
            return
        uv = self._proj_pts(q[None, :], yaw, pitch)
        if uv is None:
            return
        u0, v0 = float(uv[0, 0]), float(uv[0, 1])
        if not (-250 <= u0 <= self.W + 250 and -250 <= v0 <= self.H + 250):
            return
        hit = bool(h.get("hit_touch"))
        col = "#22c55e" if hit else "#ef4444"
        if hit:
            ax.plot([u0], [v0], marker="o", ms=8.5, mfc="none", mec=col, mew=1.7, zorder=8)
            ax.plot([u0], [v0], marker="+", ms=7.0, color=col, mew=1.2, zorder=8.1)
        else:
            ax.plot([u0], [v0], marker="x", ms=8.0, color=col, mew=1.8, zorder=8)
        if label:
            txt = f"{'命中' if hit else '脱靶'} u={h['u_mm']:+.1f} v={h['v_mm']:+.1f}"
            if v0 < self.H * 0.62:
                self._label(ax, u0 + 8.0, v0 + 8.0, txt, color=col, size=6.6,
                            ha="left", va="top", box=True)
            else:
                self._label(ax, u0 + 8.0, v0 - 8.0, txt, color=col, size=6.6,
                            ha="left", va="bottom", box=True)

    # ---- 主入口 -----------------------------------------------------------
    def render(self, frame, *, shot=None, role=None, view=None, show_aim=True,
               aim_label=False, show_hud=True, context="", highlight_plate=None,
               highlight_color="#fb923c"):
        yaw = float(frame["yaw_deg"])
        pitch = float(frame["pitch_deg"])
        zoom = view is not None
        fig = plt.figure(figsize=(6.4, 6.4), dpi=self.dpi)
        if zoom:
            x0, x1, y0, y1 = [float(v) for v in view]
            fig.patch.set_facecolor("#070a0f")
            asp = (y1 - y0) / max(1e-6, (x1 - x0))
            h_frac = max(0.05, min(1.0, asp))
            ax = fig.add_axes([0.0, (1.0 - h_frac) / 2.0, 1.0, h_frac])
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
        else:
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            ax.set_xlim(0, self.W)
            ax.set_ylim(self.H, 0)
        ax.set_axis_off()

        self._draw_background(ax, yaw, pitch)
        self._draw_plates(ax, frame, yaw, pitch)

        # 高亮板（开火所选 / 实际命中）
        if highlight_plate is not None and int(highlight_plate) >= 0:
            px = self.plate_px(frame, int(highlight_plate))
            if px is not None:
                ax.add_patch(Polygon(px, closed=True, fill=False, edgecolor=highlight_color,
                                     lw=1.6, ls=(0, (4, 2)), zorder=5.5))

        self._draw_detections(ax, frame)

        if show_aim:
            self._draw_aim(ax, frame, yaw, pitch, label=bool(aim_label))

        if role == "fire" and shot is not None:
            self._draw_trajectory(ax, shot, yaw, pitch)
            self._draw_impact_marker(ax, shot, yaw, pitch, label=True)
        elif role == "impact" and shot is not None:
            self._draw_impact_marker(ax, shot, yaw, pitch, label=True)

        # 光轴十字 + FOV 边界（4 px 边距，与 _in_fov 同口径）：局部放大视图内若可见也画
        vx0, vx1 = (float(view[0]), float(view[1])) if zoom else (0.0, float(self.W))
        vy0, vy1 = (float(view[2]), float(view[3])) if zoom else (0.0, float(self.H))
        if vx0 - 5 <= self.cx <= vx1 + 5 and vy0 - 5 <= self.cy <= vy1 + 5:
            ax.plot([self.cx - 5, self.cx + 5], [self.cy, self.cy], color=(1, 1, 1, 0.5),
                    lw=0.8, zorder=8)
            ax.plot([self.cx, self.cx], [self.cy - 5, self.cy + 5], color=(1, 1, 1, 0.5),
                    lw=0.8, zorder=8)
        ax.add_patch(Rectangle((4, 4), self.W - 8, self.H - 8, fill=False,
                               edgecolor=(0.55, 0.85, 0.95), lw=0.7, alpha=0.28,
                               ls=(0, (2, 2)), zorder=9))
        if not zoom:
            if show_hud:
                ax.text(10, 9, f"t = {frame['t']:.3f} s  ·  帧 {int(frame['i']):03d}",
                        fontsize=8.2, color="#e5e7eb", ha="left", va="top", zorder=10)
                ax.text(10, 24, f"云台 yaw {yaw:+.2f}° · pitch {pitch:+.2f}°",
                        fontsize=7.4, color="#9ca3af", ha="left", va="top", zorder=10)
                if context:
                    ax.text(self.W - 10, 9, context, fontsize=7.0, color="#9ca3af",
                            ha="right", va="top", zorder=10)
                evs = frame.get("eval") or {}
                parts = []
                for ks in sorted(evs, key=lambda s: int(s)):
                    ev = evs[ks]
                    k = int(ev.get("index", ks))
                    if ev.get("detected"):
                        parts.append(f"#{k} 检出")
                    elif not ev.get("in_fov", True):
                        parts.append(f"#{k} 视场外")
                    else:
                        parts.append(f"#{k} 未检出 p={float(ev.get('p_det', 0.0)):.2f}")
                if not parts:
                    parts = ["无可评估板（无正对 / 视场外）"]
                ax.text(10, self.H - 9, "本帧检测：" + " · ".join(parts), fontsize=7.0,
                        color="#d1d5db", ha="left", va="bottom", zorder=10,
                        bbox=dict(facecolor=(0, 0, 0, 0.55), edgecolor="none",
                                  boxstyle="round,pad=0.25"))

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        img = buf[:, :, :3].copy()
        plt.close(fig)
        return img


# ---------------------------------------------------------------------------
# 组图
# ---------------------------------------------------------------------------
def compose_grid(out_path, panels, cols, suptitle=None, panel_titles=None,
                 cell_in: float = 5.6, dpi: int = 150, title_size: float = 9.2):
    n = len(panels)
    rows = (n + cols - 1) // cols
    head_in = 0.62 if suptitle else 0.0
    fig_h = rows * (cell_in + 0.70) + head_in + 0.12
    fig_w = cols * cell_in + 0.18
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="white")
    if suptitle:
        fig.suptitle(suptitle, x=0.5, y=0.997, fontsize=14, fontweight="bold",
                     color="#111827", va="top")
    top = 1.0 - (head_in / fig_h)
    gs = fig.add_gridspec(rows, cols, left=0.012, right=0.988, top=top, bottom=0.012,
                          hspace=0.20, wspace=0.045)
    for i in range(n):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        ax.imshow(panels[i], interpolation="lanczos")
        ax.axis("off")
        if panel_titles and panel_titles[i]:
            ax.set_title(panel_titles[i], fontsize=title_size, color="#111827", pad=5)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"[fig] {out_path}  ({Path(out_path).stat().st_size/1024:.0f} KB)")


def zoom_view_square(rend: FrameRenderer, cx: float, cy: float, half: float):
    half = max(30.0, float(half))
    x0 = cx - half
    x1 = cx + half
    if x0 < 0:
        x1 -= x0
        x0 = 0.0
    if x1 > rend.W:
        x0 -= (x1 - rend.W)
        x1 = float(rend.W)
    x0 = max(0.0, x0)
    y0 = cy - half
    y1 = cy + half
    if y0 < 0:
        y1 -= y0
        y0 = 0.0
    if y1 > rend.H:
        y0 -= (y1 - rend.H)
        y1 = float(rend.H)
    y0 = max(0.0, y0)
    return (x0, x1, y0, y1)


def zoom_view_around_plate(rend: FrameRenderer, frame, k: int, half_w: float, half_h: float):
    px = rend.plate_px(frame, k)
    if px is None or not np.all(np.isfinite(px)):
        cx, cy = rend.cx, rend.cy
    else:
        c = px.mean(axis=0)
        cx, cy = float(c[0]), float(c[1])
    x0 = max(0.0, cx - half_w)
    x1 = min(float(rend.W), cx + half_w)
    y0 = max(0.0, cy - half_h)
    y1 = min(float(rend.H), cy + half_h)
    return (x0, x1, y0, y1)


def _fmt_set(evs, key):
    ks = [k for k, v in sorted(evs.items(), key=lambda kv: int(kv[0])) if v.get(key)]
    return " ".join(f"#{k}" for k in ks) if ks else "—"


# ---------------------------------------------------------------------------
# 图 1：四板旋转时间线（真实闭环运行帧）
# ---------------------------------------------------------------------------
def build_rotation(out_dir: Path):
    scn, res, tr = run_trace("spin4_540", 5.0, "large", 0, 2.75, "optimized")
    T = 360.0 / 540.0
    t0 = 2.0
    times = [t0 + T * k / 4.0 for k in range(4)]
    frames = [nearest_frame(tr["frames"], t) for t in times]
    rend = FrameRenderer(scn)
    ctx = "4 板 · 540°/s · 5 m · 大装甲 · optimized · seed 0"
    panels, titles = [], []
    for j, f in enumerate(frames):
        img = rend.render(f, show_aim=True, aim_label=False, context=ctx)
        panels.append(img)
        evs = f["eval"]
        infov = _fmt_set(evs, "in_fov")
        det = _fmt_set(evs, "detected")
        titles.append(f"({'abcd'[j]}) t = {f['t']:.2f} s · 主目标板 #{f['primary']} · "
                      f"在视场 {infov} · 检出 {det}")
    compose_grid(out_dir / "fig_spin4_rotation_5m_large.png", panels, 2,
                 suptitle="四板小陀螺 540°/s · 5 m · 大装甲：一个旋转周期（T = 0.667 s）的机载相机帧"
                          "（optimized · seed 0）",
                 panel_titles=titles)
    return scn, res, tr


# ---------------------------------------------------------------------------
# 图 2/3：单发命中 / 脱靶胶片（出膛帧 + 命中时刻帧 + 局部放大）
# ---------------------------------------------------------------------------
def build_shot(out_dir: Path, *, motion, dist, plate, seed, shot_id, seconds,
               fname, zoom_half):
    scn, res, tr = run_trace(motion, dist, plate, seed, seconds, "optimized")
    shot = pick_shot(tr, shot_id)
    h = shot["hit"]
    t_fire = float(shot["t_fire"])
    tof = float(h.get("tof_s", 0.0))
    t_imp = t_fire + tof
    ff = nearest_frame(tr["frames"], t_fire)
    fi = nearest_frame(tr["frames"], t_imp)
    rend = FrameRenderer(scn)
    omega = motion.split("_")[1] if "_" in motion else motion
    plate_zh = "大" if plate == "large" else "小"
    ctx = f"4 板 · {omega}°/s · {dist:g} m · {plate_zh}装甲 · optimized · seed {seed}"
    p_sel = int(shot["plate_index"])
    p_hit = int(h.get("plate_hit_index", p_sel))
    hit_ok = bool(h.get("hit_touch"))

    img_f = rend.render(ff, shot=shot, role="fire", show_aim=True, aim_label=True,
                        context=ctx, highlight_plate=p_sel, highlight_color="#fb923c")
    img_i = rend.render(fi, shot=shot, role="impact", show_aim=True, aim_label=True,
                        context=ctx, highlight_plate=p_hit, highlight_color="#22d3ee")

    # 出膛帧放大：把“当前开火板”和“impact 落点”都框进来（两者之差就是换板提前量）
    px_f = rend.plate_px(ff, p_sel)
    c_f = (float(px_f.mean(axis=0)[0]), float(px_f.mean(axis=0)[1])) if px_f is not None else (rend.cx, rend.cy)
    uvi_f = rend._proj_pts(rend._impact_world(h)[None, :], ff["yaw_deg"], ff["pitch_deg"]) if h.get("crossed") else None
    if uvi_f is not None:
        ix, iy = float(uvi_f[0, 0]), float(uvi_f[0, 1])
        half_f = max(float(zoom_half), 0.5 * max(abs(ix - c_f[0]), abs(iy - c_f[1])) + 62.0)
        vf = zoom_view_square(rend, 0.5 * (c_f[0] + ix), 0.5 * (c_f[1] + iy), half_f)
    else:
        vf = zoom_view_square(rend, c_f[0], c_f[1], float(zoom_half))
    uvi_i = rend._proj_pts(rend._impact_world(h)[None, :], fi["yaw_deg"], fi["pitch_deg"]) if h.get("crossed") else None
    if uvi_i is not None:
        vi = zoom_view_square(rend, float(uvi_i[0, 0]), float(uvi_i[0, 1]), float(zoom_half))
    else:
        vi = zoom_view_around_plate(rend, fi, p_hit, zoom_half, zoom_half)

    zf = rend.render(ff, shot=shot, role="fire", view=vf, show_aim=True, aim_label=True,
                     highlight_plate=p_sel, highlight_color="#fb923c")
    zi = rend.render(fi, shot=shot, role="impact", view=vi, show_aim=True, aim_label=True,
                     highlight_plate=p_hit, highlight_color="#22d3ee")

    dot_sel_f = rend._lookup(ff.get("dots") or {}, p_sel)
    dot_sel_i = rend._lookup(fi.get("dots") or {}, p_sel)
    occ = "命中 hit_touch（绿圈）" if hit_ok else "脱靶 crossed_plane_miss（红×）"
    titles = [
        f"(a) 出膛帧 t = {ff['t']:.2f} s · 云台 yaw {ff['yaw_deg']:+.2f}° pitch {ff['pitch_deg']:+.2f}°\n"
        f"开火板 #{p_sel}：此刻点积 {dot_sel_f:+.2f}，impact 时刻 {dot_sel_i:+.2f}",
        f"(b) 落点帧 t = {fi['t']:.2f} s（t_fire+{tof*1000:.0f} ms，帧偏移 {(fi['t']-t_imp)*1000:+.0f} ms）\n"
        f"u={h['u_mm']:+.1f} v={h['v_mm']:+.1f} mm · {occ}",
        f"(c) 出膛帧局部放大（方框=开火板 #{p_sel}；左/右差异=换板提前量）\n"
        f"橙虚线=弹道在当帧相机下的投影 · ×=实时瞄准解 · 圆圈/×=落点",
        f"(d) 落点帧局部放大（板 #{p_hit}，正对 {dot_sel_i:+.2f}）\n"
        f"命中口径 hit_touch：板面矩形外扩 21.25 mm（板半高 {rend.armor_h*500:.2f} mm）",
    ]
    suptitle = (f"四板小陀螺 {omega}°/s · {dist:g} m · {plate_zh}装甲：shot #{shot_id}"
                f"（seed {seed} · optimized · 出膛→落点 {tof*1000:.0f} ms）")
    compose_grid(out_dir / fname, [img_f, img_i, zf, zi], 2, suptitle=suptitle,
                 panel_titles=titles)
    return dict(scn=scn, res=res, tr=tr, shot=shot, ff=ff, fi=fi)


# ---------------------------------------------------------------------------
# 图 4：世界几何（俯视 + 板面命中判定）——由仿真器真实运动/弹道绘制
# ---------------------------------------------------------------------------
def _plate_geoms(motion, t: float, n: int):
    out = []
    for k in range(n):
        a = motion.plate_arrays([t], k)
        out.append({"c": a["centers"][0], "n": a["normals"][0], "u": a["u"][0]})
    return out


def build_geometry(out_dir: Path):
    from matplotlib.patches import Circle

    cases = [
        dict(motion="spin4_540", dist=5.0, plate="small", seed=0, shot_id=1, seconds=1.5,
             label="5 m 小装甲 · shot #1"),
        dict(motion="spin4_540", dist=7.0, plate="small", seed=0, shot_id=4, seconds=4.8,
             label="7 m 小装甲 · shot #4"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 10.4), dpi=150, facecolor="white")
    for r, case in enumerate(cases):
        scn, res, tr = run_trace(case["motion"], case["dist"], case["plate"],
                                  case["seed"], case["seconds"], "optimized")
        shot = pick_shot(tr, case["shot_id"])
        h = shot["hit"]
        led = next(s for s in res["shot_ledger"] if int(s["shot_id"]) == int(case["shot_id"]))
        tf = float(shot["t_fire"])
        tof = float(h["tof_s"])
        ti = float(h["t_impact"])
        motion = L.make_motion(scn, np.random.default_rng(0))
        npl = scn.n_plates()
        pf = _plate_geoms(motion, tf, npl)
        pi = _plate_geoms(motion, ti, npl)
        w_m, h_m = scn.armor_size()
        rend = FrameRenderer(scn)
        q = rend._impact_world(h)
        p_sel = int(shot["plate_index"])
        p_hit = int(h.get("plate_hit_index", p_sel))
        ff = nearest_frame(tr["frames"], tf)
        fi = nearest_frame(tr["frames"], ti)
        dot_f = rend._lookup(ff.get("dots") or {}, p_hit)
        dot_i = rend._lookup(fi.get("dots") or {}, p_hit)
        hit_ok = bool(h.get("hit_touch"))

        # ---- (a) 俯视 x-y -------------------------------------------------
        ax = axes[r, 0]
        ax.set_facecolor("#fbfcfd")
        rob = motion.state(tf).robot_xy
        cx, cy = float(rob[0]), float(rob[1])
        ax.add_patch(Circle((cx, cy), 0.055, fc="#e5e7eb", ec="#6b7280", lw=0.9, zorder=2))
        ax.text(cx, cy - 0.10, "靶机中心", ha="center", va="top", fontsize=7.5, color="#4b5563")
        # 4 板：t_fire 实线 / t_impact 虚线
        for k in range(npl):
            cf = pf[k]["c"]; uf = pf[k]["u"]
            a1 = cf[:2] - (w_m / 2.0) * uf[:2]
            a2 = cf[:2] + (w_m / 2.0) * uf[:2]
            sel = (k == p_sel)
            ax.plot([a1[0], a2[0]], [a1[1], a2[1]], color="#f97316" if sel else "#64748b",
                    lw=3.4 if sel else 2.0, solid_capstyle="butt", zorder=4,
                    alpha=1.0 if sel else 0.85)
            ci = pi[k]["c"]; ui = pi[k]["u"]
            b1 = ci[:2] - (w_m / 2.0) * ui[:2]
            b2 = ci[:2] + (w_m / 2.0) * ui[:2]
            col_i = "#0ea5e9" if k == p_hit else "#94a3b8"
            ax.plot([b1[0], b2[0]], [b1[1], b2[1]], color=col_i,
                    lw=2.6 if k == p_hit else 1.5, ls=(0, (3.5, 2.0)),
                    alpha=0.95 if k == p_hit else 0.7, zorder=4.5)
        # 开火板旋转弧（fire → impact 的换板提前量）
        c_f = pf[p_hit]["c"][:2]
        c_i = pi[p_hit]["c"][:2]
        ax.annotate("", xy=(c_i[0], c_i[1]), xytext=(c_f[0], c_f[1]),
                    arrowprops=dict(arrowstyle="->", color="#0ea5e9", lw=1.2, alpha=0.8,
                                    connectionstyle="arc3,rad=0.28", shrinkA=0, shrinkB=0),
                    zorder=3.5)
        # 弹道（俯视投影）
        pos = np.asarray(shot["traj_pos"], float)
        tt = np.asarray(shot["traj_t"], float)
        sel_t = tt <= ti + 1e-4
        ax.plot(pos[sel_t, 0], pos[sel_t, 1], color="#fb923c", lw=1.4, alpha=0.9, zorder=3)
        # 落点
        if q is not None:
            col_q = "#16a34a" if hit_ok else "#dc2626"
            mk = "o" if hit_ok else "x"
            ax.plot([q[0]], [q[1]], marker=mk, ms=8 if hit_ok else 7, mfc="none",
                    mec=col_q, mew=1.8, color=col_q, zorder=6)
        # 板号标签
        for k in range(npl):
            c = pf[k]["c"]
            ax.text(c[0], c[1] + 0.10, f"#{k}", ha="center", va="bottom", fontsize=7.2,
                    color="#f97316" if k == p_sel else "#475569",
                    fontweight="bold" if k == p_sel else "normal")
        ax.set_xlim(cx - 0.95, cx + 0.95)
        ax.set_ylim(cy - 0.95, cy + 0.95)
        ax.set_aspect("equal")
        ax.grid(True, color="#e5e7eb", lw=0.6)
        ax.set_xlabel("x (m)", fontsize=8.5)
        ax.set_ylabel("y (m)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.set_title(f"({'ab'[r]}) 俯视 x-y · {case['label']} · ω=+540°/s（逆时针）",
                     fontsize=10.2, loc="left", color="#111827")
        note = (f"t_fire={tf:.2f}s → t_impact={ti:.2f}s (ToF {tof*1000:.0f}ms)\n"
                f"开火板 #{p_sel}（点积 {dot_f:+.2f} → {dot_i:+.2f}）· 命中板 #{p_hit}\n"
                f"实线=t_fire 时刻 4 板 · 虚线=t_impact 时刻 4 板")
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=7.2, color="#1f2937",
                va="bottom", ha="left",
                bbox=dict(facecolor="white", edgecolor="#d1d5db", alpha=0.9,
                          boxstyle="round,pad=0.35"))

        # ---- (b) 板面坐标 u-v（impact 时刻板 #p_hit）------------------------
        ax2 = axes[r, 1]
        ax2.set_facecolor("#fbfcfd")
        hw_mm = w_m * 500.0
        hh_mm = h_m * 500.0
        ax2.add_patch(Rectangle((-hw_mm, -hh_mm), 2 * hw_mm, 2 * hh_mm,
                                fc="#1f2937", ec="#0b1220", lw=1.2, alpha=0.92, zorder=2))
        for ucx in (-0.36 * w_m * 1000.0, 0.36 * w_m * 1000.0):
            bw_mm = 0.105 * w_m * 1000.0
            bh_mm = 0.82 * hh_mm
            ax2.add_patch(Rectangle((ucx - bw_mm / 2, -bh_mm / 2), bw_mm, bh_mm,
                                    fc="#f97316", ec="none", alpha=0.85, zorder=2.5))
        u_mm = float(h["u_mm"]); v_mm = float(h["v_mm"])
        col_q = "#16a34a" if hit_ok else "#dc2626"
        ax2.add_patch(Circle((u_mm, v_mm), 21.25, fc=(col_q, 0.0, 0.0, 0.0) if False else col_q,
                             alpha=0.22, ec=col_q, lw=1.5, zorder=3))
        ax2.plot([u_mm], [v_mm], marker="+" if hit_ok else "x", ms=8, mew=1.8,
                 color=col_q, zorder=4)
        ax2.axhline(0, color="#94a3b8", lw=0.6, ls=":", zorder=1)
        ax2.axvline(0, color="#94a3b8", lw=0.6, ls=":", zorder=1)
        u_span = max(105.0, abs(u_mm) + 48.0, hw_mm + 28.0)
        v_lo = min(-hh_mm - 30.0, v_mm - 38.0)
        v_hi = max(hh_mm + 30.0, v_mm + 38.0)
        ax2.set_xlim(-u_span, u_span)
        ax2.set_ylim(v_lo, v_hi)
        ax2.set_aspect("equal")
        ax2.grid(True, color="#e5e7eb", lw=0.6)
        ax2.set_xlabel("板面 u（沿板宽, mm）", fontsize=8.5)
        ax2.set_ylabel("板面 v（沿板高, mm）", fontsize=8.5)
        ax2.tick_params(labelsize=7.5)
        reason = led.get("failure_reason", "hit")
        detail = led.get("failure_detail", "")
        verdict = ("hit_touch=True · hit_strict=" + str(bool(h.get("hit_strict")))
                   if hit_ok else f"hit_touch=False · {reason}（{detail}）")
        ax2.set_title(f"({'cd'[r]}) 板面 u-v（impact 时刻板 #{p_hit}）· 弹丸圆 r=21.25 mm",
                      fontsize=10.2, loc="left", color="#111827")
        note2 = (f"u={u_mm:+.1f} mm, v={v_mm:+.1f} mm（板 {2*hw_mm:.1f}×{2*hh_mm:.1f} mm）\n"
                 f"{verdict}\n"
                 f"rect_dist={float(h.get('rect_dist_mm', 0.0)):.1f} mm")
        ax2.text(0.02, 0.02, note2, transform=ax2.transAxes, fontsize=7.2, color="#1f2937",
                 va="bottom", ha="left",
                 bbox=dict(facecolor="white", edgecolor="#d1d5db", alpha=0.9,
                           boxstyle="round,pad=0.35"))

    fig.suptitle("四板小陀螺 540°/s：两发弹丸的世界几何（真实运动状态 / 弹道 / 命中判定）",
                 fontsize=13.5, fontweight="bold", y=0.995)
    fig.text(0.5, 0.008,
             "颜色：橙=开火所选板（t_fire 实线）· 蓝虚线=t_impact 时刻板位 · 蓝弧=开火板在飞行期转过的角度 · "
             "橙色曲线=弹丸 xy 轨迹 · 圆/×=落点（绿=hit_touch，红=脱靶）",
             ha="center", va="bottom", fontsize=8.2, color="#4b5563")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.925, bottom=0.085, hspace=0.32, wspace=0.20)
    out_path = out_dir / "fig_world_geometry.png"
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"[fig] {out_path}  ({out_path.stat().st_size/1024:.0f} KB)")


# ---------------------------------------------------------------------------
# 图 5：基线 fire 控制器在 4 板下的失效（真实运行帧）
# ---------------------------------------------------------------------------
def build_fire_baseline(out_dir: Path):
    scn, res, tr = run_trace("spin4_540", 5.0, "small", 0, 3.0, "fire")
    picks = [0.51, 0.69, 0.72, 2.00]
    frames = [nearest_frame(tr["frames"], t) for t in picks]
    rend = FrameRenderer(scn)
    ctx = "4 板 · 540°/s · 5 m · 小装甲 · fire（基线）· seed 0"
    panels, titles = [], []
    for j, f in enumerate(frames):
        panels.append(rend.render(f, show_aim=False, context=ctx))
        evs = f["eval"]
        infov = _fmt_set(evs, "in_fov")
        det = _fmt_set(evs, "detected")
        if infov == "—":
            state = "可见板均出视场"
        elif det == "—":
            state = f"在视场 {infov} · 未检出"
        else:
            state = f"在视场 {infov} · 检出 {det}"
        titles.append(f"({'abcd'[j]}) t={f['t']:.2f} s · yaw {f['yaw_deg']:+.2f}° · {state}")
    compose_grid(out_dir / "fig_fire_baseline_frames.png", panels, 2,
                 suptitle="四板 540°/s · 5 m · 小装甲：基线 fire 控制器（换板→reset_tracker→云台外推出视场）",
                 panel_titles=titles)
    return res, tr


# ---------------------------------------------------------------------------
# 图 6：单板模型 540°/s（真实运行帧）
# ---------------------------------------------------------------------------
def build_single_plate(out_dir: Path):
    scn, res, tr = run_trace("spin_custom", 5.0, "small", 0, 0.4, "optimized",
                             scn_kw={"custom_spin_dps": 540.0, "plates": 1})
    picks = [0.00, 0.06, 0.12, 0.15]
    frames = [nearest_frame(tr["frames"], t) for t in picks]
    rend = FrameRenderer(scn)
    ctx = "单板 · 540°/s · 5 m · 小装甲 · optimized · seed 0"
    panels, titles = [], []
    HALF = 105.0
    for j, f in enumerate(frames):
        view = zoom_view_around_plate(rend, f, 0, HALF, HALF)
        panels.append(rend.render(f, show_aim=True, aim_label=False, context=ctx, view=view))
        dot = rend._lookup(f.get("dots") or {}, 0)
        ev = (f.get("eval") or {}).get("0")
        if ev is None:
            state = "背对（dot≤0.2，不评估）"
        elif ev.get("detected"):
            state = f"在视场 · 检出（p_det={float(ev['p_det']):.2f}）"
        elif ev.get("in_fov", False):
            state = f"在视场 · 未检出（p_det={float(ev['p_det']):.1e}，blur={float(ev['blur_px']):.0f}px）"
        else:
            state = "视场外"
        titles.append(f"({'abcd'[j]}) t={f['t']:.2f} s · 板 #0 点积 {dot:+.2f} · {state}")
    compose_grid(out_dir / "fig_single_plate_540.png", panels, 2,
                 suptitle="单板模型 540°/s · 5 m 小装甲：唯一板绕整机中心公转，0.15 s 内正对→背对（plates=1 · optimized）",
                 panel_titles=titles)
    return res, tr


# ---------------------------------------------------------------------------
# 图表（来自 out/spin4.json / out/spin1.json 的 3-seed 聚合）
# ---------------------------------------------------------------------------
def _load_agg(name: str):
    with open(AA_ROOT / "out" / name, encoding="utf-8") as f:
        return json.load(f)["aggregate"]


def _pool_arm(rows, ctrl: str, plate: str, dist: float):
    rs = [r for r in rows if r["controller"] == ctrl and r["plate"] == plate
          and abs(float(r["distance_m"]) - float(dist)) < 1e-6]
    shots = sum(int(r["shots_total"]) for r in rs)
    hits = sum(int(r["hits_touch_total"]) for r in rs)
    return hits, shots


def _failure_totals(rows):
    from collections import Counter
    shots = sum(int(r["shots_total"]) for r in rows)
    hits = sum(int(r["hits_touch_total"]) for r in rows)
    fc = Counter()
    for r in rows:
        for k, v in (r.get("failure_counts") or {}).items():
            fc[k] += int(v)
    spin = fc.get("spin", 0) + fc.get("motion", 0)
    aim = fc.get("aim_err", 0)
    quant = fc.get("quantize", 0)
    other = shots - hits - spin - aim - quant
    return dict(shots=shots, hits=hits, stab=spin, aim=aim, quant=quant, other=other)


def build_charts(out_dir: Path):
    from collections import Counter
    a4 = _load_agg("spin4.json")
    a1 = _load_agg("spin1.json")

    # ---- (1) hit_touch vs 距离 -------------------------------------------------
    colors = {360.0: "#2563eb", 540.0: "#f59e0b", 900.0: "#dc2626"}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=160, facecolor="white")
    for ax, plate in zip(axes, ("small", "large")):
        for w in (360.0, 540.0, 900.0):
            rows = sorted([r for r in a4 if r["controller"] == "optimized"
                           and float(r["omega_dps"]) == w and r["plate"] == plate],
                          key=lambda r: float(r["distance_m"]))
            xs = [float(r["distance_m"]) for r in rows]
            ys = [float(r["hit_rate_touch_pooled"]) * 100.0 for r in rows]
            ax.plot(xs, ys, marker="o", ms=4.5, lw=1.8, color=colors[w],
                    label=f"{int(w)}°/s")
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 5),
                            ha="center", fontsize=6.8, color=colors[w])
        ax.set_xticks([2, 3, 5, 7])
        ax.set_xlabel("距离 (m)")
        ax.set_ylabel("hit_touch (%)")
        ax.set_ylim(60, 104)
        ax.grid(True, color="#e5e7eb", lw=0.6)
        ax.set_title("小装甲（133.8×52.1 mm）" if plate == "small" else "大装甲（220×110 mm）",
                     fontsize=10.5)
        ax.legend(title="整机转速", fontsize=7.8, title_fontsize=7.8, loc="lower left")
    fig.suptitle("四板小陀螺 · optimized：hit_touch 随距离 / 转速（3 seeds 池化，每格 90 发）",
                 fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = out_dir / "fig_hit_vs_distance.png"
    fig.savefig(p, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"[fig] {p}  ({p.stat().st_size/1024:.0f} KB)")

    # ---- (2) 4 板 vs 单板 -------------------------------------------------------
    arms = [("4 板 optimized", a4, "optimized", "#2563eb"),
            ("4 板 fire", a4, "fire", "#93c5fd"),
            ("单板 optimized", a1, "optimized", "#dc2626"),
            ("单板 fire", a1, "fire", "#fca5a5")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=160, facecolor="white")
    dists = [2.0, 3.0, 5.0, 7.0]
    width = 0.2
    xbase = np.arange(len(dists))
    for ax, plate in zip(axes, ("small", "large")):
        for j, (label, rows, ctrl, col) in enumerate(arms):
            vals, notes = [], []
            for d in dists:
                hits, shots = _pool_arm(rows, ctrl, plate, d)
                vals.append(100.0 * hits / shots if shots > 0 else 0.0)
                notes.append(f"{shots}")
            xs = xbase + (j - 1.5) * width
            bars = ax.bar(xs, vals, width=width, color=col, label=label, edgecolor="none")
            for x, y, n in zip(xs, vals, notes):
                txt = f"{y:.0f}" if int(n) > 0 else "0发"
                ax.text(x, y + 1.5, txt, ha="center", va="bottom", fontsize=6.2,
                        color="#374151", rotation=90 if False else 0)
        ax.set_xticks(xbase)
        ax.set_xticklabels([f"{int(d)} m" for d in dists])
        ax.set_ylim(0, 118)
        ax.set_ylabel("hit_touch (%)")
        ax.grid(True, axis="y", color="#e5e7eb", lw=0.6)
        ax.set_title("小装甲" if plate == "small" else "大装甲", fontsize=10.5)
        ax.legend(fontsize=6.8, loc="upper right", ncol=2, framealpha=0.9)
    fig.suptitle("四板 vs 单板模型（整机转速 360/540/900 °/s 合并池化；柱顶数字=发弹数；“0发”=该条件下无弹）",
                 fontsize=11.6, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = out_dir / "fig_4v1_compare.png"
    fig.savefig(p, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"[fig] {p}  ({p.stat().st_size/1024:.0f} KB)")

    # ---- (3) 命中/失弹归因 -----------------------------------------------------
    rows_bar = [
        ("4 板 optimized", _failure_totals([r for r in a4 if r["controller"] == "optimized"])),
        ("4 板 fire", _failure_totals([r for r in a4 if r["controller"] == "fire"])),
        ("单板 optimized", _failure_totals([r for r in a1 if r["controller"] == "optimized"])),
        ("单板 fire", _failure_totals([r for r in a1 if r["controller"] == "fire"])),
    ]
    seg_keys = [("hits", "命中", "#22c55e"), ("aim", "aim_err", "#f59e0b"),
                ("quant", "quantize", "#8b5cf6"), ("stab", "spin / no_front", "#ef4444"),
                ("other", "其他", "#9ca3af")]
    fig, ax = plt.subplots(figsize=(10.6, 4.2), dpi=160, facecolor="white")
    ypos = np.arange(len(rows_bar))[::-1]
    for i, (label, t) in enumerate(rows_bar):
        left = 0.0
        total = max(1, t["shots"])
        for key, sname, col in seg_keys:
            v = t[key]
            if v <= 0:
                continue
            pct = 100.0 * v / total
            ax.barh(ypos[i], pct, left=left, height=0.56, color=col,
                    edgecolor="white", lw=0.8)
            if pct >= 4.5:
                ax.text(left + pct / 2.0, ypos[i], f"{sname}\n{v} 发 · {pct:.1f}%",
                        ha="center", va="center", fontsize=7.4,
                        color="white" if key in ("hits", "stab") else "#111827")
            left += pct
        ax.text(101.5, ypos[i], f"{t['shots']} 发", ha="left", va="center", fontsize=8.5,
                color="#111827")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{lab}\n({t['shots']} 发)" for lab, t in rows_bar], fontsize=8.5)
    ax.set_xlim(0, 112)
    ax.set_xlabel("占比 (%)")
    ax.grid(True, axis="x", color="#e5e7eb", lw=0.6)
    ax.set_title("命中 / 失弹归因（全部 24 单元 × 3 seeds 池化；failure_reason 口径）",
                 fontsize=11.2, loc="left")
    fig.text(0.012, 0.012,
             "4 板 optimized 的 145 发失弹全部为 crossed_plane_miss（aim_err 142 + quantize 3），无 no_front_crossing；"
             "单板模型在 360–900 °/s 下大量 no_front_crossing（板转到背面）。",
             fontsize=7.8, color="#4b5563")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    p = out_dir / "fig_failure_attribution.png"
    fig.savefig(p, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"[fig] {p}  ({p.stat().st_size/1024:.0f} KB)")

    # ---- (4) det_rate / in_fov_ratio vs 距离 ------------------------------------
    def avg(a, ctrl, plate, dist, key):
        rs = [r for r in a if r["controller"] == ctrl and r["plate"] == plate
              and abs(float(r["distance_m"]) - float(dist)) < 1e-6]
        return float(np.mean([r[key] for r in rs])) if rs else float("nan")

    series = [("4 板 optimized · 小", a4, "optimized", "small", "#2563eb", "-o"),
              ("4 板 optimized · 大", a4, "optimized", "large", "#60a5fa", "-s"),
              ("4 板 fire · 小", a4, "fire", "small", "#f97316", "--o"),
              ("单板 optimized · 小", a1, "optimized", "small", "#dc2626", ":o")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=160, facecolor="white")
    for ax, key, ylab, ttl in (
            (axes[0], "in_fov_ratio_mean", "in_fov_ratio", "(a) 在视场率（整板四角在 640×640 内）"),
            (axes[1], "det_rate_mean", "det_rate", "(b) 端到端检出率（帧口径）")):
        for label, rows, ctrl, plate, col, fmt in series:
            ys = [100.0 * avg(rows, ctrl, plate, d, key) for d in dists]
            ax.plot(dists, ys, fmt, ms=4.5, lw=1.6, color=col, label=label)
        ax.set_xticks(dists)
        ax.set_xlabel("距离 (m)")
        ax.set_ylabel(f"{ylab} (%)")
        ax.set_ylim(-2, 106)
        ax.grid(True, color="#e5e7eb", lw=0.6)
        ax.set_title(ttl, fontsize=10.2, loc="left")
    axes[0].legend(fontsize=7.2, loc="lower left")
    fig.suptitle("检测/视场随距离（整机转速 360/540/900 °/s 平均；3 seeds）",
                 fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = out_dir / "fig_det_fov.png"
    fig.savefig(p, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"[fig] {p}  ({p.stat().st_size/1024:.0f} KB)")

    # ---- (5) 各板命中分布（相位锁定效应）---------------------------------------
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=160, facecolor="white")
    omegas = [360.0, 540.0, 900.0]
    pcol = {0: "#2563eb", 1: "#f59e0b", 2: "#10b981", 3: "#8b5cf6"}
    x = np.arange(len(omegas))
    bottoms = np.zeros(len(omegas))
    totals = []
    mats = {}
    for w in omegas:
        hp = Counter()
        for r in a4:
            if r["controller"] == "optimized" and float(r["omega_dps"]) == w:
                for k, v in (r.get("hit_plate_counts") or {}).items():
                    hp[int(k)] += int(v)
        mats[w] = hp
        totals.append(sum(hp.values()))
    for k in range(4):
        vals = np.array([100.0 * mats[w].get(k, 0) / max(1, sum(mats[w].values()))
                         for w in omegas])
        ax.bar(x, vals, bottom=bottoms, width=0.55, color=pcol[k], label=f"板 #{k}")
        for xi, (v, b) in enumerate(zip(vals, bottoms)):
            if v >= 6:
                ax.text(xi, b + v / 2, f"#{k}\n{v:.0f}%", ha="center", va="center",
                        fontsize=7.4, color="white")
        bottoms += vals
    for xi, tot in enumerate(totals):
        ax.text(xi, 101.5, f"{tot} 中", ha="center", va="bottom", fontsize=8.2, color="#111827")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(w)}°/s" for w in omegas])
    ax.set_ylim(0, 112)
    ax.set_ylabel("命中占比 (%)")
    ax.grid(True, axis="y", color="#e5e7eb", lw=0.6)
    ax.set_title("4 板 optimized：各板命中占比（24 单元 × 3 seeds 池化）", fontsize=11.0, loc="left")
    ax.legend(fontsize=7.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
    fig.text(0.012, 0.030,
             "发弹节拍≈1 Hz 与自转周期近似相位锁定：360°/s（T=0.333 s，1 s=3 整圈）命中集中在 #0/#3（合计 96%）；",
             fontsize=7.2, color="#4b5563")
    fig.text(0.012, 0.008,
             "540°/s（T=0.667 s，1 s=1.5 圈）集中在 #0/#2（合计 73%）；900°/s（T=0.4 s）四板接近均匀（23–27%）。",
             fontsize=7.2, color="#4b5563")
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    p = out_dir / "fig_plate_hit_distribution.png"
    fig.savefig(p, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"[fig] {p}  ({p.stat().st_size/1024:.0f} KB)")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="渲染联盟赛仿真器真实运行帧/报告配图")
    ap.add_argument("--out-dir", default=str(FIG_DIR))
    ap.add_argument("--only", default="all",
                    help="all 或逗号分隔：rotation,shot_hit,shot_miss,geometry,fire_baseline,"
                         "single_plate,charts")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    only = None if args.only == "all" else set(args.only.split(","))

    def want(name):
        return only is None or name in only

    if want("rotation"):
        build_rotation(out)
    if want("shot_hit"):
        build_shot(out, motion="spin4_540", dist=5.0, plate="small", seed=0, shot_id=1,
                   seconds=1.5, fname="fig_shot_hit_5m_small.png", zoom_half=95)
    if want("shot_miss"):
        build_shot(out, motion="spin4_540", dist=7.0, plate="small", seed=0, shot_id=4,
                   seconds=4.8, fname="fig_shot_miss_7m_small.png", zoom_half=80)
    if want("geometry"):
        build_geometry(out)
    if want("fire_baseline"):
        build_fire_baseline(out)
    if want("single_plate"):
        build_single_plate(out)
    if want("charts"):
        build_charts(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
