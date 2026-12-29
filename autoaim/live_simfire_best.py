#!/usr/bin/env python3
"""真机 dry-run：识别/跟随 + 模拟发弹（双窗口分离，绝不发真弹）。

用途
----
NUC 真机测试时运行：相机取流 → 检测 → PnP → 目标锁定 → alpha-beta 平滑/前馈 →
串口下发**目标角**（`fire=False`，与 live_follow 同安全边界）。同时在主机侧用
`autoaim.simfire.SimFireEngine` **模拟发弹**：按 league_sim 的 4 板/单板世界模型、
42mm 弹道积分与 hit_touch/hit_strict 判据，计算“如果此刻开火会不会中、落在板面哪里”，
实时统计模拟命中率。**模拟结果不是实弹数据。**

两个可视化窗口（分离）
----------------------
- 窗口 A `SIMFIRE-A: detect/follow ...`：相机识别/跟随画面（检测框、锁定框、十字、
  HUD、模拟发弹简讯）。
- 窗口 B `SIMFIRE-B: sim fire ...`：发弹/弹道/命中率视图 —— 左：世界俯视图（靶机、
  4 板实时相位、在飞/历史弹道）；右：板面 (u,v) 落点散点 + 命中率/CEP/失败归因。

数据产物（契约外的扩展追踪，见 docs/plan/NUC_TO_SIM_DATA_SPEC_20261222.md）
--------------------------------------------------------------------------
`--trace <path>` 写扩展 JSONL（trace_v 2）：
  首行 `type=meta`（含契约 v1 meta 字段 + `simfire` 配置块）；
  之后 `type=frame` 行 = 契约 30 键 + `ext`（检测角点/完整 Pose/分项耗时/平滑器
  内部状态/MCU 状态/引擎状态）；
  `type=shot` 行 = 每次模拟发弹（决策/出膛/落点 u,v/命中/失败归因/弹道抽样）。
结束写 `simfire_summary.json`（`--sim-summary-out`，默认与 trace 同目录）。

安全：本程序没有真发弹路径；串口发送恒为 `link.send(yaw, pitch, False, 0)`。
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import yaml

from .camera import DahengCamera, SyntheticCamera, VideoCamera, OpenCVCamera
from .detector import OnnxDetector, ThresholdDetector, maybe_wrap_detector
from .pnp import PnPSolver
from .serial_link import SerialLink
from .yaw_filter import YawSmoother, KalmanSmoother
from .command_tx import CommandSender
from .delta_pacer import DeltaPacer, AbsTargetAccumulator
from .target_lock import TargetLock
from .cyclic_path import CyclicPathPlanner
from .model_spin import ModelSpinPlanner
from .exposure_sync import ExposureLagCalibrator
from .track_governor import (TrackingGovernor, gain_scales, damping_term, TRACK, COAST, LOST,
                             LEAD_SCALE, Q_SCALE)
from .motion_prediction import (MotionPredictor, YawLeadPredictor, bullet_tof_s,
                                AntiGyroMoveOverlayPredictor, ServoLeadPredictor,
                                DEFAULT_PARAMS as PRED_DEFAULT_PARAMS)
from .types import Frame, Detection
from .simfire import SimFireConfig, SimFireEngine, SIMFIRE_VERSION, _r
from .ballistics import Ballistics
from .aim_optimized import reconstruct_position, solve_launch_angles
from .live_follow import (
    TRACE_V, RECORD_FPS_MIN, RECORD_FPS_MAX, AsyncVideoWriter, TraceWriter,
    _map_det, _num, _int, _wrap180, _ascii, _wall_clock, _sha256_file, _git_rev,
    _build_trace_meta, _draw_recording_overlay, _rewrite_video_fps, _container_fps,
)

_AAS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ACTIVE_LOG_PATH = "~/live_simfire_detail.log"

# 绝对角协议限幅（2026-12-26 电控协议变更，编码器坐标，rad×1e-4）：
#   机械软限位（超了电控强制钳位）：yaw∈[-0.87377, 0.83524]rad = [-50.06°, 47.86°]
#                                    pitch∈[0.27829, 1.32734]rad = [15.94°, 76.05°]（pitch 越小越抬头）
#   视觉内部目标留余量（否则目标长期顶限位会让外环目标积分饱和）：
#     yaw∈[-0.84, 0.80]rad = [-48.13°, 45.84°]、pitch∈[0.32, 1.28]rad = [18.33°, 73.34°]
#   悬停/平衡点 pitch≈1.06~1.10rad ≈ 60.7~63.0°（旧实测 62.2° 一致）
#   串口解析层粗限幅：yaw ±1.5708、pitch [-1.0, 2.0]（正常目标不会被截断）
PITCH_SOFT_LIMIT_DEG = (18.33, 73.34)
YAW_SOFT_LIMIT_DEG = (-48.13, 45.84)


def _check_serial_scale_guard(ser_cfg: dict, allow: bool = False):
    """2026-12-25 协议比例安全阀：C 板当前为 rad×1e-4 上下行，scale 必须 ≈1.0。

    误设 0.17453/5.7296 曾把 pitch 放大 5.73× 导致云台乱飞；偏离 ±10% 默认拒绝启动，
    需显式 --allow-pitch-scale-comp 才放行（只改配置重跑时不会再踩坑）。
    """
    bad = []
    for _k in ("state_pitch_scale", "pitch_tx_scale"):
        try:
            _v = float((ser_cfg or {}).get(_k, 1.0))
        except (TypeError, ValueError):
            _v = float("nan")
        if not (0.9 <= _v <= 1.1):
            bad.append((_k, _v))
    if bad and not allow:
        raise SystemExit(
            "serial 角度比例偏离 1.0（当前 C 板为 rad 口径）："
            + ", ".join(f"{k}={v}" for k, v in bad)
            + "；如确需旧协议兼容补偿，请显式加 --allow-pitch-scale-comp")

WIN_A = "SIMFIRE-A: detect/follow (dry-run)"
WIN_B = "SIMFIRE-B: sim fire / ballistics / hit"


# ============================================================================
# 窗口 B：发弹 / 弹道 / 命中率视图（纯函数，便于单测/无头截图）
# ============================================================================
_BG = (26, 26, 30)
_PANEL = (38, 38, 44)
_GRID = (62, 62, 70)
_TXT = (225, 225, 225)
_DIM = (150, 150, 155)
_GREEN = (70, 220, 70)
_RED = (60, 70, 235)
_YEL = (0, 205, 255)
_CYAN = (220, 200, 60)
_WHITE = (245, 245, 245)


def _txt(img, s, xy, color=_TXT, scale=0.45, thick=1):
    cv2.putText(img, _ascii(s), (int(xy[0]), int(xy[1])), cv2.FONT_HERSHEY_SIMPLEX,
                float(scale), color, int(thick), cv2.LINE_AA)


def _alpha_cross(img, pt, col, size, thick, alpha=0.5):
    """局部 ROI alpha 混合画半透明十字（只在 ~30x30 小框内计算，几乎零耗时）。"""
    x, y = int(round(pt[0])), int(round(pt[1]))
    a = max(0.05, min(1.0, float(alpha)))
    r = int(max(4, size // 2 + thick + 1))
    H, W = img.shape[:2]
    x0, y0 = max(0, x - r), max(0, y - r)
    x1, y1 = min(W, x + r + 1), min(H, y + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    tmp = roi.copy()
    cv2.drawMarker(tmp, (x - x0, y - y0), col, cv2.MARKER_CROSS, int(size), int(thick), cv2.LINE_AA)
    cv2.addWeighted(roi, 1.0 - a, tmp, a, 0.0, roi)


def _alpha_rect(img, x0, y0, x1, y1, col, thick, alpha=0.55):
    """局部 ROI alpha 混合画半透明矩形框。"""
    a = max(0.05, min(1.0, float(alpha)))
    H, W = img.shape[:2]
    p0x, p0y = max(0, min(x0, x1) - 2), max(0, min(y0, y1) - 2)
    p1x, p1y = min(W, max(x0, x1) + 3), min(H, max(y0, y1) + 3)
    if p1x <= p0x or p1y <= p0y:
        return
    roi = img[p0y:p1y, p0x:p1x]
    tmp = roi.copy()
    cv2.rectangle(tmp, (int(x0) - p0x, int(y0) - p0y), (int(x1) - p0x, int(y1) - p0y),
                  col, int(thick), lineType=cv2.LINE_AA)
    cv2.addWeighted(roi, 1.0 - a, tmp, a, 0.0, roi)


def _shot_reveal_t(s: dict) -> float:
    """该发弹“到弹/结算”的时刻（相对引擎 t0，秒）：穿板用 t_impact，否则用 end_t。"""
    return float(s["t_impact"]) if s.get("t_impact") is not None else float(s["end_t"])


def _traj_upto(s: dict, t_rel_max: float):
    """抽稀轨迹 → 截至弹龄 t_rel_max 的 (x,y,z) 列表（含插值末点）。"""
    tr = s.get("traj") or []
    if not tr:
        return []
    out = []
    for i, p in enumerate(tr):
        if p[0] <= t_rel_max:
            out.append((p[1], p[2], p[3]))
        else:
            if i == 0:
                break
            p0 = tr[i - 1]
            dt = p[0] - p0[0]
            w = 0.0 if dt <= 1e-9 else min(1.0, max(0.0, (t_rel_max - p0[0]) / dt))
            out.append((p0[1] + w * (p[1] - p0[1]), p0[2] + w * (p[2] - p0[2]),
                        p0[3] + w * (p[3] - p0[3])))
            break
    return out


def pitch_drop_comp_deg(frac, bbox_h_ema_px, fy_px, max_deg=0.6):
    """弹丸下坠预留角（度，正=抬枪预留空间）：按平滑后的装甲板像高计算 frac 块板高的像素张角并限幅。

    2026-12-26 实测反馈：中心伺服 pitch 环原先把 c_err_pitch 压到 0（准星压在板心像素上），
    完全无下坠余量，实弹偏低约 1/6 块板高（0.052m/6 ≈ 8.7mm @3.4m ≈ 0.15–0.17° ≈ 屏幕 4px）。
    本补偿按平滑板高像素比例自适应距离缩放（板越远像高越小，所需角度也按比例缩小），避免写死角度。
    """
    if frac is None or float(frac) <= 0.0 or fy_px is None or float(fy_px) <= 1.0:
        return 0.0
    h = max(2.0, float(bbox_h_ema_px if bbox_h_ema_px is not None else 0.0))
    comp = math.degrees(math.atan2(float(frac) * h, float(fy_px)))
    return max(0.0, min(float(max_deg), comp))


def fire_pitch_with_comp(yaw_cmd_deg: float, pitch_cmd_deg: float, distance_m: float,
                         pivot, cam_offset_m: float, ball, bias_pitch_deg: float = 0.0) -> float:
    """视线指令角 (yaw,pitch) + PnP 距离 → **出膛俯仰**（含重力下坠补偿，真实火控口径）。

    与 `aim_optimized.solve_launch_angles(exact=True)` 同源：按 (yaw,pitch,d) 重建板心水平位置，
    再按水平距离查弹道表（`Ballistics.solve`）反解抬高的出膛俯仰。轨迹积分器在本模块用
    相同 v0/k_drag/g，若直瞄（无补偿）出膛会在 3 m 处低 ~200 mm 而必然脱靶，故此换算
    是“模拟发弹能体现命中率”的前提。`bias_pitch_deg` 正=抬高（对应实车 planner 偏置）。
    """
    tgt = reconstruct_position(float(yaw_cmd_deg), float(pitch_cmd_deg), float(distance_m),
                               np.asarray(pivot, float), float(cam_offset_m))
    _, pf, _ = solve_launch_angles(tgt, np.asarray(pivot, float), ball,
                                   bias_yaw_deg=0.0,
                                   bias_pitch_deg=float(bias_pitch_deg), exact=True)
    return float(pf)


class _SpinStableLead:
    """纯旋转段内部连续平滑中心 + 主切板方向小偏置（切断云台追跳变引发锁板乒乓的自激环）。

    直接用原始 yaw_raw 做准星基准会把单次切板 ±6° 跳变全量灌进电机，云台大幅摆动后反过来干扰画面
    锁定，造成切板方向正反乒乓、准星 9–12° 折返晃。改为内部对可见板方位中位数做低通平滑，基准不随
    单次切板跳变；方向由近 5s 切板跳变多数决投票得出，加 1.5° 前缘小偏置使准星偏离正中板缝。
    """

    def __init__(self, tau_s: float = 0.15, offset_deg: float = 1.5):
        self.tau = max(0.03, float(tau_s))
        self.off = float(offset_deg)
        self.y = None
        self.jumps = []
        self.last_jt = -1e9
        self.prev_med = None
        self._last_t = None
        self.off_lp = 0.0

    def mark_lost(self):
        self.jumps = []
        self.prev_med = None

    def update(self, t: float, yaw_raw: float, med_az, mode: str, servo_aim_des: float,
               reacquire: bool = False) -> float:
        if reacquire or med_az is None:
            return float(servo_aim_des)
        t = float(t)
        c = float(med_az)
        dt = 0.012 if self._last_t is None else max(0.002, min(0.1, t - self._last_t))
        if self.y is None:
            self.y = c
        else:
            self.y = _wrap180(self.y + (1.0 - math.exp(-dt / self.tau)) * _wrap180(c - self.y))
            if self.prev_med is not None and abs(_wrap180(c - self.prev_med)) > 3.0 and (t - self.last_jt) > 0.15:
                self.jumps.append((t, 1 if _wrap180(c - self.prev_med) > 0 else -1))
                self.last_jt = t
        self._last_t = t
        self.prev_med = c
        self.jumps = [q for q in self.jumps if t - q[0] < 5.0]
        if mode != "spin":
            return float(servo_aim_des)
        sgn_t = 0.0
        if len(self.jumps) >= 3:
            sgn_t = 1.0 if sum(q[1] for q in self.jumps) >= 0 else -1.0
        self.off_lp += (1.0 - math.exp(-dt / 0.3)) * (sgn_t - self.off_lp)
        return _wrap180(self.y + self.off_lp * self.off)


class _AzTrack:
    __slots__ = ('tid', 'pts', 'lt', 'ly', 'v', 'vt', 'vt_t', 'w', 'fit', 'ft')
    _nid = 1

    def __init__(self, t, az, w):
        self.tid = _AzTrack._nid
        _AzTrack._nid += 1
        self.pts = [(float(t), float(az))]
        self.lt = float(t)
        self.ly = float(az)
        self.v = 0.0
        self.vt = None
        self.vt_t = float(t)
        self.w = float(w)
        self.fit = None
        self.ft = -1e9


class _SmoothLockLead:
    """大板优先交切 + 每轨迹趋势/正弦增量预测直控。

    - 选板：以受击宽度（正面面积代理）为主打分，当前板可见时若另一块宽板优势明显（宽≥1.25倍或+7px）且持续
      占优≥0.25s、本板已持有≥0.45s，果断切到更大更好打的板；当前板丢失≥0.08s时从宽板中就近重选，短漏检不横跳。
    - 提前量：轨迹池按世界方位关联，每条物理轨迹独立保留干净历史（切板不混位置、切板当帧即可用已有弧段预测）。
      目标角 = 最新实测锚点 + 平滑趋势速度*Δt（足额平移提前量，不砍帽） + 高频正弦增量（1.0~3.2Hz，补偿小陀螺相位）。
      切板当帧位置与增量双双直达新板预测位置，不带旧板 lead。
    """

    def __init__(self, w_adv=1.15, min_sw_gap=0.18, lost_sw_s=0.06, h_eval_s=0.12,
                 win_t=0.40, win_h=1.15, f_lo=0.9, f_hi=3.2, tau_d_s=0.07):
        self.w_adv = float(w_adv)
        self.min_sw_gap = float(min_sw_gap)
        self.lost_sw_s = float(lost_sw_s)
        self.h_eval_s = float(h_eval_s)
        self.win_t = float(win_t); self.win_h = float(win_h)
        self.f_lo = float(f_lo); self.f_hi = float(f_hi)
        self.tau_d_s = float(tau_d_s)
        self.tracks = []
        self.sel_tr = None
        self.cur_tr = None
        self.cur_az = None
        self.last_sw_t = -1e9
        self.d_lp = None; self.r_lp = 0.0; self.last_tn = None
        self.hold_y = None; self.hold_v = 0.0; self.hold_t = None

    def _ingest(self, t, cands):
        act = [tr for tr in self.tracks if t - tr.lt <= 0.075]
        pairs = []
        for i, c in enumerate(cands):
            for tr in act:
                dt = max(1e-3, t - tr.lt)
                py = tr.ly + tr.v * min(dt, 0.05)
                d = abs(_wrap180(c['az'] - py))
                if d < 0.85:
                    pairs.append((d, i, tr))
        pairs.sort(key=lambda q: q[0])
        ui = set(); ut = set(); out = {}
        for d, i, tr in pairs:
            if i in ui or tr.tid in ut:
                continue
            az = cands[i]['az']
            yu = tr.ly + _wrap180(az - tr.ly)
            dt = max(1e-3, t - tr.lt)
            vi = _wrap180(yu - tr.ly) / dt
            tr.v = 0.7 * tr.v + 0.3 * max(-90.0, min(90.0, vi))
            tr.pts.append((t, yu))
            if len(tr.pts) > 400:
                tr.pts = tr.pts[-300:]
            tr.lt = t; tr.ly = yu; tr.w = cands[i]['w']
            out[i] = tr; ui.add(i); ut.add(tr.tid)
        for i, c in enumerate(cands):
            if i not in out:
                tr = _AzTrack(t, c['az'], c['w'])
                self.tracks.append(tr)
                out[i] = tr
        self.tracks = [tr for tr in self.tracks if t - tr.lt <= 0.7]
        return [out[i] for i in range(len(cands))]

    @staticmethod
    def _cont(pts, t_ref, win, gap):
        sub = [p for p in pts if t_ref - p[0] <= win]
        if not sub:
            return []
        s = 0
        for i in range(len(sub) - 1):
            if sub[i + 1][0] - sub[i][0] > gap:
                s = i + 1
        return sub[s:]

    def _pred_box(self, tr, t_eval):
        """模型预测 tr 在 t_eval 时刻的装甲板预测框：预测方位 az_p 与预测受击宽度 w_p。
        由正弦相位 s(t)=a·sin(wt)+b·cos(wt)（对应 sinθ）推算投影受击宽度（对应 cosθ）比值，并以当前实测宽度校准。"""
        vt = self._trend_v(tr, t_eval)
        hm = self._harm_model(tr)
        dt_e = max(0.0, t_eval - tr.lt)
        az_p = float(tr.ly + vt * dt_e)
        if hm is not None:
            fr, ca, cb, t_lf, amp = hm
            w = 2.0 * math.pi * fr
            ta = tr.lt - t_lf; te = t_eval - t_lf
            sa = ca * math.sin(w * ta) + cb * math.cos(w * ta)
            se = ca * math.sin(w * te) + cb * math.cos(w * te)
            az_p += (se - sa)
            A = max(1.2, amp)
            x0 = max(-0.95, min(0.95, sa / A)); x1 = max(-0.95, min(0.95, se / A))
            ratio = math.sqrt(max(0.08, 1.0 - x1 * x1)) / math.sqrt(max(0.08, 1.0 - x0 * x0))
            ratio = max(0.45, min(1.35, ratio))
            w_p = tr.w * ratio
        else:
            w_p = tr.w * 0.96
        return az_p, float(max(12.0, w_p))

    def select(self, t_cap, gy_cap, dets, fx, cx):
        t_cap = float(t_cap); gy_cap = float(gy_cap)
        cands = []
        for d in (dets or []):
            u = float(d.bbox[0]) + 0.5 * float(d.bbox[2])
            az = gy_cap + math.degrees(math.atan2(cx - u, fx))
            cands.append(dict(det=d, az=az, w=float(d.bbox[2]), u=u))
        trs = self._ingest(t_cap, cands) if cands else []
        for c, tr in zip(cands, trs):
            c['tr'] = tr
        if not cands:
            if self.cur_tr is not None and (t_cap - self.cur_tr.lt) >= self.lost_sw_s:
                self.cur_tr = None
                self.sel_tr = None
                return None, False
            self.sel_tr = None
            return None, False
        t_eval = t_cap + self.h_eval_s
        scored = []
        for i, c in enumerate(cands):
            tr = c['tr']
            az_p, w_p = self._pred_box(tr, t_eval)
            sc = w_p - 0.55 * abs(_wrap180(az_p - gy_cap))
            scored.append((sc, tr, az_p, w_p))
        scored.sort(key=lambda q: q[0], reverse=True)
        cur_item = None
        if self.cur_tr is not None and (t_cap - self.cur_tr.lt) <= 0.001:
            cur_item = next((q for q in scored if q[1] is self.cur_tr), None)
        chosen = None; sw = False
        if cur_item is None:
            lost_ok = self.cur_tr is None or (t_cap - self.cur_tr.lt) >= self.lost_sw_s
            if lost_ok and (t_cap - self.last_sw_t) >= 0.10:
                max_wp = max(q[3] for q in scored)
                good = [q for q in scored if q[3] >= 0.80 * max_wp]
                chosen = min(good, key=lambda q: abs(_wrap180(q[2] - gy_cap)))
                sw = True
        else:
            best = scored[0]
            if best[1] is not cur_item[1] and (t_cap - self.last_sw_t) >= self.min_sw_gap:
                better = (best[3] >= self.w_adv * cur_item[3]) or (best[3] >= cur_item[3] + 4.0)
                if cur_item[3] < 30.0 and best[3] >= cur_item[3] + 3.0:
                    better = True
                if better:
                    chosen = best; sw = True
            if chosen is None:
                chosen = cur_item
        if chosen is None:
            self.sel_tr = None
            return None, False
        if sw:
            self.last_sw_t = t_cap
        self.cur_tr = chosen[1]
        self.cur_az = chosen[1].ly
        self.sel_tr = chosen[1]
        prev_az = getattr(self, '_last_sel_az', None)
        is_sw = sw or (prev_az is not None and abs(_wrap180(chosen[1].ly - prev_az)) > 1.8)
        self._last_sel_az = chosen[1].ly
        return next(c['det'] for c in cands if c['tr'] is chosen[1]), bool(is_sw)

    def _trend_v(self, tr, t_now):
        ct = self._cont(tr.pts, tr.lt, self.win_t, 0.075)
        v_trend = tr.v
        if len(ct) >= 5 and (ct[-1][0] - ct[0][0]) >= 0.08:
            ts = np.array([p[0] - ct[-1][0] for p in ct])
            ys = np.array([p[1] for p in ct])
            v_trend = float(np.polyfit(ts, ys, 1)[0])
        dt_t = max(1e-3, tr.lt - tr.vt_t)
        if tr.vt is None or dt_t > 0.15:
            tr.vt = v_trend
        else:
            tr.vt += (1.0 - math.exp(-dt_t / 0.12)) * (max(-40.0, min(40.0, v_trend)) - tr.vt)
        tr.vt_t = tr.lt
        return max(-35.0, min(35.0, tr.vt))

    def _harm_model(self, tr):
        ph = self._cont(tr.pts, tr.lt, self.win_h, 0.08)
        if len(ph) < 10 or (ph[-1][0] - ph[0][0]) < 0.28:
            return None
        if tr.fit is None or tr.lt - tr.ft > 0.05:
            ts = np.array([p[0] - ph[-1][0] for p in ph])
            ys = np.array([p[1] for p in ph])
            best = None
            for fr in np.linspace(self.f_lo, self.f_hi, 26):
                w = 2.0 * math.pi * fr
                X = np.column_stack([np.ones_like(ts), ts, np.sin(w * ts), np.cos(w * ts)])
                reg = np.diag([1e-6, 0.25 * len(ts), 3e-3, 3e-3])
                c = np.linalg.solve(X.T @ X + reg, X.T @ ys)
                sse = float(np.sum((ys - X @ c) ** 2))
                if best is None or sse < best[0]:
                    best = (sse, fr, c)
            f0 = best[1]
            for fr in np.linspace(max(self.f_lo, f0 - 0.06), min(self.f_hi, f0 + 0.06), 9):
                w = 2.0 * math.pi * fr
                X = np.column_stack([np.ones_like(ts), ts, np.sin(w * ts), np.cos(w * ts)])
                reg = np.diag([1e-6, 0.25 * len(ts), 3e-3, 3e-3])
                c = np.linalg.solve(X.T @ X + reg, X.T @ ys)
                sse = float(np.sum((ys - X @ c) ** 2))
                if sse < best[0]:
                    best = (sse, fr, c)
            _, fr, c = best
            tr.fit = (float(fr), float(c[2]), float(c[3]), ph[-1][0], float(math.hypot(c[2], c[3])))
            tr.ft = tr.lt
        return tr.fit

    def lead(self, t_cap, y_meas, switched, t_target=None):
        t_cap = float(t_cap)
        tr = self.sel_tr
        if tr is None:
            return self.hold(t_cap)
        tt = float(t_target) if t_target is not None else (t_cap + 0.30)
        tn = t_cap + 0.016
        dt_n = 0.012 if self.last_tn is None else max(0.001, min(0.08, tn - self.last_tn))
        self.last_tn = tn
        v_use = self._trend_v(tr, tn)
        hm = self._harm_model(tr)
        d_rot = r_rot = 0.0
        if hm is not None:
            fr, ca, cb, t_lf, _amp = hm
            w = 2.0 * math.pi * fr
            tau_a = tr.lt - t_lf; tau_t = tt - t_lf
            d_rot = ca * (math.sin(w * tau_t) - math.sin(w * tau_a)) + cb * (math.cos(w * tau_t) - math.cos(w * tau_a))
            r_rot = w * ca * math.cos(w * tau_t) - w * cb * math.sin(w * tau_t)
        dt_lead = max(0.0, tt - tr.lt)
        d_raw = max(-10.0, min(10.0, v_use * dt_lead + d_rot))
        r_raw = max(-40.0, min(40.0, v_use + r_rot))
        if switched or self.d_lp is None:
            self.d_lp = d_raw; self.r_lp = r_raw
        else:
            a_d = 1.0 - math.exp(-dt_n / self.tau_d_s)
            self.d_lp += a_d * (d_raw - self.d_lp)
            self.r_lp += a_d * (r_raw - self.r_lp)
        y0 = float(tr.ly)
        des = float(_wrap180(y0 + self.d_lp))
        ff = float(max(-40.0, min(40.0, self.r_lp)))
        self.hold_y = y0; self.hold_v = v_use; self.hold_t = t_cap
        return des, ff

    def hold(self, t_cap):
        t_cap = float(t_cap)
        if self.hold_y is None or self.hold_t is None:
            return None, 0.0
        dt_h = min(0.25, max(0.0, t_cap - self.hold_t))
        vh = self.hold_v * math.exp(-dt_h / 0.18)
        return float(_wrap180(self.hold_y + self.hold_v * dt_h * 0.75)), float(max(-30.0, min(30.0, vh)))


class _CarEKFPlanner:
    """整车圆周 EKF + 解析射击轨迹 + 五次多项式切板过渡规划器。

    融合参考：陈君 rm_auto_aim / FYT 整车 EKF（惯性系多板观测融合 cx,cy,vx,vy,θ,ω,r，单板漏检不切目标、
    其他可见板继续约束车心/相位/角速度）+ 同济 sp_vision_25 射击轨迹（y_shoot(t)=y_target(t+H)，
    切板显式五次多项式过渡段限最大速度/加速度、跟随段贴合射击轨迹）+ COD 迎面板/离开板不对称选板与 Lock 防抖。
    接口与 _StickyLeadLock 对齐：select() / lead() / hold()，全部关键参数支持在线热调，可用 mode='sticky' 热回退。
    """

    def __init__(self, n_slots=4, r_init=0.25, lost_s=0.45, min_hold_s=0.6,
                 pos_alpha=0.35, max_lead_deg=4.0, gate_deg=1.8):
        self.n_slots = max(2, int(n_slots))
        self.slot_step = 2.0 * math.pi / self.n_slots
        self.r_init = float(r_init)
        self.lost_s = float(lost_s)
        self.min_hold_s = float(min_hold_s)
        self.pos_alpha = float(pos_alpha)
        self.max_lead_deg = float(max_lead_deg)
        self.gate_deg = float(gate_deg)
        # EKF 专有参数（由主循环在线热键同步）
        self.asso_gate_m = 0.24
        self.acc_max_dps2 = 260.0
        self.force_sw_t = 0.0
        self.slew_rad_s = 0.5
        self.left_sw_en = 1.0
        self.r_meas = 0.075        # 观测噪声标准差 m
        # 状态
        self.x = None              # [cx, cy, vx, vy, theta, omega, r]
        self.P = None
        self.last_ekf_t = None
        self.first_t = None
        self.d_ref = None
        self.slot_obs_t = {}
        self.slot_w = {}
        self.cur_slot = None
        self.held_since = -1e9
        self.cur_az = None; self.az = None
        self.des_last = None; self.r_lp = 0.0
        self.y_plan = None; self.v_plan = 0.0
        self.anchor_az = None; self._anchor_tc = None
        self.env_lo = None; self.env_hi = None; self._env_obs_hist = []
        self.pf = None; self.vf = 0.0; self.d_sw = 0.0; self._last_pf_t = None
        self.bridge_mode = 'hold'   # 'hold'=漏检锚原地保持 | 'dm'=按模型增量桥接（由热键/测试指定）
        self.anchor_alpha = 0.5
        self.anchor_tid = None      # 当前位置锚对应的检测器航迹 ID（同 ID 优先，杜绝门限内暗中换贴邻板）
        self.v_f = 0.0              # 位置锚实测匹配序列的低通滤波速度 deg/s（用于漏检桥接与平移提前量）
        self.a_hist = []            # 当前连续匹配段的 (t_cap, z_unwrap) 历史
        self.w_cur = 40.0           # 当前锁定板实测宽度 EMA（窄板救援判据）
        self.trans_lead_s = 0.0     # 平移/运动提前时间 s（热参 trans_lead_s）
        self.trans_v_dead = 2.0     # 提前量速度软死区 deg/s（热参 trans_v_dead）
        self.bridge_max_deg = 1.5   # 漏检桥接累计最大偏移 deg（防漂远）
        self.qt_seg = None         # (t0, T, y0, v0, a3, a4, a5)
        self._sw_dirty = False
        self.pnp = None            # 主循环注入 PnPSolver（多板 3D 距离解算）
        self.pitch_cap = None
        self.last_best_az = None

    # ---------- 基础几何与模型传播 ----------
    @staticmethod
    def _cont(val, ref):
        return float(ref + _wrap180(float(val) - float(ref)))

    @staticmethod
    def _xy_to_az(x, y):
        return math.degrees(math.atan2(-float(x), float(y)))

    def _slot_pos(self, x, slot, t_off=0.0):
        cx, cy, vx, vy, th, om, r = (float(v) for v in x)
        cx_q = cx + vx * t_off; cy_q = cy + vy * t_off
        phi = th + om * t_off + float(slot) * self.slot_step
        return cx_q + r * math.cos(phi), cy_q + r * math.sin(phi)

    def _slot_az(self, x, slot, t_off=0.0):
        sx, sy = self._slot_pos(x, slot, t_off)
        return self._xy_to_az(sx, sy)

    def _prop_state(self, tq):
        if self.x is None:
            return None
        dt = max(-0.12, min(0.65, float(tq) - float(self.last_ekf_t)))
        x = np.array(self.x, dtype=float, copy=True)
        x[0] += x[2] * dt; x[1] += x[3] * dt; x[4] += x[5] * dt
        return x

    def est_freq(self):
        return None

    # ---------- EKF 预测与量测更新 ----------
    def _predict_ekf(self, t_cap):
        if self.x is None or self.last_ekf_t is None:
            self.last_ekf_t = float(t_cap)
            return
        dt = max(0.0, min(0.25, float(t_cap) - float(self.last_ekf_t)))
        if dt <= 0.0:
            return
        self.x[0] += self.x[2] * dt; self.x[1] += self.x[3] * dt; self.x[4] += self.x[5] * dt
        self.x[4] = (self.x[4] + math.pi) % (2.0 * math.pi) - math.pi
        F = np.eye(7)
        F[0, 2] = dt; F[1, 3] = dt; F[4, 5] = dt   # 交叉协方差使 vx,vy,omega 可被位置/相位观测修正
        dt2 = dt * dt
        # 合理量级过程噪声（平移/转速随机游走扩散受限，靠自适应 boost 短时应对变速急停，防长期扩散发散）
        q = np.array([0.005 * dt2, 0.005 * dt2, 0.04 * dt, 0.04 * dt,
                      0.004 * dt, 0.06 * dt, 0.0004 * dt])
        q[5] *= float(getattr(self, '_q_om_boost', 1.0))
        self.P = F @ self.P @ F.T + np.diag(q)
        # 协方差对角线上限保护（防止长期未观测导致 P 无界膨胀）
        p_cap = np.array([0.8, 0.8, 0.35, 0.35, 0.4, 3.0, 0.015])
        np.fill_diagonal(self.P, np.minimum(np.diag(self.P), p_cap))
        self.last_ekf_t = float(t_cap)

    def _h_and_H(self, slot, x_state=None):
        xs = self.x if x_state is None else x_state
        phi = float(xs[4]) + float(slot) * self.slot_step
        r = float(xs[6])
        hx = float(xs[0]) + r * math.cos(phi)
        hy = float(xs[1]) + r * math.sin(phi)
        H = np.zeros((2, 7))
        H[0, 0] = 1.0; H[1, 1] = 1.0
        H[0, 4] = -r * math.sin(phi); H[0, 6] = math.cos(phi)
        H[1, 4] = r * math.cos(phi);  H[1, 6] = math.sin(phi)
        return np.array([hx, hy]), H

    def _ekf_update(self, slot, ox, oy):
        z = np.array([float(ox), float(oy)])
        zh, H = self._h_and_H(slot)
        y = z - zh
        S = H @ self.P @ H.T + np.diag([self.r_meas ** 2, self.r_meas ** 2])
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[6] = max(0.12, min(0.45, float(self.x[6])))   # 装甲板半径物理夹紧
        self.x[5] = max(-12.0, min(12.0, float(self.x[5])))  # 角速度物理夹紧 rad/s
        self.x[4] = (self.x[4] + math.pi) % (2.0 * math.pi) - math.pi
        I_KH = np.eye(7) - K @ H
        R = np.diag([self.r_meas ** 2, self.r_meas ** 2])
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T   # Joseph 形式保正定性

    def _init_omega_grid(self, obs_by_t, cx, cy):
        """冷启动角速度粗搜索：用近 0.3s 多帧多板观测对 (theta0, w) 打分，迅速收敛初值避免 EKF 慢收敛。"""
        if len(obs_by_t) < 6:
            return None, None
        ts = [q[0] for q in obs_by_t]
        if ts[-1] - ts[0] < 0.20:
            return None, None
        t_ref = ts[-1]
        best = None
        for w in np.linspace(-7.0, 7.0, 71):
            if abs(w) < 0.25:
                continue
            # 旋转不变代价：观测点绕车心按角速度 w 旋转 dt 后应靠近下一帧某观测点（不依赖绝对槽位编号）
            sse = 0.0; cnt = 0
            for (t0, p0), (t1, p1) in zip(obs_by_t[-12:-1], obs_by_t[-11:]):
                dtm = max(1e-3, t1 - t0)
                ang_step = w * dtm
                for (x0, y0) in p0:
                    a0 = math.atan2(y0 - cy, x0 - cx)
                    # 每个观测点旋转 ang_step 后应靠近 p1 中某点
                    xa = cx + (x0 - cx) * math.cos(ang_step) - (y0 - cy) * math.sin(ang_step)
                    ya = cy + (x0 - cx) * math.sin(ang_step) + (y0 - cy) * math.cos(ang_step)
                    dmin = min(math.hypot(xa - x1, ya - y1) for (x1, y1) in p1)
                    sse += dmin * dmin; cnt += 1
            if cnt and (best is None or sse < best[0]):
                best = (sse, float(w))
        if best is None:
            return None, None
        # 取当前时刻最接近某观测点的槽位相位作 theta 初值
        last_pts = obs_by_t[-1][1]
        th0 = math.atan2(last_pts[0][1] - cy, last_pts[0][0] - cx)
        return th0, best[1]

    # ---------- 选板与切板接口 ----------
    def _slot_facing(self, slot, tq):
        xq = self._prop_state(tq)
        cx, cy, vx, vy, th, om, r = (float(v) for v in xq)
        dt = max(-0.12, min(0.65, float(tq) - float(self.last_ekf_t)))
        phi = th + om * dt + slot * self.slot_step
        sx = cx + vx * dt + r * math.cos(phi)
        sy = cy + vy * dt + r * math.sin(phi)
        # 外法线与指向相机向量 (0-sx, 0-sy) 的夹角余弦：越大越正对相机（可击打）
        dist = max(0.3, math.hypot(sx, sy))
        f_now = (-(sx * math.cos(phi)) - (sy * math.sin(phi))) / dist
        # 0.15s 后的朝向余弦，用于区分迎面板（朝向变好）与离开板（朝向变差）
        dt2 = dt + 0.15
        phi2 = th + om * dt2 + slot * self.slot_step
        sx2 = cx + vx * dt2 + r * math.cos(phi2); sy2 = cy + vy * dt2 + r * math.sin(phi2)
        f_next = (-(sx2 * math.cos(phi2)) - (sy2 * math.sin(phi2))) / max(0.3, math.hypot(sx2, sy2))
        az = self._xy_to_az(sx, sy)
        return az, float(f_now), float(f_next - f_now)

    def _slot_score(self, slot, t_cap, unseen):
        az, f_now, df = self._slot_facing(slot, t_cap)
        seen = unseen < 0.12
        sc = 2.4 * f_now + (0.35 if df > 0.003 else (-0.35 if df < -0.003 else 0.0))
        if seen:
            sc += 0.25
        if az is None:
            return -999.0, az
        if self.last_best_az is not None:
            sc -= 0.04 * abs(_wrap180(az - self.last_best_az))  # 同分微偏当前目标方位，防抖
        return sc, az

    def select(self, t_cap, gy_cap, dets, fx, cx):
        t_cap = float(t_cap); gy_cap = float(gy_cap)
        # 1) 由全部可见板方位构造观测 (az 很干净；距离取 PnP 但夹在慢中值附近抑制深度跳变)
        raw_obs = []
        for d in dets:
            u = float(d.bbox[0]) + 0.5 * float(d.bbox[2]); w = float(d.bbox[2])
            az = gy_cap + math.degrees(math.atan2(float(cx) - u, float(fx)))
            dist_d = None
            if self.pnp is not None:
                try:
                    pose = self.pnp.solve(d, gy_cap, self.pitch_cap if self.pitch_cap is not None else 0.0, t_cap)
                    if pose is not None and pose.valid and pose.distance_m is not None and 0.5 < float(pose.distance_m) < 12.0:
                        dist_d = float(pose.distance_m)
                except Exception:
                    dist_d = None
            if dist_d is None and w > 2.0:
                dist_d = float(fx) * 0.15 / w  # 兜底估距
            raw_obs.append((d, az, dist_d, w))
        if not raw_obs:
            # 整帧无检测：EKF 纯模型预测，准星走规划器（不跳不冻结在空地）
            if self.x is not None:
                self._predict_ekf(t_cap)
            if self.cur_slot is not None and self.x is not None:
                az_m = self._slot_az(self.x, self.cur_slot, 0.0)
                self.az = az_m; self.cur_az = az_m
            return None, False
        d_meds = sorted(o[2] for o in raw_obs if o[2] is not None)
        d_now = d_meds[len(d_meds) // 2] if d_meds else (self.d_ref or 3.0)
        self.d_ref = float(d_now) if self.d_ref is None else (0.94 * self.d_ref + 0.06 * float(d_now))
        obs = []
        for d, az, dd, w in raw_obs:
            dd_c = max(self.d_ref - 0.30, min(self.d_ref + 0.30, float(dd or self.d_ref)))
            ox = -dd_c * math.sin(math.radians(az)); oy = dd_c * math.cos(math.radians(az))
            obs.append((d, az, ox, oy, w))
        self._last_obs = obs

        # 2) EKF 初始化 / 预测 / 多槽位关联更新
        if self.x is None:
            mx = sum(o[2] for o in obs) / len(obs); my = sum(o[3] for o in obs) / len(obs)
            # 可见板均值略偏近相机侧，让 cx,cy 初值稍微远离原点一点更接近车心
            scale_c = 1.05
            cx0, cy0 = mx * scale_c, my * scale_c
            ref0 = min(obs, key=lambda o: abs(_wrap180(o[1] - gy_cap)))
            th0 = math.atan2(ref0[3] - cy0, ref0[2] - cx0)
            self.x = np.array([cx0, cy0, 0.0, 0.0, th0, 0.0, self.r_init], dtype=float)
            self.P = np.diag([0.25, 0.25, 2.0, 2.0, 0.8, 12.0, 0.02])
            self.last_ekf_t = t_cap; self.first_t = t_cap
            self._obs_hist = []
            self._init_w_done = False
            self._q_om_boost = 1.0
        self._predict_ekf(t_cap)
        # 冷启动角速度快速粗搜（前 ~0.6s 最多做几次，避免初始 omega=0 收敛慢）
        if not hasattr(self, '_obs_hist'):
            self._obs_hist = []
        self._obs_hist.append((t_cap, [(o[2], o[3]) for o in obs]))
        self._obs_hist = [q for q in self._obs_hist if t_cap - q[0] <= 0.35]
        if not getattr(self, '_init_w_done', True) and (t_cap - self.first_t) >= 0.24:
            th_w, w_est = self._init_omega_grid(self._obs_hist, float(self.x[0]), float(self.x[1]))
            if w_est is not None:
                self.x[5] = float(w_est) * 0.7
                self._init_w_done = True
            elif (t_cap - self.first_t) > 0.9:
                self._init_w_done = True

        # 预测各槽位位置做贪心全局最近关联（每槽位最多配一块板）
        pairs = []
        for j, o in enumerate(obs):
            for s_i in range(self.n_slots):
                sx, sy = self._slot_pos(self.x, s_i, 0.0)
                d_m = math.hypot(o[2] - sx, o[3] - sy)
                pairs.append((d_m, j, s_i))
        pairs.sort(key=lambda q: q[0])
        used_o = set(); used_s = set(); matched_pairs = []
        max_d_m = 0.0
        for d_m, j, s_i in pairs:
            if j in used_o or s_i in used_s:
                continue
            if d_m <= float(self.asso_gate_m):
                used_o.add(j); used_s.add(s_i)
                matched_pairs.append((s_i, j, d_m))
                max_d_m = max(max_d_m, d_m)
        # 自适应 Q：关联残差偏大说明车在变速/急停，临时放大 omega 过程噪声加快跟上
        self._q_om_boost = 5.0 if max_d_m > 0.09 else 1.0
        if matched_pairs:
            self.last_any_match_t = t_cap
        elif getattr(self, 'last_any_match_t', None) is None:
            self.last_any_match_t = t_cap
        for s_i, j, d_m in matched_pairs:
            self._ekf_update(s_i, obs[j][2], obs[j][3])
            self.slot_obs_t[s_i] = t_cap
            self.slot_w[s_i] = 0.7 * float(self.slot_w.get(s_i, obs[j][4])) + 0.3 * obs[j][4]
        self.P = 0.5 * (self.P + self.P.T)

        # 车心几何软约束（不做硬坐标箱截断！）：旋转中心到每块板的位置距离恒为半径 r(0.12~0.45m)，
        # 因此车心绝不可能漂到离当前可见板簇中心几米远的地方；超界则向板簇中心按比例柔和拉回。
        mx_o = sum(o[2] for o in obs) / len(obs); my_o = sum(o[3] for o in obs) / len(obs)
        cx_t = mx_o * 1.04; cy_t = my_o * 1.04
        dc_err = math.hypot(float(self.x[0]) - cx_t, float(self.x[1]) - cy_t)
        if dc_err > 0.25:
            pull = min(0.5, 0.12 + 0.15 * (dc_err - 0.25))
            self.x[0] = float(self.x[0]) + pull * (cx_t - float(self.x[0]))
            self.x[1] = float(self.x[1]) + pull * (cy_t - float(self.x[1]))

        obs_azs = [o[1] for o in obs]
        # 3) 计算每槽位评分 + 接地判定（模型槽位方位必须落在某块真实可见板附近，否则不能作为切板目标）
        scores = {}; azs_s = {}; unseen_s = {}; az_err_s = {}
        for s_i in range(self.n_slots):
            ut = t_cap - float(self.slot_obs_t.get(s_i, -1e9))
            unseen_s[s_i] = ut
            sc, az_s = self._slot_score(s_i, t_cap, ut)
            ae = min(abs(_wrap180(az_s - oa)) for oa in obs_azs) if obs_azs else 99.0
            az_err_s[s_i] = float(ae)
            grounded = ae < 2.2
            scores[s_i] = float(sc) + (0.8 if grounded else -1.5)
            azs_s[s_i] = az_s
        grounded_alts = lambda excl: [s_i for s_i in range(self.n_slots) if s_i != excl and az_err_s[s_i] < 2.2]

        sw = False
        reinit_model = False
        # 全局模型失联/车心偏离过大时重初始化 EKF（成熟跟踪器通用 NIS/全目标失联 reset 保护）
        if (t_cap - float(getattr(self, 'last_any_match_t', t_cap))) > 0.35 or dc_err > 0.9:
            self.x = np.array([cx_t, cy_t, 0.0, 0.0, float(self.x[4]), float(self.x[5]) * 0.5,
                               max(0.16, min(0.34, float(self.x[6])))], dtype=float)
            self.P = np.diag([0.15, 0.15, 1.0, 1.0, 0.4, 4.0, 0.01])
            self.last_ekf_t = t_cap; self.last_any_match_t = t_cap
            self.slot_obs_t = {}; self._off_since = None
            # 用可见板初始槽位相位对齐并重配一次 slot_obs_t
            for s_i in range(self.n_slots):
                az_s = self._slot_az(self.x, s_i, 0.0)
                if min(abs(_wrap180(az_s - oa)) for oa in obs_azs) < 2.5:
                    self.slot_obs_t[s_i] = t_cap
            reinit_model = True

        sw = False
        # 初次锁定：在好宽板中选离准星最近的可见板，位置锚直接落到该实测板方位，无初始摆动
        if self.cur_slot is None or self.anchor_az is None:
            mw = max(o[4] for o in obs)
            good = [o for o in obs if o[4] >= max(28.0, 0.65 * mw)] or obs
            best_o = min(good, key=lambda o: abs(_wrap180(o[1] - gy_cap)))
            self.cur_slot = int(min(range(self.n_slots),
                                   key=lambda s_i: abs(_wrap180(self._slot_az(self.x, s_i, 0.0) - best_o[1]))))
            self.held_since = t_cap
            self.anchor_az = float(best_o[1]); self.last_anchor_meas_t = t_cap
            self.y_plan = self.anchor_az; self.v_plan = 0.0; self.des_last = self.anchor_az
            m_az_now = self._slot_az(self.x, self.cur_slot, 0.0)
            self._bridge_maz = m_az_now; self._anchor_tc = t_cap
            self.qt_seg = None; self._sw_dirty = False
            self.anchor_tid = getattr(best_o[0], 'target_id', None)
            self.az = m_az_now; self.cur_az = m_az_now
            return best_o[0], False

        held_t = t_cap - self.held_since
        m_az_now = self._slot_az(self.x, self.cur_slot, 0.0)
        prev_maz = getattr(self, '_bridge_maz', None)
        dm = _wrap180(m_az_now - prev_maz) if prev_maz is not None else 0.0
        # 位置锚直接按“模型增量预测锚位 + 方位邻近门限”匹配原物理板（不依赖刚体槽位索引是否一致）
        last_ma = float(getattr(self, 'last_anchor_meas_t', self.held_since))
        dt_miss = max(0.0, t_cap - last_ma)
        # 用位置锚自身滤波速度预测当前锚位（不依赖刚体槽位 dm，避免槽位重配跳变污染位置锚）
        pred_anchor = self.anchor_az + self.v_f * min(dt_miss, 0.12)
        gate_az = min(3.0, max(0.8, float(self.gate_deg) + 2.0 * min(dt_miss, 0.2) + abs(self.v_f) * min(dt_miss, 0.15) * 0.6))
        az_diffs = [abs(_wrap180(o[1] - pred_anchor)) for o in obs]
        j_best = int(min(range(len(obs)), key=lambda j: az_diffs[j]))
        # 同 ID 优先（上交“同 id > 重置预测器”原则）：锁定航迹 ID 仍在画面且方位偏差合理时只认该 ID，拒绝邻板勾走锚点
        tid_js = [j for j, o in enumerate(obs)
                  if self.anchor_tid is not None and getattr(o[0], 'target_id', None) == self.anchor_tid]
        cur_j = None
        if tid_js:
            j_tid = int(min(tid_js, key=lambda j: az_diffs[j]))
            if az_diffs[j_tid] <= max(2.5, gate_az):
                cur_j = j_tid
        if cur_j is None and az_diffs[j_best] <= gate_az:
            # 同 ID 匹配不上（如旧 ID 挂到远端侧板）时仍允许门限内就近匹配，绝不把位置锚饿死在未匹配态
            cur_j = j_best

        do_sw = False; switch_o = None
        if held_t >= float(self.min_hold_s):
            # 1) 窄板/好板救援（热参 left_sw_en 控制）：当前锁的板变窄侧（w_cur<30px）或邻板明显更宽好打时，及时切到又宽又近的可见板
            if abs(float(self.left_sw_en)) > 0.5:
                alts_q = []
                for j, o in enumerate(obs):
                    if cur_j is not None and j == cur_j:
                        continue
                    dist_az = abs(_wrap180(o[1] - self.anchor_az))
                    if dist_az < 1.8:
                        continue
                    # 只往上游（新板转入一侧）预切，不往正在转出的下游追板，防往返互跳
                    if abs(self.v_f) > 4.0 and _wrap180(o[1] - self.anchor_az) * (-self.v_f) <= 0.0:
                        continue
                    if o[4] >= max(32.0, 1.28 * self.w_cur) and (self.w_cur < 30.0 or o[4] >= 1.45 * self.w_cur):
                        alts_q.append(o)
                if alts_q:
                    # 综合宽度与跳距：优先宽且离当前锚近的板，限制每次换板不过远
                    switch_o = min(alts_q, key=lambda o: -o[4] + 4.0 * abs(_wrap180(o[1] - self.anchor_az)))
                    do_sw = True
            # 2) 原板持续未匹配达到 lost_s：换到当前好宽板中离准星/锚最近的可见板
            if not do_sw and cur_j is None and dt_miss >= float(self.lost_s):
                mw = max(o[4] for o in obs)
                good = [o for o in obs if o[4] >= max(28.0, 0.6 * mw)] or obs
                switch_o = min(good, key=lambda o: abs(_wrap180(o[1] - gy_cap)) + 0.15 * abs(_wrap180(o[1] - pred_anchor)))
                do_sw = True

        if do_sw and switch_o is not None:
            self.anchor_az = float(switch_o[1])
            self.anchor_tid = getattr(switch_o[0], 'target_id', None)
            self.cur_slot = int(min(range(self.n_slots),
                                   key=lambda s_i: abs(_wrap180(self._slot_az(self.x, s_i, 0.0) - self.anchor_az))))
            self.held_since = t_cap; self.last_anchor_meas_t = t_cap
            self.w_cur = float(switch_o[4]); self.v_f = 0.0; self.a_hist = [(t_cap, self.anchor_az)]
            self._bridge_ref_az = self.anchor_az; self._last_sel_t = t_cap
            # 切板切换到“下一个板（新板）的预测值”：新板实测位置锚 + 新槽位整车模型在未来前瞻时间 H_sw_p 内的预测方位增量
            # 不带任何旧板速度/旧 d_lp；五次多项式过渡终点正好落在新板预测瞄准点
            H_sw_p = max(0.12, float(getattr(self, 'trans_lead_s', 0.1)))
            xq_new = self._prop_state(t_cap + H_sw_p)
            m0_new = self._slot_az(self.x, self.cur_slot, 0.0)
            mq_new = self._slot_az(xq_new, self.cur_slot, 0.0) if xq_new is not None else m0_new
            cap_l = float(getattr(self, 'max_lead_deg', 2.2))
            self._sw_init_dlp = max(-cap_l, min(cap_l, _wrap180(mq_new - m0_new)))
            self.d_lp = self._sw_init_dlp; self.d_lp_target = self._sw_init_dlp
            self.pf = float(self.anchor_az); self.vf = 0.0; self.d_sw = float(self._sw_init_dlp); self._last_pf_t = t_cap
            self._sw_dirty = True; self.qt_seg = None
            chosen_det = switch_o[0]; sw = True
            m_az_now = self._slot_az(self.x, self.cur_slot, 0.0)
        else:
            dt_step = 0.011 if getattr(self, '_last_sel_t', None) is None else max(0.001, min(0.1, t_cap - self._last_sel_t))
            self._last_sel_t = t_cap
            # 单一连续 α-β 滤波状态 (pf, vf)：绝不在“OLS 满点/欠点”两套公式间跳变；速度由残差小增益 β 平滑更新
            if self.pf is None:
                self.pf = float(self.anchor_az); self.vf = 0.0
            dt_u = dt_step if self._last_pf_t is None else max(0.004, min(0.06, t_cap - self._last_pf_t))
            self._last_pf_t = t_cap
            if cur_j is not None:
                pred_p = self.pf + self.vf * dt_u
                z_u = pred_p + _wrap180(obs[cur_j][1] - pred_p)
                res = max(-0.7, min(0.7, z_u - pred_p))
                al_ab = max(0.15, min(0.65, float(getattr(self, 'ab_alpha', 0.40))))
                # 硬过阻尼保护：离散极点为实数的临界条件 β_crit = 2-α-2√(1-α)，强制 β ≤ 0.8·β_crit，
                # 从数学结构上杜绝 α-β 欠阻尼复共轭极点与前瞻正反馈自激（如之前 α=0.45,β=0.08 引发的 2.40Hz 振荡）。
                _bcrit = max(0.005, 2.0 - al_ab - 2.0 * math.sqrt(max(0.0, 1.0 - al_ab)))
                be_ab = max(0.005, min(0.8 * _bcrit, float(getattr(self, 'ab_beta', 0.03))))
                self.pf = pred_p + al_ab * res
                self.vf = max(-35.0, min(35.0, self.vf + be_ab * res / dt_u))
                self.anchor_az = self.pf
                self.v_f = self.vf
                self.last_anchor_meas_t = t_cap
                self.w_cur = 0.75 * self.w_cur + 0.25 * float(obs[cur_j][4])
                self.a_hist = [(t_cap, z_u)]
                self._bridge_ref_az = self.anchor_az
                chosen_det = obs[cur_j][0]
                if not tid_js:
                    self.anchor_tid = getattr(obs[cur_j][0], 'target_id', None)
            else:
                # 漏检：速度按 0.35s 时间常数阻尼衰减，位置平滑滑行且累计偏移限幅（不冻结后猛跳、不漂到板缝）
                self.vf *= math.exp(-dt_step / 0.35)
                self.pf = self.pf + self.vf * dt_step
                ref_b = getattr(self, '_bridge_ref_az', self.pf)
                off_b = max(-float(self.bridge_max_deg), min(float(self.bridge_max_deg), _wrap180(self.pf - ref_b)))
                self.pf = ref_b + off_b
                self.anchor_az = self.pf; self.v_f = self.vf
                # 观测框 sticky：旧 tid 还在就继续用它，不在邻板间来回跳导致 yaw_raw 抖动
                same_tid_o = [o for o in obs if self.anchor_tid is not None and getattr(o[0], 'target_id', None) == self.anchor_tid]
                chosen_det = (min(same_tid_o, key=lambda o: abs(_wrap180(o[1] - self.pf))) if same_tid_o
                              else min(obs, key=lambda o: abs(_wrap180(o[1] - self.pf))))[0]

        self._bridge_maz = m_az_now; self._anchor_tc = t_cap
        self.az = m_az_now; self.cur_az = m_az_now
        self.last_best_az = float(self.anchor_az)
        return chosen_det, bool(sw)

    # ---------- 射击轨迹与五次多项式过渡 ----------
    def _v_eff(self):
        """低通锚速度扣除软死区后的有效速度（静止/微抖时精确为 0，防静止提前量抖动）。"""
        v = float(getattr(self, 'v_f', 0.0))
        dead = max(0.0, float(getattr(self, 'trans_v_dead', 2.0)))
        return math.copysign(max(0.0, abs(v) - dead), v) if abs(v) > dead else 0.0

    def _shooting_y_at(self, t_wall):
        # 期望瞄准点 = 当前位置锚 + 已平滑的提前量偏移 d_lp
        y = float(self.anchor_az if self.anchor_az is not None else (self.des_last or 0.0)) + float(getattr(self, 'd_lp', 0.0))
        ref = self.des_last if self.des_last is not None else y
        return self._cont(y, ref)

    def _build_quintic(self, t0, y0, v0):
        """显式搜索过渡时间 T：满足单段峰值速度 <= v_max、峰值加速度 <= acc_max_dps2 的最短 T。"""
        v_max = max(8.0, math.degrees(max(0.2, float(self.slew_rad_s))) * 0.90)
        a_max = max(60.0, float(self.acc_max_dps2))
        cand_T = [float(self.force_sw_t)] if float(self.force_sw_t) > 0.05 else list(np.linspace(0.10, 0.50, 41))

        def coeffs(T):
            # 终点预测到 t0+T 时刻的锚点位置（anchor + v_f*T）+ 当前平滑提前量，避免移动板在过渡末端留下滞后阶跃
            a_now = float(self.anchor_az)
            p1 = self._cont(a_now + self.v_f * float(T) + float(getattr(self, 'd_lp', 0.0)), y0)
            v1 = max(-v_max, min(v_max, self._v_eff()))
            A = p1 - (y0 + v0 * T); B = v1 - v0
            M = np.array([[T ** 3, T ** 4, T ** 5],
                          [3 * T ** 2, 4 * T ** 3, 5 * T ** 4],
                          [6 * T, 12 * T ** 2, 20 * T ** 3]])
            sol = np.linalg.solve(M, np.array([A, B, 0.0]))
            return float(sol[0]), float(sol[1]), float(sol[2])

        chosen = None
        for T in cand_T:
            T = max(0.05, float(T))
            try:
                a3, a4, a5 = coeffs(T)
            except Exception:
                continue
            vs = [abs(v0 + 3 * a3 * tau ** 2 + 4 * a4 * tau ** 3 + 5 * a5 * tau ** 4)
                  for tau in np.linspace(0.0, T, 21)]
            accs = [abs(6 * a3 * tau + 12 * a4 * tau ** 2 + 20 * a5 * tau ** 3)
                    for tau in np.linspace(0.0, T, 21)]
            seg = (t0, T, float(y0), float(v0), a3, a4, a5)
            if chosen is None:
                chosen = seg
            if max(vs) <= v_max and max(accs) <= a_max:
                chosen = seg
                break
        return chosen

    def lead(self, t_cap, y_meas, switched, t_target=None):
        t_cap = float(t_cap)
        self._h_sh = 0.0
        if self.anchor_az is None:
            return (self.des_last, self.r_lp) if self.des_last is not None else (None, 0.0)
        v_max = max(8.0, math.degrees(max(0.2, float(self.slew_rad_s))) * 0.90)

        # 1) 无后级相位滞后的直线回归预测：取当前锁定板最近连续匹配段（间隔≤0.06s）的 W_fit 窗口做 OLS，
        #    直接评估回归线在 t_cap + trans_lead_s 时刻的位置（截距与斜率同拟合给出，不在后面再叠位置/速度 EMA 拖慢相位）。
        prev_tl = getattr(self, '_last_lead_t', None)
        dt_l = 0.011 if prev_tl is None else max(0.002, min(0.05, t_cap - prev_tl))
        self._last_lead_t = t_cap
        start_seg = bool(switched or self._sw_dirty)
        self._sw_dirty = False
        # 严格按射击轨迹公式 yaw_shoot(t_wall) = yaw_target(t_wall + ToF + t_delay)：
        # pf 对应滤波状态时刻 pf_t（曝光 t_cap 附近），先推进到当前下发墙钟 wall_now 得当前位置 pos_now，
        # 再叠加速度 * (ToF + trans_lead_s[电控/下位机控制滞后补偿秒数，默认0.06s])。
        # 旧写法只加 vf*trans_lead_s 漏掉了 wall_now - t_cap 的 ~83ms 链路时间，导致平移实际瞄在弹着点之前。
        H_extra = max(0.0, min(0.25, float(getattr(self, 'trans_lead_s', 0.06))))
        tof_s = max(0.05, min(0.6, float(getattr(self, 'tof_now_s', 0.20))))
        if self.pf is None:
            self.pf = float(self.anchor_az)
        if not start_seg:
            self.d_sw = float(getattr(self, 'd_sw', 0.0)) * math.exp(-dt_l / 0.12)
        else:
            self.d_sw = float(getattr(self, '_sw_init_dlp', self.d_sw))
        wall_now = float(getattr(self, 'wall_now', t_cap))
        pf_t = float(getattr(self, '_last_pf_t', t_cap) or t_cap)
        dt_to_now = max(0.0, min(0.25, wall_now - pf_t))
        v_use = max(-40.0, min(40.0, float(self.vf)))
        pos_now = float(self.pf) + v_use * dt_to_now
        lead_extra = max(-float(self.max_lead_deg), min(float(self.max_lead_deg),
                         v_use * (tof_s + H_extra) + self.d_sw))
        y_target = pos_now + lead_extra
        v_sh = max(-40.0, min(40.0, v_use))
        v_sh = max(-35.0, min(35.0, v_use + (self.d_sw - getattr(self, '_d_sw_prev', self.d_sw)) / max(dt_l, 0.002)))
        self._d_sw_prev = self.d_sw
        self.d_lp = _wrap180(y_target - self.anchor_az)
        self.d_lp_target = self.d_lp

        # 1b) 稳定横向包络（车横向宽度内）：0.8s 滑窗内所有观测板方位的极值 + 小幅 margin，
        #     不随单帧只剩一个框而塌缩；纯旋转预测与准星目标绝不被允许跑出该边界。
        env_hist = [(tt0, az0) for (tt0, az0) in getattr(self, '_env_obs_hist', []) if t_cap - tt0 <= 0.8 and t_cap >= tt0]
        for o in getattr(self, '_last_obs', []) or []:
            env_hist.append((t_cap, float(o[1])))
        # 同一时刻多板点也限制列表长度防膨胀（0.8s*~100fps*3板 < 250 点，足够小）
        self._env_obs_hist = env_hist[-600:]
        if env_hist and float(getattr(self, 'span_lim_en', 1.0)) > 0.5:
            _m = float(getattr(self, 'span_margin_deg', 0.15))
            self.env_lo = min(q[1] for q in env_hist) - _m
            self.env_hi = max(q[1] for q in env_hist) + _m
            if self.env_hi - self.env_lo < 2.0:
                _c = 0.5 * (self.env_lo + self.env_hi)
                self.env_lo, self.env_hi = _c - 1.0, _c + 1.0
        else:
            self.env_lo = self.env_hi = None

        # 2) 滚动目标跟随（不开环死背旧五次多项式终点！）：每帧用最新位置锚 + 平滑提前量生成活的目标曲线，
        #    并夹紧在车横向包络内，再以 pos_alpha 平滑 + v_max 单步速度预算逼近，保证既跟移动板又不往过期坐标冲。
        # 快速自转时内收包络（只守车横向中间约 74% 区域，不往最外侧陡侧板跑，解决“转快了锁两侧”）
        _lo_lim, _hi_lim = self.env_lo, self.env_hi
        om_abs = abs(float(self.x[5])) if self.x is not None else 0.0
        if self.env_lo is not None and self.env_hi is not None and (om_abs > 1.2 or abs(self.vf) > 6.0):
            _span = self.env_hi - self.env_lo
            _lo_lim = self.env_lo + 0.13 * _span
            _hi_lim = self.env_hi - 0.13 * _span

        y_sh = float(y_target)
        y_sh = self._cont(y_sh, self.y_plan if self.y_plan is not None else y_sh)
        if _lo_lim is not None and _hi_lim is not None:
            lo_u = y_sh + _wrap180(_lo_lim - y_sh)
            hi_u = y_sh + _wrap180(_hi_lim - y_sh)
            lo_u, hi_u = min(lo_u, hi_u), max(lo_u, hi_u)
            if hi_u - lo_u < 40.0:
                y_sh = min(hi_u, max(lo_u, y_sh))
        al = max(0.05, min(1.0, float(self.pos_alpha)))
        self.qt_seg = None
        self.y_plan = y_sh if self.y_plan is None else (self.y_plan + al * (y_sh - self.y_plan))

        # 规划输出单步速度预算限幅 + 最终输出包络硬夹紧：任何帧目标角都不会跳出车横向包络或单帧猛拽
        prev_yp = getattr(self, '_yplan_out_prev', None)
        if prev_yp is not None:
            step_lim = max(0.08, v_max * dt_l)
            dyp = _wrap180(float(self.y_plan) - prev_yp)
            if abs(dyp) > step_lim:
                self.y_plan = prev_yp + math.copysign(step_lim, dyp)
        if _lo_lim is not None and _hi_lim is not None:
            ref_y = self.y_plan
            lo_u = ref_y + _wrap180(_lo_lim - ref_y)
            hi_u = ref_y + _wrap180(_hi_lim - ref_y)
            lo_u, hi_u = min(lo_u, hi_u), max(lo_u, hi_u)
            if hi_u - lo_u < 40.0:
                self.y_plan = min(hi_u, max(lo_u, ref_y))
        self._yplan_out_prev = float(self.y_plan)
        self.v_plan = float(max(-v_max, min(v_max, float(v_sh))))
        self.des_last = float(self.y_plan)
        self.r_lp = float(self.v_plan)
        return self.des_last, self.r_lp

    def hold(self, t_cap):
        if self.des_last is None:
            return None, 0.0
        return float(self.des_last), float(self.r_lp * 0.4)


class _CycleOrbitLock(_CarEKFPlanner):
    """纯正弦周期轨道循环自瞄（谐波振荡器 + 慢速最小二乘锁频/锁幅/锁相）。

    每 0.35s 在固定参考时刻 t0_epoch 上拟合最近 ~4s 连续轨迹的正弦 y=c0+a*sin(w(t-t0))+b*cos(w(t-t0))，
    拟合参数慢速 EMA 更新；两次拟合之间输出严格是同一解析正弦函数——相邻周期波形严格重复、无切板、无锚点跳变。
    瞄准点在 wall_now + ToF（+ 热键 trans_lead_s 额外补偿）处取值，速度前馈给解析导数。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.s0_hist = []
        self.harm_t0 = None; self.harm_w = 2.0 * math.pi * 0.5
        self.harm_c = None   # [c0, a, b] 相对 harm_t0 的参数
        self._last_fit_t = None

    def _fit_harmonic(self, t_now):
        pts = [q for q in self.s0_hist if 0.0 <= t_now - q[0] <= 4.0]
        if len(pts) < 25 or (pts[-1][0] - pts[0][0]) < 1.2:
            return
        ts = np.array([q[0] - t_now for q in pts]); ys = np.array([q[1] for q in pts])
        # 围绕当前均值解包防跨 180 环绕
        y0 = ys[0]; ys_u = np.array([y0 + _wrap180(v - y0) for v in ys])
        best = None
        for f in np.linspace(0.25, 1.6, 46):
            w = 2.0 * math.pi * float(f)
            X = np.column_stack([np.ones(len(ts)), np.sin(w * ts), np.cos(w * ts)])
            try:
                c = np.linalg.lstsq(X, ys_u, rcond=None)[0]
            except Exception:
                continue
            sse = float(np.sum((ys_u - X @ c) ** 2))
            if best is None or sse < best[0]:
                best = (sse, w, c)
        if best is None:
            return
        _, w_new, _ = best
        # 在固定 t0_epoch 表达（若尚未建 t0 则用当前 t_now 建），参数才可跨次 EMA 平滑
        if self.harm_t0 is None or self.harm_c is None:
            self.harm_t0 = float(t_now)
            self.harm_w = float(w_new)
        else:
            self.harm_w = 0.75 * float(self.harm_w) + 0.25 * float(w_new)
        w = self.harm_w
        rel = ts + (t_now - self.harm_t0)   # = 样本时刻 - harm_t0
        X = np.column_stack([np.ones(len(rel)), np.sin(w * rel), np.cos(w * rel)])
        c_new = np.linalg.lstsq(X, ys_u, rcond=None)[0]
        # 振幅合理性约束（相对中心偏移）防偶发拟合拉飞：中心慢速贴近车心估计
        amp = math.hypot(float(c_new[1]), float(c_new[2]))
        if amp < 0.8 or amp > 12.0:
            return
        if self.harm_c is None:
            self.harm_c = np.array(c_new, dtype=float)
        else:
            self.harm_c = 0.65 * self.harm_c + 0.35 * np.array(c_new, dtype=float)

    def select(self, t_cap, gy_cap, dets, fx, cx):
        t_cap = float(t_cap)
        super().select(t_cap, gy_cap, dets, fx, cx)
        if self.x is None or not dets:
            return (dets[0] if dets else None), False
        # 模型预测当前轨道槽位 0 方位用于采集该轨道上的实测样本（样本沿同一条轨道曲线关联，幅值稳定在轨道宽度内）
        az_m_now = self._slot_az(self.x, 0, 0.0)
        # 将观测方位解包到当前模型方位附近并取最贴近者，组成连续轨道观测流
        cand_z = []
        for d in dets:
            u = float(d.bbox[0]) + 0.5 * float(d.bbox[2])
            az = gy_cap + math.degrees(math.atan2(float(cx) - u, float(fx)))
            cand_z.append((abs(_wrap180(az - az_m_now)), az, d))
        # 记录中值/模型附近的轨道方位样本（用当帧可见板方位中与轨道最近者，简单跟踪正弦包络；采用所有可见板方位的中值作车心+正弦趋势流更稳，但不同板相位不同，这里取最贴近模型预测的单板方位）
        cand_z.sort(key=lambda q: q[0])
        if cand_z[0][0] < 3.0:
            z_u = az_m_now + _wrap180(cand_z[0][1] - az_m_now)
            self.s0_hist.append((t_cap, z_u))
            self.s0_hist = [q for q in self.s0_hist if t_cap - q[0] <= 4.5]
        self.az = az_m_now; self.cur_az = az_m_now
        # 若模型样本不足（刚启动），用当前最宽可见板初始化谐波中心趋势
        self._fit_harmonic(t_cap)
        return cand_z[0][2], False

    def _harm_at(self, tq):
        if self.harm_c is None or self.harm_t0 is None:
            return self.des_last, 0.0
        ph = self.harm_w * (float(tq) - self.harm_t0)
        c0, a, b = float(self.harm_c[0]), float(self.harm_c[1]), float(self.harm_c[2])
        y = c0 + a * math.sin(ph) + b * math.cos(ph)
        v = self.harm_w * (a * math.cos(ph) - b * math.sin(ph))
        return float(y), float(v)

    def lead(self, t_cap, y_meas, switched, t_target=None):
        if self.harm_c is None:
            if self.des_last is not None:
                return self.des_last, self.r_lp
            return (y_meas if y_meas else None), 0.0
        wall_now = float(getattr(self, 'wall_now', t_cap + 0.08))
        tof_s = max(0.08, min(0.5, float(getattr(self, 'tof_now_s', 0.21))))
        tq = wall_now + tof_s + float(getattr(self, 'trans_lead_s', 0.0))
        yq, vq = self._harm_at(tq)
        # 解析正弦本身极平滑（单频纯周期），直接贴合解析曲线，pos_alpha 仅留极轻数值平滑
        al = max(0.5, min(1.0, float(self.pos_alpha)))
        self.y_plan = yq if self.y_plan is None else (self.y_plan + al * _wrap180(yq - self.y_plan))
        self.des_last = float(self.y_plan)
        self.r_lp = max(-60.0, min(60.0, float(vq)))
        return self.des_last, self.r_lp

    def hold(self, t_cap):
        if self.des_last is None:
            return None, 0.0
        return self.lead(float(t_cap), None, False)


class _OnlineTuner:
    """在线参数热加载：监听 JSON 文件 mtime，无需重启即可在线改参/切模式。
    默认监听 /tmp/aa_live_tune.json（环境变量 AA_TUNE_JSON 可改路径）。
    """
    DEFAULTS = {
        "mode": "sticky",          # sticky（新稳锁预测） | old_smooth（旧版平滑层） | orig（原版TargetLock+ServoLead直出）
        "lost_s": 0.18,            # 原板连续漏检多少秒才允许换板
        "min_hold_s": 0.3,         # 两次切板之间最短间隔
        "max_lead_deg": 2.5,       # 圆周预测提前量总限幅 deg
        "lead_h_scale": 0.5,       # 圆周预测前瞻时域缩放（1.0=按 yaw_horizon 全弹着时域外推，0=不提前）
        "pos_alpha": 0.55,         # 实测位置锚点平滑权重
        "tau_d_s": 0.05,           # 提前量增量平滑时间常数 s
        "gate_deg": 1.4,           # 重捕原板匹配门限 deg（锚在当前锁定位置）
        "win_s": 0.9,              # 正弦拟合窗口 s
        "gov_kp": 0.0,             # >0 时在线覆盖 yaw 软着陆 gov_kp
        "car_ekf_gate_m": 0.24,    # car_ekf 模式：EKF 多槽位关联门限 m
        "ab_alpha": 0.25,          # car_ekf 位置锚 α-β 滤波位置增益（过阻尼小增益防 2.4Hz 自激）
        "ab_beta": 0.012,          # car_ekf 位置锚 α-β 滤波速度增益（须低于临界阻尼 βcrit=2-α-2√(1-α)，防欠阻尼谐振泵能）
        "car_acc_max_dps2": 260.0, # car_ekf 模式：五次多项式切板过渡段最大加速度上限 deg/s^2
        "car_sw_t": 0.0,           # car_ekf 模式：>0.05 强制切板过渡时长 s；0=按速度/加速度上限自动搜索
        "pitch_ff_scale": 0.0,     # pitch 模型速度前馈热调系数（默认0：只走原像素P+D，避免带滞后的pitch_raw速度估计闭环泵能；热调可试 0~0.6）
        "slew_rad_s": 2.0,         # yaw 上位机限速 rad/s（切板快速到位后稳压）
        "sim_spin_dps": 0.0,       # 窗口B转速（|值|<1 纯由装甲板轨迹自动计算，车停当帧停转；|值|>=1 才手动强制覆盖）
        "cam_lag_ms": 65.0,        # 曝光-编码器对齐补偿 ms（覆盖启动参数；实测最优 55~78ms，原 3ms 会混入云台运动假信号）
        "left_sw_en": 1.0,         # 上游预切开关（随窗口B方向联动预切新转出的好板，0=关）
        "left_min_diff_deg": 3.0,  # 预切目标与当前锁定的最小方位差（实测相邻板差~6°，3°滤除同板抖动）
        "left_max_diff_deg": 8.0,  # 预切最大方位差（覆盖真实相邻板 6° 偏移，原4°会漏掉真板）
        "left_min_w_px": 38.0,     # 预切目标最小可击打受击宽度 px
        "left_w_ratio": 1.08,      # 上游板宽度相对当前锁定宽度的优势倍率
        "left_dir_force": 0.0,     # 预切方向覆盖（0=自动跟随窗口B识别的 wb_sync.sign，±1 强制指定方向）
        "span_lim_en": 1.0,        # 纯旋转横向包络约束（1=预测位置绝不出车左右边界，0=关闭）
        "span_margin_deg": 0.4,    # 横向包络边界外小余量 deg
        "trans_lead_s": 0.0,       # 非旋转线速度前馈时域 s（真机实测差分外推在折返/切板时产生3~4°假提前量致晃，默认0关闭）
        "trans_v_dead": 2.0,       # 平移速度软死区 deg/s（|v|低于死区提前量为0，静止不注入抖动）
        "sw_hold_pos_s": 0.18,     # 切板落地后柔锚过渡窗口 s：窗口内位置锚用小步长平滑，防刚压中又被观测抖动拽回
        "cyc_horizon_s": 0.42,     # mode='cyclic'：从曝光时刻到弹着时刻的目标时域 s（真机交叉验证最优 ~0.42）
        "cyc_cap_dps": 25.0,       # mode='cyclic'：周期曲线斜率上限 deg/s（低于 0.5rad/s=28.65deg/s，保证电机跟得上）
        "cyc_ema": 0.25,           # mode='cyclic'：傅里叶谐波系数 EMA 平滑系数
        "cyc_off_alpha": 0.1,      # mode='cyclic'：曲线慢残差修正系数（吸收慢漂）
        "cyc_win_s": 3.0,
        "ms_l_comp_s": 0.01,       # mode='model_spin'：发送+电机系统群延迟补偿 s（真机实测群延迟 ~0.05s 且有 ff 前馈，0.14 会超前板 ~2°；真机闭环标定最优 ~0.01）
        "ms_max_orient_deg": 45.0, # mode='model_spin'：槽位朝向角窗口 deg（|delta_angle| 小于该值才可被选中）
        "ms_stick_deg": 1.0,       # mode='model_spin'：已选槽位角度滞回优势 deg（防相邻槽位抖动）
        "ms_v1": 0.2,              # mode='model_spin'：车心位置加速度过程噪声（小陀螺车心近静止，小值防幻影横移）
        "ms_v2": 0.1,              # mode='model_spin'：公转角加速度过程噪声（锁稳公转角速度 w ~2.7rad/s）
        "ms_adaptive_v1": 200.0,   # mode='model_spin'：自适应车心过程噪声系数（v1=max(ms_v1, ms_adaptive_v1*|v_center|^2)，平移时自动放开圆心跟随）          # mode='cyclic'：相位折叠拟合窗口 s
        "ms_sel_min_hold_s": 0.2,  # mode='model_spin'：选中槽位最短驻留 s（起转瞬态防 A-B-A 来回切槽；切出 70° 外仍立即放行）
        "ms_lead_max_rate_dps": 32.0,  # mode='model_spin'：非切板模型目标速率上限 deg/s（切板当帧仍直达，只压非切板甩飞）
        "ms_reanchor_err_deg": 6.0,    # mode='model_spin'：观测与模型槽位中位失配超过该值判定漂移
        "ms_reanchor_hold_s": 0.2,     # mode='model_spin'：失配持续该秒数后用当前真实观测重建 EKF 立即拉回真板
        "ms_lead_obs_guard_deg": 5.0,  # mode='model_spin'：lead 目标离最近真实观测板的最大允许偏差 deg（硬护栏）
        "ov_style": 1.0,           # 画面绘制样式：1=紫框实测+紫十字/绿框预测+绿十字/红十字准星；0=旧版绘制（支持在线热切换）
        "ov_cross_alpha": 0.5,     # 十字不透明度：0.5=半透明（可在线热调）
        "ov_cross_scale": 1.0,     # 十字长度倍率：1.0=当前短十字（可在线热调）
        "ov_box_alpha": 0.55,      # 紫框/绿框不透明度：0.55=半透明（可在线热调）
    }

    def __init__(self, path=None):
        self.path = str(path or os.environ.get("AA_TUNE_JSON", "/tmp/aa_live_tune.json"))
        self.mtime = -1
        self.gen = 0
        self.cur = dict(self.DEFAULTS)
        self._last_stat = 0.0
        try:
            if not os.path.exists(self.path):
                _tp = self.path + ".init.tmp"
                with open(_tp, "w") as _f:
                    json.dump(self.DEFAULTS, _f, ensure_ascii=False, indent=2)
                os.replace(_tp, self.path)
        except Exception:
            pass
        self.poll(force=True)

    def poll(self, force=False):
        now = time.time()
        if not force and (now - self._last_stat) < 0.05:
            return
        self._last_stat = now
        try:
            mt = os.stat(self.path).st_mtime_ns
        except Exception:
            return
        if mt == self.mtime:
            return
        try:
            with open(self.path, "r") as f:
                d = json.load(f)
            if isinstance(d, dict):
                self.mtime = mt
                self.cur.update(d)
                self.gen += 1
        except Exception:
            pass

    def get(self, k, default=None):
        return self.cur.get(k, self.DEFAULTS.get(k, default))

    def apply_to(self, sm):
        if sm is None:
            return
        for k, attr in (("lost_s", "lost_s"), ("min_hold_s", "min_hold_s"),
                        ("max_lead_deg", "max_lead_deg"), ("pos_alpha", "pos_alpha"),
                        ("tau_d_s", "tau_d_s"), ("gate_deg", "gate_deg"), ("win_s", "win_s"),
                        ("left_sw_en", "left_sw_en"), ("left_min_diff_deg", "left_min_diff_deg"),
                        ("left_max_diff_deg", "left_max_diff_deg"), ("left_min_w_px", "left_min_w_px"),
                        ("left_w_ratio", "left_w_ratio"),
                        ("span_lim_en", "span_lim_en"), ("span_margin_deg", "span_margin_deg"),
                        ("trans_lead_s", "trans_lead_s"), ("trans_v_dead", "trans_v_dead"),
                        ("sw_hold_pos_s", "sw_hold_pos_s"),
                        ("ab_alpha", "ab_alpha"), ("ab_beta", "ab_beta"),
                        ("cyc_horizon_s", "horizon_s"), ("cyc_cap_dps", "curve_cap_dps"),
                        ("cyc_ema", "ema_a"), ("cyc_off_alpha", "off_alpha"),
                        ("cyc_win_s", "fit_win_s"),
                        ("ms_l_comp_s", "l_comp_s"), ("ms_max_orient_deg", "max_orient_deg"),
                        ("ms_stick_deg", "stick_deg"), ("ms_v1", "v1"), ("ms_v2", "v2"),
                        ("ms_adaptive_v1", "adaptive_v1"),
                        ("ms_sel_min_hold_s", "sel_min_hold_s"),
                        ("ms_lead_max_rate_dps", "lead_max_rate_dps"),
                        ("ms_reanchor_err_deg", "reanchor_err_deg"),
                        ("ms_reanchor_hold_s", "reanchor_hold_s"),
                        ("ms_lead_obs_guard_deg", "lead_obs_guard_deg")):
            setattr(sm, attr, float(self.get(k)))


class _StickyLeadLock:
    """单目标连续稳锁 + 向左预切好板 + 平滑位置锚直控（选板与预切参数全部支持在线热调）。"""

    def __init__(self, lost_s=0.22, min_hold_s=0.5, max_lead_deg=2.0,
                 pos_alpha=0.45, tau_d_s=0.05, gate_deg=1.6, win_s=0.9):
        self.lost_s = lost_s; self.min_hold_s = min_hold_s; self.max_lead_deg = max_lead_deg
        self.pos_alpha = pos_alpha; self.tau_d_s = tau_d_s; self.gate_deg = gate_deg; self.win_s = win_s
        self.left_sw_en = 1.0; self.left_min_diff_deg = 0.8; self.left_max_diff_deg = 4.5
        self.left_min_w_px = 36.0; self.left_w_ratio = 1.08
        self.az = None; self.cur_az = None
        self.y0 = None; self.last_meas_t = None; self.held_since = -1e9
        self.pos_y = None
        self.cmd_y = None; self.slew_rad_s = 0.5
        self.lock_tid = None; self._last_det_cache = None
        self.pts = []; self.fit = None
        self.d_lp = None; self.r_lp = 0.0; self.last_tn = None
        self.narrow_hits = 0; self.w_ema = 40.0
        self.trans_lead_s = 0.12; self.trans_v_dead = 2.0
        self.vh_pos = []
        self.sw_hold_pos_s = 0.18
        self.sw_lock_until = -1e9

    def _cont_pts(self):
        if self.last_meas_t is None:
            return []
        sub = [p for p in self.pts if self.last_meas_t - p[0] <= self.win_s]
        if not sub:
            return []
        s = 0
        for i in range(len(sub) - 1):
            if sub[i + 1][0] - sub[i][0] > 0.08:
                s = i + 1
        return sub[s:]

    def _model(self):
        ph = self._cont_pts()
        if len(ph) < 8 or (ph[-1][0] - ph[0][0]) < 0.25:
            return None
        if self.fit is not None and self.fit[5] == ph[-1][0]:
            return self.fit
        t_ref = self.last_meas_t
        ts = np.array([p[0] - t_ref for p in ph], dtype=float)
        ys = np.array([p[1] for p in ph], dtype=float)
        n = len(ts); best = None
        for fr in np.linspace(0.9, 3.2, 22):
            w = 2.0 * math.pi * fr
            X = np.column_stack([np.ones(n), ts, np.sin(w * ts), np.cos(w * ts)])
            reg = np.diag([1e-6, 1.5 * n, 2e-3, 2e-3])
            c = np.linalg.solve(X.T @ X + reg, X.T @ ys)
            sse = float(np.sum((ys - X @ c) ** 2))
            if best is None or sse < best[0]:
                best = (sse, fr, c)
        f0 = best[1]
        for fr in np.linspace(max(0.85, f0 - 0.06), min(3.3, f0 + 0.06), 9):
            w = 2.0 * math.pi * fr
            X = np.column_stack([np.ones(n), ts, np.sin(w * ts), np.cos(w * ts)])
            reg = np.diag([1e-6, 1.5 * n, 2e-3, 2e-3])
            c = np.linalg.solve(X.T @ X + reg, X.T @ ys)
            sse = float(np.sum((ys - X @ c) ** 2))
            if sse < best[0]:
                best = (sse, fr, c)
        _, fr, c = best
        self.fit = (float(fr), float(np.clip(c[1], -12.0, 12.0)), float(c[2]), float(c[3]), t_ref, ph[-1][0])
        return self.fit

    def est_freq(self):
        hm = self._model()
        return float(hm[0]) if hm is not None else None

    def model_pos(self, tq):
        if self.y0 is None or self.last_meas_t is None:
            return self.az
        t0, y0 = self.last_meas_t, self.y0
        hm = self._model()
        if hm is not None:
            fr, v, a, b, tref, _ = hm; w = 2.0 * math.pi * fr
            def m(t):
                dt = t - tref
                return v * dt + a * math.sin(w * dt) + b * math.cos(w * dt)
            return float(y0 + (m(tq) - m(t0)))
        return float(self.az)

    def _switch_to(self, az_new, w_new, t_cap):
        self.az = float(az_new); self.y0 = float(az_new)
        self.pos_y = float(az_new)
        self.held_since = t_cap; self.last_meas_t = t_cap
        self.w_ema = float(w_new); self.narrow_hits = 0
        self.pts = [(t_cap, self.az)]; self.fit = None; self.d_lp = None; self.py_hist = []
        self.sw_lock_until = float(t_cap) + float(getattr(self, "sw_hold_pos_s", 0.18))

    def select(self, t_cap, gy_cap, dets, fx, cx):
        t_cap = float(t_cap); gy_cap = float(gy_cap)
        cands = []
        if not hasattr(self, "all_az_hist") or self.all_az_hist is None:
            self.all_az_hist = []
        for d in (dets or []):
            u = float(d.bbox[0]) + 0.5 * float(d.bbox[2])
            az = gy_cap + math.degrees(math.atan2(cx - u, fx))
            cands.append((d, az, float(d.bbox[2]), u))
            self.all_az_hist.append((t_cap, az))
        while self.all_az_hist and self.all_az_hist[0][0] < t_cap - 2.5:
            self.all_az_hist.pop(0)
        matched = None
        tid_now = getattr(self, 'lock_tid', None)
        if self.az is not None and self.last_meas_t is not None and cands:
            dt_miss = max(0.0, t_cap - self.last_meas_t)
            ref = float(self.az)
            if dt_miss >= 0.08:
                py = self.model_pos(t_cap)
                if py is not None and abs(_wrap180(py - self.az)) < 3.0:
                    ref = float(self.az) + 0.5 * _wrap180(py - float(self.az))
            gate = min(2.5, float(self.gate_deg) + 4.0 * min(dt_miss, 0.2))
            near = [c for c in cands if abs(_wrap180(c[1] - ref)) <= gate]
            # 同 ID 仅作门限内软偏好（检测器重捕换 ID 很常见，绝不硬绑 ID 导致假漏检；匹配框永远是当帧真实检测框）
            if near and tid_now is not None:
                same_near = [c for c in near if getattr(c[0], 'target_id', None) == tid_now]
                if same_near:
                    near = same_near
            if near:
                matched = min(near, key=lambda c: abs(_wrap180(c[1] - ref)))
        sw = False; chosen_det = None
        if matched is not None:
            self.az = self.az + _wrap180(matched[1] - self.az) if self.az is not None else matched[1]
            self.y0 = float(matched[1]); self.last_meas_t = t_cap
            self.pts.append((t_cap, self.az)); self.fit = None
            self.w_ema = 0.8 * self.w_ema + 0.2 * matched[2]
            self.narrow_hits = self.narrow_hits + 1 if matched[2] < 25.0 else 0
            alpha_eff = float(self.pos_alpha)
            if t_cap < float(getattr(self, "sw_lock_until", -1e9)):
                # 切板落地过渡窗内柔和小步更新位置锚，避免 pos_y 随刚切换帧的大幅跳变把刚压中的准星拽回
                alpha_eff = min(alpha_eff, 0.12)
            self.pos_y = self.az if self.pos_y is None else (self.pos_y + alpha_eff * _wrap180(self.az - self.pos_y))
            chosen_det = matched[0]
            self.lock_tid = getattr(chosen_det, 'target_id', None)
            # 向左预切好板：左侧（上游新转入）板一旦达到可击打宽度且比当前板更宽/更新鲜，提前往左切过去
            if abs(float(self.left_sw_en)) > 0.5 and (t_cap - self.held_since) >= self.min_hold_s and len(cands) >= 2:
                # 上游方向由窗口 B 已识别的旋转方向 wb_sync.sign 联动决定（不写死左右）：
                # omega>0 时单板 az 递减（向右转），新板从 +az（左）来，ds_dir=+1 向 +az 上游预切；omega<0 反之。
                ds_dir = 1.0 if float(getattr(self, "dir_sign", 1.0)) >= 0.0 else -1.0
                mw_all = max(c[2] for c in cands)
                l_cands = []
                for c in cands:
                    d_off = _wrap180(c[1] - self.az) * ds_dir
                    if (self.left_min_diff_deg <= d_off <= self.left_max_diff_deg
                            and c[2] >= self.left_min_w_px and c[2] >= 0.78 * mw_all):
                        l_cands.append(c)
                if l_cands:
                    # 平衡宽度优势与左跳距离（权重 -w + 5*左偏距离），优先又宽又不用跳太远的板
                    best_l = min(l_cands, key=lambda c: -c[2] + 5.0 * (_wrap180(c[1] - self.az) * ds_dir))
                    if (best_l[2] >= self.left_w_ratio * self.w_ema
                            or (self.w_ema < 42.0 and best_l[2] >= self.left_min_w_px)):
                        self._switch_to(best_l[1], best_l[2], t_cap)
                        chosen_det = best_l[0]; sw = True
            if (not sw and abs(float(self.left_sw_en)) > 0.5 and self.narrow_hits >= 3
                    and (t_cap - self.held_since) >= self.min_hold_s and len(cands) >= 2):
                # 严格窄板救援（受 left_sw_en 与完整 min_hold_s 约束）：连续窄检且候选宽 >=1.55 倍当前宽才切，杜绝窄板互跳与锁两侧
                alts = [c for c in cands if abs(_wrap180(c[1] - self.az)) > 1.5
                        and c[2] >= max(34.0, 1.55 * self.w_ema)]
                if alts:
                    alt = min(alts, key=lambda c: abs(_wrap180(c[1] - gy_cap)) - 0.02 * c[2])
                    self._switch_to(alt[1], alt[2], t_cap)
                    chosen_det = alt[0]; sw = True
        else:
            if self.az is None:
                if cands:
                    mw = max(c[2] for c in cands)
                    good = [c for c in cands if c[2] >= max(28.0, 0.7 * mw)] or cands
                    c0 = min(good, key=lambda c: abs(_wrap180(c[1] - gy_cap)))
                    self._switch_to(c0[1], c0[2], t_cap)
                    chosen_det = c0[0]; sw = True
            elif cands:
                # 漏匹配分两段处理，杜绝“30ms 暗拽 5° 到邻板 -> 准星追幽灵 -> 更多漏检”的正反馈：
                # 1) dt_miss < lost_s（短暂漏检/丢帧抖动）：pos_y 与 self.az 双双原地保持不动，准星不追邻板；
                #    仅返回一个好宽板作观测保 TRACK（lead/hold 用 pos_y，不受观测框切换影响）。
                # 2) dt_miss >= lost_s 且过最短持锁：正式 _switch_to 一次到最近好宽板（记 sw=True、直达新板位置基准、清旧提前量）。
                mw = max(c[2] for c in cands)
                good = [c for c in cands if c[2] >= max(32.0, 0.85 * mw)] or cands
                ref_o = float(self.pos_y) if self.pos_y is not None else float(self.az)
                c_obs = min(good, key=lambda c: abs(_wrap180(c[1] - ref_o)))
                dt_miss = t_cap - float(self.last_meas_t) if self.last_meas_t is not None else 1e9
                if (dt_miss >= float(self.lost_s)
                        and (t_cap - self.held_since) >= float(self.min_hold_s)):
                    self._switch_to(c_obs[1], c_obs[2], t_cap)
                    chosen_det = c_obs[0]; sw = True
                else:
                    # 安全铁律：short drop 也返回当帧真实检测框 c_obs（绝不返回上一帧过期缓存框，否则像素 P+D 误差失真积分把 pitch 推上天）
                    chosen_det = c_obs[0]
        if chosen_det is not None:
            self.lock_tid = getattr(chosen_det, 'target_id', None)
        self.cur_az = self.az
        return chosen_det, bool(sw)

    def lead(self, t_cap, y_meas, switched, t_target=None):
        t_cap = float(t_cap)
        tt = float(t_target) if t_target is not None else (t_cap + 0.3)
        if self.pos_y is None or self.last_meas_t is None:
            return None, 0.0
        tn = t_cap + 0.014
        dt_n = 0.012 if self.last_tn is None else max(0.001, min(0.08, tn - self.last_tn))
        self.last_tn = tn
        anchor = float(self.pos_y)
        # 几何圆周预测：把当前位置绕窗口 B 收敛的旋转圆心 (orb_cx, orb_cy) 以角速度 orb_omega_dps 旋转 horizon 秒，
        # 不用差分导数所以不会因换向滞后反相，且旋转结果恒在轨道圆上、不跑出车横向宽度。
        horizon = max(0.0, min(0.6, tt - t_cap))
        orb_om = float(getattr(self, "orb_omega_dps", 0.0) or 0.0)
        cx_o = getattr(self, "orb_cx", None); cy_o = getattr(self, "orb_cy", None)
        d_c = float(getattr(self, "orb_d_c", 3.2) or 3.2)
        d_raw = 0.0; r_raw = 0.0
        if horizon > 1e-4 and abs(orb_om) > 1.0 and cx_o is not None and cy_o is not None:
            px = -d_c * math.sin(math.radians(anchor))
            py = d_c * math.cos(math.radians(anchor))
            dx, dy = px - float(cx_o), py - float(cy_o)
            r0 = math.hypot(dx, dy)
            chi0 = math.atan2(-dx, dy)
            chi_f = chi0 + math.radians(orb_om) * horizon
            xf = float(cx_o) - r0 * math.sin(chi_f)
            yf = float(cy_o) + r0 * math.cos(chi_f)
            az_f = math.degrees(math.atan2(-xf, yf))
            d_raw = _wrap180(az_f - anchor)
            r_raw = max(-40.0, min(40.0, d_raw / horizon))
        else:
            # 平移/静止模式（未判旋转）：对平滑位置锚 pos_y 取短窗 OLS 线速度做前馈，抵消 ~120~160ms 链路+电机滞后
            if not hasattr(self, "vh_pos") or self.vh_pos is None or switched:
                self.vh_pos = []
            self.vh_pos.append((t_cap, anchor))
            while self.vh_pos and self.vh_pos[0][0] < t_cap - 0.30:
                self.vh_pos.pop(0)
            sub = [p for p in self.vh_pos if t_cap - p[0] <= 0.12]
            v_est = 0.0
            if (not switched) and len(sub) >= 5 and (sub[-1][0] - sub[0][0]) >= 0.045:
                ts_v = np.array([p[0] - t_cap for p in sub], float)
                ys_v = np.array([_wrap180(p[1] - anchor) for p in sub], float)
                v_est = float(np.sum(ts_v * ys_v) / (np.sum(ts_v * ts_v) + 0.004))
                v_est = max(-60.0, min(60.0, v_est))
            # 软死区（超出阈值部分平滑通过，避免越过阈值时阶跃抖动；静止时输出 0）
            dead_v = max(0.0, float(getattr(self, "trans_v_dead", 2.0)))
            v_cmd = math.copysign(max(0.0, abs(v_est) - dead_v), v_est) if abs(v_est) > dead_v else 0.0
            d_raw = max(-1.0, min(1.0, float(getattr(self, "trans_lead_s", 0.15)))) * v_cmd
            r_raw = max(-40.0, min(40.0, v_cmd))
        cap = float(self.max_lead_deg)
        d_raw = max(-cap, min(cap, d_raw))
        if switched or self.d_lp is None:
            self.d_lp = d_raw; self.r_lp = r_raw
        else:
            a_d = 1.0 - math.exp(-dt_n / max(0.005, float(self.tau_d_s)))
            self.d_lp += a_d * (d_raw - self.d_lp)
            self.r_lp += a_d * (r_raw - self.r_lp)
        if abs(d_raw) < 1e-9 and abs(self.d_lp) < 0.02:
            self.d_lp = 0.0; self.r_lp = 0.0
        des = float(_wrap180(anchor + self.d_lp))
        # 纯旋转横向包络约束（仅在旋转模式下启用；平移前视提前量允许指向当前前沿之外，不被包络夹掉）
        hist = getattr(self, "all_az_hist", None)
        if abs(orb_om) > 1.0 and float(getattr(self, "span_lim_en", 1.0)) > 0.5 and hist:
            rel = [_wrap180(a - anchor) for tt, a in hist if t_cap - tt <= 2.0]
            if len(rel) >= 12:
                lo = float(np.percentile(rel, 3)) - float(getattr(self, "span_margin_deg", 0.4))
                hi = float(np.percentile(rel, 97)) + float(getattr(self, "span_margin_deg", 0.4))
                des_off = _wrap180(des - anchor)
                des_off = max(lo, min(hi, des_off))
                des = float(_wrap180(anchor + des_off))
        # 命令位置匀速斜坡过渡 cmd_y：位置基准 pos_y 切板已直达新板，但发给电机的目标角不接收 5°+ 单帧阶跃，
        # 而按下发硬限速 slew_rad_s（默认 0.5 rad/s≈28.6°/s）匀速滑到新基准，消除“阶跃→全速冲→急停→再切”的往返振荡。
        if self.cmd_y is None:
            self.cmd_y = float(des)
        else:
            _dy = _wrap180(float(des) - self.cmd_y)
            _step_max = math.degrees(max(0.05, float(getattr(self, 'slew_rad_s', 0.5)))) * dt_n
            self.cmd_y = _wrap180(self.cmd_y + max(-_step_max, min(_step_max, _dy)))
        des = float(self.cmd_y)
        self.des_last = des
        return des, float(max(-40.0, min(40.0, self.r_lp)))

    def hold(self, t_cap):
        # 漏检冻结在最后下发的平滑目标，绝不跳到 y0 或未平滑的 model_pos 引起二次突跳
        if getattr(self, "des_last", None) is not None:
            return float(self.des_last), float(getattr(self, "r_lp", 0.0) * 0.3)
        if self.pos_y is not None:
            return float(_wrap180(self.pos_y)), 0.0
        return (float(_wrap180(self.az)), 0.0) if self.az is not None else (None, 0.0)


class _WindowBOpponentSync:
    """窗口 B 虚拟对手模型收敛：由实测各板世界方位集合在线拟合靶心、轨道半径、带方向转速 omega 与相位，
    并把 cfg / base_motion / motion.shift_s 全部写成同源状态，使画板、圆环、命中判定与实测一致且不互跳。"""

    def __init__(self, engine, spin_dps_cfg):
        self.engine = engine
        n_pl = max(1, int(getattr(engine.cfg, "n_plates", 4)))
        self.spacing = 360.0 / n_pl
        self.ks = np.arange(n_pl) * self.spacing
        self.obs = []            # [(tau, az_list, d_m)]
        self.tracks = {}         # target_id -> [(tau, w_px)]
        self.cx = self.cy = None
        self.d_c = float(getattr(engine.cfg, "distance_m", 3.0) or 3.0)
        self.R = float(getattr(engine.cfg, "armor_radius_m", 0.25) or 0.25)
        self.omega_mag = self.spacing / 0.60   # 初值随后由宽度峰值周期自相关在 ~0.5s 内收敛
        self.sign = 1.0 if float(spin_dps_cfg) >= 0 else -1.0
        self.omega = float(spin_dps_cfg) if abs(float(spin_dps_cfg)) > 1e-6 else 0.0
        self.heading0 = 0.0
        self.inited = False
        self.last_fit_tau = -1e9
        self.last_speed_tau = -1e9
        self.last_tau = None
        # 窄局部搜索（±6°）：只在模型当前惯性预测附近微调相位，杜绝跳向相隔几十度的其他假极小值
        self.dl_grid = np.arange(-6.0, 6.01, 0.25)
        self.w_hist = []         # [(tau, 本帧最宽板像素宽 wmax)] 用于 FFT 测旋转周期（不受云台/编码器影响）
        self.w_amp = 0.0
        self.last_fft_tau = -1e9
        self.cv_lp = 0.0
        self.rot_hi_t = None
        self.rot_lo_t = None
        self.rot_on_t = -1e9
        self.rot_off_t = -1e9
        self.v_az_lp = 0.0       # 航迹方位 OLS 斜率 EMA（判断带符号转向，车停趋近 0）
        self.rot_active = False
        self.sign_since = -1e9
        self.sign_ready = False  # 方向未经纯像素编码器方位确认前，虚拟靶不起步乱转（防起转反向再掉头）
        self._cand_sign = self.sign
        self._cand_since = -1e9
        self.v_tr_hist = []
        self.sp_tracks = []
        self.chi_state = None    # 当前 tau 时刻模型基准相位状态（跨转速变化保持严格相位连续）
        self.v_lat_ms = 0.0
        self.v_rad_ms = 0.0

    def _cost(self, OF, PF, sub, t_ref, cx, cy, R):
        tot = np.zeros(len(OF))
        for (t, azs, *_rest) in sub:
            if not azs:
                continue
            chi = np.radians(PF[:, None] + OF[:, None] * (t - t_ref) + self.ks[None, :])
            x = cx - R * np.sin(chi)
            y = cy + R * np.cos(chi)
            az = np.degrees(np.arctan2(-x, y))
            o = np.asarray(azs, float)[None, :, None]
            diff = (o - az[:, None, :] + 180.0) % 360.0 - 180.0
            tot += np.mean(np.min(diff * diff, axis=2), axis=1)
        return tot / max(1, len(sub))

    def _model_az(self, chi_list, cx, cy, R):
        c = np.radians(np.asarray(chi_list, float))
        x = cx - R * np.sin(c)
        y = cy + R * np.cos(c)
        return np.degrees(np.arctan2(-x, y))

    def align(self, pose, pitch_level, wall_fire, freq_est=None, spin_override=0.0,
              ds=None, best=None, fx=1301.36, cx_px=328.78, enc_yaw_deg=None):
        engine = self.engine
        tau = engine.rel_time(wall_fire)
        try:
            u_best = float(best.bbox[0]) + 0.5 * float(best.bbox[2]) if (best is not None and best.bbox is not None) else None
            yr = float(pose.yaw_deg)
            azs = []
            azs20 = []
            if ds and u_best is not None:
                for d in ds:
                    if d.bbox is None or float(d.bbox[2]) < 8.0:
                        continue
                    u_d = float(d.bbox[0]) + 0.5 * float(d.bbox[2])
                    w_d = float(d.bbox[2])
                    # pose.yaw_deg = g_y - bdeg(u_best)，故其他板世界方位 = yr + bdeg(u_best) - bdeg(u_d)
                    az_d = yr + math.degrees(math.atan2(u_best - cx_px, fx)) - math.degrees(math.atan2(u_d - cx_px, fx))
                    azs.append(az_d)
                    if w_d >= 20.0:
                        azs20.append(az_d)
                    tid = int(getattr(d, "target_id", -1) or -1)
                    lst = self.tracks.setdefault(tid, [])
                    lst.append((tau, u_d, w_d, az_d))
                    while lst and lst[0][0] < tau - 1.5:
                        lst.pop(0)
            for k in list(self.tracks.keys()):
                lst = self.tracks[k]
                if not lst or tau - lst[-1][0] > 0.4:
                    del self.tracks[k]
            if not azs:
                azs = [yr]
            d_obs = float(pose.distance_m) if (pose.distance_m is not None and 0.5 < float(pose.distance_m) < 15.0) else self.d_c
            self.obs.append((tau, azs, d_obs, (azs20 or azs)))
            while self.obs and self.obs[0][0] < tau - 3.0:
                self.obs.pop(0)
            w_vals = [float(d.bbox[2]) for d in (ds or []) if d.bbox is not None and float(d.bbox[2]) >= 12.0]
            self.w_hist.append((tau, max(w_vals) if w_vals else 0.0))
            while self.w_hist and self.w_hist[0][0] < tau - 4.3:
                self.w_hist.pop(0)

            # 1) 靶心稳定收敛：用 3s 窗 p10/p90 对称中程角估计轨道圆心方位，超慢速 EMA 收敛后几乎不动（原地旋转不判平移）
            all_az = [a for h in self.obs for a in h[1]]
            az_c = (0.5 * (float(np.percentile(all_az, 10)) + float(np.percentile(all_az, 90)))) if len(all_az) >= 10 else yr
            d_med = float(np.median([h[2] for h in self.obs])) if self.obs else self.d_c
            if self.cx is None:
                self.d_c = d_med
                self.cx = -self.d_c * math.sin(math.radians(az_c))
                self.cy = self.d_c * math.cos(math.radians(az_c))
            else:
                self.d_c = 0.998 * self.d_c + 0.002 * d_med
                cx_t = -self.d_c * math.sin(math.radians(az_c))
                cy_t = self.d_c * math.cos(math.radians(az_c))
                self.cx = 0.998 * self.cx + 0.002 * cx_t
                self.cy = 0.998 * self.cy + 0.002 * cy_t

            # 2) 旋转启停判据（抗平移 + 低延迟）：用“同一连续轨迹自身受击宽度在 0.40s 内的变异系数 CV=std/median”。
            #    纯旋转时单块板由宽到窄自身起伏 CV≈0.12~0.20；纯平移时板朝向不变、自身宽度 CV≈0.03~0.05（wmax 变宽是换板所致）。
            #    配合非对称滞回 + 最短驻留防抖动：启停由 ~0.4s 短窗决定，不再用 4s FFT 决定启停（原 4s 窗导致起停各延迟 1~2s）。
            forced_w = float(spin_override) if abs(float(spin_override)) >= 1.0 else None
            cvs = []
            for v in self.tracks.values():
                wsub = [(p[0], p[2]) for p in v if p[0] >= tau - 0.40]
                if len(wsub) >= 6 and (wsub[-1][0] - wsub[0][0]) >= 0.20:
                    ws_arr = np.array([p[1] for p in wsub], float)
                    m_w = float(np.median(ws_arr))
                    if m_w > 10.0:
                        cvs.append(float(np.std(ws_arr) / m_w))
            cv_now = float(np.median(cvs)) if cvs else 0.0
            self.cv_lp = (0.85 * self.cv_lp + 0.15 * cv_now) if cv_now > 0.0 else (0.85 * self.cv_lp)
            if self.cv_lp > 0.095:
                if self.rot_hi_t is None:
                    self.rot_hi_t = tau
            else:
                self.rot_hi_t = None
            if self.cv_lp < 0.055:
                if self.rot_lo_t is None:
                    self.rot_lo_t = tau
            else:
                self.rot_lo_t = None
            if not self.rot_active:
                if self.rot_hi_t is not None and (tau - self.rot_hi_t) >= 0.15 and (tau - self.rot_off_t) >= 0.30:
                    self.rot_active = True
                    self.rot_on_t = tau
                    self.rot_hi_t = None
            else:
                if (tau - self.rot_on_t) >= 1.0 and self.rot_lo_t is not None and (tau - self.rot_lo_t) >= 0.35:
                    self.rot_active = False
                    self.rot_off_t = tau
                    self.rot_lo_t = None

            # 转速幅值：仅在判为旋转期间用窄频带 [1.45,3.2]Hz（|ω|≈130~288dps）的 2.5s 短窗 FFT 精细修正幅值，
            # 排除平移常见的 0.5~1.3Hz 摆动频率；停止时转速立即归零不依赖 FFT 窗衰减。
            self.omega_mag = max(60.0, min(300.0, self.omega_mag))
            if self.rot_active and (tau - self.last_fft_tau) >= 0.25 and len(self.w_hist) >= 50:
                ts_w = np.array([p[0] for p in self.w_hist], float)
                if ts_w[-1] - ts_w[0] >= 2.1:
                    self.last_fft_tau = tau
                    tg = np.arange(tau - 2.5, tau, 0.01)
                    wg = np.interp(tg, ts_w, np.array([p[1] for p in self.w_hist], float))
                    wg = wg - float(np.mean(wg))
                    win = np.hanning(len(wg))
                    spec = np.abs(np.fft.rfft(wg * win, n=512)) * 2.0 / max(1e-6, float(np.sum(win)))
                    fr = np.fft.rfftfreq(512, 0.01)
                    band = (fr >= 1.45) & (fr <= 3.2)
                    ib = int(np.argmax(np.where(band, spec, 0.0)))
                    f_pk = float(fr[ib]); amp = float(spec[ib])
                    self.w_amp = amp
                    if amp >= 1.2:
                        self.omega_mag = 0.75 * self.omega_mag + 0.25 * (self.spacing * f_pk)

            # 3) 带符号方向：优先用纯像素+曝光编码器的无噪声世界方位（不吃 PnP 法向/纵深跳动、不受 best 换板干扰），
            #    对每条连续航迹最近 0.8s 做 OLS 方位斜率投票；方向先确认再起步并强锁向，杜绝起步反向转一下再收敛。
            det_list_sp = []
            for d in (ds or []):
                if d.bbox is None or float(d.bbox[2]) < 15.0:
                    continue
                u_d = float(d.bbox[0]) + 0.5 * float(d.bbox[2]); w_d = float(d.bbox[2])
                if enc_yaw_deg is not None:
                    az_s0 = float(enc_yaw_deg) + math.degrees(math.atan2(cx_px - u_d, fx))
                else:
                    az_s0 = (yr + math.degrees(math.atan2(u_best - cx_px, fx)) - math.degrees(math.atan2(u_d - cx_px, fx))
                             if u_best is not None else yr)
                det_list_sp.append((az_s0, w_d))
            sp_cur = self.sp_tracks if self.sp_tracks is not None else []
            used_sp = set(); new_sp = []
            for az_s, w_s in det_list_sp:
                cand_sp = [(abs(az_s - tr[-1][1]), j) for j, tr in enumerate(sp_cur)
                           if j not in used_sp and tr and (tau - tr[-1][0]) <= 0.12 and abs(az_s - tr[-1][1]) < 1.2]
                if cand_sp:
                    _, j_sp = min(cand_sp)
                    sp_cur[j_sp].append((tau, az_s, w_s)); used_sp.add(j_sp)
                else:
                    new_sp.append([(tau, az_s, w_s)])
            self.sp_tracks = [sp_cur[j] for j in range(len(sp_cur)) if j in used_sp and (tau - sp_cur[j][-1][0]) < 0.12] + new_sp
            # 短基线新鲜尾段斜率（只取最近 0.25s 且末端新鲜 <60ms，避免旧方向运动混入导致换向后速度反号 ~2s）
            vtr = []
            for tr in self.sp_tracks:
                sub_tr = [p for p in tr if tau - 0.25 <= p[0]]
                if len(sub_tr) < 4 or (sub_tr[-1][0] - sub_tr[0][0]) < 0.10 or (tau - sub_tr[-1][0]) > 0.06:
                    continue
                tt = np.array([p[0] for p in sub_tr], float)
                aa0 = sub_tr[0][1]
                aa = np.array([((p[1] - aa0 + 180.0) % 360.0 - 180.0) for p in sub_tr])
                tm = float(np.mean(tt)); am = float(np.mean(aa))
                denom = float(np.sum((tt - tm) ** 2))
                if denom > 1e-6:
                    slope = float(np.sum((tt - tm) * (aa - am)) / denom)
                    if abs(slope) < 80.0:
                        vtr.append(slope)
            if vtr:
                dt_v = 0.02 if self.last_tau is None else min(0.1, max(0.002, tau - self.last_tau))
                alpha_v = 1.0 - math.exp(-dt_v / 0.10)   # 轻平滑 tau=0.10s，换向总滞后 ~0.2s
                med_s = float(np.median(vtr))
                self.v_az_lp = self.v_az_lp + alpha_v * (med_s - self.v_az_lp)
            else:
                self.v_az_lp *= 0.95
            cand_sign = self.sign if self.sign_ready else self._cand_sign
            if self.v_az_lp < -2.2:
                cand_sign = 1.0          # omega_model>0 对应单板世界方位递减（SpinMotion 约定已核对）
            elif self.v_az_lp > 2.2:
                cand_sign = -1.0
            if cand_sign != self._cand_sign:
                self._cand_sign = cand_sign
                self._cand_since = tau
            if not self.sign_ready:
                if (tau - self._cand_since) >= 0.22 and abs(self.v_az_lp) >= 2.2:
                    self.sign = self._cand_sign
                    self.sign_ready = True
                    self.sign_since = tau
            else:
                # 换向快跟随：反向信号连续 0.20s 即翻 sign，取消 0.9s/3s 硬锁（否则速度已翻、转速仍被按在旧方向）
                if self._cand_sign != self.sign and (tau - self._cand_since) >= 0.20 and abs(self.v_az_lp) >= 2.2:
                    self.sign = self._cand_sign
                    self.sign_since = tau

            # 平移速度估计（靶心方位/距离在 ~0.45s 基线上的变化率，带死区与平滑，供观测与日志核验）
            c_old = None
            for h in self.obs:
                if tau - 0.6 <= h[0] <= tau - 0.35:
                    c_old = h
                    break
            if c_old is not None:
                dt_c = tau - c_old[0]
                az_c_now = float(np.median(azs)); az_c_old = float(np.median(c_old[1]))
                vlat_i = self.d_c * math.tan(math.radians((az_c_now - az_c_old) / dt_c))
                vrad_i = (d_med - float(c_old[2])) / dt_c
                if abs(vlat_i) < 0.06:
                    vlat_i = 0.0
                if abs(vrad_i) < 0.08:
                    vrad_i = 0.0
                self.v_lat_ms = 0.92 * self.v_lat_ms + 0.08 * max(-2.0, min(2.0, vlat_i))
                self.v_rad_ms = 0.92 * self.v_rad_ms + 0.08 * max(-2.0, min(2.0, vrad_i))
            else:
                self.v_lat_ms *= 0.95; self.v_rad_ms *= 0.95

            # 启停状态严格由抗平移宽度 CV 状态机给出：车停 rot_active=False 即平滑减速归零，绝不用噪声速度强行保转
            is_rot = bool(self.rot_active)

            ph_g = np.arange(0.0, self.spacing, 0.5)
            fit_sub = [h for h in self.obs if h[0] >= tau - 1.8]
            def _phase_fit(om_val):
                OF = np.full(len(ph_g), float(om_val))
                PF = ph_g.copy()
                c = self._cost(OF, PF, fit_sub[::3], tau, self.cx, self.cy, self.R)
                i = int(np.argmin(c))
                return float(c[i]), float(ph_g[i])

            if not self.inited and len(fit_sub) >= 20:
                w0 = float(forced_w) if forced_w is not None else ((self.sign * self.omega_mag) if (is_rot and self.sign_ready) else 0.0)
                _, ph0 = _phase_fit(w0)
                self.omega = w0
                self.chi_state = float(ph0)
                self.heading0 = self.chi_state - self.omega * tau
                self.inited = True

            # 4) 连续相位微校：先在旧转速下惯性推进相位，再改转速（chi_state 不变保证相位连续、零跳变）
            dt_tau = 0.02 if self.last_tau is None else min(0.1, max(0.002, tau - self.last_tau))
            self.last_tau = tau
            if self.inited and self.chi_state is not None:
                prev_om = float(self.omega)
                chi_pred = float(self.chi_state) + prev_om * dt_tau
                if forced_w is not None:
                    new_om = float(forced_w)
                elif not is_rot or not self.sign_ready:
                    # 平滑减速停车 / 方向未确认前保持静止（相位 chi_state 连续，不硬切 0 不瞬跳）
                    new_om = prev_om * math.exp(-dt_tau / 0.14)
                    if abs(new_om) < 2.0:
                        new_om = 0.0
                else:
                    w_t = self.sign * self.omega_mag
                    om_tr = prev_om + (1.0 - math.exp(-dt_tau / 0.09)) * (w_t - prev_om)
                    dw_lim = 700.0 * dt_tau
                    new_om = max(prev_om - dw_lim, min(prev_om + dw_lim, om_tr))
                    new_om = max(-360.0, min(360.0, new_om))
                # 窄窗（±6°）相位搜索，且单帧修正幅度严格限幅：绝不跳到相隔几度的其他极小值猛拽相位
                chis = np.radians(chi_pred + self.dl_grid[:, None] + self.ks[None, :])
                x = self.cx - self.R * np.sin(chis)
                y = self.cy + self.R * np.cos(chis)
                maz = np.degrees(np.arctan2(-x, y))
                diff = (np.asarray(azs)[None, :, None] - maz[:, None, :] + 180.0) % 360.0 - 180.0
                cst = np.mean(np.min(diff * diff, axis=2), axis=1)
                best_d = float(self.dl_grid[int(np.argmin(cst))])
                max_corr = 0.22 if abs(new_om) < 1.0 else min(0.30, abs(new_om) * dt_tau * 0.18 + 0.03)
                corr = max(-max_corr, min(max_corr, 0.30 * best_d))
                self.chi_state = chi_pred + corr
                self.omega = new_om
                self.heading0 = self.chi_state - self.omega * tau

            # 5) 同源写入模型：画板、圆环、HUD、命中判定全部读同一套状态
            h0 = self.heading0
            w = self.omega if self.inited else 0.0
            bm = engine.base_motion
            bm.heading0_deg = h0
            if hasattr(bm, "omega_dps"):
                bm.omega_dps = w
            bm.armor_r = self.R
            bm.x0, bm.y0 = float(self.cx), float(self.cy)
            if hasattr(bm, "lateral_speed"):
                bm.lateral_speed = 0.0
            engine.heading0_deg = h0
            engine.phase_shift_s = 0.0
            engine.motion.shift_s = 0.0
            engine.target_pivot_xy[0] = float(self.cx)
            engine.target_pivot_xy[1] = float(self.cy)
            engine.cfg.spin_dps = w
            engine.cfg.armor_radius_m = self.R
            engine.cfg.distance_m = round(float(self.d_c), 1)
            engine.phase_aligned = True
            engine.phase_samples += 1
            if self.inited:
                ma = self._model_az(h0 + w * tau + self.ks, self.cx, self.cy, self.R)
                dd = (np.asarray(azs)[:, None] - ma[None, :] + 180.0) % 360.0 - 180.0
                nn = dd[np.arange(len(azs)), np.argmin(dd * dd, axis=1)]
                engine.phase_last_resid_deg = float(np.mean(nn))
            else:
                engine.phase_last_resid_deg = 0.0
            return True
        except Exception:
            return False


def render_fire_view(engine: SimFireEngine, tau: float, session_id: str = "",
                     aim_yaw_deg=None, size=(1080, 690)) -> np.ndarray:
    """渲染窗口 B：左世界俯视（板相位/弹道/在飞弹），右板面落点散点+命中率统计。"""
    W, H = int(size[0]), int(size[1])
    img = np.full((H, W, 3), _BG, np.uint8)
    c = engine.cfg
    aw, ah = engine.armor_w, engine.armor_h
    br = float(c.bullet_radius_m)

    # ---- 顶部标题 ----
    cv2.rectangle(img, (0, 0), (W, 38), (45, 45, 52), -1)
    _txt(img, "SIM-FIRE VIEW  [sim only - NEVER real fire / NOT real shots]", (12, 17),
         _RED, 0.55, 2)
    _txt(img, f"session={session_id or '-'}  tau={tau:.2f}s  plate={c.plate} "
              f"({aw*1000:.1f}x{ah*1000:.1f}mm)  {int(c.n_plates)}x{c.spin_dps:g}dps  "
              f"D={c.distance_m:g}m  v0={c.v0:g}  quad={c.quantize_s*1000:g}ms",
         (12, 33), _TXT, 0.42, 1)

    # ================= 左：世界俯视图 =================
    lx0, ly0, lw, lh = 10, 46, 470, H - 56
    cv2.rectangle(img, (lx0, ly0), (lx0 + lw, ly0 + lh), _PANEL, -1)
    _txt(img, "TOP-DOWN WORLD  (x right, y forward)", (lx0 + 8, ly0 + 16), _DIM, 0.42)

    D = float(c.distance_m)
    y_span = D + 0.8
    x_half = max(0.9, 0.38 * y_span)
    s = min((lw - 46) / (2.0 * x_half), (lh - 74) / y_span)
    ox = lx0 + lw / 2.0
    oy = ly0 + lh - 30.0

    def P(x, y):
        return (int(round(ox + x * s)), int(round(oy - y * s)))

    # 网格：横向距离线
    for yv in range(1, int(math.ceil(y_span)) + 1):
        p1, p2 = P(-x_half, yv), P(x_half, yv)
        cv2.line(img, p1, p2, _GRID, 1)
        _txt(img, f"{yv}m", (p2[0] + 3, p2[1] + 4), _DIM, 0.36)
    cv2.line(img, P(-x_half, 0), P(x_half, 0), _GRID, 1)
    cv2.line(img, P(0, 0), P(0, y_span), _GRID, 1)

    # 相机 FOV（±13.8°）
    half_fov = math.atan2(320.0, 1301.3619)
    for sgn in (-1.0, 1.0):
        ang = sgn * half_fov
        p_end = P(math.sin(ang) * (D + 0.4), math.cos(ang) * (D + 0.4))
        cv2.line(img, P(0, 0.1), p_end, (80, 80, 100), 1)

    # 靶机中心 + 板环
    tx, ty = float(engine.target_pivot_xy[0]), float(engine.target_pivot_xy[1])
    pc = P(tx, ty)
    cv2.circle(img, pc, max(2, int(round(c.armor_radius_m * s))), (95, 95, 110), 1)
    cv2.drawMarker(img, pc, _DIM, cv2.MARKER_CROSS, 8, 1)
    _txt(img, f"TARGET D={D:g}m", (pc[0] - 34, pc[1] - int(c.armor_radius_m * s) - 36),
         _TXT, 0.42)
    st = engine.plate_state_at(tau)
    to_robot = np.array([-tx, -ty], float)
    nrm_t = float(np.linalg.norm(to_robot))
    to_robot = to_robot / nrm_t if nrm_t > 1e-9 else to_robot
    for pl in st["plates"]:
        cen, nrm, uax = pl["center"], pl["normal"], pl["u"]
        facing = float(nrm[:2] @ to_robot)
        vis = facing > 0.2
        col = _GREEN if vis else (120, 120, 140)
        cv2.line(img, pc, P(cen[0], cen[1]), (85, 85, 95), 1)
        p1 = P(cen[0] - uax[0] * aw / 2.0, cen[1] - uax[1] * aw / 2.0)
        p2 = P(cen[0] + uax[0] * aw / 2.0, cen[1] + uax[1] * aw / 2.0)
        # 可见板用粗亮线（法向朝相机），背面/侧面细暗线
        if not vis:
            # 画法向短线示意朝向
            pn = P(cen[0] + nrm[0] * 0.07, cen[1] + nrm[1] * 0.07)
            cv2.line(img, P(cen[0], cen[1]), pn, (100, 100, 120), 1)
        cv2.line(img, p1, p2, col, 4 if vis else 2)
        _txt(img, f"#{pl['index']}", (p2[0] + 2, p2[1] - 2),
             _GREEN if vis else (130, 130, 150), 0.36)

    # 本机
    rb = P(0, 0)
    cv2.circle(img, rb, 7, _CYAN, -1)
    cv2.putText(img, "ROBOT", (rb[0] - 22, rb[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                _CYAN, 1, cv2.LINE_AA)
    cv2.circle(img, P(float(c.cam_offset_m), 0.0), 3, _WHITE, -1)

    # 当前瞄准方向（俯视）
    if aim_yaw_deg is not None:
        ar = math.radians(float(aim_yaw_deg))
        dx, dy = -math.sin(ar), math.cos(ar)
        L = D + 0.3
        cv2.line(img, rb, P(dx * L, dy * L), _CYAN, 1)

    # 弹道（最近 10 发；在飞=黄，已到弹=绿(中)/红(脱)）
    shots = engine.shots
    for s_ in shots[-10:]:
        t_fire = float(s_["t_fire"])
        if tau < t_fire:
            continue
        t_rel = tau - t_fire
        pts = _traj_upto(s_, t_rel)
        if len(pts) < 2:
            continue
        ended = tau >= _shot_reveal_t(s_) - 1e-9
        if not ended:
            col = _YEL
        else:
            col = _GREEN if s_["hit_touch"] else _RED
        for i in range(len(pts) - 1):
            cv2.line(img, P(pts[i][0], pts[i][1]), P(pts[i + 1][0], pts[i + 1][1]), col, 1)
        last = pts[-1]
        cv2.circle(img, P(last[0], last[1]), 3, col, -1)
    # 已发但仍在待发（10 Hz 量化等待出膛）
    for p in engine.pending:
        cv2.circle(img, rb, 11, _YEL, 1)

    # 世界图注
    leg_y = ly0 + lh - 12
    _txt(img, "yellow=in flight  green=hit_touch  red=miss  ring=pending(10Hz)",
         (lx0 + 8, leg_y), _DIM, 0.36)

    # ================= 右：板面 (u,v) 落点 =================
    rx0, ry0, rw, rh = lx0 + lw + 8, 46, W - (lx0 + lw + 8) - 10, H - 56
    cv2.rectangle(img, (rx0, ry0), (rx0 + rw, ry0 + rh), _PANEL, -1)
    _txt(img, "IMPACT ON PLATE  (u right, v up, mm)", (rx0 + 8, ry0 + 16), _DIM, 0.42)

    u_mm_half = max((aw / 2.0 + br) * 1000.0 + 28.0, 135.0)
    v_mm_half = max((ah / 2.0 + br) * 1000.0 + 28.0, 92.0)
    plot_w = int(rw * 0.60)
    plot_h = min(int(rh * 0.5), 290)
    px0, py0 = int(rx0 + 16), int(ry0 + 40)
    cx = px0 + plot_w / 2.0
    cy = py0 + plot_h / 2.0
    smm = min((plot_w - 16) / (2.0 * u_mm_half), (plot_h - 16) / (2.0 * v_mm_half))

    def Q(u_mm, v_mm, clamp: bool = False):
        px = cx + u_mm * smm
        py = cy - v_mm * smm
        if clamp:
            px = min(px0 + plot_w - 4, max(px0 + 4, px))
            py = min(py0 + plot_h - 4, max(py0 + 4, py))
        return (int(round(px)), int(round(py)))

    # 边框、轴
    cv2.rectangle(img, (px0, py0), (px0 + plot_w, py0 + plot_h), _GRID, 1)
    cv2.line(img, Q(0, v_mm_half - 2), Q(0, -v_mm_half + 2), (85, 85, 95), 1)
    cv2.line(img, Q(-u_mm_half + 2, 0), Q(u_mm_half - 2, 0), (85, 85, 95), 1)
    # 板矩形（strict）与 touch 矩形（板+弹丸半径）
    hw, hh = aw / 2.0 * 1000.0, ah / 2.0 * 1000.0
    cv2.rectangle(img, Q(-hw, hh), Q(hw, -hh), _WHITE, 2)
    cv2.rectangle(img, Q(-(hw + br * 1000), hh + br * 1000),
                  Q(hw + br * 1000, -(hh + br * 1000)), (110, 170, 110), 1)
    _txt(img, f"plate {2*hw:.0f}x{2*hh:.0f}mm  touch={2*(hw+br*1000):.0f}x"
              f"{2*(hh+br*1000):.0f}mm  view u+/-{u_mm_half:.0f} v+/-{v_mm_half:.0f}mm",
         (rx0 + 16, py0 + plot_h + 16), _DIM, 0.36)

    # 散点（只画已到弹的；在飞不提前揭示）；超出视窗的 clamp 到边框（仍在统计内）
    last_s = None
    for s_ in shots:
        if tau < _shot_reveal_t(s_) - 1e-9:
            continue
        if not s_["crossed"]:
            continue
        u, v = s_["impact"]["u_mm"], s_["impact"]["v_mm"]
        p = Q(u, v, clamp=True)
        if s_["hit_touch"]:
            cv2.circle(img, p, 4, _GREEN, -1)
            if s_["hit_strict"]:
                cv2.circle(img, p, 6, _WHITE, 1)
        else:
            r = 4
            cv2.line(img, (p[0] - r, p[1] - r), (p[0] + r, p[1] + r), _RED, 2)
            cv2.line(img, (p[0] - r, p[1] + r), (p[0] + r, p[1] - r), _RED, 2)
        last_s = s_
    # 最后一发圈出
    if last_s is not None and last_s["crossed"]:
        cv2.circle(img, Q(last_s["impact"]["u_mm"], last_s["impact"]["v_mm"], clamp=True),
                   10, _YEL, 1)

    # 统计（已到弹口径）
    vs = engine.visible_stats(tau)
    n = vs["n"]
    kt, ks = vs["hits_touch"], vs["hits_strict"]
    pct = f"{100.0 * kt / n:.1f}%" if n else "-"
    impacted = [s_ for s_ in shots if tau >= _shot_reveal_t(s_) - 1e-9 and s_["crossed"]]
    rad = [math.hypot(s_["impact"]["u_mm"], s_["impact"]["v_mm"]) for s_ in impacted]
    us = [s_["impact"]["u_mm"] for s_ in impacted]
    vv = [s_["impact"]["v_mm"] for s_ in impacted]
    from .simfire import percentile as _pct
    cep50 = _pct(rad, 50) if rad else 0.0
    cep90 = _pct(rad, 90) if rad else 0.0
    fails = {}
    for s_ in shots:
        if tau >= _shot_reveal_t(s_) - 1e-9:
            fails[s_["failure"]] = fails.get(s_["failure"], 0) + 1

    tx0 = px0 + plot_w + 14
    ty = ry0 + 48
    lh_ = 19
    _txt(img, f"shots arrived {n}", (tx0, ty), _TXT, 0.46, 1); ty += lh_
    _txt(img, f"hit_touch {kt}  ({pct})", (tx0, ty), _GREEN if kt else _TXT, 0.5, 1); ty += lh_
    _txt(img, f"hit_strict {ks}", (tx0, ty), _TXT, 0.46, 1); ty += lh_
    _txt(img, f"crossed {len(impacted)}", (tx0, ty), _TXT, 0.42, 1); ty += lh_ + 4
    _txt(img, f"CEP50 {cep50:5.1f} mm", (tx0, ty), _TXT, 0.42, 1); ty += lh_
    _txt(img, f"CEP90 {cep90:5.1f} mm", (tx0, ty), _TXT, 0.42, 1); ty += lh_
    if us:
        _txt(img, f"mean u {np.mean(us):+.1f} mm", (tx0, ty), _DIM, 0.4, 1); ty += lh_
        _txt(img, f"mean v {np.mean(vv):+.1f} mm", (tx0, ty), _DIM, 0.4, 1); ty += lh_
    ty += 4
    _txt(img, f"pending {len(engine.pending)}  inflight {vs['inflight']}",
         (tx0, ty), _YEL if (engine.pending or vs["inflight"]) else _DIM, 0.4, 1); ty += lh_
    _txt(img, f"phase {'OK' if engine.phase_aligned else 'NO'} n={engine.phase_samples} "
              f"resid={engine.phase_last_resid_deg if engine.phase_last_resid_deg is not None else float('nan'):+.1f}d",
         (tx0, ty), _GREEN if engine.phase_aligned else _RED, 0.4, 1); ty += lh_ + 4

    # 失败归因 + 最近一发（下方整宽）
    fy = py0 + plot_h + 44
    _txt(img, "failure (arrived): " + ("  ".join(f"{k}={v}" for k, v in sorted(fails.items()))
                                       or "-"), (rx0 + 16, fy), _DIM, 0.38, 1)
    fy += 19
    # 最近一发（按 shot_id 最大、已到弹）
    last_arr = None
    for s_ in reversed(shots):
        if tau >= _shot_reveal_t(s_) - 1e-9:
            last_arr = s_
            break
    if last_arr is not None:
        res = "HIT" if last_arr["hit_touch"] else "MISS"
        col = _GREEN if last_arr["hit_touch"] else _RED
        _txt(img, f"last #{last_arr['shot_id']} {res} ({last_arr['failure']}) "
                  f"u={last_arr['impact']['u_mm']:+.1f} v={last_arr['impact']['v_mm']:+.1f}mm "
                  f"tof={last_arr['impact']['tof_s']:.3f}s",
             (rx0 + 16, fy), col, 0.42, 1)
        fy += 19
        _txt(img, f"  at t_fire={last_arr['t_fire']:.2f}s point=({last_arr['point_yaw_deg']:+.2f},"
                  f"{last_arr['point_pitch_deg']:+.2f}) cmd=({last_arr['cmd_yaw_deg']:+.2f},"
                  f"{last_arr['cmd_pitch_deg']:+.2f}) plate#{last_arr['plate_hit_index']}",
             (rx0 + 16, fy), _DIM, 0.37, 1)
    else:
        _txt(img, "last: (no shot arrived yet)", (rx0 + 16, fy), _DIM, 0.42, 1)
    fy += 22
    _txt(img, f"Stats = sim fired ballistics vs league_sim model (NOT real shots). v0={c.v0:g}",
         (rx0 + 16, ry0 + rh - 12), _DIM, 0.36, 1)
    return img


# ============================================================================
# 无头双窗口网页预览（VM/无 X 环境用；MJPEG 只绑 127.0.0.1，Mac 经 ssh -L 看）
# ============================================================================
def _preview_page(title, stream):
    return ("<!doctype html><meta charset='utf-8'><title>" + title + "</title>"
            "<style>html,body{margin:0;background:#000;width:100%;height:100%;"
            "overflow:hidden}img{display:block;width:100vw;height:100vh;"
            "object-fit:contain}</style>"
            "<img src='/" + stream + "'>")


class _WebPreview:
    """`--web-preview PORT`：/ 导航页；/a、/b 两个独立 MJPEG 流（窗口 A/B）；
    /view/c + /timeline.png 为跟随时序实时线（窗口 C，每秒刷新，读 trace 增量）。

    线程安全 + 不拖慢控制环：主循环 publish() 只登记最新帧引用（不做 JPEG 编码）；
    独立编码线程仅在有人订阅时把最新帧编码成 JPEG 并唤醒 HTTP 流线程。
    时序线只在 HTTP 线程里按需渲染（1 s 节流），不占控制环时间。
    """

    _HTML = ("<!doctype html><meta charset='utf-8'><title>SIMFIRE 实时窗口</title>"
             "<body style='background:#141418;color:#ddd;font-family:monospace;padding:18px'>"
             "<h3>SIMFIRE 三窗口（分离预览）</h3>"
             "<p><a href='/view/a' target='_blank' style='color:#5cf;font-size:16px'>"
             "窗口 A：识别 / 跟随</a>　｜　"
             "<a href='/view/b' target='_blank' style='color:#5cf;font-size:16px'>"
             "窗口 B：模拟发弹 / 弹道 / 命中率</a>　｜　"
             "<a href='/view/c' target='_blank' style='color:#5cf;font-size:16px'>"
             "窗口 C：跟随时序实时线</a></p>"
             "<p style='color:#888'>点链接各开一个浏览器窗口；仅 127.0.0.1 回环，"
             "Mac 侧用 ssh -L 隧道访问（/view/c 或 /timeline.png）。</p></body>")

    _PAGE_A = _preview_page("窗口 A：识别 / 跟随", "a")
    _PAGE_B = _preview_page("窗口 B：弹道 / 命中率", "b")
    # 窗口 C：整页只一张 <img>，JS 每 900 ms 换一次 /timeline.png（服务端 0.6 s 节流）
    _PAGE_C = ("<!doctype html><meta charset='utf-8'><title>窗口 C：跟随时序（实时）</title>"
               "<style>html,body{margin:0;background:#0b0f14;width:100%;height:100%;"
               "overflow:hidden}img{display:block;width:100vw;height:100vh;"
               "object-fit:contain}</style>"
               "<img id='tl' alt='timeline' src='/timeline.png'>"
               "<script>setInterval(function(){var i=document.getElementById('tl');"
               "if(i)i.src='/timeline.png?_='+Date.now();},900);</script>")

    def __init__(self, port, host="127.0.0.1", trace_path=None, label=""):
        self.port, self.host = int(port), host
        self._a = None
        self._b = None
        self._latest_a = None
        self._latest_b = None
        self._cond = threading.Condition()
        self._want_a = False
        self._want_b = False
        self._http = None
        self._thread = None
        self._enc_thread = None
        self._stop = False
        self._enc_ms = 0.0
        # 窗口 C：实时时序线（读 trace 增量；与 scripts/plot_session.py 同数据源）
        self._trace_path = trace_path
        self._tl_label = label or ""
        self._tl_tail = None
        self._tl_lock = threading.Lock()
        self._tl_cache = None
        self._tl_cache_t = 0.0
        self._tl_cache_ws = 0.0
        self._tl_err_logged = False
        self._tl_render_ms = 0.0

    @property
    def want_a(self):
        return self._want_a

    @property
    def want_b(self):
        return self._want_b

    def need_b_render(self):
        """主循环是否该渲染窗口 B 的新帧：有 B 订阅且上一帧已被编码线程取走才渲染。

        2026-12-26 实测（Bruce）：render_fire_view 单次 4.66ms(p50)/5.39ms(p99)，原来只要有
        B 订阅就每帧在主循环调用（66fps 时段占满 5.8ms 余量、100fps 余量只有 1.6ms 必然掉帧）。
        编码线程按 PREVIEW_FPS=20 取走 `_latest_b`（取走后置 None）→ 这里把渲染自然限到
        ≤20 Hz 且无人看时 0 开销。
        """
        with self._cond:
            return bool(self._want_b and self._latest_b is None)

    def start(self):
        impl = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                pass

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/view/a", "/view/b", "/view/c"):
                    if path == "/view/a":
                        body = impl._PAGE_A.encode("utf-8")
                    elif path == "/view/b":
                        body = impl._PAGE_B.encode("utf-8")
                    elif path == "/view/c":
                        body = impl._PAGE_C.encode("utf-8")
                    else:
                        body = impl._HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path in ("/timeline.png", "/timeline"):
                    ws = None
                    if "?" in self.path:
                        for kv in self.path.split("?", 1)[1].split("&"):
                            if kv.startswith("window_s="):
                                try:
                                    ws = float(kv.split("=", 1)[1])
                                except ValueError:
                                    ws = None
                    png = impl.timeline_png(window_s=ws)
                    if png is None:
                        self.send_error(503)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(png)
                    return
                if path not in ("/a", "/b"):
                    self.send_error(404)
                    return
                is_a = path == "/a"
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if is_a:
                    impl._want_a = True
                else:
                    impl._want_b = True
                last = None
                try:
                    while True:
                        with impl._cond:
                            cur = impl._a if is_a else impl._b
                            if cur is last:
                                impl._cond.wait(timeout=1.0)
                                cur = impl._a if is_a else impl._b
                        if cur is not None and cur is not last:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(cur)).encode("ascii") + b"\r\n\r\n" + cur + b"\r\n")
                            self.wfile.flush()
                            last = cur
                except Exception:
                    pass
                finally:
                    if is_a:
                        impl._want_a = False
                    else:
                        impl._want_b = False

        self._http = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._http.serve_forever,
                                        kwargs={"poll_interval": 0.2}, daemon=True)
        self._thread.start()
        self._enc_thread = threading.Thread(target=self._encode_loop, daemon=True)
        self._enc_thread.start()
        return self

    PREVIEW_FPS = 20.0   # 网页窗口预览帧率上限（2026-12-24: 30→20，为 60fps 控制环留 CPU/GIL 余量）

    def _encode_loop(self):
        """后台 JPEG 编码：只订阅时编码最新帧；静止/无人看时 CPU 近零。"""
        import time as _time
        min_dt = 1.0 / max(1.0, float(self.PREVIEW_FPS))
        next_enc = 0.0
        while not self._stop:
            now = _time.monotonic()
            if now < next_enc:
                _time.sleep(min(next_enc - now, 0.02))
                continue
            with self._cond:
                if self._latest_a is None and self._latest_b is None:
                    self._cond.wait(timeout=0.5)
                a_img = self._latest_a if self._want_a else None
                b_img = self._latest_b if self._want_b else None
                self._latest_a = None
                self._latest_b = None
            if a_img is None and b_img is None:
                continue
            next_enc = now + min_dt
            ja = jb = None
            t0 = _time.perf_counter()
            try:
                if a_img is not None:
                    ok, buf = cv2.imencode(".jpg", a_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        ja = buf.tobytes()
                if b_img is not None:
                    ok, buf = cv2.imencode(".jpg", b_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok:
                        jb = buf.tobytes()
            except Exception:
                ja = jb = None
            self._enc_ms = 0.8 * self._enc_ms + 0.2 * ((_time.perf_counter() - t0) * 1000.0)
            if ja is None and jb is None:
                continue
            with self._cond:
                if ja is not None:
                    self._a = ja
                if jb is not None:
                    self._b = jb
                self._cond.notify_all()

    def publish(self, a_img=None, b_img=None):
        """主循环调用：只登记最新帧引用，立即返回（不做编码，不阻塞控制环）。"""
        with self._cond:
            if a_img is not None:
                self._latest_a = a_img
            if b_img is not None:
                self._latest_b = b_img
            self._cond.notify_all()

    TL_WINDOW_S = 60.0    # 窗口 C 显示最近多少秒（窗口 C 页内可用 ?window_s= 覆盖，默认 60）
    TL_MIN_INTERVAL = 1.5  # 两次渲染的最小间隔（秒；Pillow 渲染 60ms 会争 GIL，放到 1.5s 一次保证控制环 ≥60fps）

    def timeline_png(self, window_s=None):
        """窗口 C：按需渲染最近 window_s 秒的 yaw/pitch 实时时序 PNG（HTTP 线程内调用）。

        只读 trace 文件，不碰控制环；渲染失败只返回 None（页面显示 503），不影响测试。
        """
        import time as _time
        ws = float(window_s if window_s is not None else self.TL_WINDOW_S)
        ws = max(5.0, min(300.0, ws))
        now = _time.monotonic()
        with self._tl_lock:
            if (self._tl_cache is not None and abs(self._tl_cache_ws - ws) < 1e-6
                    and (now - self._tl_cache_t) < self.TL_MIN_INTERVAL):
                return self._tl_cache
        try:
            from .live_timeline import TraceTail, render_timeline_png
            if self._tl_tail is None:
                self._tl_tail = TraceTail(self._trace_path or "")
            frames = self._tl_tail.poll()
            if not frames:
                return None
            t0 = _time.perf_counter()
            png = render_timeline_png(frames, window_s=ws, label=self._tl_label)
            self._tl_render_ms = (_time.perf_counter() - t0) * 1000.0
        except Exception as e:
            if not self._tl_err_logged:
                self._tl_err_logged = True
                import traceback as _tb
                print(f"[web-preview] timeline render error: {type(e).__name__}: {e}", flush=True)
                _tb.print_exc()
            return None
        with self._tl_lock:
            self._tl_cache = png
            self._tl_cache_t = _time.monotonic()
            self._tl_cache_ws = ws
        return png

    def close(self):
        self._stop = True
        with self._cond:
            self._cond.notify_all()
        try:
            self._http.shutdown()
        except Exception:
            pass
        try:
            self._http.server_close()
        except Exception:
            pass

# ============================================================================
# main
# ============================================================================
def _build_parser():
    ap = argparse.ArgumentParser("live_simfire")
    ap.add_argument("--config", default="config/competition_live.yaml")
    ap.add_argument("--source", default="daheng", help="daheng|synthetic|video:<path>|opencv:<idx>")
    ap.add_argument("--detector", default="", help="onnx|threshold（默认按配置）")
    ap.add_argument("--onnx-threads", type=int, default=0,
                    help="ONNX Runtime intra_op_num_threads（0=ORT 默认；4 vCPU VM 建议 2–4）")
    ap.add_argument("--detector-device", default="",
                    help="ONNX Runtime 执行设备：cpu|cuda|trt（默认取配置 detector.device，缺省 cpu；不支持时自动回退 CPU）")
    ap.add_argument("--serial", action="store_true", help="发送 yaw/pitch 目标（恒 fire=False）")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--exposure", type=float, default=0.0)
    ap.add_argument("--gain", type=float, default=0.0)
    ap.add_argument("--no-roi", action="store_true")
    ap.add_argument("--live-deblur", dest="live_deblur", choices=("off", "refine", "deblur"),
                    default="", help="覆盖 detector.live_deblur：off|refine(仅角点精修)|deblur(ROI 去模糊+精修)")
    ap.add_argument("--adaptive-exposure", action="store_true")
    ap.add_argument("--no-adaptive", action="store_true")
    ap.add_argument("--exposure-min", type=float, default=15000.0)
    ap.add_argument("--exposure-max", type=float, default=80000.0)
    ap.add_argument("--target-mean", type=float, default=110.0)
    ap.add_argument("--exposure-calib", dest="exposure_calib", action="store_true", default=None,
                    help="启动前自动调曝光一次（真机大恒）：画面平均亮度迭代到 --target-mean 后固定")
    ap.add_argument("--no-exposure-calib", dest="exposure_calib", action="store_false", default=None,
                    help="关闭启动前自动调曝光（沿用固定曝光）")
    ap.add_argument("--exposure-calib-min", type=float, default=2000.0,
                    help="启动前调曝光下限 us（默认 2000）")
    ap.add_argument("--exposure-calib-max", type=float, default=80000.0,
                    help="启动前调曝光上限 us（默认 80000）")
    ap.add_argument("--exposure-calib-tol", type=float, default=10.0,
                    help="启动前调曝光亮度容差（默认 ±10）")
    ap.add_argument("--fps", type=float, default=0.0)
    ap.add_argument("--lead-ms", type=float, default=60.0,
                    help="yaw 前馈下限 ms；实际 lead=max(下限, 曝光中点→检测完成 age + --link-delay-ms)")
    ap.add_argument("--pitch-lead-ms", type=float, default=40.0)
    ap.add_argument("--link-delay-ms", type=float, default=6.0,
                    help="指令生效残余延迟 ms（串口发送+固件100Hz周期+读出/传输），计入 lead；"
                         "2026-12-28 实测校准 10→6：t_done→submit 3.26 + 串口末字节 1.22 + C板周期约1.5")
    ap.add_argument("--hold-ms", type=float, default=250.0,
                    help="丢目标后保持最后指令的最长时间 ms（须<300ms固件看门狗；0=关闭）")
    ap.add_argument("--dist-alpha", type=float, default=0.2,
                    help="距离 EMA 平滑系数（0=关闭；用于弹道俯仰补偿与发弹距离）")
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--smooth-alpha", type=float, default=0.35)
    ap.add_argument("--smooth-beta", type=float, default=0.08)
    ap.add_argument("--max-jump", type=float, default=12.0)
    ap.add_argument("--max-step", type=float, default=4.0)
    ap.add_argument("--no-smooth-pitch", action="store_true")
    ap.add_argument("--pitch-alpha", type=float, default=0.40)
    ap.add_argument("--pitch-beta", type=float, default=0.08)
    ap.add_argument("--pitch-max-jump", type=float, default=6.0)
    ap.add_argument("--pitch-max-step", type=float, default=2.0)
    ap.add_argument("--rate-gate", type=float, default=5.0,
                    help="lead_rate_gate_dps：角速度低于该值不加 lead（° /s）")
    ap.add_argument("--filter", choices=("kf", "ab"), default="kf",
                    help="目标角平滑器：kf=CV 卡尔曼（默认）；ab=旧 alpha-beta")
    ap.add_argument("--kf-q", type=float, default=250.0,
                    help="KF 过程噪声加速度谱密度 (deg/s²)")
    ap.add_argument("--kf-r", type=float, default=0.20,
                    help="KF 测量噪声标准差 (deg)")
    ap.add_argument("--kf-gate", type=float, default=16.0,
                    help="KF 新息 NIS 门限（卡方 1 自由度）")
    ap.add_argument("--pitch-kf-q", type=float, default=6.0,
                    help="pitch 轴 KF 过程噪声加速度谱密度 (deg/s²)；默认 6 远低于 yaw 的 30（小板高度噪声大）")
    ap.add_argument("--pitch-kf-r", type=float, default=0.9,
                    help="pitch 轴 KF 测量噪声标准差 (deg)；默认 0.9（yaw 0.30）")
    ap.add_argument("--pitch-kf-gate", type=float, default=9.0,
                    help="pitch 轴 KF 新息 NIS 门限（默认 9，比 yaw 的 16 更严）")
    ap.add_argument("--pitch-rate-gate", type=float, default=3.0,
                    help="pitch 轴 lead 外推角速度门限 (deg/s)；默认 3（yaw 8）")
    ap.add_argument("--send-hz", type=float, default=0.0,
                    help="上位机→C 板指令下发频率 Hz（0=配置 serial.send_hz，默认 100，≥60）")
    ap.add_argument("--max-slew-dps", type=float, default=540.0,
                    help="下发指令斜率上限 °/s（0=关闭）")
    ap.add_argument("--tx-trigger", choices=("frame", "timer"), default="frame",
                    help="下发触发：frame=来一帧新后验立刻发（默认，消拍频）；timer=固定 send_hz 节拍")
    ap.add_argument("--tx-deadband", type=float, default=0.03,
                    help="静止微抖死区 °：相对上一帧下发值变化小于该值则沿用旧值（0=关）")
    ap.add_argument("--tx-max-step", type=float, default=1.4,
                    help="逐帧下发步进限幅 °（60Hz 折算为 84°/s；0=关）：重捕/换板时把阶跃摊成平滑斜坡")
    ap.add_argument("--tx-pitch-deadband", type=float, default=0.12,
                    help="pitch 轴静止死区 °（默认 0.12；yaw 用 --tx-deadband 0.03）")
    ap.add_argument("--tx-pitch-tau-ms", type=float, default=50.0,
                    help="pitch 轴下发一阶低通时间常数 ms（默认 50；0=关）：限带宽压 15–30Hz 抖动")
    ap.add_argument("--tx-yaw-tau-ms", type=float, default=0.0,
                    help="yaw 轴下发一阶低通时间常数 ms（默认 0=关；保留 yaw 响应）")
    ap.add_argument("--tx-double-send", dest="tx_double_send", action="store_true", default=None,
                    help="下行双帧冲刷：每帧连续写两遍同一帧（28B 单次 write），覆盖 C 板 DMA offset14 残留旧帧；默认取 serial.double_send")
    ap.add_argument("--no-tx-double-send", dest="tx_double_send", action="store_false", default=None,
                    help="关闭下行双帧冲刷（单帧 14B）")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--lock-grace", type=float, default=0.25)
    ap.add_argument("--center-servo", dest="center_servo", action="store_true",
                    help="屏幕中心视觉伺服：每次识别锁定装甲板即按离主点偏差直接发 yaw/pitch 增量")
    ap.add_argument("--no-center-servo", dest="center_servo", action="store_false")
    ap.set_defaults(center_servo=False)
    ap.add_argument("--center-kp", type=float, default=0.14, help="外环比例增量系数 kp_inc：每拍发 kp_inc*误差 给 C 板累加，温和外环 I 消静差")
    ap.add_argument("--pred-box-lead-ms", type=float, default=80.0, help="亮黄预测框：相对当前时刻向前预测的目标位置提前时间(ms)")
    ap.add_argument("--no-pred-box", dest="pred_box", action="store_false", help="关闭亮黄预测框叠加显示")
    ap.set_defaults(pred_box=True)
    ap.set_defaults(center_pred_abs=True)
    ap.add_argument("--center-yaw-kp", type=float, default=0.14, help="yaw 轴专用增量系数（pitch 用 --center-kp，yaw 振荡更敏感故单独调低）")
    ap.add_argument("--center-kd", type=float, default=0.12,
                    help="增量式 PID 的 D 项：kd×低通(Δ误差)（默认 0.12≈超前 26ms；0.7 在旧的 22Hz 下发+"
                         "90ms 环路延时下会在 4.4Hz 自激成极限环，2026-12-25 实测）；0=纯 P 增量")
    ap.add_argument("--center-send-hz", type=float, default=100.0,
                    help="中心伺服增量下发到 C 板的固定节拍 Hz（默认 100：独立线程按拍均摊发送，"
                         "不再被相机帧率/30ms 门限量化；0=退回主循环按帧直发）")
    ap.add_argument("--center-event-kick", action="store_true",
                    help="事件触发相位重置：每帧 submit 到达立即先发一拍再按 hz 节拍续发，"
                         "去掉新帧信息等下一拍的 0..period 相位延迟（200Hz 平均省 2.5ms）")
    ap.add_argument("--center-ki", type=float, default=2.0, help="外环 PI 积分速率 ki (1/s)：持续推掉 C 板 PD 内环留下的稳态误差")
    ap.add_argument("--center-i-max", type=float, default=3.0, help="外环积分项最大目标偏移量(度)，抗积分饱和防超调")
    ap.add_argument("--center-max-step", type=float, default=0.5, help="外环单拍最大增量(度)")
    ap.add_argument("--center-deadband", type=float, default=0.12, help="中心伺服死区(度)，进死区发 0 停稳")
    # 2026-12-24 P3：主机侧 yaw 速度阻尼（s）：指令目标减去 damp×实测云台角速度，
    # 抑制 C 板 yaw 位置环阶跃超调/来回穿设定点；0 关闭。
    ap.add_argument("--yaw-damp", type=float, default=0.0)
    # 2026-12-25：三态跟踪治理（TRACK/COAST/LOST）+ 误差自适应增益 + 旋转/移动分离预测
    ap.add_argument("--no-governor", dest="governor", action="store_false",
                    help="关闭三态跟踪治理（丢检即冻结旧行为），A/B 用")
    ap.set_defaults(governor=True)
    ap.add_argument("--coast-frames", type=int, default=3,
                    help="COAST 允许连续丢检帧数（默认 3）")
    ap.add_argument("--coast-s", type=float, default=0.12,
                    help="COAST 最长时长 s（默认 0.12；超过即 LOST 冻结）")
    ap.add_argument("--reacquire-frames", type=int, default=3,
                    help="LOST->TRACK 需连续有观测帧数（默认 3）")
    ap.add_argument("--no-gain-adaptive", dest="gain_adaptive", action="store_false",
                    help="关闭中心伺服误差自适应增益（A/B 用）")
    ap.set_defaults(gain_adaptive=True)
    ap.add_argument("--gain-mid-err", type=float, default=0.6, help="自适应增益：中误差阈值 deg")
    ap.add_argument("--gain-far-err", type=float, default=3.0, help="自适应增益：大误差阈值 deg")
    ap.add_argument("--gain-mid-kp-scale", type=float, default=1.4)
    ap.add_argument("--gain-mid-step-scale", type=float, default=1.6)
    ap.add_argument("--gain-far-kp-scale", type=float, default=1.7)
    ap.add_argument("--gain-far-step-scale", type=float, default=2.5)
    ap.add_argument("--no-pred-split", dest="pred_split", action="store_false",
                    help="关闭旋转/移动分离预测（A/B 用）")
    ap.set_defaults(pred_split=True)
    ap.add_argument("--no-center-pred-abs", dest="center_pred_abs", action="store_false",
                    help="关闭中心伺服 yaw 的 KF 预测绝对目标直控（退回旧像素误差 P 增量，默认开启直控）")
    ap.add_argument("--center-pred-rate-gate", type=float, default=2.0,
                    help="中心伺服预测模式下 KF 外推速度门限(deg/s，默认2.0；原 rate-gate=8 导致低速目标不外推)")
    ap.add_argument("--center-pred-extra-lead-ms", type=float, default=0.0,
                    help="中心伺服 yaw 预测额外提前时间(ms，叠加在原 lead_y 之上，默认0)")
    # yaw 预测提前量含弹丸飞行时间 ToF（v0 默认取 config.ballistics.v0=15 m/s，距离逐帧取实测 dist_f）
    ap.add_argument("--yaw-tof-scale", type=float, default=1.0,
                    help="yaw 预测时域中弹丸纯飞行时间(ToF)的权重(默认1.0；0=关闭ToF只留链路延迟)")
    ap.add_argument("--yaw-v0", type=float, default=0.0,
                    help="弹丸初速 m/s；0=取 config.ballistics.v0（当前配置为 15.0 m/s）")
    ap.add_argument("--yaw-tof-max-s", type=float, default=0.65,
                    help="yaw 的 ToF 上限秒数（防异常深度算出过大提前量，默认0.65s）")
    ap.add_argument("--yaw-tof-launch-scale", type=float, default=0.0,
                    help="机械拨弹延迟 launch_delay_s 计入 yaw 提前量的比例(默认0：跟随预览不计拨弹机械延迟)")
    ap.add_argument("--yaw-aim-tau-ms", type=float, default=12.0,
                    help="yaw 绝对预测目标输出一阶低通时间常数 ms（默认12ms，轻快跟随不拖尾）")
    ap.add_argument("--yaw-mv-lead-cap", type=float, default=5.0,
                    help="平移模式 yaw 提前量硬上限 deg（默认5°，配合偏移速率限制防过冲）")
    ap.add_argument("--cs-yaw-slew-rad", type=float, default=0.5,
                    help="abs 模式下 yaw 目标出口硬限速(rad/s，默认0.5≈28.6°/s，20ms跳变上界0.01rad；pitch保持1.0不变)")
    ap.add_argument("--cs-presync-after-s", type=float, default=0.35,
                    help="连续无有效观测超过该时长(s)才冻结进入编码器预同步；短丢检保持上一目标不跳编码器")
    # 2026-12-26：反小陀螺+移动叠加预测与无过冲软着陆下发（默认开启，可用 --no-ag-overlay / --cs-soft-landing-kp 0 回退）
    ap.add_argument("--no-ag-overlay", dest="ag_overlay", action="store_false",
                    help="关闭 AntiGyroMoveOverlayPredictor 叠加预测，退回原 KF lead 绝对目标直控")
    ap.set_defaults(ag_overlay=True)
    ap.add_argument("--ag-motor-lag-comp-ms", type=float, default=55.0, help="电机闭环纯延迟补偿 ms（2026-12-26 真机 072534 实测 st 对 tx 纯延迟 55ms、残差 0.19°；原 120 多推 65ms）")
    ap.add_argument("--no-servo-lead", dest="servo_lead", action="store_false",
                    help="关闭方向修正后的 ServoLeadPredictor（回退到裸生产 yaim 便于 A/B 对比）")
    ap.set_defaults(servo_lead=True)
    ap.add_argument("--servo-lead-win-s", type=float, default=0.40,
                    help="ServoLeadPredictor 局部线性速度窗口 s（默认0.40s：跨摆动周期消除往复分量、保留真平移速度）")
    ap.add_argument("--servo-lead-h-ms", type=float, default=330.0,
                    help="ServoLeadPredictor 平移提前时域 ms（默认330ms：ToF 270 + 电机纯延迟55 + 处理/链路，与旋转时域统一）")
    ap.add_argument("--servo-lead-mv-cap", type=float, default=3.0,
                    help="ServoLeadPredictor 伺服移动提前量硬上限 deg（默认3.0°，防把准星推出锁定板外空档）")
    ap.add_argument("--servo-lead-tau-b-ms", type=float, default=100.0,
                    help="ServoLeadPredictor 位置基座低通 ms（默认100ms，带速度滞后补偿，匀速平移零稳态滞后）")
    ap.add_argument("--servo-lead-spin-gain", type=float, default=0.7,
                    help="ServoLeadPredictor 小陀螺轨道旋转提前量缩放（仅 w_gyro>0.3 自转活跃时叠加，默认0.7）")
    ap.add_argument("--ag-servo-tau-base-ms", type=float, default=110.0,
                    help="（旧参数兼容保留，默认由 ServoLeadPredictor 接管）")
    ap.add_argument("--ag-servo-tau-lead-ms", type=float, default=60.0,
                    help="叠加预测伺服提前量平滑时间常数 ms（默认60ms）")
    ap.add_argument("--no-spin-stable-lead", dest="spin_stable_lead", action="store_false",
                    help="关闭纯旋转段平滑稳定中心策略（退回纯 ServoLead 输出）")
    ap.add_argument("--spin-stable-tau-ms", type=float, default=150.0,
                    help="纯旋转内部平滑中心时间常数 ms（默认150）")
    ap.add_argument("--spin-stable-offset-deg", type=float, default=1.5,
                    help="沿主切板方向的前缘小偏置 deg（默认1.5，避免停正中板缝）")
    ap.set_defaults(spin_stable_lead=False)  # 默认关闭后处理干预层，保持用户验证认可的 ServoLead 原版输出
    ap.add_argument("--no-smooth-lock", dest="no_smooth_lock", action="store_true",
                    help="关闭平稳跟拍交切直控（回退原版 ServoLead 直控目标），默认开启平稳跟拍")
    ap.add_argument("--smooth-lock", dest="no_smooth_lock", action="store_false")
    ap.set_defaults(no_smooth_lock=False)
    ap.add_argument("--ag-servo-lead-h-ms", type=float, default=75.0,
                    help="伺服移动提前量折算时域上限 ms（默认75ms，避免对3Hz摆动乘ToF出假速度；弹着预测/轨道相位不缩）")
    ap.add_argument("--ag-horizon-comp-ms", type=float, default=75.0,
                    help="移动趋势支路时域补偿(ms，叠加在弹丸 ToF 上，默认75ms 覆盖链路+云台内环滞后)")
    ap.add_argument("--ag-orbit-comp-ms", type=float, default=5.0,
                    help="小陀螺轨道相位支路时域补偿(ms，叠加在弹丸 ToF 上，默认5ms)")
    ap.add_argument("--ag-orbit-r-m", type=float, default=0.32,
                    help="装甲板绕车心公转半径 m（默认0.32m，影响反小陀螺轨道圆几何）")
    ap.add_argument("--ag-n-slots", type=int, default=4,
                    help="靶车装甲板对称槽数 N（默认4；2板靶架可设2），用于模 2π/N 轨道相位锁相")
    ap.add_argument("--cs-soft-landing-kp", type=float, default=30.0,
                    help="yaw 设定点软着陆比例系数(1/s，默认30；0=退回纯硬限速 step_to_abs)。0.5 rad/s 硬限速红线始终不变")
    ap.add_argument("--cam-exposure-lag-ms", type=float, default=None,
                    help="编码器查询相对 t_cap_raw 回退的补偿初值(ms)。大恒默认初始8ms并在线自校准（无积压时实测最优~2ms，"
                         "积压时会自动追到几十ms）；视频/合成源默认0")
    ap.add_argument("--cam-lag-auto", dest="cam_lag_auto", action="store_true",
                    help="手动开启曝光-编码器对齐在线自校准（默认关闭，固定使用 --cam-exposure-lag-ms）")
    ap.add_argument("--no-cam-lag-auto", dest="cam_lag_auto", action="store_false",
                    help="关闭曝光-编码器对齐在线自校准（默认即关闭）")
    ap.set_defaults(cam_lag_auto=False)
    ap.add_argument("--ag-mv-lead-cap", type=float, default=6.0,
                    help="移动趋势支路 move_lead 上限(deg，默认6°，防静止靶假趋势顶满14°把靶推出视场)")
    ap.add_argument("--ag-max-total-lead-deg", type=float, default=7.0,
                    help="叠加预测总偏移包络上限(deg，默认7°，远小于640x640半视场~14°，保证靶子不被预测提前量甩出画面)")
    ap.add_argument("--pred-ff-scale", type=float, default=0.6,
                    help="分离预测速度前馈叠加到中心伺服的系数（0=只记录指标不参与控制）")
    ap.add_argument("--allow-pitch-scale-comp", action="store_true",
                    help="显式允许 serial.state_pitch_scale/pitch_tx_scale 偏离 1.0（默认拒绝启动）")
    ap.add_argument("--reacquire-reset-s", type=float, default=0.40)
    ap.add_argument("--edge-margin", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--record", default="", help="视频输出（mp4v；帧率=实测控制环 fps）")
    ap.add_argument("--record-fps", type=float, default=0.0)
    ap.add_argument("--trace", default="", help="扩展 trace JSONL 输出路径（trace_v 2）")
    ap.add_argument("--session-id", default="")
    ap.add_argument("--profile", default="")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--web-preview", type=int, default=0,
                    help="无头双窗口网页预览端口（0=关；>0 在 127.0.0.1 提供 /、/a、/b MJPEG，"
                         "配合 ssh -L 在 Mac 浏览器中分窗查看）")
    ap.add_argument("--log", default="~/live_simfire_detail.log")
    # ---- 模拟发弹（simfire）参数 ----
    ap.add_argument("--sim-plate", default="small", choices=("small", "large"))
    ap.add_argument("--sim-distance", type=float, default=3.0, help="靶机中心到本机中心水平距离 m")
    ap.add_argument("--sim-azimuth", type=float, default=0.0, help="靶机方位角 deg（+ 向左）")
    ap.add_argument("--sim-spin", type=float, default=540.0, help="自转角速度 °/s（0=静止）")
    ap.add_argument("--sim-plates", type=int, default=4, help="板数 1..4（4=四板 90° 等分）")
    ap.add_argument("--sim-armor-radius", type=float, default=0.25,
                    help="板心到整机转轴半径 m（默认 0.25=现场实测双板间距 138.8px/3.38m 的 4 板 90° 靶）")
    ap.add_argument("--sim-pitch-level-deg", type=float, default=61.9,
                    help="仿真几何用：云台编码器 pitch 水平零位 deg（elevation = level - pitch_enc）；"
                         "实机编码器 pitch≈62.7° 时水平（差≈-0.8°），用于把编码器角换算到 aim 系 z 向上")
    ap.add_argument("--sim-armor-height", type=float, default=0.30)
    ap.add_argument("--sim-pivot-height", type=float, default=0.35)
    ap.add_argument("--sim-v0", type=float, default=0.0,
                    help="模拟弹丸初速 m/s；0=取 config.ballistics.v0（当前配置 15 m/s）")
    ap.add_argument("--sim-cooldown", type=float, default=1.0, help="模拟发弹冷却 s")
    ap.add_argument("--sim-quantize", type=float, default=0.1, help="出膛 10Hz 量化 s")
    ap.add_argument("--sim-gate", default="track", choices=("track", "aligned"),
                    help="模拟发弹门控：track=有有效 Pose；aligned=再要求 |dyaw|,|dpitch|<=tol")
    ap.add_argument("--sim-align-tol", type=float, default=1.5, help="aligned 门控角容差 deg")
    ap.add_argument("--sim-aim-sigma-yaw", type=float, default=0.0)
    ap.add_argument("--sim-aim-sigma-pitch", type=float, default=0.0)
    ap.add_argument("--sim-v0-sigma", type=float, default=0.0)
    ap.add_argument("--pitch-drop-frac", type=float, default=(1.0 / 6.0),
                    help="pitch 下坠预留量（平滑板像高的比例，默认 1/6≈0.1667 块板高；正=准星高于板心给弹丸留落点；0=关闭）")
    ap.add_argument("--pitch-drop-max-deg", type=float, default=0.6,
                    help="pitch 下坠预留角上限 deg（安全上限，默认 0.6°）")
    ap.add_argument("--sim-pitch-comp", default="table", choices=("table", "off"),
                    help="模拟发弹俯仰补偿：table=按弹道表抬高出膛角（真实火控口径，默认；"
                         "直瞄无补偿在 3 m 处低 ~200 mm 必脱靶）；off=按视线直瞄（旧行为）")
    ap.add_argument("--sim-pitch-bias", type=float, default=0.0,
                    help="出膛俯仰额外偏置 deg（正=抬高；对应实车 planner 偏置，默认 0）")
    ap.add_argument("--sim-summary-out", default="",
                    help="①模拟发弹汇总 JSON 路径（留空=与 --trace 同目录 simfire_summary.json）")
    return ap


def main(argv=None):
    ap = _build_parser()
    a = ap.parse_args(argv)
    if a.record_fps < 0:
        ap.error("--record-fps must be >= 0")

    global _ACTIVE_LOG_PATH
    started_wall = time.time()
    started_iso = datetime.datetime.fromtimestamp(started_wall).astimezone().isoformat(
        timespec="milliseconds")
    log_path = os.path.expanduser(a.log)
    _ACTIVE_LOG_PATH = log_path
    log_dir = os.path.dirname(os.path.abspath(log_path))
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    logf = open(log_path, "w", encoding="utf-8", buffering=1)

    def log(*x):
        line = " ".join(str(v) for v in x)
        print(line, flush=True)
        logf.write(line + "\n")

    argv_list = ["-m", "autoaim.live_simfire"] + [
        str(v) for v in (argv if argv is not None else sys.argv[1:])]

    cam = None
    link = None
    cmd_tx = None
    writer = None
    trace = None
    engine = None
    pending = []
    video_size = (640, 640)
    video_frames = 0
    vf_idx = 0
    rec_fps_used = None
    first_frame_wall = None
    last_frame_wall = None
    rec_fps_fixed = float(a.record_fps) if a.record_fps > 0 else None
    summary_path = ""
    preview = None
    if a.web_preview:
        try:
            preview = _WebPreview(a.web_preview, trace_path=a.trace,
                                  label=a.session_id or "").start()
            log(f"web preview: http://127.0.0.1:{a.web_preview}/  "
                f"(/a=window A, /b=window B, /view/c=window C 跟随时序实时线)")
        except Exception as e:
            log(f"WARN web preview failed on port {a.web_preview}: {type(e).__name__}: {e}")
            preview = None

    def write_video_frame(img_, row_, lock_bbox_, draw_overlay=True):
        nonlocal vf_idx, video_frames, first_frame_wall, last_frame_wall
        row_["video_frame"] = vf_idx
        if first_frame_wall is None:
            first_frame_wall = row_["wall"]
        last_frame_wall = row_["wall"]
        if draw_overlay:
            _draw_recording_overlay(
                img_, a.session_id, vf_idx, row_["t"], row_["wall"], row_["mode"],
                row_["dets"], row_["lock"], row_["lat_ms"], row_["exp_us"], row_["mean"],
                row_["fps"], lock_bbox=lock_bbox_)
        writer.write(img_)
        video_frames += 1
        if trace is not None:
            trace.frame(row_)
        vf_idx += 1

    try:
        cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
        if getattr(a, "tx_double_send", None) is not None:
            cfg.setdefault("serial", {})["double_send"] = bool(a.tx_double_send)
        adaptive = (a.adaptive_exposure or a.fast) and not a.no_adaptive
        if a.fps > 0:
            cfg["camera"]["fps"] = float(a.fps)
        if a.exposure > 0:
            cfg["camera"]["exposure_us"] = float(a.exposure)
        if a.gain > 0:
            cfg["camera"]["gain"] = min(40.0, float(a.gain))
        if a.fast:
            cfg["camera"]["exposure_us"] = float(a.exposure or 40000.0)
            cfg["camera"]["gain"] = min(40.0, float(a.gain or 16.0))
        if getattr(a, "live_deblur", ""):
            from .real_vision import apply_cli_override
            apply_cli_override(cfg.setdefault("detector", {}), a.live_deblur)
        intr = cfg["intrinsics"]

        # 模拟发弹引擎（先建，配置错误 fail-fast）
        bcfg = cfg.get("ballistics", {}) or {}
        scfg = SimFireConfig(
            plate=a.sim_plate, distance_m=a.sim_distance, azimuth_deg=a.sim_azimuth,
            spin_dps=a.sim_spin, n_plates=a.sim_plates,
            armor_radius_m=a.sim_armor_radius, armor_height_m=a.sim_armor_height,
            pivot_height_m=a.sim_pivot_height, v0=float(a.sim_v0 or bcfg.get("v0", 16.0)),
            k_drag=float(bcfg.get("k_drag", 0.0043965)), g=float(bcfg.get("g", 9.81)),
            launch_delay_s=float(bcfg.get("launch_delay_s", 0.165)),
            pre_fire_s=float(bcfg.get("pre_fire_s", 0.122)),
            quantize_s=a.sim_quantize, cooldown_s=a.sim_cooldown,
            aim_sigma_yaw_deg=a.sim_aim_sigma_yaw, aim_sigma_pitch_deg=a.sim_aim_sigma_pitch,
            v0_sigma=a.sim_v0_sigma,
        )
        engine = SimFireEngine(scfg, t0_wall=started_wall)
        # 与引擎同口径的 2D 弹道表（用于出膛俯仰补偿；v0/k_drag/g 与 simfire 一致）
        fire_ball = Ballistics(v0=scfg.v0, k_drag=scfg.k_drag, g=scfg.g,
                               launch_delay_s=scfg.launch_delay_s, pre_fire_s=scfg.pre_fire_s)

        if a.trace:
            meta = _build_trace_meta(a, cfg, argv_list, started_wall, started_iso, None)
            meta["trace_v"] = 2
            meta["trace_kind"] = "simfire_ext_v2"
            meta["extends_trace_v"] = TRACE_V
            meta["simfire"] = {
                "simfire_v": SIMFIRE_VERSION,
                "plate": scfg.plate, "distance_m": scfg.distance_m,
                "azimuth_deg": scfg.azimuth_deg, "spin_dps": scfg.spin_dps,
                "n_plates": scfg.n_plates, "armor_radius_m": scfg.armor_radius_m,
                "armor_height_m": scfg.armor_height_m, "pivot_height_m": scfg.pivot_height_m,
                "cam_offset_m": scfg.cam_offset_m, "bullet_radius_m": scfg.bullet_radius_m,
                "v0": scfg.v0, "k_drag": scfg.k_drag, "g": scfg.g,
                "launch_delay_s": scfg.launch_delay_s, "pre_fire_s": scfg.pre_fire_s,
                "quantize_s": scfg.quantize_s, "cooldown_s": scfg.cooldown_s,
                "sim_gate": a.sim_gate, "sim_align_tol": a.sim_align_tol,
                "armor_w_m": engine.armor_w, "armor_h_m": engine.armor_h,
                "aim_sigma_yaw_deg": scfg.aim_sigma_yaw_deg,
                "aim_sigma_pitch_deg": scfg.aim_sigma_pitch_deg,
                "v0_sigma": scfg.v0_sigma,
                "pitch_comp": a.sim_pitch_comp,
                "pitch_bias_deg": float(a.sim_pitch_bias),
                "note": "all shot rows / stats are SIM fired ballistics (NOT real fire)",
            }
            meta["smooth"] = {
                "filter": a.filter, "kf_q_acc_dps2": a.kf_q, "kf_r_meas_deg": a.kf_r,
                "kf_gate_chi2": a.kf_gate,
                "pitch_kf_q_acc_dps2": a.pitch_kf_q,
                "pitch_kf_r_meas_deg": a.pitch_kf_r,
                "pitch_kf_gate_chi2": a.pitch_kf_gate,
                "pitch_rate_gate": a.pitch_rate_gate,
                "alpha": a.smooth_alpha, "beta": a.smooth_beta, "max_jump": a.max_jump,
                "max_step": a.max_step, "lead_ms": a.lead_ms, "rate_gate": a.rate_gate,
                "pitch_alpha": a.pitch_alpha, "pitch_beta": a.pitch_beta,
                "pitch_max_step": a.pitch_max_step, "pitch_lead_ms": a.pitch_lead_ms,
                "link_delay_ms": a.link_delay_ms, "hold_ms": a.hold_ms,
                "dist_alpha": a.dist_alpha,
                "lead_rule": "max(lead_ms, (t_done - t_capture) + link_delay_ms)",
                "lock_grace_s": a.lock_grace, "edge_margin_px": a.edge_margin,
                "no_smooth": bool(a.no_smooth or a.no_smooth_pitch),
                "no_lock": bool(a.no_lock),
            }
            meta["command_tx"] = {
                "send_hz": float(a.send_hz if a.send_hz > 0
                                 else (cfg["serial"].get("send_hz", 100.0))),
                "link_delay_ms": a.link_delay_ms,
                "max_extrap_s": 0.12,
                "max_slew_dps": a.max_slew_dps,
                "tx_trigger": a.tx_trigger,
                "tx_deadband_deg": a.tx_deadband,
                "tx_pitch_deadband_deg": a.tx_pitch_deadband,
                "tx_yaw_lowpass_tau_ms": a.tx_yaw_tau_ms,
                "tx_pitch_lowpass_tau_ms": a.tx_pitch_tau_ms,
                "tx_max_step_deg": a.tx_max_step,
                "double_send": bool(cfg["serial"].get("double_send", False)),
                "heartbeat_ms": 50.0,
            }
            meta["governor"] = {
                "enabled": bool(a.governor), "coast_frames": int(a.coast_frames),
                "coast_s": float(a.coast_s), "reacquire_frames": int(a.reacquire_frames),
                "gain_adaptive": bool(a.gain_adaptive),
                "gain_mid_err": float(a.gain_mid_err), "gain_far_err": float(a.gain_far_err),
                "gain_mid_kp_scale": float(a.gain_mid_kp_scale),
                "gain_mid_step_scale": float(a.gain_mid_step_scale),
                "gain_far_kp_scale": float(a.gain_far_kp_scale),
                "gain_far_step_scale": float(a.gain_far_step_scale),
                "lead_scale": dict(LEAD_SCALE), "q_scale": dict(Q_SCALE),
            }
            meta["center_pid"] = {
                "kp_yaw": float(a.center_yaw_kp), "kp_pitch": float(a.center_kp),
                "kd": float(a.center_kd), "deadband_deg": float(a.center_deadband),
                "max_step_deg": float(a.center_max_step),
                "send_hz": float(a.center_send_hz),
                "gain_adaptive": bool(a.gain_adaptive),
                "note": "增量式 PID：u=kp*e*dt_k+D+ff（D=kd*低通Δe，±0.5/0.4°限幅；"
                        "dt_k=帧间隔/30ms；增量经 delta_pacer 以固定 send_hz 摊平下发）",
            }
            meta["prediction_split"] = {
                "enabled": bool(a.pred_split), "ff_scale": float(a.pred_ff_scale),
                "params": dict(PRED_DEFAULT_PARAMS),
                "note": "spin=residual(short-window slope) / move=center low-band CV(+dist_rate); "
                        "yaw/pitch 各自 lead 分开记录在 frame.pred",
            }
            trace = TraceWriter(a.trace, meta)
            summary_path = a.sim_summary_out or os.path.join(
                os.path.dirname(os.path.abspath(a.trace)), "simfire_summary.json")

        if a.source.startswith("video:"):
            cam = VideoCamera(a.source.split(":", 1)[1])
        elif a.source.startswith("opencv:"):
            cam = OpenCVCamera(int(a.source.split(":", 1)[1]))
        elif a.source == "synthetic":
            cam = SyntheticCamera(intr, cfg["camera"].get("width", 640),
                                  cfg["camera"].get("height", 640))
        else:
            cam = DahengCamera(cfg["camera"])

        if a.detector == "threshold":
            det = ThresholdDetector("red", min_area=60)
        else:
            mp = cfg["detector"]["model_path"]
            for c_ in (mp, "weights/rm4pt_best.onnx", "../../models/rm4pt/rm4pt_best.onnx"):
                if c_ and os.path.exists(c_):
                    mp = c_
                    break
            det_dev = a.detector_device or cfg["detector"].get("device", "cpu")
            det = OnnxDetector(mp, color=cfg["detector"].get("color"),
                               threads=a.onnx_threads, device=det_dev)
        # 真机视觉前端（detector.live_deblur.enable=false 时原样返回）
        det = maybe_wrap_detector(det, cfg.get("detector", {}))

        _ext = cfg["extrinsics"]
        pnp = PnPSolver(intr, _ext, cfg["armor"]["width"], cfg["armor"]["height"],
                        boresight_yaw=float(_ext.get("boresight_yaw_deg", 0.0)),
                        boresight_pitch=float(_ext.get("boresight_pitch_deg", 0.0)),
                        yaw_sign=cfg.get("pnp", {}).get("yaw_sign", 1.0))
        if a.serial:
            _check_serial_scale_guard(cfg.get("serial", {}) or {}, a.allow_pitch_scale_comp)
        link = SerialLink(cfg["serial"]).open() if a.serial else None
        cs_serial_warn_t = [0.0]
        cs_pacer = None   # 提前占位绑定：避免下方创建 pacer 前 100Hz 线程闭包读到未赋值自由变量
        cs_abs_acc = AbsTargetAccumulator(yaw_lim=YAW_SOFT_LIMIT_DEG,
                                          pitch_lim=PITCH_SOFT_LIMIT_DEG,
                                          slew_yaw_rad_s=float(a.cs_yaw_slew_rad))   # abs 模式：主机累计绝对目标（pitch限速保持1.0，yaw独立限速）
        cs_last_abs_out = [None, None]      # 最近一次实际成功写入串口的绝对目标 (yaw°, pitch°)，供 trace 观测
        cs_track_des = [None]               # 非 None 时：yaw 期望预测绝对目标角(度)，由每帧 pose.valid 更新，丢检清空
        cs_target_flags = [0]
        _spin_stable_lead = _SpinStableLead(
            tau_s=float(getattr(a, 'spin_stable_tau_ms', 150.0)) / 1000.0,
            offset_deg=float(getattr(a, 'spin_stable_offset_deg', 1.5)))
        cs_track_rate = [0.0]               # 与 cs_track_des 同更新周期的平滑前馈角速度(deg/s)，供软着陆速度前馈
        cs_fire = [0]                       # 发弹位：视觉判定可打准=1，瞄准/未稳定=0
        _fg_since = [None]                  # 发弹位连续满足起始时刻
        _fg_latch = [False]                 # 推弹结束后冷却锁存：等 bit1 落下 1.6s 再解锁
        _fg_last_fb = [0.0]                 # 最近一次 bit1 边沿/在跳的时刻
        _fg_phase = [0]                     # 0=空闲 1=已置fire等bit1 2=bit1推弹进行中(必须保持fire=1)
        _fg_hist = []                       # FIRE_GATE_V3: (wall, c_err_yaw) 相位历史环
        _fg_on_t = [0.0]                    # FIRE_GATE_V3: fire 置 1 的时刻
        cs_guard_warn_t = [0.0]
        def _cs_send_safe(dy, dp, presync=None):
            """中心伺服唯一下行出口（100 Hz pacer 与非 pacer 路径共用；所有限幅/预同步在此收口）。

            电控 2026-12-26 规范（含 yaw 目标平滑治理）：
            - 持续丢目标/待机冻结态（pacer 冻结）：以编码器为预同步目标，但经 step_presync 出口硬限速收敛；
              收敛后目标=编码器，保证手拨 ZERO→BACK 首帧差≈0。
            - 主动跟踪态（含短时丢检保持、重捕确认帧）：统一经 step_track 出口限速（yaw 0.5 rad/s、pitch 1.0 rad/s）；
              恢复保护窗口（0.5s）内 |pitch_abs - 编码器 pitch| > 0.03 rad 强制改发编码器并告警。
            - 严禁因 status/fault（如 0x05/fault=5 常亮误报）触发重同步或重置累加器。
            """
            try:
                if link.angle_mode != "abs":
                    return link.send_delta(dy, dp, False, 0)
                now_tx = time.time()
                st_fb = link.state()
                fb_fresh = cs_abs_acc.fb_is_fresh(st_fb, now_tx)
                if presync is None:
                    presync = bool(cs_pacer.is_frozen) if cs_pacer is not None else True
                out_y = out_p = None
                if presync:
                    if fb_fresh:
                        out_y, out_p = cs_abs_acc.step_presync(now_tx, float(st_fb.yaw_deg),
                                                               float(st_fb.pitch_deg))
                    elif cs_abs_acc.last_out is not None and (now_tx - cs_abs_acc.last_out[2]) <= 0.15:
                        # 状态帧短暂抖动（0.05–0.15s）：重发最近一次同步过的编码器目标保活
                        out_y, out_p = cs_abs_acc.last_out[0], cs_abs_acc.last_out[1]
                    else:
                        # 反馈超 0.15s 未更新：停发盲目标，让 C 板 300ms 看门狗保护
                        if now_tx - cs_guard_warn_t[0] >= 1.0:
                            cs_guard_warn_t[0] = now_tx
                            log("WARN abs 预同步：0x81 反馈超过 0.05s 未更新（且超 0.15s 保活窗），暂停下发")
                        return False
                    ok = link.send(out_y, out_p, False, cs_target_flags[0], force=True)
                    if ok:
                        cs_abs_acc.commit(out_y, out_p, now_tx)
                        cs_last_abs_out[0], cs_last_abs_out[1] = out_y, out_p
                    return ok

                # 主动跟踪态：所有起步/重同步/恢复统一走 step_track（内部已含出口硬限速）
                _fy = float(st_fb.yaw_deg) if fb_fresh else None
                _fp = float(st_fb.pitch_deg) if fb_fresh else None
                if cs_track_des[0] is not None and a.center_pred_abs:
                    # yaw 直控预测绝对角 + 无过冲软着陆整形（内部仍走 step_to_abs 的 0.5 rad/s 硬限速与预同步）
                    tp_ = cs_abs_acc.step_to_abs_governed(cs_track_des[0], dp, now_tx, _fy, _fp,
                                                         gov_kp=float(a.cs_soft_landing_kp),
                                                         ff_rate_dps=float(cs_track_rate[0]))
                else:
                    tp_ = cs_abs_acc.step_track(dy, dp, now_tx, _fy, _fp)
                if tp_ is None:
                    # 重同步需新鲜反馈但当前反馈超 0.05s：不盲发新目标，用最近同步目标短时保活
                    if cs_abs_acc.last_out is not None and (now_tx - cs_abs_acc.last_out[2]) <= 0.15:
                        tp_ = (cs_abs_acc.last_out[0], cs_abs_acc.last_out[1])
                    else:
                        return False
                out_y, out_p, _forced = cs_abs_acc.apply_assert(tp_[0], tp_[1], now_tx, _fp)
                if _forced and (now_tx - cs_guard_warn_t[0] >= 0.5):
                    cs_guard_warn_t[0] = now_tx
                    log(f"WARN [ABS_ASSERT] 恢复窗口 pitch_abs 与编码器差 >0.03rad："
                        f"候选 {tp_[1]:.3f}° 被强制改发编码器 {out_p:.3f}°（累计 {cs_abs_acc.guard_forced} 次）")
                ok = link.send(out_y, out_p, bool(cs_fire[0]), cs_target_flags[0], force=True)
                if ok:
                    cs_abs_acc.commit(out_y, out_p, now_tx)
                    cs_last_abs_out[0], cs_last_abs_out[1] = out_y, out_p
                return ok
            except Exception as exc:
                # 串口 CH340 瞬断重连时 SerialLink 会抛 SerialLinkError 提示丢弃本帧；
                # 此处只跳过当前帧，下一帧用重连后的新状态帧重建基线，不退出主循环。
                _nw = time.time()
                if _nw - cs_serial_warn_t[0] >= 1.5:
                    cs_serial_warn_t[0] = _nw
                    log(f'WARN center-servo 串口瞬断/重连，丢弃本帧继续运行: {type(exc).__name__}: {exc}')
                return False
        # 2026-12-25：中心伺服增量交给 100 Hz 固定节拍下发线程（见 delta_pacer.py），
        # 实测主循环直发 + 30ms 门限只有 22–25 Hz 到 C 板。
        cs_pacer = (DeltaPacer(_cs_send_safe, hz=a.center_send_hz,
                               event_kick=bool(getattr(a, "center_event_kick", False)))
                    if (link is not None and a.center_servo and a.center_send_hz > 0) else None)
        if cs_pacer is not None:
            log("abs/delta 100 Hz 下发心跳已提前启动（覆盖相机打开与曝光标定，初始冻结=预同步跟随编码器）")
        use_kf = (a.filter == "kf")
        if not a.no_smooth:
            if use_kf:
                _yaw_lg = (float(a.center_pred_rate_gate)
                           if (a.center_pred_abs and a.center_servo) else a.rate_gate)
                smoother = KalmanSmoother(q_acc_dps2=a.kf_q, r_meas_deg=a.kf_r,
                                          max_jump_deg=a.max_jump,
                                          lead_rate_gate_dps=_yaw_lg,
                                          gate_chi2=a.kf_gate)
            else:
                smoother = YawSmoother(alpha=a.smooth_alpha, beta=a.smooth_beta,
                                       max_jump_deg=a.max_jump, max_step_deg=a.max_step,
                                       lead_s=a.lead_ms / 1000.0,
                                       lead_rate_gate_dps=a.rate_gate)
        else:
            smoother = None
        if not a.no_smooth and not a.no_smooth_pitch:
            if use_kf:
                pitch_sm = KalmanSmoother(q_acc_dps2=a.pitch_kf_q, r_meas_deg=a.pitch_kf_r,
                                          max_jump_deg=a.pitch_max_jump,
                                          lead_rate_gate_dps=a.pitch_rate_gate,
                                          gate_chi2=a.pitch_kf_gate)
            else:
                pitch_sm = YawSmoother(alpha=a.pitch_alpha, beta=a.pitch_beta,
                                       max_jump_deg=a.pitch_max_jump,
                                       max_step_deg=a.pitch_max_step,
                                       lead_s=a.pitch_lead_ms / 1000.0,
                                       lead_rate_gate_dps=a.rate_gate)
        else:
            pitch_sm = None
        locker = TargetLock(grace_s=a.lock_grace, min_hits=2) if not a.no_lock else None
        smooth_lead = _SmoothLockLead() if (a.center_pred_abs and not a.no_lock) else None
        ot = _OnlineTuner()
        sm_sticky = _StickyLeadLock() if (a.center_pred_abs and not a.no_lock) else None
        sm_car = _CarEKFPlanner() if (a.center_pred_abs and not a.no_lock) else None
        sm_cycle = _CycleOrbitLock() if (a.center_pred_abs and not a.no_lock) else None
        sm_cyclic = CyclicPathPlanner() if (a.center_pred_abs and not a.no_lock) else None
        sm_ms = ModelSpinPlanner() if (a.center_pred_abs and not a.no_lock) else None
        if sm_ms is not None:
            sm_ms.set_pnp(pnp)
        wb_sync = _WindowBOpponentSync(engine, a.sim_spin)
        try:
            if not os.path.exists(ot.path):
                _tmp_t = ot.path + ".tmp"
                with open(_tmp_t, "w") as _f_t:
                    json.dump(_OnlineTuner.DEFAULTS, _f_t, ensure_ascii=False, indent=2)
                os.replace(_tmp_t, ot.path)
        except Exception:
            pass
        cmd_tx = None
        cmd_hz = float(a.send_hz if a.send_hz > 0 else cfg["serial"].get("send_hz", 100.0))
        if link is not None and not a.center_servo:
            cmd_tx = CommandSender(link, send_hz=cmd_hz,
                                   link_delay_s=a.link_delay_ms / 1000.0,
                                   max_extrap_s=0.12, slew_dps=a.max_slew_dps,
                                   pitch_limits=PITCH_SOFT_LIMIT_DEG, log=log,
                                   frame_sync=(a.tx_trigger == "frame"),
                                   deadband_deg=a.tx_deadband,
                                   max_step_deg=a.tx_max_step,
                                   pitch_deadband_deg=a.tx_pitch_deadband,
                                   yaw_lowpass_tau_s=a.tx_yaw_tau_ms / 1000.0,
                                   pitch_lowpass_tau_s=a.tx_pitch_tau_ms / 1000.0)
        log("smoother", ("kf q=%.1f r=%.3f gate=%.1f" % (a.kf_q, a.kf_r, a.kf_gate)) +
            ((" pitch_kf q=%.1f r=%.3f gate=%.1f rate_gate=%.1f"
              % (a.pitch_kf_q, a.pitch_kf_r, a.pitch_kf_gate, a.pitch_rate_gate))
             if use_kf else "alpha-beta"),
            "cmd_tx_hz", cmd_hz, "slew_dps", a.max_slew_dps,
            "tx_max_step_deg", a.tx_max_step, "tx_pitch_tau_ms", a.tx_pitch_tau_ms,
            "tx_pitch_deadband", a.tx_pitch_deadband,
            "tx_double_send", bool(cfg["serial"].get("double_send", False)))
        cam.open()
        if a.exposure_calib and isinstance(cam, DahengCamera):
            from .exposure_calib import calibrate_exposure
            _exp_cal = calibrate_exposure(
                cam, cfg["camera"], target_mean=a.target_mean,
                exp_min=a.exposure_calib_min, exp_max=a.exposure_calib_max,
                tol=a.exposure_calib_tol, log=log)
            if trace is not None:
                trace.meta.setdefault("camera", {})["exposure_us"] = _exp_cal["exposure_us"]
                trace.meta["camera"]["exposure_mean"] = _exp_cal["mean"]
                trace.meta["camera"]["exposure_calib"] = _exp_cal
        try:
            actual_fps = cam.cam.CurrentAcquisitionFrameRate.get() if hasattr(cam, "cam") else None
        except Exception:
            actual_fps = None
        if trace is not None:
            trace.meta["camera"]["fps_actual"] = _num(actual_fps, 3)
        log("=== live_simfire (DRY-RUN: never real fire) ===")
        log("camera actual_fps", actual_fps, "requested_fps", cfg["camera"].get("fps", 0))
        log("source", a.source, "serial", bool(link), "fast", a.fast,
            "exposure", cfg["camera"].get("exposure_us"), "gain", cfg["camera"].get("gain"),
            "yaw_sign", cfg.get("pnp", {}).get("yaw_sign", 1.0))
        if hasattr(det, "version_info"):
            log("detector", det.version_info.get("backend"),
                "device", det.version_info.get("device"),
                "providers", det.version_info.get("providers"),
                "warmup_ms", getattr(det, "warmup_ms", None))
            if trace is not None:
                trace.meta["detector"] = {
                    "backend": det.version_info.get("backend"),
                    "device": det.version_info.get("device"),
                    "providers": det.version_info.get("providers"),
                    "imgsz": det.version_info.get("imgsz"),
                    "live_deblur": det.version_info.get("live_deblur"),
                }
        log("simfire:", f"plate={scfg.plate} D={scfg.distance_m}m az={scfg.azimuth_deg} "
                        f"spin={scfg.spin_dps}dps x{scfg.n_plates} R={scfg.armor_radius_m} "
                        f"v0={scfg.v0} gate={a.sim_gate} cooldown={scfg.cooldown_s}s")
        log("注意：yaw/pitch 自瞄需【左拨杆上档 s0=1，小陀螺】；本程序模拟发弹均为 sim，不发真弹")
        if cmd_tx is not None:
            cmd_tx.start()

        last_bbox = None
        last_center = None
        last_t = 0.0
        vel = (0.0, 0.0)
        miss = 0
        frames = 0
        hits = 0
        mean_acc = 0.0
        mean_n = 0
        prev_wall = None
        last_log = time.time()
        last_start = time.time()
        last_cmd = None
        cs_last_keepalive = 0.0
        cs_last_push_t = 0.0
        px_lead_hist = []  # (t_cap, center_u, center_v) 用于亮黄预测框速度拟合
        # 三态治理 + 分离预测（2026-12-25）；--no-governor / --no-pred-split 可单独 A/B
        gov = TrackingGovernor(coast_frames=a.coast_frames, coast_s=a.coast_s,
                               reacquire_frames=a.reacquire_frames, enabled=a.governor)
        # 2026-12-26：为 ~0.3s 弹丸 ToF 时域放开的分离预测参数（默认参数保持不动以兼容离线单测）：
        # 低频覆盖到 0.70 Hz、窗 1.25s 覆盖 ≥0.85 周期，提前量上限放宽到控制端再精限幅。
        live_mp_params = {
            "spin_freq_min_hz": 0.70, "spin_fit_window_s": 1.25, "spin_fit_min_cycles": 0.85,
            "spin_max_lead_deg": 14.0, "move_max_lead_deg": 20.0,
        }
        motion_pred = MotionPredictor(live_mp_params) if a.pred_split else None
        yaw_lead_pred = YawLeadPredictor({"out_tau_s": max(0.005, float(a.yaw_aim_tau_ms) / 1000.0),
                                           "mv_lead_cap_deg": float(a.yaw_mv_lead_cap)})
        cam_lag_ms_cfg = a.cam_exposure_lag_ms
        if cam_lag_ms_cfg is None:
            # 2026-12-26 05:1x 实测 trace 050016：编码器运动期假抖动主因是串口簇发收包 now 污染插值时间轴，
            # 已通过 SerialLink._history_mcu（MCU 硬件采样时刻映射时间轴）根治；固定小补偿默认 3ms 处于
            # 2–11ms 极平坦最优区内，固定值不向闭环注入跳变（在线自校准在振荡期会来回改 lag 助振，默认关闭）。
            cam_lag_ms_cfg = 3.0 if str(a.source).startswith("daheng") else 0.0
        cam_lag_s = max(0.0, float(cam_lag_ms_cfg)) / 1000.0
        cam_lag_auto = bool(getattr(a, "cam_lag_auto", False)) and str(a.source).startswith("daheng") and cam_lag_s > 0
        cam_lag_cal = (ExposureLagCalibrator(init_lag_ms=cam_lag_s * 1000.0, win_s=0.55)
                       if cam_lag_auto else None)
        _enc_snap_t = None
        _enc_snap_ht = np.array([], dtype=float)
        _enc_snap_hy = np.array([], dtype=float)
        log("exposure encoder-align lag comp", f"init={cam_lag_s*1000.0:.1f}ms auto_cal={cam_lag_auto}",
            f"(source={a.source}; --no-cam-lag-auto 关闭自校准, --cam-exposure-lag-ms 设固定初值)")
        ag_pred = (AntiGyroMoveOverlayPredictor(
            {"orbit_r_m": float(a.ag_orbit_r_m), "n_slots": max(1, int(a.ag_n_slots)),
             "mv_lead_cap_deg": float(a.ag_mv_lead_cap),
             "max_total_lead_deg": float(a.ag_max_total_lead_deg)},
            fx=float(intr.get("fx", 1301.3619)), cx=float(intr.get("cx", 328.7832)))
            if a.ag_overlay else None)
        servo_lead_pred = (ServoLeadPredictor({
            "win_v_s": float(a.servo_lead_win_s),
            "h_lead_ms": float(a.servo_lead_h_ms),
            "mv_cap_deg": float(a.servo_lead_mv_cap),
            "tau_b_ms": float(a.servo_lead_tau_b_ms),
            "spin_gain": float(a.servo_lead_spin_gain),
        }) if (ag_pred is not None and a.servo_lead) else None)
        _bcfg_live = cfg.get("ballistics", {}) or {}
        yaw_v0_live = float(a.yaw_v0 if a.yaw_v0 and a.yaw_v0 > 0 else _bcfg_live.get("v0", 12.0))
        yaw_k_drag_live = float(_bcfg_live.get("k_drag", 0.0043965))
        yaw_launch_s_live = (float(_bcfg_live.get("launch_delay_s", 0.0)) * float(a.yaw_tof_launch_scale))
        last_aim_des = None
        yaw_hold_des = None
        last_aim_t_wall = None
        last_aim_t_cap = None
        last_aim_rate_dps = 0.0
        log(f"yaw 预测提前量: v0={yaw_v0_live:g}m/s tof_scale={float(a.yaw_tof_scale):g} "
            f"(距离取逐帧实测 dist_f, 纯飞行ToF不含拨弹延迟x{float(a.yaw_tof_launch_scale):g}) "
            f"aim_tau={float(a.yaw_aim_tau_ms):g}ms")
        kf_q_base = float(a.kf_q)
        kf_q_pitch_base = float(a.pitch_kf_q)
        _frame_gov = gov.state
        _gain_y_scale = 1.0
        _gain_p_scale = 1.0
        cs_last_inc = (0.0, 0.0)
        cs_prev_err = [None, None]      # 上一拍误差（PID D 项用）
        cs_d_filt = [0.0, 0.0]          # D 项低通状态
        # 外环 PI（C 板内环只有 PD）：P_sp = P_fb + kp*e + I_term，下发增量 = P_sp - P_sp_last_sent。
        # sp 严格记录已成功写到串口的累计目标位置，断线丢帧不记账，绝不与 C 板累加器脱钩。
        cs_sp_y = [None]
        cs_sp_p = [None]
        cs_int_y = [0.0]
        cs_int_p = [0.0]
        cs_pi_t = [0.0]
        def _cs_pi_plan(err_y, err_p, y_now, p_now):
            now = time.time()
            dt_s = (now - cs_pi_t[0]) if cs_pi_t[0] > 0 else 0.03
            cs_pi_t[0] = now
            if dt_s < 0.01 or dt_s > 0.12:
                dt_s = 0.03
            if cs_sp_y[0] is None:
                cs_sp_y[0] = y_now
            if cs_sp_p[0] is None:
                cs_sp_p[0] = p_now
            m_step = max(0.05, float(a.center_max_step))
            i_max = max(0.1, float(a.center_i_max))
            if abs(err_y) <= a.center_deadband:
                dy = 0.0  # 积分保持（不清零），守住已建立的静差补偿量
            else:
                cs_int_y[0] = max(-i_max, min(i_max, cs_int_y[0] + a.center_ki * err_y * dt_s))
                p_sp_y = y_now + a.center_kp * err_y + cs_int_y[0]
                dy = max(-m_step, min(m_step, p_sp_y - cs_sp_y[0]))
            if abs(err_p) <= a.center_deadband:
                dp = 0.0
            else:
                cs_int_p[0] = max(-i_max, min(i_max, cs_int_p[0] + a.center_ki * err_p * dt_s))
                p_sp_p = p_now - a.center_kp * err_p - cs_int_p[0]
                dp = max(-m_step, min(m_step, cs_sp_p[0] - p_sp_p))
            return dy, dp
        def _cs_pi_commit(dy, dp):
            if cs_sp_y[0] is not None:
                cs_sp_y[0] += dy
            if cs_sp_p[0] is not None:
                cs_sp_p[0] -= dp
        last_pose_ok_wall = None
        last_valid_wall = None     # 最近一次有效 pose 完成时刻（保持窗口计时）
        reacquire_pending = False  # 保持窗口结束后重捕：软复位平滑器（限速滑移）
        dist_f = None              # 距离 EMA（抑制 bbox 宽度噪声经弹道补偿放大的 pitch 抖动）
        bbox_h_ema = None          # bbox 高度 EMA（pitch 测量质量门控用）
        pitch_hist = []            # 最近 3 帧 pitch_raw（质量差时取中值）
        pitch_hist_t = None
        align_warned = False
        sim_shot_rows = 0
        lock_prev_state = None     # 上一帧曝光时刻的云台角 (yaw,pitch)，用于航迹图像平移补偿
        yaw_rate_ema = 0.0         # 云台 yaw 实测角速度 EMA（deg/s，P3 阻尼用）
        prev_yaw_state = None
        prev_yaw_t = 0.0
        _fx = float(intr.get("fx", 0) or 0)
        lock_ppd = _fx * math.pi / 180.0 if _fx > 0 else 0.0   # 像素/度（fx 比例）

        while True:
            f = None
            for _ in range(5):
                f = cam.read()
                if f is not None:
                    break
            if f is None:
                continue
            img = f.image.copy()
            H, W = img.shape[:2]
            video_size = (W, H)
            now = time.time()
            t_cap_raw = float(getattr(f, "t_capture", 0.0) or f.stamp)  # 相机/SDK 标记的曝光中点（含 get_image 前管道延迟偏差）
            # 2026-12-26 trace 042640 实证：大恒 t_capture = get_image返回时刻 - 0.5*exp，比真实曝光中点晚约 65ms，
            # 导致 state_linear_at(t_cap) 查到的编码器超前真实曝光 65ms，静态靶 yaw_raw 混入 +65ms*云台角速度 正反馈假信号。
            # 统一把 t_cap 校正到真实曝光时刻：编码器插值、KF 测量时间戳、age 帧龄、预测器观测时钟全部对齐同一物理时刻。
            t_cap = t_cap_raw - cam_lag_s
            exp_s = float(getattr(f, "exposure_s", 0.0) or 0.0)
            ds = []
            mode = "full"

            # ROI 跟踪（与 live_follow 同构）
            if not a.no_roi and last_center is not None and (now - last_t) < 0.6:
                dt = max(1e-3, now - last_t)
                cx = last_center[0] + vel[0] * dt
                cy = last_center[1] + vel[1] * dt
                bw, bh = (last_bbox[2], last_bbox[3]) if last_bbox else (120, 60)
                margin = max(210, int(2.5 * max(bw, bh)))   # 2026-12-26：170→210，中心±margin 完整覆盖 115–160px 外的另一块板（含板宽半宽），切换不裁板
                x0 = max(0, int(cx - margin))
                y0 = max(0, int(cy - margin))
                x1 = min(W, int(cx + margin))
                y1 = min(H, int(cy + margin))
                if x1 - x0 >= 60 and y1 - y0 >= 40:
                    crop = img[y0:y1, x0:x1]
                    t_inf0 = time.perf_counter()
                    # 保留真实帧元数据（曝光时长/曝光中点/整幅原点），供 detector.live_deblur 门控使用
                    fc = Frame(crop, f.stamp, f.t_exp, f.t_recv, f.t_capture, f.exposure_s, (x0, y0))
                    ds = [_map_det(d, x0, y0) for d in det.detect(fc)]
                    mode = "roi"
            if not ds:
                ds = det.detect(f)
                mode = "full"
            infer_ms = float(getattr(det, "last_infer_ms", 0.0) or 0.0)
            if a.edge_margin > 0:
                keep = []
                for d in ds:
                    x, y, w, h = d.bbox
                    if x <= a.edge_margin or y <= a.edge_margin or \
                       x + w >= W - a.edge_margin or y + h >= H - a.edge_margin:
                        continue
                    keep.append(d)
                ds = keep

            visible = []
            locked_id = None
            switched_now = False
            switched_after_grace = False
            st_cap = (link.state_linear_at(t_cap) if hasattr(link, 'state_linear_at') else link.state_at(t_cap)) if link is not None else None
            g_delta = None
            if (st_cap is not None and getattr(st_cap, "yaw_deg", None) is not None
                    and getattr(st_cap, "pitch_deg", None) is not None):
                if lock_prev_state is not None:
                    g_delta = (_wrap180(st_cap.yaw_deg - lock_prev_state[0]),
                               st_cap.pitch_deg - lock_prev_state[1])
                lock_prev_state = (st_cap.yaw_deg, st_cap.pitch_deg)
                # P3：反馈角速度 EMA（按曝光时刻差分）
                if prev_yaw_state is not None:
                    dt_s = t_cap - prev_yaw_t
                    if 0.002 <= dt_s <= 0.08:
                        inst = _wrap180(st_cap.yaw_deg - prev_yaw_state) / dt_s
                        yaw_rate_ema = 0.7 * yaw_rate_ema + 0.3 * inst
                prev_yaw_state = st_cap.yaw_deg
                prev_yaw_t = t_cap
            if locker is not None:
                best, visible, locked_id = locker.update(ds, now, gimbal_delta=g_delta,
                                                         px_per_deg=lock_ppd)
                switched_now = bool(locker.switched)
                ot.poll()
                ot.apply_to(sm_sticky)
                ot.apply_to(sm_car)
                ot.apply_to(sm_cycle)
                ot.apply_to(sm_cyclic)
                ot.apply_to(sm_ms)
                if sm_cycle is not None:
                    sm_cycle.pnp = pnp
                    sm_cycle.pitch_cap = (float(st_cap.pitch_deg) if (st_cap is not None and getattr(st_cap, 'pitch_deg', None) is not None) else None)
                if sm_car is not None:
                    sm_car.pnp = pnp
                    sm_car.pitch_cap = (float(st_cap.pitch_deg) if (st_cap is not None and getattr(st_cap, 'pitch_deg', None) is not None) else None)
                    sm_car.asso_gate_m = float(ot.get('car_ekf_gate_m', 0.24))
                    sm_car.acc_max_dps2 = float(ot.get('car_acc_max_dps2', 260.0))
                    sm_car.force_sw_t = float(ot.get('car_sw_t', 0.0))
                    try:
                        sm_car.slew_rad_s = max(0.05, float(ot.get('slew_rad_s', 0.5) or 0.5))
                        if sm_sticky is not None:
                            sm_sticky.slew_rad_s = max(0.05, float(ot.get('slew_rad_s', 0.5) or 0.5))
                    except Exception:
                        pass
                if cam_lag_cal is None:
                    # 热调曝光-编码器对齐补偿：下一帧 t_cap = t_cap_raw - cam_lag_s 生效（绝对预测目标时刻不变）
                    cam_lag_s = max(0.0, min(0.12, float(ot.get('cam_lag_ms', 65.0) or 0.0) / 1000.0))
                if sm_sticky is not None:
                    _fdir = float(ot.get('left_dir_force', 0.0) or 0.0)
                    sm_sticky.dir_sign = (float(wb_sync.sign) if abs(_fdir) < 0.5
                                          else (1.0 if _fdir > 0 else -1.0))
                    sm_sticky.orb_cx = (float(wb_sync.cx) if wb_sync.cx is not None else None)
                    sm_sticky.orb_cy = (float(wb_sync.cy) if wb_sync.cy is not None else None)
                    sm_sticky.orb_d_c = float(getattr(wb_sync, "d_c", 3.2) or 3.2)
                    sm_sticky.orb_omega_dps = float(wb_sync.omega) if wb_sync.inited else 0.0
                try:
                    cs_abs_acc.slew_yaw_rad_s = max(0.05, float(ot.get('slew_rad_s', 0.5)))
                except Exception:
                    pass
                if float(ot.get('gov_kp', 0.0) or 0.0) > 0.0:
                    a.cs_soft_landing_kp = float(ot.get('gov_kp'))
                sm_mode = str(ot.get('mode', 'sticky'))
                active_sm = {'sticky': sm_sticky, 'car_ekf': sm_car, 'cycle': sm_cycle, 'cyclic': sm_cyclic,
                             'model_spin': sm_ms}.get(sm_mode, smooth_lead)
                if active_sm is not None and not a.no_smooth_lock and sm_mode != 'orig':
                    _gy_sel = (float(st_cap.yaw_deg) if (st_cap is not None and getattr(st_cap, 'yaw_deg', None) is not None)
                               else float(active_sm.cur_az if active_sm.cur_az is not None else 0.0))
                    _b_sel, switched_now = active_sm.select(t_cap, _gy_sel, ds, float(pnp.K[0][0]), float(pnp.K[0][2]))
                    best = _b_sel
                    if best is not None:
                        locked_id = getattr(best, "target_id", locked_id)
                        best.target_id = locked_id if locked_id is not None else -1
                switched_after_grace = bool(getattr(locker, "switched_after_grace", False))
                if switched_now:
                    _sw_tag = ("face_on_front" if getattr(locker, "switched_upgrade", False)
                               else ("after_grace" if switched_after_grace else "initial"))
                    _sw_w = round(best.bbox[2], 1) if best is not None else None
                    log("target lock switched ->", f"T{locked_id}", _sw_tag, f"w={_sw_w}px")
                elif getattr(locker, "reidentified", False):
                    log("target lock reidentified ->", f"T{locked_id}",
                        "(same plate, new track id)")
            else:
                best = max(ds, key=lambda d: d.conf) if ds else None
            pose = None
            st = None
            pnp_ms = 0.0
            if best is not None:
                # 云台角取图像曝光中点的编码器值（不是帧交付时刻），与前馈基准 t_cap 一致
                st = st_cap
                _tp0 = time.perf_counter()
                pose = pnp.solve(best, st.yaw_deg if st else 0.0,
                                 st.pitch_deg if st else 0.0, t_cap)
                pnp_ms = (time.perf_counter() - _tp0) * 1000.0
            _observed = bool(pose is not None and pose.valid)
            # 在线曝光-编码器对齐自校准（更新下一帧的 cam_lag_s，本帧 cam_lag_s 保持不变）：
            # 仅在 pose 有效、同一锁定 ID 连续样本充足且云台有运动激励时，用像素偏角与编码器插值序列去趋势残差最小化搜索真实 lag。
            if cam_lag_cal is not None and _observed and best is not None and link is not None and hasattr(link, "_history"):
                try:
                    if (now - float(getattr(cam_lag_cal, "_last_snap_wall", 0.0))) >= 0.03:
                        with link._lock:
                            _hl = list(link._history)
                        if len(_hl) >= 20:
                            _new_last_ts = _hl[-1][0]
                            if _enc_snap_t is None or _new_last_ts != _enc_snap_t:
                                _enc_snap_t = _new_last_ts
                                _enc_snap_ht = np.fromiter((kv[0] for kv in _hl), dtype=float, count=len(_hl))
                                _enc_snap_hy = np.degrees(np.unwrap(np.radians(np.fromiter(
                                    (float(kv[1].yaw_deg) for kv in _hl), dtype=float, count=len(_hl)))))
                        cam_lag_cal._last_snap_wall = now
                    if len(_enc_snap_ht) >= 20:
                        _u_c = float(best.bbox[0]) + 0.5 * float(best.bbox[2])
                        _phi_px = math.degrees(math.atan2(_u_c - float(pnp.K[0][2]), float(pnp.K[0][0])))
                        _lid_c = locked_id if locked_id is not None else getattr(best, "target_id", None)
                        _new_lag_ms = cam_lag_cal.update(now, t_cap_raw, _phi_px, _lid_c,
                                                         _enc_snap_ht, _enc_snap_hy, enabled=True)
                        # 保证 cam_lag_s > 0（初始大恒源自校准若收敛到 0 边界也允许，但 max 下限 0ms）
                        cam_lag_s = max(0.0, min(0.12, float(_new_lag_ms) / 1000.0))
                except Exception:
                    pass
            # 反小陀螺叠加预测器的底盘自转角速度与车心观测：使用全部可见检测框（切板/锁定板漏检也不断流）
            if ag_pred is not None:
                _g_y_obs = (float(st_cap.yaw_deg) if (st_cap is not None and getattr(st_cap, "yaw_deg", None) is not None)
                            else (float(st.yaw_deg) if (st is not None and getattr(st, "yaw_deg", None) is not None) else None))
                _d_cx_obs = [float(d.bbox[0] + d.bbox[2] / 2.0) for d in ds]
                if _d_cx_obs and _g_y_obs is not None:
                    _dh_obs = (float(pose.distance_m) if (_observed and pose is not None) else dist_f)
                    ag_pred.observe_dets(t_cap, _d_cx_obs, _g_y_obs, dist_hint=_dh_obs)
            _prev_gov = _frame_gov
            _frame_gov = gov.update(_observed, time.time())
            if _frame_gov != _prev_gov:
                log("track state", _prev_gov, "->", _frame_gov,
                    f"miss={gov.miss_frames} streak={gov.hit_streak}")
                if _frame_gov == LOST:
                    cs_last_inc = (0.0, 0.0)
                    if motion_pred is not None:
                        motion_pred.reset_spin()
                elif _frame_gov == TRACK and gov.just_reacquired:
                    if motion_pred is not None:
                        motion_pred.reset_spin()
            yaw_raw = yaw_cmd = None
            pitch_raw = pitch_cmd = None
            c_err_yaw = c_err_pitch = c_dyaw = c_dpitch = None
            pitch_drop_comp_now = 0.0
            pitch_aim_bias_now = 0.0
            lat = None
            age = None
            lead_y = lead_p = None
            pred = None
            holding = False
            yaw_aim = None
            tof_s = 0.0
            yaw_horizon_s = None
            ag_out_info = None
            servo_aim_des = None

            rank_map = {tid: rank for tid, _c, rank in (locker.last_ranks if locker else [])}
            _ov_new = float(ot.get('ov_style', 1.0)) > 0.5
            _mk_u = int(round(pnp.K[0][2])) if a.center_servo else (W // 2)
            _mk_v = int(round(pnp.K[1][2])) if a.center_servo else (H // 2)
            _lbl_pos = []
            if _ov_new:
                # 紫色框 + 紫色十字：当前帧识别到的装甲板及其中心（线宽 2）
                _PUR = (255, 0, 255)
                for d in ds:
                    dx, dy, dw, dh = [int(v) for v in d.bbox]
                    _alpha_rect(img, dx, dy, dx + dw, dy + dh, _PUR, 2, float(ot.get('ov_box_alpha', 0.55)))
                    _du = int(round(dx + dw * 0.5)); _dv = int(round(dy + dh * 0.5))
                    _alpha_cross(img, (_du, _dv), _PUR, int(round(10 * float(ot.get('ov_cross_scale', 1.0)))),
                                 2, float(ot.get('ov_cross_alpha', 0.5)))
            else:
                for d in ds:
                    dx, dy, dw, dh = [int(v) for v in d.bbox]
                    tid = getattr(d, "target_id", -1)
                    col = (0, 200, 255)
                    cv2.rectangle(img, (dx, dy), (dx + dw, dy + dh), col, 1, lineType=cv2.LINE_AA)
                    if tid >= 0 and tid != locked_id:
                        _ly = max(14, dy - 4)
                        while any(abs(dx - _px) < 34 and abs(_ly - _py) < 12 for _px, _py in _lbl_pos):
                            _ly -= 12
                        _ly = max(11, _ly)
                        _lbl_pos.append((dx, _ly))
                        cv2.putText(img, f"T{tid}", (dx, _ly), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, lineType=cv2.LINE_AA)
            lock_bbox = None
            if pose is not None and pose.valid:
                hits += 1
                x, y, w, h = [int(v) for v in best.bbox]
                lock_bbox = (x, y, w, h)
                if not _ov_new:
                    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 220, 60), 1, lineType=cv2.LINE_AA)
                    _lt = f"L T{getattr(best, 'target_id', -1)} {pose.distance_m:.2f}m"
                    _ly_l = min(H - 4, y + h + 13)
                    cv2.rectangle(img, (x, _ly_l - 11), (x + 86, _ly_l + 3), (20, 25, 25), -1)
                    cv2.putText(img, _lt, (x + 1, _ly_l), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 230, 60), 1, lineType=cv2.LINE_AA)
                    cv2.drawMarker(img, (_mk_u, _mk_v), (0, 200, 255), cv2.MARKER_CROSS, 24, 1)
                    if a.center_servo:
                        _cs_raw = getattr(best, "corners", None)
                        _cs_pts = np.asarray(_cs_raw, dtype=float).reshape(-1, 2) if _cs_raw is not None and len(_cs_raw) == 4 else None
                        _cu, _cv = (float(_cs_pts[:, 0].mean()), float(_cs_pts[:, 1].mean())) if _cs_pts is not None else (x + w / 2.0, y + h / 2.0)
                        cv2.circle(img, (int(_cu), int(_cv)), 5, (0, 255, 255), -1)
                        cv2.line(img, (int(_cu), int(_cv)), (_mk_u, _mk_v), (0, 255, 255), 2)
                # 亮黄 PRED 框移到下方算出 yaw_aim 后按预测绝对方位投影绘制
                yaw_raw = pose.yaw_deg
                pitch_raw = pose.pitch_deg
                # 整条链计时（基准=曝光中点 t_cap）：
                #   lat = 帧交付→检测/PnP 完成；age = 曝光中点→完成 = 曝光/2 + 读出/转换 + lat
                #   lead = max(下限, age + link_delay)；输出 = θ(t_cap) + rate·lead ≈ θ(指令生效时刻)
                t_done = time.time()
                lat = max(0.0, t_done - f.stamp)
                age = max(0.0, t_done - t_cap)
                link_s = max(0.0, a.link_delay_ms / 1000.0)
                lead_y = max(a.lead_ms / 1000.0, age + link_s)
                lead_p = max(a.pitch_lead_ms / 1000.0, age + link_s)
                # 三态前馈门控：COAST 外推/前馈 ×0.6；LOST 不给提前量（也不发新指令）
                if a.governor:
                    _ls = gov.lead_scale()
                    lead_y *= _ls
                    lead_p *= _ls
                # ---- pitch 测量质量门控：小/远/旋转靶 bbox 高度噪声大，放大本帧测量方差 ----
                pitch_r_scale = 1.0
                h_px = float(best.bbox[3])
                h_ok = True
                if bbox_h_ema is None:
                    bbox_h_ema = h_px
                else:
                    if not (0.65 * bbox_h_ema <= h_px <= 1.55 * bbox_h_ema):
                        h_ok = False
                    bbox_h_ema = 0.92 * bbox_h_ema + 0.08 * h_px
                if not h_ok:
                    pitch_r_scale *= 2.5
                if float(best.conf) < 0.60:
                    pitch_r_scale *= 2.0
                if dist_f is not None and abs(pose.distance_m - dist_f) > 0.25:
                    pitch_r_scale *= 2.0
                pitch_r_scale = min(9.0, pitch_r_scale)
                if pitch_hist_t is None or abs(t_done - pitch_hist_t) > 0.10:
                    pitch_hist.clear()
                pitch_hist.append(pitch_raw)
                if len(pitch_hist) > 3:
                    pitch_hist = pitch_hist[-3:]
                pitch_hist_t = t_done
                pitch_meas = pitch_raw
                if pitch_r_scale > 1.0 and len(pitch_hist) >= 3:
                    pitch_meas = sorted(pitch_hist)[len(pitch_hist) // 2]
                # 距离 EMA 平滑（bbox 宽度噪声 ±0.08m 经弹道表会放大成 ~0.6° pitch 抖动）
                if a.dist_alpha > 0.0:
                    dist_f = (pose.distance_m if dist_f is None
                              else (1.0 - a.dist_alpha) * dist_f + a.dist_alpha * pose.distance_m)
                else:
                    dist_f = pose.distance_m
                # 2026-12-26：yaw 预测总时域 = 图像/链路延迟（不被 gov lead_scale 归零抖断）+ 弹丸纯飞行时间 ToF
                # ToF 按每帧实测平滑距离 dist_f 计算（不写死 3.5m），v0 取 --yaw-v0 或 config.ballistics.v0(15m/s)。
                h_lat = max(float(a.lead_ms) / 1000.0, age + link_s)
                _tof_raw = bullet_tof_s(dist_f, yaw_v0_live, yaw_k_drag_live)
                _tof_raw = min(float(a.yaw_tof_max_s), max(0.0, _tof_raw + yaw_launch_s_live))
                tof_s = max(0.0, float(a.yaw_tof_scale)) * _tof_raw
                tof_eff_s = tof_s + float(a.center_pred_extra_lead_ms) / 1000.0
                yaw_horizon_s = h_lat + tof_eff_s
                if motion_pred is not None:
                    if switched_now:
                        motion_pred.reset_spin()
                        yaw_lead_pred.reset_segment()
                    _hy = yaw_horizon_s
                    _hp = (lead_p if lead_p is not None and lead_p > 0.0
                           else a.pitch_lead_ms / 1000.0)
                    pred = motion_pred.update(yaw_raw, pitch_meas, dist_f, t_cap, _hy, _hp)
                if use_kf:
                    # CV 卡尔曼：测量时刻=t_cap（曝光中点）；输出外推到 t_cap+lead
                    # 2026-12-24 P1：任何切板/重捕（含 grace 到期后的重捕）都 soft_reset，
                    # 清零旧角速度与外推门控，避免旧速度把新目标指令推过头（4-14° 起跳）。
                    soft_reset_now = reacquire_pending or switched_now or gov.just_reacquired
                    if smoother is not None:
                        smoother.q = max(1.0, kf_q_base * gov.q_scale())
                    if pitch_sm is not None:
                        pitch_sm.q = max(1.0, kf_q_pitch_base * gov.q_scale())
                    if soft_reset_now:
                        if smoother:
                            smoother.soft_reset(yaw_raw, t_cap)
                        if pitch_sm:
                            pitch_sm.soft_reset(pitch_raw, t_cap)
                    reacquire_pending = False
                    if smoother:
                        smoother.update(yaw_raw, t_cap)
                        yaw_cmd = smoother.predict(t_cap + lead_y)
                        if yaw_cmd is None:
                            yaw_cmd = smoother.yaw
                    else:
                        yaw_cmd = yaw_raw
                    if pitch_sm:
                        pitch_sm.update(pitch_meas, t_cap, r_scale=pitch_r_scale)
                        pitch_cmd = pitch_sm.predict(t_cap + lead_p)
                        if pitch_cmd is None:
                            pitch_cmd = pitch_sm.yaw
                    else:
                        pitch_cmd = pitch_raw
                    yaw_rate_tx = smoother.rate_for_extrap() if smoother else 0.0
                    pitch_rate_tx = pitch_sm.rate_for_extrap() if pitch_sm else 0.0
                else:
                    if reacquire_pending or switched_now:
                        if smoother:
                            smoother.soft_reset(yaw_raw, t_done)
                        if pitch_sm:
                            pitch_sm.soft_reset(pitch_raw, t_done)
                    reacquire_pending = False
                    yaw_cmd = smoother.update(yaw_raw, t_done, lead_y) if smoother else yaw_raw
                    pitch_cmd = pitch_sm.update(pitch_raw, t_done, lead_p) if pitch_sm else pitch_raw
                    yaw_rate_tx = (smoother.rate if smoother is not None
                                   and abs(smoother.rate) >= a.rate_gate else 0.0)
                    pitch_rate_tx = (pitch_sm.rate if pitch_sm is not None
                                     and abs(pitch_sm.rate) >= a.rate_gate else 0.0)
                # yaw 弹着时刻预测绝对方位（编码器同坐标系）：
                # 默认走 AntiGyroMoveOverlayPredictor（移动趋势谐波 + 小陀螺轨道相位按 |Ω| 软权重叠加），
                # 严格满足 aim = base + move_lead + gyro_lead，且 pose 与短时丢检 hold 锚在同一平滑模型输出上，
                # 消除旧实现 yaw_aim(KF lead) 与 yaw_hold_des(旧 raw) 每 20ms 来回切换造成的 ±0.03 rad 锯齿。
                _yaw_post = (float(smoother.yaw) if (smoother is not None and getattr(smoother, "yaw", None) is not None)
                             else (float(yaw_raw) if yaw_raw is not None else None))
                if _yaw_post is not None and yaw_raw is not None:
                    # 所有可见航迹的世界方位（与锁定目标 yaw_raw 同一曝光时刻参考，零基准偏差）：
                    # 候选板在被切到之前每帧已输入旋转模型拟合相位，切板当帧即可直接给出它的预测位置。
                    # 2026-12-26 8:5x：提前到 ag_pred 之前算好，ag overlay 与 ServoLead 共用同一组观测（同源多槽谐波）。
                    _sl_items = []
                    try:
                        _fx_sl = float(pnp.K[0][0]); _cx_sl = float(pnp.K[0][2])
                        _u_b_sl = float(best.bbox[0]) + 0.5 * float(best.bbox[2])
                        _phi_b_sl = math.degrees(math.atan2(_u_b_sl - _cx_sl, _fx_sl))
                        for _t_sl in (visible or []):
                            _u_t = float(_t_sl.det.bbox[0]) + 0.5 * float(_t_sl.det.bbox[2])
                            _cn_sl = getattr(_t_sl.det, "corners", None)
                            _cn_sl = (tuple((float(q[0]), float(q[1])) for q in np.asarray(_cn_sl)[:4])
                                      if _cn_sl is not None and len(_cn_sl) >= 4 else None)
                            _sl_items.append((int(_t_sl.tid),
                                              float(yaw_raw) + _phi_b_sl - math.degrees(math.atan2(_u_t - _cx_sl, _fx_sl)),
                                              float(_t_sl.det.bbox[2]), float(_t_sl.det.bbox[3]), _cn_sl))
                    except Exception:
                        _sl_items = []
                    _h_rot_sl = (float(a.ag_orbit_comp_ms) + float(getattr(a, 'ag_motor_lag_comp_ms', 55.0))) / 1000.0 + float(tof_eff_s) + float(cam_lag_s)
                    if ag_pred is not None:
                        ag_pred.update_locked(t_cap, yaw_raw, switched=switched_now,
                                              slot_items=(_sl_items if _sl_items else None),
                                              cur_key=(int(locked_id) if locked_id is not None else None))
                        _ag_hm = float(a.ag_horizon_comp_ms) / 1000.0 + tof_eff_s
                        _ag_ho = float(a.ag_orbit_comp_ms) / 1000.0 + tof_eff_s
                        # t_cap 已校正提前了 cam_lag_s；h 同步加上 cam_lag_s 使预测的绝对目标时刻 (t_cap + h) 保持不变，
                        # 不破坏仿真验证过的移动/小陀螺预测时域平衡点。
                        ag_out_info = ag_pred.result_at(t_cap, _ag_hm + cam_lag_s, h_orb=_ag_ho + cam_lag_s)
                        yaw_aim = float(ag_out_info['aim'])
                    else:
                        yaw_aim = float(yaw_cmd) if yaw_cmd is not None else float(yaw_raw)
                    # 伺服下发参考：ServoLeadPredictor（局部纯线性速度方向 + 滞后补偿基座 + 有界移动/旋转叠加）。
                    # 切板当帧立即锚定新板；预测器内核 yaw_aim/ag_out_info 保留供仿真命中/诊断对照，cs_track_des 与 PRED 框同源。
                    _med_az_list = []
                    if _sl_items:
                        _ub_med = next((float(it[1]) for it in _sl_items if locked_id is not None and int(it[0]) == int(locked_id)), float(_sl_items[0][1]))
                        _pb_med = math.degrees(math.atan2(_ub_med - float(pnp.K[0][2]), float(pnp.K[0][0])))
                        _med_az_list = [float(yaw_raw) + _pb_med - math.degrees(math.atan2(float(it[1]) - float(pnp.K[0][2]), float(pnp.K[0][0])))
                                        for it in _sl_items if float(it[2]) > 15.0]
                    if servo_lead_pred is not None:
                        _wg_now = float(ag_out_info.get('w_gyro', 0.0) or 0.0) if ag_out_info is not None else 0.0
                        _spin_lead_in = (float(ag_out_info.get('gyro_lead', 0.0) or 0.0)
                                         if (ag_out_info is not None and _wg_now > 0.3) else 0.0)
                        _sl_out = servo_lead_pred.update(t_cap, float(yaw_raw), switched=switched_now,
                                                         spin_lead_in=_spin_lead_in,
                                                         slot_items=(_sl_items if _sl_items else None),
                                                         cur_key=(int(locked_id) if locked_id is not None else None),
                                                         h_rot_s=_h_rot_sl)
                        servo_aim_des = float(_sl_out['aim'])
                        _mode_l = str(ot.get('mode', 'sticky'))
                        _src_l = {'sticky': sm_sticky, 'car_ekf': sm_car, 'cycle': sm_cycle, 'cyclic': sm_cyclic,
                                  'model_spin': sm_ms}.get(_mode_l, smooth_lead)
                        if _src_l is not None and not a.no_smooth_lock and _mode_l != 'orig':
                            _tg_h = float(yaw_horizon_s) if yaw_horizon_s is not None else (float(tof_eff_s) + 0.06)
                            _hs_l = float(ot.get('lead_h_scale', 1.0)) if _mode_l in ('sticky', 'car_ekf') else 1.0
                            if _src_l in (sm_car, sm_cycle, sm_ms):
                                _src_l.wall_now = time.time()
                                _src_l.tof_now_s = float(locals().get('tof_s') or tof_eff_s)
                            servo_aim_des, _sm_ff = _src_l.lead(t_cap, float(yaw_raw), switched_now,
                                                               t_target=float(t_cap) + _tg_h * _hs_l)
                            if servo_aim_des is not None:
                                _sl_out['ff_rate_dps'] = _sm_ff
                    else:
                        servo_aim_des = float(yaw_aim)
                    yaw_hold_des = float(servo_aim_des)
                    if last_aim_des is not None and last_aim_t_cap is not None:
                        _dt_cap = t_cap - last_aim_t_cap
                        if 0.002 < _dt_cap < 0.15:
                            _r_inst = max(-60.0, min(60.0, _wrap180(servo_aim_des - last_aim_des) / _dt_cap))
                            last_aim_rate_dps = 0.75 * last_aim_rate_dps + 0.25 * _r_inst
                    last_aim_des = float(servo_aim_des)
                    last_aim_t_cap = t_cap
                    last_aim_t_wall = t_done
                    cs_track_rate[0] = (float(_sl_out.get('ff_rate_dps', 0.0)) if servo_lead_pred is not None else float(last_aim_rate_dps))
                # 亮黄 PRED 角标 = 实际控制目标按曝光时刻编码器角投影（与下发 cs_track_des 一致）
                _aim_for_box = servo_aim_des if servo_aim_des is not None else (yaw_aim if yaw_aim is not None else yaw_cmd)
                if _ov_new:
                    _GRN = (0, 255, 0)
                    _gy_proj = (float(st_cap.yaw_deg) if (st_cap is not None and getattr(st_cap, "yaw_deg", None) is not None)
                                else (float(st.yaw_deg) if st is not None and getattr(st, "yaw_deg", None) is not None else None))
                    _is_ms_ov = (str(ot.get('mode', 'sticky')) == 'model_spin' and sm_ms is not None
                                 and getattr(sm_ms, 'ekf', None) is not None)
                    if _is_ms_ov and _gy_proj is not None:
                        # 画全部 4 个模型槽位在预测时刻的绿色预测框 + 绿色中心十字（含未被瞄准的板）
                        _tw_ov = time.time()
                        _tq_ov = _tw_ov + float(sm_ms.l_comp_s) + float(sm_ms.tof_now_s or 0.242)
                        _Kp = pnp.K
                        _fxp, _cxp = float(_Kp[0][0]), float(_Kp[0][2])
                        _ds_az_list = []
                        for _d0 in ds:
                            _du00 = float(_d0.bbox[0]) + 0.5 * float(_d0.bbox[2])
                            _ds_az_list.append(_gy_proj + math.degrees(math.atan2(_cxp - _du00, _fxp)))
                        for _si in range(4):
                            try:
                                _az_i = sm_ms._slot_az(_si, _tq_ov)
                                _az_now_i = sm_ms._slot_az(_si, _tw_ov)
                            except Exception:
                                continue
                            if _az_i is None or _az_now_i is None:
                                continue
                            if _ds_az_list and min(abs(_wrap180(float(_az_i) - _azd)) for _azd in _ds_az_list) > 6.0:
                                continue
                            _pu_i = _cxp - _fxp * math.tan(math.radians(_wrap180(float(_az_i) - _gy_proj)))
                            if _pu_i < -80.0 or _pu_i > W + 80.0:
                                continue
                            _bw, _bh, _bv = float(w), float(h), (y + h / 2.0)
                            # 借用离该槽位当前方位最近的真实框的宽高与纵向位置（匹配不上则沿用选中框尺寸）
                            if ds:
                                _bd = None; _bda = 999.0
                                for _d in ds:
                                    _du0 = float(_d.bbox[0]) + 0.5 * float(_d.bbox[2])
                                    _az_d = _gy_proj + math.degrees(math.atan2(_cxp - _du0, _fxp))
                                    _da = abs(_wrap180(_az_d - _az_now_i))
                                    if _da < _bda:
                                        _bda = _da; _bd = _d
                                if _bd is not None and _bda < 5.0:
                                    _bx0d, _by0d, _bwd, _bhd = [float(v_) for v_ in _bd.bbox]
                                    _bw, _bh, _bv = _bwd, _bhd, (_by0d + 0.5 * _bhd)
                            _gx0 = int(round(_pu_i - _bw * 0.5)); _gy0 = int(round(_bv - _bh * 0.5))
                            _gx1 = int(round(_pu_i + _bw * 0.5)); _gy1 = int(round(_bv + _bh * 0.5))
                            _alpha_rect(img, _gx0, _gy0, _gx1, _gy1, _GRN, 2, float(ot.get('ov_box_alpha', 0.55)))
                            _alpha_cross(img, (_pu_i, _bv), _GRN, int(round(12 * float(ot.get('ov_cross_scale', 1.0)))),
                                         2, float(ot.get('ov_cross_alpha', 0.5)))
                    elif _aim_for_box is not None and _gy_proj is not None:
                        _Kp = pnp.K
                        _fxp, _cxp = float(_Kp[0][0]), float(_Kp[0][2])
                        _pu = _cxp - _fxp * math.tan(math.radians(_wrap180(float(_aim_for_box) - _gy_proj)))
                        _pv = y + h / 2.0
                        _gx0 = int(round(_pu - w / 2.0)); _gy0 = int(round(_pv - h / 2.0))
                        _gx1 = int(round(_pu + w / 2.0)); _gy1 = int(round(_pv + h / 2.0))
                        _alpha_rect(img, _gx0, _gy0, _gx1, _gy1, _GRN, 2, float(ot.get('ov_box_alpha', 0.55)))
                        _alpha_cross(img, (_pu, _pv), _GRN, int(round(12 * float(ot.get('ov_cross_scale', 1.0)))),
                                     2, float(ot.get('ov_cross_alpha', 0.5)))
                elif a.pred_box and _aim_for_box is not None:
                    _gy_proj = (float(st_cap.yaw_deg) if (st_cap is not None and getattr(st_cap, "yaw_deg", None) is not None)
                                else (float(st.yaw_deg) if st is not None and getattr(st, "yaw_deg", None) is not None else None))
                    if _gy_proj is not None:
                        _Kp = pnp.K
                        _fxp, _cxp = float(_Kp[0][0]), float(_Kp[0][2])
                        _pu0, _pv0 = x + w / 2.0, y + h / 2.0
                        _pu = _cxp - _fxp * math.tan(math.radians(_wrap180(float(_aim_for_box) - _gy_proj)))
                        _pu_c = max(0.0, min(float(W), _pu))
                        _pv_c = max(0.0, min(float(H), _pv0))
                        _bx0 = int(max(3, min(W - 4, round(_pu_c - w / 2.0))) - 3)
                        _bx1 = int(max(4, min(W - 1, round(_pu_c + w / 2.0))) + 3)
                        _by0 = int(max(3, min(H - 4, round(_pv0 - h / 2.0))) - 3)
                        _by1 = int(max(4, min(H - 1, round(_pv0 + h / 2.0))) + 3)
                        _bx0, _bx1 = min(_bx0, W - 8), max(_bx0 + 4, _bx1)
                        _by0, _by1 = min(_by0, H - 8), max(_by0 + 4, _by1)
                        _L = int(max(5.0, min(11.0, min(w, h) * 0.30)))
                        _pb_col = (0, 255, 255)
                        for _cxp_, _cyp_, _sx_, _sy_ in (
                                (_bx0, _by0, 1, 1), (_bx1, _by0, -1, 1), (_bx0, _by1, 1, -1), (_bx1, _by1, -1, -1)):
                            cv2.line(img, (_cxp_, _cyp_), (_cxp_ + _sx_ * _L, _cyp_), _pb_col, 1, lineType=cv2.LINE_AA)
                            cv2.line(img, (_cxp_, _cyp_), (_cxp_, _cyp_ + _sy_ * _L), _pb_col, 1, lineType=cv2.LINE_AA)
                        cv2.putText(img, "PRED", (_bx0 + 1, max(12, _by0 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, _pb_col, 1, lineType=cv2.LINE_AA)
                        if math.hypot(_pu_c - _pu0, _pv_c - _pv0) >= 4.0:
                            cv2.arrowedLine(img, (int(round(_pu0)), int(round(_pv0))), (int(round(_pu_c)), int(round(_pv_c))),
                                            _pb_col, 1, tipLength=0.25)
                pitch_bias_tx = 0.0
                pitch_post_tx = pitch_cmd
                if pitch_cmd is not None:
                    pitch_cmd = max(PITCH_SOFT_LIMIT_DEG[0], min(PITCH_SOFT_LIMIT_DEG[1], pitch_cmd))   # 放宽兜底（原 ±14/23 是 deg1000 误设）
                    pitch_post_tx = pitch_cmd
                    if a.sim_pitch_comp == "table":
                        # 视线角 → 出膛俯仰（含弹道下坠补偿）；注意 sim 几何用 aim 系（仰角 0=水平），
                        # 实机编码器 pitch 先换算成仰角再求解，返回的出膛仰角再换回编码器坐标。
                        try:
                            _elev_in = float(a.sim_pitch_level_deg) - float(pitch_cmd)
                            pf_elev = fire_pitch_with_comp(yaw_cmd, _elev_in, dist_f,
                                                           engine.pivot, scfg.cam_offset_m, fire_ball,
                                                           bias_pitch_deg=a.sim_pitch_bias)
                            pf = float(a.sim_pitch_level_deg) - float(pf_elev)
                            pf = max(PITCH_SOFT_LIMIT_DEG[0], min(PITCH_SOFT_LIMIT_DEG[1], pf))
                            pitch_bias_tx = pf - pitch_cmd
                            pitch_cmd = pf
                        except Exception:
                            pass
                if link is not None and a.center_servo:
                    # 屏幕中心位置式阻尼伺服：直接计算期望的电机目标位置 = 当前反馈位置 + kp*误差，
                    # 下发增量 = 期望目标位置 - 上一帧已发给 C 板的目标位置。
                    # 与纯积分式（每次在上次目标上加 kp*误差）不同，目标位置被锚定在电机实际位置附近，
                    # 误差接近 0 时指令超前量自动趋 0，不会因电机滞后不断累积目标而超调来回晃。
                    # 坐标关系（055303/055356 实测验证）：
                    #   正串口 yaw 增量 -> state_yaw 增大 -> err_yaw(偏左正) 减小（同向映射：des_y = y_now + kp*err_y）
                    #   正串口 pitch 增量 -> state_pitch 减小 -> err_pitch(偏上正) 减小（des_p = p_now - kp*err_p；
                    #   因串口正增量使 cs_cmd_p_state 减小，故串口增量 c_dpitch = cs_cmd_p_state - des_p）
                    K = pnp.K
                    fx_k, fy_k = float(K[0][0]), float(K[1][1])
                    cx_k, cy_k = float(K[0][2]), float(K[1][2])
                    cs_raw = getattr(best, "corners", None)
                    cs_pts = np.asarray(cs_raw, dtype=float).reshape(-1, 2) if cs_raw is not None and len(cs_raw) == 4 else None
                    uc, vc = (float(cs_pts[:, 0].mean()), float(cs_pts[:, 1].mean())) if cs_pts is not None else (float(x + w / 2.0), float(y + h / 2.0))
                    c_err_yaw = math.degrees(math.atan2(cx_k - uc, fx_k))     # >0: 偏左
                    c_err_pitch = math.degrees(math.atan2(cy_k - vc, fy_k))   # >0: 偏上

                    # 足额比例增量：偏差没进死区就持续按 kp*偏差 发，不因为内部目标记账追平就只发零头。
                    # 方向（实测负反馈）：偏左 err_y>0 -> 正 yaw 增量左转；偏上 err_p>0 -> 正 pitch 增量抬头。
                    st_fb = link.state() or st
                    y_now = float(st_fb.yaw_deg if getattr(st_fb, "yaw_deg", None) is not None else (st.yaw_deg if st else 0.0))
                    p_now = float(st_fb.pitch_deg if getattr(st_fb, "pitch_deg", None) is not None else (st.pitch_deg if st else 0.0))
                    now_push = time.time()
                    # 2026-12-26 yaw 抖动治理：走到这里说明本帧 pose.valid（有真实观测）。
                    # 不再因 gov 处于 LOST 重捕确认期就冻结去追编码器（旧逻辑盲冻3帧攒大误差→突冲→丢检→再冻，
                    # 是 3–7次/s 换向与 >0.02rad 跳变的根源）。统一用 P 平滑增量提交给 pacer，
                    # 出口由 AbsTargetAccumulator 0.5 rad/s 硬限速保护。
                    # 2026-12-25：去掉 `>= 0.03` 门限——每帧新观测都重算增量交给 100 Hz 下发线程
                    # （旧门限 × 65fps 相机帧量化成 22–25 Hz 到 C 板）；P/步长按实际帧间隔 dt/30ms
                    # 归一化保持等效速率，D 项改为“超前时间”系数（默认 0.12）。
                    _dt_tick = min(0.06, max(0.005, now_push - cs_last_push_t))
                    _dt_k = min(2.0, max(0.2, _dt_tick / 0.030))
                    kp_inc = float(a.center_kp)
                    kp_y = float(a.center_yaw_kp)
                    m_inc = max(0.05, float(a.center_max_step)) * _dt_k
                    if a.gain_adaptive:
                        _gy_k, _gy_s = gain_scales(
                            c_err_yaw, a.gain_mid_err, a.gain_far_err,
                            a.gain_mid_kp_scale, a.gain_mid_step_scale,
                            a.gain_far_kp_scale, a.gain_far_step_scale)
                        _gp_k, _gp_s = gain_scales(
                            c_err_pitch, a.gain_mid_err, a.gain_far_err,
                            a.gain_mid_kp_scale, a.gain_mid_step_scale,
                            a.gain_far_kp_scale, a.gain_far_step_scale)
                    else:
                        _gy_k = _gy_s = _gp_k = _gp_s = 1.0
                    _gain_y_scale = _gy_k
                    _gain_p_scale = _gp_k
                    my_inc = m_inc * _gy_s
                    mp_inc = m_inc * _gp_s
                    # pitch 下坠预留：仅给 P 环/死区加设定点偏置（参考零点抬高 drop_comp 度），
                    # 原 pitch P+D 增益、D 项微分序列、步长限幅、1.0 rad/s 出口限速与 apply_assert 全部不动。
                    # 平衡时 e_p_ref=0 -> c_err_pitch ≈ -drop_comp < 0 -> vc > cy_k（板心位于光心下方）→ 准星高于板心 drop_comp 度。
                    pitch_drop_comp_now = pitch_drop_comp_deg(a.pitch_drop_frac, bbox_h_ema, fy_k, a.pitch_drop_max_deg)
                    # 弹着纵向偏置（热调）：负值=压低准星。实测弹着普遍高于板心约 1.1°，用于抵消
                    # 枪口-相机固定仰角偏差；后续可由逐发弹着反馈慢积分自收敛。
                    pitch_aim_bias_now = float(ot.get('pitch_aim_bias_deg', 0.0) or 0.0)
                    e_p_ref = c_err_pitch + pitch_drop_comp_now + pitch_aim_bias_now
                    # PID：P（kp·e）+ D（kd·低通 Δe）+ 速度前馈；重捕首段(_frame_gov==LOST)只用 P
                    _reacq_hold = bool(a.governor and _frame_gov == LOST)
                    _pitch_jump = (cs_prev_err[1] is not None and abs(c_err_pitch - cs_prev_err[1]) > 2.0)
                    if _pitch_jump:
                        # 非物理像素瞬移（>2°/帧）：当帧 pitch D 项置 0 并清滤波，避免阶跃踢脚后上下点头振荡
                        cs_d_filt[1] = 0.0
                    if a.center_kd > 0.0 and not _reacq_hold and cs_prev_err[0] is not None:
                        d_y, cs_d_filt[0] = damping_term(c_err_yaw, cs_prev_err[0], a.center_kd,
                                                         cs_d_filt[0], limit=0.5)
                        if _pitch_jump or cs_prev_err[1] is None:
                            d_p = 0.0; cs_d_filt[1] = 0.0
                        else:
                            d_p, cs_d_filt[1] = damping_term(c_err_pitch, cs_prev_err[1], a.center_kd,
                                                             cs_d_filt[1], limit=0.4)
                    else:
                        d_y = d_p = 0.0
                        cs_d_filt[0] = cs_d_filt[1] = 0.0
                    cs_prev_err[0], cs_prev_err[1] = c_err_yaw, c_err_pitch
                    c_dyaw = 0.0 if abs(c_err_yaw) <= a.center_deadband else max(-my_inc, min(my_inc, kp_y * _gy_k * _dt_k * c_err_yaw + d_y))
                    # 2026-12-28: pitch 独立死区（热调 pitch_deadband_deg），抑制平衡点附近的低频往复修正；
                    # 只作用于俯仰增量，不改 yaw 死区与 P/D 公式。
                    try:
                        _pitch_db = float(ot.get('pitch_deadband_deg', a.center_deadband) or a.center_deadband)
                    except Exception:
                        _pitch_db = a.center_deadband
                    c_dpitch = 0.0 if abs(e_p_ref) <= _pitch_db else max(-mp_inc, min(mp_inc, kp_inc * _gp_k * _dt_k * e_p_ref + d_p))
                    if pred is not None and a.pred_ff_scale > 0.0 and _frame_gov == TRACK:
                        ff_y = pred.rate_yaw_total * _dt_tick * a.pred_ff_scale
                        # pitch 仅用原像素 P+D（红线不动 P/D 公式与增益）；模型 pitch 速度前馈默认关闭（pitch_ff_scale=0 热调），
                        # 其输入 pitch_meas 含中值窗滞后且姿态解算混入编码器角，实测在 2.6Hz 向俯仰环泵能导致 ±4° 点头振荡
                        ff_p = pred.rate_pitch_total * _dt_tick * float(ot.get('pitch_ff_scale', 0.0) or 0.0)
                        ff_y = max(-1.2, min(1.2, ff_y))
                        ff_p = max(-0.8, min(0.8, ff_p))
                        c_dyaw = max(-my_inc, min(my_inc, c_dyaw + ff_y))
                        c_dpitch = max(-mp_inc, min(mp_inc, c_dpitch + ff_p))
                    if a.center_pred_abs and link.angle_mode == "abs" and servo_aim_des is not None:
                        # yaw 绝对目标 = 平滑伺服参考（切板已立即复位；含平滑后移动/旋转叠加提前量）
                        # 2026-12-28: yaw_track_bias_deg 热调弹着横向偏置（正值=炮口左移，补偿实测弹着偏右 ~1.7°）
                        try:
                            _ybt = float(ot.get('yaw_track_bias_deg', 0.0) or 0.0) 
                        except Exception:
                            _ybt = 0.0
                        cs_track_des[0] = _wrap180(float(servo_aim_des) + _ybt)
                        # 车横向包络硬兜底：预测目标绝不出车左右边界（span_lim_en 热键可开关）
                        if float(ot.get('span_lim_en', 1.0)) > 0.5 and str(ot.get('mode', 'sticky')) == 'car_ekf':
                            _elo = getattr(sm_car, 'env_lo', None); _ehi = getattr(sm_car, 'env_hi', None)
                            if _elo is not None and _ehi is not None and 0.5 < (_ehi - _elo) < 40.0:
                                _c0 = float(cs_track_des[0])
                                _lo_c = _c0 + _wrap180(_elo - _c0); _hi_c = _c0 + _wrap180(_ehi - _c0)
                                _lo_c, _hi_c = min(_lo_c, _hi_c), max(_lo_c, _hi_c)
                                cs_track_des[0] = _wrap180(min(_hi_c, max(_lo_c, _c0)))
                    else:
                        cs_track_des[0] = None
                    # 发弹位：视觉判定“能打准”=1；电控推弹期间(bit1=1)必须保持1直到推弹结束，
                    # 推弹结束(bit1落0)后撤0，并等 fire_rearm_guard_s 冷却解锁下一次机会。
                    try:
                        _fg_yaw = float(ot.get('fire_yaw_deg', 2.5))
                        _fg_pitch = float(ot.get('fire_pitch_deg', 0.8))
                        _fg_pos = float(ot.get('fire_pos_deg', 0.5))
                        _fg_dw = float(ot.get('fire_dwell_s', 0.012))
                        _fg_min = float(ot.get('fire_min_pulse_s', 0.15))
                        _fg_guard = float(ot.get('fire_rearm_guard_s', 1.0))
                        # yaw 开火判据：默认直接当前帧准星误差 |c_err_yaw| <= fire_yaw_deg（定版验证命中率最好）。
                        # fire_use_pred_gate>0.5 时才启用可选的相位预测分支（保留用于对照，默认关闭）。
                        _use_pg = float(ot.get('fire_use_pred_gate', 0.0) or 0.0) > 0.5
                        _fg_pred_err = None
                        if _use_pg:
                            try:
                                _fg_hist.append((float(now_push), float(c_err_yaw)))
                                _hc = float(now_push) - 3.0
                                while _fg_hist and _fg_hist[0][0] < _hc:
                                    _fg_hist.pop(0)
                                _td = float(ot.get('fire_lead_s', 0.45))
                                _zc = []
                                for _i in range(1, len(_fg_hist)):
                                    _t1, _e1 = _fg_hist[_i - 1]
                                    _t2, _e2 = _fg_hist[_i]
                                    if _e1 <= 0.0 < _e2 and (_e2 - _e1) > 1e-6:
                                        _f = (-_e1) / (_e2 - _e1)
                                        _zc.append(_t1 + _f * (_t2 - _t1))
                                _Tp = None
                                if len(_zc) >= 2:
                                    _ds = sorted(_zc[_i + 1] - _zc[_i] for _i in range(len(_zc) - 1))
                                    _tpm = _ds[len(_ds) // 2]
                                    if 0.30 <= _tpm <= 2.0:
                                        _Tp = _tpm
                                _er = sorted(_he for _ht, _he in _fg_hist if _ht >= float(now_push) - 1.0)
                                _e_base = _er[len(_er) // 2] if _er else 0.0
                                if _Tp is not None and _Tp > _td + 0.05:
                                    _tl = float(now_push) + _td - _Tp
                                    _best = None
                                    for _ht, _he in _fg_hist:
                                        _dt = abs(_ht - _tl)
                                        if _best is None or _dt < _best[0]:
                                            _best = (_dt, _he)
                                    if _best is not None and _best[0] <= 0.03:
                                        _fg_pred_err = abs(float(_best[1]) - _e_base)
                            except Exception:
                                _fg_pred_err = None
                        if _use_pg and _fg_pred_err is not None:
                            _fg_yaw_ok = (_fg_pred_err <= float(ot.get('fire_pred_deg', 1.5)))
                        else:
                            _fg_yaw_ok = (abs(c_err_yaw) <= _fg_yaw)
                        _lo_y = cs_last_abs_out[0]
                        _lo_p = cs_last_abs_out[1]
                        _pos_ok = (_lo_y is not None and _lo_p is not None
                                   and abs(_wrap180(_lo_y - y_now)) <= _fg_pos
                                   and abs(_lo_p - p_now) <= _fg_pos)
                        _fg_cond = bool(
                            float(ot.get('fire_enable', 1.0)) > 0.5
                            and not switched_now
                            and _fg_yaw_ok
                            and abs(e_p_ref) <= _fg_pitch
                            and _pos_ok)
                        _firing_fb = bool(getattr(st_fb, 'firing', False)) if st_fb is not None else False
                        if _firing_fb:
                            # 电控正在推弹：无条件保持 fire=1，直到 bit1 落下
                            _fg_phase[0] = 2
                            _fg_last_fb[0] = now_push
                            cs_fire[0] = 1
                        elif _fg_phase[0] == 2:
                            # bit1 落下 = 本次推弹收尾：撤 fire=0，从此刻开始冷却锁存
                            _fg_phase[0] = 0
                            _fg_latch[0] = True
                            _fg_last_fb[0] = now_push
                            _fg_since[0] = None
                            cs_fire[0] = 0
                        elif _fg_latch[0]:
                            _fg_since[0] = None
                            cs_fire[0] = 0
                            if now_push - _fg_last_fb[0] >= _fg_guard:
                                _fg_latch[0] = False
                        elif _fg_cond:
                            if _fg_since[0] is None:
                                _fg_since[0] = now_push
                            if (now_push - _fg_since[0]) >= _fg_dw:
                                cs_fire[0] = 1
                                _fg_phase[0] = 1
                                _fg_on_t[0] = now_push
                        elif _fg_phase[0] == 1:
                            # 固定最短脉宽后强制撤 0 并进冷却锁存，保证每次都有新上升沿
                            if (now_push - _fg_on_t[0]) < _fg_min:
                                cs_fire[0] = 1
                            else:
                                _fg_phase[0] = 0
                                _fg_since[0] = None
                                cs_fire[0] = 0
                                _fg_latch[0] = True
                                _fg_last_fb[0] = now_push
                        else:
                            _fg_since[0] = None
                            cs_fire[0] = 0
                    except Exception:
                        _fg_since[0] = None
                        cs_fire[0] = 0
                        _fg_phase[0] = 0
                    if cs_pacer is not None:
                        cs_pacer.submit(c_dyaw, c_dpitch, _dt_tick)
                    else:
                        _cs_send_safe(c_dyaw, c_dpitch)
                    cs_last_inc = (c_dyaw, c_dpitch)
                    cs_last_push_t = now_push
                    cs_last_keepalive = t_done
                elif link is not None:
                    # 安全红线：恒 fire=False（本程序绝不下发真发弹）；100 Hz 线程帧间外推连续发
                    if cmd_tx is not None:
                        if a.governor and _frame_gov == LOST:
                            # 待重捕确认：冻结在上一有效指令（不推新预测）
                            if last_cmd is not None:
                                cmd_tx.publish_hold(last_cmd[0], last_cmd[1])
                        elif use_kf:
                            _yaw_tx = (smoother.yaw if smoother is not None else yaw_raw)
                            if a.yaw_damp > 0.0 and _yaw_tx is not None:
                                _yaw_tx = _wrap180(_yaw_tx - a.yaw_damp * yaw_rate_ema)
                            cmd_tx.publish_track(
                                t_cap,
                                _yaw_tx,
                                yaw_rate_tx,
                                (pitch_sm.yaw if pitch_sm is not None else pitch_raw),
                                pitch_rate_tx,
                                lead_y_s=lead_y, lead_p_s=lead_p,
                                pitch_bias=pitch_bias_tx)
                        else:
                            cmd_tx.publish_track(t_done, yaw_cmd, 0.0, pitch_cmd, 0.0)
                    else:
                        link.send(yaw_cmd, pitch_cmd, bool(cs_fire[0]), cs_target_flags[0])
                last_cmd = (yaw_cmd, pitch_cmd)
                last_valid_wall = t_done
                if last_center is not None and now > last_t:
                    dt = now - last_t
                    ncx, ncy = x + w / 2, y + h / 2
                    vx = 0.7 * vel[0] + 0.3 * ((ncx - last_center[0]) / dt)
                    vy = 0.7 * vel[1] + 0.3 * ((ncy - last_center[1]) / dt)
                    vel = (max(-3000, min(3000, vx)), max(-3000, min(3000, vy)))
                last_center = (x + w / 2, y + h / 2)
                last_bbox = (x, y, w, h)
                last_t = now
                miss = 0
                cs_target_flags[0] = 0x08   # 识别到装甲板：flags bit3=1（电控 BACK 档进入/保持自瞄）
            else:
                cs_target_flags[0] = 0x00   # 未识别/丢失：清 bit3（电控 200ms 保持后退回手动摇杆）
                _st_now = link.state() if link is not None else None
                if bool(getattr(_st_now, 'firing', False)):
                    # 丢检但电控正在推弹：保持 fire=1 直到推弹结束，避免中途撤销打断
                    cs_fire[0] = 1; _fg_phase[0] = 2
                else:
                    cs_fire[0] = 0; _fg_since[0] = None
                    if _fg_phase[0] == 2:
                        _fg_phase[0] = 0; _fg_latch[0] = True; _fg_last_fb[0] = time.time()
                _spin_stable_lead.mark_lost()
                # 丢检即清 D 项历史与滤波：防重捕时旧误差与新位置做差分产生微分冲击甩头（原 P+D 公式不变）
                cs_prev_err[0] = cs_prev_err[1] = None
                cs_d_filt[0] = cs_d_filt[1] = 0.0
                cs_track_des[0] = None   # 丢检帧：清掉绝对目标直控，pacer 保持/超时预同步逻辑接管
                miss += 1
                hold_s = max(0.0, a.hold_ms / 1000.0)
                t_h = time.time()
                if (last_cmd is not None and last_valid_wall is not None
                        and hold_s > 0.0 and (t_h - last_valid_wall) <= hold_s):
                    # 短时丢目标：继续下发最后指令保持瞄准（固件 300ms 无帧会回中/停跟）
                    yaw_cmd, pitch_cmd = last_cmd
                    if a.yaw_damp > 0.0 and yaw_cmd is not None:
                        yaw_cmd = _wrap180(yaw_cmd - a.yaw_damp * yaw_rate_ema)
                    if cmd_tx is not None:
                        cmd_tx.publish_hold(yaw_cmd, pitch_cmd)
                    elif link is not None and a.center_servo:
                        # 丢检帧不更新 D 项状态（避免跨丢检差分踢一脚）；重捕后重新起算
                        cs_prev_err[0] = cs_prev_err[1] = None
                        cs_d_filt[0] = cs_d_filt[1] = 0.0
                        # 2026-12-26 短时丢检 hold：沿当前模型继续外推目标位置与速度前馈（不冻结准星）。
                        # 旧实现冻结 yaw_hold_des 且 rate=0，丢检 100ms 在 10°/s 目标上就落后 1~2°，
                        # 重捕后追不回且丢检更密；仿真 S1 匀速平电压板 41%→99.7%、半板 18%→97%。
                        # 出口 0.5 rad/s 硬限速与超时预同步红线不变。
                        _mode_h = str(ot.get('mode', 'sticky'))
                        _src_h = {'sticky': sm_sticky, 'car_ekf': sm_car, 'cycle': sm_cycle, 'cyclic': sm_cyclic,
                                  'model_spin': sm_ms}.get(_mode_h, smooth_lead)
                        if _mode_h != 'orig' and a.center_pred_abs and _src_h is not None and not a.no_smooth_lock:
                            if _src_h is sm_ms:
                                _src_h.wall_now = time.time()
                                _src_h.tof_now_s = float(locals().get('tof_s') or tof_eff_s)
                            _ha, _hf = _src_h.hold(t_cap)
                            if _ha is not None:
                                yaw_hold_des = float(_ha)
                                try:
                                    _ybt_h = float(ot.get('yaw_track_bias_deg', 0.0) or 0.0) 
                                except Exception:
                                    _ybt_h = 0.0
                                cs_track_des[0] = _wrap180(float(_ha) + _ybt_h)
                                cs_track_rate[0] = float(_hf)
                        elif a.center_pred_abs and servo_lead_pred is not None:
                            _ha, _hf = servo_lead_pred.hold_aim(t_cap)
                            if _ha is not None:
                                yaw_hold_des = float(_ha)
                                try:
                                    _ybt_h = float(ot.get('yaw_track_bias_deg', 0.0) or 0.0) 
                                except Exception:
                                    _ybt_h = 0.0
                                cs_track_des[0] = _wrap180(float(_ha) + _ybt_h)
                                cs_track_rate[0] = float(_hf)
                            elif yaw_hold_des is not None:
                                cs_track_des[0] = _wrap180(float(yaw_hold_des))
                                cs_track_rate[0] = 0.0
                        elif a.center_pred_abs and yaw_hold_des is not None:
                            cs_track_des[0] = _wrap180(float(yaw_hold_des))
                            cs_track_rate[0] = 0.0
                        if cs_pacer is not None:
                            # 短时丢检保持：不 freeze！pacer 续走完当前速率后 35ms 内平滑排空并
                            # 保持上一绝对目标（presync=False，step_track 不动目标），绝不瞬跳回编码器
                            pass
                        elif t_h - cs_last_keepalive >= 0.05:
                            _cs_send_safe(0.0, 0.0, presync=False)
                            cs_last_keepalive = t_h
                        cs_last_inc = (0.0, 0.0)
                    elif link is not None:
                        link.send(yaw_cmd, pitch_cmd, bool(cs_fire[0]), cs_target_flags[0])
                    holding = True
                    cv2.putText(img, f"HOLD {int((t_h - last_valid_wall) * 1000)}ms",
                                (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
                else:
                    if a.center_servo and cs_pacer is not None:
                        # 丢检先平滑保持到 cs_presync_after_s（默认0.35s）再进入编码器预同步，
                        # 兼顾短时抖动不切目标与长时间丢失/手拨ZERO时的编码器预同步保护
                        if last_valid_wall is None or (t_h - last_valid_wall) > float(a.cs_presync_after_s):
                            cs_pacer.freeze()
                    elif a.center_servo and (t_h - cs_last_keepalive >= 0.05):
                        if link is not None:
                            _cs_send_safe(0.0, 0.0)
                        cs_last_keepalive = t_h
                    if last_valid_wall is not None:
                        # 保持窗口结束：停发（固件 300ms 看门狗回中）并标记重捕
                        if cmd_tx is not None:
                            cmd_tx.clear()
                        reacquire_pending = True
                        last_cmd = None
                        last_valid_wall = None
                        last_aim_des = None
                        yaw_hold_des = None
                        last_aim_t_wall = None
                        last_aim_rate_dps = 0.0
                        cs_track_rate[0] = 0.0
                        yaw_lead_pred.reset()
                        if ag_pred is not None:
                            ag_pred.reset()
                        if servo_lead_pred is not None:
                            servo_lead_pred.reset()
                        dist_f = None
                        bbox_h_ema = None
                        pitch_hist.clear()
                        last_center = None
                        last_bbox = None
                        vel = (0.0, 0.0)
                        cs_last_inc = (0.0, 0.0)
                        cs_prev_err[0] = cs_prev_err[1] = None
                        cs_d_filt[0] = cs_d_filt[1] = 0.0
                        if a.governor:
                            gov.force_lost()
                        if motion_pred is not None:
                            motion_pred.reset_all()
                    cv2.putText(img, "NO TARGET", (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                (0, 0, 255), 1)

            # ---------------- 模拟发弹（sim only） ----------------
            wall_fire = time.time()
            tau = engine.rel_time(wall_fire)
            st_now = None
            if link is not None:
                try:
                    st_now = link.state()
                except Exception:
                    st_now = None
            point_yaw = point_pitch = None
            if st_now is not None and getattr(st_now, "valid", False) and \
                    st_now.yaw_deg is not None:
                point_yaw, point_pitch = st_now.yaw_deg, st_now.pitch_deg
            if point_yaw is None and last_cmd is not None:
                point_yaw, point_pitch = last_cmd
            pose_ok = bool(pose is not None and pose.valid)
            _lvl = float(a.sim_pitch_level_deg)
            if pose_ok:
                last_pose_ok_wall = wall_fire
                # 实机编码器坐标 → sim 几何的 aim 系（z 向上）：elevation = level - pitch_enc（yaw 同号）。
                # 直接送编码器 pitch≈62.7° 会被当成仰角 62.7°（靶心重建到 +3m 高）→ r 失配、相位对齐被拒，
                # 且发射仰角也错 → 全部 no_front_crossing（2026-12-26 修复）。
                _f_est = sm_sticky.est_freq() if (sm_sticky is not None and str(ot.get('mode')) != 'orig') else None
                ok_al = wb_sync.align(pose, _lvl, wall_fire, freq_est=_f_est,
                                      spin_override=float(ot.get('sim_spin_dps', 0.0) or 0.0),
                                      ds=ds, best=best, fx=float(pnp.K[0][0]), cx_px=float(pnp.K[0][2]),
                                      enc_yaw_deg=(float(st_cap.yaw_deg) if (st_cap is not None and getattr(st_cap, "yaw_deg", None) is not None)
                                                   else (float(yaw_raw) if yaw_raw is not None else None)))
                if not ok_al and not align_warned:
                    align_warned = True
                    log("WARN simfire phase align rejected:", engine.last_align_reject,
                        "（检查 --sim-distance / --sim-azimuth / --sim-armor-radius 与现场一致，"
                        "以及 --sim-pitch-level-deg 是否匹配实机俯仰水平零位）")
                gate_ok = True
                if a.sim_gate == "aligned":
                    if st_now is not None and getattr(st_now, "valid", False) and \
                            yaw_cmd is not None:
                        gate_ok = (abs(_wrap180(yaw_cmd - st_now.yaw_deg)) <= a.sim_align_tol and
                                   abs(pitch_cmd - st_now.pitch_deg) <= a.sim_align_tol)
                    else:
                        gate_ok = False
                if gate_ok and engine.can_decide(wall_fire):
                    engine.request_shot(
                        wall_fire, yaw_cmd, _lvl - float(pitch_cmd),
                        state_yaw_deg=getattr(st_now, "yaw_deg", None) if st_now else None,
                        state_pitch_deg=(_lvl - float(st_now.pitch_deg)
                                         if (st_now is not None and getattr(st_now, "pitch_deg", None) is not None)
                                         else None),
                        distance_m=(dist_f if dist_f is not None else pose.distance_m),
                        source=a.sim_gate)
            new_shots = engine.update(
                wall_fire,
                point_yaw,
                (None if point_pitch is None else _lvl - float(point_pitch)))
            for s_ in new_shots:
                sim_shot_rows += 1
                if trace is not None:
                    row_s = engine.serialize_shot(s_)
                    row_s["wall"] = _num(wall_fire, 6)
                    row_s["t"] = _num(wall_fire - started_wall, 6)
                    row_s["i"] = int(frames)
                    trace.frame(row_s)

            if float(ot.get('ov_style', 1.0)) > 0.5:
                # 亮蓝色十字（稍粗，线宽 3，略高不透明度保证醒目）：我的准星当前位置，画在最上层
                _alpha_cross(img, (_mk_u, _mk_v), (255, 175, 50),
                             int(round(24 * float(ot.get('ov_cross_scale', 1.0)))), 3,
                             min(1.0, float(ot.get('ov_cross_alpha', 0.5)) + 0.15))
            frames += 1
            frame_mean = float(f.image.mean())
            mean_acc += frame_mean
            mean_n += 1
            fps = frames / max(1e-3, now - last_start)
            cv2.putText(img, f"DETECT/FOLLOW  [DRY-RUN: never real fire]",
                        (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 210, 255), 1)
            cv2.putText(img, f"FPS {fps:4.1f} det {len(ds)} hit {hits / frames * 100:3.0f}% "
                             f"{mode} {'SERIAL' if link else 'NO-SERIAL'} "
                             f"exp={cfg['camera'].get('exposure_us')}us",
                        (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
            vis = engine.visible_stats(tau)
            vpct = f"{100.0 * vis['hits_touch'] / vis['n']:.0f}%" if vis["n"] else "-"
            cv2.putText(img, f"SIM-FIRE(sim) shots {vis['n']} hit {vis['hits_touch']} "
                             f"{vpct} pending {len(engine.pending)} phase "
                             f"{'OK' if engine.phase_aligned else 'NO'}",
                        (12, H - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (0, 205, 255) if vis["n"] else (180, 180, 180), 1)
            exp_now = cfg["camera"].get("exposure_us")
            wall_done = time.time()
            stx = None
            dyaw = dpitch_log = None
            if wall_done - last_log >= 1.0:
                last_log = wall_done
                stx = link.state() if link else None
                yaw_t = yaw_cmd if yaw_cmd is not None else None
                pitch_t = pitch_cmd if pitch_cmd is not None else None
                if stx is not None and getattr(stx, "yaw_deg", None) is not None and yaw_t is not None:
                    dyaw = _wrap180(yaw_t - stx.yaw_deg)
                if stx is not None and getattr(stx, "pitch_deg", None) is not None and pitch_t is not None:
                    dpitch_log = pitch_t - stx.pitch_deg
                mean_b = mean_acc / max(1, mean_n)
                mean_acc = 0.0
                mean_n = 0
                last_s = engine.shots[-1] if engine.shots else None
                ls = "-"
                if last_s is not None:
                    ls = (f"#{last_s['shot_id']}:{'HIT' if last_s['hit_touch'] else 'MISS'}"
                          f"({last_s['failure']},u={last_s['impact']['u_mm']:+.0f},"
                          f"v={last_s['impact']['v_mm']:+.0f})")
                extra = ""
                if stx is not None:
                    sy = f"{stx.yaw_deg:+.2f}" if getattr(stx, 'yaw_deg', None) is not None else "?"
                    sp = f"{stx.pitch_deg:+.2f}" if getattr(stx, 'pitch_deg', None) is not None else "?"
                    sd = f"{dyaw:+.2f}" if dyaw is not None else "None"
                    sdp = f"{dpitch_log:+.2f}" if dpitch_log is not None else "None"
                    stv = stx.status if stx.status is not None else 0
                    sc = (f" cerr=({c_err_yaw:+.2f},{c_err_pitch:+.2f})" if a.center_servo and c_err_yaw is not None else "")
                    extra = (f"state=({sy},{sp}) dyaw={sd} dpitch={sdp}{sc} status=0x{stv:02x} "
                             f"at={'Y' if stv & 0x10 else 'N'} fault={stx.fault} "
                             f"tx={getattr(link, 'sent', 0)} ")
                log(f"t={now - last_start:.1f} frames={frames} dets={len(ds)} "
                    f"hit={hits / frames * 100:.0f}% mode={mode} mean={mean_b:.0f} "
                    f"exp={cfg['camera'].get('exposure_us')}us "
                    f"dist={(pose.distance_m if pose_ok else 0):.2f} "
                    f"yaw_raw={round(yaw_raw, 2) if yaw_raw is not None else 'None'} "
                    f"yaw_cmd={round(yaw_cmd, 2) if yaw_cmd is not None else 'None'} "
                    f"pitch_raw={round(pitch_raw, 2) if pitch_raw is not None else 'None'} "
                    f"pitch_cmd={round(pitch_cmd, 2) if pitch_cmd is not None else 'None'} "
                    f"lat={('%.1fms' % (lat * 1000)) if lat is not None else 'None'} "
                    f"age={('%.1fms' % (age * 1000)) if age is not None else 'None'} "
                    f"lead={('%.1fms' % (lead_y * 1000)) if lead_y is not None else 'None'} "
                    f"hold={'Y' if holding else 'N'} "
                    f"lock={('T%d' % locked_id) if locked_id else 'None'} " + extra +
                    f"sim_shots={len(engine.shots)} sim_hit="
                    f"{('%d/%d' % (sum(1 for s in engine.shots if s['hit_touch']), len(engine.shots)))} "
                    f"sim_phase={'Y' if engine.phase_aligned else 'N'} "
                    f"sim_pending={len(engine.pending)} last={ls}")
                if adaptive and hasattr(cam, "cam") and getattr(cam, "cam", None) is not None:
                    cur = float(cfg["camera"].get("exposure_us", 0))
                    new = cur
                    if mean_b < (a.target_mean - 20) and cur < a.exposure_max:
                        new = min(a.exposure_max, cur + 5000)
                    elif mean_b > (a.target_mean + 70) and cur > a.exposure_min:
                        new = max(a.exposure_min, cur - 5000)
                    if abs(new - cur) >= 1000:
                        try:
                            cam.cam.ExposureTime.set(float(new))
                            cfg["camera"]["exposure_us"] = new
                            log(f"adaptive exposure {cur:.0f} -> {new:.0f} us (mean={mean_b:.0f})")
                        except Exception as e:
                            log("adaptive exposure set fail", type(e).__name__, e)

            # ---------------- 录制 / 扩展 trace ----------------
            row = None
            if a.record or trace is not None:
                st_tr = link.state_at(f.stamp) if link is not None else None
                tx_yaw_tr = tx_pitch_tr = None
                _txc = cmd_tx.sent_cmd() if cmd_tx is not None else None
                if cs_last_abs_out[0] is not None and a.center_servo:
                    # 绝对角中心伺服：记录 pacer 线程最近一次真正写入串口的绝对目标（而非平滑器未下发值）
                    tx_yaw_tr, tx_pitch_tr = cs_last_abs_out[0], cs_last_abs_out[1]
                elif _txc is not None:
                    tx_yaw_tr, tx_pitch_tr = _txc[0], _txc[1]
                elif link is not None and last_cmd is not None:
                    tx_yaw_tr, tx_pitch_tr = last_cmd
                status_tr = getattr(st_tr, "status", None) if st_tr is not None else None
                fault_tr = getattr(st_tr, "fault", None) if st_tr is not None else None
                state_yaw = _num(getattr(st_tr, "yaw_deg", None), 4) if st_tr is not None else None
                state_pitch = _num(getattr(st_tr, "pitch_deg", None), 4) if st_tr is not None else None
                pose_ok_r = bool(pose is not None and pose.valid)
                dyaw_tr = dpitch_tr = None
                if st_tr is not None and state_yaw is not None and yaw_cmd is not None:
                    dyaw_tr = _num(_wrap180(yaw_cmd - state_yaw), 4)
                if st_tr is not None and state_pitch is not None and pitch_cmd is not None:
                    dpitch_tr = _num(pitch_cmd - state_pitch, 4)
                det_list = []
                for d in ds:
                    tid = getattr(d, "target_id", -1)
                    bbox = [int(round(float(v))) for v in d.bbox[:4]]
                    det_list.append({"id": int(tid) if tid is not None and tid >= 0 else None,
                                     "conf": _num(d.conf, 3), "bbox": bbox})
                row = {
                    "type": "frame",
                    "i": int(frames - 1),
                    "video_frame": None,
                    "wall": _num(wall_done, 6),
                    "t": _num(wall_done - started_wall, 6),
                    "stamp": _num(f.stamp, 6),
                    "loop_ms": _num((wall_done - prev_wall) * 1000.0, 3)
                               if prev_wall is not None else None,
                    "mode": mode,
                    "dets": len(ds),
                    "pose_ok": pose_ok_r,
                    "det_list": det_list,
                    "lock": int(locked_id) if locked_id is not None else None,
                    "lock_switch": bool(locker.switched) if locker is not None else False,
                    "lock_switch_cmd": bool(switched_now),
                    "tune_gen": int(ot.gen),
                    "sm_mode": str(ot.get('mode', 'sticky')),
                    "distance_m": _num(pose.distance_m, 4) if pose_ok_r else None,
                    "yaw_raw": _num(yaw_raw, 4),
                    "pitch_raw": _num(pitch_raw, 4),
                    "yaw_cmd": _num(yaw_cmd, 4),
                    "pitch_cmd": _num(pitch_cmd, 4),
                    "tx_yaw": _num(tx_yaw_tr, 4),
                    "tx_pitch": _num(tx_pitch_tr, 4),
                    "lat_ms": _num(lat * 1000.0, 3) if lat is not None else None,
                    "age_ms": _num(age * 1000.0, 3) if age is not None else None,
                    "lead_y_ms": _num(lead_y * 1000.0, 2) if lead_y is not None else None,
                    "lead_p_ms": _num(lead_p * 1000.0, 2) if lead_p is not None else None,
                    "yaw_aim": _num(yaw_aim, 4),
                    "servo_aim": _num(servo_aim_des, 4),
                    "yaw_tof_ms": _num(tof_s * 1000.0, 2),
                    "yaw_horizon_ms": _num(yaw_horizon_s * 1000.0, 2) if pose is not None and pose.valid else None,
                    "yaw_rw": _num(yaw_lead_pred.rw, 3),
                    "yaw_spin_mode_on": bool(yaw_lead_pred.spin_on),
                    "ag_mode": (ag_out_info['mode'] if ag_out_info is not None else None),
                    "ag_w_gyro": _num(ag_out_info['w_gyro'], 3) if ag_out_info is not None else None,
                    "ag_move_lead": _num(ag_out_info['move_lead'], 4) if ag_out_info is not None else None,
                    "ag_gyro_lead": _num(ag_out_info['gyro_lead'], 4) if ag_out_info is not None else None,
                    "ag_omega_dps": _num(ag_out_info['omega_dps'], 2) if ag_out_info is not None else None,
                    "link_ms": _num(a.link_delay_ms, 2),
                    "gov": _frame_gov,
                    "gain_y": _num(_gain_y_scale, 3),
                    "gain_p": _num(_gain_p_scale, 3),
                    "pred": None if pred is None else {
                        "move_y": _num(pred.move_yaw_deg, 4),
                        "move_p": _num(pred.move_pitch_deg, 4),
                        "spin_y": _num(pred.spin_yaw_deg, 4),
                        "spin_p": _num(pred.spin_pitch_deg, 4),
                        "move_ry": _num(pred.move_rate_yaw, 3),
                        "move_rp": _num(pred.move_rate_pitch, 3),
                        "spin_ry": _num(pred.spin_rate_yaw, 3),
                        "spin_rp": _num(pred.spin_rate_pitch, 3),
                        "ctr_y": _num(pred.center_yaw, 4),
                        "ctr_p": _num(pred.center_pitch, 4),
                        "res_y": _num(pred.resid_yaw, 4),
                        "res_p": _num(pred.resid_pitch, 4),
                        "dist_rate": _num(pred.dist_rate, 4),
                        "hy_s": _num(pred.horizon_y_s, 4),
                        "hp_s": _num(pred.horizon_p_s, 4),
                        "spin_on": bool(pred.spin_active),
                        "spin_mode": str(pred.spin_mode),
                        "spin_hz": _num(pred.spin_freq_hz, 3),
                        "spin_amp": _num(pred.spin_amp_deg, 3),
                        "spin_r2": _num(pred.spin_r2, 3),
                        "move_on": bool(pred.move_active),
                    },
                    "hold": bool(holding),
                    "t_cap": _num(t_cap, 6),
                    "t_cap_raw": _num(t_cap_raw, 6),
                    "cam_exp_lag_ms": _num(cam_lag_s * 1000.0, 2),
                    "dist_filt_m": _num(dist_f, 4),
                    "state_yaw": state_yaw,
                    "state_pitch": state_pitch,
                    "dyaw": dyaw_tr,
                    "dpitch": dpitch_tr,
                    "cs_fire": int(cs_fire[0]), "fire_pred_err_deg": _num(locals().get('_fg_pred_err'), 3),
                    "fire_tp_est": _num(locals().get('_Tp'), 3),
                    "c_err_yaw": _num(c_err_yaw, 3),
                    "c_err_pitch": _num(c_err_pitch, 3),
                    "pitch_drop_comp_deg": _num(pitch_drop_comp_now, 4),
                    "pitch_aim_bias_deg": _num(pitch_aim_bias_now, 4),
                    "yaw_track_bias_deg": _num(ot.get('yaw_track_bias_deg'), 4),
                    "c_dyaw": _num(c_dyaw, 4),
                    "c_dpitch": _num(c_dpitch, 4),
                    "status": int(status_tr) if status_tr is not None else None,
                    "at_target": bool(status_tr & 0x10) if status_tr is not None else False,
                    "fault": int(fault_tr) if fault_tr is not None else None,
                    "tx": int(getattr(link, "sent", 0)) if link is not None else None,
                    "exp_us": _int(exp_now),
                    "mean": _num(frame_mean, 3),
                    "fps": _num(fps, 3),
                }
                if trace is not None:
                    dets_ext = []
                    for d in ds:
                        corners = getattr(d, "corners", None)
                        c_ext = None
                        if corners is not None:
                            try:
                                c_ext = [[_num(c[0], 2), _num(c[1], 2)] for c in np.asarray(corners)]
                            except Exception:
                                c_ext = None
                        dets_ext.append({
                            "id": int(getattr(d, "target_id", -1))
                            if getattr(d, "target_id", -1) is not None else None,
                            "conf": _num(d.conf, 4), "cls": int(getattr(d, "cls", -1)),
                            "color": getattr(d, "color", "unknown"),
                            "num": getattr(d, "num", "unknown"),
                            "bbox": [_num(v, 2) for v in d.bbox[:4]],
                            "corners": c_ext,
                        })
                    pose_ext = None
                    if pose is not None:
                        pose_ext = {
                            "valid": bool(pose.valid),
                            "yaw_deg": _num(pose.yaw_deg, 4),
                            "pitch_deg": _num(pose.pitch_deg, 4),
                            "distance_m": _num(pose.distance_m, 4),
                            "reproj_px": _num(pose.reproj_px, 3),
                            "quality": pose.quality,
                            "reject_reason": pose.reject_reason,
                            "stamp": _num(pose.stamp, 6),
                            "t_proc": _num(pose.t_proc, 6),
                            "target_id": int(pose.target_id),
                        }
                    yst = smoother.status() if smoother is not None else None
                    pst = pitch_sm.status() if pitch_sm is not None else None
                    row["ext"] = {
                        "va": ({
                            "v_gate": _num(getattr(getattr(servo_lead_pred, 'va', None), 'v_gate', 0.0), 3),
                            "v_s": _num(getattr(getattr(servo_lead_pred, 'va', None), 'v_s', 0.0), 3),
                            "a_s": _num(getattr(getattr(servo_lead_pred, 'va', None), 'a_s', 0.0), 2),
                            "phase": str(getattr(getattr(servo_lead_pred, 'va', None), 'phase', '')),
                            "p_spin": _num(getattr(getattr(servo_lead_pred, 'shape', None), 'p_spin', 0.0), 3),
                            "ag_phase": str(getattr(getattr(ag_pred, 'va', None), 'phase', '')),
                        } if (servo_lead_pred is not None and ag_pred is not None) else None),
                        "cmd_tx": None if cmd_tx is None else {
                            "measured_hz": _num(cmd_tx.measured_hz, 2),
                            "sent": int(cmd_tx.sent),
                            "last_interval_ms": _num(cmd_tx.last_interval_ms, 3),
                            # 2026-12-24: 记录下行 0x01 最近使用的 SEQ（便于和 C 板核对）
                            "tx_seq": int(getattr(cmd_tx.link, "seq", 0)) & 0xFF,
                        },
                        "trace_v": 2,
                        "det_list": dets_ext,
                        "pose": pose_ext,
                        "timing": {
                            "infer_ms": _num(infer_ms, 2),
                            "pnp_ms": _num(pnp_ms, 3),
                            "lat_ms": _num(lat * 1000.0, 3) if lat is not None else None,
                            "age_ms": _num(age * 1000.0, 3) if age is not None else None,
                            "exp_ms": _num(exp_s * 1000.0, 2),
                            "capture_offset_ms": _num((f.stamp - t_cap) * 1000.0, 2),
                            "link_ms": _num(a.link_delay_ms, 2),
                            "lead_y_ms": _num(lead_y * 1000.0, 2) if lead_y is not None else None,
                            "lead_p_ms": _num(lead_p * 1000.0, 2) if lead_p is not None else None,
                            "frame_age_ms": _num((wall_done - f.stamp) * 1000.0, 2),
                            "hold": bool(holding),
                        },
                        "smooth": {
                            "yaw": None if yst is None else {
                                "state_yaw": _num(yst.get("yaw"), 4),
                                "rate_dps": _num(yst.get("rate"), 4),
                                "reject": int(yst.get("reject", 0)),
                                "reacquired": int(yst.get("reacquired", 0)),
                                "p_yaw": _num(yst.get("p_yaw"), 6),
                            },
                            "pitch": None if pst is None else {
                                "state": _num(pst.get("yaw"), 4),
                                "rate_dps": _num(pst.get("rate"), 4),
                                "reject": int(pst.get("reject", 0)),
                                "reacquired": int(pst.get("reacquired", 0)),
                            },
                        },
                        "state": None if st_tr is None else {
                            "valid": bool(getattr(st_tr, "valid", False)),
                            "status": int(getattr(st_tr, "status", 0)),
                            "fault": int(getattr(st_tr, "fault", 0)),
                            "mcu_ms": int(getattr(st_tr, "mcu_ms", 0)),
                            "mcu_ms_unwrapped": int(getattr(st_tr, "mcu_ms_unwrapped", 0)),
                            "clock_rms_ms": _num(getattr(st_tr, "clock_rms_ms", 0.0), 3),
                            "seq": int(getattr(st_tr, "seq", 0)),
                            "t_recv": _num(getattr(st_tr, "t_recv", 0.0), 6),
                            "ready": bool(getattr(st_tr, "ready", False)),
                            "firing": bool(getattr(st_tr, "firing", False)),
                        },
                        "sim": {
                            "phase_aligned": bool(engine.phase_aligned),
                            "phase_samples": int(engine.phase_samples),
                            "phase_shift_s": _num(engine.phase_shift_s, 6),
                            "phase_last_resid_deg": _num(engine.phase_last_resid_deg, 4),
                            "pending": len(engine.pending),
                            "shots": len(engine.shots),
                            "hits_touch": sum(1 for s in engine.shots if s["hit_touch"]),
                            "hits_strict": sum(1 for s in engine.shots if s["hit_strict"]),
                            "point_yaw_deg": _num(point_yaw, 4),
                            "point_pitch_deg": _num(point_pitch, 4),
                            "wb_omega_dps": _num(wb_sync.omega, 2) if wb_sync is not None else None,
                            "wb_vaz_dps": _num(wb_sync.v_az_lp, 3) if wb_sync is not None else None,
                            "wb_w_amp": _num(wb_sync.w_amp, 3) if wb_sync is not None else None,
                            "wb_cv": _num(wb_sync.cv_lp, 4) if wb_sync is not None else None,
                            "wb_vlat_ms": _num(wb_sync.v_lat_ms, 3) if wb_sync is not None else None,
                            "wb_vrad_ms": _num(wb_sync.v_rad_ms, 3) if wb_sync is not None else None,
                        },
                    }
                prev_wall = wall_done

            if a.record:
                if writer is None:
                    if rec_fps_fixed is not None:
                        rec_fps_used = _container_fps(rec_fps_fixed)
                        if trace is not None:
                            trace.set_record_fps(rec_fps_used, "fixed")
                        writer = AsyncVideoWriter(a.record, rec_fps_used, video_size)
                        write_video_frame(img, row, lock_bbox)
                    else:
                        _draw_recording_overlay(
                            img, a.session_id, len(pending), row["t"], row["wall"],
                            row["mode"], row["dets"], row["lock"], row["lat_ms"],
                            row["exp_us"], row["mean"], row["fps"], lock_bbox=lock_bbox)
                        pending.append((img, row, lock_bbox))
                        span = wall_done - pending[0][1]["wall"]
                        if span >= 1.0:
                            n_buf = len(pending)
                            rec_fps_used = _container_fps(min(RECORD_FPS_MAX,
                                                              max(RECORD_FPS_MIN, n_buf / span)))
                            if trace is not None:
                                trace.set_record_fps(rec_fps_used, "measured")
                            writer = AsyncVideoWriter(a.record, rec_fps_used, video_size)
                            buf, pending = pending, []
                            for im_, rw_, bb_ in buf:
                                write_video_frame(im_, rw_, bb_, draw_overlay=False)
                else:
                    write_video_frame(img, row, lock_bbox)
            elif trace is not None:
                row["video_frame"] = None
                trace.frame(row)

            # 2026-12-26：B 预览按需渲染（编码线程取走上一帧后才渲染下一帧，≤20Hz）；
            # 本机窗口模式仍每帧渲染。实测 render_fire_view 4.66ms/帧，不能每帧压在主循环。
            if (not a.no_display) or (preview is not None and preview.need_b_render()):
                view_b = render_fire_view(engine, tau, session_id=a.session_id,
                                          aim_yaw_deg=yaw_cmd)
            else:
                view_b = None
            if not a.no_display:
                cv2.imshow(WIN_A, img)
                cv2.imshow(WIN_B, view_b)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
            if preview is not None:
                preview.publish(a_img=img, b_img=view_b)
            if a.seconds and now - last_start >= a.seconds:
                break
    finally:
        # 结算待发弹（写 trace shot 行）
        try:
            if engine is not None and trace is not None:
                for s_ in engine.flush():
                    row_s = engine.serialize_shot(s_)
                    row_s["wall"] = _num(time.time(), 6)
                    row_s["t"] = _num(time.time() - started_wall, 6)
                    trace.frame(row_s)
        except Exception:
            traceback.print_exc()
        if a.record and writer is None and pending:
            try:
                span = pending[-1][1]["wall"] - pending[0][1]["wall"]
                f_fallback = rec_fps_fixed if rec_fps_fixed is not None else \
                    (len(pending) / span if span > 1e-3 else 20.0)
                rec_fps_used = _container_fps(min(RECORD_FPS_MAX,
                                                  max(RECORD_FPS_MIN, f_fallback)))
                if trace is not None:
                    trace.set_record_fps(rec_fps_used,
                                         "fixed" if rec_fps_fixed is not None else "measured")
                writer = AsyncVideoWriter(a.record, rec_fps_used, video_size)
                buf, pending = pending, []
                for im_, rw_, bb_ in buf:
                    write_video_frame(im_, rw_, bb_, draw_overlay=False)
            except Exception:
                traceback.print_exc()
        try:
            if cam is not None:
                cam.close()
        except Exception:
            pass
        if cmd_tx is not None:
            try:
                cmd_tx.stop()
                st_tx = cmd_tx.stats()
                log("cmd_tx stats:", st_tx)
                if trace is not None:
                    trace.meta["command_tx_stats"] = st_tx
                    trace.rewrite_meta()
            except Exception:
                pass
        _cs_p = locals().get("cs_pacer")
        if _cs_p is not None:
            try:
                _cs_p.close()
                st_pacer = _cs_p.stats()
                if "cs_abs_acc" in locals():
                    st_pacer["abs_guard"] = {
                        "resyncs": int(cs_abs_acc.resyncs), "steps": int(cs_abs_acc.steps),
                        "presync_n": int(cs_abs_acc.presync_n), "slew_clamped": int(cs_abs_acc.slew_clamped),
                        "guard_forced": int(cs_abs_acc.guard_forced), "clamped": int(cs_abs_acc.clamped),
                    }
                log("center-servo pacer stats:", st_pacer)
                if trace is not None:
                    trace.meta["center_pacer_stats"] = st_pacer
                    trace.rewrite_meta()
            except Exception:
                pass
        if link is not None:
            try:
                link.close()
            except Exception:
                pass
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        # 真机视觉前端运行期统计（仅 live_deblur 包装启用时存在 summary()）
        try:
            if "det" in locals() and hasattr(det, "summary"):
                st_det = det.summary()
                log("live_deblur stats:", json.dumps(st_det, ensure_ascii=False, default=str))
                if trace is not None:
                    trace.meta["live_deblur_stats"] = st_det
                    trace.rewrite_meta()
        except Exception:
            traceback.print_exc()
        if trace is not None:
            try:
                trace.close()
            except Exception:
                pass
        if a.record and rec_fps_used and video_frames >= 5 and first_frame_wall is not None \
                and last_frame_wall is not None and last_frame_wall > first_frame_wall:
            try:
                span_all = last_frame_wall - first_frame_wall
                fps_all = video_frames / span_all
                if abs(fps_all - rec_fps_used) / rec_fps_used > 0.025:
                    new_fps = _container_fps(fps_all)
                    if _rewrite_video_fps(a.record, new_fps):
                        rec_fps_used = new_fps
                        if trace is not None:
                            trace.meta["record_fps_used"] = _num(new_fps, 3)
                            trace.rewrite_meta()
            except Exception:
                traceback.print_exc()
        if a.record:
            dur = (video_frames / rec_fps_used) if (video_frames and rec_fps_used) else 0.0
            log(f"video_frames={video_frames} duration_s={dur:.3f} "
                f"record_fps={(rec_fps_used if rec_fps_used is not None else 0.0):.2f}")
        if engine is not None and summary_path:
            try:
                summ = engine.summary()
                summ["session_id"] = a.session_id or None
                summ["started_wall"] = started_wall
                summ["elapsed_s"] = _num(time.time() - started_wall, 3)
                summ["sim_gate"] = a.sim_gate
                with open(summary_path, "w", encoding="utf-8") as fh:
                    json.dump(summ, fh, ensure_ascii=False, indent=2)
                log(f"simfire summary -> {summary_path} shots={summ['n_shots']} "
                    f"hits={summ['n_hits_touch']} hit_pct={summ['hit_pct']} (sim)")
            except Exception:
                traceback.print_exc()
        if not a.no_display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if preview is not None:
            try:
                preview.close()
            except Exception:
                pass
        try:
            logf.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        try:
            with open(os.path.expanduser(_ACTIVE_LOG_PATH), "a", encoding="utf-8") as fh:
                fh.write("FATAL:\n" + traceback.format_exc() + "\n")
        except Exception:
            pass
        raise SystemExit(1)
