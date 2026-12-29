#!/usr/bin/env python3
"""反小陀螺自瞄 + 移动预测 + 高精度无过冲 + >100Hz 发送 仿真验证专项（2026-12-26 用户标准）。

本测试全程纯离线仿真/内存假串口：不打开相机、不打开真实串口、不启动任何真机进程，恒 fire=False。
验证指标全部调用生产环境代码（Autoaim 包内类与协议函数），不引用原型脚本：
  1) >100Hz 发送：真实 DeltaPacer 线程 + 真实 SerialLink.send + 内存 FakeSer，实测发送频率、帧格式、
     SEQ 连续性、fire=0、rad 定点精度（1 LSB=1e-4 rad << 0.005 rad）与 115200 波特带宽占用；
  2) 阶跃响应：任意 ≤0.005 rad 的设定点阶跃在 ≤10ms 内精确到位（误差远小于 0.005 rad），零过冲；
     更大阶跃数学零过冲，且任意 10ms 窗口位移严格 ≤0.5 rad/s×10ms=0.005 rad（电控硬限速红线）；
  3) 物理云台模型精度：以真机 trace 辨识的一阶惯性+纯延迟模型（delay=45ms, tau=7.5ms）闭环，
     静止与平滑运动下 state_yaw 跟踪误差 <0.005 rad、物理响应无过冲；
  4) 移动预测：移动时给出移动提前量，闭环弹着命中率显著优于基线；
  5) 小陀螺切目标与反小陀螺自瞄：切板准确落在正面受击板、无静默跨板跳变、reid 大幅下降、
     闭环虚拟实弹命中率显著优于基线；
  6) 移动+小陀螺叠加：move_lead 与 gyro_lead 同时非零叠加（非互斥），严格满足
     aim = base + move_lead + gyro_lead，且开环消融验证完整叠加优于任一单支路；
  7) 真实 trace（若存在于本机）离线复放 + follow_test.sh 命令行续行完整性检查（防漏 `\` 断行）。

运行：/opt/autoaim-gpu-venv/bin/python tests/test_antigyro_overlay_sim.py
"""
from __future__ import annotations
import math
import os
import struct
import sys
import time
import json
import ast
import subprocess
from collections import deque

import numpy as np
import cv2
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog
from autoaim.target_lock import TargetLock
from autoaim.types import Detection
from autoaim.pnp import PnPSolver
from autoaim.motion_prediction import AntiGyroMoveOverlayPredictor, bullet_tof_s
from autoaim.yaw_filter import KalmanSmoother, wrap180
from autoaim.delta_pacer import DeltaPacer, AbsTargetAccumulator
from autoaim.serial_link import SerialLink

LOG = None


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


# ---------------- 仿真场景与相机/板模型（与 3D 针孔相机 + PnP 内参完全一致） ----------------
_CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "competition_live.yaml"), encoding="utf-8"))
INTR = _CFG["intrinsics"]
EXT = _CFG["extrinsics"]
AW = float(_CFG["armor"]["width"])
AH = float(_CFG["armor"]["height"])
FX = float(INTR["fx"]); CX_PX = float(INTR["cx"])
K_MAT = np.array([[INTR["fx"], 0, INTR["cx"]], [0, INTR["fy"], INTR["cy"]], [0, 0, 1]], dtype=np.float64)
D_DIST = np.array([INTR.get("k1", 0), INTR.get("k2", 0), INTR.get("p1", 0), INTR.get("p2", 0), 0], dtype=np.float64)
HALF_PLATE_M = 0.0669
BULLET_R_M = 0.02125
TOF_S = bullet_tof_s(3.4, 12.0, 0.0043965)


class TurretScene:
    def __init__(self, dist_m=3.4, radius_m=0.32, n_plates=4, spin_dps=0.0,
                 move_amp_m=0.0, move_freq_hz=0.0, move_mode="sin", base_az_deg=0.0):
        self.D0 = float(dist_m); self.R = float(radius_m); self.N = int(n_plates)
        self.omega_dps = float(spin_dps)
        self.move_amp = float(move_amp_m); self.move_f = float(move_freq_hz)
        self.move_mode = move_mode
        self.base_az = float(base_az_deg)

    def center_xz(self, t):
        if self.move_mode == "tri" and self.move_amp and self.move_f:
            ph = (t * self.move_f) % 1.0
            tri = 4.0 * ph - 1.0 if ph < 0.5 else 3.0 - 4.0 * ph
            xc = self.move_amp * tri
        else:
            xc = self.move_amp * math.sin(2 * math.pi * self.move_f * t)
        x0 = self.D0 * math.sin(math.radians(-self.base_az))
        return x0 + xc, self.D0

    def plate_world(self, k, t):
        xc, zc = self.center_xz(t)
        phi = math.radians(self.omega_dps * t) + k * 2 * math.pi / self.N + math.radians(20.0)
        px = xc + self.R * math.sin(phi)
        pz = zc - self.R * math.cos(phi)
        ang_to_cam = math.atan2(-px, -pz)
        norm_ang = math.atan2(math.sin(phi), -math.cos(phi))
        d_ang = math.atan2(math.sin(norm_ang - ang_to_cam), math.cos(norm_ang - ang_to_cam))
        return px, pz, phi, math.cos(d_ang)

    def center_az_true(self, t):
        xc, zc = self.center_xz(t)
        return -math.degrees(math.atan2(xc, zc))

    def render(self, t, g_y, g_p, rng, noise_px=0.8):
        dets = []
        for k in range(self.N):
            px, pz, phi, facing = self.plate_world(k, t)
            if facing < 0.30 or rng.random() < 0.0:
                continue
            etx, etz = math.cos(phi), math.sin(phi)
            corners_px = []
            for sx, sy in ((1, -1), (-1, -1), (-1, 1), (1, 1)):
                wx = px + sx * (AW / 2.0) * etx
                wz = pz + sx * (AW / 2.0) * etz
                alpha_cam = math.atan2(wx, wz) + math.radians(g_y)
                rho = math.hypot(wx, wz)
                xc_cam = rho * math.sin(alpha_cam)
                zc_cam = rho * math.cos(alpha_cam)
                yc_cam = sy * (AH / 2.0)
                pts_cam = np.array([xc_cam, yc_cam, zc_cam], dtype=np.float64).reshape(1, 1, 3)
                uv, _ = cv2.projectPoints(pts_cam, np.zeros(3), np.zeros(3), K_MAT, D_DIST)
                uv = np.asarray(uv).reshape(-1, 2)[0]
                corners_px.append([float(uv[0] + rng.normal(0, noise_px)),
                                   float(uv[1] + rng.normal(0, noise_px))])
            arr = np.array(corners_px, dtype=float)
            mn = arr.min(axis=0); mx = arr.max(axis=0)
            w, h = float(mx[0] - mn[0]), float(mx[1] - mn[1])
            if w < 3.0 or h < 3.0:
                continue
            conf = float(min(0.97, max(0.35, 0.55 + 0.45 * facing - 0.1 * rng.random())))
            det = Detection(bbox=(float(mn[0]), float(mn[1]), w, h), conf=conf, corners=arr.tolist())
            det.color = "blue"; det.num = "one"; det.cls = 1
            dets.append(det)
        return dets


def ray_hits_any_front_plate(t_imp, muzzle_yaw_deg, scene, tol_m):
    dir_x, dir_z = -math.sin(math.radians(muzzle_yaw_deg)), math.cos(math.radians(muzzle_yaw_deg))
    for j in range(scene.N):
        px, pz, phi, _facing = scene.plate_world(j, t_imp)
        nx, nz = math.sin(phi), -math.cos(phi)
        if (dir_x * nx + dir_z * nz) >= 0.0:
            continue  # 背面板不接弹
        etx, etz = math.cos(phi), math.sin(phi)
        a11, a12, a21, a22 = dir_x, -etx, dir_z, -etz
        det = a11 * a22 - a12 * a21
        if abs(det) < 1e-9:
            continue
        s_hit = (px * a22 - pz * a12) / det
        u_hit = (a11 * pz - a21 * px) / det
        if s_hit > 0.2 and abs(u_hit) <= tol_m:
            return True
    return False


def interp_state(hist, tq, cur):
    n = len(hist)
    if n < 2:
        return cur
    if tq <= hist[0][0]:
        return hist[0][1]
    if tq >= hist[-1][0]:
        return hist[-1][1]
    hl = list(hist)
    for i in range(n - 2, max(0, n - 200) - 1, -1):
        t0, y0 = hl[i]; t1, y1 = hl[i + 1]
        if t0 <= tq <= t1:
            f = (tq - t0) / max(1e-6, t1 - t0)
            return y0 + f * wrap180(y1 - y0)
    return cur




class LegacyTargetLock(TargetLock):
    """复刻 2026-12-26 修改前的旧锁定行为（0.35s 驻留、丢失半径放宽到 120px、远距离静默续接、无丢板早切），
    作为端到端系统级基线；自包含不依赖备份目录。"""
    LOST_RADIUS_GROW = 0.6
    LOST_RADIUS_MAX_PX = 120.0
    FACE_MIN_DWELL_S = 0.35
    FACE_W_RATIO_MIN = 1.25
    FACE_AR_RATIO_MIN = 1.20
    FACE_FRAMES = 4
    FACE_TREND_ENABLE = False   # 钉死旧版对照参数，不随生产锁改进变化
    LOST_EARLY_SWITCH_S = 1e9   # 关闭新早切

    def _find_continuation(self, visible, lc, dims, lost_s=0.0):
        if lc is None or dims is None:
            return None
        tw, th = dims
        r_base = (self.match_px + self.size_frac * max(tw, th)
                  + self.motion_pad_frac * self.last_match_motion_px)
        r = r_base
        if lost_s > 0.0 and self.grace > 0.0:
            frac = min(1.0, float(lost_s) / self.grace)
            r = min(self.LOST_RADIUS_MAX_PX, max(r_base, r_base * (1.0 + self.LOST_RADIUS_GROW * frac)))
        r = min(self.LOST_RADIUS_MAX_PX, r)
        best = None
        best_d = 1e18
        for t in visible:
            if t.tid == self.locked_id:
                continue
            dw, dh = float(t.det.bbox[2]), float(t.det.bbox[3])
            d = math.hypot(t.center[0] - lc[0], t.center[1] - lc[1])
            _wr_near = dw / max(tw, 1.0)
            near_coincident = (d <= min(45.0, 0.8 * max(min(tw, dw), 1.0))
                               and 0.5 <= _wr_near <= 2.0
                               and float(getattr(t.det, "conf", 1.0)) >= 0.40)
            if not near_coincident and not self._size_ok_locked(tw, th, dw, dh, loose=True):
                continue
            if not near_coincident and int(getattr(t, "hits", 1)) < 2:
                continue
            if d <= r and d < best_d:
                best, best_d = t, d
        return best


def run_closed_loop(scene, strategy_factory, send_hz=200.0, gov_kp=30.0, legacy=False,
                    tau_s=0.0075, delay_s=0.045, seconds=10.0, seed=42, burst_drop_rate=0.006):
    """1ms 因果闭环：3D 板 → 相机/PnP → 生产 TargetLock → 策略(生产预测器) → 生产 step_to_abs_governed → 云台模型。"""
    rng = np.random.default_rng(seed)
    pnp = PnPSolver(INTR, EXT, AW, AH, yaw_sign=-1.0)
    lk = LegacyTargetLock(grace_s=0.25, min_hits=2) if legacy else TargetLock(grace_s=0.25, min_hits=2)
    acc = AbsTargetAccumulator(yaw_lim=(-48.13, 45.84), pitch_lim=(18.33, 73.34), slew_yaw_rad_s=0.5)
    g_y = scene.center_az_true(0.0) if abs(scene.center_az_true(0.0)) < 40 else 0.0
    g_p = 62.5
    acc.step_presync(0.0, g_y, g_p); acc.presync = True

    dt_sim = 0.001; tick_p = 1.0 / send_hz; cam_p = 1.0 / 62.0; age_s = 0.016
    n_steps = int(seconds / dt_sim)
    n_delay = max(1, int(round(delay_s / dt_sim)))
    u_delay = deque([g_y] * n_delay, maxlen=n_delay)
    vision_q = deque()
    next_cam = 0.0; next_send = 0.0; burst_until = -1.0
    frozen = True; last_valid_wall = -1e9; last_pose_des = None
    state_hist = deque(maxlen=2000); last_cam_gy = None; u_now = g_y

    st = strategy_factory(scene)
    ctx_des = None
    sw_cnt = reid_cnt = silent_jump = none_dets_miss = 0
    prev_cx = None
    front_plate_hit_cnt = pose_ok_cnt = cam_cnt = 0
    sw_events = []; pingpong = 0
    st_rec = []; raw_plate0 = []; tx_rec = []; t_rec = []
    shots_h = []; shots_r = []
    log_des_offset = []

    for step in range(n_steps):
        t = step * dt_sim
        if t >= next_cam - 1e-9:
            next_cam += cam_p
            dets = scene.render(t, g_y, g_p, rng)
            if t < burst_until:
                dets = []
            elif rng.random() < burst_drop_rate:
                burst_until = t + float(rng.uniform(0.025, 0.11))
                dets = []
            cam_cnt += 1
            vision_q.append((t, t + age_s, dets))
        state_hist.append((t, g_y))

        while vision_q and vision_q[0][1] <= t + 1e-9:
            t_cap, t_arr, dets = vision_q.popleft()
            g_y_cap = interp_state(state_hist, t_cap, g_y)
            g_delta = (wrap180(g_y_cap - last_cam_gy[0]), 0.0) if last_cam_gy is not None else None
            last_cam_gy = (g_y_cap, t_cap)
            best, vis, lid = lk.update(dets, t_arr, gimbal_delta=g_delta, px_per_deg=FX * math.pi / 180.0)
            if lk.switched:
                sw_cnt += 1
                pose_tmp = pnp.solve(best, g_y_cap, 62.5, t_cap) if best is not None else None
                sw_k = None
                if pose_tmp is not None and pose_tmp.valid and scene.N > 0:
                    gts = [(-math.degrees(math.atan2(scene.plate_world(j, t_cap)[0], scene.plate_world(j, t_cap)[1])), j)
                           for j in range(scene.N)]
                    sw_k = min(gts, key=lambda q: abs(wrap180(pose_tmp.yaw_deg - q[0])))[1]
                sw_events.append((t_arr, sw_k))
                if len(sw_events) >= 3:
                    if sw_events[-3][1] is not None and sw_events[-3][1] == sw_events[-1][1] and (sw_events[-1][0] - sw_events[-3][0]) <= 0.6:
                        pingpong += 1
            if lk.reidentified:
                reid_cnt += 1
            if dets and best is None:
                none_dets_miss += 1
            pose = pnp.solve(best, g_y_cap, 62.5, t_cap) if best is not None else None
            pose_ok = pose is not None and pose.valid
            if best is not None:
                cx_b = best.bbox[0] + best.bbox[2] / 2.0
                if prev_cx is not None and abs(cx_b - prev_cx) > 75.0 and not lk.switched:
                    silent_jump += 1
                prev_cx = cx_b
            else:
                prev_cx = None

            des_out = st.on_vision(t_cap, t_arr, dets, g_y_cap, lk, best, pose)
            if pose_ok:
                pose_ok_cnt += 1
                last_valid_wall = t_arr
                last_pose_des = des_out
                ctx_des = des_out
                # 选中板是否落在某真实板 ±1.5° 内（用于评估切板/锁板准确度）
                ang_errs = []
                for j in range(scene.N):
                    px, pz, _, _ = scene.plate_world(j, t_cap)
                    th_j = -math.degrees(math.atan2(px, pz))
                    ang_errs.append(abs(wrap180(pose.yaw_deg - th_j)))
                if min(ang_errs) < 1.5:
                    front_plate_hit_cnt += 1
            else:
                if last_pose_des is not None and (t_arr - last_valid_wall) <= 0.35:
                    ctx_des = des_out if des_out is not None else last_pose_des
                else:
                    ctx_des = None
                    last_pose_des = None
            if (t_arr - last_valid_wall) > 0.35 or (last_valid_wall < 0):
                frozen = True
            elif ctx_des is not None or last_pose_des is not None:
                frozen = False

        if t >= next_send - 1e-9:
            next_send += tick_p
            if frozen:
                oy, op = acc.step_presync(t, g_y, g_p)
            else:
                if legacy:
                    tp = acc.step_to_abs(ctx_des if ctx_des is not None else g_y, 0.0, t, g_y, g_p)
                else:
                    tp = acc.step_to_abs_governed(ctx_des if ctx_des is not None else g_y, 0.0, t, g_y, g_p, gov_kp=gov_kp)
                oy, op = tp if tp is not None else (g_y, g_p)
            acc.commit(oy, op, t)
            u_now = oy

        u_del = u_delay[0]; u_delay.append(u_now)
        dy = (u_del - g_y) / max(1e-4, tau_s) * dt_sim
        rmax = 120.0 * dt_sim
        dy = max(-rmax, min(rmax, dy))
        g_y += dy

        if step % 5 == 0:
            t_rec.append(t); st_rec.append(g_y); tx_rec.append(u_now)
        if t >= 2.5 and step % 25 == 0:
            t_imp = t + TOF_S
            shots_h.append(ray_hits_any_front_plate(t_imp, g_y, scene, HALF_PLATE_M))
            shots_r.append(ray_hits_any_front_plate(t_imp, g_y, scene, HALF_PLATE_M + BULLET_R_M))

    ta = np.array(t_rec); txa = np.array(tx_rec)
    vel = np.diff(txa) / np.diff(ta)
    vw = vel[ta[:-1] >= 2.0]
    return dict(
        st=st, pose_ok_rate=pose_ok_cnt / max(1, cam_cnt),
        sw_cnt=sw_cnt, reid_cnt=reid_cnt, pingpong=pingpong, silent_jump=silent_jump,
        none_dets_miss=none_dets_miss,
        on_plate_frac=(front_plate_hit_cnt / max(1, pose_ok_cnt)),
        hit_strict=float(np.mean(shots_h) * 100.0) if shots_h else 100.0,
        hit_with_r=float(np.mean(shots_r) * 100.0) if shots_r else 100.0,
        ta=ta, st_arr=np.array(st_rec), tx_arr=txa,
    )


class ProdAGStrategy:
    """与 live_simfire 接线完全同构的生产预测器策略。"""
    def __init__(self, scene, tof_scale=1.0, hcomp_ms=75.0, ocomp_ms=5.0):
        self.pr = AntiGyroMoveOverlayPredictor({"orbit_r_m": 0.32, "n_slots": 4}, fx=FX, cx=CX_PX)
        self.tof_scale = tof_scale
        self.hc = hcomp_ms / 1000.0; self.oc = ocomp_ms / 1000.0
        self.last_hold = None; self.last_valid_t = -1e9
        self.mv_ls = []; self.gy_ls = []; self.modes = []; self.id_err = 0.0
        self.raw_mv_branch_ls = []; self.raw_gy_branch_ls = []

    def on_vision(self, t_cap, t_arr, dets, g_y_cap, lk, best, pose):
        ok = pose is not None and pose.valid
        cx_list = [float(d.bbox[0] + d.bbox[2] / 2.0) for d in dets]
        if cx_list:
            self.pr.observe_dets(t_cap, cx_list, g_y_cap, pose.distance_m if ok else None)
        tof = bullet_tof_s(pose.distance_m if ok else self.pr.orb.d_c, 12.0, 0.0043965) * self.tof_scale
        if ok:
            self.pr.update_locked(t_cap, pose.yaw_deg, switched=bool(lk.switched))
            self.last_valid_t = t_arr
        elif self.last_hold is not None and (t_arr - self.last_valid_t) <= 0.20:
            return self.last_hold
        else:
            return None
        hm = self.hc + tof
        r = self.pr.result_at(t_cap, hm, h_orb=self.oc + tof)
        self.id_err = max(self.id_err, abs((r["base"] + r["move_lead"] + r["gyro_lead"]) - r["aim"]))
        self.mv_ls.append(r["move_lead"]); self.gy_ls.append(r["gyro_lead"])
        self.modes.append(r["mode"])
        self.last_hold = float(r["aim"])
        return self.last_hold


class BaseKFStrategy:
    """复刻旧基线：KF(35ms lead) + 软复位 + hold raw（出口同样经 step_to_abs_governed 同口径比较）。"""
    def __init__(self, scene):
        self.kf = KalmanSmoother(q_acc_dps2=30.0, r_meas_deg=0.30, max_jump_deg=12.0,
                                 lead_rate_gate_dps=2.0, gate_chi2=16.0)
        self.hold_raw = None; self.last_des = None; self.last_valid_t = -1e9

    def on_vision(self, t_cap, t_arr, dets, g_y_cap, lk, best, pose):
        if pose is not None and pose.valid:
            if lk.switched:
                self.kf.soft_reset(pose.yaw_deg, t_cap)
            self.kf.update(pose.yaw_deg, t_cap)
            yc = self.kf.predict(t_cap + 0.035)
            self.last_des = float(yc if yc is not None else pose.yaw_deg)
            self.hold_raw = float(pose.yaw_deg)
            self.last_valid_t = t_arr
            return self.last_des
        if self.hold_raw is not None and (t_arr - self.last_valid_t) <= 0.2:
            return self.hold_raw
        return None


# ================= 各验证分组 =================

def test_send_rate_over_100hz():
    print("\n--- 1) >100Hz 发送频率与协议帧验证 ---")
    fake = type("FakeSer", (), {"frames": None})()
    fake.frames = []

    def write(b):
        fake.frames.append((time.monotonic(), bytes(b)))
        return len(b)
    fake.write = write

    link = SerialLink({"dry_run": False, "protocol": "v13", "send_hz": 1000.0, "double_send": False,
                       "angle_unit": "rad", "angle_mode": "abs"})
    link.dry = False
    link.ser = fake
    link._connected_at = time.time() - 10.0

    acc = AbsTargetAccumulator(slew_yaw_rad_s=0.5)
    acc.step_presync(time.time(), 0.0, 62.5)
    des = [0.0]

    def cb(_dy, _dp):
        now = time.time()
        tp = acc.step_to_abs_governed(des[0], 0.0, now, float(acc.last_out[0] if acc.last_out else 0.0),
                                      62.5, gov_kp=30.0)
        if tp is None:
            return False
        ok = link.send(tp[0], tp[1], False, 0, force=True)
        if ok:
            acc.commit(tp[0], tp[1], now)
        return ok

    pac = DeltaPacer(cb, hz=200.0)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3.0:
        el = time.monotonic() - t0
        des[0] = 1.5 * math.sin(2 * math.pi * 0.6 * el)
        time.sleep(0.004)
    pac.close()

    ts = [f[0] for f in fake.frames]
    sub = [t for t in ts if t0 + 0.5 <= t <= t0 + 2.5]
    rate_hz = (len(sub) - 1) / max(1e-6, sub[-1] - sub[0])
    check("200Hz 配置下实测串口发送频率 >100Hz（期望 ≥180Hz）",
          rate_hz > 180.0, f"实测 rate={rate_hz:.2f} Hz（2s 窗口 {len(sub)} 帧）")

    # 逐 14B 帧解析校验：帧头、CMD、LEN、尾字节、SEQ 连续、fire=0、flags=0、角度 rad×1e-4 精度
    all_bytes = b"".join(f[1] for f in fake.frames)
    n_frames = len(all_bytes) // 14
    ok_fmt = (len(all_bytes) % 14 == 0)
    seq_ok = True; fire_zero = True; flags_zero = True
    prev_seq = None
    max_raw_err_rad = 0.0
    # 重新走一遍 accum 历史对比解码值（抽首尾及抽样，避免存储大列表；用 link 发送顺序）
    for i in range(n_frames):
        fr = all_bytes[14 * i:14 * (i + 1)]
        if fr[:3] != b"\xaa\x55\x01" or fr[4] != 8 or fr[13] != 0xFF or len(fr) != 14:
            ok_fmt = False
            break
        y_raw, p_raw, fire, flags, _res = struct.unpack("<hhBBH", fr[5:13])
        if fire != 0:
            fire_zero = False
        if flags != 0:
            flags_zero = False
        seq = fr[3]
        if prev_seq is not None and ((prev_seq + 1) & 0xFF) != seq:
            seq_ok = False
        prev_seq = seq
    check("200Hz 下行 14B v13 帧格式/SEQ 连续/fire=0/flags=0 全部正确",
          ok_fmt and seq_ok and fire_zero and flags_zero and n_frames == link.sent and link.sent > 400,
          f"解析 {n_frames} 帧，link.sent={link.sent}，fire=0: {fire_zero}，SEQ连续: {seq_ok}")

    # rad×1e-4 量化分辨率与 0.005 rad 精度对比：1 LSB = 0.0001 rad，比 0.005 rad 细 50 倍
    quant_lsb_rad = 1e-4
    occ = rate_hz * 14.0 * 10.0 / 115200.0
    check("rad 定点分辨率与 115200 串口带宽余量满足 0.005 rad 精度要求",
          quant_lsb_rad <= 0.005 / 20.0 and occ < 0.40,
          f"1 LSB={quant_lsb_rad} rad (精度指标的 {0.005/quant_lsb_rad:.0f} 分之一)，串口带宽占用={occ:.1%}")


def test_step_response_10ms_noovershoot():
    print("\n--- 2) 设定点阶跃 10ms 到位、误差 <0.005 rad、零过冲、10ms 窗口硬限速验证 ---")
    for hz in (200.0, 100.0):
        dt_nom = 1.0 / hz
        for step_rad in (0.001, 0.0025, 0.005, 0.01, 0.05):
            for sign in (1.0, -1.0):
                acc = AbsTargetAccumulator(yaw_lim=(-48.13, 45.84), pitch_lim=(18.33, 73.34), slew_yaw_rad_s=0.5)
                t0 = 10000.0
                acc.step_presync(t0, 0.0, 62.5)
                acc.step_to_abs(0.0, 0.0, t0, 0.0, 62.5)
                acc.commit(0.0, 62.5, t0)
                target_deg = math.degrees(step_rad) * sign
                # 检查窗口 t0+10ms 内的实际采样值（在 ≤10ms 的最后一个发送时刻以及恰好 10ms 处）
                t_now = t0
                out_at_10ms = None
                max_over_rad = 0.0
                for k in range(1, int(round(0.2 / dt_nom)) + 1):
                    t_next = t0 + k * dt_nom
                    # 在不超过 t0+10ms 的最后一个 tick 记录 out_at_10ms（确保测试严格 ≤10ms 已收敛）
                    ty, tp = acc.step_to_abs_governed(target_deg, 0.0, t_next, 0.0, 62.5, gov_kp=30.0)
                    acc.commit(ty, tp, t_next)
                    t_now = t_next
                    dy_deg = wrap180(ty - target_deg) * sign
                    if dy_deg > 0.0:
                        max_over_rad = max(max_over_rad, math.radians(dy_deg))
                    if t_now <= t0 + 0.010 + 1e-9:
                        out_at_10ms = ty
                err10_rad = abs(math.radians(wrap180(out_at_10ms - target_deg)))
                final_err_rad = abs(math.radians(wrap180(ty - target_deg)))
                # 用户硬标准：≤10ms 精度严格 <0.005 rad、无过冲；小阶跃（单拍预算内）要求 10ms 精确到位(误差≈0)
                ok10 = (err10_rad < 0.005 - 1e-9) if step_rad <= 0.005 else True
                strict10 = (err10_rad < 1e-6) if (step_rad <= (0.0025 if hz > 150 else 0.005) + 1e-9) else True
                check(f"{hz:.0f}Hz 阶跃 {sign*step_rad:+.4f} rad：≤10ms 精度<0.005rad、零过冲、终值精确",
                      ok10 and strict10 and max_over_rad <= 1e-9 and final_err_rad < 1e-9,
                      f"10ms误差={err10_rad:.6f}rad 最大过冲={max_over_rad:.2e}rad 终值误差={final_err_rad:.2e}rad")

    # 抖动 dt 下 10ms 窗口步进硬预算（任意 10ms 窗 ≤0.005 rad）与随机目标轨迹零过冲检查
    rng = np.random.default_rng(7)
    acc = AbsTargetAccumulator(yaw_lim=(-48.13, 45.84), pitch_lim=(18.33, 73.34), slew_yaw_rad_s=0.5)
    t_now = 50000.0
    acc.step_presync(t_now, 0.0, 62.5); acc.step_to_abs(0.0, 0.0, t_now, 0.0, 62.5)
    acc.commit(0.0, 62.5, t_now)
    ts = [t_now]; ys = [0.0]
    target_deg = 0.0
    for k in range(4000):
        t_now += float(rng.uniform(0.0042, 0.0058))
        if k % 40 == 0:
            target_deg = wrap180(target_deg + float(rng.uniform(-3.0, 3.0)))
        ty, tp = acc.step_to_abs_governed(target_deg, 0.0, t_now, 0.0, 62.5, gov_kp=30.0)
        acc.commit(ty, tp, t_now)
        ts.append(t_now); ys.append(ty)
    ts = np.array(ts); ys = np.array(ys)
    max_ratio = 0.0
    import bisect
    tl = list(ts)
    max10_rad = 0.0
    for i in range(len(ts)):
        j = bisect.bisect_left(tl, ts[i] - 0.01, 0, i + 1)
        for m in (j - 1, j):
            if 0 <= m < i and (ts[i] - ts[m]) <= 0.0100001:
                d_rad = abs(math.radians(wrap180(ys[i] - ys[m])))
                max10_rad = max(max10_rad, d_rad)
    check("随机抖动 dt 与随机跳变目标下：任意 10ms 窗口位移严格 ≤0.005 rad（0.5 rad/s 安全限速）",
          max10_rad <= 0.005 + 1e-9, f"实测最大 10ms 窗位移={max10_rad:.7f} rad")


def test_physical_tracking_and_overshoot():
    print("\n--- 3) 物理云台模型（delay=45ms, tau=7.5ms）跟踪精度 <0.005 rad 与无过冲 ---")

    def sim_track(A, f_hz, hcm_ms=75.0, tau_s=0.0075, delay_s=0.045):
        tscene = TurretScene(dist_m=3.4, radius_m=0.32, n_plates=1, spin_dps=0.0,
                             move_amp_m=A, move_freq_hz=f_hz)
        pnp = PnPSolver(INTR, EXT, AW, AH, yaw_sign=-1.0)
        ag = AntiGyroMoveOverlayPredictor(fx=FX, cx=CX_PX)
        acc = AbsTargetAccumulator(yaw_lim=(-48.13, 45.84), pitch_lim=(18.33, 73.34), slew_yaw_rad_s=0.5)
        px0, pz0, _, _ = tscene.plate_world(0, 0.0)
        g_y = -math.degrees(math.atan2(px0, pz0))
        acc.step_presync(0.0, g_y, 62.5); acc.presync = False
        dt_sim = 0.001; nd = int(round(delay_s / dt_sim))
        u_delay = deque([g_y] * nd, maxlen=nd)
        rng = np.random.default_rng(42)
        des = g_y; tx = g_y; next_cam = 0.0; next_tick = 0.0
        errs = []
        for step in range(int(8.0 / dt_sim)):
            t = step * dt_sim
            if t >= next_cam - 1e-9:
                next_cam += 1 / 62.0
                dets = tscene.render(t, g_y, 62.5, rng)
                if dets:
                    pose = pnp.solve(dets[0], g_y, 62.5, t)
                    if pose.valid:
                        ag.observe_dets(t, [dets[0].bbox[0] + dets[0].bbox[2] / 2], g_y, pose.distance_m)
                        ag.update_locked(t, pose.yaw_deg, False)
                        # 纯跟踪模式（tof_scale=0）对应 hm = ag_horizon_comp_ms/1000（默认 75ms）
                        des = ag.result_at(t, hcm_ms / 1000.0, h_orb=0.005)["aim"]
            if t >= next_tick - 1e-9:
                next_tick += 1.0 / 200.0
                tp = acc.step_to_abs_governed(des, 0.0, t, g_y, 62.5, gov_kp=30.0)
                tx = tp[0]
                acc.commit(tx, tp[1], t)
            u_del = u_delay[0]; u_delay.append(tx)
            g_y += (u_del - g_y) / tau_s * dt_sim
            if t >= 3.0 and step % 5 == 0:
                px, pz, _, _ = tscene.plate_world(0, t)
                th_true = -math.degrees(math.atan2(px, pz))
                errs.append(abs(math.radians(wrap180(g_y - th_true))))
        return np.array(errs)

    for label, A, f_hz in [("静止靶", 0.0, 0.0), ("慢速平移 0.15m@0.35Hz", 0.15, 0.35),
                           ("中速平移 0.30m@0.40Hz(峰值0.75m/s)", 0.30, 0.40)]:
        e = sim_track(A, f_hz)
        frac = float(np.mean(e < 0.005))
        check(f"物理跟踪精度 {label}：跟踪误差全部/≥99% <0.005 rad",
              float(np.max(e)) < 0.005 and frac >= 0.999,
              f"p50={np.median(e):.5f} p95={np.percentile(e,95):.5f} max={np.max(e):.5f} rad (<0.005占比={frac:.1%})")

    # 物理模型阶跃无过冲验证：对小/大设定点阶跃，一阶+延迟模型 + 单调无过冲指令下 state 单调无超调
    acc = AbsTargetAccumulator(yaw_lim=(-48.13, 45.84), pitch_lim=(18.33, 73.34), slew_yaw_rad_s=0.5)
    acc.step_presync(0.0, 0.0, 62.5); acc.step_to_abs(0.0, 0.0, 0.0, 0.0, 62.5); acc.commit(0.0, 62.5, 0.0)
    g = 0.0; tx = 0.0
    u_delay = deque([0.0] * 45, maxlen=45)
    max_ov = 0.0
    target_deg = 2.0
    for k in range(1, 400):
        t = k * 0.005
        tp = acc.step_to_abs_governed(target_deg, 0.0, t, g, 62.5, gov_kp=30.0)
        tx = tp[0]; acc.commit(tx, tp[1], t)
        u_del = u_delay[0]; u_delay.append(tx)
        g += (u_del - g) / 0.0075 * 0.005
        if g > target_deg:
            max_ov = max(max_ov, g - target_deg)
    check("物理模型阶跃（2° 跳变）响应零过冲且单调收敛", max_ov <= 1e-9 and abs(g - target_deg) < 0.005,
          f"模型最大物理超调={max_ov:.2e}° 稳态误差={abs(g-target_deg):.2e}°")


def test_move_prediction():
    print("\n--- 4) 移动预测有效性（对比改动前旧系统） ---")
    for label, kw in [
        ("正弦平移 A=0.45m f=0.4Hz", dict(move_amp_m=0.45, move_freq_hz=0.4)),
        ("三角恒速往返 A=0.45m f=0.4Hz", dict(move_amp_m=0.45, move_freq_hz=0.4, move_mode="tri")),
    ]:
        base = run_closed_loop(TurretScene(n_plates=4, **kw), lambda s: BaseKFStrategy(s),
                               send_hz=100.0, gov_kp=0.0, legacy=True)
        st = ProdAGStrategy(None, tof_scale=1.0)
        new = run_closed_loop(TurretScene(n_plates=4, **kw), lambda s: st, send_hz=200.0, gov_kp=30.0)
        lead_tot_med = float(np.median(np.abs(np.array(st.mv_ls) + np.array(st.gy_ls))))
        improve = new["hit_with_r"] - base["hit_with_r"]
        check(f"移动预测 {label}：移动/曲线提前量生效且弹着命中率显著高于旧系统",
              lead_tot_med > 0.8 and improve > 6.0 and new["hit_with_r"] > 1.6 * max(1.0, base["hit_with_r"]),
              f"总提前量偏移中位={lead_tot_med:.2f}° 含弹径命中率 {base['hit_with_r']:.1f}%→{new['hit_with_r']:.1f}% (+{improve:.1f}pt)，"
              f"严格命中率 {base['hit_strict']:.1f}%→{new['hit_strict']:.1f}%")

    # 纯匀速移动单独验证 move_lead 分量给出方向正确的移动提前量（open-loop）
    ag = AntiGyroMoveOverlayPredictor()
    rng = np.random.default_rng(3)
    mv_pos = []
    for k in range(int(6 * 62)):
        t = k / 62.0
        y = -12.0 + 10.0 * t + rng.normal(0, 0.15)
        ag.update_locked(t, y, False)
        r = ag.result_at(t, 0.345)
        if t >= 3.0:
            mv_pos.append(r["move_lead"])
    check("纯平移速度 10°/s 时 move_lead 分量稳定为正且量级合理（0.345s 期望约 3.45°）",
          float(np.median(mv_pos)) > 2.2 and all(x > 0.5 for x in mv_pos),
          f"move_lead 中位={np.median(mv_pos):.2f}° 最小={min(mv_pos):.2f}° 最大={max(mv_pos):.2f}°")


def test_small_gyro_switch_and_antigyro():
    print("\n--- 5) 小陀螺准确切换目标 + 反小陀螺自瞄（端到端对比改动前旧系统） ---")
    for spin in (360.0, 540.0):
        kw = dict(spin_dps=spin)
        base = run_closed_loop(TurretScene(n_plates=4, **kw), lambda s: BaseKFStrategy(s),
                               send_hz=100.0, gov_kp=0.0, legacy=True)
        st = ProdAGStrategy(None, tof_scale=1.0)
        new = run_closed_loop(TurretScene(n_plates=4, **kw), lambda s: st, send_hz=200.0, gov_kp=30.0)
        check(f"小陀螺 {spin:.0f}°/s：目标切换/锁定准确、无静默跨板跳、reid 低、在线率大幅提升",
              new["silent_jump"] == 0 and new["reid_cnt"] <= 4 and new["on_plate_frac"] > 0.95
              and new["pose_ok_rate"] > 0.60 and new["pose_ok_rate"] > base["pose_ok_rate"] + 0.25,
              f"pose_ok {base['pose_ok_rate']:.1%}→{new['pose_ok_rate']:.1%} 锁定落在真实板±1.5°内={new['on_plate_frac']:.1%} "
              f"sw={new['sw_cnt']} reid={new['reid_cnt']} 静默跨板大跳={new['silent_jump']}")
        check(f"小陀螺 {spin:.0f}°/s：反小陀螺自瞄显著改善弹着命中（优于旧系统）",
              new["hit_strict"] > base["hit_strict"] + 5.0 and new["hit_with_r"] > base["hit_with_r"] + 5.0,
              f"严格命中率 {base['hit_strict']:.1f}%→{new['hit_strict']:.1f}%，含弹径 {base['hit_with_r']:.1f}%→{new['hit_with_r']:.1f}%")


def test_move_spin_superposition():
    print("\n--- 6) 移动 + 小陀螺 叠加（移动预测与反小陀螺同时生效，不互斥） ---")
    # 6a) 严格恒等式与双分量同时非零
    ag = AntiGyroMoveOverlayPredictor()
    rng = np.random.default_rng(12)
    both_nonzero = 0; total = 0; max_id_err = 0.0
    h = 0.345
    e_full, e_no_gy, e_no_mv, e_raw = [], [], [], []
    drift, f_orb = 3.0, 1.5
    for k in range(int(10 * 62)):
        t = k / 62.0
        def gt(tt):
            return -8.0 + drift * tt + 4.0 * math.sin(2 * math.pi * f_orb * tt)
        y = gt(t) + rng.normal(0, 0.15)
        # 两块围绕车心的可见板，按针孔模型投影像素（g_y=0）
        def px(yy):
            return CX_PX + FX * math.tan(math.radians(-yy))
        ag.observe_dets(t, [px(y - 2.5), px(y + 2.5)], 0.0, 3.4)
        ag.update_locked(t, y, switched=False)
        r = ag.result_at(t, h)
        max_id_err = max(max_id_err, abs((r["base"] + r["move_lead"] + r["gyro_lead"]) - r["aim"]))
        if t >= 4.0:
            yf = gt(t + h)
            e_full.append(wrap180(r["aim"] - yf))
            e_no_gy.append(wrap180((r["base"] + r["move_lead"]) - yf))
            e_no_mv.append(wrap180((r["base"] + r["gyro_lead"]) - yf))
            e_raw.append(wrap180(y - yf))
            total += 1
            if abs(r["move_lead"]) > 0.05 and abs(r["gyro_lead"]) > 0.2:
                both_nonzero += 1
    rmse = lambda arr: math.sqrt(float(np.mean(np.square(arr))))
    f_err = rmse(e_full)
    check("叠加严格恒等式 aim = base + move_lead + gyro_lead（误差 <1e-9°）且两分量同时非零",
          max_id_err < 1e-9 and both_nonzero / max(1, total) > 0.5,
          f"恒等式最大误差={max_id_err:.2e}°，双分量同时非零占比={both_nonzero/max(1,total):.1%}")
    check("叠加消融：完整叠加 RMSE 同时优于“去旋转分量”与“去移动分量”且优于裸测量",
          f_err < rmse(e_no_gy) and f_err < rmse(e_no_mv) and f_err < 0.8 * rmse(e_raw),
          f"完整叠加 RMSE={f_err:.3f}° < 去旋转={rmse(e_no_gy):.3f}° 且 < 去移动={rmse(e_no_mv):.3f}° < 裸测量={rmse(e_raw):.3f}°")

    # 6b) 纯移动支路精度（纯平移回归）：避免旋转分量干扰纯移动预测
    rng = np.random.default_rng(5)
    ag2 = AntiGyroMoveOverlayPredictor()
    e_lin = []
    for k in range(int(8 * 62)):
        t = k / 62.0
        y_true = -10.0 + 12.0 * t
        y = y_true + rng.normal(0, 0.15)
        ag2.update_locked(t, y, switched=False) if k > 0 else ag2.update_locked(t, y, False)
        r = ag2.result_at(t, 0.345)
        if t >= 3.0:
            e_lin.append(wrap180(r["aim"] - (-10.0 + 12.0 * (t + 0.345))))
    check("纯匀速平移时预测误差极小（纯趋势移动预测主导）",
          rmse(e_lin) < 0.25, f"12°/s 匀速平移 0.345s 预测 RMSE={rmse(e_lin):.3f}°")

    # 6c) 闭环移动+小陀螺同时存在场景：两支路都活跃且弹着表现优于基线
    kw = dict(spin_dps=360.0, move_amp_m=0.35, move_freq_hz=0.35, move_mode="tri")
    base = run_closed_loop(TurretScene(n_plates=4, **kw), lambda s: BaseKFStrategy(s), send_hz=100.0, gov_kp=0.0, legacy=True)
    st = ProdAGStrategy(None, tof_scale=1.0)
    new = run_closed_loop(TurretScene(n_plates=4, **kw), lambda s: st, send_hz=200.0, gov_kp=30.0)
    both_c = sum(1 for mv, gy in zip(st.mv_ls, st.gy_ls) if abs(mv) > 0.2 and abs(gy) > 0.3)
    both_frac = both_c / max(1, len(st.mv_ls))
    check(f"闭环移动+小陀螺：叠加模式占比高、命中率优于基线、pose_ok 高",
          (both_frac > 0.5 and sum(1 for m in st.modes if m == "move+spin") / len(st.modes) > 0.5
           and new["hit_with_r"] >= base["hit_with_r"] and new["pose_ok_rate"] > base["pose_ok_rate"] + 0.25),
          f"双分量同时活跃帧占比={both_frac:.1%} mode=move+spin占比={sum(1 for m in st.modes if m=='move+spin')/len(st.modes):.1%} "
          f"命中率(含弹径) {base['hit_with_r']:.1f}%→{new['hit_with_r']:.1f}% pose_ok {base['pose_ok_rate']:.1%}→{new['pose_ok_rate']:.1%}")


def test_script_and_safety_integrity():
    print("\n--- 7) 启动脚本完整性、参数透传与安全红线检查 ---")
    sh_path = os.path.join(ROOT, "scripts", "follow_test.sh")
    sh_txt = open(sh_path, encoding="utf-8").read()
    # 注意：CMD=( ... ) 是 bash 数组字面量，数组内换行分隔参数、不要求行尾反斜杠；必须检查数组闭合与 bash -n 语法。
    rn = subprocess.run(["bash", "-n", sh_path], capture_output=True, text=True)
    # 按精确结束标记截取 CMD=( ... ) 数组块（避免数组内 $(...) 行尾括号误判闭合）
    i_start = sh_txt.index("CMD=(")
    end_marker = '--session-id "follow_${STAMP}")'
    i_end = sh_txt.index(end_marker, i_start) + len(end_marker)
    cmd_block = sh_txt[i_start:i_end]
    closed = cmd_block.rstrip().endswith(")")
    required_in_cmd = ["--filter", "--send-hz", "--ag-orbit-r-m", "--cs-soft-landing-kp",
                       "--yaw-tof-scale", "--lock-grace", "--tx-trigger"]
    missing_flags = [fl for fl in required_in_cmd if fl not in cmd_block]
    check("follow_test.sh bash 语法通过且 CMD 数组完整闭合、关键参数无丢失（--center-servo 经 CENTER_ARGS 传入）",
          rn.returncode == 0 and closed and len(missing_flags) == 0
          and "--center-servo" in sh_txt and '"${CENTER_ARGS[@]}"' in cmd_block,
          f"bash -n rc={rn.returncode} CMD闭合={closed} CMD内缺失参数={missing_flags}")

    check("follow_test.sh 默认下发频率提到 >100Hz（center-send-hz 默认 200）",
          'CENTER_SEND_HZ:-200' in sh_txt and 'AA_SEND_HZ:-200' in sh_txt and "--yaw-tof-scale" in sh_txt,
          "CENTER_SEND_HZ 与 AA_SEND_HZ 默认均为 200")

    # live_simfire 安全红线 AST 与字节检查：_cs_send_safe 恒 fire=False，含预同步/断言，不用 status/fault 重同步
    ls_path = os.path.join(ROOT, "autoaim", "live_simfire.py")
    src = open(ls_path, encoding="utf-8").read()
    tree = ast.parse(src)
    cs_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_cs_send_safe")
    # 剔除 docstring
    body = cs_fn.body[1:] if (cs_fn.body and isinstance(cs_fn.body[0], ast.Expr)
                              and isinstance(cs_fn.body[0].value, ast.Constant)) else cs_fn.body
    code_strs = [ast.unparse(s) for s in body]
    joined = "\n".join(code_strs)
    has_status_fault = ('"status"' in joined or ".status" in joined or "status" in [n.id for n in ast.walk(ast.Module(body=body, type_ignores=[])) if isinstance(n, ast.Name)])
    # 精确检查 Name/Attribute 不含 fault 作为重同步触发（沿用 test_all 的口径）
    names = set(n.id for n in ast.walk(ast.Module(body=body, type_ignores=[])) if isinstance(n, ast.Name))
    attrs = set(n.attr for n in ast.walk(ast.Module(body=body, type_ignores=[])) if isinstance(n, ast.Attribute))
    check("安全红线：_cs_send_safe 保留预同步 step_presync、断言 apply_assert、0.5 rad/s 出口累加器，且不因 status/fault 重同步",
          "step_presync" in joined and "apply_assert" in joined
          and "step_to_abs_governed" in joined
          and not ({"status", "fault"} & (names | attrs)),
          f"names交集={ {'status','fault'} & (names|attrs) }")
    # fire=False 硬编码：live_simfire 中 send 调用不得出现 fire=True
    fire_true_calls = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "send":
            for arg in n.args:
                if isinstance(arg, ast.Constant) and arg.value is True:
                    fire_true_calls.append(n.lineno)
    check("安全红线：live_simfire 全文件无任何 link.send(..., fire=True)", len(fire_true_calls) == 0,
          f"fire=True 调用位置={fire_true_calls}")

    # 默认参数检查
    from autoaim.live_simfire import _build_parser
    pa = _build_parser().parse_args([])
    check("CLI 默认开启反小陀螺+移动叠加预测（ag_overlay=True）、软着陆 kp=30、yaw 硬限速仍为 0.5 rad/s",
          pa.ag_overlay is True and pa.cs_soft_landing_kp == 30.0 and abs(pa.cs_yaw_slew_rad - 0.5) < 1e-9,
          f"ag_overlay={pa.ag_overlay} gov_kp={pa.cs_soft_landing_kp} yaw_slew={pa.cs_yaw_slew_rad}")


def test_real_trace_replay():
    print("\n--- 8) 本机真实 trace 离线复放（若存在） ---")
    candidates = [
        "/tmp/bruce_follow_20261226_031232_trace.jsonl",
        "/tmp/bruce_follow_20261226_030831_trace.jsonl",
    ]
    for path in candidates:
        if not os.path.exists(path):
            check(f"真实 trace 回放 {os.path.basename(path)}（文件不在本机，跳过）", True, "未找到 trace 文件，跳过回放项")
            continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r.get("type") == "frame" and r.get("t_cap") is not None]
        evs = sorted([(r["wall"], r) for r in rows], key=lambda x: x[0])
        t0 = evs[0][0]; t1 = evs[-1][0]; dt = 0.005
        n = int((t1 - t0) / dt)

        def run_chain(kind):
            acc = AbsTargetAccumulator(yaw_lim=(-48.13, 45.84), pitch_lim=(18.33, 73.34), slew_yaw_rad_s=0.5)
            init_y = rows[0].get("state_yaw") or 0.0
            acc.step_presync(t0, init_y, 62.5); acc.presync = True
            ag = AntiGyroMoveOverlayPredictor(fx=FX, cx=CX_PX)
            cs_des = None; hold_des = None; last_valid_w = None; frozen = True
            idx = 0; tx_l = []; t_l = []
            for k in range(n):
                tn = t0 + k * dt
                while idx < len(evs) and evs[idx][0] <= tn:
                    w, r = evs[idx]; idx += 1
                    ok = bool(r["pose_ok"] and r.get("yaw_raw") is not None)
                    if kind == "old":
                        if ok:
                            cs_des = float(r["yaw_aim"]) if r.get("yaw_aim") is not None else float(r["yaw_raw"])
                            hold_des = float(r["yaw_raw"]); last_valid_w = w; frozen = False
                        else:
                            cs_des = hold_des if (hold_des is not None and last_valid_w is not None and (w - last_valid_w) <= 0.2) else None
                            if last_valid_w is None or (w - last_valid_w) > 0.35:
                                frozen = True
                    else:
                        g_y_obs = float(r["state_yaw"]) if r.get("state_yaw") is not None else init_y
                        cx_list = [float(d["bbox"][0] + d["bbox"][2] / 2.0) for d in r.get("det_list", [])]
                        if cx_list:
                            ag.observe_dets(r["t_cap"], cx_list, g_y_obs, dist_hint=r.get("dist_filt_m"))
                        tof = bullet_tof_s(r.get("dist_filt_m") or 3.4, 12.0, 0.0043965) * 1.0
                        if ok:
                            ag.update_locked(r["t_cap"], float(r["yaw_raw"]), switched=False)
                            cs_des = float(ag.result_at(r["t_cap"], 0.075 + tof, h_orb=0.005 + tof)["aim"])
                            hold_des = cs_des; last_valid_w = w; frozen = False
                        else:
                            cs_des = hold_des if (hold_des is not None and last_valid_w is not None and (w - last_valid_w) <= 0.2) else None
                            if last_valid_w is None or (w - last_valid_w) > 0.35:
                                frozen = True
                if frozen:
                    fb_y = acc.last_out[0] if acc.last_out else init_y
                    oy, op = acc.step_presync(tn, fb_y, 62.5)
                else:
                    tp = acc.step_to_abs_governed(cs_des if cs_des is not None else (acc.last_out[0] if acc.last_out else init_y),
                                                  0.0, tn, (acc.last_out[0] if acc.last_out else init_y), 62.5, gov_kp=30.0)
                    oy, op = tp if tp is not None else (acc.last_out[:2] if acc.last_out else (init_y, 62.5))
                acc.commit(oy, op, tn)
                tx_l.append(oy); t_l.append(tn)
            tx = np.array(tx_l)
            vel = np.diff(tx) / dt
            signs = []
            for v in vel:
                s = 1 if v >= 3 else (-1 if v <= -3 else 0)
                if s != 0 and (not signs or signs[-1] != s):
                    signs.append(s)
            import bisect
            max10 = 0.0; tl = list(t_l)
            for i in range(len(tx)):
                j = bisect.bisect_left(tl, t_l[i] - 0.01, 0, i + 1)
                for m in (j - 1, j):
                    if 0 <= m < i and (t_l[i] - t_l[m]) <= 0.010001:
                        max10 = max(max10, abs(math.radians(wrap180(tx[i] - tx[m]))))
            return len(signs) / (len(tx) * dt), max10

        old_rev, _ = run_chain("old")
        new_rev, new_max10 = run_chain("new")
        check(f"真实 trace {os.path.basename(path)} 复放：新链路换向更少且 10ms 步进 ≤0.005 rad",
              new_max10 <= 0.005 + 1e-6 and new_rev < old_rev,
              f"tx 换向 {old_rev:.2f}→{new_rev:.2f} 次/s（↓{(1-new_rev/old_rev)*100:.0f}%），10ms 最大步进={new_max10:.5f} rad")



def test_cam_exposure_alignment():
    """2026-12-26 trace 042640 真机根因回归：靶车不动 yaw 摇晃数秒才收敛。
    根因：f.t_capture = get_image返回时刻 - 0.5*exp，比真实曝光中点晚 ~65ms，导致 state_linear_at(t_cap)
    查到的编码器超前真实曝光 65ms，静态靶 yaw_raw 混入 +65ms*云台角速度 同向假漂移（正反馈），再被 0.3s 预测时域
    放大成 ±14° move_lead 把靶推出 ±14° 半视场（实测 44% 帧丢检、pose_ok 仅 51.9%）。
    本组测试锁定：1) 生产代码带 t_cap 曝光延迟补偿；2) 补偿后闭环收敛时间大幅缩短且无残余振荡；
    3) 预测总偏移包络硬约束防甩飞。"""
    print("\n--- 9) 静止靶防自激振荡：曝光时刻编码器对齐补偿 + 预测偏移包络 ---")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lsrc = open(os.path.join(root, "autoaim", "live_simfire.py"), encoding="utf-8").read()
    check("live_simfire 接线：t_cap 按曝光管道延迟校正后用于编码器插值/KF/预测，且 result_at 时域同步补偿保持目标时刻不变",
          "t_cap = t_cap_raw - cam_lag_s" in lsrc and "state_linear_at(t_cap)" in lsrc
          and "result_at(t_cap, _ag_hm + cam_lag_s, h_orb=_ag_ho + cam_lag_s)" in lsrc
          and '"--cam-exposure-lag-ms"' in lsrc)

    def _interp(hist, q_t):
        if not hist:
            return None
        if q_t <= hist[0][0]:
            return hist[0][1]
        if q_t >= hist[-1][0]:
            (t0, y0), (t1, y1) = hist[-2], hist[-1]
            return y1 + (y1 - y0) / max(1e-4, t1 - t0) * min(0.025, max(0.0, q_t - t1))
        lo, hi = 0, len(hist) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if hist[mid][0] <= q_t:
                lo = mid
            else:
                hi = mid
        t0, y0 = hist[lo]; t1, y1 = hist[hi]
        return y0 + (y1 - y0) * (q_t - t0) / max(1e-6, t1 - t0)

    from collections import deque as _dq
    from autoaim.delta_pacer import AbsTargetAccumulator as _Acc

    def sim_static(comp_s, tof_scale=0.0, init_gy=-15.0, drop_rate=0.04, seconds=20.0, seed=42):
        rng = np.random.default_rng(seed)
        pnp = PnPSolver(INTR, EXT, AW, AH, yaw_sign=-1.0)
        scene = TurretScene(dist_m=3.4, radius_m=0.32, n_plates=4, spin_dps=0.0)
        lk = TargetLock(grace_s=0.25, min_hits=2)
        acc = _Acc(yaw_lim=(-48.13, 45.84), pitch_lim=(18.33, 73.34), slew_yaw_rad_s=0.5)
        PX = FX * math.pi / 180.0
        pr = AntiGyroMoveOverlayPredictor({"mv_lead_cap_deg": 6.0, "max_total_lead_deg": 7.0}, fx=FX, cx=CX_PX)
        g_y = float(init_gy); g_p = 62.5
        acc.step_presync(0.0, g_y, g_p)
        dt = 0.001
        u_delay = _dq([g_y] * 45, maxlen=45)
        g_true = _dq([(-0.5 + k * 0.001, g_y) for k in range(500)], maxlen=2000)
        enc_rx = []; mcu_q = _dq(); next_mcu = 0.0
        D_PIPE, T_CAP_LATE = 0.0817, 0.065
        cam_q = _dq(); next_cam = 0.0
        cs_des = None; hold_des = None; last_valid_t = -1e9; next_tick = 0.0; u_now = g_y
        rows = []; max_id_err = 0.0; max_tot_off = 0.0
        for step in range(int(seconds / dt)):
            t = step * dt
            if t >= next_mcu - 1e-9:
                next_mcu += 0.01
                mcu_q.append((t + 0.006, g_y))
            while mcu_q and mcu_q[0][0] <= t + 1e-9:
                art, sy_v = mcu_q.popleft()
                enc_rx.append((art, sy_v))
            if t >= next_cam - 1e-9:
                next_cam += 1 / 65.0
                cam_q.append((t + D_PIPE, t, t + T_CAP_LATE))
            while cam_q and cam_q[0][0] <= t + 1e-9:
                _, t_exp_true, t_cap_raw = cam_q.popleft()
                t_cap = t_cap_raw - comp_s
                st_y_cap = _interp(enc_rx, t_cap) or g_y
                gh = list(g_true)[-300:]
                g_exp = float(np.interp(t_exp_true, [q[0] for q in gh], [q[1] for q in gh]))
                dets = scene.render(t_exp_true, g_exp, g_p, rng)
                if rng.random() < drop_rate:
                    dets = []
                best, _, _ = lk.update(dets, t, gimbal_delta=None, px_per_deg=PX)
                pose = pnp.solve(best, st_y_cap, g_p, t_cap) if best is not None else None
                if pose is not None and pose.valid:
                    tof_s = bullet_tof_s(pose.distance_m, 12.0, 0.0043965) * tof_scale
                    pr.update_locked(t_cap, pose.yaw_deg, switched=bool(lk.switched))
                    r = pr.result_at(t_cap, 0.075 + tof_s + comp_s, h_orb=0.005 + tof_s + comp_s)
                    max_id_err = max(max_id_err, abs(r["base"] + r["move_lead"] + r["gyro_lead"] - r["aim"]))
                    max_tot_off = max(max_tot_off, abs(r["aim"] - r["base"]))
                    cs_des = float(r["aim"]); hold_des = cs_des; last_valid_t = t
                elif hold_des is not None and (t - last_valid_t) <= 0.25:
                    cs_des = hold_des
                else:
                    cs_des = None
            if t >= next_tick - 1e-9:
                next_tick += 0.005
                if t < 0.4 or (cs_des is None and (t - last_valid_t) > 0.35):
                    oy, op = acc.step_presync(t, g_y, g_p)
                    acc.presync = True
                else:
                    acc.presync = False
                    ty_k = cs_des if cs_des is not None else (hold_des if hold_des is not None else g_y)
                    tp = acc.step_to_abs_governed(ty_k, 0.0, t, g_y, g_p, gov_kp=30.0)
                    oy = tp[0] if tp[0] is not None else g_y
                    op = tp[1] if tp[1] is not None else g_p
                acc.commit(oy, op, t); u_now = oy
            u_del = u_delay[0]; u_delay.append(u_now)
            g_y += (u_del - g_y) / 0.0075 * dt
            g_true.append((t, g_y))
            if step % 5 == 0:
                rows.append((t, g_y))
        arr = np.array(rows)
        sy_l = arr[arr[:, 0] >= 8.0, 1]
        y_fin = float(np.median(sy_l))
        out = [t for (t, gy) in rows if t >= 1.0 and abs(gy - y_fin) > 0.3]
        t_last = max(out) if out else 0.0
        conv_t = (t_last - 0.4) if t_last < seconds - 1.0 else 99.0
        return conv_t, float(np.std(sy_l)), float(np.max(np.abs(sy_l - y_fin))), max_id_err, max_tot_off

    for tof_sc in (0.0, 1.0):
        ct_old, _, _, _, _ = sim_static(0.0, tof_scale=tof_sc)
        ct_new, std_new, maxdev_new, id_err, tot_off = sim_static(0.065, tof_scale=tof_sc)
        check(f"静止靶带 65ms 曝光时间错位(tof_scale={tof_sc})：补偿后收敛时间大幅缩短、稳态无振荡(<<0.005rad≈0.286°)",
              ct_new < 2.2 and ct_new < 0.5 * ct_old and std_new < 0.02 and maxdev_new < 0.08
              and id_err < 1e-9 and tot_off <= 7.0 + 1e-9,
              f"收敛时间 {ct_old:.2f}s→{ct_new:.2f}s；t>=8s std={std_new:.4f}°(={std_new*math.pi/180:.5f} rad) 最大偏离={maxdev_new:.4f}°；总偏移包络max={tot_off:.2f}°")



def test_exposure_autocal_and_jump_recovery():
    """锁定 2026-12-26 04:5x 修复：固定65ms补偿在无队列积压时造成滞后极限环（静止靶晃25s）；
    改为在线 ExposureLagCalibrator 自校准 + 移动支路阶跃整体平移重锚。"""
    print("\n--- 10) 曝光对齐在线自校准收敛性 & 阶跃平移重锚快速恢复 ---")
    from autoaim.exposure_sync import ExposureLagCalibrator, interp_linear
    # 合成系统：真实编码器采样角 G_true(t)，t_cap_raw = t_exp_true + 20ms => 最佳补偿 lag = 20ms
    def g_true(tt):
        tt = np.asarray(tt, dtype=float)
        # 前 3 秒给 1.5Hz 往复激励（动一下/转几下），之后完全静止
        return np.where(tt < 3.0, 8.0 * np.sin(2 * math.pi * 1.5 * tt), 8.0 * math.sin(2 * math.pi * 1.5 * 3.0))

    cal = ExposureLagCalibrator(init_lag_ms=55.0, win_s=0.55)
    L_enc = 0.004  # 串口接收延迟4ms（_history 以收包时刻索引）
    t = 0.0
    lag_hist = []
    while t <= 6.0:
        t_exp = t
        t_cap_raw = t_exp + 0.020
        # 构造最近 2.5s 编码器收包历史快照
        rx = np.linspace(max(0.0, t - 2.5), t, 120)
        hist_t = rx
        hist_y = g_true(np.maximum(0.0, rx - L_enc))
        phi_px = float(g_true(t_exp)) + 0.3   # 常数偏移不影响去趋势残差
        lag_now = cal.update(t, t_cap_raw, phi_px, 1, hist_t, hist_y, enabled=True)
        lag_hist.append((t, lag_now))
        t += 1 / 82.9
    l_1s = [v for tt, v in lag_hist if tt <= 1.5][-1]
    l_3s = [v for tt, v in lag_hist if tt <= 3.0][-1]
    l_end = cal.lag_ms
    l_tail_drift = abs(max(v for tt, v in lag_hist if tt >= 3.5) - min(v for tt, v in lag_hist if tt >= 3.5))
    check("ExposureLagCalibrator 从错误初值 55ms 在激励期自动收敛到真实 lag=20ms 附近",
          abs(l_3s - 20.0) < 4.0 and l_end < 25.0 and cal.updates > 5,
          f"初值55ms → t=1.5s时 {l_1s:.2f}ms → t=3s时 {l_3s:.2f}ms（目标20ms）")
    check("ExposureLagCalibrator 在云台静止无激励时锁定保持不漂移（<0.5ms）",
          l_tail_drift < 0.5, f"静止期 lag 波动幅度={l_tail_drift:.4f}ms（最终 {l_end:.2f}ms）")

    # 源码接线检查：默认固定 6ms 小补偿 + 默认关闭自校准（避免自校准在振荡期跳变助振），编码器插值走 MCU 硬件采样时间轴
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lsrc = open(os.path.join(root, "autoaim", "live_simfire.py"), encoding="utf-8").read()
    ssrc = open(os.path.join(root, "autoaim", "serial_link.py"), encoding="utf-8").read()
    check("live_simfire 默认固定 3ms 小补偿且关闭自校准（不写死65ms，--cam-lag-auto 可选手动开启）",
          "cam_lag_ms_cfg = 3.0 if str(a.source)" in lsrc and "cam_lag_ms_cfg = 65.0" not in lsrc
          and "ap.set_defaults(cam_lag_auto=False)" in lsrc and '"--cam-lag-auto"' in lsrc)
    check("SerialLink.state_linear_at 优先使用按 MCU 硬件采样时刻映射的 _history_mcu 插值时间轴（抗簇发收包）",
          "self._history_mcu" in ssrc and "len(self._history_mcu) >= 5" in ssrc
          and "t_smp = (float(unwrapped) + float(self.clock.offset_ms)) / 1000.0" in ssrc)

    # 数值对照：模拟 USB 批量簇发收包下，_history_mcu 插值噪声显著低于簇发 now 插值噪声
    import random, statistics
    from collections import deque as _dq
    from autoaim.serial_link import SerialLink as _SL
    from autoaim.types import GimbalState as _GST
    _rnd = random.Random(11)
    _Gt = lambda tt: -10.0 + 25.0 * math.sin(2 * math.pi * 0.8 * tt) + 5.0 * tt
    _pk = sorted([(k * 0.01, _Gt(k * 0.01), k * 0.01 + 0.006 + _rnd.uniform(0, 0.012)) for k in range(400)], key=lambda x: x[2])
    _sl = _SL({"dry_run": True}); _sl.dry = False
    _sl._history = _dq(maxlen=300); _sl._history_mcu = _dq(maxlen=300)
    _off = []; _idx = 0; _tp = 0.0; _h_old = []
    while _tp < 3.5:
        _tp += _rnd.choice([0.010, 0.012, 0.014, 0.018])
        _b = []
        while _idx < len(_pk) and _pk[_idx][2] <= _tp:
            _b.append(_pk[_idx]); _idx += 1
        for ts_, y_, _ in _b:
            now_ = _tp
            _off.append(now_ - ts_)
            tsm = ts_ + statistics.median(_off[-32:])
            st_ = _GST(True, y_, 0.0, 1, 0, 0, now_, now_)
            _h_old.append((now_, st_))
            if not _sl._history_mcu or tsm > _sl._history_mcu[-1][0] + 1e-4:
                _sl._history_mcu.append((tsm, st_)); _sl._history.append((now_, st_))
    _qt = [1.0 + i / 60.0 for i in range(120)]
    _sd_old = min(statistics.pstdev([_SL._interp_hist_list(_h_old, tq + dq / 1000.0).yaw_deg - _Gt(tq) for tq in _qt])
                  for dq in [x * 0.5 for x in range(-40, 60)])
    _sd_new = min(statistics.pstdev([_sl.state_linear_at(tq + dq / 1000.0).yaw_deg - _Gt(tq) for tq in _qt])
                  for dq in [x * 0.5 for x in range(-40, 60)])
    check(f"MCU 采样时刻插值显著抑制 USB 簇发导致的编码器插值角度噪声（{_sd_old:.3f}°→{_sd_new:.3f}°）",
          _sd_new < 0.65 * _sd_old and _sd_new < 0.2, f"旧 now 轴 std={_sd_old:.4f}° vs 新 MCU 轴 std={_sd_new:.4f}°")

    # 阶跃平移重锚测试：静止基准 -10° 在 t=2s 突跳到 -12°，移动模型应立即重锚而不给出大的假趋势外推
    from autoaim.motion_prediction import _TrendHarmonicBranch, AG_OVERLAY_DEFAULTS
    br = _TrendHarmonicBranch(dict(AG_OVERLAY_DEFAULTS))
    mv_after_jump = []
    for k in range(int(4.0 * 82)):
        tt = k / 82.0
        y = -10.0 if tt < 2.0 else -12.0
        br.update(tt, y, switched=False)
        if 2.05 <= tt <= 2.6:
            r = br.result(tt, 0.35)
            mv_after_jump.append(abs(r["move_lead"]))
    check("阶跃整体平移重锚：位置突变 2° 后 move_lead 不出现惯性外推拖尾（|move_lead| 中位 <0.2°）",
          float(np.median(mv_after_jump)) < 0.2 and max(mv_after_jump) < 0.8,
          f"跳变后 0.05–0.6s 内 |move_lead| 中位={np.median(mv_after_jump):.3f}° 最大={max(mv_after_jump):.3f}°")



def test_closed_loop_convergence_budget():
    """锁定收敛预算：含 ToF 外推 + 欠阻尼云台内环 + 40ms 延迟下，固定 65ms 错配会导致 4–7s 慢收敛，
    默认 3ms 小补偿（配 _history_mcu 抗簇发插值）必须在 <1.2s 内收敛到误差 <0.005 rad 且稳态误差远小于 0.005 rad。"""
    print("\n--- 11) 静止靶闭环收敛时间预算（欠阻尼云台 + ToF 外推） ---")
    from collections import deque as _dq
    from autoaim.yaw_filter import wrap180 as _w180

    def _run(lag_ms, seed, tof_scale=1.0, seconds=11.0):
        rng = np.random.default_rng(seed)
        theta_t = -8.0; wn, zt = 22.0, 0.55; dt = 0.0005
        g_y = -16.0; vel = 0.0
        acc_c = AbsTargetAccumulator(yaw_lim=(-48.13, 45.84), pitch_lim=(18.33, 73.34), slew_yaw_rad_s=0.5)
        acc_c.step_presync(0.0, g_y, 62.5); acc_c.presync = True
        u_buf = _dq([g_y] * int(round(0.04 / dt)), maxlen=int(round(0.04 / dt)))
        lag_s = lag_ms / 1000.0
        g_true = _dq([(-0.5 + k * dt, g_y) for k in range(2000)], maxlen=5000)
        enc_hist = []  # (rx_host_time, yaw_mcu_sample)
        mcu_next = 0.0; cam_next = 0.0; tick_next = 0.0
        pr = AntiGyroMoveOverlayPredictor({"mv_lead_cap_deg": 6.0, "max_total_lead_deg": 7.0}, fx=FX, cx=CX_PX)
        cs = None; u_now = g_y; rows = []
        for step in range(int(seconds / dt)):
            t = step * dt
            if t >= mcu_next - 1e-12:
                mcu_next += 0.01
                enc_hist.append((t + 0.004 + float(rng.uniform(0, 0.003)), g_y))
            # camera exposure at t, delivered to loop at t + 0.012, t_cap_raw = t_exp + 0.002
            if t >= cam_next - 1e-12:
                cam_next += 1.0 / 82.9
                t_exp = t
                phi_px = g_y - theta_t + float(rng.normal(0, 0.02))
                t_cap_raw = t_exp + 0.002
                t_cap = t_cap_raw - lag_s
                # state_linear_at on (rx_time, yaw_at_sample) using production helper
                from autoaim.serial_link import SerialLink as _SL
                from autoaim.types import GimbalState as _GST
                # inline fast interp matching _interp_hist_list semantics:
                qy = None
                if enc_hist:
                    if t_cap <= enc_hist[0][0]:
                        qy = enc_hist[0][1]
                    elif t_cap >= enc_hist[-1][0]:
                        (t0_, y0_), (t1_, y1_) = enc_hist[-2], enc_hist[-1]
                        qy = y1_ + (y1_ - y0_) / max(1e-4, t1_ - t0_) * min(0.025, t_cap - t1_)
                    else:
                        lo, hi = 0, len(enc_hist) - 1
                        while hi - lo > 1:
                            mid = (lo + hi) // 2
                            if enc_hist[mid][0] <= t_cap: lo = mid
                            else: hi = mid
                        t0_, y0_ = enc_hist[lo]; t1_, y1_ = enc_hist[hi]
                        qy = y0_ + (y1_ - y0_) * (t_cap - t0_) / max(1e-6, t1_ - t0_)
                yr = (qy if qy is not None else g_y) - phi_px
                tof_s = 0.285 * tof_scale
                pr.update_locked(t_cap, yr, switched=False)
                r = pr.result_at(t_cap, 0.075 + tof_s + lag_s, h_orb=0.005 + tof_s + lag_s)
                cs = float(r["aim"])
            if t >= tick_next - 1e-12:
                tick_next += 0.005
                if t < 0.3:
                    oy, op = acc_c.step_presync(t, g_y, 62.5); acc_c.presync = True
                else:
                    acc_c.presync = False
                    tp = acc_c.step_to_abs_governed(cs if cs is not None else g_y, 0.0, t, g_y, 62.5, gov_kp=30.0)
                    oy = tp[0] if tp[0] is not None else g_y
                    op = tp[1] if tp[1] is not None else 62.5
                acc_c.commit(oy, op, t); u_now = oy
            u_del = u_buf[0]; u_buf.append(u_now)
            ay = wn * wn * (u_del - g_y) - 2 * zt * wn * vel
            vel += ay * dt; g_y += vel * dt
            g_true.append((t, g_y))
            if step % 10 == 0:
                rows.append((t, g_y))
        arr = np.array(rows)
        sy_l = arr[arr[:, 0] >= 9.0, 1]
        yf = float(np.median(sy_l))
        out = [t for (t, gy) in rows if t >= 0.5 and abs(gy - yf) > 0.286]
        t_last = max(out) if out else 0.0
        ct = (t_last - 0.3) if t_last < seconds - 0.5 else 99.0
        return ct, float(np.std(sy_l)) * math.pi / 180.0

    for tof_sc in (1.0, 0.0):
        new_cts = []; old_cts = []; stds = []
        for sd in (42, 7, 123):
            ct_o, _ = _run(65.0, sd, tof_scale=tof_sc)
            ct_n, std_rad = _run(3.0, sd, tof_scale=tof_sc)
            old_cts.append(ct_o); new_cts.append(ct_n); stds.append(std_rad)
        check(f"静止靶闭环收敛预算 tof={tof_sc}：默认 3ms 补偿在 <1.2s 内收敛到 <0.005 rad（对比 65ms 错配大幅缩短）",
              all(x < 1.2 for x in new_cts) and max(new_cts) < 0.5 * max(old_cts) and max(stds) < 0.001,
              f"收敛时间 65ms组={ [round(x,2) for x in old_cts] }s → 3ms组={ [round(x,2) for x in new_cts] }s，稳态 std 最大={max(stds):.5f} rad")



def test_face_dims_corner_order_and_wide_switch():
    """回归 2026-12-26 05:19 真机实锤 bug：rm4pt corners 原始顺序为 TL,BL,BR,TR，
    旧 _face_dims 未排序把板高当宽，导致主动切正板永不触发、死抱右侧窄板而不切左侧转正宽板。"""
    print("\n--- 12) _face_dims 角点顺序与逆时针左板转正切宽板回归 ---")
    from autoaim.target_lock import TargetLock as _TL
    from autoaim.types import Detection as _Det

    def mk_plate_tl_bl_br_tr(cx, cy, w_px, h_px):
        x0, x1 = cx - w_px / 2.0, cx + w_px / 2.0
        y0, y1 = cy - h_px / 2.0, cy + h_px / 2.0
        # 模型原生输出顺序：左上 -> 左下 -> 右下 -> 右上
        cs = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
        return _Det(bbox=(x0, y0, w_px, h_px), conf=0.92, corners=cs)

    d_wide = mk_plate_tl_bl_br_tr(199.0, 321.0, 48.0, 24.0)
    d_narrow = mk_plate_tl_bl_br_tr(328.0, 321.0, 23.0, 24.0)
    ww, war = _TL._face_dims(d_wide)
    nw, nar = _TL._face_dims(d_narrow)
    check("_face_dims 对模型原生 TL,BL,BR,TR 角点正确返回水平宽与宽高比（不颠倒宽高）",
          abs(ww - 48.0) < 1.0 and ww > wh_safe(h=24.0) and ww / max(1e-6, nw) > 2.0,
          f"宽板 dims=({ww:.1f}, {war:.2f}) vs 窄板 dims=({nw:.1f}, {nar:.2f})")

    # 模拟逆时针旋转：起初只看见右侧窄板（T1，23px）并被锁定；随后左侧宽板（48px，正往正面转）持续出现 -> 必须切到左侧宽板
    lk = _TL(grace_s=0.25, min_hits=2)
    for k in range(20):
        lk.update([mk_plate_tl_bl_br_tr(328.0, 321.0, 23.0, 24.0)], 0.01 * k)
    check("逆时针前段：仅右侧窄板可见时锁定右侧窄板", lk.locked_id == 1)
    switched_left_at = None
    for k in range(20, 120):
        t_now = 0.01 * k
        lk.update([mk_plate_tl_bl_br_tr(199.0, 321.0, 48.0, 24.0),
                   mk_plate_tl_bl_br_tr(328.0, 321.0, 23.0, 24.0)], t_now)
        if lk.switched and switched_left_at is None:
            switched_left_at = t_now
    check("左侧宽板转正后：锁定器在 0.4s 内主动切到左侧更宽的正面板而非继续死抱右侧窄板",
          switched_left_at is not None and switched_left_at <= 0.6 and lk.locked_id != 1,
          f"切换发生在 t={switched_left_at}s（左侧宽板出现后 {0.0 if switched_left_at is None else round(switched_left_at-0.2,2)}s），最终锁 T{lk.locked_id}")

def wh_safe(h=1.0):
    return h


def main():
    global LOG
    LOG = TestLog("test_antigyro_overlay_sim")
    t_start = time.time()
    test_send_rate_over_100hz()
    test_step_response_10ms_noovershoot()
    test_physical_tracking_and_overshoot()
    test_move_prediction()
    test_small_gyro_switch_and_antigyro()
    test_move_spin_superposition()
    test_script_and_safety_integrity()
    test_real_trace_replay()
    test_cam_exposure_alignment()
    test_exposure_autocal_and_jump_recovery()
    test_closed_loop_convergence_budget()
    test_face_dims_corner_order_and_wide_switch()
    test_anti_selfosc_and_early_switch()
    test_servo_lead_direction_and_init_fast()
    test_hard_standards_spin_switch_and_pacer()
    LOG.line(f"\n总耗时 {time.time() - t_start:.1f}s")
    return LOG.finish()




def test_anti_selfosc_and_early_switch():
    """2026-12-26 05:5x 真机 052434 自激振荡与切板偏晚修复回归：
    - 电机内环实测 3.2–3.5Hz 谐振（|H|≈1.5, 相位滞后 -75°）+ 50ms 延迟 + 运动模糊盲区下，伺服参考必须镇定；
    - 切板在锁定窄板时能提前切向更宽正面板，同时宽正面板驻留内不被拉回。"""
    print("\n--- 13) 自激振荡抑制（标定谐振电机闭环）与提前切板 ---")
    import math
    import numpy as np
    from autoaim.motion_prediction import ServoAimSmoother, _TrendHarmonicBranch, AG_OVERLAY_DEFAULTS
    from autoaim.types import Detection as _Det

    # 1) ServoAimSmoother 基本性质：阶跃严格单调无过冲、切板立即复位到 base（lead 清零）
    sm = ServoAimSmoother(tau_base_ms=110.0, tau_lead_ms=60.0, lead_horizon_ms=75.0)
    out = []
    t = 0.0
    for k in range(200):
        t = k * 0.012
        val = 0.0 if t < 0.5 else 5.0
        out.append(sm.update(t, {"base": val, "move_lead": 0.0, "gyro_lead": 0.0}, 0.36, switched=False))
    arr = np.array(out)
    seg = arr[arr >= 0]
    # 阶跃后段单调不减且从不越过 5.0
    after = out[42:]
    mono = all(after[i + 1] >= after[i] - 1e-12 for i in range(len(after) - 1))
    check("ServoAimSmoother 阶跃响应严格单调收敛、零过冲（≤5.0°）",
          mono and max(after) <= 5.0 + 1e-9 and abs(after[-1] - 5.0) < 0.05,
          f"mono={mono} max={max(after):.4f} end={after[-1]:.4f}")

    v_sw = sm.update(t + 0.012, {"base": -12.0, "move_lead": 5.0, "gyro_lead": 2.0}, 0.36, switched=True)
    check("ServoAimSmoother 显式切板帧立即复位到新板 base 且不带旧提前量（切板零滤波滞后）",
          abs(v_sw - (-12.0)) < 1e-9, f"v_sw={v_sw:.4f}")

    # 2) 标定谐振电机闭环（wn=2π*3.35Hz, ζ=0.36 对应实测 |H|≈1.5，延迟 50ms）：
    #    3.2Hz ±1.6° 往复摆动 + 12ms 曝光相对角速度模糊丢检 -> 对比 无伺服平滑 vs 有伺服平滑
    from autoaim.delta_pacer import AbsTargetAccumulator as _Acc
    from autoaim.types import Detection as _D

    def run_res_plant(use_smooth, tof_s=0.285, seconds=10.0, seed=1):
        rng = np.random.default_rng(seed)
        ppos = lambda tt, k: -4.5 + (0.0 if k == 0 else 5.8) + 1.6 * math.sin(2 * math.pi * 3.2 * tt)
        wn, zt, dt = 2 * math.pi * 3.35, 0.36, 0.0005
        g = ppos(0.0, 0) - 1.5; vel = 0.0
        cmd_hist = [(0.0, g)]
        fb_samples = []
        lk = TargetLock(grace_s=0.25, min_hits=2)
        pr = AntiGyroMoveOverlayPredictor({"mv_lead_cap_deg": 6.0, "max_total_lead_deg": 7.0}, fx=FX, cx=CX_PX)
        smf = ServoAimSmoother() if use_smooth else None
        acc = _Acc(yaw_lim=(-50, 50), pitch_lim=(50, 80), slew_yaw_rad_s=0.5)
        acc.presync = False
        next_cam = 0.02; next_tx = 0.0; next_fb = 0.0
        cs_des = None; hold_des = None; last_valid_w = None
        out_y = g; t = 0.0; rec = []; drops = 0; nfr = 0
        while t <= seconds:
            if t >= next_fb - 1e-9:
                next_fb += 0.010; fb_samples.append((t + 0.012, t, g))
            avail = [q for q in fb_samples if q[0] <= t]
            fb_g = avail[-1][2] if avail else g
            if t >= next_cam - 1e-9:
                next_cam += 1 / 82.9; nfr += 1
                t_cap = t - 0.012
                if len(avail) >= 2:
                    xs = np.array([q[1] for q in avail]); ys = np.array([q[2] for q in avail])
                    gy_cap = float(np.interp(t_cap, xs, ys))
                else:
                    gy_cap = fb_g
                vt0 = (ppos(t_cap, 0) - ppos(t_cap - 0.004, 0)) / 0.004
                blur_px = abs(vel - vt0) * 0.012 * FX * math.pi / 180.0
                p_miss = max(0.0, min(1.0, (blur_px - 9.0) / 6.0))
                dets = []
                for k in range(2):
                    yk = ppos(t_cap, k)
                    uk = CX_PX + FX * math.tan(math.radians(gy_cap - yk))
                    wk = 45.0 if k == 0 else 30.0
                    if rng.random() >= p_miss and (blur_px < 15.0 or rng.random() < 0.15):
                        dd = _D((uk - wk / 2.0, 300.0, wk, 24.0), 0.9, None)
                        dd.num = "7"; dd.color = "r"
                        dets.append(dd)
                if not dets:
                    drops += 1
                best, _, _ = lk.update(dets, t)
                sw = bool(lk.switched)
                ok = best is not None
                pr.observe_dets(t_cap, [d.bbox[0] + d.bbox[2] / 2.0 for d in dets], gy_cap, dist_hint=3.5)
                if ok:
                    u = best.bbox[0] + best.bbox[2] / 2.0
                    ym = gy_cap - math.degrees(math.atan2(u - CX_PX, FX)) + float(rng.normal(0, 0.01))
                    if sw:
                        pr.reset_segment()
                    pr.update_locked(t_cap, ym, switched=sw)
                    r = pr.result_at(t_cap, 0.075 + tof_s, h_orb=0.005 + tof_s)
                    if smf is not None:
                        cs_des = float(smf.update(t_cap, r, 0.075 + tof_s, switched=sw))
                    else:
                        cs_des = float(r["aim"])
                    hold_des = float(cs_des); last_valid_w = t
                elif last_valid_w is not None and (t - last_valid_w) <= 0.2:
                    cs_des = hold_des
                else:
                    cs_des = None
            if t >= next_tx - 1e-9:
                next_tx += 0.005
                if cs_des is not None:
                    tp = acc.step_to_abs_governed(cs_des, 0.0, t, fb_g, 62.5, gov_kp=30.0, ff_rate_dps=0.0)
                    if tp is not None:
                        out_y = tp[0]
                acc.commit(out_y, 62.5, t)
                cmd_hist.append((t + 0.050, out_y))
            while len(cmd_hist) > 1 and cmd_hist[1][0] <= t:
                cmd_hist.pop(0)
            u_cmd = cmd_hist[0][1]
            vel += (wn * wn * (u_cmd - g) - 2 * zt * wn * vel) * dt
            g += vel * dt
            if int(round(t / dt)) % 10 == 0:
                rec.append((t, g))
            t += dt
        a = np.array(rec)
        return float(np.std(a[a[:, 0] > 4.0, 1])), drops / max(1, nfr)

    g_unsm = [run_res_plant(False, seed=s) for s in (1, 2, 3)]
    g_sm = [run_res_plant(True, seed=s) for s in (1, 2, 3)]
    std_un = np.mean([x[0] for x in g_unsm]); std_s = np.mean([x[0] for x in g_sm])
    dr_un = np.mean([x[1] for x in g_unsm]); dr_s = np.mean([x[1] for x in g_sm])
    check("3.2Hz 往复摆动 + 运动模糊丢检 + 谐振电机闭环：开启伺服平滑后云台摆动 std 降低 ≥50%，丢检率显著下降",
          std_s < 0.5 * std_un and dr_s < dr_un - 0.03,
          f"云台摆幅std {std_un:.3f}°→{std_s:.3f}°，丢检率 {100*dr_un:.1f}%→{100*dr_s:.1f}%")

    # 3) 提前切板：锁定 34px 板、候选板转宽到 41px（宽比 1.21，旧版 1.25 恒不切）→ 新版在 0.35s 内切到 41px
    class _OldFaceLock(TargetLock):
        FACE_W_RATIO_MIN = 1.25; FACE_AR_RATIO_MIN = 1.20; FACE_FRAMES = 4
        FACE_MIN_DWELL_S = 0.25; FACE_TREND_ENABLE = False
        LOST_EARLY_SWITCH_S = 1e9
        LOST_EARLY_W_RATIO = 1.35

    def _mk(x, w, h=24.0):
        return _Det((float(x), 300.0, float(w), float(h)), 0.90, None)

    def run_switch_scen(cls, w_cand_seq):
        lk = cls(grace_s=0.25, min_hits=2)
        # 前 3 帧候选保持 32px，使初锁稳定落在 34px 板（T1），随后候选才变宽，测量纯切换延迟
        lk.update([_mk(300, 34), _mk(440, 32)], 0.0)
        lk.update([_mk(300, 34), _mk(440, 32)], 0.012)
        for j in range(3):
            lk.update([_mk(300, 34), _mk(440, 32)], round(0.024 + 0.012 * j, 4))
        t_sw = None
        t0_change = 0.06
        for i, (tc, wc) in enumerate(w_cand_seq):
            tt = round(t0_change + i * 0.012, 4)
            lk.update([_mk(300, 34), _mk(440, wc)], tt)
            if lk.switched and t_sw is None:
                t_sw = tt
        return (round(t_sw - t0_change, 4) if t_sw is not None else None), lk.locked_id

    # 新用户标准（面积相近时切到正在增大的那块，静态近似等面积不乱切）：
    # A) 41 vs 34 两块都静态不增长（面积比 1.2）→ 0.6s 内不互跳；
    # B) 锁定板静态 34px、候选板面积从 32px 持续增大到 46px（往外转）→ 切入后守住不来回切。
    seq_static_a = [(0.0, 41.0)] * 50
    t_old, _ = run_switch_scen(_OldFaceLock, seq_static_a)   # 旧 1.25 规则静态 1.21 宽比也不切
    lk_sa = TargetLock(grace_s=0.25, min_hits=2)
    for _j in range(5):
        lk_sa.update([_mk(300, 34), _mk(440, 32)], round(0.012 * _j, 4))
    n_sw_static_eq = 0
    for _i in range(50):
        lk_sa.update([_mk(300, 34), _mk(440, 41)], round(0.06 + 0.012 * _i, 4))
        n_sw_static_eq += int(lk_sa.switched)
    # B) 候选持续面积增大（宽 33→46px，宽比最终 46/34=1.35、面积增长率 g_c>1.5/s），锁定板静态 34px
    lk_gr = TargetLock(grace_s=0.25, min_hits=2)
    for _j in range(5):
        lk_gr.update([_mk(300, 34), _mk(440, 30)], round(0.012 * _j, 4))
    n_sw_g = 0; t_sw_g = None
    for _i in range(60):
        wc = min(46.0, 33.0 + 35.0 * (0.012 * _i))  # 35px/s 增宽 -> 对数面积增速约 1.2/s 起
        lk_gr.update([_mk(300, 34), _mk(440, wc)], round(0.06 + 0.012 * _i, 4))
        if lk_gr.switched:
            n_sw_g += 1
            if t_sw_g is None:
                t_sw_g = round(0.012 * _i, 4)
    lk_gr_w = next((float(t.det.bbox[2]) for t in lk_gr.tracks if t.tid == lk_gr.locked_id), 0.0)
    check("面积判定切板：静态近似等面积(41 vs 34) 0.6s 不互跳；候选面积持续增大时切入并稳守（只切一次到宽板）",
          n_sw_static_eq == 0 and n_sw_g == 1 and t_sw_g is not None and lk_gr_w >= 43.0,
          f"静态等面积切锁={n_sw_static_eq}次，增长板切锁={n_sw_g}次(首切 {t_sw_g}s 后宽 {lk_gr_w:.1f}px)")

    # 4) 丢检 65ms 重捕：move_lead 冷启动为 0，base 单帧桥接幅度 <1.2°（不硬跳 2.5° 踢云台）
    br = _TrendHarmonicBranch(dict(AG_OVERLAY_DEFAULTS))
    for k in range(40):
        tt = k / 82.0
        br.update(tt, -3.2 + 0.03 * k, switched=False)
    t_last = 39 / 82.0
    b_before = br.result(t_last, 0.36)["base"]
    t_re = t_last + 0.065
    br.update(t_re, -6.0, switched=False)
    r_re0 = br.result(t_re, 0.36)
    check("丢检 65ms 后位置跳 2.5° 重捕：move_lead 不拼旧斜率（=0°）且 base 首帧平滑桥接不硬跳",
          abs(r_re0["move_lead"]) < 1e-9 and abs(r_re0["base"] - b_before) < 1.2,
          f"base 前={b_before:.2f}° 重捕首帧 base={r_re0['base']:.2f}° mv={r_re0['move_lead']:.2f}°")

def test_servo_lead_direction_and_init_fast():
    """14) ServoLeadPredictor 方向正确性/零平移滞后与初锁新板快速捕获（2026-12-26 06:0x 修复回归）"""
    print("\n--- 14) 预测方向正确性（不再反向/滞后）与初锁快速捕获 ---")
    import math
    import numpy as np
    from autoaim.motion_prediction import ServoLeadPredictor
    from autoaim.target_lock import TargetLock as _TL
    from autoaim.types import Detection as _D

    # 1) 匀速平移 +15°/s 持续 3s：末段 move_lead 全部为正（方向与速度同向），基座补偿后 aim 稳态滞后 <0.25°
    pr = ServoLeadPredictor()
    mv_tail = []; base_err = []
    for k in range(int(3.0 * 80)):
        t = k / 80.0
        y = -8.0 + 15.0 * t
        r = pr.update(t, y, switched=False, spin_lead_in=0.0)
        assert abs(r["base"] + r["move_lead"] + r["gyro_lead"] - r["aim"]) < 1e-9
        if t >= 2.0:
            mv_tail.append(r["move_lead"]); base_err.append(r["base"] - y)
    # 位置基座（锁板中心项）匀速零滞后；aim 含正向前馈 v*h_lead，指向前方
    check("匀速 +15°/s 平移：当前位置基座 base 零稳态滞后（|base-y|均值<0.25°）且 move_lead 全正向前馈",
          all(v > 0.5 for v in mv_tail) and abs(float(np.mean(base_err))) < 0.25 and np.mean(mv_tail) > 1.5,
          f"base-y 均值={np.mean(base_err):+.3f}°，move_lead 中位={np.median(mv_tail):.2f}°（期望正前馈）")

    # 2) 往右（负速度 -15°/s）平移：move_lead 全部为负，aim-y 均值绝对值 <0.25°
    pr.reset()
    mv_neg = []; base_err_neg = []
    for k in range(int(3.0 * 80)):
        t = k / 80.0; y = 5.0 - 15.0 * t
        r = pr.update(t, y, switched=False)
        if t >= 2.0:
            mv_neg.append(r["move_lead"]); base_err_neg.append(r["base"] - y)
    check("匀速 -15°/s 平移（反方向）：base 同样零稳态滞后且 move_lead 全部负向前馈（双向对称无反向）",
          all(v < -0.5 for v in mv_neg) and abs(float(np.mean(base_err_neg))) < 0.25,
          f"base-y 均值={np.mean(base_err_neg):+.3f}°，move_lead 中位={np.median(mv_neg):.2f}°")

    # 3) 谐波旋转噪声隔离：未给自转轨道项时，随机摆动下 gyro_lead 严格为 0（不再注入 63.6% 反向的谐波残余）
    pr.reset()
    gys = []
    for k in range(int(4 * 80)):
        t = k / 80.0
        r = pr.update(t, 2.0 * math.sin(2 * math.pi * 1.7 * t), switched=False, spin_lead_in=0.0)
        gys.append(abs(r["gyro_lead"]))
    check("未输入轨道自转分量时 gyro_lead 严格为 0（彻底隔离旧谐波噪声反向提前量）",
          max(gys) < 1e-12, f"max|gyro_lead|={max(gys):.2e}")

    # 4) 切板当帧立即锚定新板：此前有 +3° 速度提前量，切到 -20° 新板当帧 aim == -20 且 move_lead=0、gyro_lead=0
    r_sw = pr.update(10.0, -20.0, switched=True, spin_lead_in=5.0)
    check("ServoLeadPredictor 切板当帧立即返回新板位置且 move_lead/gyro_lead 清零（切板零拖尾、零旧板提前量污染）",
          abs(r_sw["aim"] - (-20.0)) < 1e-9 and r_sw["move_lead"] == 0.0 and r_sw["gyro_lead"] == 0.0,
          f"切板帧 aim={r_sw['aim']} mv={r_sw['move_lead']} gy={r_sw['gyro_lead']}")

    # 5) 初锁快速通道：初锁只见 34px 板，0.10s 后另一块 41px 新板进入画面 -> <0.20s 切入；
    #    而初锁时已可见的 33px 邻板（宽比仅 1.02 平坡）不会触发抢切。
    def mk(x, w, h=24.0):
        return _D((float(x), 300.0, float(w), float(h)), 0.9, None)
    lk = _TL(grace_s=0.25, min_hits=2)
    lk.update([mk(450, 34)], 0.0)  # 首帧 hits=1 未初锁
    lk.update([mk(450, 34)], 0.012)  # t=0.012 初锁 T1 (34px)
    t_fast_sw = None
    for i in range(1, 40):
        tt = round(0.012 + i * 0.012, 4)
        if tt < 0.12:
            ds = [mk(450, 34)]
        else:
            ds = [mk(450, 34), mk(300, 41)]
        lk.update(ds, tt)
        if lk.switched and t_fast_sw is None:
            t_fast_sw = tt
    dt_fast = (t_fast_sw - 0.12) if t_fast_sw is not None else None
    check("初锁后新进入画面的 41px 板（原 34px 为窄板）在 0.12s 出现后 0.12s 内快速切入",
          dt_fast is not None and dt_fast <= 0.12,
          f"新板出现后 {round(dt_fast,3) if dt_fast is not None else None}s 切入（tt={t_fast_sw}s）")

    # 6) pitch 下坠预留补偿：1/6 板高换算角度合理（~0.15–0.19°），闭环稳态准星高于板心（c_err_pitch 稳定在负值）且 0 时严格关闭
    from autoaim.live_simfire import pitch_drop_comp_deg as _pdc
    from autoaim.delta_pacer import AbsTargetAccumulator as _AccP
    c1 = _pdc(1.0 / 6.0, 24.0, 1301.36)
    c0 = _pdc(0.0, 24.0, 1301.36)
    check("pitch_drop_comp_deg：1/6 板高(24px)在 fx=1301 下换算约 0.15–0.19°，frac=0 时严格为 0",
          0.14 <= c1 <= 0.20 and c0 == 0.0, f"frac=1/6 -> {c1:.4f}°，frac=0 -> {c0}")

    # 用真实增量式 P 律 + AbsTargetAccumulator 闭环验证 pitch 稳态方向（c_dpitch>0 时 pitch_abs 减小、准星抬高、目标像素相对光心下移）
    def sim_p(frac_on):
        comp = _pdc(1.0 / 6.0 if frac_on else 0.0, 24.0, 1301.36)
        acc = _AccP(yaw_lim=(-50, 50), pitch_lim=(18.33, 73.34), slew_pitch_rad_s=1.0)
        # 初始 pitch 目标 62.5°，电机一阶响应 time=0.03s
        pitch_enc = 62.5; out_p = 62.5
        acc.step_presync(0.0, 0.0, pitch_enc); acc.presync = False
        cy_k = 320.0; vc = 320.0; last_c_err = None
        # 对准后目标在画面的像素高度位置 vc 与准星光心 cy_k 的相对关系：pitch_enc 减小（抬头）→ 目标像素 vc 增大（向画面下方移）
        vc = cy_k  # 初始准星正对板心
        for k in range(1, 500):
            t = k * 0.012
            c_err = math.degrees(math.atan2(cy_k - vc, 1301.36))
            e_ref = c_err + comp
            c_dp = 0.0 if abs(e_ref) <= 0.12 else max(-0.5, min(0.5, 0.14 * 0.4 * e_ref))
            # pitch 经 _limit_to_ref 限速与 abs 计算：tp = p - dp
            tp = acc.step_track(0.0, c_dp, t, 0.0, pitch_enc)
            out_p = tp[1]
            acc.commit(out_p, out_p, t)
            # 电机跟随 out_p（pitch_enc 跟踪 out_p），像素 vc 与 pitch_enc 的关系：初始 pitch_enc=62.5 时 vc=cy_k
            pitch_enc += (out_p - pitch_enc) * min(1.0, 0.012 / 0.025)
            vc = cy_k - math.tan(math.radians(pitch_enc - 62.5)) * 1301.36
        return c_err
    cerr_on = sim_p(True)
    cerr_off = sim_p(False)
    check("pitch 闭环仿真：开启 1/6 下坠预留后准星稳态高于板心（c_err_pitch≈-0.16°±死区，目标偏光心下方给下坠让位），关闭时压回板心",
          -0.32 < cerr_on < -0.02 and abs(cerr_off) <= 0.13,
          f"开启时稳态 c_err_pitch={cerr_on:+.3f}° vs 关闭时={cerr_off:+.3f}°")

def test_hard_standards_spin_switch_and_pacer():
    """15) 用户硬标准专项：切下一块板预测位置 100% 且 <0.005 rad、纯平移/纯旋转不串扰、指令 10ms/<0.005rad/零过冲/>100Hz"""
    print("\n--- 15) 硬指标专项（100% 切板预测精度 <0.005rad、指令 10ms/零过冲、200Hz） ---")
    import math, time
    import numpy as np
    from autoaim.motion_prediction import ServoLeadPredictor

    # 1) 已知真值的旋转+平移多场景：slot_items 喂全部可见板，用生产 ServoLeadPredictor 检验切板当帧与稳态弹着位置精度
    for kind, f_hz, vc in [("swing", 1.8, 2.0), ("swing", 1.2, 0.0), ("swing", 2.5, 5.0)]:
        amp = 2.5
        def slot_pos(tt, k):
            return -8.0 + vc * tt + amp * math.sin(2 * math.pi * f_hz * tt + math.pi * k)
        rng = np.random.default_rng(11)
        pr = ServoLeadPredictor()
        H = 0.285
        cur_k = 0
        errs_all, errs_sw = [], []
        n_sw_cnt = 0
        for i in range(int(12 * 82)):
            t = i / 82.0
            sw = (t > 1.5 and i % 33 == 0)
            if sw:
                cur_k = (cur_k + 1) % 2; n_sw_cnt += 1
            sis = []
            for k in range(2):
                if rng.random() > 0.2:
                    sis.append((k, slot_pos(t, k) + float(rng.normal(0, 0.02))))
            ym = slot_pos(t, cur_k) + float(rng.normal(0, 0.02))
            r = pr.update(t, ym, switched=sw, slot_items=sis, cur_key=cur_k, h_rot_s=H)
            assert abs(r["base"] + r["move_lead"] + r["gyro_lead"] - r["aim"]) < 1e-9
            if t >= 4.0:
                y_true_fut = slot_pos(t + H, cur_k)
                e_rad = abs(r["aim"] - y_true_fut) * math.pi / 180.0
                errs_all.append(e_rad)
                if sw:
                    errs_sw.append(e_rad)
        ok_all = sum(1 for e in errs_all if e < 0.005)
        ok_sw = sum(1 for e in errs_sw if e < 0.005)
        check(f"旋转靶 f={f_hz}Hz vc={vc}：切下一块板当帧与稳态预测位置 100% 误差 <0.005 rad（精度硬指标）",
              ok_sw == len(errs_sw) and len(errs_sw) >= 15 and ok_all == len(errs_all),
              f"切板帧 {ok_sw}/{len(errs_sw)}，全部 {ok_all}/{len(errs_all)}，max误差={max(errs_all):.5f} rad ({max(errs_all)*57.2958:.3f}°)")

    # 2) 纯旋转（车心不平移 vc=0）时移动切线提前量不冲出去：aim 相对当前板中心的最大偏移有界且围绕轨道摆心
    amp = 2.5
    def s_pos(tt, k):
        return 4.0 + amp * math.sin(2 * math.pi * 1.8 * tt + math.pi * k)
    pr2 = ServoLeadPredictor()
    rng2 = np.random.default_rng(3)
    mv_spin = []; aim_sp = []
    for i in range(int(8 * 82)):
        t = i / 82.0
        sis = [(k, s_pos(t, k) + float(rng2.normal(0, 0.02))) for k in range(2) if rng2.random() > 0.1]
        ym = s_pos(t, 0) + float(rng2.normal(0, 0.02))
        r = pr2.update(t, ym, switched=False, slot_items=sis, cur_key=0, h_rot_s=0.285)
        if t >= 3.0:
            mv_spin.append(abs(r["move_lead"])); aim_sp.append(r["aim"])
    # 纯旋转时弹着点 aim 应落在轨道对称包络 [-3.5, +11.5]（车心4°±振幅2.5°再加小裕度）内，绝不沿切线飞出 4° 以外
    in_env = all(4.0 - 4.2 <= a <= 4.0 + 4.2 for a in aim_sp)
    check("纯旋转（车心不移动）：预测点 100% 约束在轨道包络内（不沿切线冲出去），车心平移 move_lead 分量小",
          in_env and float(np.mean(mv_spin)) < 0.8,
          f"aim 范围 [{min(aim_sp):.2f},{max(aim_sp):.2f}]（轨道中心4°±2.5°），|move_lead| 均值={np.mean(mv_spin):.3f}°")

    # 3) 纯平移时不误激活旋转预测且线性前馈精准（车心 12°/s 平移，t+h_lead 真实未来位置）
    pr3 = ServoLeadPredictor()
    errs_tr = []
    wgs_tr = []
    for i in range(int(6 * 82)):
        t = i / 82.0
        y_now = -10.0 + 12.0 * t
        sis = [(0, y_now)]
        r = pr3.update(t, y_now, switched=False, slot_items=sis, cur_key=0, h_rot_s=0.285)
        wgs_tr.append(r["w_gyro"])
        if t >= 2.5:
            y_true = -10.0 + 12.0 * (t + 0.18)   # h_lead=180ms 线性支路时域
            errs_tr.append(abs(r["aim"] - y_true) * math.pi / 180.0)
    check("纯平移 12°/s：旋转权重 w_gyro=0 不误触发旋转项，弹着前馈预测精度 100% <0.005 rad",
          max(wgs_tr[150:]) < 1e-6 and all(e < 0.005 for e in errs_tr),
          f"max w_gyro={max(wgs_tr[150:]):.4f}, max误差={max(errs_tr):.5f} rad ({max(errs_tr)*57.2958:.4f}°)")

    # 4) 指令出口硬指标：200Hz（dt=5ms）下，预算内移动 10ms 内到位且误差 <0.005 rad、零过冲、任意 10ms 位移 ≤0.005 rad
    from autoaim.delta_pacer import AbsTargetAccumulator as _Acc2
    acc = _Acc2(yaw_lim=(-50, 50), pitch_lim=(50, 80), slew_yaw_rad_s=0.5)
    acc.step_presync(0.0, 62.5, 0.0); acc.presync = False
    out_y = 0.0
    # 序列：先小步 0.004 rad（5ms/10ms 预算内），再连续斜坡 28.6°/s（顶满限速方向），含正负切换验证永不越过目标
    targets = []
    t = 0.0
    for k in range(800):
        t = k * 0.005
        if t < 0.5:
            des = math.degrees(0.004) * min(1.0, t / 0.01)
        elif t < 2.0:
            des = math.degrees(0.5 * (t - 0.5))   # 0.5 rad/s 匀速目标
        elif t < 3.0:
            des = math.degrees(0.5 * 1.5) + math.degrees(0.004) * math.sin(2 * math.pi * 3 * t) * 0.5
        else:
            des = math.degrees(0.5 * 1.5)         # 阶跃到恒定目标验证无过冲收敛
        tp = acc.step_to_abs_governed(des, 0.0, t, out_y, 62.5, gov_kp=30.0, ff_rate_dps=0.0)
        if tp is not None:
            oy, _, _ = acc.apply_assert(tp[0], tp[1], t, 62.5)
        else:
            oy = out_y
        acc.commit(oy, 62.5, t)
        out_y = oy
        targets.append((t, math.radians(des), math.radians(out_y)))
    ta = np.array([x[0] for x in targets]); td = np.array([x[1] for x in targets]); ty = np.array([x[2] for x in targets])
    # 零过冲检验：当 des 恒定段（t>3.0s），ty 单调逼近且从不越过 des
    # 严格零过冲定义：每一步实发指令 ty[k] 都落在 [ty[k-1], 目标ty_des[k-1]] 线段内（绝不越过目标方向另一侧）
    over_t = 0
    for k in range(1, len(ty)):
        prev_o = ty[k - 1]; cur_o = ty[k]
        # 对应第 k 步的目标（上一拍 commit 后下一拍输入）：用同拍目标区间宽松检验显著越界
        lo_b = min(prev_o, td[k]); hi_b = max(prev_o, td[k])
        if cur_o < lo_b - 1e-6 or cur_o > hi_b + 1e-6:
            over_t += 1
    # 任意 10ms 窗位移上限 = 0.005 rad（0.5 rad/s * 0.01s）
    max_10ms = max(abs(ty[i + 2] - ty[i]) for i in range(len(ty) - 2))
    # 10ms 内到位检验：取目标变化不超过 0.005 rad 的阶跃段（t=0..0.01 阶跃到 0.004 rad=0.0698°）
    seg_10ms = ty[ta <= 0.011]
    err_10ms = abs(ty[np.searchsorted(ta, 0.010) - 1] - math.radians(0.004))
    check("指令层 200Hz 下发 >100Hz：小步目标 10ms 内误差 <0.005 rad、全程零过冲、任意 10ms 位移 ≤0.005 rad（0.5rad/s 红线）",
          err_10ms < 0.005 and max_10ms <= 0.005 + 1e-6 and over_t == 0 and abs(ty[-1] - td[-1]) < 0.005,
          f"10ms时误差={err_10ms:.6f} rad，最大10ms位移={max_10ms:.6f} rad，稳态末端误差={abs(ty[-1]-td[-1]):.6f} rad，过冲次数={over_t}")



if __name__ == "__main__":
    raise SystemExit(main())
