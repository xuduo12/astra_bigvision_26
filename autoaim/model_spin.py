"""Model-based small-gyro orbit predictor (mode='model_spin').

Design (referenced from Tongji sp_vision_25 11D Target EKF + Aimer slot selection, RPS
getClosestArmor / switch_advanced_time, LMTD aim_swing_cost & radius bounds, and local sf2
multi-candidate ballistic horizon structure):

1. Whole-car 11D orbit EKF [x,vx,y,vy,z,vz,a,w,r,l,h] predicts ALL FOUR slot centers at any
   future wall time analytically (x_at). A plate's future position is computed from the car
   orbit model -- it does NOT wait to see/accumulate velocity on a newly appeared plate.
2. Normal angle observation ypr[0]: bare single-plate IPPE on narrow distant armors suffers
   mirror ambiguity (60 deg jumps). We keep the project's verified corner-position PnP
   (0.12 px RMS) and search plate yaw by multi-point reprojection error under 15 deg armor
   pitch assumption (analogous to Tongji Solver::optimize_yaw).
3. Sensor R_dig keeps Tongji's large depth variance (std ~1.1 m) because single-camera depth
   noise here is +-15~20 cm, while v1=0.2 (small center accel noise -> center does not acquire
   phantom 0.6 m/s lateral velocity from normal residuals) and v2=0.1 lock w (~2.7 rad/s, std
   ~0.03 rad/s). LMTD-style radius physical clamp [0.12, 0.40] m is a safety guard.
4. Slot selection: orientation window |delta_angle| <= max_orient_deg around model center
   ray + minimum swing to current barrel/crosshair + stickiness hysteresis. Output target
   jumps DIRECTLY to the selected slot's predicted center azimuth at bullet impact horizon
   tq = wall_now + l_comp_s + tof_now_s (l_comp_s compensates plant group delay; measured
   plant group delay ~0.15 s, ToF at 3.6 m / 15 m/s ~0.242 s). No cross-slot position lag or
   ramp is applied to the target itself; the lower-level pacer keeps its hard 0.5 rad/s slew
   and feedforward rate `ff`. Pitch pixel P+D is untouched by this module.
"""
from __future__ import annotations

import math
import numpy as np
import cv2

from .pnp import order_corners, quad_check

PI = math.pi


def limit_rad(a):
    return (a + PI) % (2.0 * PI) - PI


def _xyz2ypd(xyz):
    x, y, z = xyz
    yaw = math.atan2(y, x)
    pitch = math.atan2(z, math.hypot(x, y))
    dist = math.sqrt(x * x + y * y + z * z)
    return np.array([yaw, pitch, dist], dtype=float)


def _xyz2ypd_jacobian(xyz):
    x, y, z = xyz
    r2xy = x * x + y * y + 1e-12
    r2 = r2xy + z * z + 1e-12
    J = np.zeros((3, 3))
    J[0, 0] = -y / r2xy
    J[0, 1] = x / r2xy
    J[1, 0] = -(x * z) / ((z * z / r2xy + 1.0) * (r2xy ** 1.5))
    J[1, 1] = -(y * z) / ((z * z / r2xy + 1.0) * (r2xy ** 1.5))
    J[1, 2] = 1.0 / ((z * z / r2xy + 1.0) * math.sqrt(r2xy))
    J[2, 0] = x / math.sqrt(r2)
    J[2, 1] = y / math.sqrt(r2)
    J[2, 2] = z / math.sqrt(r2)
    return J


class _OrbitEKF11:
    def __init__(self, xyz0, ypr0, t_state, radius=0.22, v1=0.2, v2=0.1,
                 ry_deg=3.6, rn_deg=17.8, n_gate_deg=22.0, pos_gate_deg=4.0):
        self.ry_deg = float(ry_deg)
        self.rn_deg = float(rn_deg)
        self.n_gate = math.radians(n_gate_deg)
        self.pos_gate = math.radians(pos_gate_deg)
        self.n = 4
        self.v1 = float(v1)
        self.v2 = float(v2)
        cx = xyz0[0] + radius * math.cos(ypr0)
        cy = xyz0[1] + radius * math.sin(ypr0)
        cz = xyz0[2]
        self.x = np.array([cx, 0.0, cy, 0.0, cz, 0.0, limit_rad(ypr0), 0.0, radius, 0.0, 0.0], dtype=float)
        self.P = np.diag(np.array([1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1], dtype=float))
        self.t_state = float(t_state)
        self.last_id = 0
        self.update_count = 0

    def _F(self, dt):
        F = np.eye(11)
        F[0, 1] = dt; F[2, 3] = dt; F[4, 5] = dt; F[6, 7] = dt
        return F

    def predict_to(self, t_abs):
        dt = t_abs - self.t_state
        if dt <= 0:
            return
        dt_c = min(dt, 0.2)
        F = self._F(dt_c)
        a = dt_c ** 4 / 4.0; b = dt_c ** 3 / 2.0; c = dt_c * dt_c
        v1, v2 = self.v1, self.v2
        Q = np.zeros((11, 11))
        for off in (0, 2, 4):
            Q[off, off] = a * v1; Q[off, off + 1] = b * v1
            Q[off + 1, off] = b * v1; Q[off + 1, off + 1] = c * v1
        Q[6, 6] = a * v2; Q[6, 7] = b * v2; Q[7, 6] = b * v2; Q[7, 7] = c * v2
        self.P = F @ self.P @ F.T + Q
        self.x = F @ self.x
        self.x[6] = limit_rad(self.x[6])
        self.t_state = t_abs

    def x_at(self, t_abs):
        dt = t_abs - self.t_state
        if dt <= 0:
            return self.x.copy()
        return self._F(dt) @ self.x

    @staticmethod
    def _xyz_of(x, i):
        angle = limit_rad(x[6] + i * PI / 2.0)
        r = x[8] + (x[9] if i in (1, 3) else 0.0)
        return np.array([x[0] - r * math.cos(angle), x[2] - r * math.sin(angle),
                         (x[4] + x[10]) if i in (1, 3) else x[4]], dtype=float)

    def armor_xyza_from_x(self, x):
        out = []
        for i in range(self.n):
            angle = limit_rad(x[6] + i * PI / 2.0)
            xyz = self._xyz_of(x, i)
            out.append(np.array([xyz[0], xyz[1], xyz[2], angle], dtype=float))
        return out

    def slot_xyz_at(self, sid, t_abs):
        x = self.x_at(t_abs)
        return self._xyz_of(x, int(sid) % 4)

    def _h_jac(self, x, i):
        angle = limit_rad(x[6] + i * PI / 2.0)
        use_l = i in (1, 3)
        r = x[8] + (x[9] if use_l else 0.0)
        dx_da = r * math.sin(angle); dy_da = -r * math.cos(angle)
        dx_dr = -math.cos(angle); dy_dr = -math.sin(angle)
        D = np.zeros((3, 11))
        D[0, 0] = 1; D[0, 6] = dx_da; D[0, 8] = dx_dr; D[0, 9] = -dx_dr if use_l else 0.0
        D[1, 2] = 1; D[1, 6] = dy_da; D[1, 8] = dy_dr; D[1, 9] = -dy_dr if use_l else 0.0
        D[2, 4] = 1; D[2, 10] = 1.0 if use_l else 0.0
        # exact derivative w.r.t l:
        if use_l:
            D[0, 9] = dx_dr; D[1, 9] = dy_dr
        xyz = self._xyz_of(x, i)
        H = np.zeros((4, 11))
        H[:3] = _xyz2ypd_jacobian(xyz) @ D
        H[3, 6] = 1.0
        return H

    def update_obs(self, ypd, ypr0):
        """Position-dominant slot matching + mirror-jump normal residual gate.

        Single-camera planar IPPE / yaw-only reprojection search has two mirror minima (+-26 deg)
        when armor faces near the camera ray. Physical normal angle changes only a few deg per
        frame; any residual |dz3| > n_gate is a mirror jump and its measurement variance is set
        to 1e6 so only the clean position-azimuth residual updates state that frame.
        """
        best_id = 0; best_sc = 1e9
        for i in range(self.n):
            xyz = self._xyz_of(self.x, i)
            ypd_m = _xyz2ypd(xyz)
            pe = abs(limit_rad(ypd[0] - ypd_m[0]))
            ne = abs(limit_rad(ypr0 - limit_rad(self.x[6] + i * PI / 2.0)))
            sc = 3.0 * pe + min(ne, math.radians(35.0))
            if sc < best_sc:
                best_sc = sc; best_id = i
        i = best_id
        xyz = self._xyz_of(self.x, i)
        ypd_m = _xyz2ypd(xyz)
        dz0 = limit_rad(ypd[0] - ypd_m[0])
        # Huber-style position residual clamp (never hard-reject all updates -> never freeze on moving targets)
        dz0 = max(-self.pos_gate, min(self.pos_gate, dz0))
        dz3 = limit_rad(ypr0 - limit_rad(self.x[6] + i * PI / 2.0))
        rn_var = math.radians(self.rn_deg) ** 2 if abs(dz3) <= self.n_gate else 1e6
        self.last_id = i
        self.update_count += 1
        H = self._h_jac(self.x, i)
        R = np.diag([math.radians(self.ry_deg) ** 2, math.radians(8.0) ** 2, 2.0, rn_var])
        dz = np.array([dz0, 0.0, 0.0, dz3], dtype=float)
        try:
            K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        except np.linalg.LinAlgError:
            return
        IKH = np.eye(11) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.x = self.x + K @ dz
        self.x[6] = limit_rad(self.x[6])
        # LMTD-style physical guards (radius 0.12~0.40 m as in rm_auto_aim tracker)
        self.x[8] = float(np.clip(self.x[8], 0.12, 0.40))
        r2 = float(np.clip(self.x[8] + self.x[9], 0.12, 0.40))
        self.x[9] = r2 - self.x[8]
        self.x[10] = float(np.clip(self.x[10], -0.1, 0.1))
        self.x[7] = float(np.clip(self.x[7], -20.0, 20.0))
        self.x[1] = float(np.clip(self.x[1], -2.0, 2.0))
        self.x[3] = float(np.clip(self.x[3], -2.0, 2.0))


class _NormalYawOpt:
    """Reprojection-based normal yaw search with 15 deg armor pitch model (adapted to PnPSolver.obj)."""
    def __init__(self, pnp):
        self.pnp = pnp
        self.K = pnp.K
        self.D = pnp.D
        self.R_c2g = np.asarray(pnp.R, dtype=float)
        self.obj = np.asarray(pnp.obj, dtype=np.float64)
        psis = np.radians(np.arange(-85.0, 85.01, 0.2))
        self.psis = psis
        M = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
        cp, sp = math.cos(math.radians(15.0)), math.sin(math.radians(15.0))
        Rs_tj = np.zeros((len(psis), 3, 3))
        cy, sy = np.cos(psis), np.sin(psis)
        Rs_tj[:, 0, 0] = cy * cp; Rs_tj[:, 0, 1] = -sy; Rs_tj[:, 0, 2] = cy * sp
        Rs_tj[:, 1, 0] = sy * cp; Rs_tj[:, 1, 1] = cy; Rs_tj[:, 1, 2] = sy * sp
        Rs_tj[:, 2, 0] = -sp; Rs_tj[:, 2, 1] = 0.0; Rs_tj[:, 2, 2] = cp
        Rs_g = Rs_tj @ M
        self.Rs_c = np.einsum('ij,njk->nik', self.R_c2g.T, Rs_g)

    def project_center_offset_cam(self, pg):
        return self.R_c2g.T @ (pg - np.asarray(self.pnp.t, dtype=float))

    def _err_for_indices(self, idxs, obj, img, tac):
        Rsub = self.Rs_c[idxs]
        pts_c = np.einsum('nij,kj->nki', Rsub, obj) + tac[None, None, :]
        z = np.maximum(1e-3, pts_c[:, :, 2])
        proj = np.stack([pts_c[:, :, 0] / z * self.K[0, 0] + self.K[0, 2],
                         pts_c[:, :, 1] / z * self.K[1, 1] + self.K[1, 2]], axis=2)
        return np.sum(np.linalg.norm(proj - img[None, :, :], axis=2), axis=1)

    def solve_obs(self, det, gy_ref_deg):
        K = self.K
        w_px = float(det.bbox[2])
        fx = float(K[0, 0]); fy = float(K[1, 1]); cx = float(K[0, 2]); cy = float(K[1, 2])
        gy_r = math.radians(float(gy_ref_deg))
        u_px = float(det.bbox[0] + 0.5 * det.bbox[2])
        v_px = float(det.bbox[1] + 0.5 * det.bbox[3])
        fallback = None
        cs = getattr(det, 'corners', None)
        if cs is not None and len(cs) == 4:
            img = order_corners(np.asarray(cs, dtype=np.float32).reshape(4, 2))
            okq, _ = quad_check(img)
            if okq:
                ok, rv, tv = cv2.solvePnP(self.obj, img, K, self.D, flags=cv2.SOLVEPNP_IPPE)
                if ok and tv.reshape(3)[2] > 0.2:
                    pc = tv.reshape(3)
                    pg = self.R_c2g @ pc + np.asarray(self.pnp.t, dtype=float)
                    c, s = math.cos(gy_r), math.sin(gy_r)
                    xw = c * pg[0] - s * pg[1]; yw = s * pg[0] + c * pg[1]
                    ypd = (math.atan2(yw, xw), math.atan2(pg[2], math.hypot(xw, yw)), float(math.sqrt(xw * xw + yw * yw + pg[2] * pg[2])))
                    tac = self.project_center_offset_cam(pg)
                    all_idx = np.arange(0, len(self.psis), 5)
                    errs = self._err_for_indices(all_idx, self.obj, img, tac)
                    psi0 = self.psis[all_idx[int(np.argmin(errs))]]
                    idxs = np.where(np.abs(self.psis - psi0) <= math.radians(2.5))[0]
                    errs2 = self._err_for_indices(idxs, self.obj, img, tac)
                    best_i = int(idxs[int(np.argmin(errs2))])
                    ypr0 = limit_rad(gy_r + self.psis[best_i])
                    return ypd, ypr0
        # fallback from bbox only (no corners): coarse depth from angular width
        az_l = math.radians(gy_ref_deg + math.degrees(math.atan2(cx - u_px, fx)))
        w_ang = math.atan((w_px * 0.5) / fx) * 2.0
        dist = max(1.0, float(self.pnp.armor_w) / max(1e-3, 2.0 * math.tan(w_ang * 0.5))) if w_px > 3 else 3.6
        ypd = (az_l, 0.0, dist)
        ypr0 = limit_rad(az_l)
        return ypd, ypr0


class ModelSpinPlanner:
    """Live-compatible planner for hot-param mode='model_spin'."""

    def __init__(self, v1=0.2, v2=0.1, radius=0.22, max_orient_deg=45.0, l_comp_s=0.14,
                 proc_lag_s=0.076, stick_deg=1.0, n_gate_deg=22.0, pos_gate_deg=4.0,
                 ry_deg=3.6, rn_deg=17.8, sel_min_hold_s=0.20, lead_max_rate_dps=32.0,
                 reanchor_err_deg=6.0, reanchor_hold_s=0.20, lead_obs_guard_deg=5.0):
        self.v1 = float(v1)
        self.v2 = float(v2)
        self.adaptive_v1 = 0.0
        self.radius = float(radius)
        self.ry_deg = float(ry_deg)
        self.rn_deg = float(rn_deg)
        self.n_gate_deg = float(n_gate_deg)
        self.pos_gate_deg = float(pos_gate_deg)
        self.max_orient_deg = float(max_orient_deg)
        self.l_comp_s = float(l_comp_s)
        self.proc_lag_s = float(proc_lag_s)
        self.stick_deg = float(stick_deg)
        # Spin-start anti-dither guard (does NOT touch steady-state pure-spin behaviour):
        # 1) minimum dwell on selected slot unless current slot falls far outside front (>70 deg);
        # 2) non-switch target rate limit near barrel physical slew (28.65 deg/s); switches still jump directly.
        self.sel_min_hold_s = float(sel_min_hold_s)
        self.lead_max_rate_dps = float(lead_max_rate_dps)
        # Anti-freeze / divergence recovery: never stay anchored 100 deg away from real plates.
        self.reanchor_err_deg = float(reanchor_err_deg)
        self.reanchor_hold_s = float(reanchor_hold_s)
        self.lead_obs_guard_deg = float(lead_obs_guard_deg)
        self._diverge_since = None
        self._reanchored_now = False
        self._last_obs_azs = None
        self._last_obs_tw = None
        self._sel_since_t = None
        self._lead_prev_t = None
        self._lead_prev_az = None
        self._lead_prev_sid = None
        self.tof_now_s = 0.242
        self.wall_now = None

        self.ekf = None
        self.sel_id = None
        self.last_sel_az = None
        self.cur_az = None
        self.switched_slot = False
        self.pnp = None
        self._norm_opt = None

    def set_pnp(self, pnp):
        self.pnp = pnp
        self._norm_opt = None

    def _get_opt(self):
        if self._norm_opt is None and self.pnp is not None:
            self._norm_opt = _NormalYawOpt(self.pnp)
        return self._norm_opt

    def _slot_xyz(self, sid, tq):
        if self.ekf is None or sid is None:
            return None
        return self.ekf.slot_xyz_at(sid, tq)

    def _slot_az(self, sid, tq):
        xyz = self._slot_xyz(sid, tq)
        if xyz is None:
            return None
        return math.degrees(math.atan2(xyz[1], xyz[0]))

    def _slot_info_at(self, tq):
        xq = self.ekf.x_at(tq)
        sl = self.ekf.armor_xyza_from_x(xq)
        cyaw = math.atan2(xq[2], xq[0])
        out = []
        for i, s in enumerate(sl):
            az = math.degrees(math.atan2(s[1], s[0]))
            dl = limit_rad(s[3] - cyaw)
            out.append((i, az, dl))
        return out

    def _choose_slot(self, tw, ref_az_deg):
        if self.ekf is None:
            return self.sel_id
        tq = tw + self.l_comp_s + float(self.tof_now_s or 0.242)
        info = self._slot_info_at(tq)
        max_o = math.radians(self.max_orient_deg)
        cand = [it for it in info if abs(it[2]) <= max_o]
        if not cand:
            cand = sorted(info, key=lambda it: abs(it[2]))[:1]
        # 高速旋转：按弹着时刻最正对车前的板（|dl| 最小）选，跟随弹着点；
        # 静态/低速：保留原 gy_cap 锚定选板（避免暴露模型静态槽位偏差导致丢中心）。
        w_dps = abs(math.degrees(float(self.ekf.x[7]))) if self.ekf is not None else 0.0
        fast_spin = w_dps >= 80.0
        ref = ref_az_deg if ref_az_deg is not None else (
            self.last_sel_az if self.last_sel_az is not None else info[0][1])
        best_it = cand[0]; best_sc = 1e9
        for it in cand:
            i, az, dl = it
            if fast_spin:
                sc = abs(float(dl)) - (math.radians(self.stick_deg) if (self.sel_id is not None and i == self.sel_id) else 0.0)
            else:
                sc = abs((az - ref + 180.0) % 360.0 - 180.0)
                if self.sel_id is not None and i == self.sel_id:
                    sc -= self.stick_deg
            if sc < best_sc:
                best_sc = sc; best_it = it
        if (self.sel_min_hold_s > 0.0 and self.sel_id is not None and best_it[0] != self.sel_id
                and self._sel_since_t is not None and (tw - self._sel_since_t) < self.sel_min_hold_s):
            cur_dl = next((abs(math.degrees(it[2])) for it in info if it[0] == self.sel_id), 180.0)
            if cur_dl < 70.0:
                return self.sel_id
        return best_it[0]

    def select(self, t_cap, gy_cap, dets, fx, cx):
        """Update whole-car model from current-frame dets; return (actual det in dets, slot_switched)."""
        opt = self._get_opt()
        gy_ref = float(gy_cap) if gy_cap is not None else (self.cur_az if self.cur_az is not None else 0.0)
        obs = []
        det_idx_used = []
        if opt is not None and dets:
            for di, d in enumerate(dets):
                try:
                    ypd, ypr0 = opt.solve_obs(d, gy_ref)
                    obs.append((ypd, ypr0))
                    det_idx_used.append(di)
                except Exception:
                    continue
        elif dets:
            # offline synthetic det fallback: use attributes if precomputed, else bbox azimuth
            for di, d in enumerate(dets):
                ypd = getattr(d, '_tj_ypd', None); ypr = getattr(d, '_tj_ypr', None)
                if ypd is None or ypr is None:
                    u = float(d.bbox[0] + 0.5 * d.bbox[2])
                    az = math.radians(gy_ref + math.degrees(math.atan2(cx - u, fx)))
                    ypd = (az, 0.0, 3.6); ypr = az
                obs.append((ypd, ypr))
                det_idx_used.append(di)

        if obs:
            if self.ekf is not None:
                if self.adaptive_v1 and self.adaptive_v1 > 0:
                    # center speed in model horizontal plane (m/s): scale v1 with v_c^2 so stationary spin keeps tiny v1
                    vc2 = self.ekf.x[1] ** 2 + self.ekf.x[3] ** 2
                    self.ekf.v1 = float(max(self.v1, min(120.0, self.adaptive_v1 * vc2)))
                else:
                    self.ekf.v1 = float(self.v1)
                self.ekf.v2 = float(self.v2)
                self.ekf.ry_deg = float(self.ry_deg); self.ekf.rn_deg = float(self.rn_deg)
                self.ekf.n_gate = math.radians(self.n_gate_deg)
                self.ekf.pos_gate = math.radians(self.pos_gate_deg)
            self._reanchored_now = False
            self._last_obs_azs = [math.degrees(o[0][0]) for o in obs]
            self._last_obs_tw = self._now_wall(t_cap)
            had_ekf = self.ekf is not None
            if self.ekf is None:
                ypd, ypr0 = obs[0]
                xyz = (ypd[2] * math.cos(ypd[1]) * math.cos(ypd[0]),
                       ypd[2] * math.cos(ypd[1]) * math.sin(ypd[0]),
                       ypd[2] * math.sin(ypd[1]))
                self.ekf = _OrbitEKF11(xyz, ypr0, float(t_cap), radius=self.radius, v1=self.v1, v2=self.v2,
                                       ry_deg=self.ry_deg, rn_deg=self.rn_deg,
                                       n_gate_deg=self.n_gate_deg, pos_gate_deg=self.pos_gate_deg)
                self._diverge_since = None
            else:
                self.ekf.predict_to(float(t_cap))
                # Divergence check: median azimuth gap from each real observation to model's slots.
                # After long runs P collapses and pos_gate clamps dz0 to +-4 deg, so a big camera/target move
                # would otherwise leave the model stuck tens of degrees away for tens of seconds.
                slot_az_now = [self._slot_az(i, float(t_cap)) for i in range(4)]
                slot_az_now = [a for a in slot_az_now if a is not None]
                mism = 0.0
                if slot_az_now:
                    mism = float(np.median([
                        min(abs((math.degrees(o[0][0]) - a + 180.0) % 360.0 - 180.0) for a in slot_az_now)
                        for o in obs]))
                if had_ekf and mism > float(self.reanchor_err_deg):
                    if self._diverge_since is None:
                        self._diverge_since = float(t_cap)
                    if (float(t_cap) - self._diverge_since) >= float(self.reanchor_hold_s):
                        # Hard re-anchor EKF on current real detection (closest to crosshair gy_cap)
                        if gy_cap is not None:
                            ypd0, ypr0 = min(obs, key=lambda o: abs((math.degrees(o[0][0]) - float(gy_cap) + 180.0) % 360.0 - 180.0))
                        else:
                            ypd0, ypr0 = obs[0]
                        xyz = (ypd0[2] * math.cos(ypd0[1]) * math.cos(ypd0[0]),
                               ypd0[2] * math.cos(ypd0[1]) * math.sin(ypd0[0]),
                               ypd0[2] * math.sin(ypd0[1]))
                        self.ekf = _OrbitEKF11(xyz, ypr0, float(t_cap), radius=self.radius, v1=self.v1, v2=self.v2,
                                               ry_deg=self.ry_deg, rn_deg=self.rn_deg,
                                               n_gate_deg=self.n_gate_deg, pos_gate_deg=self.pos_gate_deg)
                        self._reanchored_now = True
                        self._diverge_since = None
                        self.sel_id = None
                        self._sel_since_t = None
                        self._lead_prev_az = None
                        self._lead_prev_sid = None
                else:
                    self._diverge_since = None
                    for ypd, ypr0 in obs:
                        self.ekf.update_obs(ypd, ypr0)

        prev_sid = self.sel_id
        tw = self._now_wall(t_cap)
        new_sid = self._choose_slot(tw, gy_cap)
        self.switched_slot = (prev_sid is not None and new_sid is not None and new_sid != prev_sid and not self._reanchored_now)
        if new_sid is not None:
            self.sel_id = new_sid
        if self.sel_id != prev_sid or self._sel_since_t is None:
            self._sel_since_t = tw

        # Return an ACTUAL current-frame detection closest to model selected slot (for pitch P+D & bookkeeping)
        best_det = None
        if dets:
            tq = tw + self.l_comp_s + float(self.tof_now_s or 0.242)
            az_t = self._slot_az(self.sel_id, tq)
            ref = az_t if az_t is not None else gy_cap
            def d_dist(d):
                u = float(d.bbox[0] + 0.5 * d.bbox[2])
                az_d = gy_cap + math.degrees(math.atan2(cx - u, fx)) if gy_cap is not None else 0.0
                return abs((az_d - ref + 180.0) % 360.0 - 180.0)
            best_det = min(dets, key=d_dist)
        self.cur_az = gy_cap
        return best_det, bool(self.switched_slot)

    def _now_wall(self, t_cap):
        if self.wall_now is not None:
            try:
                if abs(float(self.wall_now) - float(t_cap)) < 1.0:
                    return float(self.wall_now)
            except Exception:
                pass
        return float(t_cap) + self.proc_lag_s

    def lead(self, t_cap, gy_cap, switched=False, t_target=None, t_wall=None):
        if self.ekf is None or self.sel_id is None:
            return None, 0.0
        tw = float(t_wall) if t_wall is not None else self._now_wall(t_cap)
        tq = tw + self.l_comp_s + float(self.tof_now_s or 0.242)
        az1 = self._slot_az(self.sel_id, tq)
        az2 = self._slot_az(self.sel_id, tq + 0.01)
        if az1 is None:
            return None, 0.0
        rate = ((az2 - az1 + 180.0) % 360.0 - 180.0) / 0.01 if az2 is not None else 0.0
        _fast = (self.ekf is not None and abs(math.degrees(float(self.ekf.x[7]))) >= 80.0)
        _rcap = 60.0 if _fast else 28.0
        rate = max(-_rcap, min(_rcap, rate))
        now_t = float(t_wall) if t_wall is not None else self._now_wall(t_cap)
        # Hard sanity guard: predicted target never points more than lead_obs_guard_deg away from ALL real detections.
        obs_guarded = False
        if (self.lead_obs_guard_deg > 0.0 and self._last_obs_azs
                and self._last_obs_tw is not None and abs(now_t - self._last_obs_tw) < 0.15):
            nearest_a = min(self._last_obs_azs, key=lambda a: abs((az1 - a + 180.0) % 360.0 - 180.0))
            d_err = (az1 - nearest_a + 180.0) % 360.0 - 180.0
            if abs(d_err) > self.lead_obs_guard_deg:
                az1 = ((nearest_a + math.copysign(self.lead_obs_guard_deg, d_err)) + 180.0) % 360.0 - 180.0
                rate = 0.0
                obs_guarded = True
        # Non-switch target rate guard: suppress EKF transient whipping (68~379 deg/s spikes at spin start).
        is_sw = bool(switched) or bool(self.switched_slot) or (
            self._lead_prev_sid is not None and self.sel_id != self._lead_prev_sid)
        _fast_l = (self.ekf is not None and abs(math.degrees(float(self.ekf.x[7]))) >= 80.0)
        _lim_dps = 60.0 if _fast_l else float(self.lead_max_rate_dps)
        if (_lim_dps > 0.0 and self._lead_prev_az is not None and not is_sw and not obs_guarded
                and self._diverge_since is None):
            dt = max(0.002, min(0.10, now_t - (self._lead_prev_t if self._lead_prev_t is not None else now_t)))
            da = (az1 - self._lead_prev_az + 180.0) % 360.0 - 180.0
            lim = _lim_dps * dt
            if abs(da) > lim:
                az1 = ((self._lead_prev_az + math.copysign(lim, da)) + 180.0) % 360.0 - 180.0
        self._lead_prev_t = now_t
        self._lead_prev_az = az1
        self._lead_prev_sid = self.sel_id
        self.last_sel_az = az1
        return az1, rate

    def hold(self, t_cap, t_wall=None):
        return self.lead(t_cap, self.cur_az, False, t_wall=t_wall)
