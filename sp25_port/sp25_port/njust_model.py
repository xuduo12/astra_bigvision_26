"""南理工 RM2026（rmcs_auto_aim_v2）RobotModel + FireController 的逐行 Python 移植。

来源：https://github.com/Alliance-Algorithm/rmcs_auto_aim_v2
      commit 4f4340956a989b0d3ecd4fbd94b1e72a301293cd (main HEAD, 2026-08-24)
本地源码：backup/20261228_vision_full/ref_njust_rmcs_auto_aim_v2/
  - src/module/tracker/model/robot.cpp  -> RobotModelRef（11 维 EKF、像素观测、灯条关联）
  - src/utility/math/robot.cpp          -> 长方形车体 4 板 + 8 灯条几何
  - src/utility/math/solve_pnp/pnp_solution.cpp -> init：IPPE 双解剪枝 + 重投影 yaw 优化
  - src/kernel/fire_control.cpp         -> fire_aim（动态窗口/滞回/预瞄/退化/弹道迭代）
  - src/module/fire_control/trajectory_solution.cpp -> 带阻力弹道（g=9.81, k=0.003）
  - src/kernel/tracker.cpp              -> converge/diverged/超时 的简化外框

与 C++ 的差异（仅适配 trace 环境，不改算法）：
  - 相机外参：camera 在 odom 原点，R_cam2odom = Rz(state_yaw)*Ry(-(state_pitch-PITCH_ZERO))；
    PITCH_ZERO 由 trace 064400 用 PnP 高程标定（state_pitch - pel = 63.24° ± 0.12°），
    只影响世界系 tilt < 0.5°，对方向无可见影响。
  - 灯条几何尺寸取 trace header 的 armor 尺寸（0.133797 × 0.052081），与检测角点一致。
  - 世界系 = trace 的世界系（x 前、y 左、z 上，yaw 与 state_yaw 同轴）。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .math_tools import eulers, limit_rad

# 南理 config/config.yaml + robot.hpp + executor.yaml 的默认值
DOF = 11
NX, NY, NZ, NVX, NVY, NVZ, NA, NW, NRF, NRL, NHL = range(11)

DEG = math.pi / 180.0

# RobotModel::Config
Q_DIAG = np.array([1e-4, 1e-4, 1e-8, 0.2, 0.2, 1e-8, 1e-3, 1.0, 1e-8, 1e-8, 1e-8])
R_OBS = 40.0                      # 像素²（noise_observation）
P0_DIAG = np.array([64, 64, 64, 64, 64, 64, 0.4, 100, 1e-2, 1e-2, 1e-2], float)
K_ARMOR_PITCH = 15.0 * DEG        # kPredictedOtherArmorPitch
YAW_FULL_MAX = 70.0 * DEG         # RobotModel::Config yaw_full_max
YAW_PART_MAX = 90.0 * DEG         # RobotModel::Config yaw_part_max
RF_MIN, RF_MAX = 0.1, 0.4
HL_MIN, HL_MAX = -0.2, 0.2

# FireController::Config (executor.yaml)
ATTACK_WINDOW = 120.0 * DEG
DEGRADED_OMEGA = 12.0
WINDOW_REDUNDANCY = 0.8
WINDOW_HYSTERESIS = 0.2
YAW_TOL = 0.07
PITCH_TOL = 0.04
ATTACK_PREAIM = True
SHOOT_DELAY = 0.04

# TrajectorySolution
TRAJ_G = 9.81
TRAJ_K = 0.003
TRAJ_DT = 0.005


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _euler_R(yaw, pitch, roll=0.0):
    return _rz(yaw) @ _ry(pitch) @ _rx(roll)


# --------------------------------------------------------------------------- geometry
def armor_poses(x, pitch=K_ARMOR_PITCH):
    """RobotSolution::solve_armors（math/robot.cpp 15-68）。返回 [(center3, R3)]×4。"""
    c = np.asarray(x[0:3], float)
    q = _rz(float(x[6]))
    px = q[:, 0]
    py = q[:, 1]
    rf, rl, hl = float(x[NRF]), float(x[NRL]), float(x[NHL])
    ryp = _ry(pitch)
    z = np.array([0.0, 0.0, 1.0])

    def orient(delta):
        return _rz(delta) @ q @ ryp

    return [
        (c + rf * px, orient(math.pi)),
        (c + rl * py + z * hl, orient(-0.5 * math.pi)),
        (c - rf * px, orient(0.0)),
        (c - rl * py + z * hl, orient(0.5 * math.pi)),
    ]


def lightbars_of(x, width, height, pitch=K_ARMOR_PITCH):
    """RobotSolution::solve_lightbars → 8 条灯条 (upper3d, lower3d) in odom。"""
    half_w = 0.5 * width
    half_h = 0.5 * height
    out = []
    for center, R in armor_poses(x, pitch):
        y_ax = R[:, 1]
        z_ax = R[:, 2]
        ev = center + y_ax * half_w
        od = center - y_ax * half_w
        out.append((ev + z_ax * half_h, ev - z_ax * half_h))
        out.append((od + z_ax * half_h, od - z_ax * half_h))
    return out


# --------------------------------------------------------------------------- model
class RobotModelRef:
    """RobotModel 的 Python 复刻：11 维 EKF + 8 灯条像素观测 + 灯条 id 递推关联。"""

    def __init__(self, fx, fy, cx, cy, dist, width=0.135, height=0.056, pitch_zero_deg=63.24,
                 q_diag=None, r_obs=None):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.k1, self.k2, self.p1, self.p2, self.k3 = dist
        self.width = float(width)
        self.height = float(height)
        self.pitch_zero = float(pitch_zero_deg) * DEG
        self.q_diag = np.asarray(q_diag, float) if q_diag is not None else Q_DIAG.copy()
        self.r_obs = float(r_obs) if r_obs is not None else R_OBS

        self.x = np.zeros(DOF)
        self.P = np.eye(DOF)
        self.x[NRF] = 0.2
        self.x[NRL] = 0.2
        self.R_cam2odom = np.eye(3)
        self.update_count = 0
        self.init_t = None
        self.diverged_flag = False

        # observable 缓存
        self.upper2d = np.zeros((8, 2))
        self.lower2d = np.zeros((8, 2))
        self.upper3d = np.zeros((8, 3))   # camera ROS frame
        self.lower3d = np.zeros((8, 3))
        self.visible = np.zeros(8, dtype=bool)
        self.last_tracked = []
        self.last_innov_norms = []
        self.last_ids = []

    # ------------------------------------------------------------------ camera pose
    def set_camera(self, state_yaw_deg, state_pitch_deg):
        elev = float(state_pitch_deg) * DEG - self.pitch_zero
        self.R_cam2odom = _rz(float(state_yaw_deg) * DEG) @ _ry(-elev)

    # ------------------------------------------------------------------ projection
    def _project(self, p_odom):
        """odom → camera ROS(x fwd,y left,z up) → opencv pixel；depth<0.1 返回 None。"""
        p_cam = self.R_cam2odom.T @ (p_odom - 0.0)
        x, y, z = -p_cam[1], -p_cam[2], p_cam[0]
        if z < 0.1:
            return None
        zz = 1.0 / z
        xn, yn = x * zz, y * zz
        r2 = xn * xn + yn * yn
        radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2
        xd = xn * radial + 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn)
        yd = yn * radial + self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn
        return np.array([self.fx * xd + self.cx, self.fy * yd + self.cy])

    def observable_update(self, x=None):
        if x is None:
            x = self.x
        lbs = lightbars_of(x, self.width, self.height)
        poses = armor_poses(x)
        for i in range(8):
            up, lo = lbs[i]
            self.upper3d[i] = self.R_cam2odom.T @ up
            self.lower3d[i] = self.R_cam2odom.T @ lo
            pu = self._project(up)
            pl = self._project(lo)
            if pu is None or pl is None:
                self.upper2d[i] = 0.0
                self.lower2d[i] = 0.0
            else:
                self.upper2d[i] = pu
                self.lower2d[i] = pl
        self.visible[:] = False
        for i, (center, R) in enumerate(poses):
            armor_to_center = R[:, 0]
            armor_face = -armor_to_center
            cam_pos = np.zeros(3)
            armor_to_cam = cam_pos - center
            n = np.linalg.norm(armor_to_cam)
            if n < 1e-9:
                continue
            armor_to_cam = armor_to_cam / n
            yaw = math.acos(float(np.clip(np.dot(armor_face, armor_to_cam), -1.0, 1.0)))
            if yaw >= YAW_PART_MAX:
                continue
            left_id, right_id = i * 2, i * 2 + 1
            if yaw < YAW_FULL_MAX:
                self.visible[left_id] = True
                self.visible[right_id] = True
            else:
                on_plus_y = float(np.dot(armor_to_cam, R[:, 1])) > 0.0
                self.visible[right_id if on_plus_y else left_id] = True

    def _pixel_jacobian(self, point_ros):
        """C++ make_observation_jacobian 的 lambda：d(u,v)/d(p_ros_cam)。"""
        x, y, z = -point_ros[1], -point_ros[2], point_ros[0]
        if z < 0.1:
            return None
        fx, fy = self.fx, self.fy
        Jpc = np.array([[fx / z, 0.0, -fx * x / (z * z)],
                        [0.0, fy / z, -fy * y / (z * z)]])
        Jcr = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        return Jpc @ Jcr

    def _theta_jacobian(self, lightbar_id, is_upper):
        eps = 1e-4
        th = float(self.x[NA])

        def endpoint(angle):
            xx = self.x.copy()
            xx[NA] = angle
            up, lo = lightbars_of(xx, self.width, self.height)[lightbar_id]
            return up if is_upper else lo

        return (endpoint(th + eps) - endpoint(th - eps)) / (2.0 * eps)

    def make_observation_jacobian(self, lightbar_id):
        if not np.all(np.isfinite(self.x)):
            return np.zeros((4, DOF))
        J = np.zeros((4, DOF))
        R_odom2cam = self.R_cam2odom.T
        armor_id = lightbar_id // 2
        for endpoint in range(2):
            row = endpoint * 2
            is_upper = endpoint == 0
            point_ros = self.upper3d[lightbar_id] if is_upper else self.lower3d[lightbar_id]
            Jp = self._pixel_jacobian(point_ros)
            if Jp is None:
                continue
            Jpos = np.zeros((3, DOF))
            Jpos[0, NX] = 1.0
            Jpos[1, NY] = 1.0
            Jpos[2, NZ] = 1.0
            Jpos[:, NA] = self._theta_jacobian(lightbar_id, is_upper)
            th = float(self.x[NA])
            dir_f = np.array([math.cos(th), math.sin(th), 0.0])
            dir_r = np.array([-math.sin(th), math.cos(th), 0.0])
            if armor_id == 0:
                Jpos[:, NRF] = dir_f
            if armor_id == 2:
                Jpos[:, NRF] = -dir_f
            if armor_id == 1:
                Jpos[:, NRL] = dir_r
            if armor_id == 3:
                Jpos[:, NRL] = -dir_r
            if armor_id in (1, 3):
                Jpos[2, NHL] = 1.0
            J[row:row + 2, :] = Jp @ R_odom2cam @ Jpos
        return J

    # ------------------------------------------------------------------ EKF
    def predict(self, dt):
        nx = self.x.copy()
        nx[NX] += nx[NVX] * dt
        nx[NY] += nx[NVY] * dt
        nx[NZ] += nx[NVZ] * dt
        nx[NA] = limit_rad(nx[NA] + nx[NW] * dt)
        F = np.eye(DOF)
        F[NX, NVX] = dt
        F[NY, NVY] = dt
        F[NZ, NVZ] = dt
        F[NA, NW] = dt
        self.x = nx
        self.P = F @ self.P @ F.T + np.diag(self.q_diag)
        self.observable_update()

    def _update_one(self, upper, lower, lightbar_id):
        pred_u = self.upper2d[lightbar_id]
        pred_l = self.lower2d[lightbar_id]
        innov = np.array([upper[0] - pred_u[0], upper[1] - pred_u[1],
                          lower[0] - pred_l[0], lower[1] - pred_l[1]])
        self.last_innov_norms.append(float(np.hypot(np.hypot(innov[0], innov[1]), np.hypot(innov[2], innov[3]))))
        H = self.make_observation_jacobian(lightbar_id)
        if not np.all(np.isfinite(H)):
            return
        prior_x = self.x.copy()
        prior_P = self.P.copy()
        S = H @ prior_P @ H.T + self.r_obs * np.eye(4)
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        K = prior_P @ H.T @ S_inv
        post_x = prior_x + K @ innov
        if not np.all(np.isfinite(post_x)):
            return
        post_x[NA] = limit_rad(post_x[NA])
        post_x[NRF] = float(np.clip(post_x[NRF], RF_MIN, RF_MAX))
        post_x[NRL] = float(np.clip(post_x[NRL], RF_MIN, RF_MAX))
        post_x[NHL] = float(np.clip(post_x[NHL], HL_MIN, HL_MAX))
        post_x[NVX] = float(np.clip(post_x[NVX], -10.0, 10.0))
        post_x[NVY] = float(np.clip(post_x[NVY], -10.0, 10.0))
        I = np.eye(DOF)
        C = I - K @ H
        post_P = C @ prior_P @ C.T + K * self.r_obs @ K.T
        post_P = 0.5 * (post_P + post_P.T)
        self.x = post_x
        self.P = post_P
        self.observable_update()

    def correct(self, armors, lightbars=()):
        """armors: list of dict(tl,bl,br,tr)（已转成南理 tl/tr/br/bl 语义）。"""
        self.observable_update()
        if not armors and not lightbars:
            return
        # Step 1：找锚（四角误差和最小的完整装甲板）
        anchor = None
        anchor_id = -1
        best_err = float("inf")
        for a in armors:
            for aid in range(4):
                l_id, r_id = aid * 2, aid * 2 + 1
                if not (self.visible[l_id] and self.visible[r_id]):
                    continue
                err = (np.sum((np.array(a["tl"]) - self.upper2d[l_id]) ** 2)
                       + np.sum((np.array(a["bl"]) - self.lower2d[l_id]) ** 2)
                       + np.sum((np.array(a["tr"]) - self.upper2d[r_id]) ** 2)
                       + np.sum((np.array(a["br"]) - self.lower2d[r_id]) ** 2))
                if err < best_err:
                    best_err, anchor_id, anchor = err, aid, a
        if anchor is None:
            return
        # Step 2：收集灯条，按 upper.x 排序（稳定排序；同 x 时保持顺序）
        entries = []
        for a in armors:
            entries.append({"id": -1, "up": np.array(a["tl"], float), "lo": np.array(a["bl"], float)})
            entries.append({"id": -1, "up": np.array(a["tr"], float), "lo": np.array(a["br"], float)})
        for lb in lightbars:
            entries.append({"id": -1, "up": np.array(lb[0], float), "lo": np.array(lb[1], float)})
        order = sorted(range(len(entries)), key=lambda i: entries[i]["up"][0])
        entries = [entries[i] for i in order]
        # Step 3：锚定位 + 递推 id
        al = min(range(len(entries)), key=lambda i: abs(entries[i]["up"][0] - anchor["tl"][0]))
        ar = min(range(len(entries)), key=lambda i: abs(entries[i]["up"][0] - anchor["tr"][0]))
        entries[al]["id"] = anchor_id * 2
        entries[ar]["id"] = anchor_id * 2 + 1
        for i in range(al + 1, len(entries)):
            entries[i]["id"] = (entries[i - 1]["id"] + 1) % 8
        for i in range(al, 0, -1):
            entries[i - 1]["id"] = (entries[i]["id"] - 1 + 8) % 8
        # Step 4：逐灯条更新
        self.last_tracked = []
        self.last_innov_norms = []
        self.last_ids = [int(e["id"]) for e in entries]
        for e in entries:
            self._update_one(e["up"], e["lo"], int(e["id"]))
            self.last_tracked.append((int(e["id"]), e["up"]))
        self.update_count += 1

    # ------------------------------------------------------------------ init（RobustPnp + yaw 重投影）
    def init(self, armors, t_now):
        if not armors:
            return False
        # 选最宽的检测
        def width_of(a):
            return abs(a["tr"][0] - a["tl"][0])
        a = max(armors, key=width_of)
        shape_cv = np.array([[-0.5 * self.width, -0.5 * self.height, 0.0],
                             [-0.5 * self.width, +0.5 * self.height, 0.0],
                             [+0.5 * self.width, +0.5 * self.height, 0.0],
                             [+0.5 * self.width, -0.5 * self.height, 0.0]], float)
        img_pts = np.array([a["tl"], a["bl"], a["br"], a["tr"]], float)
        K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], float)
        D = np.array([self.k1, self.k2, self.p1, self.p2, self.k3], float)
        try:
            ok, rvecs, tvecs, errors = cv2.solvePnPGeneric(
                shape_cv.reshape(-1, 3), img_pts.reshape(-1, 2), K, D, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return False
        if not ok or len(rvecs) == 0:
            return False
        M = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)

        def opencv2ros_pos(p):
            return np.array([p[2], -p[0], -p[1]], float)

        def opencv2ros_rot(R):
            return M @ R @ M.T

        best = None
        best_err = float("inf")
        for i in range(len(rvecs)):
            tc = tvecs[i].ravel()
            if tc[2] <= 0.0:
                continue
            Rcv, _ = cv2.Rodrigues(rvecs[i])
            R_cam_armor = opencv2ros_rot(Rcv)
            t_cam_armor = opencv2ros_pos(tc)
            back_dir = R_cam_armor[:, 0]
            cam_to_armor = t_cam_armor / np.linalg.norm(t_cam_armor)
            if float(np.dot(back_dir, cam_to_armor)) <= 0.0:
                continue
            R_odom_armor = self.R_cam2odom @ R_cam_armor
            pitch = float(eulers(R_odom_armor, 2, 1, 0)[1])
            if abs(pitch - K_ARMOR_PITCH) > 40.0 * DEG:
                continue
            err = float(np.ravel(errors)[i]) if i < len(errors) else 0.0
            if err < best_err:
                best_err = err
                best = (R_odom_armor, R_cam_armor, t_cam_armor)
        if best is None:
            return False
        R_odom_armor, R_cam_armor, t_cam_armor = best
        t_odom_armor = self.R_cam2odom @ t_cam_armor
        ypr = eulers(R_odom_armor, 2, 1, 0)
        origin_yaw, origin_pitch = float(ypr[0]), float(ypr[1])

        # 重投影 yaw 优化：±30°, 1° 步长 + 三点二次插值（pnp_solution.cpp 169-268）
        def reproj_err(yaw):
            R_oa = _euler_R(yaw, origin_pitch, 0.0)
            R_ca = self.R_cam2odom.T @ R_oa
            t_ca = self.R_cam2odom.T @ t_odom_armor
            # shape to camera OpenCV frame
            M2 = M
            R_cv = M2.T @ R_ca @ M2
            t_cv = M2.T @ t_ca
            pts_cv = (R_cv @ shape_cv.T).T + t_cv
            if np.any(pts_cv[:, 2] <= 0.05):
                return None
            zz = 1.0 / pts_cv[:, 2]
            xn, yn = pts_cv[:, 0] * zz, pts_cv[:, 1] * zz
            r2 = xn * xn + yn * yn
            radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2
            xd = xn * radial + 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn)
            yd = yn * radial + self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn
            uv = np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], axis=1)
            return float(np.sum(np.linalg.norm(uv - img_pts, axis=1)))

        opt_yaw, opt_err = origin_yaw, float("inf")
        best_i = 0
        for i in range(61):                       # -30°..+30°, step 1°
            yaw = origin_yaw + (i - 30) * DEG
            e = reproj_err(yaw)
            if e is not None and e < opt_err:
                opt_yaw, opt_err, best_i = yaw, e, i
        step = DEG
        e_lo = reproj_err(opt_yaw - step)
        e_hi = reproj_err(opt_yaw + step)
        if e_lo is not None and e_hi is not None:
            denom = e_lo - 2.0 * opt_err + e_hi + 1e-9
            if abs(denom) > 1e-12:
                y_ref = opt_yaw + step * 0.5 * (e_lo - e_hi) / denom
                e_ref = reproj_err(y_ref)
                if e_ref is not None and e_ref < opt_err:
                    opt_yaw = y_ref
        R_odom_armor = _euler_R(opt_yaw, origin_pitch, 0.0)

        # armor2center：绕装甲板 y 轴 -15° 旋转 UnitX
        axis = R_odom_armor[:, 1]
        ux = R_odom_armor[:, 0]
        c, s = math.cos(-K_ARMOR_PITCH), math.sin(-K_ARMOR_PITCH)
        a2c = (ux * c + np.cross(axis, ux) * s + axis * np.dot(axis, ux) * (1 - c))
        a2c = a2c / (np.linalg.norm(a2c) + 1e-12)
        yaw = limit_rad(float(math.atan2(-a2c[1], -a2c[0])))
        center = t_odom_armor + 0.2 * a2c

        # 选可见板更多的朝向（yaw vs yaw+π）
        self.x[:] = 0.0
        self.x[NX] = center[0]
        self.x[NY] = center[1]
        self.x[NZ] = center[2]
        self.x[NA] = yaw
        self.x[NRF] = 0.2
        self.x[NRL] = 0.2
        self.x[NHL] = 0.0
        self.observable_update()
        orig_cnt = int(np.sum(self.visible[0::2] & self.visible[1::2]))
        alt = limit_rad(yaw + math.pi)
        x2 = self.x.copy()
        x2[NA] = alt
        self.observable_update(x2)
        alt_cnt = int(np.sum(self.visible[0::2] & self.visible[1::2]))
        if alt_cnt > orig_cnt:
            self.x[NA] = alt
        self.P = np.diag(P0_DIAG.copy())
        self.observable_update()
        self.update_count = 0
        self.init_t = float(t_now)
        self.diverged_flag = False
        return True

    # ------------------------------------------------------------------ status
    def converge(self, t_now) -> bool:
        if self.update_count < 10:
            return False
        if self.P[NX, NX] > 1.0 or self.P[NY, NY] > 1.0:
            return False
        if self.init_t is None or (float(t_now) - self.init_t) < 0.1:
            return False
        return True

    def diverged(self) -> bool:
        x, P = self.x, self.P
        conds = [P[NX, NX] > 150.0, P[NY, NY] > 150.0,
                 abs(x[NX]) > 15.0, abs(x[NY]) > 15.0, abs(x[NZ]) > 2.0,
                 abs(x[NW]) > 10.0 * math.pi,
                 abs(x[NVX]) > 5.0, abs(x[NVY]) > 5.0, abs(x[NVZ]) > 1.0,
                 bool(np.any(np.isnan(x))), not bool(np.all(np.isfinite(x)))]
        return any(conds)

    def state(self):
        return self.x.copy()


# --------------------------------------------------------------------------- trackable
class NJTrackable:
    """Trackable（trackable.hpp）：按值持有的状态快照；jump_into 原地外推。"""

    def __init__(self, x, timestamp):
        self.x = np.asarray(x, float).copy()
        self.timestamp = float(timestamp)

    def clone(self):
        return NJTrackable(self.x, self.timestamp)

    def jump_into(self, seconds):
        x = self.x
        x[NX] += x[NVX] * seconds
        x[NY] += x[NVY] * seconds
        x[NZ] += x[NVZ] * seconds
        x[NA] = limit_rad(x[NA] + x[NW] * seconds)
        self.timestamp += seconds

    def center(self):
        return self.x[NX:NZ + 1].copy()

    def omega(self):
        return float(self.x[NW])

    def aimpoints(self):
        return [c for c, _ in armor_poses(self.x)]


# --------------------------------------------------------------------------- fire control
def yaw_angle(center, armor):
    c = np.asarray(center, float)
    a = np.asarray(armor, float)
    v1 = np.array([-c[0], -c[1]])
    v2 = np.array([-c[0] + a[0], -c[1] + a[1]])
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-6:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
    ang = math.acos(cos_t)
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    return ang if cross >= 0 else -ang


def _wrap(a):
    return limit_rad(a)


def get_attack_window(trackable, max_yaw_vel, max_yaw_acc,
                      degraded=DEGRADED_OMEGA, redundancy=WINDOW_REDUNDANCY):
    """fire_control.cpp get_attack_window 逐行。"""
    omega = abs(trackable.omega())
    if omega < 0.1:
        return math.inf
    if omega > degraded:
        return float("nan")
    if max_yaw_vel <= 0.0 or max_yaw_acc <= 0.0:
        return math.inf
    center = trackable.center()
    aimpoints = trackable.aimpoints()
    r = math.hypot(aimpoints[0][0] - center[0], aimpoints[0][1] - center[1])
    d = math.hypot(center[0], center[1])
    if r <= 0.0 or d <= 0.0:
        return math.inf
    half_angle = math.pi / 4.0
    L = math.sqrt(d * d + r * r - 2.0 * d * r * math.cos(half_angle))
    A = math.asin(r * math.sin(half_angle) / L)
    stroke = 2.0 * A
    cycle_time = math.pi / (2.0 * omega)
    v_track = stroke / cycle_time
    v_max = max_yaw_vel * redundancy
    a_max = max_yaw_acc * redundancy
    if math.sqrt(stroke * a_max) <= v_max + v_track:
        stable = stroke - 2.0 * v_track * math.sqrt(stroke / a_max)
    else:
        stable = v_max * stroke / (v_max + v_track) - v_track * (v_max + v_track) / a_max
    stable = max(stable, 0.0)
    phi = stable * 0.5
    sin_sum = (d / r) * math.sin(phi)
    if sin_sum >= 1.0:
        half = math.inf
    else:
        half = math.asin(sin_sum) - phi
    return min(ATTACK_WINDOW / 2.0, half)


def boundary_point(center, aimpoints, offset):
    incoming = None
    best = float("inf")
    for i, p in enumerate(aimpoints):
        delta = _wrap(yaw_angle(center, p))
        if ((offset > 0) == (delta > 0)) and abs(delta) < best:
            best = abs(delta)
            incoming = i
    if incoming is not None:
        radius = math.hypot(aimpoints[incoming][0] - center[0], aimpoints[incoming][1] - center[1])
        z = aimpoints[incoming][2]
    else:
        radius = math.hypot(aimpoints[0][0] - center[0], aimpoints[0][1] - center[1])
        z = center[2]
    angle = math.atan2(-center[1], -center[0]) + offset
    return np.array([center[0] + radius * math.cos(angle),
                     center[1] + radius * math.sin(angle), z])


class NJFireController:
    """FireController（fire_control.cpp）逐行：选板状态 + 弹道迭代 + 退化/预瞄。"""

    def __init__(self, v0=22.5, shoot_delay=SHOOT_DELAY,
                 attack_preaim=ATTACK_PREAIM, degraded=DEGRADED_OMEGA,
                 yaw_tol=YAW_TOL, pitch_tol=PITCH_TOL):
        self.v0 = float(v0)
        self.shoot_delay = float(shoot_delay)
        self.attack_preaim = bool(attack_preaim)
        self.degraded = float(degraded)
        self.yaw_tol = float(yaw_tol)
        self.pitch_tol = float(pitch_tol)
        self.last_idx = -1
        self.max_vel = 3.0
        self.max_acc = 100.0

    # -- capability（component.cpp 242-258，gyro 已是 odom z 角速度）
    def update_capability(self, yaw_rate_rad_s, dt):
        v = abs(float(yaw_rate_rad_s))
        self.max_vel = max(self.max_vel, v)
        if dt > 1e-6:
            self.max_acc = max(self.max_acc, v / dt)

    # -- evaluate_armor（只改 last_idx）
    def evaluate_armor(self, trackable, omega):
        aimpoints = trackable.aimpoints()
        center = trackable.center()
        dynamic = get_attack_window(trackable, self.max_vel, self.max_acc, self.degraded)
        if isinstance(dynamic, float) and math.isnan(dynamic):
            self.last_idx = -1
            return "degraded", 0.0
        half_window = min(ATTACK_WINDOW / 2.0, dynamic)
        enter = half_window * (1.0 - WINDOW_HYSTERESIS)
        exit_ = half_window * (1.0 + WINDOW_HYSTERESIS)
        n = len(aimpoints)
        if 0 <= self.last_idx < n:
            delta = _wrap(yaw_angle(center, aimpoints[self.last_idx]))
            if abs(delta) <= exit_:
                return "armor", self.last_idx
        best_i, best_d = -1, float("inf")
        for i in range(n):
            delta = _wrap(yaw_angle(center, aimpoints[i]))
            ad = abs(delta)
            if ad <= enter and ad < best_d:
                best_d, best_i = ad, i
        if best_i >= 0:
            self.last_idx = best_i
            return "armor", best_i
        self.last_idx = -1
        boundary = half_window if omega < 0 else -half_window
        return "pre_aim", boundary

    def armor_on_ray(self, center, aimpoints):
        cd = math.hypot(center[0], center[1])
        if cd <= 1e-6:
            return False
        for a in aimpoints:
            if abs(yaw_angle(center, a)) >= math.pi / 2.0:
                continue
            if abs(a[0] * center[1] - a[1] * center[0]) / cd <= self.yaw_tol:
                return True
        return False

    # -- trajectory_solution.cpp
    def _traj_estimate(self, pitch, d):
        vx = self.v0 * math.cos(pitch)
        vy = self.v0 * math.sin(pitch)
        x = y = t = 0.0
        px = py = pt = 0.0
        while x < d:
            px, py, pt = x, y, t
            v = math.hypot(vx, vy)
            vx -= TRAJ_K * v * vx * TRAJ_DT
            vy -= (TRAJ_G + TRAJ_K * v * vy) * TRAJ_DT
            x += vx * TRAJ_DT
            y += vy * TRAJ_DT
            t += TRAJ_DT
            if t > 4.0 or vx <= 0.1:
                break
        if x >= d and x > px:
            r = (d - px) / (x - px)
            return py + (y - py) * r, pt + (t - pt) * r
        return y, t

    def trajectory(self, point):
        d = math.hypot(point[0], point[1])
        if self.v0 <= 0 or d <= 0:
            return None
        yaw = math.atan2(point[1], point[0])
        target_h = float(point[2])
        pitch = math.atan2(target_h, d)
        for _ in range(10):
            h, t = self._traj_estimate(pitch, d)
            err = target_h - h
            if abs(err) < 0.001:
                return {"fly_time": t, "yaw": yaw, "pitch": -pitch}
            pitch += math.atan2(err, d)
            if abs(pitch) > 80.0 / 57.3:
                break
        return None

    # -- aim（fire_control.cpp 310-443；now_ts = 控制周期当前时刻）
    def aim(self, trackable, now_ts):
        center0 = trackable.center()
        distance = float(np.linalg.norm(center0))
        fly_time = distance / self.v0 if self.v0 > 0 else float("inf")
        increment = self.shoot_delay + (float(now_ts) - trackable.timestamp)

        future = trackable.clone()
        future.jump_into(fly_time + increment)
        omega_f = future.omega()
        mode, val = self.evaluate_armor(future, omega_f)
        if mode == "none":
            return None
        degraded = (mode == "degraded")
        boundary = (mode == "pre_aim")
        aim_selected = self.last_idx if mode == "armor" else -1
        pre_aim_offset = float(val) if boundary else 0.0

        new_time = fly_time
        center = None
        attack = None
        yaw = pitch = 0.0
        solution = None
        for _ in range(5):
            clone = trackable.clone()
            clone.jump_into(new_time + increment)
            center = clone.center()
            if degraded:
                aimpoints = clone.aimpoints()
                attack = center
            elif boundary:
                attack = boundary_point(center, clone.aimpoints(), pre_aim_offset)
            else:
                attack = clone.aimpoints()[aim_selected]
            solution = self.trajectory(attack)
            if solution is None:
                return None
            prev = new_time
            new_time = solution["fly_time"]
            yaw = solution["yaw"]
            pitch = solution["pitch"]
            if abs(new_time - prev) < 0.001:
                break

        # 射击评估（对当前云台角做，这里返回需要的信息；实际门控需传当前 gimbal yaw/pitch）
        if degraded:
            shoot = self.armor_on_ray(center, clone.aimpoints())
        elif boundary and not self.attack_preaim:
            shoot = False
        else:
            shoot = True  # 由 ShootEvaluator 在调用侧用当前云台姿态评估
        return {"yaw": yaw, "pitch": pitch, "fly_time": new_time,
                "horizon": increment + new_time, "degraded": degraded, "pre_aim": boundary,
                "attack": attack, "center": center, "shoot": shoot,
                "aim_idx": aim_selected, "mode": mode}
