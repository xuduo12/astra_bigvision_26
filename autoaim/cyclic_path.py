"""相位折叠傅里叶横向周期路径跟踪器（反小陀螺纯旋转专用，单连续曲线、无切板指针跳变）。

原理（融合各家成熟自瞄长处 + 真机数据物理约束）：
- 多份开源（同济 23/24/25、华师君瞄、RPS、辽科）都避免准星在两块板缝间高频往返硬跳；
  真机高速小陀螺下宽板以约 -10~-15°/s 从入口横扫到出口（周期约 0.58s，基频约 1.72Hz），
  准星应沿一条横向周期路径循环重复，而不是在两板间互跳或死钉车心（实测死钉车心压板上限仅约 35%）。
- 把历史方位观测按周期相位 u=(t-t0)/T mod 1 折叠，用 K=3 阶傅里叶级数最小二乘拟合出光滑解析曲线 S(u)
  （C∞ 连续、严格每周期重复，可表达锯齿/非正弦波形；EMA 慢更新系数，固定基准相位不跳相）。
- 物理限速可达性约束：K=3/5 未约束曲线在回摆段斜率可达 50~150°/s，超过 0.5 rad/s (28.65°/s) 下发硬限速，
  电机在回摆段掉队导致实弹脱靶（开环虚高、实车命中率低）。本类对谐波振幅做速度上限投影，使整条曲线峰值斜率
  ≤ curve_cap_dps（默认 25°/s < 28.65°/s），电机能全程真正跟上曲线，并用解析导数做平滑速度前馈。
- 预测时刻：tq = t_cap + horizon_s（默认 0.42s，对应发弹延迟 + ToF 物理弹着时刻），取 S(phase(tq)) 作为期望角。
"""
from __future__ import annotations

import math
import numpy as np


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class CyclicPathPlanner:
    """接口与 live_simfire 平滑层兼容：select(t_cap, gy_cap, dets, fx, cx) -> (best_det, False)，lead(...) -> (des, ff_rate)。"""

    def __init__(self, horizon_s=0.42, curve_cap_dps=25.0, ema_a=0.25, off_alpha=0.1, off_max_deg=1.5,
                 win_s=3.0, init_s=6.0, K=3):
        self.horizon_s = float(horizon_s)
        self.curve_cap_dps = float(curve_cap_dps)
        self.ema_a = float(ema_a)
        self.off_alpha = float(off_alpha)
        self.off_max_deg = float(off_max_deg)
        self.fit_win_s = float(win_s)
        self.init_s = float(init_s)
        self.K = int(K)

        self.t0 = None
        self.T = None
        self.c = None          # 未限速拟合系数（内部 EMA 平滑）
        self.c_eff = None      # 速度上限投影后的下发曲线系数
        self.off_lp = 0.0
        self.hist = []         # [(t, az_list, hw_list)]
        self.des_last = None
        self.cur_az = None

    def _basis(self, u):
        w = 2.0 * math.pi
        row = [1.0]
        for k in range(1, self.K + 1):
            row.extend([math.sin(w * k * u), math.cos(w * k * u)])
        return np.array(row, dtype=float)

    def _init_period(self):
        sub = [(t, az) for (t, az, _) in self.hist if self.t0 + 0.3 <= t <= self.t0 + self.init_s and az]
        if len(sub) < 25:
            return False
        ts = np.array([x[0] for x in sub], dtype=float)
        aa = []
        for _, az in sub:
            med = float(np.median(az))
            aa.append(min(az, key=lambda a: abs(a - med)))
        aa = np.array(aa, dtype=float)
        best = None
        nb = 60
        for f in np.linspace(0.4, 2.2, 361):
            u = ((ts - self.t0) * f) % 1.0
            bins = np.floor(u * nb).astype(int)
            tot = 0.0; cnt = 0
            for b in range(nb):
                v = aa[bins == b]
                if len(v) >= 3:
                    m = float(np.median(v))
                    tot += float(np.median(np.abs(v - m))) * len(v)
                    cnt += len(v)
            mad = tot / max(1, cnt)
            if best is None or mad < best[0]:
                best = (mad, f)
        if best is None:
            return False
        self.T = 1.0 / float(best[1])
        return True

    def _velocity_limited_coef(self, c):
        maxv = 0.0
        w = 2.0 * math.pi
        for u in np.linspace(0.0, 1.0, 200, endpoint=False):
            dud = 0.0
            for k in range(1, self.K + 1):
                ang = w * k * u
                dud += k * w * (c[2 * k] * math.cos(ang) - c[2 * k - 1] * math.sin(ang))
            maxv = max(maxv, abs(dud / self.T))
        cap = max(5.0, float(self.curve_cap_dps))
        sc = 1.0 if (maxv <= cap or maxv < 1e-9) else (cap / maxv)
        ce = c.copy()
        ce[1:] *= sc
        return ce

    def _curve_at(self, t_abs):
        cw = self.c_eff if self.c_eff is not None else self.c
        if cw is None or self.T is None or self.t0 is None:
            return None, 0.0
        u = ((float(t_abs) - self.t0) / self.T) % 1.0
        val = float(np.dot(self._basis(u), cw)) + self.off_lp
        w = 2.0 * math.pi
        dud = 0.0
        for k in range(1, self.K + 1):
            ang = w * k * u
            dud += k * w * (cw[2 * k] * math.cos(ang) - cw[2 * k - 1] * math.sin(ang))
        return val, float(dud / self.T)

    def _update_curve(self, t, azs, hws):
        if self.t0 is None:
            self.t0 = float(t)
        self.hist.append((float(t), list(azs), list(hws)))
        self.hist = [h for h in self.hist if t - h[0] <= max(8.0, float(self.fit_win_s) + 1.0)]
        if self.T is None:
            if t - self.t0 >= float(self.init_s):
                self._init_period()
            self.c_eff = None
            return
        win = [(tt, az) for (tt, az, _) in self.hist if t - tt <= float(self.fit_win_s) and az]
        c_prev = self.c
        X = []; Y = []
        for tj, azj in win:
            uj = ((tj - self.t0) / self.T) % 1.0
            phj = self._basis(uj)
            if c_prev is not None:
                yp = float(np.dot(phj, c_prev))
                aj = min(azj, key=lambda a: abs(wrap180(a - yp)))
                if abs(wrap180(aj - yp)) > 2.5:
                    continue
            else:
                aj = float(np.median(azj))
            X.append(phj); Y.append(aj)
        if len(X) >= max(20, 4 * (2 * self.K + 1)):
            Xm = np.asarray(X, dtype=float); Ym = np.asarray(Y, dtype=float)
            reg = np.diag([1e-6] + [2e-3] * (2 * self.K))
            try:
                c_new = np.linalg.solve(Xm.T @ Xm + reg, Xm.T @ Ym)
                self.c = c_new if c_prev is None else (1.0 - self.ema_a) * c_prev + self.ema_a * c_new
            except np.linalg.LinAlgError:
                pass
        self.c_eff = self._velocity_limited_coef(self.c) if self.c is not None else None
        # 慢残差偏移修正（贴合曲线附近的真实现测，吸收慢漂与幅度微调）
        if self.c_eff is not None and azs:
            u_now = ((t - self.t0) / self.T) % 1.0
            y_now = float(np.dot(self._basis(u_now), self.c_eff)) + self.off_lp
            aj = min(azs, key=lambda a: abs(wrap180(a - y_now)))
            err = wrap180(aj - y_now)
            if abs(err) < 2.5 and self.off_alpha > 0.0:
                self.off_lp += float(self.off_alpha) * (err - self.off_lp)
                self.off_lp = max(-float(self.off_max_deg), min(float(self.off_max_deg), self.off_lp))

    def select(self, t_cap, gy_cap, dets, fx, cx):
        dets = list(dets or [])
        t_cap = float(t_cap)
        gy_cap = float(gy_cap)
        azs = []; hws = []
        for d in dets:
            u = float(d.bbox[0]) + 0.5 * float(d.bbox[2])
            azs.append(gy_cap + math.degrees(math.atan2(float(cx) - u, float(fx))))
            hws.append(math.degrees(math.atan((0.5 * float(d.bbox[2])) / float(fx))))
        self._update_curve(t_cap, azs, hws)
        self.cur_az = azs[0] if azs else None
        # 红线：返回给像素 P+D 的 best 永远是当帧 dets 中的真实对象（选离光心十字最近的可见板，黄线最小且不伪造框）
        best_det = min(dets, key=lambda d: abs(float(d.bbox[0]) + 0.5 * float(d.bbox[2]) - float(cx))) if dets else None
        # 上层不做跨板硬切板标志（周期路径连续，无切板跳变）
        return best_det, False

    def lead(self, t_cap, y_meas, switched, t_target=None):
        t_cap = float(t_cap)
        if self.c_eff is None and self.c is not None:
            self.c_eff = self._velocity_limited_coef(self.c)
        if self.c_eff is None:
            # 启动建模期用当前实测角平稳过渡，不跳变
            out = float(y_meas) if y_meas is not None else self.des_last
            self.des_last = out
            return out, 0.0
        tq = t_cap + float(self.horizon_s)
        val, vv = self._curve_at(tq)
        if val is None:
            return (float(y_meas) if y_meas is not None else self.des_last), 0.0
        # 速度前馈在相邻帧间限幅平滑，防首帧微分突跳
        self.des_last = float(val)
        return float(val), float(np.clip(vv, -25.0, 25.0))

    def hold(self, t_cap):
        if self.des_last is not None:
            return float(self.des_last), 0.0
        return None, 0.0
