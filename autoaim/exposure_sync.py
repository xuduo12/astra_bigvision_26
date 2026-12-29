# -*- coding: utf-8 -*-
"""在线曝光时刻—编码器查询对齐自校准（纯软件、自适应队列积压深度，不依赖固定延迟假设）。

背景（2026-12-26 真机 trace 042640 / 044746 实测）：
DahengCamera 的 ``t_capture = get_image 返回时刻 t_grab - 0.5*exp``，而 ``t_grab`` 是主循环从 SDK
队列弹出帧的时刻——队列积压 65–80ms 时（慢循环 65fps）``t_cap_raw`` 比真实曝光晚 ~80ms；
主循环提速后不积压（81.5fps）时 ``t_cap_raw`` 仅比真实曝光晚 ~2ms。
写死固定补偿（例如 65ms）会在切换帧率/队列状态后产生数十 ms 的编码器角相位错配，闭环在 2Hz 附近
形成极限环自激振荡（静止靶 yaw 摇晃 20–25 秒才停）。

本模块用“同一锁定目标像素偏角 phi_px 在编码器对齐后其绝对方位应恒定（去趋势残差最小）”为判据，
在滑动窗口内对候选查询偏移 lag 做向量化最小二乘搜索并平滑更新 ``lag_ms``。
仅在窗口内样本充足、同一锁定 ID 无切换且云台存在运动激励（角速度 RMS 达标）时更新；
静止不动时无法观测 lag，保持已收敛值不变，绝不盲漂。
"""

from collections import deque
import numpy as np


def interp_linear(hist_t, hist_y, q):
    """对有序 hist_t/hist_y 做线性插值（q 可一维/二维 ndarray），超出范围返回 nan。"""
    q_arr = np.asarray(q, dtype=float)
    ht = np.asarray(hist_t, dtype=float)
    hy = np.asarray(hist_y, dtype=float)
    flat = q_arr.reshape(-1)
    out = np.full(flat.shape, np.nan, dtype=float)
    m = (flat >= ht[0]) & (flat <= ht[-1])
    if np.any(m):
        fm = flat[m]
        idx = np.searchsorted(ht, fm, side="right") - 1
        idx = np.clip(idx, 0, len(ht) - 2)
        t0 = ht[idx]; t1 = ht[idx + 1]
        dt = np.maximum(t1 - t0, 1e-9)
        f = np.clip((fm - t0) / dt, 0.0, 1.0)
        out[m] = hy[idx] + f * (hy[idx + 1] - hy[idx])
    return out.reshape(q_arr.shape)


class ExposureLagCalibrator:
    """滑窗在线估计编码器查询相对 ``t_cap_raw`` 应回退的毫秒数 lag_ms（t_query = t_cap_raw - lag_ms/1000）。"""

    def __init__(self, init_lag_ms=8.0, min_lag_ms=0.0, max_lag_ms=120.0,
                 win_s=0.50, min_samples=24, min_rate_rms_dps=4.0,
                 search_half_ms=16.0, update_interval_s=0.08):
        self.lag_ms = float(init_lag_ms)
        self.min_lag_ms = float(min_lag_ms)
        self.max_lag_ms = float(max_lag_ms)
        self.win_s = float(win_s)
        self.min_samples = int(min_samples)
        self.min_rate_rms_dps = float(min_rate_rms_dps)
        self.search_half_ms = float(search_half_ms)
        self.update_interval_s = float(update_interval_s)
        self.samples = deque()      # (t_cap_raw, phi_px, lock_id)
        self.last_update_t = None
        self.updates = 0
        self.last_best_ms = self.lag_ms

    def update(self, t_now, t_cap_raw, phi_px, lock_id, hist_t, hist_y, enabled=True):
        t_now = float(t_now)
        t_raw = float(t_cap_raw)
        self.samples.append((t_raw, float(phi_px), lock_id))
        while self.samples and t_raw - self.samples[0][0] > self.win_s + 0.05:
            self.samples.popleft()
        if not enabled:
            return self.lag_ms
        if self.last_update_t is not None and (t_now - self.last_update_t) < self.update_interval_s:
            return self.lag_ms
        if len(self.samples) < self.min_samples or lock_id is None:
            return self.lag_ms

        n = len(self.samples)
        t_arr = np.fromiter((s[0] for s in self.samples), dtype=float, count=n)
        phi_arr = np.fromiter((s[1] for s in self.samples), dtype=float, count=n)
        lid = self.samples[-1][2]
        # 同一锁定 ID 连续观测（中间无切板）才用于对齐评估
        if any(s[2] != lid for s in self.samples):
            return self.lag_ms
        if (t_arr[-1] - t_arr[0]) < min(0.30, self.win_s * 0.75):
            return self.lag_ms
        ht = np.asarray(hist_t, dtype=float)
        hy = np.asarray(hist_y, dtype=float)
        if len(ht) < 10 or ht[-1] - ht[0] < 0.5:
            return self.lag_ms

        # 编码器运动激励检查（无运动激励时无法辨识 lag，保持已收敛值）
        g_now = interp_linear(ht, hy, t_arr - self.lag_ms / 1000.0)
        if not np.all(np.isfinite(g_now)):
            return self.lag_ms
        v = np.diff(g_now) / np.maximum(np.diff(t_arr), 1e-4)
        if math_sqrt_mean_sq(v) < self.min_rate_rms_dps:
            return self.lag_ms

        offs = np.linspace(-self.search_half_ms, self.search_half_ms, 33)
        cands = np.clip(self.lag_ms + offs, self.min_lag_ms, self.max_lag_ms)
        tq = t_arr[None, :] - (cands[:, None] / 1000.0)   # (C, N)
        # 只保留所有采样点都落在编码器快照覆盖范围内的候选，避免越界插值污染或阻断收敛
        ok_rows = np.all((tq >= ht[0]) & (tq <= ht[-1]), axis=1)
        if not np.any(ok_rows):
            return self.lag_ms
        cands = cands[ok_rows]
        tq = tq[ok_rows]
        G = interp_linear(ht, hy, tq)                     # (C, N)
        Y = G - phi_arr[None, :]                          # yaw_est = g_q - phi_px
        # 去线性趋势（允许慢漂移，只考察随云台运动产生的同步波动残差）
        ts_c = t_arr - np.mean(t_arr)
        ym = Y - Y.mean(axis=1, keepdims=True)
        denom = max(1e-12, float(np.sum(ts_c * ts_c)))
        slope = (ym @ ts_c) / denom
        res = ym - slope[:, None] * ts_c[None, :]
        mse = np.mean(res * res, axis=1)
        idx_best = int(np.argmin(mse))
        best = float(cands[idx_best])
        self.last_best_ms = best
        self.last_update_t = t_now
        self.updates += 1
        new_lag = self.lag_ms + 0.35 * (best - self.lag_ms)
        # 单次更新步长限幅 ±4ms，平滑无冲击
        step = max(-4.0, min(4.0, new_lag - self.lag_ms))
        self.lag_ms = max(self.min_lag_ms, min(self.max_lag_ms, self.lag_ms + step))
        return self.lag_ms


def math_sqrt_mean_sq(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0
