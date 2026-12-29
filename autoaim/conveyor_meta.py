"""Meta-MoE hybrid spin planner: online accuracy-gated selection between native ModelSpinPlanner
and a pure position-azimuth periodic conveyor phase predictor (mode='meta_spin').

Motivation (verified on real traces 232017 / 225742 / 212731):
- Native 11D EKF `model_spin` keeps the real crosshair dead-on stationary/slow plates (98~100% hit),
  but on sustained real spin its angular-rate state w often stays stuck near 0 ("4 static pins" local
  minimum): model slot positions absorb sweeping plates without rotating, blind-fire hit drops to ~29%.
- Pure position azimuths (camera exposure encoder yaw + bbox pixel azimuth, std ~0.03 deg) form an
  exceptionally clean periodic conveyor waveform: consecutive plate tracks are time-shifted copies
  separated by slot period T_slot (~0.58s). A future position of any phase slot n at impact time tq is
  `profile_A(tq - (n - n_A)*T_slot)`, i.e. retarded-time lookup on measured track history (pure
  interpolation into past measurements for upcoming slots, bounded OLS linear extrapolation for the
  newest slot). Path lookup accuracy on real tracks: median abs error ~0.19 deg (99.5% on-plate path).
- Instead of hard thresholds deciding static vs spin, MetaSpinPlanner queries BOTH experts at a
  common impact horizon tq, scores their past predictions against subsequently measured plate
  azimuths over a rolling window (meta_win_s), and selects the expert with decisively lower median
  prediction error (margin + minimum dwell hysteresis). Default expert is native model_spin.
"""
from __future__ import annotations

import bisect
import math
import numpy as np


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class _Track:
    __slots__ = ('tid', 'pts', 't0', 't_last', 'phase_n')

    def __init__(self, tid, t, az):
        self.tid = tid
        self.pts = [(float(t), float(az))]
        self.t0 = float(t)
        self.t_last = float(t)
        self.phase_n = None

    def add(self, t, az):
        self.pts.append((float(t), float(az)))
        self.t_last = float(t)


class ConveyorPhaseExpert:
    """Pure position-azimuth periodic conveyor slot predictor with static fallback mode."""

    def __init__(self, l_comp_s=-0.01, l_comp_static_s=0.0, t_slot_prior=0.58, min_w_px=12.0,
                 grace_s=0.09, stick_deg=1.5, sel_min_hold_s=0.12, lead_max_rate_dps=30.0,
                 spin_enter_dps=4.0, spin_exit_dps=2.0, spin_exit_hold_s=0.50,
                 proc_lag_s=0.076, hist_s=4.5):
        self.l_comp_s = float(l_comp_s)
        self.l_comp_static_s = float(l_comp_static_s)
        self.t_slot_prior = float(t_slot_prior)
        self.min_w_px = float(min_w_px)
        self.grace_s = float(grace_s)
        self.stick_deg = float(stick_deg)
        self.sel_min_hold_s = float(sel_min_hold_s)
        self.lead_max_rate_dps = float(lead_max_rate_dps)
        self.spin_enter_dps = float(spin_enter_dps)
        self.spin_exit_dps = float(spin_exit_dps)
        self.spin_exit_hold_s = float(spin_exit_hold_s)
        self.proc_lag_s = float(proc_lag_s)
        self.hist_s = float(hist_s)

        self.active = []
        self.archive = []
        self._next_tid = 1
        self.t_slot_ema = None
        self._pair_lags = []
        self.ref_t0 = None

        self.is_spin = False
        self._spin_low_since = None
        self._spin_high_since = None

        self.sel_n = None
        self.sel_static_tid = None
        self.sel_since = None
        self.cur_az = None
        self.tof_now_s = 0.242
        self.wall_now = None
        self._lead_prev_az = None
        self._lead_prev_t = None
        self._last_target_az = None
        self._last_rate = 0.0
        self.switched_slot = False
        self._ctx_tmpl = None

    def _now_wall(self, t_cap):
        if self.wall_now is not None:
            try:
                if abs(float(self.wall_now) - float(t_cap)) < 1.0:
                    return float(self.wall_now)
            except Exception:
                pass
        return float(t_cap) + self.proc_lag_s

    def _slope(self, tr, win_s=0.30):
        pts = [(t, a) for (t, a) in tr.pts if t >= tr.t_last - win_s]
        if len(pts) < 3:
            return 0.0
        tt = np.array([p[0] for p in pts]); aa = np.array([p[1] for p in pts])
        den = float(np.sum((tt - tt.mean()) ** 2))
        if den <= 1e-6:
            return 0.0
        s = float(np.sum((tt - tt.mean()) * (aa - aa.mean())) / den)
        return max(-40.0, min(40.0, s))

    def _period_locked(self):
        if len(self._pair_lags) < 4:
            return False
        vals = np.array([x[1] for x in self._pair_lags], dtype=float)
        q25, q75 = np.percentile(vals, [25, 75])
        return (q75 - q25) < 0.06

    def _update_period(self, now_t):
        cutoff = now_t - self.hist_s
        recent = [tr for tr in (self.archive + self.active)
                  if len(tr.pts) >= 8 and (tr.t_last - tr.t0) >= 0.18 and tr.t_last >= now_t - 2.5]
        T_prior = self.t_slot_ema if self.t_slot_ema is not None else self.t_slot_prior
        d_lo = max(0.25, T_prior - 0.16); d_hi = min(1.40, T_prior + 0.16)
        grid = np.arange(d_lo, d_hi + 1e-9, 0.005)
        for A in recent:
            ta = np.array([p[0] for p in A.pts]); aa = np.array([p[1] for p in A.pts])
            for B in recent:
                if B.tid <= A.tid:
                    continue
                dt0 = B.t0 - A.t0
                if dt0 < d_lo - 0.12 or dt0 > d_hi + 0.12:
                    continue
                tb = np.array([p[0] for p in B.pts]); ab = np.array([p[1] for p in B.pts])
                best = None
                for D in grid:
                    s0 = max(tb[0], ta[0] + D); s1 = min(tb[-1], ta[-1] + D)
                    if s1 - s0 < 0.12:
                        continue
                    ts = np.linspace(s0, s1, 16)
                    rms = float(np.sqrt(np.mean((np.interp(ts - D, ta, aa) - np.interp(ts, tb, ab)) ** 2)))
                    if best is None or rms < best[1]:
                        best = (D, rms, s1)
                if best is not None and best[1] < 0.45:
                    self._pair_lags.append((best[2], float(best[0])))
        while self._pair_lags and self._pair_lags[0][0] < cutoff:
            self._pair_lags.pop(0)
        if len(self._pair_lags) >= 4:
            vals = np.array([x[1] for x in self._pair_lags], dtype=float)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            inl = vals[np.abs(vals - med) <= max(0.03, 3.0 * mad)]
            t_hat = float(np.median(inl)) if len(inl) >= 3 else med
            if self.t_slot_ema is None:
                self.t_slot_ema = t_hat
                if self.ref_t0 is None:
                    self.ref_t0 = t_hat * round(now_t / t_hat)
            else:
                self.t_slot_ema = 0.9 * self.t_slot_ema + 0.1 * t_hat
            for tr in self.active + self.archive:
                if tr.phase_n is None:
                    tr.phase_n = int(round((tr.t0 - self.ref_t0) / self.t_slot_ema))

    def _update_motion_state(self, now_t, t_cap):
        fresh = [tr for tr in self.active if (t_cap - tr.t_last) <= 0.10 and (tr.t_last - tr.t0) >= 0.25 and len(tr.pts) >= 10]
        sls = [abs(self._slope(tr, 0.35)) for tr in fresh]
        med_v = float(np.median(sls)) if sls else 0.0
        p_ok = self._period_locked()
        if not self.is_spin:
            if (med_v >= self.spin_enter_dps) and (self.t_slot_ema is not None) and p_ok:
                if self._spin_high_since is None:
                    self._spin_high_since = now_t
                if (now_t - self._spin_high_since) >= 0.15:
                    self.is_spin = True
                    self._spin_low_since = None
                    self.sel_n = None
            else:
                self._spin_high_since = None
        else:
            if (med_v < self.spin_exit_dps) or not p_ok:
                if self._spin_low_since is None:
                    self._spin_low_since = now_t
                if (now_t - self._spin_low_since) >= self.spin_exit_hold_s:
                    self.is_spin = False
                    self._spin_high_since = None
                    self.sel_static_tid = None
            else:
                self._spin_low_since = None

    def _sample_curve_at(self, tmpl, s):
        pts = tmpl.pts
        ts = [p[0] for p in pts]
        if ts[0] <= s <= ts[-1]:
            arr_t = np.array(ts); arr_a = np.array([p[1] for p in pts])
            return float(np.interp(s, arr_t, arr_a))
        if s > ts[-1]:
            if s - ts[-1] > 0.60:
                return None
            rec = [(t, a) for (t, a) in pts if t >= pts[-1][0] - 0.35]
        else:
            if ts[0] - s > 0.60:
                return None
            rec = [(t, a) for (t, a) in pts if t <= ts[0] + 0.35]
        if len(rec) < 3:
            return float(pts[0][1] if s < ts[0] else pts[-1][1])
        tt = np.array([p[0] for p in rec]); aa = np.array([p[1] for p in rec])
        tm = float(tt.mean()); am = float(aa.mean()); den = float(np.sum((tt - tm) ** 2))
        sl = max(-22.0, min(22.0, float(np.sum((tt - tm) * (aa - am)) / den))) if den > 1e-6 else 0.0
        return float(am + sl * (s - tm))

    def _eval_slot_n(self, n, tq, now_t):
        T = self.t_slot_ema
        if T is None or self._ctx_tmpl is None or self._ctx_tmpl.phase_n is None:
            return None
        tmpl = self._ctx_tmpl
        s = float(tq) - (int(n) - int(tmpl.phase_n)) * T
        return self._sample_curve_at(tmpl, s)

    def _pick_template(self, now_t):
        fresh = [tr for tr in self.active if (now_t - tr.t_last) <= 0.15 and len(tr.pts) >= 6 and (tr.t_last - tr.t0) >= 0.18]
        if not fresh:
            fresh = [tr for tr in self.active if (now_t - tr.t_last) <= 0.15 and len(tr.pts) >= 3]
        if not fresh:
            return None
        return max(fresh, key=lambda tr: (tr.t_last - tr.t0, -abs(tr.t_last - now_t)))

    def select(self, t_cap, gy_cap, dets, fx, cx):
        t_cap = float(t_cap)
        gy = float(gy_cap) if gy_cap is not None else (self.cur_az if self.cur_az is not None else 0.0)
        self.cur_az = gy

        obs = []
        for d in (dets or []):
            try:
                b = d.bbox; w_px = float(b[2])
                if w_px < self.min_w_px:
                    continue
                u = float(b[0]) + 0.5 * w_px
                az = gy + math.degrees(math.atan2(float(cx) - u, float(fx)))
                obs.append((az, w_px, d))
            except Exception:
                continue

        still = []
        for tr in self.active:
            if t_cap - tr.t_last > self.grace_s:
                self.archive.append(tr)
            else:
                still.append(tr)
        self.active = still

        cands = []
        for i, (az, w_px, d) in enumerate(obs):
            for j, tr in enumerate(self.active):
                dt = t_cap - tr.t_last
                if dt < 0.001 or dt > self.grace_s:
                    continue
                dd = abs(_wrap180(az - tr.pts[-1][1]))
                gate = max(0.9, min(2.0, 35.0 * dt))
                if dd < gate:
                    cands.append((dd, i, j))
        cands.sort(key=lambda z: z[0])
        used_o = set(); used_t = set()
        for dd, i, j in cands:
            if i in used_o or j in used_t:
                continue
            used_o.add(i); used_t.add(j)
            self.active[j].add(t_cap, obs[i][0])
        for i, (az, w_px, d) in enumerate(obs):
            if i not in used_o:
                tr = _Track(self._next_tid, t_cap, az)
                if self.t_slot_ema is not None and self.ref_t0 is not None:
                    tr.phase_n = int(round((tr.t0 - self.ref_t0) / self.t_slot_ema))
                self.active.append(tr)
                self._next_tid += 1
        cutoff = t_cap - self.hist_s
        self.archive = [tr for tr in self.archive if tr.t_last >= cutoff]

        if self.is_spin and (self.t_slot_ema is None or (t_cap - getattr(self, '_last_per_t', -1.0)) >= 0.06):
            self._update_period(t_cap)
            self._last_per_t = t_cap
        elif self.t_slot_ema is None and len(self.archive) >= 3:
            self._update_period(t_cap)
            self._last_per_t = t_cap

        tw = self._now_wall(t_cap)
        self._update_motion_state(tw, t_cap)
        self.switched_slot = False

        if self.is_spin:
            if self.t_slot_ema is not None and self.ref_t0 is not None:
                for tr in self.active + self.archive:
                    if tr.phase_n is None:
                        tr.phase_n = int(round((tr.t0 - self.ref_t0) / self.t_slot_ema))
            tmpl = self._pick_template(tw)
            self._ctx_tmpl = tmpl
            tq = tw + self.l_comp_s + float(self.tof_now_s or 0.242)
            prev_sel = self.sel_n
            if tmpl is not None and self.t_slot_ema is not None:
                n_lo = int(tmpl.phase_n) - 5; n_hi = int(tmpl.phase_n) + 5
                cand_list = []
                for n in range(n_lo, n_hi + 1):
                    az_n = self._eval_slot_n(n, tq, tw)
                    if az_n is not None:
                        cand_list.append((n, az_n))
                if self.sel_n is None:
                    best = min(cand_list, key=lambda x: abs(_wrap180(x[1] - gy))) if cand_list else None
                    self.sel_n = best[0] if best else None
                elif cand_list:
                    cur_az_n = self._eval_slot_n(self.sel_n, tq, tw)
                    best_n = self.sel_n
                    best_sc = (abs(_wrap180(cur_az_n - gy)) - self.stick_deg) if cur_az_n is not None else 1e9
                    for n, az_n in cand_list:
                        sc = abs(_wrap180(az_n - gy))
                        if sc < best_sc - 1e-6:
                            best_sc = sc; best_n = n
                    if (best_n != self.sel_n and self.sel_since is not None
                            and (tw - self.sel_since) < self.sel_min_hold_s):
                        best_n = self.sel_n
                    self.sel_n = best_n
            if prev_sel is not None and self.sel_n is not None and self.sel_n != prev_sel:
                self.switched_slot = True
            if self.sel_n != prev_sel or self.sel_since is None:
                self.sel_since = tw
            az_tq = self._eval_slot_n(self.sel_n, tq, tw) if self.sel_n is not None else None
        else:
            prev_tid = self.sel_static_tid
            cur_tr = next((tr for tr in self.active if tr.tid == self.sel_static_tid and (t_cap - tr.t_last) <= 0.12 and len(tr.pts) >= 2), None)
            best_tr = cur_tr
            if best_tr is None:
                fresh = [tr for tr in self.active if len(tr.pts) >= 2 and (t_cap - tr.t_last) <= 0.12]
                if fresh:
                    best_tr = min(fresh, key=lambda tr: abs(_wrap180(tr.pts[-1][1] - gy)))
            self.sel_static_tid = best_tr.tid if best_tr is not None else None
            self.switched_slot = (prev_tid is not None and self.sel_static_tid is not None and self.sel_static_tid != prev_tid)
            if self.sel_static_tid != prev_tid or self.sel_since is None:
                self.sel_since = tw
            az_tq = (best_tr.pts[-1][1] if best_tr is not None else None)

        best_det = None
        real_ds = [d for d in (dets or []) if getattr(d, 'bbox', None) is not None]
        if real_ds:
            ref_a = az_tq if az_tq is not None else gy
            def dd_det(d):
                u = float(d.bbox[0]) + 0.5 * float(d.bbox[2])
                azd = gy + math.degrees(math.atan2(float(cx) - u, float(fx)))
                return abs(_wrap180(azd - ref_a))
            best_det = min(real_ds, key=dd_det)
        return best_det, bool(self.switched_slot)

    def lead(self, t_cap, gy_cap, switched=False, t_target=None, t_wall=None):
        tw = float(t_wall) if t_wall is not None else self._now_wall(t_cap)
        if self.is_spin:
            tq = tw + self.l_comp_s + float(self.tof_now_s or 0.242)
            cur_tmpl = self._ctx_tmpl
            if cur_tmpl is None or (tw - cur_tmpl.t_last) > 0.15 or cur_tmpl.phase_n is None:
                cand_t = self._pick_template(tw)
                if cand_t is not None and cand_t.phase_n is not None:
                    self._ctx_tmpl = cand_t
            az1 = self._eval_slot_n(self.sel_n, tq, tw) if self.sel_n is not None else None
            az2 = self._eval_slot_n(self.sel_n, tq + 0.02, tw) if self.sel_n is not None else None
            if az1 is None:
                az1 = self._last_target_az
                rate = self._last_rate if az1 is not None else 0.0
            else:
                rate = max(-25.0, min(25.0, _wrap180(az2 - az1) / 0.02)) if az2 is not None else 0.0
        else:
            tr = next((x for x in (self.active + self.archive) if x.tid == self.sel_static_tid), None)
            tq = tw + self.l_comp_static_s + float(self.tof_now_s or 0.242)
            if tr is not None and len(tr.pts) >= 2:
                pts = [(t, a) for (t, a) in tr.pts if t >= tr.t_last - 0.22]
                if len(pts) >= 3:
                    tt = np.array([p[0] for p in pts]); aa = np.array([p[1] for p in pts])
                    tm = float(tt.mean()); am = float(aa.mean()); den = float(np.sum((tt - tm) ** 2))
                    sl = float(np.sum((tt - tm) * (aa - am)) / den) if den > 1e-6 else 0.0
                    sl_abs = abs(sl)
                    sl_eff = 0.0 if sl_abs < 1.5 else max(-22.0, min(22.0, math.copysign(sl_abs - 1.0, sl)))
                    az1 = float(am + sl_eff * (tq - tm))
                    rate = max(-22.0, min(22.0, sl_eff)) if sl_abs >= 1.5 else 0.0
                else:
                    az1 = float(tr.pts[-1][1]); rate = 0.0
            else:
                az1 = self._last_target_az
                rate = 0.0
            if az1 is None:
                return None, 0.0

        is_sw = bool(switched) or bool(self.switched_slot)
        if self.lead_max_rate_dps > 0.0 and self._lead_prev_az is not None and not is_sw:
            dt = max(0.002, min(0.10, tw - (self._lead_prev_t if self._lead_prev_t is not None else tw)))
            da = _wrap180(az1 - self._lead_prev_az)
            lim = self.lead_max_rate_dps * dt
            if abs(da) > lim:
                az1 = (self._lead_prev_az + math.copysign(lim, da) + 180.0) % 360.0 - 180.0
        self._lead_prev_t = tw; self._lead_prev_az = az1
        self._last_target_az = az1; self._last_rate = rate
        return float(az1), float(rate)

    def hold(self, t_cap, t_wall=None):
        return self.lead(t_cap, self.cur_az, False, t_wall=t_wall)


class MetaSpinPlanner:
    """Meta-MoE wrapper combining native ModelSpinPlanner (`ms`) and ConveyorPhaseExpert (`cv`)."""

    def __init__(self, ms_planner, l_comp_s=-0.01, meta_win_s=1.0, meta_margin_deg=0.6, meta_min_dwell_s=0.7):
        self.ms = ms_planner
        self.cv = ConveyorPhaseExpert(l_comp_s=l_comp_s)
        self.l_comp_s = float(l_comp_s)
        self.meta_win_s = float(meta_win_s)
        self.meta_margin_deg = float(meta_margin_deg)
        self.meta_min_dwell_s = float(meta_min_dwell_s)

        self.active_expert = 'ms'
        self.last_switch_t = -1e9
        self.pq_ms = []
        self.pq_cv = []
        self.err_ms = []
        self.err_cv = []
        self.obs_hist = []

        self.tof_now_s = 0.242
        self.wall_now = None
        self.sel_id = None
        self.ekf = None
        self.switched_slot = False
        self.cur_az = None
        self._last_out = None
        self._last_ff = 0.0

    def set_pnp(self, pnp):
        if self.ms is not None and hasattr(self.ms, 'set_pnp'):
            self.ms.set_pnp(pnp)

    def _now_wall(self, t_cap):
        if self.wall_now is not None:
            try:
                if abs(float(self.wall_now) - float(t_cap)) < 1.0:
                    return float(self.wall_now)
            except Exception:
                pass
        return float(t_cap) + 0.076

    def _gt_az_at(self, tq):
        if len(self.obs_hist) < 2:
            return []
        ts = [x[0] for x in self.obs_hist]
        if tq < ts[0] or tq > ts[-1]:
            return []
        j = bisect.bisect_left(ts, tq)
        if j == 0:
            return list(self.obs_hist[0][1])
        if j >= len(self.obs_hist):
            return list(self.obs_hist[-1][1])
        t0, a0 = self.obs_hist[j - 1]
        t1, a1 = self.obs_hist[j]
        if t1 - t0 <= 0.06:
            w = (tq - t0) / max(1e-6, t1 - t0)
            out = []
            for av in a0:
                if a1:
                    bv = min(a1, key=lambda z: abs(_wrap180(z - av)))
                    if abs(_wrap180(bv - av)) < 1.5:
                        out.append(av + w * _wrap180(bv - av))
            return out
        tn, an = self.obs_hist[j - 1] if (tq - t0) <= (t1 - tq) else self.obs_hist[j]
        return list(an) if abs(tn - tq) <= 0.025 else []

    def _score_queues(self, now_t):
        latest_obs_t = self.obs_hist[-1][0] if self.obs_hist else now_t
        score_horizon = latest_obs_t - 0.012
        for pq, el in ((self.pq_ms, self.err_ms), (self.pq_cv, self.err_cv)):
            keep = []
            for tq, azp in pq:
                if tq <= score_horizon:
                    azs = self._gt_az_at(tq)
                    if azs:
                        e = min(abs(_wrap180(azp - a)) for a in azs)
                        el.append((tq, min(e, 10.0)))
                elif tq > now_t - 0.8:
                    keep.append((tq, azp))
            pq[:] = keep
            while el and el[0][0] < now_t - self.meta_win_s - 1.5:
                el.pop(0)

    def _median_err(self, el, now_t):
        recent = [e for (t, e) in el if t >= now_t - self.meta_win_s]
        return float(np.median(recent)) if len(recent) >= 6 else None

    def select(self, t_cap, gy_cap, dets, fx, cx):
        t_cap = float(t_cap)
        gy = float(gy_cap) if gy_cap is not None else (self.cur_az if self.cur_az is not None else 0.0)
        self.cur_az = gy
        now_w = self._now_wall(t_cap)
        tof = float(self.tof_now_s or 0.242)
        tq_common = now_w + self.l_comp_s + tof

        cur_azs = []
        for d in (dets or []):
            try:
                u = float(d.bbox[0]) + 0.5 * float(d.bbox[2])
                az = gy + math.degrees(math.atan2(float(cx) - u, float(fx)))
                if all(abs(_wrap180(az - a)) > 1.0 for a in cur_azs):
                    cur_azs.append(az)
            except Exception:
                pass
        self.obs_hist.append((t_cap, cur_azs))
        cutoff_o = t_cap - 2.0
        while self.obs_hist and self.obs_hist[0][0] < cutoff_o:
            self.obs_hist.pop(0)

        # Expert A: native ModelSpinPlanner at common horizon (pass bbox-valid objects, all still elements of dets)
        ds_valid = [d for d in (dets or []) if getattr(d, 'bbox', None) is not None]
        b_ms = None; sw_ms = False; az_ms = None
        if self.ms is not None:
            old_lc = self.ms.l_comp_s
            try:
                self.ms.l_comp_s = float(tq_common - now_w - tof)
                self.ms.wall_now = self.wall_now
                self.ms.tof_now_s = tof
                b_ms, sw_ms = self.ms.select(t_cap, gy, ds_valid, fx, cx)
                az_ms, _ = self.ms.lead(t_cap, gy, sw_ms, t_wall=now_w)
            except Exception:
                b_ms, az_ms = None, None
            finally:
                self.ms.l_comp_s = old_lc
            self.ekf = getattr(self.ms, 'ekf', None)
            self.sel_id = getattr(self.ms, 'sel_id', None)

        # Expert B: pure position-azimuth conveyor (fail-safe: if it ever errors, do not use it this frame)
        b_cv = None; sw_cv = False; az_cv = None
        try:
            self.cv.l_comp_s = self.l_comp_s
            self.cv.wall_now = self.wall_now
            self.cv.tof_now_s = tof
            b_cv, sw_cv = self.cv.select(t_cap, gy, dets, fx, cx)
            az_cv, _ = self.cv.lead(t_cap, gy, sw_cv, t_wall=now_w)
        except Exception:
            az_cv = None

        if az_ms is not None:
            self.pq_ms.append((tq_common, az_ms))
        if az_cv is not None:
            self.pq_cv.append((tq_common, az_cv))

        self._score_queues(now_w)
        em = self._median_err(self.err_ms, now_w)
        ec = self._median_err(self.err_cv, now_w)

        target_exp = self.active_expert
        if em is not None and ec is not None:
            cur_e = em if self.active_expert == 'ms' else ec
            other_e = ec if self.active_expert == 'ms' else em
            if other_e + self.meta_margin_deg < cur_e and (now_w - self.last_switch_t) >= self.meta_min_dwell_s:
                target_exp = 'cv' if self.active_expert == 'ms' else 'ms'
        else:
            if self.active_expert == 'ms' and az_ms is None and az_cv is not None:
                target_exp = 'cv'
            elif self.active_expert == 'cv' and az_cv is None and az_ms is not None:
                target_exp = 'ms'

        exp_changed = (target_exp != self.active_expert)
        if exp_changed:
            self.active_expert = target_exp
            self.last_switch_t = now_w

        self.switched_slot = exp_changed
        if self.active_expert == 'ms' or az_cv is None:
            self.active_expert = 'ms'
            return b_ms, bool(sw_ms or exp_changed)
        return (b_cv if b_cv is not None else b_ms), bool(sw_cv or exp_changed)

    def lead(self, t_cap, gy_cap, switched=False, t_target=None, t_wall=None):
        now_w = float(t_wall) if t_wall is not None else self._now_wall(t_cap)
        dv = fv = None
        if self.active_expert == 'cv':
            try:
                self.cv.l_comp_s = self.l_comp_s
                self.cv.wall_now = self.wall_now
                self.cv.tof_now_s = self.tof_now_s
                dv, fv = self.cv.lead(t_cap, gy_cap, switched=bool(switched) or self.switched_slot, t_wall=now_w)
            except Exception:
                dv = None
        if dv is None and self.ms is not None:
            self.active_expert = 'ms'
            old_lc = self.ms.l_comp_s
            try:
                self.ms.l_comp_s = self.l_comp_s
                self.ms.wall_now = self.wall_now
                self.ms.tof_now_s = self.tof_now_s
                dv, fv = self.ms.lead(t_cap, gy_cap, switched=switched, t_wall=now_w)
            finally:
                self.ms.l_comp_s = old_lc
        if dv is not None:
            self._last_out = dv
            self._last_ff = fv if fv is not None else 0.0
            return self._last_out, self._last_ff
        return self._last_out, self._last_ff

    def hold(self, t_cap, t_wall=None):
        return self.lead(t_cap, self.cur_az, False, t_wall=t_wall)

    def predicted_slots_az(self, t_wall=None):
        """Return list of (az_at_impact, az_at_now) for 4 model slots for green overlay boxes."""
        now_w = float(t_wall) if t_wall is not None else (float(self.wall_now) if self.wall_now is not None else self._now_wall(0.0))
        tof = float(self.tof_now_s or 0.242)
        tq = now_w + self.l_comp_s + tof
        out = []
        if self.active_expert == 'cv':
            try:
                if self.cv._ctx_tmpl is None or (now_w - self.cv._ctx_tmpl.t_last) > 0.15:
                    self.cv._ctx_tmpl = self.cv._pick_template(now_w)
                if self.cv.sel_n is not None and self.cv.t_slot_ema is not None:
                    for n in (int(self.cv.sel_n) - 1, int(self.cv.sel_n), int(self.cv.sel_n) + 1, int(self.cv.sel_n) + 2):
                        az_p = self.cv._eval_slot_n(n, tq, now_w)
                        az_c = self.cv._eval_slot_n(n, now_w, now_w)
                        if az_p is not None and az_c is not None:
                            out.append((az_p, az_c))
            except Exception:
                out = []
        if not out and self.ms is not None and getattr(self.ms, 'ekf', None) is not None:
            for i in range(4):
                az_p = self.ms._slot_az(i, tq)
                az_c = self.ms._slot_az(i, now_w)
                if az_p is not None and az_c is not None:
                    out.append((az_p, az_c))
        return out
