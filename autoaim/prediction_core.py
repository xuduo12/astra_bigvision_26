"""预测器底层追踪器（从 motion_prediction.py 拆出，2026-12-26）。

包含：形状宽度旋转判别、趋势/轨道/槽/周期谐波拟合器与可信性选择器。
上层 AntiGyroMoveOverlayPredictor / ServoLeadPredictor 仍由 autoaim.motion_prediction 导出。
"""
from __future__ import annotations

import math

import numpy as np

def _ag_wrap180(a):
    return (float(a) + 180.0) % 360.0 - 180.0


def _ag_v_deadband(cycles, base=2.5):
    """平移速度 v 的不可分辨门限随谐波周期覆盖数变化（2026-12-26 9:4x 硬指标回归）：
    4.5s 窗内覆盖 <1 周期（慢自转 0.12–0.25Hz）时线性项与 sin 强共线，v 拟合残差 ±5°/s 必须压掉；
    覆盖 ≥2 周期（快旋 1–2.5Hz，或移动靶）时 v 与谐波正交、估计无偏，真实平移 2–5°/s 必须原样保留。"""
    if cycles >= 2.0:
        return 0.0
    if cycles <= 0.5:
        return float(base)
    return float(base) * (2.0 - float(cycles)) / 1.5


def _ag_soft_dead(v, dead):
    if v == 0.0:
        return 0.0
    return math.copysign(max(0.0, abs(v) - float(dead)), float(v))


def _ag_rot2(u, w, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    return u * ca - w * sa, u * sa + w * ca

def _line_angle_deg(a, b):
    dx = float(b[0]) - float(a[0]); dy = float(b[1]) - float(a[1])
    if dx == 0.0 and dy == 0.0:
        return 0.0
    ang = math.degrees(math.atan2(dy, dx))
    if ang > 90.0:
        ang -= 180.0
    elif ang <= -90.0:
        ang += 180.0
    return ang


def _quad_geom(corners):
    """从四角点(顺序绕四边形即可，不依赖起始顶点)计算：
    宽度(两条长边均值)、高度(两条短边均值)、多边形面积、对角线长度均值、
    对角线均角(对角线角度)、长边均角(边线角度)、短边相对竖直偏角。
    平移时板朝向基本不变→角度平稳；绕竖轴自转/切板时对角线与边线角度持续±振荡。"""
    try:
        if corners is None or len(corners) < 4:
            return None
        p = [(float(c[0]), float(c[1])) for c in corners[:4]]
        edges = [(p[i], p[(i + 1) % 4]) for i in range(4)]
        el = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in edges]
        order = sorted(range(4), key=lambda i: el[i], reverse=True)
        li, si = order[:2], order[2:]
        w = 0.5 * (el[li[0]] + el[li[1]]); h = 0.5 * (el[si[0]] + el[si[1]])
        if not (w > 2.0 and h > 2.0):
            return None
        area = 0.5 * abs(sum(p[i][0] * p[(i + 1) % 4][1] - p[(i + 1) % 4][0] * p[i][1] for i in range(4)))
        d1 = math.hypot(p[2][0] - p[0][0], p[2][1] - p[0][1])
        d2 = math.hypot(p[3][0] - p[1][0], p[3][1] - p[1][1])
        diag = 0.5 * (d1 + d2)
        diag_ang = 0.5 * (_line_angle_deg(p[0], p[2]) + _line_angle_deg(p[1], p[3]))
        edge_ang = 0.5 * (_line_angle_deg(*edges[li[0]]) + _line_angle_deg(*edges[li[1]]))
        side_ang = 0.5 * (_line_angle_deg(*edges[si[0]]) - 90.0 + _line_angle_deg(*edges[si[1]]) - 90.0)
        while side_ang > 90.0:
            side_ang -= 180.0
        while side_ang <= -90.0:
            side_ang += 180.0
        ang = 0.5 * (diag_ang + edge_ang)
        return w, h, float(area), float(diag), float(ang), float(diag_ang), float(edge_ang), float(side_ang)
    except Exception:
        return None


class _SettleGate:
    """停车/停转后的“停稳门”（2026-12-26 12:4x，trace 123024）。

    解决两类残留：
    1) 移动停下：旧 `u_stop_latched` 在静态期一直保持，下一次起步前 0.3s 仍把提前量压成 0
       （trace 12.80–13.09s us=1.0、13.76–13.99s 再锁存 → 起步预测滞后 5–7°）；现在：
       减速骤停（前 0.34s 速度 >4.5°/s 且近 0.17s 速度 <max(1.5,0.40·prev)）才锁存，
       锁存最长 hold_s（0.55s）自动释放；恢复位移（近 0.17s |Δ|>0.5°）立即解锁，
       门控 scale 以 0.035s 衰减/0.025s 恢复，起步不再被旧锁存吃掉提前量。
    2) 旋转停下后的衰减/晃动（99.0–100.7s、110.2–112.3s）：超过 0.90s 没有切板大跳变
       （单帧 |Δ|≥3.2°）且近 0.42s 摆幅 <2.3°，且旋转上下文存在（图形/周期/槽模型在线）
       → 判停转锁存，把周期/槽/线性提前量与叠加模式一并压掉；重新出现切板跳变或
       持续位移立即释放。
    `scale` ∈[0,1] 供伺服(aim 提前量)与叠加器(mode/诊断)共用。
    """

    def __init__(self, min_prev_dps=4.5, ratio=0.40, quiet_min_dps=1.5, look_s=0.19,
                 hold_s=9.0, resume_deg=0.85, spin_jump_gap_s=0.90, spin_jump_deg=3.2,
                 spin_recent_s=0.42, spin_recent_amp=2.3, spin_ctx_hold_s=1.2):
        self.min_prev_dps = float(min_prev_dps)
        self.ratio = float(ratio)
        self.quiet_min_dps = float(quiet_min_dps)
        self.look_s = float(look_s)
        self.hold_s = float(hold_s)
        self.resume_deg = float(resume_deg)
        self.spin_jump_gap_s = float(spin_jump_gap_s)
        self.spin_jump_deg = float(spin_jump_deg)
        self.spin_recent_s = float(spin_recent_s)
        self.spin_recent_amp = float(spin_recent_amp)
        self.spin_ctx_hold_s = float(spin_ctx_hold_s)
        self.reset()

    def reset(self):
        self.buf = []
        self.last_t = None
        self.latched = False
        self.latch_t = -1e9
        self.kind = ''
        self.scale = 1.0
        self.last_jump_t = -1e9
        self._spin_ctx_t = -1e9
        self._prev_y = None

    def note_jump(self, t):
        self.last_jump_t = float(t)

    def _at(self, te, d):
        return min(self.buf, key=lambda q: abs((te - q[0]) - d))

    def update(self, t, y, spin_ctx=False):
        t = float(t); y = float(y)
        dt = 0.012 if self.last_t is None else max(1e-3, min(0.1, t - self.last_t))
        self.last_t = t
        if self._prev_y is not None and abs(_ag_wrap180(y - self._prev_y)) >= self.spin_jump_deg and dt < 0.09:
            self.last_jump_t = t
        self._prev_y = y
        self.buf.append((t, y))
        self.buf = [q for q in self.buf if t - q[0] <= 0.95]
        if spin_ctx:
            self._spin_ctx_t = t
        spin_ctx_now = bool(spin_ctx or (t - self._spin_ctx_t) <= self.spin_ctx_hold_s)
        if self.latched:
            # 释放条件：①重新出现切板大跳变（旋转恢复）；②恢复持续位移(≥1.0°/0.17s≈6°/s)；③锁存超时
            resumed = False
            if t - self.last_jump_t < dt + 1e-6:
                resumed = True
            elif len(self.buf) >= 8:
                te = t
                # 2026-12-26 13:6x：恢复判据改为“净位移 + 单调性”，并取消 hold_s 硬超时
                # （旧 0.55s 超时会瞬间释放锁存造成提前量突跳；停车余摆来回摆动此刻又被当恢复）。
                q_old = self._at(te, self.look_s)
                net = abs(_ag_wrap180(y - q_old[1]))
                # 旋转停稳锁存(kind='spin')比普通停车更不易被余摆解锁：须净位移>=1.6°且速度>=4.5°/s
                _need_net = max(self.resume_deg, 1.60) if self.kind == 'spin' else self.resume_deg
                _span_l = max(0.04, te - q_old[0])
                if net >= _need_net and (self.kind != 'spin' or net / _span_l >= 4.5):
                    seg_r = [q for q in self.buf if te - q[0] <= self.look_s + 0.04]
                    path = 0.0; lt, ly = seg_r[0][0], seg_r[0][1]
                    for (tq, yq) in seg_r[1:]:
                        if tq - lt >= 0.05:
                            path += abs(_ag_wrap180(yq - ly)); lt, ly = tq, yq
                    if net >= 0.66 * max(path, 1e-6):
                        resumed = True
            if resumed:
                self.latched = False
                self.kind = ''
        if not self.latched and len(self.buf) >= 12 and (self.buf[-1][0] - self.buf[0][0]) >= 0.42:
            te, ye = self.buf[-1]
            # ---- ① 移动停下的减速判据：须同时满足速度骤降 + 近 0.28s 摆幅小 ----
            # （手移往复抖动/旋转锯齿的拐点 v_now 也会瞬时变小，但近 0.28s 摆幅 2–4°，
            #   不能锁存；旧版仅看 v_now 导致移动中 mode 反复 static/move 闪。）
            if not spin_ctx_now:
                # 前一窗口速度用路径速度（0.22–0.62s 前按 ≥0.06s 采样平均 |Δy|/Δt）：
                # 手移停下前常先反向回弹，端点净位移会抵消成 0（10.7s 停稳漏检）；
                # 路径速度只看“当时确实在动”，再配合近 0.28s 小摆幅判停。
                prev_steps = []
                _lt, _ly = None, None
                for (_tq, _yq) in self.buf:
                    if 0.22 <= te - _tq <= 0.62:
                        if _lt is not None and _tq - _lt >= 0.06:
                            prev_steps.append(abs(_ag_wrap180(_yq - _ly)) / (_tq - _lt))
                            _lt, _ly = _tq, _yq
                        elif _lt is None:
                            _lt, _ly = _tq, _yq
                v_prev = (sum(prev_steps) / len(prev_steps)) if prev_steps else 0.0
                ql = self._at(te, self.look_s)
                v_now = abs(_ag_wrap180(ye - ql[1])) / max(0.04, te - ql[0])
                rec28 = [q[1] for q in self.buf if te - q[0] <= 0.28]
                rng28 = (max(rec28) - min(rec28)) if len(rec28) >= 6 else 99.0
                if (v_prev >= 5.0 and ((v_now < max(1.8, 0.34 * v_prev)
                                        and rng28 < 1.05)
                                       or (rng28 < 0.85 and v_now < 3.2))):
                    self.latched = True; self.latch_t = t; self.kind = 'stop'
            # ---- ② 旋转停转后的衰减/余摆：旋转上下文 + >0.9s 无切板大跳变 + 近 0.42s 摆幅小 ----
            if (not self.latched) and spin_ctx_now:
                if (t - self.last_jump_t) >= self.spin_jump_gap_s:
                    recent = [q[1] for q in self.buf if te - q[0] <= self.spin_recent_s]
                    if len(recent) >= 8:
                        rng = max(recent) - min(recent)
                        if rng < self.spin_recent_amp:
                            self.latched = True; self.latch_t = t; self.kind = 'spin'
        tau = 0.035 if self.latched else 0.025
        self.scale += (1.0 - math.exp(-dt / tau)) * ((0.0 if self.latched else 1.0) - self.scale)
        self.scale = max(0.0, min(1.0, self.scale))
        return self.scale


class _ShapeMotionTracker:
    """检测框几何的旋转/平移/静止综合判别（2026-12-26 12:1x 角点版）。

    兼容两条路径：
    - slot_items 仅带 (id, yaw, w, h)（旧调用/离线测试）：沿用 0.65s 宽度相对摆幅>0.16 或
      两板宽度差摆幅>0.28 的旧判据，保证既有回归不变。
    - slot_items 带第 5 项 corners（真机 live_simfire）：每帧由四角点算宽度、高度、面积、
      对角线长度、对角线角度与长边/短边角度；1.6s 窗内：
        * 角度（对角线/边线）相对摆幅 Ar、绕中位带 1.5° 的符号翻转次数 C；
        * 锁定板宽度/面积/对角线/高度相对摆幅 Rw/Ra/Rd/Rh；
      旋转判据（角度振荡为主，宽度/面积/对角长度为辅）：
        (Ar >= 5.5° 且 C >= 2 次翻转)
        或 (Ar >= 9.0° 且 C >= 1 且 Rw >= 0.22 且 Ra >= 0.30 且 Rd >= 0.14)。
      纯平移时宽度/面积/对角长度虽可均匀变化，但角度基本平稳（C 0–1、Ar 1–4°）→ 判非旋转，
      从根上消除“平移被标成 spin”。切板时单帧 5–6° 跳变若宽高历史可用，仍由 predictors 调
      note_spin_jump() 临时维持 spin_lp 至角度完成 2 次翻转确认。
    - spin_lp 上升 0.06s、下降 0.28s；ang_rng/ang_flips/area_rng/diag_rng/h_rng 保留诊断。"""

    def __init__(self, win_s=0.65, wl_rel_thr=0.16, bal_rel_thr=0.28, min_span=0.30,
                 geo_win_s=1.60, geo_calc_s=0.04, ang_min_deg=5.5, ang_flip_min=2,
                 ang_hi_deg=9.0, w_hi=0.22, a_hi=0.30, d_hi=0.14):
        self.win_s = float(win_s)
        self.wl_rel_thr = float(wl_rel_thr)
        self.bal_rel_thr = float(bal_rel_thr)
        self.min_span = float(min_span)
        self.geo_win_s = float(geo_win_s)
        self.geo_calc_s = float(geo_calc_s)
        self.ang_min_deg = float(ang_min_deg)
        self.ang_flip_min = int(ang_flip_min)
        self.ang_hi_deg = float(ang_hi_deg)
        self.w_hi = float(w_hi)
        self.a_hi = float(a_hi)
        self.d_hi = float(d_hi)
        self.reset()

    def reset(self):
        self.buf = []
        self.gbuf = []
        self.sbuf = []
        self.spin_lp = 0.0
        self.avail = False
        self.wl_rel_rng = 0.0
        self.bal_rel_rng = 0.0
        self.ang_rng = 0.0
        self.ang_flips = 0
        self.area_rng = 0.0
        self.diag_rng = 0.0
        self.h_rng = 0.0
        self.geo_ready = False
        self.last_t = None
        self._last_valid_t = -1e9
        self._last_calc = -1e9
        self._jump_hold_until = -1e9
        self._last_jump_t = -1e9
        self._big_jumps = []
        self._pend_jump = None
        self._spin_now = False
        self._geo_mode = False
        self.ang_f_est = 0.0
        self.ang_rate_dps = 0.0
        self.p_spin = 0.0

    def note_spin_jump(self, t, hold_s=0.90, floor=0.78, mag=None):
        """切板跳变候选：不立即认定旋转（平移时换板也可能产生单次跳变），
        先记下当前几何，0.12s 后若角度继续明显变化才确认并短时保持旋转证据；
        角度平稳则判为平移/假跳变，避免把平移标成 spin。
        2026-12-26 12:4x：若 2.6s 内出现 ≥2 次单帧 |Δyaw|≥3.4° 的切板大跳变（平移不会
        重复出现），直接认定旋转并保持（trace 123024 起转 90.6/92.7s、102.3/103.1s）。"""
        t = float(t)
        self._last_jump_t = t
        # 记录“未平滑的当前帧”角度作为基准：中值滤波窗口含跳变前旧板，直接用平滑值会把
        # 换板造成的一次性跃变误认为跳后持续旋转（平移换板被误判 spin 的根因）。
        if self.gbuf:
            q = self.gbuf[-1]
            self._pend_jump = (t, q[5], q[1], q[3])
        elif self.sbuf:
            q = self.sbuf[-1]
            self._pend_jump = (t, q[5], q[1], q[3])
        else:
            self._pend_jump = (t, None, None, None)
        self._note_hold_s = float(hold_s)
        self._note_floor = float(floor)
        try:
            if mag is not None and float(mag) >= 3.4:
                self._big_jumps = [q for q in self._big_jumps if t - q <= 2.6]
                self._big_jumps.append(t)
                if len(self._big_jumps) >= 2:
                    # 2026-12-26 13:5x：需同时具备角度振荡证据（Ar>=3.5°），否则快速平移
                    # 连续两次 tracker 换 ID 大跳变会误判旋转（trace 131634 191–203s ar仅0–2.8°）。
                    _ar_ok = False
                    if self.sbuf:
                        _seg_ar = [q for q in self.sbuf if t - q[0] <= 1.0]
                        if len(_seg_ar) >= 4:
                            _av = sorted(q[5] for q in _seg_ar)
                            _ar_ok = (self._pct(_av, 0.90) - self._pct(_av, 0.10)) >= 3.5
                    if _ar_ok:
                        self.spin_lp = max(self.spin_lp, float(floor))
                        self._jump_hold_until = max(self._jump_hold_until, t + 0.85)
                        self._note_floor = max(float(getattr(self, '_note_floor', 0.78)), float(floor))
                        self._pend_jump = None
        except Exception:
            pass

    def _pct(self, vals, q):
        n = len(vals)
        if n <= 0:
            return 0.0
        if n == 1:
            return float(vals[0])
        pos = q * (n - 1)
        i = int(pos); f = pos - i
        if i + 1 < n:
            return float(vals[i] * (1.0 - f) + vals[i + 1] * f)
        return float(vals[-1])

    def _rng_med(self, vals, qlo=0.10, qhi=0.90):
        sv = sorted(vals)
        med = self._pct(sv, 0.5)
        return (self._pct(sv, qhi) - self._pct(sv, qlo)) / max(1.0, abs(med)), med

    def ingest(self, t, slot_items, cur_key=None):
        t = float(t)
        parsed_ij = []   # (k, w, h)
        parsed_geo = []  # (k, w, h, area, diag, ang)
        for it in (slot_items or []):
            try:
                k = it[0]
                w = float(it[2])
                h = float(it[3]) if len(it) >= 4 else 0.0
                if w <= 2.0:
                    continue
                parsed_ij.append((k, w, h))
                if len(it) >= 5 and it[4] is not None:
                    gm = _quad_geom(it[4])
                    if gm is not None:
                        parsed_geo.append((k, gm[0], gm[1], gm[2], gm[3], gm[4]))
            except Exception:
                continue
        dt = 0.012 if self.last_t is None else max(1e-3, min(0.1, t - self.last_t))
        self.last_t = t
        if not parsed_ij:
            if t - self._last_valid_t <= 0.16 and self.avail:
                # 检测偶发缺帧/闪烁：短时保持旋转判定，避免 1–2 帧抖动引起模式误判
                return
            self.avail = False
            self._spin_now = False
            tau = 0.08 if self.spin_lp > 0.5 else 0.30
            self.spin_lp += (1.0 - math.exp(-dt / tau)) * (0.0 - self.spin_lp)
            return
        self._last_valid_t = t

        if parsed_geo:
            self._geo_mode = True
            lk = None
            if cur_key is not None:
                for g in parsed_geo:
                    if g[0] == cur_key:
                        lk = g
                        break
            if lk is None:
                lk = max(parsed_geo, key=lambda g: g[3])
            ow = None
            for k, w, h in parsed_ij:
                if w > 2.0 and not (cur_key is not None and k == cur_key):
                    if ow is None or w > ow:
                        ow = w
            _, w, h, area, diag, ang = lk
            self.gbuf.append((t, w, h, area, diag, ang, ow))
            self.gbuf = [q for q in self.gbuf if t - q[0] <= self.geo_win_s + 0.25]
            # 中值滤波 5 帧后进入角度/几何序列，滤单帧角点抖动
            tail = self.gbuf[-5:]
            def _med(idx):
                vals = sorted(q[idx] for q in tail)
                return float(vals[len(vals) // 2])
            self.sbuf.append((t, _med(1), _med(2), _med(3), _med(4), _med(5)))
            self.sbuf = [q for q in self.sbuf if t - q[0] <= self.geo_win_s + 0.25]

            # 切板候选跳变后 0.12s 验证：真实旋转板会继续转动（角度/宽度/面积明显沿跳后变化）
            if self._pend_jump is not None:
                tp, a0, w0, ar0 = self._pend_jump
                if t - tp >= 0.12:
                    cur = self.sbuf[-1]
                    okj = False
                    if a0 is not None:
                        # 只用角度继续明显偏转确认旋转：平移时宽度/面积随距离均匀变化，
                        # 若拿宽度/面积做确认会把平移换板误判成旋转。
                        if abs(cur[5] - a0) >= 2.2:
                            okj = True
                    if okj:
                        self._jump_hold_until = max(self._jump_hold_until,
                                                    t + float(getattr(self, '_note_hold_s', 0.90)))
                        self.spin_lp = max(self.spin_lp, float(getattr(self, '_note_floor', 0.78)))
                    self._pend_jump = None

            if t - self._last_calc >= self.geo_calc_s:
                self._last_calc = t
                seg = [q for q in self.sbuf if t - q[0] <= self.geo_win_s]
                spin_now = False
                self.avail = False
                self.geo_ready = False
                if len(seg) >= 10 and (seg[-1][0] - seg[0][0]) >= 0.28:
                    self.avail = True
                    if (seg[-1][0] - seg[0][0]) >= 0.75 and len(seg) >= 20:
                        Rw, _ = self._rng_med([q[1] for q in seg])
                        Rh, _ = self._rng_med([q[2] for q in seg])
                        Ra, _ = self._rng_med([q[3] for q in seg])
                        Rd, _ = self._rng_med([q[4] for q in seg])
                        gv = sorted(q[5] for q in seg)
                        Ar = self._pct(gv, 0.90) - self._pct(gv, 0.10)
                        meda = self._pct(gv, 0.50)
                        # 每 ~0.03s 采样并带 1.5° 死区做符号翻转计数（忽略噪声；对应约 100Hz 帧的每3帧）
                        pts = []
                        last_ts = None
                        for q in reversed(seg):
                            if last_ts is None or (last_ts - q[0]) >= 0.028:
                                pts.append(q[5])
                                last_ts = q[0]
                        signs = []
                        for a in pts:
                            if a > meda + 1.5:
                                signs.append(1)
                            elif a < meda - 1.5:
                                signs.append(-1)
                        flips = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])
                        self.wl_rel_rng = Rw
                        self.bal_rel_rng = 0.0  # 几何路径以角度振荡为主
                        self.area_rng = Ra
                        self.diag_rng = Rd
                        self.h_rng = Rh
                        self.ang_rng = Ar
                        self.ang_flips = flips
                        self.geo_ready = True
                        # 组合判据：对角线/边线角度必须出现往复振荡（至少 2 次翻转）才判旋转；
                        # 平移时宽度/面积/对角线虽可均匀变化，但角度平稳（翻转 0–1）→ 非旋转。
                        span_g = max(0.1, float(seg[-1][0] - seg[0][0]))
                        if flips >= 3 and span_g >= 0.75:
                            f_g = flips / (2.0 * span_g)
                            self.ang_f_est = f_g if self.ang_f_est <= 1e-6 else (self.ang_f_est + 0.20 * (f_g - self.ang_f_est))
                        elif flips <= 1:
                            self.ang_f_est *= 0.85
                        # 2026-12-26 14:3x 起转首段单调角度扫掠：只旋转刚开始时角度在一个方向上
                        # 持续偏转（尚未反转，flips=0），纯平移角度几乎不变。用近 0.4s 角速度+单调性
                        # 提前判旋转，避免首段被当平移(move)及后续切板跳变保持产生 move+spin。
                        rec_a = [q for q in seg if t - q[0] <= 0.28]
                        mono_spin = False
                        if len(rec_a) >= 5 and (rec_a[-1][0] - rec_a[0][0]) >= 0.14:
                            ta = np.array([q[0] - t for q in rec_a]); aa = np.array([q[5] for q in rec_a])
                            sxa = float(np.sum((ta - ta.mean()) ** 2))
                            if sxa > 1e-8:
                                slope_a = float(np.sum((ta - ta.mean()) * (aa - aa.mean())) / sxa)
                            else:
                                slope_a = 0.0
                            net_a = float(aa[-1] - aa[0])
                            path_a = sum(abs(float(aa[i] - aa[i - 1])) for i in range(1, len(aa)))
                            mono_a = abs(net_a) / max(1e-6, path_a)
                            self.ang_rate_dps = slope_a
                            mono_spin = bool(abs(slope_a) >= 8.0 and abs(net_a) >= 1.8 and mono_a >= 0.68)
                        spin_now = bool((Ar >= self.ang_min_deg and flips >= self.ang_flip_min)
                                        or (Ar >= 8.0 and flips >= 1) or mono_spin)
                        # 停止快速释放：旋转通常每 ~0.6s 切板跳变一次；若 >0.85s 无跳变且近 0.4s
                        # 角度/宽度已平稳，则 1.6s 窗里残留的旧翻转不再算旋转，缩短停转后的 spin 尾巴。
                        if spin_now and (t - self._last_jump_t) > 0.85:
                            rec = [q for q in seg if t - q[0] <= 0.40]
                            if len(rec) >= 12:
                                a_rec = [q[5] for q in rec]
                                w_rec = [q[1] for q in rec]
                                ar_s = max(a_rec) - min(a_rec)
                                wr_s = (max(w_rec) - min(w_rec)) / max(1.0, sum(w_rec) / len(w_rec))
                                if ar_s < 2.8 and wr_s < 0.06:
                                    spin_now = False
                self._spin_now = spin_now
            tau = 0.06 if self._spin_now else 0.28
            self.spin_lp += (1.0 - math.exp(-dt / tau)) * ((1.0 if self._spin_now else 0.0) - self.spin_lp)
            if t < self._jump_hold_until:
                self.spin_lp = max(self.spin_lp, float(getattr(self, '_note_floor', 0.78)))
            # p_spin：独立连续旋转置信（起转快升 0.06s、停转快降 0.12s），用于起转 pending 门
            _tgt_ps = max(float(self._spin_now), 0.78 if t < self._jump_hold_until else 0.0)
            _taup = (0.12 if _tgt_ps >= 0.5 else 0.06) if _tgt_ps > self.p_spin else 0.12
            self.p_spin += (1.0 - math.exp(-dt / _taup)) * (_tgt_ps - self.p_spin)
            self.p_spin = max(0.0, min(1.0, self.p_spin))
            return

        # ------- 旧路径：无角点/无高度（二元/四元组旧调用、离线仿真回归）-------
        self._geo_mode = False
        ws = [w for (_k, w, _h) in parsed_ij]
        wl = None
        if cur_key is not None:
            for k, w, _h in parsed_ij:
                if k == cur_key:
                    wl = w
                    break
        if wl is None:
            wl = max(ws)
        ow = None
        for k, w, _h in parsed_ij:
            if not (cur_key is not None and k == cur_key):
                if ow is None or w > ow:
                    ow = w
        self.buf.append((t, wl, ow, max(ws)))
        self.buf = [q for q in self.buf if t - q[0] <= self.win_s + 0.14]
        seg = [q for q in self.buf if t - q[0] <= self.win_s]
        self.avail = False
        spin_now = False
        if len(seg) >= 6 and (seg[-1][0] - seg[0][0]) >= self.min_span:
            self.avail = True
            def _qr(v, a=0.05, b=0.95):
                n = len(v)
                if n <= 1:
                    return 0.0
                i0 = max(0, int(n * a))
                i1 = max(i0 + 1, min(n, int(n * b) + 1))
                return v[i1 - 1] - v[i0]
            mean_wl = max(1.0, sum(q[1] for q in seg) / len(seg))
            self.wl_rel_rng = _qr(sorted(q[1] for q in seg)) / mean_wl
            bal = [q[1] - q[2] for q in seg if q[2] is not None]
            if len(bal) >= 4:
                self.bal_rel_rng = _qr(sorted(bal)) / mean_wl
            else:
                self.bal_rel_rng = 0.0
            spin_now = (self.wl_rel_rng > self.wl_rel_thr) or (self.bal_rel_rng > self.bal_rel_thr)
        self._spin_now = spin_now
        tau = 0.06 if spin_now else 0.28
        self.spin_lp += (1.0 - math.exp(-dt / tau)) * ((1.0 if spin_now else 0.0) - self.spin_lp)
        self.p_spin = self.spin_lp


class _TrendHarmonicBranch:
    """单目标连续段 [1, τ, sin(ωτ), cos(ωτ)] 联合拟合（移动趋势 + 周期摆动曲线预测）。"""

    def __init__(self, p):
        self.p = p
        self.win_s = float(p['mv_win_s'])
        self.freqs = np.arange(float(p['mv_f_min_hz']), float(p['mv_f_max_hz']) + 1e-9,
                               float(p['mv_f_step_hz']))
        self.harm_ridge = float(p['mv_harm_ridge'])
        self.move_cap = float(p['mv_lead_cap_deg'])
        self.reset()

    def reset(self):
        self.buf = []
        self.last_t = None
        self.seg_y = None
        self.model = None
        self._freq_prev = None
        self._w_h_prev = 0.0
        self._bridge_from = None
        self._bridge_t0 = None

    def _guard_slope(self, t, win, s):
        """急停反向护栏：拟合斜率与最近 0.20s 实测位移反向时须有足够反向位移确认，
        否则置 0（避免急停回弹/观测毛刺被当成反向平移速度，trace 090051 290.7s 实锤）。"""
        s = float(s)
        if not win or abs(s) <= 2.0:
            return s
        past = [q for q in win if t - q[0] >= 0.20]
        if not past:
            # 窗内还凑不出 0.20s 位移：短窗斜率噪声大，不做大幅外推
            return s if abs(s) <= 2.0 else 0.0
        disp = float(win[-1][1] - past[0][1])
        if disp * s < 0.0 and abs(disp) < max(0.6, 0.20 * abs(s)):
            return 0.0
        return s

    def _out_guard(self, t_eval, val, hh, disp_win=0.22):
        """输出级急停反向护栏：不改变模型拟合/重锚状态（避免影响正常谐波跟踪），仅在输出前
        核对最近 disp_win 实测位移是否与提前量同向且量级相符；急停/回弹噪声下把虚假的
        ±5–9° 反向/旋转提前量置 0（trace 090051 290.8–291.0 / 293.2–293.4 实锤）。"""
        val = float(val)
        if abs(val) < 1.0 or not self.buf:
            return val
        hh = max(0.05, float(hh))
        q = min(self.buf, key=lambda q: abs((t_eval - q[0]) - disp_win))
        if t_eval - q[0] < disp_win * 0.6:
            return val
        disp = float(self.buf[-1][1] - q[1])
        need = max(0.35 * abs(val), 0.25 * abs(val) * disp_win / hh + 0.15)
        if val * disp <= 0.0 or abs(disp) < need:
            return 0.0
        return val

    def _raw_base_now(self, t_eval):
        """当前拟合模型（或最近样本）在 t_eval 的无超前线位置估计。"""
        if self.model is None:
            if self.buf:
                recent = [q[1] for q in self.buf[-3:]]
                return sum(recent) / len(recent)
            return float(self.seg_y) if self.seg_y is not None else 0.0
        t_ref, c0, s, a, b, w = self.model
        dt0 = max(0.0, min(0.25, float(t_eval) - t_ref))
        return c0 + s * dt0 + (a * math.sin(w * dt0) + b * math.cos(w * dt0) if w > 0 else 0.0)

    def update(self, t, y_meas, switched=False):
        t = float(t)
        y = float(y_meas)
        if self.last_t is None:
            self.buf = [(t, y)]
            self.last_t = t
            self.seg_y = y
            self.model = None
            self._bridge_from = None
            self._bridge_t0 = None
            return
        yu = self.seg_y + _ag_wrap180(y - self.seg_y)
        dt_gap = t - self.last_t
        if switched or dt_gap > 0.30:
            # 显式切板：立即锚定新板（冷启动 move_lead=0），不做跨板平滑桥接，保证切板响应。
            self.buf = [(t, yu)]
            self.model = None
            self._w_h_prev = 0.0
            self._freq_prev = None
            self.last_t = t
            self.seg_y = yu
            self._bridge_from = None
            self._bridge_t0 = None
            return
        if dt_gap > float(self.p.get('mv_max_gap_s', 0.05)):
            # 短时丢检重捕（非切板）：丢弃丢检前旧段斜率，从本帧重新冷启动（move_lead=0 不盲推），
            # base 从丢检前平滑位置指数桥接到新位置，避免 base 单帧硬跳 2–3° 踢云台一脚。
            prev_base = self._raw_base_now(t)
            self.buf = [(t, yu)]
            self.model = None
            self._w_h_prev = 0.0
            self._freq_prev = None
            self.last_t = t
            self.seg_y = yu
            self._bridge_from = prev_base
            self._bridge_t0 = t
            return
        # 非切板连续锁定下的位置阶跃检测与“整体平移重锚”：
        # 线性最小二乘基含常数项 1，历史缓冲整体加常数 shift 后拟合斜率 s 与谐波参数(a,b,w)严格不变，
        # 只把模型曲线瞬时对齐到新位置，消除 1.5s 旧窗口对阶跃的惯性外推拖尾（实测拖尾曾使恢复多花 1.2s 并造成二次过冲）。
        if self.model is not None and (t - self.last_t) < 0.10:
            t_ref, c0, s, a, b, w = self.model
            dt_p = max(0.0, min(0.25, t - t_ref))
            y_pred = c0 + s * dt_p + (a * math.sin(w * dt_p) + b * math.cos(w * dt_p) if w > 0 else 0.0)
            err_j = _ag_wrap180(yu - y_pred)
            thr_j = float(self.p.get('mv_jump_reanchor_deg', 1.2))
            if abs(err_j) > thr_j:
                self.buf = [(qt, qy + err_j) for qt, qy in self.buf]
                self.buf.append((t, yu))
                self.last_t = t
                self.seg_y = yu
                self._fit(t)
                return
        self.buf.append((t, yu))
        self.last_t = t
        self.seg_y = yu
        self._fit(t)

    def _fit(self, t):
        win = [q for q in self.buf if t - q[0] <= self.win_s]
        self.buf = [q for q in self.buf if t - q[0] <= self.win_s + 0.1]
        if len(win) < 8 or (win[-1][0] - win[0][0]) < 0.15:
            return
        ts = np.array([q[0] - t for q in win], dtype=float)
        ys = np.array([q[1] for q in win], dtype=float)
        X_lin = np.vstack([np.ones_like(ts), ts]).T
        try:
            c_lin = np.linalg.lstsq(X_lin, ys, rcond=None)[0]
        except Exception:
            return
        c0_l, s_l = float(c_lin[0]), float(c_lin[1])
        sse_lin = max(1e-6, float(np.sum((ys - X_lin @ c_lin) ** 2)))
        span = ts[-1] - ts[0]
        cand = self.freqs
        if self._freq_prev is not None and self._w_h_prev > 0.5:
            mask = np.abs(cand - self._freq_prev) <= 0.30
            cand = cand[mask] if np.any(mask) else cand
        sin_all = np.sin(2 * math.pi * cand[:, None] * ts[None, :])
        cos_all = np.cos(2 * math.pi * cand[:, None] * ts[None, :])
        N = len(ts); T = float(ts.sum()); T2 = float((ts * ts).sum())
        S1 = sin_all.sum(1); C1 = cos_all.sum(1)
        SS = (sin_all * sin_all).sum(1); CC = (cos_all * cos_all).sum(1); SC = (sin_all * cos_all).sum(1)
        TS = sin_all @ ts; TC = cos_all @ ts
        Y1 = float(ys.sum()); TY = float(ts @ ys); SY = sin_all @ ys; CY = cos_all @ ys
        A = np.zeros((len(cand), 4, 4), dtype=float)
        A[:, 0, 0] = N; A[:, 0, 1] = T; A[:, 0, 2] = S1; A[:, 0, 3] = C1
        A[:, 1, 0] = T; A[:, 1, 1] = T2; A[:, 1, 2] = TS; A[:, 1, 3] = TC
        A[:, 2, 0] = S1; A[:, 2, 1] = TS; A[:, 2, 2] = SS + self.harm_ridge; A[:, 2, 3] = SC
        A[:, 3, 0] = C1; A[:, 3, 1] = TC; A[:, 3, 2] = SC; A[:, 3, 3] = CC + self.harm_ridge
        B = np.stack([np.full_like(S1, Y1), np.full_like(S1, TY), SY, CY], axis=1)
        try:
            coef = np.linalg.solve(A, B[..., None])[..., 0]
        except np.linalg.LinAlgError:
            self.model = (t, c0_l, s_l, 0.0, 0.0, 0.0)
            return
        pred = (coef[:, 0:1] + coef[:, 1:2] * ts[None, :] + coef[:, 2:3] * sin_all + coef[:, 3:4] * cos_all)
        sse = ((ys[None, :] - pred) ** 2).sum(1)
        idx = int(np.argmin(sse))
        gain_r2 = 1.0 - float(sse[idx]) / sse_lin
        f_best = float(cand[idx]); w = 2 * math.pi * f_best
        c0, s, a, b = [float(v) for v in coef[idx]]
        amp = math.hypot(a, b)
        w_r2 = max(0.0, min(1.0, (gain_r2 - 0.20) / 0.30))
        w_amp = max(0.0, min(1.0, (amp - 0.25) / 0.35))
        w_h = w_r2 * w_amp
        if span * f_best < 0.45:
            w_h *= max(0.0, min(1.0, (span * f_best - 0.30) / 0.15))
        a_w = 1.0 - math.exp(-0.016 / 0.08)
        wh = self._w_h_prev + a_w * (w_h - self._w_h_prev)
        self._w_h_prev = wh
        self._freq_prev = f_best if (self._freq_prev is None or wh > 0.5) else self._freq_prev
        s_eff = (1.0 - wh) * s_l + wh * s
        c0_eff = (1.0 - wh) * c0_l + wh * c0
        self.model = (t, c0_eff, s_eff, wh * a, wh * b, w)

    def result(self, t_eval, h):
        t0 = float(t_eval); hh = max(0.0, float(h))
        # 短时丢检重捕后的 base 平滑桥接（不改变 lead 项，仅令当前位置锚点连续过渡）
        raw_b = self._raw_base_now(t0)
        base = raw_b
        if self._bridge_from is not None and self._bridge_t0 is not None:
            el_b = max(0.0, t0 - self._bridge_t0)
            if el_b > 0.25:
                self._bridge_from = None
                self._bridge_t0 = None
            else:
                tau_b = max(0.005, float(self.p.get('mv_bridge_tau_s', 0.045)))
                ab = 1.0 - math.exp(-el_b / tau_b)
                base = self._bridge_from + ab * (raw_b - self._bridge_from)
        if self.model is None:
            # 未攒够拟合样本（刚初锁/刚切板/刚丢检重捕 <0.15s）：move_lead=0、gyro_lead=0 不盲推
            return dict(aim=float(base), base=float(base), move_lead=0.0, gyro_lead=0.0)
        t_ref, c0, s, a, b, w = self.model
        dt0 = max(0.0, min(0.25, t0 - t_ref))
        harm0 = a * math.sin(w * dt0) + b * math.cos(w * dt0) if w > 0 else 0.0
        harmh = a * math.sin(w * (dt0 + hh)) + b * math.cos(w * (dt0 + hh)) if w > 0 else 0.0
        cap_g = float(self.p['gyro_lead_cap_deg'])
        gy = max(-cap_g, min(cap_g, harmh - harm0))
        mv = max(-self.move_cap, min(self.move_cap, s * hh))
        mv = self._out_guard(t0, mv, hh)
        gy = self._out_guard(t0, gy, hh)
        return dict(aim=float(base + mv + gy), base=float(base), move_lead=float(mv), gyro_lead=float(gy))


class _OrbitSlotBranch:
    """跨切板连续的轨道相位与自转角速度支路（Ω 不随锁定 ID 改变而重置）。"""

    def __init__(self, p, fx, cx):
        self.p = p
        self.R = float(p['orbit_r_m'])
        self.N = max(1, int(p['n_slots']))
        self.pll_k = float(p['pll_k'])
        self.fx_px = float(fx); self.cx_px = float(cx)
        self.reset()

    def reset(self):
        self.cx = None; self.cv = 0.0; self.ct = None
        self.p00 = float(self.p['center_r']) ** 2; self.p01 = 0.0; self.p11 = 900.0
        self.d_c = 3.4
        self.prev_y = None; self.prev_caz = None; self.prev_t = None
        self.om_win = []; self.om_lp = 0.0
        self.v_c_lp = 0.0
        self.u_rel = None; self.w_rel = None; self.rel_t = None
        self.cur_m = 0
        self._out_lp = None

    def _det_yaw(self, u_px, g_y_cap):
        return float(g_y_cap) - math.degrees(math.atan2(float(u_px) - self.cx_px, self.fx_px))

    def _ray_circle_rel(self, yaw_deg, c_az):
        thc = math.radians(c_az)
        cx, cz = -self.d_c * math.sin(thc), self.d_c * math.cos(thc)
        a = math.radians(yaw_deg)
        ex, ez = -math.sin(a), math.cos(a)
        ec = ex * cx + ez * cz
        disc = max(0.0, ec * ec - (cx * cx + cz * cz - self.R * self.R))
        sq = math.sqrt(disc)
        s = ec - sq
        if s < 0.5:
            s = ec + sq
        return s * ex - cx, s * ez - cz

    def _om_eff_rad_s(self):
        om_dps = _ag_soft_dead(math.degrees(self.om_lp), self.p['omega_dead_dps'])
        return math.radians(om_dps)

    def observe_dets(self, t_cap, det_cx_list, g_y_cap, dist_hint=None):
        if not det_cx_list or g_y_cap is None:
            return
        ys = [self._det_yaw(u, g_y_cap) for u in det_cx_list]
        t = float(t_cap)
        p = self.p
        if self.cx is None:
            self.cx = float(np.median(ys)); self.cv = 0.0; self.ct = t
            self.p00 = float(p['center_r']) ** 2; self.p11 = 900.0
        else:
            dt = t - self.ct
            if dt > 0.0:
                d = min(dt, 0.25)
                xp = self.cx + self.cv * d
                p00 = self.p00 + 2 * d * self.p01 + d * d * self.p11 + float(p['center_q']) * d ** 3 / 3.0
                p01 = self.p01 + d * self.p11 + float(p['center_q']) * d * d / 2.0
                p11 = self.p11 + float(p['center_q']) * d
                rs = 1.0 if len(ys) >= 2 else 5.0
                s = p00 + (float(p['center_r']) * rs) ** 2
                k0 = p00 / s; k1 = p01 / s
                inn = sum(_ag_wrap180(y - xp) for y in ys) / len(ys)
                self.cx = xp + k0 * inn; self.cv = self.cv + k1 * inn
                self.p00 = (1 - k0) * p00; self.p01 = (1 - k0) * p01; self.p11 = p11 - k1 * p01
                self.ct = t
        dt_obs = 0.016 if self.prev_t is None else max(1e-3, min(0.1, t - self.prev_t))
        self.v_c_lp += (1.0 - math.exp(-dt_obs / 0.08)) * (self.cv - self.v_c_lp)
        if dist_hint and 1.0 < float(dist_hint) < 15.0:
            self.d_c = 0.92 * self.d_c + 0.08 * float(dist_hint)

        if self.prev_y is not None and self.prev_t is not None:
            dt = t - self.prev_t
            if 0.004 < dt < 0.08:
                d_prev = [_ag_wrap180(y - self.prev_caz) for y in self.prev_y]
                d_cur = [_ag_wrap180(y - self.cx) for y in ys]
                cand = []
                for i, dc in enumerate(d_cur):
                    for j, dp in enumerate(d_prev):
                        if abs(_ag_wrap180(dc - dp)) < 1.8:
                            cand.append((abs(_ag_wrap180(dc - dp)), i, j))
                cand.sort()
                ui, uj = set(), set()
                for _, i, j in cand:
                    if i in ui or j in uj:
                        continue
                    ui.add(i); uj.add(j)
                    self.om_win.append((t, _ag_wrap180(d_cur[i] - d_prev[j]) / dt))
        self.prev_y = ys; self.prev_caz = self.cx; self.prev_t = t
        while self.om_win and t - self.om_win[0][0] > float(p['omega_win_s']):
            self.om_win.pop(0)
        if len(self.om_win) >= 5:
            vals = sorted(q[1] for q in self.om_win)
            k = max(1, int(0.2 * len(vals)))
            core = vals[k:-k] if len(vals) > 2 * k else vals
            dd_mean = sum(core) / len(core)
            k_geom = -self.R / max(0.5, (self.d_c - self.R))
            om_dps = (dd_mean / k_geom) * float(p['omega_geom_cal'])
            om_rad = math.radians(om_dps)
            tau = 0.035 if (om_rad * self.om_lp < 0.0) else float(p['omega_tau_s'])
            self.om_lp += (1.0 - math.exp(-dt_obs / tau)) * (om_rad - self.om_lp)

    def on_locked(self, t_cap, yaw_meas):
        t = float(t_cap)
        if self.cx is None:
            self.cx = float(yaw_meas); self.cv = 0.0; self.ct = t
        c_az = self.cx + self.cv * (t - self.ct) if self.ct is not None else self.cx
        u_m, w_m = self._ray_circle_rel(yaw_meas, c_az)
        om_r = self._om_eff_rad_s()
        if self.u_rel is None:
            self.u_rel, self.w_rel = u_m, w_m
            self.rel_t = t
            return
        dt = max(0.0, min(0.2, t - self.rel_t))
        up, wp = _ag_rot2(self.u_rel, self.w_rel, om_r * dt)
        ang_p = math.atan2(wp, up); ang_m = math.atan2(w_m, u_m)
        period = 2 * math.pi / self.N
        dang = (ang_m - ang_p + 0.5 * period) % period - 0.5 * period
        max_d = math.radians(15.0)
        dang = max(-max_d, min(max_d, dang))
        r_len = math.hypot(up, wp) + 0.25 * (math.hypot(u_m, w_m) - math.hypot(up, wp))
        ang_new = ang_p + self.pll_k * dang
        self.u_rel = r_len * math.cos(ang_new)
        self.w_rel = r_len * math.sin(ang_new)
        self.rel_t = t

    def result(self, t_eval, h, frac=1.0):
        t0 = float(t_eval); hh = max(0.0, float(h))
        tf = t0 + hh
        if self.u_rel is None or self.cx is None:
            c = float(self.cx) if self.cx is not None else 0.0
            return dict(aim=c, base=c, move_lead=0.0, gyro_lead=0.0, omega_dps=0.0, move_active=False)
        om_r = self._om_eff_rad_s()
        vc = _ag_soft_dead(self.v_c_lp, self.p['omega_cal_c_dead_dps'])

        def center_xz(t_abs):
            az = self.cx + vc * (t_abs - (self.ct if self.ct is not None else t_abs))
            thc = math.radians(az)
            return -self.d_c * math.sin(thc), self.d_c * math.cos(thc), az

        def rel_at(t_abs):
            return _ag_rot2(self.u_rel, self.w_rel, om_r * (t_abs - self.rel_t))

        xc_f, zc_f, az_f = center_xz(tf)
        xc_0, zc_0, az_0 = center_xz(t0)
        u_r_0, w_r_0 = rel_at(t0)
        u_r_f, w_r_f = rel_at(tf)
        period = 2 * math.pi / self.N
        slots = []
        for m in range(self.N):
            us, ws = _ag_rot2(u_r_f, w_r_f, m * period)
            xs, zs = xc_f + us, zc_f + ws
            rn = max(1e-6, math.hypot(us, ws)); dn = max(1e-6, math.hypot(xs, zs))
            facing = -(us * xs + ws * zs) / (rn * dn)
            slots.append((facing, m, us, ws))

        cur_idx = self.cur_m % self.N
        best_idx = max(range(self.N), key=lambda i: slots[i][0] + (0.05 if i == cur_idx else 0.0))
        _, m_best, us_f, ws_f = slots[best_idx]
        self.cur_m = m_best
        u0s, w0s = _ag_rot2(u_r_0, w_r_0, m_best * period)
        raw_aim = math.degrees(math.atan2(-(xc_f + frac * us_f), (zc_f + frac * ws_f)))
        raw_base = math.degrees(math.atan2(-(xc_0 + frac * u0s), (zc_0 + frac * w0s)))
        prev = self._out_lp
        self._out_lp = raw_aim if prev is None else prev + 0.35 * _ag_wrap180(raw_aim - prev)
        aim = self._out_lp
        base = raw_base
        # 移动预测分量：车心平移角变化贡献；gyro 分量 = 剩余轨道项（严格相加恒等式）
        pure_mv = _ag_wrap180(az_f - az_0)
        mv_cap = float(self.p['mv_lead_cap_deg'])
        mv_lead = max(-mv_cap, min(mv_cap, pure_mv))
        gy_lead = _ag_wrap180(aim - base - mv_lead)
        cap_g = float(self.p['gyro_lead_cap_deg'])
        gy_lead = max(-cap_g, min(cap_g, gy_lead))
        return dict(aim=float(aim), base=float(base), move_lead=float(mv_lead), gyro_lead=float(gy_lead),
                    omega_dps=float(math.degrees(om_r)), move_active=abs(vc) > 1.5)



class _SlotHarmonicTracker:
    """Model-driven multi-slot wide-band harmonic tracker (independent of external track IDs).

    Observations are world azimuths. Each frame every observation is assigned to the slot whose
    current model prediction is nearest (global greedy, one obs per slot per frame); unmatched
    observations open a new slot (LRU capped). Each slot keeps its own continuous unwrapped
    history, so a target plate can move across external tracker IDs without breaking history.
    Model per slot: y_s(tau) = c_s + v*tau + a_s*sin(w*tau) + b_s*cos(w*tau), shared w and v.
    """

    def __init__(self, win_s=4.5, f_min=0.12, f_max=4.5, amp_cap=24.0, amp_min=1.5, refit_s=0.06,
                 tau_w=1.4, ridge=0.9, max_slots=12, assign_tol=2.2, f_gate_hi=2.8,
                 ridge_v=30.0):
        self.win_s = float(win_s)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.amp_cap = float(amp_cap)
        self.amp_min = float(amp_min)
        self.f_gate_hi = float(f_gate_hi)
        self.refit_s = float(refit_s)
        self.tau_w = float(tau_w)
        self.ridge = float(ridge)
        # 共享线性项 v 的岭正则（远大于谐波 ridge）：慢自转 0.12–0.2Hz 慢摆与线性趋势强共线，
        # v 无惩罚时会把周期摆动的局部斜率当平移（trace 082643：v ±5°/s → mv ±2°，模式 move）。
        # 给 v 施加 ridge_v（相对 sxx≈N·τ² 仅 ~5–8% 收缩），共线部分改由 sin/cos 承担，
        # 真平移（线性不可被谐波解释）仍基本无损。
        self.ridge_v = float(ridge_v)
        self.max_slots = int(max_slots)
        self.assign_tol = float(assign_tol)
        self.reset()

    def reset(self):
        self.slots = {}          # slot_id -> dict(hist=[(t,y)], seg_y, last_used)
        self.next_slot = 1
        self.model = None        # dict(w, f, v, slots={sid:(c,a,b)}, t_ref, imp, amp, cycles, span)
        self.last_fit = -1e9
        self.w_lp = 0.0
        self.w_tgt = 0.0
        self.last_vnow = 99.0
        self.prev_t = None
        self.last_key_slot = {}

    def eval_slot(self, sid, t_abs):
        m = self.model
        if m is None or sid not in m['slots']:
            return None, None
        c, a, b = m['slots'][sid]
        dt = float(t_abs) - float(m['t_ref'])
        w = m['w']
        y = float(c + m['v'] * dt + a * math.sin(w * dt) + b * math.cos(w * dt))
        dy = float(m['v'] + a * w * math.cos(w * dt) - b * w * math.sin(w * dt))
        return y, dy

    def _slot_pred_now(self, sid, t):
        y, _ = self.eval_slot(sid, t)
        if y is not None:
            return y
        s = self.slots.get(sid)
        if s is not None and s['hist']:
            return float(s['hist'][-1][1])
        return None

    def ingest(self, t, obs):
        """obs: list of (key, y_world). Returns (key_to_slot: dict, obs_slots: list).

        Pass 1: same external key keeps its previous slot if prediction residual <= key_tol.
        Pass 2: remaining observations join remaining slots by nearest model prediction
                (lets a fresh external track ID seamlessly continue an existing physical slot).
        Pass 3: remaining observations open/recycle slots.
        """
        t = float(t)
        obs = [(it[0], float(it[1])) for it in (obs or []) if len(it) >= 2]
        key_tol = max(self.assign_tol, 3.5)
        used_o = set()
        used_s = set()
        assign = {}
        for oi, (key, y) in enumerate(obs):
            if key is None:
                continue
            sid = self.last_key_slot.get(key)
            if sid is None or sid not in self.slots or sid in used_s:
                continue
            p = self._slot_pred_now(sid, t)
            if p is None or abs(_ag_wrap180(y - p)) > key_tol:
                continue
            used_o.add(oi)
            used_s.add(sid)
            assign[oi] = sid
        sids = [s for s in self.slots.keys() if s not in used_s]
        pairs = []
        for oi, (key, y) in enumerate(obs):
            if oi in used_o:
                continue
            for sid in sids:
                p = self._slot_pred_now(sid, t)
                if p is None:
                    continue
                cost = abs(_ag_wrap180(y - p))
                pairs.append((cost, oi, sid))
        pairs.sort(key=lambda x: (x[0], x[1], x[2]))
        for cost, oi, sid in pairs:
            if oi in used_o or sid in used_s:
                continue
            if cost > self.assign_tol:
                continue
            used_o.add(oi)
            used_s.add(sid)
            assign[oi] = sid
        for oi, (key, y) in enumerate(obs):
            if oi in assign:
                continue
            sid = None
            idle = [(t - s['last_used'], s2) for s2, s in self.slots.items() if s2 not in used_s]
            idle = [q for q in idle if q[0] > 2.0]
            if idle:
                idle.sort(reverse=True)
                sid = idle[0][1]
                self.slots[sid] = dict(hist=[], seg_y=y, last_used=t)
            elif len(self.slots) < self.max_slots:
                sid = self.next_slot
                self.next_slot += 1
                self.slots[sid] = dict(hist=[], seg_y=y, last_used=t)
            else:
                # 2026-12-26 08:5x：回收槽优先选历史最短的（同长再取最久未用）。
                # 只按 last_used 回收会把“当前切走但仍会切回来的长历史物理板槽”清掉，
                # 重建槽要重新攒 4.5s 才能再过幅值/周期门控（纯旋转被误判回移动的根因之一）。
                victim = min(self.slots.items(),
                             key=lambda kv: (len(kv[1]['hist']), kv[1]['last_used']))[0]
                sid = victim
                self.slots[sid] = dict(hist=[], seg_y=y, last_used=t)
            used_s.add(sid)
            assign[oi] = sid
        key_to_slot = {}
        obs_slots = []
        for oi, (key, y) in enumerate(obs):
            sid = assign[oi]
            s = self.slots[sid]
            yu = s['seg_y'] + _ag_wrap180(y - s['seg_y'])
            s['seg_y'] = yu
            s['hist'].append((t, yu))
            s['last_used'] = t
            while s['hist'] and t - s['hist'][0][0] > self.win_s:
                s['hist'].pop(0)
            if key is not None:
                key_to_slot[key] = sid
                self.last_key_slot[key] = sid
            obs_slots.append(sid)
        return key_to_slot, obs_slots

    def refit(self, t):
        t = float(t)
        if self.model is not None and (t - self.last_fit) < self.refit_s:
            return self.model
        self.last_fit = t
        good = []
        for sid, s in self.slots.items():
            h = [q for q in s['hist'] if t - q[0] <= self.win_s]
            if len(h) >= 5 and (h[-1][0] - h[0][0]) >= 0.12:
                good.append((s['last_used'], sid, h))
        if not good:
            self.model = None
            self.w_tgt = 0.0
            return None
        good.sort(reverse=True)
        good = good[:4]
        if sum(len(g[2]) for g in good) < 18:
            self.model = None
            self.w_tgt = 0.0
            return None
        taus, ys, kids, wts = [], [], [], []
        for ki, (_lu, sid, h) in enumerate(good):
            for (tq, yq) in h:
                taus.append(tq - t)
                ys.append(yq)
                kids.append(ki)
                wts.append(math.exp((tq - t) / self.tau_w))
        taus = np.array(taus)
        ys = np.array(ys)
        kids = np.array(kids)
        wts = np.array(wts)
        sw = np.sqrt(wts)
        nk = len(good)

        def design(w):
            cols = [(kids == k).astype(float) for k in range(nk)] + [taus]
            for k in range(nk):
                m = (kids == k).astype(float)
                cols += [m * np.sin(w * taus), m * np.cos(w * taus)]
            return np.column_stack(cols)

        Xl = np.column_stack([(kids == k).astype(float) for k in range(nk)] + [taus])
        cl, *_ = np.linalg.lstsq(Xl * sw[:, None], ys * sw, rcond=None)
        rms_l = math.sqrt(float(np.sum(wts * (ys - Xl @ cl) ** 2)) / max(1e-9, float(np.sum(wts))))

        # 2026-12-26 9:0x 频率连续性：谐波已在线（w_lp>0.5）时在 f_prev ±35% 内细搜，
        # 防止慢自转 0.2Hz 模型某帧被新槽/切板样本带到 2–4Hz 假峰后整体掉线（w→0 退化线性 move）。
        f_grid = np.linspace(self.f_min, self.f_max, 88)
        if self.model is not None and self.w_lp > 0.5:
            f_prev = float(self.model.get('f', 0.0))
            if f_prev > 0.0:
                # 步长限制 ±0.035Hz/次（refit 60ms）：既防逐帧向 f_min 累积漂移（05:5x 实锤 0.17→0.12），
                # 也不妨碍 1s 内跟上真实转速变化（±0.5Hz）。
                lim = max(0.10, 0.30 * f_prev)
                f_loc = f_grid[np.abs(f_grid - f_prev) <= lim]
                if f_loc.size >= 3:
                    f_grid = f_loc
        # v 的岭正则随周期覆盖数自适应：<1 周期（慢自转共线）才需要大岭压残差；
        # ≥2 周期（快旋 v 与谐波正交）必须为 0，否则 v 被压 0.7°/s 破坏多槽相位拟合
        # （硬指标 2.5Hz vc=5 场景 k=1 槽预测偏 -0.75° 实锤）。
        cyc_prev = float(self.model.get('cycles', 0.0)) if self.model is not None else 0.0
        ridge_v_eff = self.ridge_v * max(0.0, min(1.0, (2.0 - cyc_prev) / 1.5))
        best = None
        for f in f_grid:
            w = 2 * math.pi * f
            X = design(w)
            Xw = X * sw[:, None]
            reg = np.zeros(X.shape[1])
            reg[nk] = ridge_v_eff
            reg[nk + 1:] = self.ridge
            try:
                c = np.linalg.solve(Xw.T @ Xw + np.diag(reg), Xw.T @ (ys * sw))
            except np.linalg.LinAlgError:
                continue
            sse = float(np.sum(wts * (ys - X @ c) ** 2))
            if best is None or sse < best[0]:
                best = (sse, float(f), c)
        if best is None:
            self.model = None
            return None
        f0 = best[1]
        for f in np.linspace(max(self.f_min, f0 - 0.08), min(self.f_max, f0 + 0.08), 11):
            w = 2 * math.pi * f
            X = design(w)
            Xw = X * sw[:, None]
            reg = np.zeros(X.shape[1])
            reg[nk] = ridge_v_eff
            reg[nk + 1:] = self.ridge
            try:
                c = np.linalg.solve(Xw.T @ Xw + np.diag(reg), Xw.T @ (ys * sw))
            except np.linalg.LinAlgError:
                continue
            sse = float(np.sum(wts * (ys - X @ c) ** 2))
            if sse < best[0]:
                best = (sse, float(f), c)
        sse, f, c = best
        rms_h = math.sqrt(sse / max(1e-9, float(np.sum(wts))))
        imp = 1.0 - rms_h / max(1e-6, rms_l)
        ww = 2 * math.pi * f
        v = float(c[nk])
        slots = {}
        amps = []
        for ki, (_lu, sid, _h) in enumerate(good):
            ck = float(c[ki])
            a = float(c[nk + 1 + 2 * ki])
            b = float(c[nk + 2 + 2 * ki])
            amp = math.hypot(a, b)
            if amp > self.amp_cap and amp > 1e-9:
                a *= self.amp_cap / amp
                b *= self.amp_cap / amp
                amp = self.amp_cap
            slots[sid] = (ck, a, b)
            amps.append(amp)
        # 2026-12-26 08:4x 纯旋转被误判为移动修复（trace 082643 实锤）：
        # 刚开/刚恢复的短历史槽拟合幅度会被 ridge 压到 ≈0，若与长槽一起取中位数会把整段谐波权重拖到 0，
        # 谐波一掉线 mv 立刻退化为线性斜率*0.33s（±6° 饱和）→ 模式从 spin 跳回 move。
        # 旋转幅度判据只统计历史覆盖 ≥0.45s 且样本 ≥20 的有效槽；没有有效槽时保守取全部。
        eff_amps = [amps[ki] for ki, (_lu, _sid, h) in enumerate(good)
                    if len(h) >= 20 and (h[-1][0] - h[0][0]) >= 0.45]
        amp_med = (float(np.median(eff_amps)) if eff_amps
                   else (float(np.median(amps)) if amps else 0.0))
        span = float(taus.max() - taus.min()) if len(taus) else 0.0
        cycles = span * float(f)
        w_tgt = 0.0
        if imp > 0.30 and amp_med > self.amp_min and float(f) <= self.f_gate_hi:
            w_tgt = min(1.0, (imp - 0.30) / 0.35) * min(1.0, (amp_med - self.amp_min) / 0.8)
            # 2026-12-26 08:5x：慢自转 0.12–0.2Hz 在 4.5s 窗只有 0.55–0.9 周期，原 0.55 门限把
            # w_tgt 压到 0.2–0.4 使谐波掉线退化成线性“移动”外推；放宽到 0.30 起步。
            w_tgt *= min(1.0, max(0.0, (cycles - 0.22) / 0.33))
        # 2026-12-26 9:2x 当前静止门控（trace 082643 0-24s 实锤：动作停住后 4.5s 窗仍含上一段
        # 运动，谐波拟合把静止 1–2s 判成 spin 并输出 gy 1.5–2.4°，静止靶被带动晃）。
        # 取各有效槽最近 0.10–0.30s 的实测原始角速度中位数；实测停住时谐波权重按活动度快速退。
        # 活动度用「路径速度」而非净位移速度：快旋 1–2.5Hz 的 0.6s 净位移可能≈0（整周期相消），
        # 净位移会误判静止把 w 关掉（硬指标旋转靶测试 1.2–2.5Hz 实锤）。这里把最近 0.6s 沿轨迹每
        # ~0.09–0.14s 的 |Δy|/Δt 合并取中位：静止噪声 <3°/s，旋转/移动 10–25°/s。
        v_nows = []
        for (_lu, _sid, h) in good:
            hh_ = [q for q in h if t - q[0] <= 0.60]
            if len(hh_) >= 3:
                last_t, last_y = hh_[0][0], hh_[0][1]
                for (tq, yq) in hh_[1:]:
                    dq = tq - last_t
                    if dq >= 0.08:
                        if dq <= 0.16:
                            v_nows.append(abs(_ag_wrap180(yq - last_y) / dq))
                        last_t, last_y = tq, yq
        v_now = float(np.median(v_nows)) if v_nows else 0.0
        self.last_vnow = v_now
        # 0.5–0.9s 位移速度：静止噪声在此尺度 <0.7°/s，慢摆(0.15–0.25Hz)即便在峰附近 0.6s 平均也 >2°/s
        if v_now < 5.0:
            w_tgt *= max(0.0, (v_now - 1.5) / 3.5)
        w_tgt = max(0.0, min(1.0, w_tgt))
        dt = 0.012 if self.prev_t is None else max(1e-3, min(0.1, t - self.prev_t))
        self.prev_t = t
        tw = 0.08 if w_tgt > self.w_lp else (0.16 if w_tgt <= 0.01 else 0.40)
        self.w_lp += (1.0 - math.exp(-dt / tw)) * (w_tgt - self.w_lp)
        self.w_tgt = w_tgt
        self.model = dict(w=ww, f=float(f), v=v, slots=slots, t_ref=t, imp=imp,
                          amp=amp_med, cycles=cycles, span=span,
                          rms_h=float(rms_h), rms_l=float(rms_l))
        return self.model



class _PeriodicHarmonicTracker:
    """锁定流周期多谐波模型（2026-12-26 9:2x 真机 trace 090051 纯旋转修复）。

    真机小陀螺/快旋时锁定板按面周期切换，`yaw_raw` 世界角呈周期锯齿（切板跳变 ±6° +
    板心扫过 ±5°，090051 基频 1.73Hz = 4×0.43Hz 自转）。旧槽谐波模型按"当前板自身正弦"
    外推，未来 h 内跨切板（占 60% 帧）会把当前板推到板外，复放 RMSE 3.5°。本类直接对
    锁定流拟合 y(τ)=c+vτ+Σ_{k=1..K}[a_k sin(kωτ)+b_k cos(kωτ)]（共享 ω，K 随周期覆盖数
    自适应），在 t+h 求值，切板跳变随周期相位自然预测；3.0s 窗稳态平滑抗离群，起转
    清静止前缀后 ~1.7s 收敛（<2s），失配时好模型冻结桥接 + 急停/毛刺门快速退出。
    - 置信门：imp(谐波相对线性解释度)、基波幅值 amp1、覆盖周期 cycles、路径速度活动度
      vnow（静止/急停噪声不触发）、线性速度/谐波速度比 |v|/(ω·amp1)（平移主导让位线性
      支路）。w_lp 快升(0.12s)/慢降(0.30s) 平滑，避免模式与超前量高频抖动。
    """

    def __init__(self, win_s=2.8, f_min=0.75, f_max=4.5, amp_cap=30.0, tau_w=1.2,
                 ridge=0.05, refit_s=0.05, imp_lo=0.26, imp_hi=0.42,
                 amp_lo=0.75, amp_hi=1.35, cyc_lo=1.0, cyc_hi=1.7,
                 vnow_lo=2.5, vnow_hi=6.0, ratio_hi=0.14, ratio_w=0.06,
                 f_use_max=2.7):
        self.win_s = float(win_s)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.amp_cap = float(amp_cap)
        self.tau_w = float(tau_w)
        self.ridge = float(ridge)
        self.refit_s = float(refit_s)
        self.imp_lo = float(imp_lo); self.imp_hi = float(imp_hi)
        self.amp_lo = float(amp_lo); self.amp_hi = float(amp_hi)
        self.cyc_lo = float(cyc_lo); self.cyc_hi = float(cyc_hi)
        self.vnow_lo = float(vnow_lo); self.vnow_hi = float(vnow_hi)
        self.ratio_hi = float(ratio_hi); self.ratio_w = float(ratio_w)
        # 适用频段上限：>2.7Hz（>1.5 板/秒×4 的快旋，如 360°/s 命中仿真 4Hz）槽/轨道支路更优，
        # 周期锯齿模型在 1 个领前时域 ≈ 整周期相移处相位误差敏感，不启用。
        self.f_use_max = float(f_use_max)
        self.coarse_f = np.linspace(self.f_min, self.f_max, 44)
        self.reset()

    def reset(self):
        self.buf = []
        self.prev_t = None
        self.last_t = None
        self.last_fit = -1e9
        self.model = None
        self.w_lp = 0.0
        self.w_tgt = 0.0
        self.f_prev = None
        self.last_vnow = 99.0
        self._last_w_t = None
        self.err_ema = 0.0
        self._err_t = None
        self.v_lp = 0.0
        self.a_lp = 0.0
        self._va_t = None
        self.w_trend = 0.0
        self._tr_t = None
        self.quiet_until = -1e9
        self.last_conf_t = -1e9
        self._act_reset_t = -1e9
        self._last_good = None
        self._last_good_t = -1e9

    @staticmethod
    def _design(tau, w, K):
        cols = [np.ones_like(tau), tau]
        for k in range(1, K + 1):
            cols += [np.sin(k * w * tau), np.cos(k * w * tau)]
        return np.column_stack(cols)

    def _solve_X(self, X, y, sw, ridge):
        """复用已构造的基函数矩阵求解（避免每频点重复构造 sin/cos 矩阵）。"""
        Xw = X * sw[:, None]
        reg = np.zeros(X.shape[1])
        reg[2:] = ridge
        try:
            return np.linalg.solve(X.T @ Xw + np.diag(reg), X.T @ (y * sw))
        except np.linalg.LinAlgError:
            return None

    def _solve(self, tau, y, sw, wts, w, K, ridge):
        return self._solve_X(self._design(tau, w, K), y, sw, ridge)

    def ingest(self, t, y, refit=True):
        t = float(t); y = float(y)
        if self.prev_t is None or (t - self.prev_t) > 0.45:
            self.buf = []
            self.model = None
            self.w_tgt = 0.0
            self.err_ema = 0.0
            self._err_t = None
        elif self.buf and abs(_ag_wrap180(y - self.buf[-1][1])) > 60.0:
            self.buf = []
            self.model = None
            self.w_tgt = 0.0
            self.err_ema = 0.0
            self._err_t = None
        # 2026-12-26 10:5x 静止→旋转切换时清掉旧静止前缀：否则 3s 窗大半是静止常数，谐波参数
        # 不可辨识（f 被噪声/别名拖到 0.7–1.1Hz），起转要 4s 才收敛；清空后只用转动段拟合
        # ~1.2s（2 个面周期）即达满权重。仅在上一轮活动度静止且当前突变活跃时触发。
        try:
            if (self.buf and len(self.buf) >= 6 and (t - self._act_reset_t) > 0.5
                    and float(self.last_vnow) < 1.5):
                q15 = min(self.buf, key=lambda q: abs((t - q[0]) - 0.18))
                if (t - q15[0]) >= 0.08:
                    v_jump = abs(_ag_wrap180(y - q15[1])) / max(0.05, t - q15[0])
                    if v_jump > 5.0:
                        self.buf = [q for q in self.buf if t - q[0] <= 0.04]
                        self.model = None
                        self.err_ema = 0.0
                        self._err_t = None
                        self._act_reset_t = t
                        self.last_vnow = 99.0
                        self.prev_t = t
        except Exception:
            pass
        # 模型失配监测（EMA）：持续失配=目标急停/运动性质突变，快速撤掉周期模型权
        # 防止停止瞬间继续按旋转相位给出 ±4–6° 反向/过冲提前量（trace 090051 292.99→293.4）。
        if self.model is not None:
            yp_chk, _ = self.eval_at(t)
            if yp_chk is not None:
                de = max(1e-3, min(0.1, t - (self._err_t if self._err_t is not None else t - 0.012)))
                self._err_t = t
                self.err_ema += (1.0 - math.exp(-de / 0.18)) * (_ag_wrap180(y - yp_chk) - self.err_ema)
        else:
            self.err_ema *= 0.9
        self.prev_t = t
        self.last_t = t
        self.buf.append((t, y))
        self.buf = [q for q in self.buf if t - q[0] <= self.win_s + 0.02]
        if refit and (t - self.last_fit) >= self.refit_s:
            self.last_fit = t
            self._fit(t)
        return self.model

    def _fit(self, t):
        buf = self.buf
        if len(buf) < 8 or (buf[-1][0] - buf[0][0]) < 0.25:
            self.model = None
            self._set_weight(0.0, t)
            self._set_trend(t, 0.0)
            return
        tau = np.array([q[0] - t for q in buf], dtype=float)
        ys = np.array([q[1] for q in buf], dtype=float)
        span = float(buf[-1][0] - buf[0][0])
        wts = np.exp(tau / max(0.05, self.tau_w))
        sw = np.sqrt(wts)
        Xl = np.column_stack([np.ones_like(tau), tau])
        try:
            cl = np.linalg.lstsq(Xl * sw[:, None], ys * sw, rcond=None)[0]
        except np.linalg.LinAlgError:
            self.model = None; self._set_weight(0.0, t); self._set_trend(t, 0.0); return
        rms_l = math.sqrt(float(np.mean((ys - Xl @ cl) ** 2)))
        if rms_l < 1e-4:
            self.model = None; self._set_weight(0.0, t); self._set_trend(t, 0.0); return

        if self.f_prev is not None and self.w_lp > 0.5:
            fgrid = self.coarse_f[np.abs(self.coarse_f - self.f_prev) <= 0.22]
            if fgrid.size < 3:
                fgrid = self.coarse_f
        else:
            fgrid = self.coarse_f
        best = None
        # 2026-12-26 10:3x 鲁棒频率选择：逐 f 先 LS 再用 Cauchy 重加权一次，并以截尾残差打分
        # （单个离群段 ±6° 不再把 1.3s 窗频率拖到 1.25Hz 导致权重崩塌/相位甩飞）。
        def _fit_at(f):
            cyc = span * f
            K = 3 if cyc >= 2.0 else (2 if cyc >= 1.25 else 1)
            w = 2.0 * math.pi * f
            X = self._design(tau, w, K)
            c0 = self._solve_X(X, ys, sw, self.ridge)
            if c0 is None:
                return None
            r0 = ys - X @ c0
            rw = wts / (1.0 + (r0 / 1.5) ** 2)
            c1 = self._solve_X(X, ys, np.sqrt(rw), self.ridge)
            if c1 is None:
                c1 = c0; r1 = r0
            else:
                r1 = ys - X @ c1
            loss = float(np.sum(wts * np.minimum(r1 * r1, 6.0)))
            return loss, float(f), K, c1
        for f in fgrid:
            cand = _fit_at(f)
            if cand is None:
                continue
            if best is None or cand[0] < best[0]:
                best = cand
        if best is None:
            self.model = None; self._set_weight(0.0, t); self._set_trend(t, 0.0); return
        # 细搜
        f0 = best[1]
        for f in np.linspace(max(self.f_min, f0 - 0.06), min(self.f_max, f0 + 0.06), 9):
            cand = _fit_at(f)
            if cand is not None and cand[0] < best[0]:
                best = cand
        sse, f, K, c = best
        # 2026-12-26 10:2x 鲁棒重加权（trace 095636 旋转段锁定流含切板毛刺/边板异常 ±6-8°）：
        # 标准 LS 会被少量离群点拉偏相位/幅值；在最优频率处做 2 轮 Cauchy 重加权（尺度 1.1°），
        # 压掉离群样本对周期模型系数与相位的影响，稳态更贴合真实板心轨迹。
        try:
            w_rob = wts.copy()
            X_b = self._design(tau, 2.0 * math.pi * f, K)
            for _ in range(2):
                c_r = self._solve_X(X_b, ys, np.sqrt(w_rob), self.ridge)
                if c_r is None:
                    break
                r_r = ys - X_b @ c_r
                c = c_r
                w_rob = wts / (1.0 + (r_r / 1.1) ** 2)
            r_f = ys - X_b @ c
            rms_h = math.sqrt(float(np.sum(wts * r_f * r_f)) / max(1e-9, float(np.sum(wts))))
        except Exception:
            rms_h = math.sqrt(sse / max(1e-9, float(np.sum(wts))))
        cyc = span * f
        imp = 1.0 - rms_h / max(1e-6, rms_l)
        wv = 2.0 * math.pi * f
        # 幅值限幅
        if K >= 1:
            amp1 = math.hypot(float(c[2]), float(c[3]))
            if amp1 > self.amp_cap and amp1 > 1e-9:
                sc = self.amp_cap / amp1
                c[2] *= sc; c[3] *= sc; amp1 = self.amp_cap
            for k in range(2, K + 1):
                ak = math.hypot(float(c[2 + 2 * (k - 1)]), float(c[3 + 2 * (k - 1)]))
                if ak > self.amp_cap and ak > 1e-9:
                    sc = self.amp_cap / ak
                    c[2 + 2 * (k - 1)] *= sc; c[3 + 2 * (k - 1)] *= sc
        else:
            amp1 = 0.0
        v = float(c[1])
        # 2026-12-26 11:4x 锯齿模板重建（trace 105539 纯旋转命中 50% 主因）：
        # 谐波 K3 模型在切板跳变处把 5.5° 跳变抹成 ~0.1s 过渡，落进两块板之间的空档 → 必然漏；
        # 用谐波拟合得到的基频相位 + 本周期残差上下包络 P/T 重建“下坡锯齿 + 瞬时回跳”，
        # 相位/频率仍由鲁棒谐波给出，且仅在检测到稀疏单帧跳变（频率显著低于正弦）时启用，
        # 纯正弦/硬指标合成场景保持原谐波输出不变。
        saw_params = None
        try:
            if len(buf) >= 20 and K >= 1:
                ts_b = np.array([q[0] for q in buf], dtype=float)
                dts = np.diff(ts_b)
                dyb = np.array([buf[i][1] - buf[i - 1][1] for i in range(1, len(buf))], dtype=float)
                rng_r = float(np.percentile(ys, 95) - np.percentile(ys, 5))
                if rng_r > 2.0:
                    jthr = max(2.0, 0.32 * rng_r)
                    pos = np.where((dyb > jthr) & (dts < 0.08))[0]
                    neg = np.where((dyb < -jthr) & (dts < 0.08))[0]
                    if 2 <= len(pos) + len(neg) <= max(4, int(0.16 * len(dyb))):
                        use_s = 1 if len(pos) >= len(neg) else -1
                        ev = pos if use_s > 0 else neg
                        ets = []
                        for ii in ev:
                            tq = float(buf[int(ii) + 1][0])
                            if not ets or tq - ets[-1] >= 0.12:
                                ets.append(tq)
                        if len(ets) >= 2:
                            tau_g = np.linspace(-0.5 / max(1e-3, f), 0.5 / max(1e-3, f), 65)
                            yg = self._design(tau_g, wv, K) @ c
                            res_g = yg - (c[0] + c[1] * tau_g)
                            P_h = float(np.max(res_g)); T_h = float(np.min(res_g))
                            if P_h - T_h > 1.5:
                                psi0 = math.atan2(float(c[3]), float(c[2]))
                                trend_b = c[0] + c[1] * tau
                                best_saw = None
                                for shift in (0.0, math.pi):
                                    for desc in (True, False):
                                        frac = np.mod((wv * tau + psi0 + shift) / (2.0 * math.pi), 1.0)
                                        res_pred = (P_h - frac * (P_h - T_h)) if desc else (T_h + frac * (P_h - T_h))
                                        rr = ys - (trend_b + res_pred)
                                        loss = float(np.mean(np.minimum(rr * rr, 25.0)))
                                        if best_saw is None or loss < best_saw[0]:
                                            best_saw = (loss, shift, desc)
                                loss_s, shift_s, desc_s = best_saw
                                rms_s = math.sqrt(loss_s)
                                if rms_s <= max(1.18 * rms_h, rms_h + 0.15) and rms_s < 3.2:
                                    saw_params = dict(psi=float(psi0 + shift_s), P=float(P_h), T=float(T_h), desc=bool(desc_s))
        except Exception:
            saw_params = None
        # 当前路径速度活动度（静止/急停噪声门控）
        vnow = 0.0
        if len(buf) >= 3:
            hh = [q for q in buf if t - q[0] <= 0.6]
            if len(hh) >= 3:
                vs = []
                lt, ly = hh[0][0], hh[0][1]
                for (tq, yq) in hh[1:]:
                    dq = tq - lt
                    if dq >= 0.08:
                        if dq <= 0.16:
                            vs.append(abs(_ag_wrap180(yq - ly) / dq))
                        lt, ly = tq, yq
                if vs:
                    vnow = float(np.median(vs))
        self.last_vnow = vnow
        ratio = abs(v) / max(0.5, wv * max(amp1, 1e-6))

        def sm(x, a, b):
            return max(0.0, min(1.0, (x - a) / (b - a)))

        wt = (sm(imp, self.imp_lo, self.imp_hi) * sm(amp1, self.amp_lo, self.amp_hi)
              * sm(cyc, self.cyc_lo, self.cyc_hi) * sm(vnow, self.vnow_lo, self.vnow_hi)
              * sm(self.ratio_hi - ratio, 0.0, self.ratio_w))
        # 模型失配门：EMA 残差过大或 f 单步跳变 >0.30Hz（相对锁定频率）视为急停/换动作
        f_ok = sm(self.f_use_max - f, 0.0, 0.25)
        wt *= sm(2.2 - abs(self.err_ema), 0.0, 0.5) * f_ok
        if self.f_prev is not None and self.w_lp > 0.5 and abs(f - self.f_prev) > 0.28:
            wt *= 0.1 * f_ok
        fast_drop = (f_ok > 0.5) and ((abs(self.err_ema) > 1.5) or (self.f_prev is not None and self.w_lp > 0.5 and abs(f - self.f_prev) > 0.24))
        if fast_drop and (self.w_lp > 0.5 or (t - self.last_conf_t) < 0.6):
            # 急停/换动作静默窗：联动压低槽模型权重 0.35s，防止稳态旋转后的残余正弦提前量
            # （仅在周期模型确实曾在线/刚在线过时启用，避免拟合失败态误伤槽模型）
            self.quiet_until = max(self.quiet_until, t + 0.35)
        # 2026-12-26 13:7x 平移速度/加速度独立状态（对联合模型线性项 v 做慢平滑再求导）：
        # 速度给平移提前量，加速度仅用于起步/减速补偿（±限幅，不让二阶项在噪声下放大）。
        if self._va_t is None:
            _vdt = 0.05
            self.v_lp = float(v)
        else:
            _vdt = max(0.01, min(0.15, float(t) - self._va_t))
            _av = 1.0 - math.exp(-_vdt / 0.10)
            _v_new = self.v_lp + _av * (float(v) - self.v_lp)
            _a_raw = max(-120.0, min(120.0, (_v_new - self.v_lp) / max(0.01, _vdt)))
            self.v_lp = _v_new
            self.a_lp += (1.0 - math.exp(-_vdt / 0.16)) * (_a_raw - self.a_lp)
        self._va_t = float(t)
        # 独立平移趋势可信度：只衡量联合模型的线性速度 v 是否可用，不受 ratio/谐波权重门影响。
        _tr_q = (sm(rms_h, 3.2, 1.8) * sm(vnow, 1.2, 4.0)
                 * sm(cyc, 0.45, 0.90) * sm(self.f_use_max + 0.8 - f, 0.0, 0.4)
                 * sm(2.2 - abs(self.err_ema), 0.0, 0.5))
        if self.f_prev is not None and self.w_lp > 0.5 and abs(f - self.f_prev) > 0.45:
            _tr_q *= 0.25
        self._set_trend(t, _tr_q)
        model_new = dict(f=float(f), K=int(K), w=float(wv), c=c, t_ref=float(t),
                         imp=float(imp), rms_h=float(rms_h), amp1=float(amp1),
                         cycles=float(cyc), span=float(span), v=float(v),
                         vnow=float(vnow), ratio=float(ratio), wgt=float(wt),
                         saw=saw_params)
        # 2026-12-26 11:0x 好模型冻结桥接：稳态旋转中偶发坏段（锁定跨板毛刺/异常帧）使单次拟合
        # 质量骤降时，不立刻把权重打到 0 回退线性/槽支路甩 ±5°，而是短时沿用最近可信模型
        # 外推（≤0.5s）；失配持续由 err_ema/quiet 与急停门接管释放。
        _freeze_ext = bool(getattr(self, 'freeze_ext', False))
        if (wt >= 0.25 and imp > 0.30) or (_freeze_ext and wt >= 0.18):
            self._last_good = dict(model_new)
            self._last_good_t = float(t)
        elif (wt < 0.15 and self._last_good is not None and self.w_lp > 0.25
              and (t - self._last_good_t) <= (1.20 if _freeze_ext else 0.55)):
            gm = dict(self._last_good)
            gm['vnow'] = float(vnow)
            self.model = gm
            self._set_weight(max(0.35, 0.9 * self.w_lp), t, fast_drop=False)
            return self.model
        self._set_weight(wt, t, fast_drop=fast_drop)
        if self.w_lp > 0.5:
            self.f_prev = f
        elif self.f_prev is None and wt > 0.05:
            self.f_prev = f
        self.model = model_new
        if self._last_good is not None and (t - self._last_good_t) > 1.2:
            self._last_good = None

    def _set_trend(self, t, q):
        t = float(t)
        dt = 0.012 if self._tr_t is None else max(1e-3, min(0.2, t - self._tr_t))
        self._tr_t = t
        tau = 0.12 if q > self.w_trend else 0.30
        self.w_trend += (1.0 - math.exp(-dt / tau)) * (float(q) - self.w_trend)
        self.w_trend = max(0.0, min(1.0, self.w_trend))

    def _set_weight(self, wt, t, fast_drop=False):
        self.w_tgt = float(wt)
        if self._last_w_t is None:
            self._last_w_t = float(t)
        dt = max(1e-3, min(0.12, float(t) - self._last_w_t))
        self._last_w_t = float(t)
        tau = 0.12 if wt > self.w_lp else (0.07 if fast_drop else 0.22)
        self.w_lp += (1.0 - math.exp(-dt / tau)) * (wt - self.w_lp)
        if self.w_lp > 0.5:
            self.last_conf_t = float(t)

    def eval_at(self, t):
        m = self.model
        if m is None:
            return None, None
        dt = float(t) - m['t_ref']
        w = m['w']; c = m['c']; K = m['K']
        saw = m.get('saw')
        if saw is not None:
            frac = float((w * dt + float(saw['psi'])) / (2.0 * math.pi) % 1.0)
            Pp = float(saw['P']); Tt = float(saw['T'])
            if saw.get('desc', True):
                yr = Pp - frac * (Pp - Tt)
                dy_r = -(Pp - Tt) * (w / (2.0 * math.pi))
            else:
                yr = Tt + frac * (Pp - Tt)
                dy_r = (Pp - Tt) * (w / (2.0 * math.pi))
            return float(c[0] + c[1] * dt + yr), float(c[1] + dy_r)
        y = float(c[0] + c[1] * dt)
        dy = float(c[1])
        for k in range(1, K + 1):
            a = float(c[2 + 2 * (k - 1)]); b = float(c[3 + 2 * (k - 1)])
            kw = k * w
            y += a * math.sin(kw * dt) + b * math.cos(kw * dt)
            dy += a * kw * math.cos(kw * dt) - b * kw * math.sin(kw * dt)
        return float(y), float(dy)


def _ag_periodic_reliable(ptr, slot_model):
    """周期模型是否可信：若槽模型拟合残差远优于周期模型（纯正弦/无切板场景，槽 rms << 周期 rms），
    说明周期模型（锯齿多谐波）不适用，禁用其覆盖与失配静默，保护硬指标合成场景与纯谐波跟踪。"""
    try:
        pm = ptr.model
        if pm is None:
            return False
        sr = (slot_model or {}).get('rms_h')
        pr = pm.get('rms_h')
        si = (slot_model or {}).get('imp')
        # 槽模型本身拟合极好（纯正弦硬指标场景：imp>0.85 且 rms<0.35°）：不允许周期锯齿模型覆盖
        if sr is not None and si is not None and float(sr) < 0.35 and float(si) > 0.85:
            return False
        if sr is not None and pr is not None and sr > 1e-6 and pr > 2.2 * sr + 0.15:
            return False
    except Exception:
        return False
    return True





class _TransHarmonicFitter:
    """纯平移往复运动的「线性趋势 + 单谐波 K1」拟合器（速度/加速度与旋转相位分离）。

    只用于形状确认无旋转（Ar 小、翻转 0）但位置呈明显往复摆动的片段（如手推靶来回晃动）。
    短窗 OLS 在正弦拐点会滞后半周期并把 mv 甩成反方向；这里在 2s 窗同时拟合 c+vτ+A sin(wτ+φ)，
    要求覆盖谐波解释力 imp、振幅与频率门限才生效，线性慢漂移（f<0.65Hz）不接管。
    """

    def __init__(self, win_s=2.0, f_lo=0.65, f_hi=2.6, refit_s=0.06):
        self.win_s = float(win_s); self.f_lo = float(f_lo); self.f_hi = float(f_hi)
        self.refit_s = float(refit_s)
        self.reset()

    def reset(self):
        self.buf = []
        self.model = None
        self.last_fit = -1e9
        self.w_lp = 0.0
        self._w_t = None
        self.last_vnow = 0.0

    def update(self, t, y, active=True):
        t = float(t); y = float(y)
        dt = 0.012 if self._w_t is None else max(1e-3, min(0.12, t - self._w_t))
        self._w_t = t
        self.buf.append((t, y))
        self.buf = [q for q in self.buf if t - q[0] <= self.win_s + 0.05]
        w_t = 0.0
        if active:
            if t - self.last_fit >= self.refit_s:
                self.last_fit = t
                self._fit(t)
            m = self.model
            if m is not None:
                w_t = m.get('w_q', 0.0)
        if not active:
            self.w_lp += (1.0 - math.exp(-dt / 0.08)) * (0.0 - self.w_lp)
            return
        tau = 0.12 if w_t > self.w_lp else 0.22
        self.w_lp += (1.0 - math.exp(-dt / tau)) * (w_t - self.w_lp)
        self.w_lp = max(0.0, min(1.0, self.w_lp))

    def _fit(self, t):
        buf = [q for q in self.buf if t - q[0] <= self.win_s]
        if len(buf) < 20 or (buf[-1][0] - buf[0][0]) < 0.9:
            self.model = None
            return
        tau = np.array([q[0] - t for q in buf], dtype=float)
        ys = np.array([q[1] for q in buf], dtype=float)
        Xl = np.column_stack([np.ones_like(tau), tau])
        cl = np.linalg.lstsq(Xl, ys, rcond=None)[0]
        rms_l = math.sqrt(float(np.mean((ys - Xl @ cl) ** 2)))
        if rms_l < 0.2:
            self.model = None
            return
        best = None
        for f in np.linspace(self.f_lo, self.f_hi, 32):
            w = 2.0 * math.pi * float(f)
            X = np.column_stack([np.ones_like(tau), tau, np.sin(w * tau), np.cos(w * tau)])
            reg = np.array([0.0, 0.5, 0.05, 0.05])
            try:
                c = np.linalg.solve(X.T @ X + np.diag(reg), X.T @ ys)
            except np.linalg.LinAlgError:
                continue
            r = ys - X @ c
            rms = math.sqrt(float(np.mean(r * r)))
            if best is None or rms < best[0]:
                best = (rms, float(f), c, w)
        if best is None:
            self.model = None
            return
        rms_h, f, c, w = best
        imp = 1.0 - rms_h / max(1e-6, rms_l)
        amp = math.hypot(float(c[2]), float(c[3]))
        y_now = float(c[0])  # dt=0 at t_ref
        # 当前点残差检查用最新拟合点在 t 的值（c[0] 即 t_ref=t 时的值）
        res_now = abs(float(ys[-1]) - y_now)
        sm = lambda x, a, b: max(0.0, min(1.0, (x - a) / (b - a)))
        w_q = sm(imp, 0.32, 0.55) * sm(amp, 1.1, 1.8) * sm(2.4 - res_now, 0.0, 0.8) * sm(rms_l, 0.4, 1.2)
        self.model = dict(t_ref=t, c=c, w=w, f=f, amp=amp, imp=imp, rms_h=rms_h, w_q=w_q,
                          v=float(c[1]))

    def eval_at(self, t):
        m = self.model
        if m is None:
            return None
        dt = float(t) - m['t_ref']
        c = m['c']; w = m['w']
        return float(c[0] + c[1] * dt + c[2] * math.sin(w * dt) + c[3] * math.cos(w * dt))



class _VaPhaseGate:
    """速度–加速度相态机（只对有角点真机路径开启）：减速只衰减归零不翻号，反向须驻留+净位移。

    二次加权最小二乘窗 0.24s：y(τ)=c+v_s·τ+0.5·a_s·τ²（权重 exp(τ/0.12)），配合 v_ols(0.16s)。
    输出 phase ∈ {idle, accel, cruise, decel, stop, reverse, spin_pending} 与门控后速度 v_gate。
    起转/切板/大跳变未决态直接 v_gate=0（零移动前馈）。
    """

    def __init__(self, v_min=2.0, a_min=12.0, fit_s=0.24, t_stay=0.10, t_zero=0.14,
                 t_rev=0.15, disp_min=1.1):
        self.v_min = float(v_min); self.a_min = float(a_min); self.fit_s = float(fit_s)
        self.t_stay = float(t_stay); self.t_zero = float(t_zero); self.t_rev = float(t_rev)
        self.disp_min = float(disp_min)
        self.reset()

    def reset(self):
        self.buf = []          # (t, y_unwrapped_shifted)
        self.seg_y = None
        self.last_t = None
        self.v_s = 0.0; self.a_s = 0.0; self.v_ols = 0.0
        self.v_lp = 0.0; self.a_lp = 0.0
        self.v_gate = 0.0
        self.v_dir = 0.0
        self.phase = 'idle'
        self._idle_t = 0.0; self._zero_t = 0.0; self._rev_t = 0.0
        self._freeze_a_until = -1e9
        self._freeze_v_until = -1e9
        self._act_lp = 0.0
        self._pend_until = -1e9
        self.act_move = False
        self._pend_until = -1e9

    def update(self, t, y, switched=False, jump=False, p_spin=0.0):
        t = float(t); y = float(y)
        dt = 0.012 if self.last_t is None else max(1e-3, min(0.1, t - self.last_t))
        if self.seg_y is None:
            self.seg_y = y
            self.buf = [(t, y)]
            self.last_t = t
            return self._out()
        yu = self.seg_y + _ag_wrap180(y - self.seg_y)
        prev_last = self.buf[-1][1] if self.buf else yu
        dprev = yu - prev_last
        if switched or jump or (abs(dprev) >= 2.5 and (t - self.last_t) < 0.09):
            # 历史整体平移去掉阶跃：当前样本保持真实未平滑位置 yu，不再对 seg_y 二次加 dprev
            if abs(dprev) > 0.8:
                self.buf = [(tq, yq + dprev) for (tq, yq) in self.buf]
            self._freeze_a_until = t + 0.05
            self._freeze_v_until = t + 0.03
        self.seg_y = yu
        self.buf.append((t, yu))
        self.buf = [q for q in self.buf if t - q[0] <= 0.60]
        self.last_t = t

        # 二次加权拟合（0.24s）
        win = [q for q in self.buf if t - q[0] <= self.fit_s + 0.02]
        if len(win) >= 6 and (win[-1][0] - win[0][0]) >= 0.14:
            taus = np.array([q[0] - t for q in win], dtype=float)
            ys = np.array([q[1] for q in win], dtype=float)
            # 3 点中值去单帧角点毛刺
            ym = ys.copy()
            for i in range(1, len(ys) - 1):
                ym[i] = float(np.median(ys[i - 1:i + 2]))
            w = np.exp(taus / 0.12)
            X = np.column_stack([np.ones_like(taus), taus, taus * taus])
            sw = np.sqrt(w)
            Xw = X * sw[:, None]
            try:
                c = np.linalg.solve(Xw.T @ Xw + np.diag([1e-5, 2e-3, 2e-3]), Xw.T @ (ym * sw))
                vs = float(c[1]); acc = 2.0 * float(c[2])
            except Exception:
                vs = self.v_s; acc = self.a_s
            ts = taus; A = np.column_stack([np.ones_like(ts), ts])
            try:
                co = np.linalg.lstsq(A, ym, rcond=None)[0]; vo = float(co[1])
            except Exception:
                vo = vs
            vs = max(-60.0, min(60.0, vs)); vo = max(-60.0, min(60.0, vo)); acc = max(-120.0, min(120.0, acc))
            if t < self._freeze_v_until:
                vs = self.v_s
            else:
                self.v_s += (1.0 - math.exp(-dt / 0.035)) * (vs - self.v_s)
            if t < self._freeze_a_until:
                self.a_s *= 0.9
            else:
                self.a_s += (1.0 - math.exp(-dt / 0.07)) * (acc - self.a_s)
            self.v_ols += (1.0 - math.exp(-dt / 0.06)) * (vo - self.v_ols)
        self.v_lp = self.v_s; self.a_lp = self.a_s

        v_s = self.v_s; a_s = self.a_s
        # 活动包络：近 0.45s 位置摆幅 >=1.8° 说明仍在往复运动，过峰点 v_s≈0 不能判静止 idle
        recent45 = [q[1] for q in self.buf if t - q[0] <= 0.45]
        rng45 = (max(recent45) - min(recent45)) if len(recent45) >= 5 else 0.0
        moving_ctx = bool(rng45 >= 1.8 or abs(v_s) >= 3.2)
        recent32 = [q[1] for q in self.buf if t - q[0] <= 0.32]
        rng32 = (max(recent32) - min(recent32)) if len(recent32) >= 4 else 0.0
        _act_now = bool(rng32 >= 1.5 or abs(v_s) >= 2.5)
        _tau_a = 0.06 if _act_now else 0.18
        self._act_lp += (1.0 - math.exp(-dt / _tau_a)) * ((1.0 if _act_now else 0.0) - self._act_lp)
        self.act_move = bool(self._act_lp > 0.45)
        q24 = min(self.buf, key=lambda q: abs((t - q[0]) - 0.24))
        disp24 = yu - q24[1]
        q5 = min(self.buf, key=lambda q: abs((t - q[0]) - 0.50))
        disp5 = yu - q5[1]
        low_cruise = bool(abs(disp5) >= 2.5 and abs(v_s) >= 1.0 and disp5 * v_s > 0.0)

        # 起转未决态：p_spin 0.12–0.55 或首次进入后最短驻留 0.18s（避免 0.05s 一闪而过）
        _want_pend = bool(0.12 < float(p_spin) < 0.55)
        if _want_pend and self._pend_until < t:
            self._pend_until = t + 0.18
        _pend_active = bool(_want_pend or (t < self._pend_until and float(p_spin) < 0.75))
        if _pend_active:
            self.act_move = False
            self.phase = 'spin_pending'
            self.v_gate *= math.exp(-dt / 0.03)
            if abs(self.v_gate) < 0.1:
                self.v_gate = 0.0
            return self._out()

        # 参考方向：优先门控速度方向，其次上一次有效方向；idle 且无运动时按当前 v_s
        ref_dir = math.copysign(1.0, self.v_gate) if abs(self.v_gate) >= 0.3 else (
            self.v_dir if self.v_dir != 0.0 else (math.copysign(1.0, v_s) if abs(v_s) >= 0.5 else 0.0))
        opposite = bool(ref_dir != 0.0 and v_s * ref_dir < 0.0 and abs(v_s) >= self.v_min)

        # 反向确认（从 stop/decel 过零后）：反向 v 与 a 同号持续 + 净位移同向
        rev_cond = bool(v_s * ref_dir < 0.0 and v_s * a_s >= 0.0 and abs(a_s) >= 0.5 * self.a_min and abs(v_s) >= self.v_min
                        and disp24 * v_s > 0.0 and abs(disp24) >= self.disp_min)
        if rev_cond:
            self._rev_t += dt
        else:
            self._rev_t = max(0.0, self._rev_t - dt)

        def _go_active(v_target, phase_name):
            self.phase = phase_name
            self.v_gate += (1.0 - math.exp(-dt / 0.04)) * (v_target - self.v_gate)
            self.v_gate = max(-60.0, min(60.0, self.v_gate))
            if abs(self.v_gate) > 0.3:
                self.v_dir = math.copysign(1.0, self.v_gate)
            self._zero_t = 0.0; self._rev_t = 0.0; self._idle_t = 0.0
            return self._out()

        # 已获反向许可：直接切入新方向
        if self._rev_t >= self.t_rev and abs(v_s) >= self.v_min and disp24 * v_s > 0:
            return _go_active(0.7 * v_s + 0.3 * self.v_ols, 'reverse')

        if self.phase in ('idle', 'stop'):
            self.v_gate = 0.0
            self._zero_t += dt
            if not moving_ctx and abs(v_s) < self.v_min and abs(disp5) < 2.0:
                self._idle_t += dt
                if self._zero_t >= self.t_stay:
                    self.phase = 'idle'
                return self._out()
            # 离开 stop/idle：同向重启只需驻留过 T_zero + 位移同向；反向有 0.40s 匀速退路
            same_dir = (ref_dir == 0.0 or v_s * ref_dir >= 0.0)
            rev_fallback = bool(self._zero_t >= 0.40 and abs(v_s) >= self.v_min
                                and abs(disp24) >= 1.2 and disp24 * v_s > 0)
            if abs(v_s) >= self.v_min * 0.8 and (same_dir or rev_fallback):
                # 同向重启可用 v_ols 交叉校验，避免纯噪声斜率
                vo_same = (self.v_ols * v_s > 0.0 and abs(self.v_ols) >= 1.0)
                if vo_same or same_dir:
                    return _go_active(0.6 * v_s + 0.4 * self.v_ols, 'accel' if (v_s * a_s >= 0) else 'cruise')
            self.phase = 'stop' if self._zero_t < 10.0 else self.phase
            return self._out()

        # accel / cruise / decel
        if opposite or (self.phase == 'decel' and v_s * ref_dir < 0.0):
            # 减速/候选反向：只衰减到 0，不翻转符号
            self.phase = 'decel'
            self.v_gate *= math.exp(-dt / 0.05)
            if abs(self.v_gate) < 0.25:
                self.v_gate = 0.0; self.phase = 'stop'; self._zero_t = 0.0
            return self._out()
        if abs(v_s) < self.v_min and not moving_ctx and not low_cruise:
            # 非活动包络下速度确实跌低：进入短暂减速后归零
            self.phase = 'decel'
            self.v_gate *= math.exp(-dt / 0.06)
            if abs(self.v_gate) < 0.3:
                self.v_gate = 0.0; self.phase = 'stop'; self._zero_t = 0.0
            return self._out()
        v_tgt = 0.65 * v_s + 0.35 * self.v_ols
        if low_cruise and abs(v_s) < self.v_min:
            v_tgt = disp5 / 0.5
        return _go_active(v_tgt, 'accel' if (v_s * a_s > 0) else 'cruise')

    def _out(self):
        return dict(v_gate=float(self.v_gate), v_s=float(self.v_s), a_s=float(self.a_s),
                    v_ols=float(self.v_ols), phase=self.phase)
