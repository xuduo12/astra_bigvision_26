"""固定节拍增量下发器（上位机 → C 板，默认 100 Hz，2026-12-25 夜）。

背景（follow_20261225_233933 实测）：中心伺服分支原来在主循环里直接 link.send_delta()，
并用 `now_push - cs_last_push_t >= 0.03` 节流，65–66 Hz 相机帧量化后实测只有 22–25 Hz
送到 C 板，每次 0.3–2° 大台阶，等于给外环加 40 ms 零阶保持 + 阶梯量化，养出 4–5 Hz
极限环。因此把发送移到独立 100 Hz 线程：主循环按帧算“这一帧应走的总增量”，线程按拍发。

2026-12-26 发射律重写（复放同 trace 的帧时间戳实测）：原实现用
    ticks = round(dt/period); elapsed = min(ticks_since_submit, ticks-1)
    ticks_left = ticks - elapsed
分摊 pending；但在 50–100 fps 相机下 dt ∈ [1,2] 拍，ticks_since_submit ≥ ticks-1 恒成立
→ ticks_left 恒为 1 → 每帧总增量在下一拍**整发**、其余拍发 0。实测 65 fps 稳态：
零拍比例 37.5%、tick 级粗糙度 Σ|Δu|/Σ|u| = 1.10、峰值/均值 84×（等效 66 Hz 台阶 + 100 Hz 空拍）。
改为按“速率”发射：
  - submit(dy, dp, frame_dt)：rate = Δu / dt（Δu 构造上已 ∝ dt，故 rate 与帧率无关），pending += Δu；
  - 每拍：emit = rate·period + corr_gain·pending（单拍限幅 max_chunk_deg，超出部分留在 pending），
    pending -= emit → 舍入/帧间隔抖动自动收束、长期总量守恒；
  - 无新帧超过 flush_idle_s（流结束）或进入冻结态：残余 pending 一次性排空；
  - freeze()：rate 清零、不再接受新速率，残余余额排空后按拍只发 0 保活（C 板不动）。
复放同 trace（corr_gain=0.2）：零拍 1.6%（仅死区内真实 0 指令帧）、粗糙度 0.24、总量守恒 0.00%。
"""
from __future__ import annotations
import math
import threading
import time

from .yaw_filter import wrap180


def pacer_emit(pending_y, pending_p, rate_y, rate_p, period, corr_gain, max_chunk,
               flush=False):
    """单拍发射量（纯函数，便于回归）：返回 (dy, dp, new_pending_y, new_pending_p)。

    flush=True：把残余 pending 一次排空（仍受 max_chunk 限幅，余量留在 pending 下拍继续）。
    """
    if flush:
        dy, dp = pending_y, pending_p
    else:
        dy = rate_y * period + pending_y * corr_gain
        dp = rate_p * period + pending_p * corr_gain
    if abs(dy) > max_chunk:
        dy = max_chunk if dy > 0.0 else -max_chunk
    if abs(dp) > max_chunk:
        dp = max_chunk if dp > 0.0 else -max_chunk
    ny, np_ = pending_y - dy, pending_p - dp
    if abs(ny) < 1e-12:
        ny = 0.0
    if abs(np_) < 1e-12:
        np_ = 0.0
    return dy, dp, ny, np_


class DeltaPacer:
    """把按帧提交的 Δyaw/Δpitch（度）以固定 hz 平滑下发；线程安全。"""

    def __init__(self, send_fn, hz=100.0, max_chunk_deg=1.5, corr_gain=0.2,
                 flush_idle_s=0.035, log=None, event_kick=False):
        self._send = send_fn
        self.hz = max(1.0, float(hz))
        self.period = 1.0 / self.hz
        self.max_chunk_deg = max(0.05, float(max_chunk_deg))
        self.corr_gain = min(1.0, max(0.0, float(corr_gain)))
        self.flush_idle_s = max(self.period, float(flush_idle_s))
        self.log = log or (lambda *a: None)
        self._lock = threading.Lock()
        # 2026-12-28 事件触发相位重置（event_kick）：submit 到达立即先发一拍（dt=距上次发射的真实间隔），
        # 并把固定节拍相位重置到 now+period；保留 hz 节拍速率发射（平滑性不变），只去掉新帧信息
        # 等到下一拍的 0..period 相位等待（200Hz 下均值 2.5ms）。
        self.event_kick = bool(event_kick)
        self._emit_lock = threading.Lock()
        self._last_emit = None
        self._nxt = time.monotonic()
        self._pending = [0.0, 0.0]      # 待发增量余额（度）
        self._rate = [0.0, 0.0]         # 期望发射速率（度/秒）
        self._rate_t = None             # 最近一次 submit 的 monotonic 时刻（None=无速率）
        self._flush = False             # 正在排空残余余额
        self._freeze = True             # 初始冻结：未识别前只发 0 增量
        self._stop = threading.Event()
        # 统计
        self.sent = 0
        self.send_fail = 0
        self.max_gap_s = 0.0
        self.measured_hz = 0.0
        self._stat_t0 = None
        self._stat_n = 0
        self._last_tick = None
        self._th = threading.Thread(target=self._run, name="delta-pacer", daemon=True)
        self._th.start()

    # ---------------- 主循环接口 ----------------
    def submit(self, dy, dp, frame_dt_s=0.015):
        """提交本帧总增量（度）与帧间隔（秒）：rate=Δu/dt，余额进 pending。"""
        with self._lock:
            self._freeze = False
            self._flush = False
            dt = min(0.10, max(0.005, float(frame_dt_s)))
            dyy, dpp = float(dy), float(dp)
            self._pending[0] += dyy
            self._pending[1] += dpp
            self._rate[0] = dyy / dt
            self._rate[1] = dpp / dt
            self._rate_t = time.monotonic()
        if self.event_kick:
            self._kick()

    def freeze(self):
        """冻结：不再有速率（后续发 0 保活）；上一帧已提交的残余余额排空一次后归零。"""
        with self._lock:
            self._freeze = True
            self._flush = False
            self._rate[0] = self._rate[1] = 0.0
            self._rate_t = None

    def stats(self) -> dict:
        return {"hz": self.hz, "measured_hz": round(self.measured_hz, 2),
                "sent": int(self.sent), "send_fail": int(self.send_fail),
                "max_gap_ms": round(self.max_gap_s * 1000.0, 2)}

    def close(self):
        self._stop.set()
        if self._th.is_alive():
            self._th.join(timeout=1.0)

    @property
    def is_frozen(self) -> bool:
        with self._lock:
            return self._freeze

    # ---------------- 线程 ----------------
    def _next_chunk(self, dt=None):
        with self._lock:
            if self._freeze:
                if self._pending[0] == 0.0 and self._pending[1] == 0.0:
                    return 0.0, 0.0
                dy, dp, ny, np_ = pacer_emit(
                    self._pending[0], self._pending[1], 0.0, 0.0,
                    self.period, self.corr_gain, self.max_chunk_deg, flush=True)
                self._pending[0], self._pending[1] = ny, np_
                return dy, dp
            if self._rate_t is None:
                return 0.0, 0.0
            now = time.monotonic()
            if not self._flush and (now - self._rate_t) > self.flush_idle_s:
                self._flush = True
                self._rate[0] = self._rate[1] = 0.0
            _dt = self.period if dt is None else float(dt)
            dy, dp, ny, np_ = pacer_emit(
                self._pending[0], self._pending[1], self._rate[0], self._rate[1],
                _dt, self.corr_gain, self.max_chunk_deg, flush=self._flush)
            self._pending[0], self._pending[1] = ny, np_
            if self._flush and ny == 0.0 and np_ == 0.0:
                self._flush = False
                self._rate_t = None
            return dy, dp

    def _tick_once(self, dt=None):
        """单次下发（节拍线程与事件触发共用；_emit_lock 串行化串口写入）。"""
        now = time.monotonic()
        with self._emit_lock:
            if dt is None and self.event_kick and self._last_emit is not None:
                dt = min(4.0 * self.period, max(0.001, now - self._last_emit))
            dy, dp = self._next_chunk(dt)
            self._last_emit = now
            try:
                ok = bool(self._send(dy, dp))
            except Exception:
                ok = False
            if ok:
                self.sent += 1
            else:
                self.send_fail += 1

    def _kick(self):
        """事件触发：新帧 submit 立即发射一拍，固定节拍相位重定位到 now+period。"""
        self._tick_once()
        with self._emit_lock:
            base = self._last_emit if self._last_emit is not None else time.monotonic()
        self._nxt = base + self.period

    def _run(self):
        nxt = time.monotonic()
        self._nxt = nxt
        self._stat_t0 = nxt
        while not self._stop.is_set():
            now = time.monotonic()
            cur = self._nxt if self.event_kick else nxt
            if now < cur:
                self._stop.wait(min(cur - now, 0.003))
                continue
            # 落后超过 3 拍（调度抖动/CPU 抢）不补发积压，重新对齐节拍
            if now - cur > 3.0 * self.period:
                if self.event_kick:
                    self._nxt = now
                else:
                    nxt = now
            if self._last_tick is not None:
                gap = now - self._last_tick
                if gap > self.max_gap_s:
                    self.max_gap_s = gap
            self._last_tick = now
            self._tick_once()
            if self.event_kick:
                self._nxt = time.monotonic() + self.period
            else:
                nxt += self.period
            self._stat_n += 1
            if now - self._stat_t0 >= 2.0:
                self.measured_hz = self._stat_n / (now - self._stat_t0)
                self._stat_n = 0
                self._stat_t0 = now


class AbsTargetAccumulator:
    """abs（绝对角）模式：把中心伺服的“增量”在主机侧累计成绝对目标 (yaw°, pitch°)。

    迁移背景（2026-12-25 夜，按电控要求 delta → abs）：
      delta 模式靠 C 板累加器积分增量、主机不记账目标位置；abs 模式下行帧直接是
      绝对目标角，C 板自己做位置闭环，所以主机必须自己累计：
          target_yaw  += dyaw      （正 dyaw = yaw 增大，与 0x81 反馈同向）
          target_pitch -= dpitch   （正 dpitch = 抬头 = state_pitch 减小，与增量同号约定）
      - 首帧 / 停发超过 resync_gap_s（C 板看门狗可能已回中或重新上电）：按当前 0x81
        反馈无扰起步（bumpless：target=fb），不把历史累计目标甩出去；
      - 反馈无效时返回 None（等状态帧，不盲发）；
      - commit() 只在 link.send 成功后调用：串口瞬断丢帧不记账。
    """

    # 2026-12-26 电控绝对角协议：机械软限位 yaw[-50.06,47.86]° / pitch[15.94,76.05]°，
    # 视觉内部目标留 ~1-2° 余量（协议建议 yaw[-48.13,45.84]° / pitch[18.33,73.34]°）
    DEFAULT_YAW_LIM = (-48.13, 45.84)
    DEFAULT_PITCH_LIM = (18.33, 73.34)

    def __init__(self, resync_gap_s=0.25, yaw_lim=None, pitch_lim=None,
                 slew_yaw_rad_s=0.5, slew_pitch_rad_s=1.0):
        self.resync_gap_s = max(0.05, float(resync_gap_s))
        self.slew_yaw_rad_s = max(0.05, float(slew_yaw_rad_s))
        self.slew_pitch_rad_s = max(0.05, float(slew_pitch_rad_s))
        self.yaw_lim = tuple(yaw_lim) if yaw_lim is not None else self.DEFAULT_YAW_LIM
        self.pitch_lim = tuple(pitch_lim) if pitch_lim is not None else self.DEFAULT_PITCH_LIM
        self.y = None
        self.p = None
        self.last_tx = 0.0
        self.resyncs = 0
        self.steps = 0
        self.clamped = 0
        self._init_guard_state()

    def need_resync(self, now):
        return self.y is None or (float(now) - self.last_tx) > self.resync_gap_s

    def step(self, dy, dp, now, fb_yaw, fb_pitch):
        """算下发的绝对目标；需重同步但反馈无效时返回 None。"""
        if self.need_resync(now):
            if fb_yaw is None or fb_pitch is None:
                return None
            self.y = wrap180(float(fb_yaw))
            self.p = float(fb_pitch)
            self.resyncs += 1
        ty = wrap180(self.y + float(dy))
        tp = self.p - float(dp)
        # 目标自限幅（留余量，目标长期顶机械限位会让外环目标积分饱和）
        ty_c = max(self.yaw_lim[0], min(self.yaw_lim[1], ty))
        tp_c = max(self.pitch_lim[0], min(self.pitch_lim[1], tp))
        if abs(ty_c - ty) > 1e-12 or abs(tp_c - tp) > 1e-12:
            self.clamped += 1
        return ty_c, tp_c

    def commit(self, ty, tp, now):
        self.y = wrap180(float(ty))
        self.p = float(tp)
        self.last_tx = float(now)
        self.last_out = (self.y, self.p, float(now))
        self._slew_ref = (self.y, self.p, float(now))
        if getattr(self, "_pos_hist", None) is not None:
            self._pos_hist.append((float(now), self.y, self.p))
            while self._pos_hist and self._pos_hist[0][0] < float(now) - 0.03:
                self._pos_hist.pop(0)
        self.steps += 1

    # ================= 2026-12-26 电控最终联调规范：预同步 + 统一限速 + 断言 =================
    # 背景（电控 EmberProbe 实机抓数）：操作员手拨 BACK↔ZERO；ZERO 态 0x1 零力矩头随重力漂移，
    # 切回 BACK 后电控 4ms 内直接按串口缓存最后一帧 pitch_abs 闭环（KP=250，无首帧插值）。
    # 若视觉在非跟踪态发累加器残留旧目标（如 0.6145 rad）而编码器已漂到 0.975 rad，进 BACK 必猛冲。
    FB_FRESH_S = 0.05            # 重同步/预同步反馈新鲜度门限（原 0.25 s → 0.05 s）
    SLEW_RAD_S = 1.0             # pitch 目标限速 1.0 rad/s（pitch 已实测 100%<0.01rad，保持不变）
    SLEW_YAW_RAD_S = 0.5         # yaw 目标限速 0.5 rad/s（28.6°/s）：20ms 窗跳变上界≈0.01 rad（电控实测曾 0.037 rad）
    SLEW_DT_CAP_S = 0.012        # 单拍限速预算 dt 上限：只按真实已过时间且 ≤12ms 计，杜绝卡顿补发跳变
    ASSERT_DIFF_RAD = 0.03       # 恢复保护窗口内 |待发送 pitch_abs - 编码器 pitch| > 0.03 rad 强制改发编码器
    ASSERT_WIN_S = 0.5           # 重同步/恢复后的安全断言保护窗口时长（秒）

    def _init_guard_state(self):
        self.last_out = None      # 上次实际成功写入串口的绝对目标 (y_deg, p_deg, wall_t)
        self._slew_ref = None     # 出口限速器参考基准（commit 后与 last_out 一致）
        self.presync = True       # 初始未跟踪：处于预同步态
        self.recover_until = 0.0  # 安全断言窗口截止时刻（time.time 口径）
        self.slew_clamped = 0     # 出口限速器裁剪次数
        self.guard_forced = 0     # 安全断言强制改发编码器次数
        self.presync_n = 0        # 预同步发送计数
        self._pos_hist = []       # 最近实发位置 (t, y, p)，用于严格 10ms 滑窗位移预算

    def fb_is_fresh(self, st_fb, now_wall):
        """0x81 状态是否新鲜可用于预同步/重同步：valid 且 0 <= age <= 0.05s。"""
        if st_fb is None or not getattr(st_fb, "valid", False):
            return False
        if getattr(st_fb, "yaw_deg", None) is None or getattr(st_fb, "pitch_deg", None) is None:
            return False
        age = float(now_wall) - float(getattr(st_fb, "t_recv", 0.0) or 0.0)
        return 0.0 <= age <= self.FB_FRESH_S

    def _limit_to_ref(self, ty_c, tp_c, now_wall, clamp_lim=True):
        """唯一下行硬限速收口：相对上一拍实际成功发送值（_slew_ref，由 commit 更新）
        限制本拍变化 ≤ slew_axis × min(dt_real, SLEW_DT_CAP_S)。
        由于 dt_eff ≤ dt_real，在任意时间窗 [t_a, t_b] 内累加移动量严格 ≤ slew_axis × (t_b−t_a)，
        与线程抖动/重同步/预同步分支无关，数学上保证不超限。"""
        if self._slew_ref is None:
            return float(ty_c), float(tp_c)
        ry, rp, rt = self._slew_ref
        dt = float(now_wall) - float(rt)
        if dt <= 0.0:
            dt = 0.005
        dt = min(dt, self.SLEW_DT_CAP_S)
        max_dy = math.degrees(self.slew_yaw_rad_s) * dt
        max_dp = math.degrees(self.slew_pitch_rad_s) * dt
        dy_raw = wrap180(ty_c - ry)
        dp_raw = tp_c - rp
        dy_o = max(-max_dy, min(max_dy, dy_raw))
        dp_o = max(-max_dp, min(max_dp, dp_raw))
        if abs(dy_o - dy_raw) > 1e-9 or abs(dp_o - dp_raw) > 1e-9:
            self.slew_clamped += 1
        out_y = wrap180(ry + dy_o)
        out_p = rp + dp_o
        if clamp_lim:
            out_y = max(self.yaw_lim[0], min(self.yaw_lim[1], out_y))
            out_p = max(self.pitch_lim[0], min(self.pitch_lim[1], out_p))
        # 严格任意 10ms 滑窗峰峰值预算：任意真实 10ms 窗内位移 ≤ slew×10ms（yaw ≤0.005 rad、pitch ≤0.01 rad），
        # 与 pacer 线程间隔抖动无关（原单拍 min(dt,12ms) 预算在多拍密集发送时可叠加超 10ms 位移）。
        win_s = 0.01
        cap_y = math.degrees(self.slew_yaw_rad_s) * win_s - 1e-9
        cap_p = math.degrees(self.slew_pitch_rad_s) * win_s - 1e-9
        recent = [(ty, tp) for (tw, ty, tp) in getattr(self, "_pos_hist", ()) if (now_wall - float(tw)) <= win_s + 1e-6]
        if recent:
            ys = [q[0] for q in recent]; ps = [q[1] for q in recent]
            lo_y, hi_y = max(ys) - cap_y, min(ys) + cap_y
            if lo_y <= hi_y:
                out_y = max(lo_y, min(hi_y, out_y))
            lo_p, hi_p = max(ps) - cap_p, min(ps) + cap_p
            if lo_p <= hi_p:
                out_p = max(lo_p, min(hi_p, out_p))
        return out_y, out_p

    def step_presync(self, now_wall, fb_yaw_deg, fb_pitch_deg):
        """非主动跟踪态（持续丢目标冻结/启动未锁/待机）：目标向最新鲜 0x81 编码器角收敛，
        但必须经过与跟踪态相同的出口硬限速（相对上一拍实发值），不再无保护瞬跳到编码器。
        稳态收敛后目标与编码器严格一致（差=0），保证手拨 ZERO→BACK 时缓存目标≈编码器角。
        预同步值不夹窄软限幅（编码器本身在物理限位内）。"""
        cy = wrap180(float(fb_yaw_deg))
        cp = float(fb_pitch_deg)
        oy, op = self._limit_to_ref(cy, cp, now_wall, clamp_lim=False)
        self.presync = True
        self.presync_n += 1
        self.y = oy
        self.p = op
        return oy, op

    def step_track(self, dy, dp, now_wall, fb_yaw_deg, fb_pitch_deg):
        """主动跟踪态绝对目标计算（统一出口，所有起步/重同步/恢复路径必经）：
        1) 刚从预同步切入 / 停发超 resync_gap_s：要求新鲜编码器（None 则返回 None），
           以编码器当前角为基准计算候选目标（cand = fb + dy），但不重置 _slew_ref，
           而是与上一拍实发值一起过 _limit_to_ref —— 从预同步切回跟踪同样零瞬跳；
        2) 累计增量（pitch 编码器坐标越小越抬头：tp = p - dp）并夹内部软限幅；
        3) 出口统一经 _limit_to_ref 硬限速（yaw 0.5 rad/s、pitch 1.0 rad/s）。
        commit() 只在发送成功后推进 self.y/self.p 与 _slew_ref，保证记账=实发。"""
        if self.presync or self.need_resync(now_wall):
            if fb_yaw_deg is None or fb_pitch_deg is None:
                return None
            base_y = wrap180(float(fb_yaw_deg))
            base_p = float(fb_pitch_deg)
            # 候选从编码器当前角起步，但实发受 _limit_to_ref 约束于上一拍实发值附近
            cand_y = wrap180(base_y + float(dy))
            cand_p = base_p - float(dp)
            self.y = base_y
            self.p = base_p
            self.presync = False
            self.resyncs += 1
            self.recover_until = float(now_wall) + self.ASSERT_WIN_S
            ty_c = max(self.yaw_lim[0], min(self.yaw_lim[1], cand_y))
            tp_c = max(self.pitch_lim[0], min(self.pitch_lim[1], cand_p))
        else:
            ty_c = max(self.yaw_lim[0], min(self.yaw_lim[1], wrap180(self.y + float(dy))))
            tp_c = max(self.pitch_lim[0], min(self.pitch_lim[1], self.p - float(dp)))
        return self._limit_to_ref(ty_c, tp_c, now_wall, clamp_lim=True)

    def step_to_abs_governed(self, ty_des, dp, now_wall, fb_yaw_deg=None, fb_pitch_deg=None,
                             gov_kp=30.0, ff_rate_dps=0.0):
        """速度前馈 + 软着陆整形 + 原 step_to_abs（含 0.5 rad/s 出口硬限速、预同步/重同步、软限幅）。

        设计要点（2026-12-26 用户标准：高响应、无过冲、精度 <0.005 rad）：
        - 纯比例软着陆 `kp*err` 对匀速目标有 v/kp 稳态滞后；引入平滑前馈速度 ff_rate_dps 后，
          匀速运动误差近似 0，阶跃突变（ff 之外的部分）由 kp*err 平滑收敛。
        - 严格零过冲投影：候选位置恒被投影到 `[上次实发值 ry, 目标 ty_des]` 线段内（取 wrap 差），
          且单拍步进预算 ≤ `slew_yaw_rad_s × dt`（与 `_limit_to_ref` 同一上界），因此 `tx` 相对
          恒定目标 `ty_des` **永不越过目标（数学零过冲）**，任意 10ms 窗口位移 ≤ `0.5 rad/s × 10ms = 0.005 rad`。
        - 前馈速度在丢检/hold 时由调用方平滑衰减或清零，避免盲飞。
        """
        if gov_kp is None or float(gov_kp) <= 0.0:
            return self.step_to_abs(ty_des, dp, now_wall, fb_yaw_deg, fb_pitch_deg)
        ty_des_f = float(ty_des)
        if self._slew_ref is None or self.presync or self.need_resync(float(now_wall)):
            return self.step_to_abs(ty_des, dp, now_wall, fb_yaw_deg, fb_pitch_deg)
        ry, _rp, rt = self._slew_ref
        dt = float(now_wall) - float(rt)
        if dt <= 0.0:
            return self.step_to_abs(ty_des, dp, now_wall, fb_yaw_deg, fb_pitch_deg)
        dt_eff = min(dt, self.SLEW_DT_CAP_S)
        budget_deg = math.degrees(self.slew_yaw_rad_s) * dt_eff
        err_deg = wrap180(ty_des_f - float(ry))
        if abs(err_deg) <= budget_deg:
            ty_g = wrap180(float(ry) + err_deg)
        else:
            raw_step = float(ff_rate_dps) * dt_eff + abs(float(gov_kp)) * err_deg * dt_eff
            # 硬限速预算与线段投影：既不超单拍预算，也绝不越过 ty_des（且保持在 ry->ty_des 方向上）
            step_clamped = max(-budget_deg, min(budget_deg, raw_step))
            # 保持向目标方向单调推进（若前馈反向，限制其不超过向目标步长，确保输出线段内严格单调收敛）
            if err_deg > 0.0:
                step_out = max(0.0, min(err_deg, step_clamped))
            else:
                step_out = min(0.0, max(err_deg, step_clamped))
            ty_g = wrap180(float(ry) + step_out)
        return self.step_to_abs(ty_g, dp, now_wall, fb_yaw_deg, fb_pitch_deg)

    def step_to_abs(self, ty_des, dp, now_wall, fb_yaw_deg=None, fb_pitch_deg=None):
        """yaw 预测绝对目标直控 + pitch 原增量策略（电控实测 pitch 100%<0.01rad，保持不变）。
        - yaw：候选直接取期望绝对目标角 ty_des（编码器同坐标系、含 lead 预测），夹软限幅后
          与上一拍实发值一起过 _limit_to_ref（0.5 rad/s 硬限速），不再依赖像素误差 P 攒增量，
          因此目标低速/匀速移动时也能立即按目标速度平滑跟随，而不是误差拉大才追。
        - pitch：仍按 tp_c = p_base - dp 累计增量（dp 来自原像素 P+D 经 pacer 分摊），
          限速基准 _slew_ref 不因重同步/预同步切换而重置，首帧同样无瞬跳。
        """
        if self._slew_ref is None and (fb_yaw_deg is None or fb_pitch_deg is None):
            return None
        if self.presync or self.need_resync(now_wall):
            if fb_yaw_deg is None or fb_pitch_deg is None:
                return None
            self.y = wrap180(float(fb_yaw_deg))
            self.p = float(fb_pitch_deg)
            self.presync = False
            self.resyncs += 1
            self.recover_until = float(now_wall) + self.ASSERT_WIN_S
        ty_c = max(self.yaw_lim[0], min(self.yaw_lim[1], wrap180(float(ty_des))))
        tp_c = max(self.pitch_lim[0], min(self.pitch_lim[1], self.p - float(dp)))
        return self._limit_to_ref(ty_c, tp_c, now_wall, clamp_lim=True)

    def apply_assert(self, out_y, out_p, now_wall, fb_pitch_deg):
        """发送前安全断言（恢复保护窗口内）：|待发送 pitch_abs - 编码器 pitch| > 0.03 rad →
        强制改发 0x81 当前编码器 pitch，返回 (out_y, out_p_final, forced)。"""
        if (float(now_wall) <= self.recover_until and fb_pitch_deg is not None
                and abs(math.radians(out_p - float(fb_pitch_deg))) > self.ASSERT_DIFF_RAD):
            self.guard_forced += 1
            return float(out_y), float(fb_pitch_deg), True
        return float(out_y), float(out_p), False
