from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional
from .types import Pose
from .ballistics import Ballistics


@dataclass
class Track:
    valid: bool = False
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_rate: float = 0.0
    pitch_rate: float = 0.0
    distance_m: float = 0.0
    dist_rate: float = 0.0
    stamp: float = 0.0
    yaw_var: float = 0.0
    pitch_var: float = 0.0
    dist_var: float = 0.0
    model: str = "cv"           # 运动模型标识（cv；预留 ctrv）
    target_id: int = -1


class _Axis:
    def __init__(self):
        self.ok = False
        self.x = self.v = 0.0
        self.p00 = self.p01 = self.p11 = 0.0
        self.t = 0.0
        self.rejects = 0

    def init(self, z, t, r):
        self.ok, self.x, self.v, self.t = True, z, 0.0, t
        self.p00, self.p01, self.p11 = r * r, 0.0, 100.0

    def update(self, z, t, q, r, gate_chi2=9.21):
        """2 状态 CV 卡尔曼；带马氏距离门限（χ², 2 自由度 9.21）。

        返回 (accepted, nis)；被拒时不改状态（让协方差继续增长）。
        """
        if not self.ok:
            self.init(z, t, r)
            return True, 0.0
        dt = max(1e-3, t - self.t)
        # 连续白噪声加速度模型 Q：[[dt³/3, dt²/2], [dt²/2, dt]]·q（旧实现把 q*dt 同时加在
        # p00/p11 上，导致速度估计在高 q 下发散；修正后匀速目标角速度无偏收敛）
        p00 = self.p00 + 2 * dt * self.p01 + dt * dt * self.p11 + q * dt ** 3 / 3.0
        p01 = self.p01 + dt * self.p11 + q * dt * dt / 2.0
        p11 = self.p11 + q * dt
        s = p00 + r * r
        x_pred = self.x + self.v * dt
        y = z - x_pred
        nis = y * y / max(s, 1e-12)
        if gate_chi2 > 0 and nis > gate_chi2:
            self.rejects += 1
            return False, nis
        self.t = t
        k0, k1 = p00 / s, p01 / s
        self.x = x_pred + k0 * y
        self.v += k1 * y
        self.p00 = (1 - k0) * p00
        self.p01 = (1 - k0) * p01
        self.p11 = p11 - k1 * p01
        return True, nis


class Tracker:
    """三轴独立 CV 卡尔曼 + 按距离分档量测协方差 + 马氏门限。

    r_tiers: [(max_dist_m, r_deg), ...]，按距离选 r；超出最后一档用最后一档。
    lowq 量测（PnP 1–2 px）r×2（方差 ×4），bbox 回退 r×2。
    """

    def __init__(self, q=8.0, r=0.5, max_predict=0.5, gate_chi2=9.21, lowq_r_scale=2.0,
                 r_tiers=None):
        self.q, self.r, self.max_predict = q, r, max_predict
        self.gate_chi2 = gate_chi2
        self.lowq_r_scale = lowq_r_scale
        self.r_tiers = r_tiers or [(3.0, 0.15), (6.0, 0.3), (1e9, 0.6)]
        self.a, self.b, self.c = _Axis(), _Axis(), _Axis()
        self.last_t = -1.0
        self.updates = 0
        self.rejects = 0
        self.last_quality = "none"
        self.last_r = r
        self.target_id = -1

    def _r_for(self, pose: Pose):
        r = self.r
        for dmax, rv in self.r_tiers:
            if pose.distance_m <= dmax:
                r = rv
                break
        if pose.quality == "pnp_lowq":
            r *= self.lowq_r_scale
        elif pose.quality == "bbox_fallback":
            r *= self.lowq_r_scale
        return r

    def update(self, pose: Pose):
        if not pose.valid:
            return False
        r = self._r_for(pose)
        self.last_r = r
        self.last_quality = pose.quality
        ok_a, _ = self.a.update(pose.yaw_deg, pose.stamp, self.q, r, self.gate_chi2)
        ok_b, _ = self.b.update(pose.pitch_deg, pose.stamp, self.q, r, self.gate_chi2)
        ok_c, _ = self.c.update(pose.distance_m, pose.stamp, self.q * 0.1, max(r, 0.5),
                                self.gate_chi2)
        if not ok_a:
            # 主方位轴被马氏门限拒绝 → 整帧作废（避免只有 pitch/distance 更新造成偏航滞后）
            self.rejects += 1
            return False
        self.updates += 1
        self.last_t = pose.stamp
        self.target_id = pose.target_id
        return True

    def predict(self, now):
        out = Track()
        if not self.a.ok:
            return out
        dt = max(0.0, min(now - self.last_t, self.max_predict))
        out.yaw_deg = self.a.x + self.a.v * dt
        out.pitch_deg = self.b.x + self.b.v * dt
        out.distance_m = max(0.5, self.c.x + self.c.v * dt)
        out.yaw_rate, out.pitch_rate = self.a.v, self.b.v
        out.dist_rate = self.c.v
        out.yaw_var = self.a.p00 + 2 * dt * self.a.p01 + dt * dt * self.a.p11
        out.pitch_var = self.b.p00 + 2 * dt * self.b.p01 + dt * dt * self.b.p11
        out.dist_var = self.c.p00
        out.valid, out.stamp = True, now
        out.target_id = self.target_id
        return out


@dataclass
class EntityTrack:
    """板→车实体层：一个实体可含多块装甲，队色按票数累计。"""
    target_id: int
    yaw_deg: float
    pitch_deg: float
    distance_m: float
    stamp: float
    hits: int = 1
    misses: int = 0
    color_votes: dict = field(default_factory=dict)
    num_votes: dict = field(default_factory=dict)
    confirmed: bool = False

    @property
    def color(self):
        if not self.color_votes:
            return "unknown"
        c, n = max(self.color_votes.items(), key=lambda kv: kv[1])
        return c if c not in ("unknown", "") else "unknown"

    @property
    def color_conf(self):
        tot = sum(v for k, v in self.color_votes.items() if k != "unknown")
        if tot <= 0:
            return 0.0
        c = self.color
        return self.color_votes.get(c, 0) / tot if c != "unknown" else 0.0

    @property
    def num(self):
        if not self.num_votes:
            return "unknown"
        return max(self.num_votes.items(), key=lambda kv: kv[1])[0]


class EntityTracker:
    """多目标实体关联（教科书 7.10 轻量版）：最近邻 + 角度/距离门 + 3 帧确认。

    - 关联门：|Δyaw| ≤ gate_deg 且 |Δd| ≤ max(dist_gate_m, 0.25 d)
    - 未匹配量测连续 confirm_frames 帧才确认（防幽灵航迹）
    - 队色按检测 cls 映射投票；敌我不确定时由调用方强制 shoot_flag=false
    """

    def __init__(self, gate_deg=4.0, dist_gate_m=0.8, confirm_frames=3, max_age_s=0.6,
                 merge_deg=1.0, merge_dist_m=0.6):
        self.gate_deg = gate_deg
        self.dist_gate_m = dist_gate_m
        self.confirm_frames = confirm_frames
        self.max_age_s = max_age_s
        self.merge_deg = merge_deg
        self.merge_dist_m = merge_dist_m
        self.tracks: list[EntityTrack] = []
        self._next_id = 1
        self.id_switches = 0
        self.ghosts_rejected = 0
        self.assoc_total = 0

    def _new(self, pose):
        t = EntityTrack(self._next_id, pose.yaw_deg, pose.pitch_deg, pose.distance_m,
                        pose.stamp)
        self._next_id += 1
        self.tracks.append(t)
        return t

    def update(self, poses, now):
        """poses: 有效 Pose 列表；返回当前已确认实体（按距离近优先）。"""
        valid = [p for p in poses if p.valid]
        self.assoc_total += len(valid)
        used = set()
        for p in valid:
            best, best_cost = None, 1e9
            for t in self.tracks:
                if id(t) in used:
                    continue
                if now - t.stamp > self.max_age_s:
                    continue
                dy = abs(p.yaw_deg - t.yaw_deg)
                dd = abs(p.distance_m - t.distance_m)
                if dy <= self.gate_deg and dd <= max(self.dist_gate_m, 0.25 * t.distance_m):
                    cost = dy + dd * 2.0
                    if cost < best_cost:
                        best, best_cost = t, cost
            if best is None:
                # 同帧同车的第二块装甲：落在已匹配实体的 merge 门内 → 归入同一 target_id
                for t in self.tracks:
                    if id(t) not in used:
                        continue
                    if (abs(p.yaw_deg - t.yaw_deg) <= self.merge_deg
                            and abs(p.distance_m - t.distance_m) <= self.merge_dist_m):
                        p.target_id = t.target_id
                        if p.color and p.color != "unknown":
                            t.color_votes[p.color] = t.color_votes.get(p.color, 0) + 1
                        if p.num and p.num != "unknown":
                            t.num_votes[p.num] = t.num_votes.get(p.num, 0) + 1
                        best = t
                        break
                if best is not None:
                    continue
                t = self._new(p)
                t.hits = 1
                t.confirmed = self.confirm_frames <= 1
            else:
                best.yaw_deg, best.pitch_deg = p.yaw_deg, p.pitch_deg
                best.distance_m = p.distance_m
                best.stamp = now
                best.hits += 1
                best.misses = 0
                if best.hits >= self.confirm_frames:
                    best.confirmed = True
                t = best
            used.add(id(t))
            p.target_id = t.target_id
            if p.color and p.color != "unknown":
                t.color_votes[p.color] = t.color_votes.get(p.color, 0) + 1
            if p.num and p.num != "unknown":
                t.num_votes[p.num] = t.num_votes.get(p.num, 0) + 1
        # 老化清理
        alive = []
        for t in self.tracks:
            if now - t.stamp > self.max_age_s:
                if not t.confirmed:
                    self.ghosts_rejected += 1
                continue
            alive.append(t)
        self.tracks = alive
        # 同一实体被多块板更新后只保留一条：按 target_id 去重
        seen, uniq = set(), []
        for t in self.tracks:
            if t.target_id in seen:
                continue
            seen.add(t.target_id)
            uniq.append(t)
        self.tracks = uniq
        confirmed = [t for t in self.tracks if t.confirmed]
        confirmed.sort(key=lambda t: t.distance_m)
        return confirmed


@dataclass
class Aim:
    valid: bool = False
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    distance_m: float = 0.0
    flight_s: float = 0.0
    lead_yaw: float = 0.0
    ballistic_pitch: float = 0.0
    # 用于“瞄准点外推”的提前时间（决定 yaw/pitch/distance 往前推多久）：
    #   lead_mode="full"（默认/历史行为）= pre_fire + launch_delay + flight_s
    #   lead_mode="tof"（物理自洽）= flight_s（开火延迟期间云台仍在跟踪，出膛方向由发射时刻指向决定）
    t_lead_s: float = 0.0
    lead_distance_m: float = 0.0
    motion_model: str = "cv"
    iterations: int = 0
    converged: bool = False
    yaw_sigma_deg: float = 0.0
    # 时间账本（与 lead 口径无关，供命中窗口门控/日志用）：
    t_tof_s: float = 0.0        # 出膛后飞行时间（弹道表 flight_s）
    t_impact_s: float = 0.0     # 当前时刻 → 弹丸命中：pre_fire + launch_delay + flight_s
    lead_mode: str = "full"     # 本解算实际使用的提前量口径


class Predictor:
    """提前量解算：不动点迭代（≤5 次，0.5 ms 收敛），提前点距离参与 pitch 重算。

    提前量口径由 ``lead_mode`` 决定（config: ``predictor.lead_mode``）：
      * ``full``（默认，保持历史行为）：T_lead = pre_fire + launch_delay + flight_s。
        把“开火→出膛”的延迟也算进瞄准点。对运动目标会系统性过提前：
        开火延迟期间云台仍在连续跟踪、持续下发新指令，出膛方向由发射时刻的真实指向决定，
        因此这 0.287 s 不该再由提前量重复补偿（仿真实证见 docs/analysis/league/
        SIM_RESULTS.md §5.1：1 m/s@3 m 命中率 full 6.7% vs tof 61.7%）。
      * ``tof``（物理自洽）：T_lead = flight_s（只含飞行时间）；
        开火延迟交给“impact 时刻预测/开火时机”处理（见 pipeline 的 hit_window 门控）。

    ``Aim.t_tof_s`` / ``Aim.t_impact_s`` 始终按完整时间账本给出：
      t_impact_s = pre_fire_s + launch_delay_s + t_tof_s，与 lead 口径无关。
    """

    def __init__(self, ball: Ballistics, max_yaw=90.0, min_pitch=-30.0, max_pitch=45.0,
                 max_iters=5, converge_s=5e-4, lead_mode="full"):
        self.ball = ball
        self.lim = (max_yaw, min_pitch, max_pitch)
        self.max_iters = int(max_iters)
        self.converge_s = float(converge_s)
        mode = str(lead_mode or "full").strip().lower()
        if mode not in ("full", "tof"):
            raise ValueError(f"predictor.lead_mode must be 'full' or 'tof', got {lead_mode!r}")
        self.lead_mode = mode
        # 开火 → 出膛的固定延迟（拨弹/通信/发射机构）；full 口径把它算进提前量，tof 口径不算。
        self.delay_s = float(ball.pre_fire_s) + float(ball.delay)
        self.last_iterations = 0
        self.last_converged = False

    def solve(self, tr: Track, iterations=None):
        out = Aim()
        if not tr.valid:
            return out
        max_iters = int(iterations) if iterations is not None else self.max_iters
        d0 = max(0.5, min(30.0, tr.distance_m))
        d_lead = d0
        yaw, pitch = tr.yaw_deg, tr.pitch_deg
        t_lead = 0.0
        prev_t = -1.0
        traj = self.ball.solve(d_lead)
        converged = False
        it = 0
        lead_delay = self.delay_s if self.lead_mode == "full" else 0.0
        for it in range(1, max_iters + 1):
            traj = self.ball.solve(d_lead)
            t_lead = lead_delay + traj.flight_s
            d_lead = max(0.5, min(30.0, tr.distance_m + tr.dist_rate * t_lead))
            yaw = tr.yaw_deg + tr.yaw_rate * t_lead
            pitch = tr.pitch_deg + tr.pitch_rate * t_lead + traj.pitch_deg
            if prev_t >= 0.0 and abs(t_lead - prev_t) < self.converge_s:
                converged = True
                break
            prev_t = t_lead
        traj = self.ball.solve(d_lead)
        pitch = tr.pitch_deg + tr.pitch_rate * t_lead + traj.pitch_deg
        my, mnp, mxp = self.lim
        out.yaw_deg = max(-my, min(my, yaw))
        out.pitch_deg = max(mnp, min(mxp, pitch))
        out.distance_m = d_lead
        out.flight_s = traj.flight_s
        out.lead_yaw = tr.yaw_rate * t_lead
        out.ballistic_pitch = traj.pitch_deg
        out.t_lead_s = t_lead
        out.lead_distance_m = d_lead
        out.motion_model = tr.model
        out.iterations = it
        out.converged = converged
        out.yaw_sigma_deg = math.sqrt(max(0.0, tr.yaw_var))
        out.t_tof_s = float(traj.flight_s)
        out.t_impact_s = self.delay_s + float(traj.flight_s)
        out.lead_mode = self.lead_mode
        out.valid = True
        self.last_iterations = it
        self.last_converged = converged
        return out
