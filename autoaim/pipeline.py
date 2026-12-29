from __future__ import annotations
import json
import math
import os
import time
from dataclasses import asdict, dataclass

from .camera import CameraThread, DahengCamera, OpenCVCamera, SyntheticCamera, VideoCamera
from .detector import build_detector
from .pnp import PnPSolver
from .predictor import Predictor, Tracker, EntityTracker
from .ballistics import Ballistics
from .ballistics_sim import record_from_pipeline
from .planner import Planner
from .safety import FireGate, PowerInterlock
from .serial_link import SerialLink
from .trajectory import TrajectoryAnalyzer, synthetic_shot
from .types import AimCommand, TraceRow


def _pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return float(s[k])


def observe_window_s(tcfg, ball, distance):
    """射击后观测窗（自适应）：max(observe_s, launch_delay + flight_s + observe_margin_s)。

    15 m 实弹事实：飞行 1.0225 s + 出膛延迟 0.165 s，旧固定 0.45 s 在弹丸到达前就结束，
    远距弹着看不到 → 在线偏差/v0 修正与命中统计失效。observe_s 仅作近距下限。
    """
    base = float(tcfg.get("observe_s", 0.45))
    margin = float(tcfg.get("observe_margin_s", 0.15))
    try:
        flight = float(ball.delay) + ball.solve(max(0.2, float(distance))).flight_s
    except Exception:
        flight = 0.0
    return max(base, flight + margin)


def _make_camera(cfg, intr):
    c = cfg.get("camera", {})
    drv = c.get("driver", "synthetic")
    if drv == "synthetic":
        return SyntheticCamera(intr, c.get("width", 1280), c.get("height", 1024))
    if drv == "video":
        return VideoCamera(c["source"], c.get("loop", True))
    if drv == "opencv":
        return OpenCVCamera(c.get("index", 0), c.get("width", 1280), c.get("height", 1024))
    if drv == "daheng":
        return DahengCamera(c)
    raise ValueError(f"unknown camera driver {drv}")


def aligned_check(state_yaw, state_pitch, aim_yaw, aim_pitch, tol_yaw, tol_pitch):
    """到位判据：固件 at_target 0.1° 是“两轴各自 ≤0.1°”，不是 max 后共用一个阈值。"""
    dy = abs(state_yaw - aim_yaw)
    dp = abs(state_pitch - aim_pitch)
    return (dy <= tol_yaw and dp <= tol_pitch), max(dy, dp)


def pnp_gimbal_state(link, frame_stamp, proc_state, mode="proc", max_age_s=0.25):
    """按 ``pnp.gimbal_time`` 选择注入 PnP 的云台角（F2：PnP 云台角时刻）。

    背景（SIM_RESULTS §5.3）：``pipeline`` 原用循环顶 ``link.state()``（处理时刻角）注入
    ``pnp.solve``；帧龄 100–140 ms 内云台的运动会被混进目标角（目标角误差 ≈ ω·帧龄）。
    正确做法是用**曝光时刻**云台角 ``link.state_at(frame.stamp)``（``live_follow.py`` 同款）：
        PnP 的输入是“曝光那一刻的图像 + 那一刻的云台角”，二者同基准。

    mode:
      * ``proc``（默认，历史行为）：直接用处理时刻 ``state()``；
      * ``exp``：用 ``link.state_at(frame_stamp)``。无历史/状态无效/最近样本离帧时刻超过
        ``max_age_s`` 时回退 ``proc_state``（返回 source=``proc_fallback``），由调用方记一次事件。

    Returns:
        (state, source, reason)：source ∈ {"proc", "exp", "proc_fallback"}；
        reason 为空串，或回退原因（no_history/invalid_state/no_stamp/stale:xxms/error:Exc）。
    """
    if str(mode or "proc").strip().lower() != "exp":
        return proc_state, "proc", ""
    hist = getattr(link, "_history", None)
    if not hist:
        return proc_state, "proc_fallback", "no_history"
    try:
        gst = link.state_at(frame_stamp)
    except Exception as e:  # 串口/线程异常不应让控制环停摆，回退处理时刻角并上报
        return proc_state, "proc_fallback", f"error:{type(e).__name__}"
    if gst is None or not getattr(gst, "valid", False):
        return proc_state, "proc_fallback", "invalid_state"
    sample_t = float(getattr(gst, "t_recv", 0.0) or getattr(gst, "stamp", 0.0) or 0.0)
    if sample_t <= 0.0:
        return proc_state, "proc_fallback", "no_stamp"
    age = abs(sample_t - float(frame_stamp))
    if max_age_s > 0.0 and age > float(max_age_s):
        return proc_state, "proc_fallback", f"stale:{age * 1000.0:.0f}ms"
    return gst, "exp", ""


@dataclass
class HitWindow:
    """命中窗口判定结果（gate_mode=hit_window）。"""
    valid: bool
    inside: bool
    miss_w_mm: float
    miss_h_mm: float
    err_deg: float
    dist_m: float
    half_w_mm: float
    half_h_mm: float


def predict_hit_window(tr, aim, state, ball, armor_half_w_mm, armor_half_h_mm,
                       bullet_radius_mm, scale=1.0, corr=(0.0, 0.0)):
    """预测“现在开火”的 impact 时刻脱靶量（mm），与半板+弹丸半径比较（F3）。

    判据推导（为什么开火延迟段可以从提前量里消掉、又该在哪里出现）：
      1. 出膛方向 = 出膛时刻云台的真实指向（不是开火时刻指令）；
      2. 开火 → 出膛有固定延迟 D = pre_fire + launch_delay，这段时间云台仍在连续跟踪、
         目标与云台以相同角速度前移，D 项在“出膛指向 vs impact 目标方向”里相消；
      3. 因此“命中所需枪口指向”= 目标在 **tof 之后** 的方向（当前 track 按 ToF 外推），
         再加上该距离的弹道抬角；当前编码器指向与之的角差 × impact 距离 = 预测脱靶量：
             ref_yaw   = tr.yaw   + tr.yaw_rate   · t_tof
             ref_pitch = tr.pitch + tr.pitch_rate · t_tof + ballistic_pitch(d_impact)
             miss_w_mm = d_impact_mm · tan(state.yaw   − (ref_yaw   + corr_yaw))
             miss_h_mm = d_impact_mm · tan(state.pitch − (ref_pitch + corr_pitch))
      4. impact 时刻 = now + aim.t_impact_s（= D + t_tof，来自 Predictor 的时间账本），
         d_impact 用 ``tr`` 的 distance/dist_rate 外推到该时刻。

    ``corr`` = Planner.correction 的 (yaw, pitch) 增量：它是**故意加的**系统偏差补偿
    （枪口-相机外参/弹道质心偏移，如 bias_init_pitch=0.154°），补偿后弹着才回到板心，
    因此判据要比较 state 与 ref+corr（等价 tof 口径下 state vs Predictor 解），不能把
    已知补偿量当脱靶。``corr`` 之外的过提前（lead_mode=full）仍会被本判据识别为脱靶。

    与固件 at_target 0.1° 的区别：25 Hz 阶梯指令下 |编码器−指令| 天然有 rate×(0~40 ms)
    锯齿（1 m/s@3 m ≈ 0.76°），固定 0.1° 会把**正常跟踪滞后**当脱靶（运动目标恒 N）；
    命中窗口按“这点滞后折算到板上是否还在半板+弹丸半径内”判断（1 m/s@3 m ≈ 40 mm < 88 mm）。

    ``scale`` 是安全裕度系数（1.0 = 半板+弹丸半径原值；<1 更保守），config: fire.hit_window_scale。
    """
    half_w = float(scale) * (float(armor_half_w_mm) + float(bullet_radius_mm))
    half_h = float(scale) * (float(armor_half_h_mm) + float(bullet_radius_mm))
    if tr is None or not getattr(tr, "valid", False) or aim is None \
            or not getattr(aim, "valid", False) or state is None:
        return HitWindow(False, False, 0.0, 0.0, 1e9, 0.0, half_w, half_h)
    tof = float(getattr(aim, "t_tof_s", 0.0) or getattr(aim, "flight_s", 0.0) or 0.0)
    t_impact = float(getattr(aim, "t_impact_s", 0.0)
                     or (tof + float(ball.pre_fire_s) + float(ball.delay)))
    d_imp = max(0.5, min(30.0, float(tr.distance_m) + float(tr.dist_rate) * t_impact))
    try:
        ball_pitch = float(ball.solve(d_imp).pitch_deg)
    except Exception:
        ball_pitch = float(getattr(aim, "ballistic_pitch", 0.0))
    corr_yaw = float(corr[0]) if corr else 0.0
    corr_pitch = float(corr[1]) if corr else 0.0
    ref_yaw = float(tr.yaw_deg) + float(tr.yaw_rate) * tof + corr_yaw
    ref_pitch = float(tr.pitch_deg) + float(tr.pitch_rate) * tof + ball_pitch + corr_pitch
    dy = float(state.yaw_deg) - ref_yaw
    dp = float(state.pitch_deg) - ref_pitch
    d_mm = 1000.0 * d_imp
    miss_w = d_mm * math.tan(math.radians(dy))
    miss_h = d_mm * math.tan(math.radians(dp))
    inside = abs(miss_w) <= half_w + 1e-9 and abs(miss_h) <= half_h + 1e-9
    return HitWindow(True, inside, miss_w, miss_h, max(abs(dy), abs(dp)), d_imp,
                     half_w, half_h)


class Pipeline:
    def __init__(self, cfg, fire=False, armed=False, inject_miss=None,
                 log_path="build/autoaim_trace.jsonl", mode=None):
        self.cfg = cfg
        self.mode = mode or cfg.get("control", {}).get("mode", "auto")
        self.fire_enabled = bool(fire or cfg.get("fire", {}).get("enabled", False))
        self.armed_until = time.time() + 30.0 if armed else 0.0
        self.inject_miss = inject_miss
        self.intr = cfg["intrinsics"]
        bcfg = cfg["ballistics"]
        self.bcfg = bcfg
        self.ball = Ballistics(bcfg["v0"], bcfg["k_drag"], bcfg["g"],
                               bcfg["launch_delay_s"],
                               pre_fire_s=bcfg.get("pre_fire_s", 0.0))
        self.cam = _make_camera(cfg, self.intr)
        self.thread = CameraThread(self.cam)
        mp = cfg["detector"].get("model_path")
        if cfg["detector"].get("backend") == "onnx":
            # 权重路径兼容：本机开发路径 / 包内 weights/ / 部署包重写后的相对路径
            cands = [mp,
                     "weights/rm4pt_best.onnx",
                     os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "weights", "rm4pt_best.onnx"),
                     "../../models/rm4pt/rm4pt_best.onnx"]
            mp = next((c for c in cands if c and os.path.exists(c)), None)
            if mp is None:
                raise RuntimeError(f"detector.model_path not found: {cands}（权重不随源码包分发）")
            cfg["detector"]["model_path"] = mp
        self.detector = build_detector(cfg["detector"])
        pcfg = cfg.get("pnp", {})
        self.pnp = PnPSolver(self.intr, cfg["extrinsics"], cfg["armor"]["width"],
                             cfg["armor"]["height"],
                             cfg["extrinsics"].get("boresight_yaw_deg", 0.0),
                             cfg["extrinsics"].get("boresight_pitch_deg", 0.0),
                             rms_soft_px=pcfg.get("rms_soft_px", 1.0),
                             rms_reject_px=pcfg.get("rms_reject_px", 2.0),
                             allow_bbox_fallback=pcfg.get("allow_bbox_fallback", True),
                             min_quad_area=pcfg.get("min_quad_area", 30.0),
                             yaw_sign=pcfg.get("yaw_sign", 1.0))
        # F2：PnP 云台角时刻。proc=处理时刻（历史默认，保持旧行为）；exp=曝光时刻（state_at）。
        self.pnp_gimbal_time = str(pcfg.get("gimbal_time", "proc") or "proc").strip().lower()
        if self.pnp_gimbal_time not in ("proc", "exp"):
            raise ValueError(f"pnp.gimbal_time must be 'proc' or 'exp', "
                             f"got {pcfg.get('gimbal_time')!r}")
        self.pnp_gimbal_max_age_s = float(pcfg.get("gimbal_max_age_s", 0.25))
        tcfg = cfg.get("tracker", {})
        tiers = tcfg.get("r_tiers")
        self.tracker = Tracker(q=tcfg.get("q", 8.0), r=tcfg.get("r", 0.5),
                               max_predict=tcfg.get("max_predict", 0.5),
                               gate_chi2=tcfg.get("gate_chi2", 9.21),
                               lowq_r_scale=tcfg.get("lowq_r_scale", 2.0),
                               r_tiers=[tuple(x) for x in tiers] if tiers else None)
        prcfg = cfg.get("predictor", {})
        self.predictor = Predictor(self.ball, cfg["fire"]["max_yaw_deg"],
                                   cfg["fire"]["min_pitch_deg"],
                                   cfg["fire"]["max_pitch_deg"],
                                   max_iters=prcfg.get("max_iters", 5),
                                   converge_s=prcfg.get("converge_s", 5e-4),
                                   lead_mode=prcfg.get("lead_mode", "full"))
        self.planner = Planner(cfg["planner"], self.ball)
        self.gate = FireGate(cfg["fire"])
        # F3：fire 对准判据。firmware=历史 at_target（默认）；hit_window=预测 impact 脱靶量。
        self.fire_gate_mode = self.gate.gate_mode
        fcfg = cfg.get("fire", {})
        self.hit_window_scale = float(fcfg.get("hit_window_scale", 1.0))
        ach = cfg.get("armor", {})
        self.armor_half_w_mm = float(ach.get("width", 0.133797)) * 500.0
        self.armor_half_h_mm = float(ach.get("height", 0.052081)) * 500.0
        self.bullet_radius_mm = float(fcfg.get(
            "bullet_radius_mm", getattr(self.ball, "diameter", 0.0425) * 500.0))
        self.power = PowerInterlock(cfg["power"])
        self.link = SerialLink(cfg["serial"])
        self.analyzer = TrajectoryAnalyzer(self.intr, self.intr, cfg.get("trajectory", {}))
        ecfg = cfg.get("entity", {})
        self.entity_on = bool(ecfg.get("enable", True))
        self.entity = EntityTracker(gate_deg=ecfg.get("gate_deg", 4.0),
                                    dist_gate_m=ecfg.get("dist_gate_m", 0.8),
                                    confirm_frames=ecfg.get("confirm_frames", 3),
                                    max_age_s=ecfg.get("max_age_s", 0.6))
        self.require_color_confirm = bool(ecfg.get("require_color_confirm", False))
        self.enemy_color = str(ecfg.get("enemy_color", "red"))
        lcfg = cfg.get("logging", {})
        self.log_path = log_path
        base = log_path[:-6] if log_path.endswith(".jsonl") else log_path
        self.events_path = lcfg.get("events") or (base + ".events.jsonl")
        self.ledger_path = lcfg.get("ballistics_ledger", "build/ballistics_ledger.jsonl")
        self.health_every_s = float(lcfg.get("health_every_s", 5.0))
        self.trace_every = int(lcfg.get("trace_every", 5))
        self.trace = []
        self.stats = {"ticks": 0, "det": 0, "det_frames": 0, "shots": 0, "launches": 0,
                      "max_heat": 0.0, "aligned": 0, "traj_fits": 0, "miss_updates": 0,
                      "pnp_reject": 0, "pnp_lowq": 0, "bbox_fallback": 0, "quad_reject": 0,
                      "kf_reject": 0, "id_switches": 0, "ghosts": 0, "health_snapshots": 0,
                      "stale_ticks": 0, "trace_rows": 0, "settle": 0, "settle_max": 0,
                      "pnp_gimbal_exp": 0, "pnp_gimbal_fallback": 0,
                      "hit_window_checks": 0, "hit_window_pass": 0,
                      "latency_p50_ms": 0.0, "latency_p95_ms": 0.0,
                      "infer_p50_ms": 0.0, "infer_p95_ms": 0.0,
                      "frame_age_p95_ms": 0.0, "clock_rms_ms": 0.0,
                      "dropped_frames": 0}
        self.world = cfg.get("world", {"yaw_deg": 0.0, "distance_m": 4.0, "yaw_rate_dps": 0.0})
        self.start_t = None
        self.track_start = None
        self.settle = 0
        self.first_shot = True
        self.first_ready = True
        self.last_corr = (0.0, 0.0, self.ball.v0, 0.0)
        self.shot_capture = None
        self.logf = None
        self.evf = None
        self.pending_records = []
        self._latencies = []
        self._infers = []
        self._frame_ages = []
        self._last_health_t = None
        self._stale = False
        self._last_frame_t_recv = 0.0
        self._last_new_frame_stamp = -1.0
        self._primary_id = -1
        self._primary_entity = None
        self._shot_id = 0
        self._pending_launch = None
        self._events_count = 0
        self._det_frames = 0
        self._pnp_gimbal_fallback_logged = False

    # ---- logging ---------------------------------------------------------
    def _event(self, event, **kw):
        if not self.evf:
            return
        row = {"ts": time.time(), "t": (time.time() - self.start_t) if self.start_t else 0.0,
               "event": event}
        row.update(kw)
        self.evf.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self.evf.flush()
        self._events_count += 1

    def _trace(self, row: TraceRow):
        self.trace.append(row)
        self.stats["trace_rows"] += 1
        if self.logf:
            self.logf.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
            self.logf.flush()

    def _flush_pending(self):
        if not self.pending_records:
            return
        os.makedirs(os.path.dirname(self.ledger_path) or ".", exist_ok=True)
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            for rec in self.pending_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.pending_records = []

    # ---- main loop -------------------------------------------------------
    def run(self, seconds=10.0):
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        os.makedirs(os.path.dirname(self.events_path) or ".", exist_ok=True)
        self.logf = open(self.log_path, "w", encoding="utf-8")
        self.evf = open(self.events_path, "w", encoding="utf-8")
        self._event("startup", detector=getattr(self.detector, "version_info", {}),
                    ballistics={"v0": self.ball.v0, "k": self.ball.k, "g": self.ball.g,
                                "launch_delay_s": self.ball.delay,
                                "pre_fire_s": self.ball.pre_fire_s},
                    fire_enabled=self.fire_enabled, armed=self.armed_until > 0,
                    log_path=self.log_path, ledger=self.ledger_path,
                    predictor_lead_mode=self.predictor.lead_mode,
                    pnp_gimbal_time=self.pnp_gimbal_time,
                    fire_gate_mode=self.fire_gate_mode,
                    hit_window={"scale": self.hit_window_scale,
                                "bullet_radius_mm": self.bullet_radius_mm,
                                "half_w_mm": self.armor_half_w_mm + self.bullet_radius_mm,
                                "half_h_mm": self.armor_half_h_mm + self.bullet_radius_mm},
                    config_sections=sorted(self.cfg.keys()))
        self.thread.start()
        self.link.open()
        self.start_t = time.time()
        self._last_health_t = self.start_t
        last_det = 0.0
        last_frame_stamp = -1.0
        dets = []
        last_pose = None
        try:
            while time.time() - self.start_t < seconds:
                now = time.time()
                st = self.link.state()
                if isinstance(self.cam, SyntheticCamera):
                    t = now - self.start_t
                    yaw = self.world["yaw_deg"] + self.world.get("yaw_rate_dps", 0.0) * t
                    self.cam.set_world(yaw, self.world["distance_m"])
                    self.cam.set_gimbal(st.yaw_deg, st.pitch_deg)
                frame = self.thread.latest()
                if frame is not None and not getattr(self, "_res_checked", False):
                    h, w = frame.image.shape[:2]
                    iw, ih = self.intr.get("width", w), self.intr.get("height", h)
                    if (w, h) != (iw, ih):
                        raise RuntimeError(
                            f"camera resolution {w}x{h} != intrinsics {iw}x{ih}; 重新标定或改配置")
                    self._res_checked = True
                det_processed = False
                if frame is not None and frame.stamp != last_frame_stamp:
                    last_frame_stamp = frame.stamp
                    self._last_frame_t_recv = frame.t_recv or frame.stamp
                    if now - last_det >= 1.0 / 40.0:
                        last_det = now
                        det_processed = True
                        dets = self.detector.detect(frame)
                        # F2：PnP 云台角按配置取曝光时刻（exp）或处理时刻（proc，默认）。
                        # exp 无历史时回退 proc 且只记一次事件（避免刷屏），控制环不停摆。
                        gst, gsrc, greason = pnp_gimbal_state(
                            self.link, frame.stamp, st, self.pnp_gimbal_time,
                            self.pnp_gimbal_max_age_s)
                        if gsrc == "exp":
                            self.stats["pnp_gimbal_exp"] += 1
                        elif gsrc == "proc_fallback":
                            self.stats["pnp_gimbal_fallback"] += 1
                            if not self._pnp_gimbal_fallback_logged:
                                self._pnp_gimbal_fallback_logged = True
                                self._event("pnp_gimbal_fallback", reason=greason,
                                            mode=self.pnp_gimbal_time,
                                            frame_stamp=frame.stamp)
                        self.stats["det"] += len(dets)
                        self.stats["det_frames"] += 1
                        self._det_frames += 1
                        infer_ms = getattr(self.detector, "last_infer_ms", 0.0)
                        if infer_ms > 0:
                            self._infers.append(infer_ms)
                        poses = []
                        for d in dets:
                            pose = self.pnp.solve(d, gst.yaw_deg, gst.pitch_deg, frame.stamp,
                                                  time.time())
                            if pose.valid:
                                poses.append(pose)
                                if pose.quality == "pnp_lowq":
                                    self.stats["pnp_lowq"] += 1
                                elif pose.quality == "bbox_fallback":
                                    self.stats["bbox_fallback"] += 1
                            else:
                                if pose.quality == "rejected_quad":
                                    self.stats["quad_reject"] += 1
                                elif pose.quality == "rejected_rms":
                                    self.stats["pnp_reject"] += 1
                        if self.entity_on:
                            ents = self.entity.update(poses, now)
                            self._primary_entity = ents[0] if ents else None
                            if ents:
                                tid = ents[0].target_id
                                # 选该实体最近的位姿
                                cand = [p for p in poses if p.target_id == tid]
                                pose = min(cand, key=lambda p: p.distance_m) if cand else None
                            else:
                                pose = min(poses, key=lambda p: p.distance_m) if poses else None
                        else:
                            self._primary_entity = None
                            pose = min(poses, key=lambda p: p.distance_m) if poses else None
                        if pose is not None:
                            if self.tracker.target_id != -1 and pose.target_id != self.tracker.target_id \
                                    and pose.target_id != -1:
                                self.stats["id_switches"] += 1
                                self._event("id_switch", old=self.tracker.target_id,
                                            new=pose.target_id)
                                self.tracker = Tracker(q=self.cfg.get("tracker", {}).get("q", 8.0),
                                                       r=self.cfg.get("tracker", {}).get("r", 0.5),
                                                       max_predict=self.cfg.get("tracker", {}).get("max_predict", 0.5),
                                                       gate_chi2=self.cfg.get("tracker", {}).get("gate_chi2", 9.21),
                                                       lowq_r_scale=self.cfg.get("tracker", {}).get("lowq_r_scale", 2.0),
                                                       r_tiers=[tuple(x) for x in self.cfg.get("tracker", {}).get("r_tiers", [[3.0, 0.15], [6.0, 0.3], [1e9, 0.6]])])
                                self.track_start = now
                            ok_upd = self.tracker.update(pose)
                            if ok_upd:
                                last_pose = pose
                                if self.track_start is None:
                                    self.track_start = now
                            else:
                                self.stats["kf_reject"] += 1
                        # 延迟：曝光 → 解算完成
                        if pose is not None and pose.t_proc > 0:
                            self._latencies.append((pose.t_proc - frame.t_exp) * 1000.0)
                        if pose is None:
                            self._primary_id = -1
                        else:
                            self._primary_id = pose.target_id
                tr = self.tracker.predict(now)
                aim = self.predictor.solve(tr)
                corr = self.planner.correction(aim.distance_m or 4.0, self.first_shot)
                self.last_corr = corr
                if aim.valid:
                    aim.yaw_deg += corr[0]
                    aim.pitch_deg += corr[1]
                err = 1e9
                aligned = False
                hit = None
                if self.fire_gate_mode == "hit_window":
                    # F3：用“预测 impact 时刻脱靶量”替换固件 at_target 固定容差。
                    hit = predict_hit_window(tr, aim, st, self.ball,
                                             self.armor_half_w_mm, self.armor_half_h_mm,
                                             self.bullet_radius_mm, self.hit_window_scale,
                                             corr=(corr[0], corr[1]))
                    if hit.valid:
                        self.stats["hit_window_checks"] += 1
                        aligned = hit.inside
                        err = hit.err_deg
                        if aligned:
                            self.stats["hit_window_pass"] += 1
                elif aim.valid:
                    aligned, err = aligned_check(st.yaw_deg, st.pitch_deg,
                                                 aim.yaw_deg, aim.pitch_deg,
                                                 self.gate.tol_yaw, self.gate.tol)
                # 帧语义 settle：只在“已处理检测帧”到达时更新（与 fire_settle_frames 帧语义一致）
                if det_processed:
                    self.settle = self.settle + 1 if aligned else 0
                    self.stats["settle"] = self.settle
                    self.stats["settle_max"] = max(self.stats.get("settle_max", 0), self.settle)
                fresh = st.valid and (now - (st.t_recv or st.stamp)) <= self.gate.fresh_s
                track_age = 0.0 if self.track_start is None else now - self.track_start
                self.first_ready = self.planner.first_shot_ready(now - self.start_t, aligned,
                                                                 self.settle, track_age)
                auto_mode = self.mode == "auto"
                armed = auto_mode and now < self.armed_until
                enemy_ok = True
                if self.require_color_confirm:
                    ent = self._primary_entity
                    enemy_ok = bool(ent is not None and ent.color == self.enemy_color
                                    and ent.color_conf >= 0.6)
                want = (auto_mode and aim.valid and tr.valid and enemy_ok
                        and (not self.first_shot or self.first_ready))
                if self.fire_gate_mode == "hit_window":
                    decision = self.gate.update_hit_window(
                        now, self.fire_enabled and auto_mode, armed, st.ready, fresh, want,
                        hit.miss_w_mm if hit is not None else 0.0,
                        hit.miss_h_mm if hit is not None else 0.0,
                        hit.half_w_mm if hit is not None else 0.0,
                        hit.half_h_mm if hit is not None else 0.0,
                        weak=self.cfg.get("fire", {}).get("weak", False),
                        launcher_ready=self.cfg.get("fire", {}).get("launcher_ready", True))
                else:
                    decision = self.gate.update(now, aligned, self.fire_enabled and auto_mode, armed,
                                                st.ready, fresh, want,
                                                weak=self.cfg.get("fire", {}).get("weak", False),
                                                launcher_ready=self.cfg.get("fire", {}).get("launcher_ready", True))
                if not auto_mode and not decision.fire:
                    decision.reason = "follow_mode"
                if self.first_shot and not self.first_ready and not decision.fire \
                        and decision.reason == "no_target":
                    decision.reason = "first_shot_not_ready"
                if decision.fire:
                    self.power.on_shot()
                    self.planner.on_shot()
                    self.first_shot = False
                    self.stats["shots"] += 1
                    self._shot_id += 1
                    self._pending_launch = {"shot_id": self._shot_id, "ts": now,
                                            "deadline": now + 0.5, "confirmed": False}
                    rec = record_from_pipeline(self._shot_id, now, self.bcfg, aim, st, decision)
                    self.pending_records.append(rec)
                    obs_win = observe_window_s(self.cfg.get("trajectory", {}), self.ball,
                                               aim.distance_m)
                    self._event("fire", shot_id=self._shot_id, reason=decision.reason,
                                heat=decision.heat, yaw=round(aim.yaw_deg, 4),
                                pitch=round(aim.pitch_deg, 4), dist=round(aim.distance_m, 3),
                                t_lead_s=round(aim.t_lead_s, 4), lead_mode=aim.lead_mode,
                                t_impact_s=round(aim.t_impact_s, 4),
                                iterations=aim.iterations,
                                converged=aim.converged, motion_model=aim.motion_model,
                                gate_mode=self.fire_gate_mode,
                                miss_w_mm=round(hit.miss_w_mm, 2) if hit is not None else None,
                                miss_h_mm=round(hit.miss_h_mm, 2) if hit is not None else None,
                                half_w_mm=round(hit.half_w_mm, 2) if hit is not None else None,
                                half_h_mm=round(hit.half_h_mm, 2) if hit is not None else None,
                                target_id=self._primary_id, observe_window_s=round(obs_win, 3))
                    self.shot_capture = {
                        "until": now + obs_win,
                        "distance": aim.distance_m, "frames": [], "shot_id": self._shot_id}
                # 出膛确认（launch_ok）
                if self._pending_launch is not None:
                    pl = self._pending_launch
                    if st.firing:
                        pl["confirmed"] = True
                        self.gate.note_launch_ok(now)
                        self.stats["launches"] += 1
                        self._event("launch_ok", shot_id=pl["shot_id"],
                                    delay_ms=round((now - pl["ts"]) * 1000.0, 2))
                        self._pending_launch = None
                    elif now > pl["deadline"]:
                        self._event("launch_timeout", shot_id=pl["shot_id"],
                                    wait_ms=round((now - pl["ts"]) * 1000.0, 2))
                        self._pending_launch = None
                if self.shot_capture is not None:
                    if frame is not None and (not self.shot_capture["frames"]
                                              or frame.stamp != self.shot_capture["frames"][-1].stamp):
                        self.shot_capture["frames"].append(frame)
                    if now >= self.shot_capture["until"]:
                        cap = self.shot_capture
                        self.shot_capture = None
                        frames = cap["frames"]
                        if self.cfg.get("trajectory", {}).get("synthetic_inject", False):
                            frames = synthetic_shot(cap["distance"], 0.2, -0.15,
                                                    seed=int(now * 1000) & 0xFFFF)
                        res = self.analyzer.analyze(frames, cap["distance"])
                        self.stats["traj_fits"] += 1
                        obs = {"valid": res.valid, "dyaw_deg": round(res.dyaw_deg, 4),
                               "dpitch_deg": round(res.dpitch_deg, 4),
                               "method": res.method, "fit_rmse_px": round(res.fit_rmse_px, 3),
                               "points": res.points}
                        self._event("trajectory_fit", shot_id=cap.get("shot_id", -1), **obs)
                        for rec in self.pending_records:
                            if rec.get("shot_id") == cap.get("shot_id"):
                                rec["observed"] = obs
                        if res.valid:
                            self.planner.on_miss(res.dyaw_deg, res.dpitch_deg, cap["distance"])
                            self.stats["miss_updates"] += 1
                if auto_mode:
                    cmd = AimCommand(aim.yaw_deg if aim.valid else st.yaw_deg,
                                     aim.pitch_deg if aim.valid else st.pitch_deg,
                                     decision.fire, 1 if armed else 0)
                else:
                    cmd = AimCommand(st.yaw_deg, st.pitch_deg, False, 1 if armed else 0)
                self.link.send(cmd.yaw_deg, cmd.pitch_deg, cmd.fire, cmd.flags)
                if auto_mode and not self.cfg.get("power", {}).get("chassis_powered_in_auto", False):
                    chassis = 0.0
                else:
                    chassis = self.power.limit if self.power.left > 0 else self.power.cap
                self.power.update(now, chassis)
                self.stats["ticks"] += 1
                self.stats["max_heat"] = max(self.stats["max_heat"], decision.heat)
                self.stats["aligned"] += 1 if aligned else 0
                if frame is not None:
                    age_ms = max(0.0, (now - (frame.t_recv or frame.stamp)) * 1000.0)
                    self._frame_ages.append(age_ms)
                    if age_ms > 150.0:
                        self._stale = True
                if self._stale:
                    self.stats["stale_ticks"] += 1
                latency_ms = (now - frame.t_exp) * 1000.0 if frame is not None else 0.0
                if self.stats["ticks"] % self.trace_every == 0:
                    self._trace(TraceRow(
                        now - self.start_t, st.yaw_deg, st.pitch_deg,
                        cmd.yaw_deg, cmd.pitch_deg, err, aligned,
                        aim.distance_m,
                        max([d.conf for d in dets], default=0.0) if dets else 0.0,
                        decision.heat, decision.fire, decision.reason,
                        self.stats["shots"], corr[0], corr[1], corr[2],
                        self.first_ready, tr.valid,
                        t_lead_s=round(aim.t_lead_s, 4),
                        lead_distance_m=round(aim.lead_distance_m, 3),
                        motion_model=aim.motion_model,
                        pnp_rms_px=round(last_pose.reproj_px, 3) if last_pose else 0.0,
                        pnp_quality=last_pose.quality if last_pose else "none",
                        target_id=self._primary_id, n_targets=len(dets),
                        latency_ms=round(latency_ms, 2),
                        frame_age_ms=round(max(0.0, (now - (frame.t_recv or frame.stamp)) * 1000.0), 2) if frame is not None else 0.0,
                        clock_rms_ms=round(st.clock_rms_ms, 2),
                        launches=self.stats["launches"],
                        settle_frames=self.settle))
                if now - self._last_health_t >= self.health_every_s:
                    self._last_health_t = now
                    self.stats["health_snapshots"] += 1
                    self._event("health",
                                frame_age_ms=round(self._frame_ages[-1], 2) if self._frame_ages else 0.0,
                                stale_ratio=round(self.stats["stale_ticks"] / max(1, self.stats["ticks"]), 4),
                                clock_rms_ms=round(st.clock_rms_ms, 3),
                                mcu_wraps=self.link.clock.wraps,
                                rx_frames=self.link.rx_frames, rx_errors=self.link.rx_errors,
                                dropped_frames=self.thread.dropped,
                                det_frames=self.stats["det_frames"],
                                latency_p50_ms=round(_pct(self._latencies, 50), 2),
                                latency_p95_ms=round(_pct(self._latencies, 95), 2),
                                infer_p50_ms=round(_pct(self._infers, 50), 2),
                                infer_p95_ms=round(_pct(self._infers, 95), 2),
                                kf_rejects=self.stats["kf_reject"],
                                pnp_rejects=self.stats["pnp_reject"],
                                id_switches=self.stats["id_switches"],
                                shots=self.stats["shots"], launches=self.stats["launches"],
                                heat=round(decision.heat, 1))
                sleep = 0.01 - (time.time() - now)
                if sleep > 0:
                    time.sleep(sleep)
        finally:
            self.thread.stop()
            self.link.close()
            self._flush_pending()
            self.stats["latency_p50_ms"] = round(_pct(self._latencies, 50), 2)
            self.stats["latency_p95_ms"] = round(_pct(self._latencies, 95), 2)
            self.stats["infer_p50_ms"] = round(_pct(self._infers, 50), 2)
            self.stats["infer_p95_ms"] = round(_pct(self._infers, 95), 2)
            self.stats["frame_age_p95_ms"] = round(_pct(self._frame_ages, 95), 2)
            self.stats["clock_rms_ms"] = round(self.link.clock.rms_ms, 3)
            self.stats["dropped_frames"] = self.thread.dropped
            self.stats["ghosts"] = self.entity.ghosts_rejected
            self._event("summary", **{k: v for k, v in self.stats.items()})
            if self.logf:
                self.logf.close()
            if self.evf:
                self.evf.close()
        return self.stats
