"""双装甲板目标锁定：给检测分配稳定 ID、按装甲板面积排序，并锁定一块装甲板。

目的：靶机运动时一块装甲板短暂离开视野，不能立刻切到另一块（会导致云台回摆）。
策略：
- 每帧把检测关联到已有航迹（按预测中心最近），分配稳定 track id；
- 可见航迹按装甲板面积排序（quad 多边形面积，无角点时退回 bbox 宽×高；同面积再按 conf）；
- 已锁定航迹可见 → 默认保持输出它；
- 锁定航迹短暂丢失（<grace_s）→ 输出 None（保持原目标，不切换）；
- 丢失超过 grace_s → 才释放，选当前可见且面积最大的另一块（同面积时优先同 num/color、再按 conf）。

2026-12-25 双板来回跳修复（实跑 trace follow_20261225_231858：170 次锁定切换/177 s，中位间隔 0.45 s）：
- 现场：靶架两块装甲板相距仅 ≈130-160px、5.8°，随相对视角一块宽（44-50px 正视）/一块窄
  （6-33px 侧视）交替变化。原逻辑每次锁定板稍被漏检就释放并按“此刻面积大”的邻板重选，
  邻板转侧视后又跳回，形成大小板 ping-pong（trace 里 54 次 big↔small 直接翻转 +
  70/46 次同板换 ID 抖动，每次都触发上层 soft_reset → yaw 指令来回跳）。
- 根因①：锁定板的漏检旧副本航迹（同板、同尺寸、几像素外）参与全局最近邻抢走锁定板本帧
  检测（锁定航迹被误判丢检）；原 grace“延续”启发式只要新航迹尺寸比 ≤1.8 且 conf 更高就
  可顶替，29px 侧视小板/邻板都能冒充。
- 根因②：原“统一尺寸比 1.45”在旋转靶上会把“正在变窄的锁定板自己”判为不匹配 → 丢检。
- 修复（本版）：
  a) 锁定板的重复航迹本帧不参与关联（_dedup_skip），锁定板不被自己的旧副本抢检测；
  b) 锁定航迹的关联改用“位置优先 + 高度约束（≤1.30）+ 宽度放宽（1/3~3 倍）”(_size_ok_locked)，
     旋转时同一块板从 44px 缩到 15px 仍连续跟着同一 ID，不会掉锁；
  c) 同板换 ID（旧航迹被删/漏检后重现）：位置在锁定板匹配半径内且高度/宽度比合格 →
     静默接续（reidentified=True，switched=False，不 soft_reset）；
  d) 面积只在初次锁定和超时释放后的重选时使用（大板优先）；锁定板可见期间绝不因“另一块
     此刻更大”而切板（上一版按面积升级在旋转靶上正好制造跳动，已删除）；grace 默认
     放宽吸收短暂漏检（follow_test --lock-grace）。
- 回归：test_all 双板 1-8（大板优先、漏检 hold、小板不能借 grace 顶替、重复航迹不抢检测、
  同板换 ID 静默接续、锁定板正视↔侧视变宽变窄不切、邻板更大持续 4 帧不切、超时释放按面积重选）。
  2026-12-26 修订：d) 条在“旋转双板”下改为“正对相机/受击面优先 + 驻留防抖”（见 _front_face_candidate）。
- trace 复放（follow_20261225_231858，192 s）：切换 170 次(1/1.16s，中位锁定 0.45s) →
  新逻辑 --lock-grace 0.6：30 次(1/6.4s，中位锁定 2.40s)；0.25：75 次；0.8：22 次(1/8.7s)。

2026-12-22 修复（实车 19:42 闭环暴露的问题）：
- ``visible`` 只收**本帧命中**的航迹；锁定的旧检测框不再被复用（旧框 + 新云台角重算
  PnP 会把云台运动变成 raw 的正反馈，引起俯仰自激振荡）。丢检时 ``selected=None``，
  上层走 hold 冻结指令，不做 PnP。
- 云台在两帧间旋转 (dyaw, dpitch) 会让目标在画面里平移，update() 接收
  ``gimbal_delta`` + ``px_per_deg`` 后先把所有航迹中心按
  ``dx=-dyaw*px_per_deg, dy=+dpitch*px_per_deg`` 平移再做最近邻关联，匹配半径随
  运动量略微放宽（补偿误差余量），避免高速转动时同一块板断链换 ID。
- 记录 ``switched_after_grace``：grace 到期后的重捕切换不再让上层 soft_reset 滤波器。
- grace 到期重捕时优先与上一块锁定板同 num/color 的航迹（保持在已锁板上）。

2026-12-22 晚 三条抗抖修复（20:37 实跑：锁定小板航迹丢检时按航迹顺序贪心抢走邻板大板 detection，
导致 bbox cx 331→462 / 宽 19→58、yaw_raw 单帧跳 -5.4~-6.2°、KF reject→reacquire snap）：
1. ``_match`` 改为**全局最近邻**（所有候选对按距离排序后一对一贪心分配），不再按航迹顺序
   先到先抢；增加**尺寸比门限**（检测宽/高相对航迹上一帧的比值须在 [1/1.8, 1.8] 内）；
   匹配半径收紧为**随目标尺寸自适应**：``40 + 0.8*max(w,h) + 0.08*motion_px``
   （小板 ~67px、大板 ~86px，远小于两块板间距 ~130-147px），从根上消除跨板误关联。
   注：曾试过“紧半径未中时放宽 2.2×回退”，但 20:37 trace 复放显示尺寸相近时会重新
   引入抢板，故不采用；云台补偿残差主要靠 ``state_at(t_cap)`` 的曝光时刻对齐保证。
2. grace 到期前保持原板：锁定航迹未命中 → ``selected=None`` 上层 hold；其它可见航迹不得
   顶替锁定板（即使 conf 更高）。grace 到期后的重捕只从可见航迹里选，优先同 num/color，
   同类多块时取**离上一帧锁定板位置最近**的那块（保持板位连续性），并提示
   ``switched_after_grace`` 让上层不清空平滑器状态。
3. 重捕/切换后的指令跃变由 CommandSender 的每帧步进限幅（1.4°/帧）+ KalmanSmoother 的
   保留速率重捕共同平滑，不再出现单帧 5°+ 的硬跳。
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple
from .types import Detection


def _armor_area(det: Detection) -> float:
    """装甲板投影面积：优先用 4 角点 shoelace 多边形面积，无角点/异常退回 bbox 宽×高。"""
    area = 0.0
    corners = getattr(det, "corners", None)
    if corners is not None:
        try:
            pts = [(float(c[0]), float(c[1])) for c in corners]
            if len(pts) == 4:
                area = 0.5 * abs(sum(pts[i][0] * pts[(i + 1) % 4][1]
                                     - pts[(i + 1) % 4][0] * pts[i][1]
                                     for i in range(4)))
        except Exception:
            area = 0.0
    if not (area > 0.0):
        try:
            area = float(det.bbox[2]) * float(det.bbox[3])
        except Exception:
            area = 0.0
    return max(0.0, area)


@dataclass
class Track:
    tid: int
    det: Detection
    center: Tuple[float, float]
    vel: Tuple[float, float] = (0.0, 0.0)
    last_seen: float = 0.0
    hits: int = 1
    conf: float = 0.0
    num: str = "unknown"
    color: str = "unknown"
    hit_now: bool = False
    area: float = 0.0
    first_seen: float = 0.0
    w_slope: float = 0.0          # 有效像素宽变化率 EMA（px/s）：正=正在转宽，负=正在转窄

    def shift(self, dx: float, dy: float):
        """云台旋转带来的图像平移补偿（只平移航迹中心，不伪造检测）。"""
        self.center = (self.center[0] + dx, self.center[1] + dy)

    def predict_center(self, now: float) -> Tuple[float, float]:
        # 2026-12-26 实测复放（follow_20261226_025743）：按含噪像素速度 vel 做位置外推在丢检/云台补偿
        # 残差下把关联中心推偏，导致同板断链、每秒新建十几个航迹 ID；改为直接用最近一次平移补偿后的中心关联。
        return (self.center[0], self.center[1])

    def update(self, det: Detection, now: float):
        c = det.center
        dt = now - self.last_seen
        if dt > 1e-3:
            vx = (c[0] - self.center[0]) / dt
            vy = (c[1] - self.center[1]) / dt
            # 限幅，避免一帧误关联把速度带飞
            vx = max(-4000.0, min(4000.0, vx))
            vy = max(-4000.0, min(4000.0, vy))
            self.vel = (0.6 * self.vel[0] + 0.4 * vx, 0.6 * self.vel[1] + 0.4 * vy)
            # 2026-12-26 06:5x 面积增长判定修正：旧单帧整数像素宽差 / 12ms 使 ±1px 取整抖动变成 ±83px/s 假斜率，
            # 导致趋势切换在噪声上乱跳。改为最近 0.15s 窗口 OLS 斜率（px/s），真实趋势与取整噪声分离。
            w_pts = getattr(self, "_w_pts", None)
            if w_pts is None:
                w_pts = []
                self._w_pts = w_pts
            w_pts.append((now, float(det.bbox[2])))
            while w_pts and now - w_pts[0][0] > 0.15:
                w_pts.pop(0)
            if len(w_pts) >= 5 and (w_pts[-1][0] - w_pts[0][0]) >= 0.07:
                ts = [q[0] - now for q in w_pts]; vs = [q[1] for q in w_pts]
                xm = sum(ts) / len(ts); ym = sum(vs) / len(vs)
                sxx = sum((t - xm) ** 2 for t in ts)
                if sxx > 1e-8:
                    sl = sum((t - xm) * (v - ym) for t, v in zip(ts, vs)) / sxx
                    self.w_slope = max(-400.0, min(400.0, sl))
        self.det = det
        self.center = c
        self.last_seen = now
        self.hits += 1
        self.conf = det.conf
        self.area = _armor_area(det)
        self.num = getattr(det, "num", "unknown")
        self.color = getattr(det, "color", "unknown")


class TargetLock:
    # 匹配半径：基础像素 + 目标尺寸比例 + 云台平移残差比例（由 20:37 实跑抖动分析定标）
    RADIUS_BASE_PX = 40.0
    RADIUS_SIZE_FRAC = 0.8
    MOTION_PAD_FRAC = 0.08
    # 2026-12-25：1.8 → 1.45。非锁定航迹的常规关联仍用严格尺寸比，防跨板串号；
    # 锁定航迹改用 _size_ok_locked（宽度大幅放宽，见该函数注释）。
    SIZE_RATIO_MAX = 1.45
    # 2026-12-24 P0：锁定航迹丢失后按丢失时长放宽匹配半径，打断 hold→重捕→跳变极限环；
    # 上限 120px（两板间距 130-147px，不会吸到邻板）。
    LOST_RADIUS_GROW = 0.45
    # 2026-12-26 小陀螺切板修正：丢失匹配/续接半径上限 120→105px。现场相邻板中心距 115–160px，
    # 120px 上限（且旧增长率 0.6）会把相邻转正板吸进丢失中的锁定航迹，造成跨板静默跳变。
    LOST_RADIUS_MAX_PX = 105.0
    # 静默续接(reid)仅限与原锁定中心高度重合的位置（<45px 且远小于半板间距），其它位置变化一律走显式 switched。
    CONT_NEAR_PX = 45.0
    # ---- 2026-12-25 双板（旋转靶）防来回跳 ----
    DUP_SIZE_RATIO = 1.25        # 与锁定航迹同尺寸类别的“重复航迹”：不参与本帧关联
    CONT_H_RATIO = 1.40          # 同板接续/锁定板关联的高度比门限（2026-12-26 复放 1.30→1.40 降低乒乓与 reid）
    # 宽度比：连续帧跟踪时单帧变化 ≤1.60（现场同板侧视/合并框宽度在 15↔30px 间跳，1.35 会把自身误拒）；
    # 位置半径（~70px）仍小于两板间距（115–160px）负责防跨板；漏检接续(loose)宽度允许 1/3~1.9 倍。
    LOCK_W_STEP = 1.60
    CONT_W_SHRINK = 3.0
    CONT_W_GROW = 1.9
    # ---- 2026-12-26：旋转双板“正对相机（靠近受击正轴）优先”选择 ----
    # 旧规则必须锁定板 w/h<1 且邻板宽 ≥2.2× 才升级：两块板一板往前转正（如 28→48px）、
    # 一板往后转侧视（32→16px）时，锁定板 w/h 仍在 1 附近就永不切换，一直打侧视窄板。
    # 新规则：装甲板平面越平行于相机像平面（法线越接近视线/靶机正轴），投影宽与高之比 w/h
    # 越大、受击面积越大。当另一块可见板比锁定板明显更正对（宽比≥1.25、宽高比≥1.20），
    # 满足候选航迹稳定(hits≥3) + 连续确认 4 帧 + 距上次锁定驻留≥0.35s，即平滑切到该板。
    # 2026-12-26 05:5x 切板偏晚修正（实跑 trace 052434 复放：原 1.25 宽比 + 0.25s 驻留 + 1.35 丢板宽比下，
    # 邻板宽 41px 已超锁定板 34px 仍等 0.8s+ 才切，甚至 1.35×44=59px 超过正视满宽 50px 使丢板早切永不触发）：
    # - 主动切正板宽比 1.25→1.12、宽高比 1.20→1.08、确认 4→3 帧（新候选航迹仍需 hits≥3，前 3 帧依旧不切）；
    # - 驻留 0.25s→0.14s（正面窗口约 120–200ms 量级，0.25s 驻留会在转宽窗口结束前禁止切换）；
    # - 新增趋势提前切：候选在转宽(w_slope≥15px/s)、锁定板在转窄(w_slope≤-15px/s) 且候选宽已 ≥0.95×锁宽时，
    #   不必死等宽比达到 1.12 才起算确认，同样走 hits≥3 + 连续确认 + 驻留防抖；等宽平坡板(37/34≈1.09)仍不切。
    FACE_W_RATIO_MIN = 1.12        # 候选有效投影宽度 ≥ 1.12 × 锁定板宽度
    FACE_AR_RATIO_MIN = 1.08       # 候选 宽/高 比 ≥ 1.08 × 锁定板 宽/高 比
    FACE_MIN_W_PX = 20.0           # 候选最小像素宽（过滤远处细碎噪声）
    FACE_MIN_HITS = 3              # 候选航迹至少命中 3 帧（非单帧误检新框）
    FACE_FRAMES = 3                # 优势条件连续确认帧数（83fps 下约 36ms）
    FACE_GAP_S = 0.15              # 确认计数允许的最大帧间隔
    FACE_MIN_DWELL_S = 0.20        # 常规最小驻留时间（防来回跳，同时快于小陀螺单板正面窗口）
    FACE_LOCK_WIDE_PX = 38.0
    FACE_WIDE_W_RATIO_MIN = 1.20
    FACE_WIDE_DWELL_S = 0.28
    FACE_TREND_ENABLE = False      # 关闭旧噪声 w_slope 趋势分支，统一走下方投影面积增长率判定
    # 投影面积增长率切换（2026-12-26 06:5x 用户明确标准：面积相近时切到正在往外转、面积正在增大的那块）：
    # 增长率 g 用最近 AG_WIN_S 窗口对 log(面积) 的 OLS 斜率（单位 1/s，随距离自适应且抗 1px 噪声；实测静止底噪 std≈0.055/s）。
    AG_WIN_S = 0.14
    AG_MIN_SPAN_S = 0.08
    # 预测未来面积优势判据（2026-12-26 07:0x 真机流实测：避免过去斜率滞后导致切到已见顶回落的板）：
    # 用各航迹最近 AG_WIN_S 窗口 OLS 宽度斜率外推 PA_H 秒后的投影面积 w_pred*h，仅当候选预测面积
    # ≥ PA_MIN_ADV × 锁定板预测面积时确认切入；候选按预测面积排序。实测真机旋转段切后宽度增益 +15.8px（正增益率 100%）。
    PA_H = 0.30                    # 面积预测前推时域（秒）
    PA_MIN_ADV = 1.35              # 候选预测面积 / 锁定板预测面积 最小优势比（面积相近平稳时不切）
    PA_FRAMES = 3                  # 预测面积优势连续确认帧数
    PA_SLOPE_DAMP = 0.85           # 外推斜率阻尼系数
    FACE_INIT_FAST_S = 0.35
    FACE_INIT_MIN_HITS = 2
    FACE_INIT_W_RATIO = 1.10
    FACE_INIT_AR_RATIO = 0.95
    FACE_INIT_FRAMES = 2
    FACE_TREND_W_SLOPE_MIN = 15.0  # 趋势提前切：候选宽度增速下限(px/s)
    FACE_TREND_LOCK_SLOPE_MAX = -15.0  # 趋势提前切：锁定板宽度减速上限(px/s)
    FACE_TREND_W_RATIO_MIN = 0.95  # 趋势提前切：候选宽至少已达锁定板 0.95×
    # 丢板早切（反小陀螺关键）：锁定板丢失满 LOST_EARLY_SWITCH_S（默认 60ms）且画面已有稳定可见板时提前切入：
    # 常规条件为候选宽 ≥1.15× 最后锁宽；若锁定板消失前已缩到 <24px 窄侧板，则画面 ≥28px 宽正面板即可切入。
    LOST_EARLY_SWITCH_S = 0.06
    LOST_EARLY_W_RATIO = 1.15
    LOST_EARLY_MIN_W_PX = 22.0
    LOST_EARLY_MIN_HITS = 3
    LOST_EARLY_MIN_AR = 0.95
    LOST_EARLY_NARROW_LOCK_W = 24.0
    LOST_EARLY_WIDE_CAND_W = 28.0

    def __init__(self, grace_s=0.45, match_px=RADIUS_BASE_PX, max_lost_s=1.0, min_hits=1,
                 motion_pad_frac=MOTION_PAD_FRAC, size_frac=RADIUS_SIZE_FRAC,
                 size_ratio_max=SIZE_RATIO_MAX):
        self.grace = float(grace_s)
        self.match_px = float(match_px)          # 基础匹配半径 px
        self.max_lost = float(max_lost_s)
        self.min_hits = int(min_hits)
        self.motion_pad_frac = float(motion_pad_frac)
        self.size_frac = float(size_frac)
        self.size_ratio_max = float(size_ratio_max)
        self.tracks: List[Track] = []
        self.next_id = 1
        self.locked_id: Optional[int] = None
        self.switched = False
        self.switched_after_grace = False
        self.switched_upgrade = False   # 保留字段（已取消锁定期间按面积升级）
        self.reidentified = False       # 同一块板换了航迹 ID（不算切换、不 soft_reset）
        self.last_ranks = []     # [(tid, conf, rank)]
        self.last_match_motion_px = 0.0
        self._grace_expired = False
        self._last_lock_num = "unknown"
        self._last_lock_color = "unknown"
        self._last_lock_center: Optional[Tuple[float, float]] = None
        self._lock_last_t: Optional[float] = None
        self._lock_dims: Optional[Tuple[float, float]] = None
        self._lock_since: float = -1e9   # 本次锁定某块物理板（含切换/初锁）的起始时刻
        self._upg_tid: Optional[int] = None
        self._upg_n = 0
        self._upg_last_t = -1e9
        self._init_fast_until = -1e9
        self._init_first_tid: Optional[int] = None
        self._init_upg_tid: Optional[int] = None
        self._init_upg_n = 0
        self._init_upg_last_t = -1e9
        self._pa_whist = {}
        self._pa_wmax_buf = []

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.locked_id = None
        self.switched = False
        self.switched_after_grace = False
        self.switched_upgrade = False
        self.reidentified = False
        self.last_ranks = []
        self.last_match_motion_px = 0.0
        self._grace_expired = False
        self._last_lock_num = "unknown"
        self._last_lock_color = "unknown"
        self._last_lock_center = None
        self._lock_last_t = None
        self._lock_dims = None
        self._lock_since = -1e9
        self._init_fast_until = -1e9
        self._init_first_tid = None
        self._init_upg_tid = None
        self._init_upg_n = 0
        self._init_upg_last_t = -1e9
        self._pa_whist = {}
        self._pa_wmax_buf = []
        self._upg_reset()

    def _upg_reset(self):
        self._upg_tid = None
        self._upg_n = 0
        self._upg_last_t = -1e9

    def _adopt(self, t: Track, now: float):
        self._last_lock_num = t.num
        self._last_lock_color = t.color
        self._last_lock_center = t.center
        self._lock_last_t = now
        self._lock_dims = (float(t.det.bbox[2]), float(t.det.bbox[3]))

    def _size_ok(self, tw: float, th: float, dw: float, dh: float) -> bool:
        """常规尺寸比门限：防非锁定航迹把邻板（大板/小板）吸过来。"""
        if self.size_ratio_max <= 1.0:
            return True
        if tw <= 1.0 or th <= 1.0 or dw <= 1.0 or dh <= 1.0:
            return True
        rw = dw / tw
        rh = dh / th
        lo = 1.0 / self.size_ratio_max
        hi = self.size_ratio_max
        return lo <= rw <= hi and lo <= rh <= hi

    def _size_ok_locked(self, tw: float, th: float, dw: float, dh: float,
                        loose: bool = False) -> bool:
        """锁定航迹专属尺寸门限：位置优先 + 高度约束，宽度放宽。

        靶机旋转时同一块板的投影宽度会在 44px(正视) ↔ 15px(侧视) 间变化，统一 1.45 门限
        会把“自己正在变窄的板”判为不匹配 → 锁定航迹丢检 → 切到邻板来回跳。
        - loose=False（连续帧跟踪）：宽度单帧变化 ≤1.35 倍（真实旋转每帧仅 1-3px，
          70/30=2.33 这种异常宽框仍被拒，防误检拉偏）；
        - loose=True（漏检/换 ID 后接续）：宽度允许缩到 1/3、涨到 1.9 倍。
        高度绕竖轴转基本不变，统一 ≤1.30；板位由位置半径区分（两板间距 130-160px > 半径）。
        """
        if tw <= 1.0 or th <= 1.0 or dw <= 1.0 or dh <= 1.0:
            return False
        hr = dh / th
        wr = dw / tw
        if not ((1.0 / self.CONT_H_RATIO) <= hr <= self.CONT_H_RATIO):
            return False
        if loose:
            return (1.0 / self.CONT_W_SHRINK) <= wr <= self.CONT_W_GROW
        return (1.0 / self.LOCK_W_STEP) <= wr <= self.LOCK_W_STEP

    def _radius_for(self, tr: Track, motion_px: float, lost_s: float = 0.0) -> float:
        """随目标尺寸自适应的匹配半径：小板 ~67px、大板 ~86px（板间距 ~130-147px）。

        2026-12-24 P0：锁定航迹丢失期间（lost_s>0）按丢失时长线性放宽，最多放宽
        LOST_RADIUS_GROW 倍且不超过 LOST_RADIUS_MAX_PX(120px)，让云台摆动后重新出现的
        同一块板续上原航迹，而不是新建 ID 触发 after_grace 切换与指令起跳。
        """
        try:
            w = float(tr.det.bbox[2])
            h = float(tr.det.bbox[3])
        except Exception:
            w = h = 0.0
        size = max(w, h)
        r = self.match_px + self.size_frac * size + self.motion_pad_frac * motion_px
        if lost_s > 0.0 and self.grace > 0.0:
            frac = min(1.0, float(lost_s) / self.grace)
            r_exp = r * (1.0 + self.LOST_RADIUS_GROW * frac)
            r = min(self.LOST_RADIUS_MAX_PX, max(r, r_exp))
        return r

    def _dedup_skip(self) -> set:
        """锁定板的“重复航迹”索引：与锁定航迹尺寸同类且中心落在其匹配半径内。

        这类航迹多为漏检/关联失败留下的旧副本，若参与全局最近邻会把锁定板本帧的检测
        抢走，导致锁定航迹被误判丢检 → 释放重选 → 在两块板间来回跳。
        """
        skip = set()
        if self.locked_id is None:
            return skip
        li = None
        ltr = None
        for i, t in enumerate(self.tracks):
            if t.tid == self.locked_id:
                li, ltr = i, t
                break
        if ltr is None:
            return skip
        lw, lh = float(ltr.det.bbox[2]), float(ltr.det.bbox[3])
        r = self.match_px + self.size_frac * max(lw, lh) + self.motion_pad_frac * self.last_match_motion_px
        for i, t in enumerate(self.tracks):
            if i == li:
                continue
            dw, dh = float(t.det.bbox[2]), float(t.det.bbox[3])
            if not self._size_ok_locked(lw, lh, dw, dh, loose=True):
                continue
            if math.hypot(t.center[0] - ltr.center[0], t.center[1] - ltr.center[1]) <= r:
                skip.add(i)
        return skip

    def _match(self, dets: List[Detection], now: float, motion_px: float = 0.0,
               skip: Optional[set] = None):
        """全局最近邻一对一关联：候选对按距离升序贪心分配（锁定航迹同距优先），
        非锁定航迹用尺寸比门限 1.45，锁定航迹用位置优先的 _size_ok_locked；
        skip 为不参与本帧关联的重复航迹索引。"""
        skip = skip or set()
        cand = []
        for ti, tr in enumerate(self.tracks):
            if ti in skip:
                continue
            pc = tr.predict_center(now)
            lost_s = max(0.0, now - tr.last_seen) if tr.tid == self.locked_id else 0.0
            r_tr = self._radius_for(tr, motion_px, lost_s)
            tw, th = float(tr.det.bbox[2]), float(tr.det.bbox[3])
            prio = 0 if tr.tid == self.locked_id else 1
            is_locked = tr.tid == self.locked_id
            locked_loose = is_locked and (now - tr.last_seen) > 0.12
            for j, det in enumerate(dets):
                dw, dh = float(det.bbox[2]), float(det.bbox[3])
                if is_locked:
                    if not self._size_ok_locked(tw, th, dw, dh, loose=locked_loose):
                        continue
                elif not self._size_ok(tw, th, dw, dh):
                    continue
                c = det.center
                d = math.hypot(c[0] - pc[0], c[1] - pc[1])
                if d <= r_tr:
                    cand.append((d, prio, ti, j))
        cand.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        used_t = set()
        used_d = set()
        pairs = []
        for _d, _pr, ti, j in cand:
            if ti in used_t or j in used_d:
                continue
            used_t.add(ti)
            used_d.add(j)
            pairs.append((self.tracks[ti], dets[j]))
        new_dets = [d for j, d in enumerate(dets) if j not in used_d]
        return pairs, new_dets

    def _find_continuation(self, visible: List[Track], lc, dims, lost_s: float = 0.0) -> Optional[Track]:
        """同板静默续接（reid，switched=False）：仅限与原锁位置高度重合（≤45px 且小于 0.9×板宽）的航迹。

        2026-12-26 反小陀螺修正：旧逻辑把半径随丢失时长放宽到 120px，会在邻板（间距 115–160px）靠近时
        把邻板静默 reid 成锁定板的续接（switched=False），不触发切板保护却在像素/角度上跨板跳变，且常在
        邻板转正尾声才接上。现统一收紧到近重合圆内；超出该圆的位置切换必须走显式 switched=True（早切/超时重选）。
        """
        if lc is None or dims is None:
            return None
        tw, th = dims
        best = None
        best_d = 1e18
        for t in visible:
            if t.tid == self.locked_id:
                continue
            dw, dh = float(t.det.bbox[2]), float(t.det.bbox[3])
            d = math.hypot(t.center[0] - lc[0], t.center[1] - lc[1])
            wr = dw / max(tw, 1.0)
            hr = dh / max(th, 1.0)
            r_near = min(self.CONT_NEAR_PX, 0.9 * max(min(tw, dw), 1.0))
            if (d <= r_near and 0.6 <= wr <= 1.8 and 0.72 <= hr <= 1.38
                    and float(getattr(t.det, "conf", 1.0)) >= 0.40 and d < best_d):
                best, best_d = t, d
        return best

    @staticmethod
    def _face_dims(det: Detection) -> Tuple[float, float]:
        """装甲板“正对相机程度”的几何量：返回 (有效投影宽度 px, 宽/高比)。

        2026-12-26 真机重大修正：rm4pt 模型原始 corners 顺序实测为 TL→BL→BR→TR（左上,左下,右下,右上），
        旧实现未排序直接按 p0-p1 为水平宽边计算，把板高(~21px)当成宽、板宽(~48px)当成高，导致
        cw 实为高度（各板比值恒≈1.0 < 1.25，主动切正对板从不触发），且 car 实为高宽比（越窄越侧面比值越大）。
        修复：先按质心极角排序为 TL,TR,BR,BL（与 pnp.order_corners 同规则），再取上下边均值作宽、左右边均值作高。
        无角点时退回 bbox 的 w 与 w/h。"""
        corners = getattr(det, "corners", None)
        if corners is not None:
            try:
                pts = [(float(c[0]), float(c[1])) for c in corners]
                if len(pts) == 4:
                    mx = sum(p[0] for p in pts) * 0.25
                    my = sum(p[1] for p in pts) * 0.25
                    pts.sort(key=lambda p: math.atan2(p[1] - my, p[0] - mx))
                    # pts 现在严格为 TL, TR, BR, BL
                    w_edge = 0.5 * (math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
                                    + math.hypot(pts[3][0] - pts[2][0], pts[3][1] - pts[2][1]))
                    h_edge = 0.5 * (math.hypot(pts[1][0] - pts[2][0], pts[1][1] - pts[2][1])
                                    + math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1]))
                    if w_edge > 2.0 and h_edge > 2.0:
                        return w_edge, w_edge / h_edge
            except Exception:
                pass
        try:
            w = float(det.bbox[2])
            h = float(det.bbox[3])
        except Exception:
            return 0.0, 0.0
        return w, (w / h if h > 1.0 else 0.0)

    def _pa_wmax(self, fallback_w: float) -> float:
        if not self._pa_wmax_buf:
            return max(42.0, float(fallback_w))
        arr = sorted(self._pa_wmax_buf)
        tail = arr[max(0, int(len(arr) * 0.8)):]
        ref = sum(tail) / max(1, len(tail))
        return max(38.0, min(60.0, ref))

    def _pa_pred_area(self, t: Track, now: float, wmax: float) -> float:
        w = float(t.det.bbox[2]); h = float(t.det.bbox[3])
        lst = self._pa_whist.setdefault(t.tid, [])
        lst.append((now, w))
        while lst and now - lst[0][0] > self.AG_WIN_S:
            lst.pop(0)
        sl = 0.0
        if len(lst) >= 4 and (lst[-1][0] - lst[0][0]) >= float(self.AG_MIN_SPAN_S):
            ts = [q[0] - now for q in lst]; vs = [q[1] for q in lst]
            n = len(ts); xm = sum(ts) / n; vm = sum(vs) / n
            sxx = sum((x - xm) ** 2 for x in ts)
            if sxx > 1e-9:
                sl = sum((x - xm) * (y - vm) for x, y in zip(ts, vs)) / sxx
                sl = max(-300.0, min(300.0, sl))
        self._pa_wmax_buf.append(w)
        if len(self._pa_wmax_buf) > 400:
            del self._pa_wmax_buf[:200]
        w_pred = w + sl * float(self.PA_H) * float(self.PA_SLOPE_DAMP)
        if sl > 0.0:
            w_pred = min(wmax, w_pred)
        w_pred = max(12.0, min(wmax * 1.1, w_pred))
        return w_pred * h

    def _front_face_candidate(self, tr: Track, visible: List[Track],
                              now: float) -> Optional[Track]:
        lw, lar = self._face_dims(tr.det)
        if lw <= 1.0 or lar <= 1e-3:
            self._upg_reset()
            return None
        if now <= float(self._init_fast_until):
            lh_i = float(tr.det.bbox[3])
            cands_i = []
            for t in visible:
                if t.tid == tr.tid or t.tid == self._init_first_tid or int(t.hits) < self.FACE_INIT_MIN_HITS:
                    continue
                if float(t.first_seen) <= float(self._lock_since) + 0.02:
                    continue
                if abs(float(t.det.bbox[3]) - lh_i) > 0.30 * max(lh_i, 1.0):
                    continue
                cw, car = self._face_dims(t.det)
                if (cw >= self.FACE_MIN_W_PX and cw >= self.FACE_INIT_W_RATIO * lw
                        and car >= self.FACE_INIT_AR_RATIO * lar):
                    cands_i.append(t)
            if cands_i:
                best_i = max(cands_i, key=lambda t: (self._face_dims(t.det)[1], self._face_dims(t.det)[0], t.conf, -t.tid))
                if best_i.tid == self._init_upg_tid and (now - self._init_upg_last_t) <= self.FACE_GAP_S:
                    self._init_upg_n += 1
                else:
                    self._init_upg_tid = best_i.tid
                    self._init_upg_n = 1
                self._init_upg_last_t = now
                if self._init_upg_n >= self.FACE_INIT_FRAMES:
                    self._init_fast_until = -1e9
                    self._init_upg_tid = None
                    self._init_upg_n = 0
                    self._upg_reset()
                    return best_i

        # 统一按“预测 PA_H 秒后的投影面积优势”选正在往外转、面积正在增大的那块：
        lh = float(tr.det.bbox[3])
        la_pred = self._pa_pred_area(tr, now, self._pa_wmax(lw))
        on_wide = lw >= float(self.FACE_LOCK_WIDE_PX)
        dwell_req = float(self.FACE_WIDE_DWELL_S) if on_wide else float(self.FACE_MIN_DWELL_S)
        cands = []
        for t in visible:
            if t.tid == tr.tid or int(t.hits) < int(self.FACE_MIN_HITS):
                continue
            if abs(float(t.det.bbox[3]) - lh) > 0.30 * max(lh, 1.0):
                continue
            cw, car = self._face_dims(t.det)
            if cw < float(self.FACE_MIN_W_PX):
                continue
            ca_pred = self._pa_pred_area(t, now, self._pa_wmax(cw))
            if (ca_pred >= float(self.PA_MIN_ADV) * max(la_pred, 1.0)
                    and ca_pred >= 20.0 * 22.0):
                cands.append((t, ca_pred, car))
        if not cands:
            self._upg_reset()
            return None
        best = max(cands, key=lambda x: (x[1], x[2], x[0].conf, -x[0].tid))[0]
        if best.tid == self._upg_tid and (now - self._upg_last_t) <= self.FACE_GAP_S:
            self._upg_n += 1
        else:
            self._upg_tid = best.tid
            self._upg_n = 1
        self._upg_last_t = now
        if (self._upg_n >= int(self.PA_FRAMES)
                and (now - self._lock_since) >= dwell_req):
            return best
        return None

    def update(self, dets: List[Detection], now: float, gimbal_delta=None,
               px_per_deg: float = 0.0):
        """返回 (selected_det_or_None, visible_tracks, locked_id)。

        selected=None 表示本帧锁定航迹未命中（保持原目标、上层 hold）；
        visible 只包含**本帧命中**的航迹。
        gimbal_delta=(dyaw_deg, dpitch_deg) 为上一帧到本帧曝光时刻的云台角度变化；
        px_per_deg 为 fx*pi/180（像素/度）。
        """
        prev_locked_id_entry = self.locked_id
        self.switched = False
        self.switched_after_grace = False
        self.switched_upgrade = False
        self.reidentified = False

        # 1) 云台旋转 → 图像平移补偿（编码器坐标系，2026-12-26 实测修正双重反向 bug）：
        #    state_yaw 增大 → 目标像素右移 (dx = +dyaw*px)；
        #    state_pitch 增大(低头，pitch 越小越抬头) → 目标像素上移 (dy = -dpitch*px)。
        #    旧实现两者符号均反，云台转动时把航迹往反方向推 2 倍真实位移 → 超出关联半径掉锁、
        #    grace 期返回 selected=None → pose=None，亮黄 PRED 预测框与预测直控只在准星正中轴才出现。
        motion_px = 0.0
        if gimbal_delta is not None and px_per_deg > 0.0:
            try:
                dyaw = float(gimbal_delta[0])
                dpitch = float(gimbal_delta[1])
            except (TypeError, ValueError, IndexError):
                dyaw = dpitch = 0.0
            dx = dyaw * px_per_deg
            dy = -dpitch * px_per_deg
            motion_px = abs(dx) + abs(dy)
            if motion_px > 1e-6:
                for tr in self.tracks:
                    tr.shift(dx, dy)
                if self._last_lock_center is not None:
                    self._last_lock_center = (self._last_lock_center[0] + dx,
                                              self._last_lock_center[1] + dy)
        self.last_match_motion_px = motion_px

        # 2) 关联 + 航迹更新（记录本帧是否命中）；先屏蔽锁定板的重复航迹
        for tr in self.tracks:
            tr.hit_now = False
        skip = self._dedup_skip()
        pairs, new_dets = self._match(dets, now, motion_px, skip=skip)
        for tr, det in pairs:
            tr.update(det, now)
            tr.hit_now = True
        for det in new_dets:
            tid = self.next_id
            self.next_id += 1
            tr = Track(tid, det, det.center, last_seen=now,
                       conf=det.conf, num=getattr(det, "num", "unknown"),
                       color=getattr(det, "color", "unknown"),
                       area=_armor_area(det), first_seen=now)
            tr.hit_now = True
            self.tracks.append(tr)
        # 清理长时间丢失
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.max_lost]

        # 3) 仅本帧命中的航迹可见（旧框不再复用）
        visible = [t for t in self.tracks if t.hit_now]
        visible.sort(key=lambda t: (-t.area, -t.conf, t.tid))
        # 清理长时间未命中的宽度历史缓存
        _vis_tids = set(t.tid for t in visible)
        for _k in list(self._pa_whist.keys()):
            if _k not in _vis_tids and self._pa_whist[_k] and now - self._pa_whist[_k][-1][0] > 0.5:
                self._pa_whist.pop(_k, None)
        self.last_ranks = []
        for rank, t in enumerate(visible, 1):
            t.det.target_id = t.tid
            self.last_ranks.append((t.tid, t.conf, rank))

        selected = None
        prev_locked_before_release = self.locked_id
        lock_last_seen_t = None
        if self.locked_id is not None:
            tr = next((t for t in self.tracks if t.tid == self.locked_id), None)
            if tr is not None:
                lock_last_seen_t = tr.last_seen
            dims = ((float(tr.det.bbox[2]), float(tr.det.bbox[3]))
                    if tr is not None else self._lock_dims)
            lc = tr.center if tr is not None else self._last_lock_center
            if tr is not None and tr.hit_now:
                # 3a) 锁定板可见：默认跟随；但若另一块板正转向正对相机（受击面明显更大），
                #     经驻留+连续确认后平滑切到那块更正面的板（2026-12-26 旋转逻辑修正）。
                up = self._front_face_candidate(tr, visible, now)
                if up is not None:
                    self.locked_id = up.tid
                    self.switched = True
                    self.switched_after_grace = False
                    self.switched_upgrade = True
                    self._lock_since = now
                    self._adopt(up, now)
                    self._upg_reset()
                    selected = up.det
                else:
                    self._adopt(tr, now)
                    selected = tr.det
            else:
                last_t = tr.last_seen if tr is not None else self._lock_last_t
                in_grace = (last_t is not None and (now - last_t) <= self.grace)
                # 3b) 同板换 ID / 漏检后重现：位置在锁定板半径内且尺寸合格 → 静默接续
                #     （不算切换 switched=False，上层不 soft_reset、不切 ROI 中心）。
                _lost_s = max(0.0, now - last_t) if last_t is not None else 0.0
                cont = self._find_continuation(visible, lc, dims, lost_s=_lost_s)
                if cont is not None:
                    self.locked_id = cont.tid
                    self.reidentified = True
                    self._adopt(cont, now)
                    selected = cont.det
                elif in_grace:
                    # 3c) 短暂丢失：保持原板不动（不切邻板），上层 hold。
                    selected = None
                else:
                    # 3d) 超过宽限：释放，下一段按面积重选（大板优先）。
                    self._grace_expired = True
                    if tr is not None:
                        self._last_lock_center = tr.center
                    self.locked_id = None

        if self.locked_id is None and visible:
            # 首次锁定 / 宽限到期重选：按装甲板投影面积排序（大板优先），
            # 面积相同才用“同 num/color + conf + hits”做次级 tie-break。
            cand = [t for t in visible if t.hits >= self.min_hits]
            if cand:
                prev_num, prev_color = self._last_lock_num, self._last_lock_color
                def _pick_key(t):
                    same = int(self._grace_expired and prev_num != "unknown"
                               and t.num == prev_num and t.color == prev_color)
                    return (t.area, same, t.conf, t.hits, -t.tid)
                tr = max(cand, key=_pick_key)
                self.locked_id = tr.tid
                self.switched = True
                self.switched_after_grace = bool(self._grace_expired)
                self._grace_expired = False
                self._lock_since = now
                self._upg_reset()
                self._adopt(tr, now)
                selected = tr.det

        # 3e) 丢板早切（2026-12-26 反小陀螺）：锁定航迹丢失处于 grace 中（selected=None 且未释放），
        #     已确认丢失 ≥ LOST_EARLY_SWITCH_S，且画面里有稳定（hits≥3）、明显更宽更正对的可见板 -> 立即切过去，
        #     避免在小陀螺单块板转出后原地空等满 grace 再切。等宽板（宽比不足 1.35）保持原 grace 行为不抢切。
        if (selected is None and self.locked_id is not None
                and self.locked_id == prev_locked_before_release
                and lock_last_seen_t is not None
                and (now - lock_last_seen_t) >= self.LOST_EARLY_SWITCH_S):
            last_w = float(self._lock_dims[0]) if self._lock_dims is not None else 0.0
            cands_e = []
            for t in visible:
                if not t.hit_now or int(t.hits) < self.LOST_EARLY_MIN_HITS:
                    continue
                cw, car = self._face_dims(t.det)
                if cw < self.LOST_EARLY_MIN_W_PX or car < self.LOST_EARLY_MIN_AR:
                    continue
                if (last_w <= 0.0 or cw >= self.LOST_EARLY_W_RATIO * last_w
                        or (last_w < self.LOST_EARLY_NARROW_LOCK_W and cw >= self.LOST_EARLY_WIDE_CAND_W)):
                    cands_e.append(t)
            if cands_e:
                cand_e = max(cands_e, key=lambda t: (self._face_dims(t.det)[1], t.area, t.conf, -t.tid))
                self.locked_id = cand_e.tid
                self.switched = True
                self.switched_after_grace = False
                self.switched_upgrade = True
                self._lock_since = now
                self._adopt(cand_e, now)
                self._upg_reset()
                selected = cand_e.det
        if self.switched:
            if prev_locked_id_entry is None and not self.switched_after_grace:
                self._init_fast_until = float(now) + float(self.FACE_INIT_FAST_S)
                self._init_first_tid = self.locked_id
            else:
                self._init_fast_until = -1e9
        return selected, visible, self.locked_id

    def lock_visible(self, now: float) -> bool:
        tr = next((t for t in self.tracks if t.tid == self.locked_id), None)
        return bool(tr and tr.hit_now)
