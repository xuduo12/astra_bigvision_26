"""检测/曝光/延迟模型（联盟赛仿真用；接口冻结见 docs/plan/LEAGUE_SIM_SPEC_20261221.md §3）。

定位：仿真里**不渲染图像**，而是用"几何真值 + 实测标定的概率/噪声模型"产生检测结果。
本文件参数由 tools/fit_detection_model.py 用 4 组实测日志标定，标定报告见
docs/analysis/league/DETECTION_MODEL_CALIBRATION.md，机读参数见
docs/analysis/league/detection_model_params.json。

语义（重要）：p_det 是**目标在视场内时的单帧检出概率**，不含"脱视/捕获丢失"。
4 组实测的端到端 hit%（static 100%、highfps 64%、balanced 30%、dynamic 10%）里包含了
目标离开视场与失锁后重捕的损失；那部分由仿真引擎的视场几何/云台延迟负责复现，
不能再压进 p_det（否则双重惩罚）。标定只使用"目标在视场内"的秒段。

物理形式（保持，不允许退化成纯查表）：
  blur_px ≈ fx * v_perp * T_exp / d + fx * (W/2) * omega * T_exp / d
  p_det  = sigmoid(a0 + a1*(blur_cap - blur_px/plate_w_px) + a2*bright_term)
  sigma_corner_px = min(sigma_px_max, c0 + c1 * blur_px / plate_w_px)
  t_infer = t_infer_s（NUC 现状 55 ms）+ |N(0, jitter_s)|（只增不减，模拟排队抖动）

标定结果（2026-12-22，fit_detection_model.py，4 组 1 Hz 日志）：
  a0=+0.3116  a1=6.5076  blur_cap=0.9527  a2=+0.0827
  -> 正常亮度下 p≈0.5 的点在 blur_ratio≈1.00（曝光内模糊≈一个板宽）；
     blur_ratio=0.45 时 p≈0.97；20 ms 无补光（mean≈30）在视场内实测仍有 0.97–1.00，
     亮度项权重小（a2 的 10/90 分位 [0.00, 0.19]，见报告：亮度与运动/距离共变，弱识别）。
  c0=0.102 px（2×trace 的 PnP 重投影残差中位），c1=1.498（blur_ratio=1 时 σ≈1.6 px，【推断】）
  t_infer=0.055 s（handoff 实测 NUC ONNX 单帧 ~55 ms），jitter=0.009 s（trace frame_age p90-中位）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FrameGeom:
    """一帧图像对应的真值几何（相机系，单位：像素 / m / m·s^-1）。

    注意 v_perp_mps 的语义是**目标相对云台**的垂直视线速度（仿真直接给真值）；
    omega_radps 是板绕自身/机器人 z 轴的旋转角速度；yaw_rate_dps 预留给后续
    "云台自身运动带来的相对模糊"扩展，当前 v_perp 已按相对量定义，故本模型不使用它。
    """
    corners_px: np.ndarray                 # (4,2) 曝光中心时刻的板四角投影（无噪声、无模糊）
    distance_m: float
    plate_w_px: float
    plate_h_px: float
    v_perp_mps: float = 0.0                # 目标相对云台的垂直视线速度（m/s）
    omega_radps: float = 0.0               # 板绕自身/机器人 z 轴角速度（rad/s）
    mean: float = 160.0                    # 画面均值 0–255
    exposure_s: float = 0.08
    fx: float = 1301.3619
    yaw_rate_dps: float = 0.0              # 云台自身角速度（预留；当前未使用）


@dataclass
class DetectionOutcome:
    p_det: float = 1.0
    corner_sigma_px: float = 0.0
    blur_px: float = 0.0
    t_infer_s: float = 0.0
    jitter_s: float = 0.0
    brightness_penalty: float = 0.0


@dataclass
class DetectionModelParams:
    """默认值 = tools/fit_detection_model.py 对 4 组实测日志的标定结果（2026-12-22）。

    重新标定后跑 tools/fit_detection_model.py，把 --json 里的 params 原样抄进来，
    并同步 tests/test_detection_model.py 的对比目标值（防止"报告一套、代码一套"）。
    """
    # 模糊项：p_det = sigmoid(a0 + a1*(blur_cap - blur_ratio) + a2*bright_term)
    a0: float = 0.3116           # 标定偏移；正常亮度下 p≈0.5 位于 blur_ratio≈1.00
    a1: float = 6.5076           # 模糊灵敏度（blur_ratio 每增加 0.1，logit 下降 0.65）
    blur_cap: float = 0.9527     # 曲线参考点（≈一个板宽的曝光内模糊）；不是 p=0.5 点本身
    a2: float = 0.0827           # 亮度项权重；实测 20ms 无补光在视场内仍 0.97–1.00，故很小
    # 亮度项：mean=40 以下线性到 -1，160 以上为 0（与标定工具的 BRIGHT_LO/HI 一致；
    # 注意原来的 bright_lo=60 会让"极暗 ×0.2"在 mean≈30 的 20ms 组误触发，标定后定为 40）
    bright_lo: float = 40.0
    bright_hi: float = 160.0
    # 角点噪声（px）：sigma = min(sigma_px_max, c0 + c1*blur_ratio)
    c0: float = 0.102            # 【实测/推断】2×follow/auto_trace 的 PnP 重投影残差中位 0.051px
    c1: float = 1.498            # 【推断】blur_ratio=1 时 σ≈1.6px（无高模糊实测，待核）
    # 推理延迟：NUC 现状
    t_infer_s: float = 0.055     # 【实测】handoff：NUC ONNX 单帧 ~55ms（本机 43ms 不用于比赛）
    jitter_s: float = 0.009      # 【推断】trace frame_age p90-中位 ≈11ms → σ≈9ms
    # 量化
    sigma_px_max: float = 6.0


def default_params() -> DetectionModelParams:
    return DetectionModelParams()


class DetectionModel:
    """确定性（给定 rng）的检测模型；不依赖图像。"""

    def __init__(self, params: DetectionModelParams | None = None):
        self.p = params or default_params()

    # ---- 物理量 -----------------------------------------------------------
    def blur_px(self, g: FrameGeom) -> float:
        p = self.p
        motion = abs(g.v_perp_mps) * g.exposure_s
        rot = (g.plate_w_px / max(g.fx, 1e-9) * g.distance_m / 2.0) * abs(g.omega_radps) * g.exposure_s
        return float(g.fx * (motion + rot) / max(g.distance_m, 0.2))

    def brightness_term(self, mean: float) -> float:
        p = self.p
        if mean >= p.bright_hi:
            return 0.0
        if mean <= p.bright_lo:
            return -1.0
        return -float((p.bright_hi - mean) / (p.bright_hi - p.bright_lo))

    # ---- 主接口 -----------------------------------------------------------
    def predict(self, g: FrameGeom, rng: np.random.Generator | None = None) -> DetectionOutcome:
        p = self.p
        blur = self.blur_px(g)
        ratio = blur / max(g.plate_w_px, 1e-6)
        b = self.brightness_term(g.mean)
        z = p.a0 + p.a1 * (p.blur_cap - ratio) + p.a2 * b
        p_det = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
        if g.mean < p.bright_lo - 20:
            # 2026-12-22 真机 trace 再标定（dark ramp）：原实现在 mean<=20 硬乘 0.2，
            # 但当天 19:42 trace（mean 17.6、3.8 m 静止小装甲）在视场检出率约 0.78；
            # 改为从 mean=2→0.2 线性升到 mean=22→1.0（连续、保留单调性；mean>=22 不受影响）。
            dark_scale = min(1.0, max(0.2, (float(g.mean) - 2.0) / 20.0))
            p_det *= dark_scale
        sigma = min(p.sigma_px_max, p.c0 + p.c1 * ratio)
        rng = rng or np.random.default_rng(0)
        jitter = abs(float(rng.normal(0.0, p.jitter_s)))
        return DetectionOutcome(p_det=float(max(0.0, min(1.0, p_det))),
                                corner_sigma_px=float(sigma), blur_px=float(blur),
                                t_infer_s=float(p.t_infer_s), jitter_s=jitter,
                                brightness_penalty=float(b))

    def sample_detected(self, g: FrameGeom, rng) -> tuple[bool, np.ndarray]:
        """返回 (是否检出, 带噪声的四角像素)；未检出时角点为 None 占位。"""
        out = self.predict(g, rng)
        ok = bool(rng.random() < out.p_det)
        if not ok:
            return False, np.zeros((4, 2), np.float32)
        noisy = np.asarray(g.corners_px, np.float32) + \
            rng.normal(0.0, out.corner_sigma_px, (4, 2)).astype(np.float32)
        return True, noisy.astype(np.float32)