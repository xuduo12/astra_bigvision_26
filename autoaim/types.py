from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    stamp: float                 # 帧交付主机时刻（get_image+convert 完成；主机单调时钟秒）
    t_exp: float = 0.0           # 曝光时刻（= stamp；保留三时间戳语义）
    t_recv: float = 0.0          # 主机收到帧时刻
    t_capture: float = 0.0       # 曝光中点估计（真机 = 帧到达 − 曝光/2；合成/视频源 = stamp）
    exposure_s: float = 0.0      # 本帧曝光时长 s（0 = 未知/非相机源）
    origin: tuple[float, float] = (0.0, 0.0)  # 本帧图像左上角在整幅传感器图中的坐标（ROI 裁剪时=裁剪偏移，整幅=0）

    def __post_init__(self):
        if self.t_exp == 0.0:
            self.t_exp = self.stamp
        if self.t_recv == 0.0:
            self.t_recv = self.stamp
        if self.t_capture == 0.0:
            self.t_capture = self.stamp


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]   # x,y,w,h
    conf: float
    cls: int = -1
    corners: Optional[np.ndarray] = None      # 4x2, 顺时针：p0=右上,p1=左上,p2=左下,p3=右下
    stamp: float = 0.0
    t_proc: float = 0.0                        # 推理完成时刻
    target_id: int = -1                        # 实体/航迹 ID（-1=未关联）
    color: str = "unknown"                     # red|blue|unknown（由 cls 映射，仅供日志/软判据）
    num: str = "unknown"                       # 装甲编号（cls%9 映射）

    @property
    def center(self):
        x, y, w, h = self.bbox
        return x + w / 2, y + h / 2


@dataclass
class Pose:
    valid: bool = False
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    distance_m: float = 0.0
    reproj_px: float = 0.0
    stamp: float = 0.0
    quality: str = "none"        # pnp | pnp_lowq | bbox_fallback | rejected_quad | rejected_rms | none
    t_proc: float = 0.0          # 解算完成时刻
    reject_reason: str = ""
    target_id: int = -1
    color: str = "unknown"
    num: str = "unknown"


@dataclass
class GimbalState:
    valid: bool = False
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    status: int = 0
    fault: int = 0
    mcu_ms: int = 0
    stamp: float = 0.0
    t_recv: float = 0.0
    mcu_ms_unwrapped: int = 0    # u16 回绕展开后的毫秒
    clock_rms_ms: float = 0.0    # 主机↔MCU 偏移残差 RMS
    seq: int = 0

    @property
    def ready(self):
        return self.valid and (self.status & 1) and self.fault == 0

    @property
    def firing(self):
        return bool(self.status & 2)


@dataclass
class AimCommand:
    yaw_deg: float
    pitch_deg: float
    fire: bool = False
    flags: int = 0
    plate_index: int = -1      # 选板：>=0 时指定打第几块板（多板小陀螺）；-1 = 由引擎取当前最正对可见板


@dataclass
class Aim:
    valid: bool = False
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    distance_m: float = 0.0
    flight_s: float = 0.0
    lead_yaw: float = 0.0
    ballistic_pitch: float = 0.0
    t_lead_s: float = 0.0        # 完整提前时间 = pre_fire + launch_delay + flight
    lead_distance_m: float = 0.0 # 提前点距离（参与 pitch 重算）
    motion_model: str = "cv"     # 运动模型标识（随位姿/指令下发日志）
    iterations: int = 0          # 不动点迭代次数（收敛判据 <=5 / 0.5 ms）
    converged: bool = False
    yaw_sigma_deg: float = 0.0   # 预测不确定度（来自 KF 协方差）


@dataclass
class TraceRow:
    t: float
    state_yaw: float
    state_pitch: float
    aim_yaw: float
    aim_pitch: float
    err: float
    aligned: bool
    distance: float
    conf: float
    heat: float
    fire: bool
    reason: str
    shots: int
    corr_yaw: float = 0.0
    corr_pitch: float = 0.0
    v0_est: float = 16.0
    first_ready: bool = True
    track_valid: bool = False
    # 2026-12-17 新增（均带默认值，兼容旧日志读取）
    t_lead_s: float = 0.0
    lead_distance_m: float = 0.0
    motion_model: str = "cv"
    pnp_rms_px: float = 0.0
    pnp_quality: str = "none"
    target_id: int = -1
    n_targets: int = 0
    latency_ms: float = 0.0
    frame_age_ms: float = 0.0
    clock_rms_ms: float = 0.0
    launches: int = 0
    settle_frames: int = 0
