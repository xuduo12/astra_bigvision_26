"""trace 离线调参得到的最终配置（2026-12-28）。

按 "064400 调参 / 064452 验证" 的思路，两条 trace + pixel/PnP 两套真值一致选出的配置：
  - EKF: V1=100, V2=150（角速度过程噪声，默认 400 → 降低，稳态更稳）
  - 量测 R: R_YAW=7e-2 + 低速增益调度 R_YAW_SLOW=4e-3（|w|<0.5 rad/s 时更信 yaw 观测，静止锁得准）
            R_ARMOR_BASE=0.5（对法向 yaw 弱信任，抑制平面前视镜面歧义）
            R_DIST_A=0, R_DIST_B=1.0（距离方差不随 |Δ| 变，等价标准差 1 m，与 PnP 深度噪声匹配）
  - 选板/瞄准: NJUST 动态窗口 + 0.8/1.2 滞回 + 预瞄边界（aim_mode="njust"）
  - 时间: 单参数 delay_s=0（t_pred = t_cap + age + fly_time）
  - 偏置: yaw_offset_deg=0（实测 signed bias 仅 +0.06°/-0.15°，不引入场景常数）

对应结果（pixel 真值，|err| 中位/p90，<1.2° 占比）：
  064400: 0.55 / 1.70 (78%)   vs 旧 trace tx_yaw 1.67 / 2.72 (31%)
  064452: 0.83 / 2.56 (67%)   vs 旧 trace tx_yaw 1.07 / 3.64 (56%)
"""
from __future__ import annotations

from .target import Target

TUNED = {
    "V1": 100.0,
    "V2": 150.0,
    "R_YAW": 7e-2,
    "R_YAW_SLOW": 4e-3,
    "W_SPLIT": 0.5,
    "R_PITCH": 4e-3,
    "R_DIST_A": 0.0,
    "R_DIST_B": 1.0,
    "R_ARMOR_LOG": 1.0 / 200.0,
    "R_ARMOR_BASE": 0.5,
}

# sp25 原版（standard3）默认，用于 golden 与对照
STANDARD = {
    "V1": 100.0, "V2": 400.0,
    "R_YAW": 4e-3, "R_YAW_SLOW": None, "W_SPLIT": 1.0,
    "R_PITCH": 4e-3, "R_DIST_A": 1.0, "R_DIST_B": 1.0,
    "R_ARMOR_LOG": 1.0 / 200.0, "R_ARMOR_BASE": 9e-2,
}


def apply(profile: str = "tuned"):
    vals = TUNED if profile == "tuned" else STANDARD
    for k, v in vals.items():
        setattr(Target, k, v)
    return vals
