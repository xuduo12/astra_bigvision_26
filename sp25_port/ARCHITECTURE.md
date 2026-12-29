# sp25_port 最终架构（推倒重来版 v1）

> 日期 2026-12-28。用户决策：**如果必要，把原来的方案全部扔掉，用同济 + 南理的方案**；这一版要直接解决问题。
> 结论：**预测/估计/选板/门控整条链全部换掉**；`model_spin` + `ag_pred` + `servo_lead` + `motion_pred` + KF smoother/governor/center_pid 的预测相关部分全部**不再使用**；本地只保留"输入输出与安全"这类不涉及预测的硬件事务。

---

## 1. 扔掉的（旧栈）

| 旧组件 | 处理 | 原因（复盘文档 §3） |
|---|---|---|
| `_OrbitEKF11`（改参数版） | **废弃** | 观测残差砍成 2 维、Q_ww 小 4000×、4° 截断/半径夹逼 |
| `_choose_slot`（80°/75° 窗、`sel_min_hold 0.2 s`、stick、reanchor） | **废弃** | 5 rad/s 下 0.2 s 保持=57° 相位，启动/换板必慢 |
| `lead()` 的 OLS（0.14 s）+ 周期复现查表 + 限幅 + `replay_muzzle_bdeg`/`yaw_bias` | **废弃** | 稳态可用、启动/换向/平移+旋转结构性错误；一堆场景常数 |
| `ms_replay_*`（周期表 `_pr_*`、`_v3_*` 分支） | **废弃** | 同上；且 `phys_spin_active` 依赖 simfire 真值 `wb_sync` |
| `ag_pred`（`AntiGyroMoveOverlayPredictor`）、`servo_lead_pred`、`motion_pred`（`pred.spin_on/move_on`、`ag_mode`） | **废弃** | 显式状态分类在 trace 里翻转 30+ 次/9 s；`aim=base+move+gyro` 分解式假设不成立 |
| `smoother`/`pitch_sm`（KF）、`governor`、`center_pid` 的额外平滑层 | **废弃（预测链内）** | 吃掉相位提前量；执行前馈另见 §3.6 |
| `c_f1` 固定角度门控（0.8°/0.3°/0.5°、dwell、rearm 判定逻辑中的"角度门"） | **替换** | 用南理几何容差门 + 窗口/预瞄/退化；**电控安全闭锁（bit1 推弹、最小脉宽、再武装、simfire 恒 fire=False）保留** |
| `_WindowBOpportunitySync`/`wb_*` | 只留作评估工具 | 调试用真值设施，不进控制链 |

保留的本地件（都不做预测）：
- 相机/串口 14B 帧、绝对角累加器与限速（`AbsTargetAccumulator`/`delta_pacer`，需配合 §3.6 改造）；
- PnP + 法向角求解（`adapter.py`/`normyaw.py`：`solvePnP(IPPE)` + 0.2° 法向搜索）——作为观测适配层，产出 `ArmorObs`；
- 帧时间戳/age 的真实测量值（`t_cap`、`age_ms`）；
- simfire 与 trace（评估用）。

---

## 2. 新链路（每帧）

```
帧 t_cap, 编码器 state_yaw, det_list(corners/bbox/num/color)
        │
        ▼  ① 观测适配 (adapter.py + normyaw.py)
   solvePnP(IPPE, obj=[0,±W/2,±H/2], corners=[LT,RT,RB,LB])
   pg = R_c2g·tvec ; world = Rz(state_yaw)·pg
   ypd = xyz2ypd(world) ; ypr0 = NormalYawOpt(corners, state_yaw)   (±85°, 0.2°, 15°)
        │  ArmorObs(name, type, priority, center, xyz, ypr=[ypr0,0,0], ypd, color)
        ▼  ② Tracker (sp25, tracker.py)
   状态机 lost/detecting(5帧)/tracking/temp_lost(15) + 11 维 Target(EKF)
   观测 4 维全量 [ypd0,ypd1,ypd2,ypr0]，R=[4e-3, 4e-3, log|Δ|+1, log(d+1)/200+0.09]
   Q: dt⁴/4·v1, dt³/2·v1, dt²·v1（v1=100, v2=400，前哨 10/0.1）
   每帧同名同型板全部 solve+update；NIS 0.711 / 40% 丢锁；r/r+l∈(0.05,0.5) 发散丢锁
        │  Target（x=[x,vx,y,vy,z,vz,a,w,r,l,h]）
        ▼  ③ 选板/瞄准点
   默认：南理窗口选板（gate.select_armor / attack_window_half，0.8/1.2 滞回、预瞄边界）
   可选：sp25 原版 choose_aim_point（60° 窗 + lock_id；x[8] 原版语义）
   退化（|w|>12 rad/s）：瞄车心 + armor_on_ray 才发弹
        ▼  ④ 弹道 & 飞行时间
   Trajectory(g=9.7833 无阻低伸) ；Aimer 迭代 ≤10 次（|Δfly|<0.001）
   或 Planner：predict(fly) → 参考轨 −0.5..+0.49 s → TinyMPC → yaw/pitch/vel/acc
        ▼  ⑤ 开火门控
   南理 ShootEvaluator：0.07 m / 0.04 m 几何容差 × cos(板朝向)，≤5 m 等效角
   + pre_aim 帧禁发（attack_preaim=False 起步；可热参）
   + 电控闭锁（bit1/最小脉宽/再武装，原样）
        ▼  ⑥ 下发
   位置：yaw/pitch 直接 200 Hz 下发（先去 KF/center_pid 低通）
   前馈：Plan.yaw_vel/pitch_vel/yaw_acc（若协议可扩）；否则由 100 Hz 轨迹差分生成内部 ff_rate
```

时间基准只有一条：`t_pred = t_cap_exposure + age(now−stamp) + delay`（`delay` 单一热参，默认 0）。

---

## 3. 两校优点的取舍（为什么这样拼）

| 模块 | 取自 | 取的理由 | 不取的部分 |
|---|---|---|---|
| 11 维 EKF（ypd+法向 4 维全量、Q dt 幂次、R 自适应、NIS 丢锁） | 同济 sp25 | 全信息观测、机动几帧跟上、无离散状态；与已有 golden 对拍 0 误差验证 | — |
| Tracker 状态机（detecting 5 帧 / temp_lost 15 帧 / dt>0.1 丢锁） | 同济 sp25 | 简单、已验证可用（trace 首跑即锁） | 前哨/全向重载、平衡 2 板分支（保留代码不启用也行） |
| 弹道 + 飞行时间迭代 | 同济 sp25 | trace 实测 `yaw_tof_ms` 与无阻 `Trajectory(15.5)` 中位差 1.2 ms → 无阻足够 | `Planner` 可选（评估执行前馈时启用） |
| 选板窗口/滞回/预瞄、动态窗口、退化模式 | 南理 RM2026 | 依据 `|w|` 与云台实测能力算窗；滞回 0.8/1.2 + 预瞄边界解决换板抖动；超高速退化有兜底 | 像素级 2D EKF（需要 249 fps 与亚像素角点；我们 130 fps、PnP 已 0.06 px 级，先不上；留作后续 A/B） |
| 开火门控几何容差 | 南理 RM2026 | 7 cm/4 cm 是板半宽/半高，按距离/朝向自动缩放；>5 m 等效角 | `attack_preaim=true`（先把预瞄帧当禁发，稳了再开） |
| 云台能力自标定 | 南理 RM2026 | 运行期实测 max vel/acc，喂动态窗口 | — |

---

## 4. 最终 trace 证据（`python -m sp25_port.replay`，结果存 `results_final.txt`）

配置：`sp25_port/tuned.py`（EKF V2=150；R_YAW=7e-2 + 低速增益调度 R_YAW_SLOW=4e-3/W_SPLIT=0.5；R_ARMOR_BASE=0.5；R_DIST_A=0, R_DIST_B=1.0；`aim_mode="njust"`；delay=0；yaw_offset=0）。
真值：bbox 中心像素反算世界方位（与 PnP 方位差 std≈0.01°），相邻帧插值；误差=命令方位 vs 该命令预期弹着时刻（t+age+fly_time）最近真实板的方位。

| trace | 窗口 | 新链路 中位 / p90 (<1.2°) | 旧 `tx_yaw` 中位 / p90 (<1.2°) |
|---|---|---|---|
| 064400 | all (n≈2230) | **0.55 / 1.70 (78%)** | 1.67 / 2.72 (31%) |
| 064400 | spin 3+ (稳态, n≈2028) | **0.52 / 1.50 (82%)** | 1.68 / 2.67 (31%) |
| 064400 | spin_start 0–0.3 s | 1.89 / 4.08 (30%) | **0.58 / 3.20 (71%)** |
| 064400 | spin_start 0.3–0.8 s | 1.87 / 3.57 (31%) | 2.28 / 2.66 (10%) |
| 064400 | spin_start 0.8–3 s | 1.39 / 3.15 (44%) | 1.40 / 2.25 (43%) |
| 064452 | all (n≈2044) | **0.83 / 2.56 (67%)** | 1.07 / 3.64 (56%) |
| 064452 | spin 3+ (稳态, n≈1660) | **0.80 / 2.51 (68%)** | 1.13 / 3.74 (53%) |
| 064452 | spin_start 0–0.3 s | 2.63 / 3.58 (12%) | **0.97 / 5.69 (56%)** |
| 064452 | spin_start 0.3–0.8 s | 1.47 / 3.26 (38%) | 1.88 / 5.45 (25%) |
| 064452 | spin_start 0.8–3 s | **0.84 / 1.71 (73%)** | 1.45 / 3.28 (43%) |
| 064452 | before spin (静态段) | 0.92 / 2.74 (64%) | **0.45 / 2.08 (82%)** |

- **调参过程**：从 sp25 原版（`R_YAW=4e-3, V2=400`）→ 1.83/2.87 & 1.46/3.03；把 `R_YAW` 放大（弱信任 yaw 观测，抑制 PnP 方位噪声/槽位误配）、`V2` 收到 150、`R_ARMOR_BASE` 放大（弱信任法向 yaw，抑制平面前视镜面歧义）、以及 |w|<0.5 rad/s 时切回小 `R_YAW`（静止锁得准）→ 0.55/1.70 & 0.83/2.56。
- **仍弱的一环**：`spin_start 0–0.3 s` 两段都差于旧版。原因（逐帧看过）：目标在 spin-up 阶段 w 快速爬升，新 EKF（弱 yaw 观测）把 w 估高、提前把瞄准点推到下一块板；旧 `model_spin`（v2=0.1 几乎冻结 w）反而停在原板，恰好对上该段的慢加速。后续可做：w 变化率受限/双模型（静止+旋转）或按加速度门控 `V2`——先保留这份干净的 sp25/NJUST 链路，不再加手写偏置。

## 5. 复现命令

```bash
cd F:/astra/code/6/gimbal/sp25_port
python -m sp25_port.test_golden      # math / Planner golden / Target 自检 / gate 单测
python -m sp25_port.replay           # trace 离线回放对照（见上）
```

## 6. 下一步（按顺序）

1. **回放口径升级**：真值改成"整车圆周轨道拟合 + 相位"（用全部 PnP 位置拟合 `center, r, w, phase`），消除"最近帧"网格噪声；按 spin 启动 0–0.3/0.3–0.8/0.8–3 s 分段出指标。
2. **接 NJUST 门控**：`gate.attack_window_half + select_armor` 进 pipeline（`aim_mode="njust"` vs `"sp25"` 开关对比）；`ShootEvaluator` + pre_aim 禁发 + degraded 走一遍回放，算发弹时机与误差门通过率。
3. **接 Planner**：Planner/TinyMPC 输出 100 Hz 轨迹与 vel/acc，离线对照 `Aimer` 的 yaw/pitch；决定执行层用"位置 + 前馈"还是纯位置。
4. **标定单一时间常数**：`delay` 在 [0, 0.10] s 扫最优（只一个参数）；`yaw_offset` 用静态/移动段拟合一个安装偏置（单值，不做场景常数）。
5. 接回 `live_simfire_best`（另开文件 `sp25_runner.py`，不动原文件）→ simfire 闭环 → 实车。
