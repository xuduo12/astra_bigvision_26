# sp25_port —— 同济 sp_vision_25 自瞄预测/规划链路的 Python 移植（+ 南理 RM2026 门控思想）

> 设计/对照依据：`../backup/20261228_vision_full/sp25_port_notes/`
> - `PORT_MAP.md`：同济全链路逐行对照（模块映射、参数、公式、坑）
> - `NJUST_RM2026_vs_SP25_对比.md`：同济 × 南理 RM2026 × 本地，按 **开火门控 / 移动预测 / 反小陀螺 / 状态识别与耦合** 四维对比
> - `golden_planner_offline.json`：Planner/TinyMPC 6 步离线黄金基准

## 模块

| 模块 | 对应同济源码 | 说明 |
|---|---|---|
| `sp25_port/math_tools.py` | `tools/math_tools.cpp` | `limit_rad`（while 版，−π→+π）、`xyz2ypd(_jacobian)`、`ypd2xyz`、`rotation_matrix`、`eulers`（quaternion_to_euler 逐行）、`get_abs_angle`、`limit_min_max` |
| `sp25_port/trajectory.py` | `tools/trajectory.cpp` | 无阻低伸弹道（g=9.7833） |
| `sp25_port/types.py` | `tasks_auto_aim_armor.hpp` | 枚举 + `ArmorObs` |
| `sp25_port/ekf.py` | `tools_extended_kalman_filter.cpp` | 逐行：Joseph 更新、残差用后验 x 重算、NIS/NEES 0.711、`recent_nis_failures` 初值 `[0]` |
| `sp25_port/target.py` | `tasks_auto_aim_target.cpp` | 11 维 Target（含 `TargetSynthetic` 测试构造） |
| `sp25_port/tracker.py` | `tasks_auto_aim_tracker.cpp`（单相机重载） | 状态机 lost/detecting/tracking/temp_lost + 图像中心 (320,320) |
| `sp25_port/aimer.py` | `tasks_auto_aim_aimer.cpp` | `aim()`（to_now、≤10 次飞行时间迭代）+ `choose_aim_point`（保留 `x[8]` 原版语义，`use_true_spin_branch` 开关） |
| `sp25_port/tinympc.py` | `tiny_api.cpp` + `admm.cpp` | 仅 bound 分支；workspace 跨调用保持 |
| `sp25_port/planner.py` | `tasks_auto_aim_planner_planner.cpp` | `plan(Target)` 按值、`plan_optional` 先 predict 再 copy；`aim` 用水平最近槽 |
| `sp25_port/shooter.py` | `tasks_auto_aim_shooter.cpp` | 3°/2° 容差 + 命令稳定 + 云台到位；`last_command` 每次刷新 |
| `sp25_port/gate.py` | 南理 `shoot_evaluator.cpp` / `fire_control.cpp` / `component.cpp` | **补充**：`ShootEvaluator`（7 cm/4 cm 几何容差 × cos 板朝向、≤5 m 截断）、`attack_window_half`（锯齿波动态窗口）、`select_armor`（0.8/1.2 滞回 + 预瞄边界）、`boundary_point`、`armor_on_ray`（退化发弹）、`GimbalCapabilityTracker` |

## 自检（黄金对拍）

在 `F:/astra/code/6/gimbal/sp25_port` 下：

```bash
python -m sp25_port.test_golden
```

当前输出：

```
[ok] math_tools  eulers roundtrip / limit_rad / Trajectory(15.5,3.1,0.35): fly=203.14ms pitch=10.094deg
[ok] planner golden 6 steps  max_err=0.00e+00  riccati_iters=29  iters=10/10 solved=0/0
[ok] target/tracker self-test  state=tracking updates=598 jumped=True switches=595  center=(2.995,-0.003,0.200) w=4.961 r=0.201
[ok] choose_aim_point: True [2.843, 0.129, 0.2, -0.715]
[ok] vs sp25_target_ref.py  frames=300  max|Δx|=0.00e+00
[ok] gate  ShootEvaluator(front/side cos-scaling)  attack_window_half: w=4 -> 35.3deg, w=5 -> 33.1deg, w>12 -> degraded
[ok] gate  select_armor hysteresis / pre_aim boundary / armor_on_ray / capability tracker
ALL OK
```

## 新增模块（2026-12-28 晚）

| 模块 | 说明 |
|---|---|
| `adapter.py` | trace → `ArmorObs`（PnP IPPE + 世界系转换，已对齐 `ext.pose`：距离误差均值 1.5 mm） |
| `normyaw.py` | 法向 yaw 搜索（±85°, 0.2°, 15° 板倾角；与本地 `_NormalYawOpt` 数值一致） |
| `pipeline.py` | 每帧全链路：Tracker(sp25) → 选板(`njust`/`sp25`/`nearest`) → 弹道迭代 → Aim；含南理动态窗口/滞回/预瞄/退化/几何门控 |
| `gate.py` | 南理 `ShootEvaluator`、`attack_window_half`、`select_armor`、`boundary_point`、`armor_on_ray`、`GimbalCapabilityTracker` |
| `tuned.py` | 最终调参配置（`TUNED`）与 sp25 原版（`STANDARD`） |
| `evalkit.py` | 离线评估：pixel/PnP 真值表、相邻帧插值、分段窗口、指标 |
| `run_tuning.py` | 调参/对照脚本（baseline / delay / offset 等模式） |
| `replay.py` | 最终回放评估（`python -m sp25_port.replay`，结果见 `results_final.txt`） |
| `njust_model.py` | 南理 rmcs_auto_aim_v2（commit 4f434095）RobotModel 11 维像素 EKF + FireController 的逐行 Python 复刻（对照用） |
| `njust_replay.py` | 南理整链在 trace 上的回放（`python -m sp25_port.njust_replay`）；对照 sp25 调优版 / 旧 tx_yaw |
| `ARCHITECTURE.md` | 推倒重来的架构决策、丢弃清单、最终数据、下一步 |

## 还没做（下一步）

1. `Planner/TinyMPC` 接入 `pipeline`（用于执行层 vel/acc 前馈，或 100 Hz 轨迹下发）；
2. 闭环仿真（含云台一阶/限速响应）验证"预测→执行"整链，以及开火门控（`ShootEvaluator`+preaim）命中率；
3. 接回 `live_simfire_best.py`（另开 `sp25_runner.py`，不动原文件）与桌面「完整形态自瞄」——本地缺 15 个视觉模块且远端未恢复。
