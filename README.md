# Astra / 重装机器人视觉自瞄系统（autoaim_competition）

> 本 README 以仓库当前代码（`autoaim/*.py`、`config/*.yaml`、`scripts/*`、`tests/*`）为准逐项核对编写，不沿用旧文档中已失效的描述。
> 旧版 README 已原样保留在 `docs/README_old_20261229.md`；与本文件冲突处，以本文件与当前代码为准。

---

## 1. 项目定位

上位机视觉自瞄系统（NUC / Linux 主机侧），运行于重装机器人（RoboMaster 英雄/重装平台）与 C 板（STM32，Astra v1.3 固件）之间：

```
大恒相机 MER-139-210U3C（1280×1024 彩色 Bayer，640×640 ROI，USB3）
   │  Frame(image, stamp, t_capture, exposure_s, origin)
   ▼
检测器（rm4pt ONNX / TensorRT engine / threshold 回退）
   │  Detection(bbox, conf, corners×4, color, num)
   ▼
TargetLock 多目标粘滞锁定 + ROI 跟踪
   ▼
PnP（SOLVEPNP_IPPE，编码器坐标系）→ Pose(yaw_deg, pitch_deg, distance_m, valid, reproj_px)
   ▼
TrackGovernor（TRACK / COAST / LOST）+ 运动预测（motion_prediction / prediction_core / model_spin / cyclic_path）
   ▼
yaw_filter（CV 卡尔曼 / alpha-beta）+ 中心视觉伺服（像素误差 P+D + 预测绝对目标直控）
   ▼
DeltaPacer 独立定拍线程（默认 200 Hz）→ AbsTargetAccumulator（预同步 / 出口硬限速 / 安全断言）
   ▼
SerialLink 115200 8N1 → 下行 0x01 目标帧（v13，14B，弧度×1e-4）
   ▲ 上行 0x81 状态帧（编码器角 + status/fault/mcu_ms）
   └── SerialLink 解析 → GimbalState(t_recv, valid, yaw_deg, pitch_deg, status, fault, firing)
```

核心设计要点：

1. **视觉帧率与下发节拍分离**：视觉帧（约 65–130 fps，由曝光/增益/帧率参数决定）只负责解算并更新目标；串口发送由 `DeltaPacer` 独立线程按固定节拍（`--center-send-hz`，默认 200 Hz）执行，视觉抖动不直接改变发送节拍。
2. **绝对角语义（当前实机）**：`config/competition_live.yaml` 为 `serial.angle_mode: abs`、`angle_unit: rad`，下行帧直接携带绝对目标角（rad×1e-4）；主机侧由 `AbsTargetAccumulator` 维护累计目标，出口统一硬限速（yaw 0.5 rad/s、pitch 1.0 rad/s）。
3. **安全边界**：默认配置 `fire.enabled: false`；离线全链路入口（`autoaim.main` / `scripts/field_test.py`）需显式 `--fire --armed` 才允许进入 `FireGate`；**在线跟随主入口 `autoaim/live_simfire_best.py` 内含视觉判定的发弹位（`cs_fire`），是否实际置 1 由热调 JSON 的 `fire_enable` 控制——详见 §8 安全说明，务必阅读。**

---

## 2. 硬件与运行环境

| 项 | 值 |
|---|---|
| 目标主机 | NUC / 工控机（Ubuntu），GPU 为 NVIDIA（RTX 4060 Laptop 等，TensorRT/CUDA 可用） |
| 运行机仓库路径 | `/home/bruce/autoaim/autoaim_competition` |
| GPU 虚拟环境 | `/opt/autoaim-gpu-venv/bin/python`（onnxruntime-gpu，TRT 可用） |
| 大恒 SDK | `gxipy`（Galaxy SDK Python 绑定），仅 `camera.driver: daheng` 需要 |
| 串口 | USB-TTL（CH340 等），`/dev/serial/by-id/*` 或 `/dev/ttyUSB*`/`/dev/ttyACM*`，115200 8N1 |
| 相机 | 大恒 MER-139-210U3C，USB3，640×640 ROI（OffsetX=320, OffsetY=192） |
| 权重 | `weights/rm4pt_best.onnx`（35,656,858 B，不随仓库分发）；可选 `weights/rm4pt_best_fp16_*.engine` |
| 检测模型输出 | `[1, 25200, 49]` = bbox4 + obj1 + 4 角点(8) + 36 类 |

权重路径回退顺序（`live_simfire_best.py` / `live_simfire.py`）：

```
detector.model_path（配置值） → weights/rm4pt_best.onnx → ../../models/rm4pt/rm4pt_best.onnx
```

即配置中写 `../../models/rm4pt/rm4pt_best.onnx` 但文件不存在时，只要 `weights/rm4pt_best.onnx` 存在即可正常加载。

---

## 3. 目录结构

```
autoaim_competition/
├── README.md                        本文件
├── HANDOVER.md                      2026-12-26 交接文档（历史背景与排查记录；与代码冲突处以代码为准）
├── FIRMWARE_V1.3_COMPAT.md          电控固件 Astra-v1.3 协议兼容说明（逐字节、单位/语义迁移）
├── autoaim/                         核心 Python 包（48 个模块）
├── config/                          运行配置（YAML）+ 热调表（JSON）+ 仿真数据
├── scripts/                         启动 / 停止 / 体检 / 测试包 / 打包脚本（23 个）
├── tests/                           回归测试（19 个 test_*.py + run_all.py + assets/）
├── tools/                           离线分析、标定、仿真、TRT 构建工具（16 个）
├── docs/                            设计/标定/技术文档（含旧版 README 备份）
├── third_party/trt_py310/           py3.10 版 TensorRT Python 绑定（仅 .engine 入口使用）
└── (不随仓库) weights/              rm4pt_best.onnx / *.engine
```

---

## 4. 模块清单（`autoaim/`）

### 4.1 在线主链路

| 模块 | 职责 |
|---|---|
| `live_simfire_best.py` | **真机跟随主入口（289 KB）**：相机→检测→锁定→PnP→KF/预测→中心伺服→pacer→串口；含网页预览（`/a` `/b` `/view/c`）、trace/log、模拟发弹统计（`simfire`）、在线热调（`_OnlineTuner`）、abs 目标累计与发弹位（`cs_fire`）。`scripts/follow_test.sh` 启动的入口（经 `live_simfire_best_entry` 包装并附加原始帧录制） |
| `live_simfire_best_entry.py` | `live_simfire_best.main` + `capture_recorder.run_with_capture` 包装（源帧 + 发火事件录制，`AA_CAPTURE_DIR`/`AA_CAPTURE_SESSION` 控制） |
| `live_simfire.py` | 早期主入口（281 KB），`live_simfire_capture.py` 与 `live_simfire_engine.py` 的底层实现；串口发送位恒 `fire=False`，无 `cs_fire` 发弹位 |
| `live_simfire_engine.py` | 与 `live_simfire.py` 相同，但把 `OnnxDetector` 替换为 `engine_detector.EngineDetector`（预构建 FP16 TensorRT `.engine`） |
| `live_simfire_capture.py` | `live_simfire.main` + `capture_recorder` 包装 |
| `live_follow.py` | 实时自瞄跟随（相机流 + 检测框 + 可选串口跟随；被 `live_simfire_best.py` 复用 `TraceWriter` / `_build_trace_meta` 等） |
| `camera.py` | 相机驱动：`DahengCamera`（gxipy，Bayer→BGR 快速路径）、`OpenCVCamera`、`VideoCamera`、`SyntheticCamera`；`Frame` 含 `exposure_s`、`origin` |
| `detector.py` | `OnnxDetector`（rm4pt 49 列解析、启动硬校验、NMS、颜色/编号映射）、`ThresholdDetector` 回退、`build_detector`、`maybe_wrap_detector`（接入 `real_vision`） |
| `engine_detector.py` | `EngineDetector`：加载 `.engine`（解析顺序 `AA_TRT_ENGINE` → 以 `.engine` 结尾的 `model_path` → `weights/rm4pt_best_fp16_*.engine`） |
| `real_vision.py` | 真机视觉前端 `DeblurDetector`：曝光感知 ROI 去模糊（RL/Wiener）+ 亮度域 TLS 角点精修 + 分级开关（`enable`/`deblur`/`refine_corners`）+ 守卫与回退；关闭时零开销直通 |
| `deblur.py` | 图像域运动模糊建模 + 卷积复原（Wiener / Richardson-Lucy）+ 编码曝光/轨迹先验 + 多帧配准/光流/TPS + 曝光内 dense flow 时空反卷积（离线仿真与真实前端的共用算法库） |
| `target_lock.py` | `TargetLock`：多航迹关联、粘滞锁定、正对相机选择、漏检接续、云台平移补偿（`dx=+dyaw*px_per_deg`，`dy=-dpitch*px_per_deg`） |
| `pnp.py` | `PnPSolver`：`quad_check`（凸性/边长比/对角比/面积）+ `SOLVEPNP_IPPE` + 重投影 RMS 质量门（`rms_soft_px=1.0`、`rms_reject_px=2.0`）+ bbox 回退（仅角点缺失时） |
| `track_governor.py` | `TrackingGovernor`：TRACK / COAST / LOST 三态 + `gain_scales` 误差自适应增益 + `damping_term` |
| `yaw_filter.py` | `KalmanSmoother`（CV KF，马氏门限、跳变拒绝、限速、`lead_rate_gate`）与 `YawSmoother`（alpha-beta） |
| `command_tx.py` | `CommandSender`：非中心伺服路径的独立下发线程（帧触发/定拍、死区、限速、低通、步进限幅；`fire` 写死 False） |
| `delta_pacer.py` | `DeltaPacer`（独立定拍增量/递推下发线程，事件触发/保持/冻结）+ `AbsTargetAccumulator`（abs 绝对目标累计、预同步 `step_presync`、跟踪 `step_track`、直控 `step_to_abs`、统一硬限速 `_limit_to_ref`、安全断言 `apply_assert`、`commit` 仅写成功记账） |
| `serial_link.py` | `SerialLink`：串口读线程、状态帧插值 `state_at` / `state_linear_at`、`send`（abs/delta 换算、SEQ 仅写成功后提交、CH340 断线重连）、`send_delta`、`dry_run` 虚拟 MCU |
| `motion_prediction.py` | 靶机运动预测：旋转（`SpinPredictor` 正弦相位拟合）/ 移动（`MovePredictor` 中心漂移 CV）分离、`MotionPredictor`、`YawLeadPredictor`、`AntiGyroMoveOverlayPredictor`、`ServoLeadPredictor`、`bullet_tof_s` |
| `prediction_core.py` | 预测器底层追踪器（从 `motion_prediction.py` 拆分，2026-12-26） |
| `model_spin.py` | `ModelSpinPlanner`（`mode='model_spin'`）：整机 11D 轨道 EKF + 多槽位板心外推 + 槽位朝向选择 |
| `cyclic_path.py` | `CyclicPathPlanner`：相位折叠三阶傅里叶横向周期路径（纯旋转专用，速度上限投影 ≤ 25°/s） |
| `conveyor_meta.py` | `MetaSpinPlanner`（`mode='meta_spin'`）：`ModelSpinPlanner` 与纯位置周期预测器的在线误差门控切换（目前仅 `live_simfire.py` 接入） |
| `exposure_sync.py` | `ExposureLagCalibrator`：曝光时刻—编码器查询在线对齐自校准 |
| `exposure_calib.py` | 启动前自动曝光标定（按画面平均亮度迭代曝光时间） |
| `capture_recorder.py` | 源帧 JPEG + 逐帧时间戳 + C 板发火事件录制（`AA_CAPTURE_DIR`/`AA_CAPTURE_SESSION`） |
| `armor_art.py` | 写实装甲板程序化贴图与透视绘制（离线/可视化用） |
| `live_timeline.py` | 网页预览窗口 C 的实时跟随时序线（纯 Pillow） |
| `types.py` | 数据类：`Frame`、`Detection`、`Pose`、`GimbalState`、`AimCommand`、`Aim`、`TraceRow` |

### 4.2 离线 / 仿真 / 测试支撑链路（`autoaim.main`、`pipeline`、`tests`、`tools`）

| 模块 | 职责 |
|---|---|
| `main.py` | 离线/台架入口（`python -m autoaim.main --config ... --seconds ... [--fire --armed] [--mode auto|follow]`） |
| `pipeline.py` | `Pipeline`：100 Hz 闭环控制环（相机→检测→PnP→预测→`Planner`→`FireGate`→串口）+ `events.jsonl` + 逐发台账 |
| `ballistics.py` | `Ballistics`：RK4 3D 质点弹道 + 阻力 + 二分求发射角（带缓存），`pre_fire_s` 提前账本 |
| `ballistics_sim.py` | 逼真弹道仿真：v0/延迟/瞄准散布/指令量化/风 → `ShotRecord` + 台账 + 散布统计 |
| `predictor.py` | CV 卡尔曼 `Tracker` + 实体层 `EntityTracker` + 提前量不动点迭代 `Predictor` |
| `planner.py` | 首发就绪门 + 偏差/v0 在线估计 + 3 发 DP |
| `safety.py` | `FireGate`：多道锁 + 热量模型（10 Hz 量化冷却）+ 供电互锁；`gate_mode: firmware|hit_window` |
| `trajectory.py` | 射击后帧差找弹丸/弹着 → 拟合 `(dyaw, dpitch)` + 命中分类 |
| `simfire.py` | `SimFireEngine`：主机侧“假设此刻发弹”的命中/落点统计（纯软件，不碰硬件） |
| `gimbal_sim.py` | 云台跟随仿真：二阶轴模型 + 延迟/限速/死区/量化 + PD/前馈 |
| `hero_physics.py` / `hero_sim.py` | 重装机器人整机物理模型与增强闭环仿真 |
| `league_sim.py`、`aim_optimized.py`、`detection_model.py`、`metrics.py` | 联盟赛闭环命中率仿真、命中率优化控制器、检测/曝光/延迟标定模型、离线指标库 |
| `hil.py` | HIL：pty 虚拟 MCU + 故障注入（断流/CRC/截断/错误 CMD/垃圾/fault/ready/过期/回绕） |
| `protocol.py` | 协议编解码（v13 14B / v15 15B，rad/deg/deg1000，delta RESYNC） |

---

## 5. 串口协议（Astra v1.3）

### 5.1 下行 0x01 目标帧（v13，14 字节，无 CRC）

```
字节:  0  1   2    3    4    5      6     7       8     9    10    11   12   13
      AA 55  01  SEQ   08  yaw_lo yaw_hi pitch_lo pitch_hi fire flags rsv0 rsv1 FF
```

| 字段 | 含义 |
|---|---|
| `AA 55` | 帧头 |
| `01` | `CMD_TARGET` |
| `SEQ` | 发送序号，每成功写串口一帧 +1（0..255 回绕）；写失败不推进 |
| `08` | `LEN=8`（payload 字节数） |
| `yaw` / `pitch` | int16 小端，`raw = round(rad / 1e-4)`（`angle_unit: rad`，1 LSB = 1e-4 rad ≈ 0.0057296°），量程 ±3.2767 rad；`abs` 模式为绝对目标角，`delta` 模式为相对上一帧指令的增量 Δ |
| `fire` | 0/1（是否请求推弹；见 §8 安全说明） |
| `flags` | bit3 (`0x08`) = `FLAG_DELTA_RESYNC`（`delta` 模式下首帧/停发超时重同步）；`live_simfire_best.py` 中 bit3 为 `0x08` = 已识别装甲板（电控 BACK 档进入/保持自瞄），未识别为 `0x00` |
| `rsv0/rsv1` | 保留，0 |
| `FF` | 帧尾 |

`double_send: true` 时同帧重复写两次（28 B），默认 `false`。

### 5.2 上行 0x81 状态帧（v13，14 字节）

```
AA 55 | 81 | SEQ | 08 | yaw_lo yaw_hi pitch_lo pitch_hi status fault mcu_lo mcu_hi | FF
```

| 字段 | 含义 |
|---|---|
| `yaw` / `pitch` | 编码器角 int16 小端（rad×1e-4，或按 `angle_unit` 解码） |
| `status` | bit0 = READY，bit1 = firing（推弹中） |
| `fault` | 故障码（0 = 正常） |
| `mcu_ms` | C 板上电毫秒（u16 回绕展开为 `mcu_ms_unwrapped`） |

### 5.3 兼容协议（旧 15B）

- `serial.protocol: v15`：整帧 15B，尾部 CRC16-CCITT-FALSE（`crc16(frame[2:13])`）；
- `serial.protocol: auto`：`stream_parser_auto` 同时解析 15B（优先，校验更强）与 14B；
- 回退控制命令 `0x02` / `0x82`（`encode_reverse_v13` / `decode_reverse_state_v13`）在 `protocol.py` 中定义，当前主链路未使用。

### 5.4 角度单位与语义（重要，混跑会失控）

| 配置 | 值 | 线上比例 | 适用条件 |
|---|---|---|---|
| `serial.angle_unit` | `rad`（当前全部真机配置） | 1 LSB = 1e-4 rad | C 板固件已改为弧度（2026-12-23 起） |
| `serial.angle_unit` | `deg` | 1 LSB = 0.01° | 旧固件过渡 |
| `serial.angle_unit` | `deg1000` | 1 LSB = 0.001° | 兼容开关；**实机验证 2026-12-25 证明物理单位是 rad，误用会让俯仰环路增益 ×5.73 顶限位** |
| `serial.angle_mode` | `abs`（`competition_live.yaml`） | `yaw/pitch` = 绝对目标角 | C 板直接位置闭环，主机侧 `AbsTargetAccumulator` 累计 |
| `serial.angle_mode` | `delta`（`competition.yaml`、`competition_fieldtest.yaml`） | `yaw/pitch` = 相对上一帧指令的 Δ | C 板累加 + SEQ 去重 + 首帧/超时 `flags bit3=RESYNC`（`delta_resync_s: 0.25`） |

主机内部控制/滤波/日志用**度**；弧度转换仅在 `SerialLink` 进出串口处完成。

### 5.5 坐标系与限位（编码器坐标，主机与 C 板一致）

- 符号：下行 `yaw/pitch` 与 `0x81` 编码器同号（`+1`），abs 模式不取反、不累加；
- **pitch 越小越抬头，越大越低头**；悬停平衡约 62–63°（约 1.08–1.10 rad）。启动回中目标：`yaw=0.0°`、`pitch=62.5°`（`scripts/serial_center.py`，严禁写成 `pitch=0`，abs 下 0 是抬头极限方向）；
- 机械限位：yaw `[-0.87377, +0.83524] rad`（约 `[-50.06°, +47.86°]`），pitch `[0.27829, 1.32734] rad`（约 `[15.94°, 76.05°]`）；
- 视觉软限位（`live_simfire_best.py`）：`YAW_SOFT_LIMIT_DEG = (-48.13, 45.84)`、`PITCH_SOFT_LIMIT_DEG = (18.33, 73.34)`；
- 出口硬限速：yaw 0.5 rad/s（`--cs-yaw-slew-rad`，约 28.65°/s）、pitch 1.0 rad/s，任意时间窗位移严格不超过 `slew × Δt`（单拍 dt 封顶 12 ms）；
- 反馈新鲜度：`0x81` 在 0.05 s 内才可用于预同步/重同步；超 0.15 s 停发，交 C 板 300 ms 看门狗保护。

---

## 6. 配置文件与关键参数

### 6.1 三份主配置

| 文件 | 相机 | 检测 | 串口 | 语义 | 用途 |
|---|---|---|---|---|---|
| `config/competition.yaml` | synthetic 1280×1024 | threshold | `/dev/ttyACM0`，`dry_run: true` | delta（0.25 s RESYNC） | 离线 dry-run（`autoaim.main`） |
| `config/competition_live.yaml` | daheng 640×640，曝光 9000 us，gain 16，fps 100 | onnx，`device: cuda`，`live_deblur.enable: true` | `port: auto`，`dry_run: false` | **abs** | 真机跟随（`follow_test.sh` 以命令行覆盖曝光/帧率等） |
| `config/competition_fieldtest.yaml` | daheng 640×640，曝光 3000 us，gain 8 | onnx，`live_deblur.enable: false` | `/dev/ttyACM0`，`dry_run: false` | delta | 实机测试包 |

### 6.2 `competition_live.yaml` 关键值

- 相机：`640×640`，`offset_x: 320`，`offset_y: 192`，`exposure_us: 9000`，`gain: 16`，`fps: 100`，`awb_auto: true`；
- 内参：`full_frame_intrinsics` = 1280×1024, `fx=fy=1301.3619`, `cx=648.7832`, `cy=510.6067`, `k1=-0.081795, k2=0.125403, p1=-0.008215, p2=0.001897`；ROI 内参 = 全幅裁剪 `cx'=328.7832`, `cy'=318.6067`（焦距与畸变不变）；
- 外参：`R=[0,0,1,-1,0,0,0,-1,0]`、`t=[0.10,0,0]`、`boresight_yaw_deg=0`、`boresight_pitch_deg=0`；
- 装甲板：`width=0.133797 m`，`height=0.052081 m`；
- 检测：`imgsz=640, conf=0.25, iou=0.45, color=null`；`live_deblur`: `enable: true`, `deblur: true`, `mode: rl`, `rl_iters: 6`, `min_blur_px: 8.0`, `max_blur_px: 24.0`, `refine_corners: true`, `refine_after_deblur: false`；
- 弹道：`v0=12.0 m/s`，`k_drag=0.0047718`，`mass=0.041 kg`，`launch_delay_s=0.165`，`pre_fire_s=0.122`；
- 开火（`fire` 段，仅 `autoaim.main`/`pipeline` 路径读取）：`enabled: false`、`gate_mode: hit_window`、`hit_window_scale: 1.0`、`bullet_radius_mm: 21.25`、`pitch_tol_deg/yaw_tol_deg=0.1`、`heat_q0=300, heat_q2=500, cool_per_s=100, shot_heat=100`、`cooldown_s=1.0`；
- 串口：`send_hz: 60`（被中心伺服 `--center-send-hz 200` 旁路，仅非中心伺服路径生效），`protocol: v13`，`angle_unit: rad`，`angle_mode: abs`，`double_send: false`；
- `planner`：`dp_sigma_yaw_deg=0.327`、`dp_sigma_pitch_deg=0.391`、`bias_init_pitch_deg=0.154`、`v0=15.0`；
- `trajectory`：`observe_s=0.45`、`observe_margin_s=0.15`、`synthetic_inject: false`；
- `pnp`：`rms_soft_px=1.0`、`rms_reject_px=2.0`、`allow_bbox_fallback: true`、`min_quad_area: 30.0`、`yaw_sign: -1.0`、`gimbal_time: exp`、`gimbal_max_age_s: 0.25`；
- `predictor`：`lead_mode: tof`（提前量只含飞行时间；`full` 为旧口径，会把 0.287 s 开火延迟算入导致过提前）；
- `control`：`mode: follow`（实车默认跟随；自瞄档用 `--mode auto` 启动；`autoaim.main` 读取，`live_simfire_best.py` 不读该键）。

### 6.3 在线热调表（`config/aa_tune_model_spin_best.json`）

`live_simfire_best.py` 的 `_OnlineTuner` 每 50 ms 检查 `AA_TUNE_JSON`（默认 `/tmp/aa_live_tune.json`）的 mtime，文件变化即热加载，无需重启。`scripts/follow_test.sh` 将其指向 `config/aa_tune_model_spin_best.json`。

热调表关键项（当前值）：

| 键 | 值 | 作用 |
|---|---|---|
| `mode` | `model_spin` | 预测/伺服模式（`sticky` / `car_ekf` / `cycle` / `cyclic` / `model_spin` / `orig` / `meta_spin` 视入口而定） |
| `fire_enable` | **1.0** | **>0.5 时允许 `cs_fire` 置 1（见 §8）** |
| `fire_yaw_deg` / `fire_pitch_deg` / `fire_pos_deg` | `0.8` / `0.3` / `0.5` | 发弹位判据：准星 yaw/pitch 误差与实发位置误差门限（度） |
| `fire_dwell_s` / `fire_min_pulse_s` / `fire_rearm_guard_s` | `0.012` / `0.15` / `1.65` | 满足条件驻留、最短脉宽、推弹结束后的冷却锁存时间 |
| `fire_lead_s` / `fire_pred_deg` / `fire_use_pred_gate` | `0.45` / `1.5` / `0.0` | 相位预测分支参数（`fire_use_pred_gate<=0.5` 时该分支关闭） |
| `pitch_aim_bias_deg` / `yaw_track_bias_deg` | `-1.1` / `0.78` | 弹着纵向/横向偏置（pitch 负 = 压低准星；yaw 正 = 炮口左移） |
| `pitch_deadband_deg` | `0.3` | pitch 轴独立死区 |
| `cam_lag_ms` | `65.0` | 曝光-编码器对齐补偿 |
| `ms_l_comp_s` / `ms_l_comp_fast_s` | `0.01` / `0.01` | `model_spin` 系统群延迟补偿 |
| `ms_v1` / `ms_v2` / `ms_adaptive_v1` | `0.2` / `0.1` / `200.0` | 车心/公转过程噪声 |
| `cyc_horizon_s` / `cyc_cap_dps` / `cyc_ema` | `0.42` / `25.0` / `0.25` | `cyclic` 模式前瞻时域、斜率上限、谐波平滑 |
| `ab_alpha` / `ab_beta` | `0.5` / `0.06` | `car_ekf` 位置锚 α-β 滤波 |
| `gate_deg` / `max_lead_deg` / `lost_s` / `min_hold_s` | `2.5` / `2.0` / `0.1` / `0.25` | 重捕门限、提前量上限、换板与驻留时间 |

---

## 7. 启动、停止与运行方式

### 7.1 真机跟随（一键，当前主用）

```bash
cd /home/bruce/autoaim/autoaim_competition
./scripts/follow_test.sh          # 桌面图标「开启跟随程序」等价
./scripts/follow_test_stop.sh     # 停止（或 Ctrl+C / pkill -f 'autoaim.live_'）
```

`follow_test.sh` 执行流程：

1. 停掉旧 `autoaim.live_*` 进程并等待退出（防大恒相机 "Device has been open"），清理旧预览浏览器 profile；
2. 查找 USB 串口（`/dev/serial/by-id/*`、`/dev/ttyUSB*`、`/dev/ttyACM*`）；无串口则提示后用只读方式运行识别；
3. `AA_VISION_CHECK=1`（默认）→ `scripts/vision_selfcheck.py` 抓 3 帧判定识别/亮度/GPU；`SKIP_CENTER=1` 可跳过回中，否则 `scripts/serial_center.py` 限速回中至 `yaw=0°, pitch=62.5°`；
4. 启动 `python -u -m autoaim.live_simfire_best_entry`（经 `live_simfire_best_entry.py` 附加原始帧录制），关键命令行：

```
--config config/competition_live.yaml
--source daheng --detector onnx --detector-device ${AA_DEVICE:-trt}
--live-deblur off --web-preview 8090 --no-display --serial --no-roi
--gain 32 --exposure 7500 --fps 130 --onnx-threads 8
--no-exposure-calib --target-mean 110
--filter kf --kf-q 30 --kf-r 0.30 --kf-gate 16
--pitch-kf-q 6.0 --pitch-kf-r 0.9 --pitch-kf-gate 9.0 --pitch-rate-gate 3.0
--send-hz 200 --center-servo --center-send-hz 200 --center-yaw-kp 0.14 --center-kp 0.14
--center-kd 0.12 --center-ki 2.0 --center-i-max 3.0 --center-max-step 0.5
--center-deadband 0.12 --center-event-kick --center-pred-rate-gate 6.0
--sim-plate small --sim-spin 0 --sim-plates 4 --sim-distance 3.67 --sim-azimuth -15.0
--sim-armor-radius 0.255 --sim-pitch-level-deg 61.9 --sim-gate track
--trace /tmp/bruce_follow_<STAMP>_trace.jsonl --log /tmp/bruce_follow_<STAMP>.log
```

（完整参数以脚本源码为准；`--live-deblur off` 为脚本默认，与配置文件中 `live_deblur.enable: true` 不同，脚本命令行优先。）

常用环境变量：`AA_TUNE_JSON`、`AA_EXPOSURE`（7500）、`AA_FPS`（130）、`AA_GAIN`（32）、`AA_DEVICE`（`trt`）、`AA_CAPTURE`（1）、`AA_VIEW`（1）、`AA_PREVIEW_PORT`（8090）、`AA_SEND_HZ`（200）、`AA_CENTER_SERVO`（1）、`AA_LIVE_DEBLUR`（off|refine|deblur）、`AA_VISION_CHECK`（1）、`SKIP_CENTER`（0）、`AA_EXPOSURE_CALIB`（0）。

5. 后台运行，自动打开三个网页预览窗口（识别 `/view/a`、弹道 `/view/b`、跟随时序 `/view/c`，原始流 `/a` `/b`，`http://127.0.0.1:8090`）；
6. 结束（Ctrl+C / `follow_test_stop.sh`）时终止子进程并调用 `scripts/plot_session.py` 生成时序图到 `~/桌面/跟随时序_<session>_{1_yaw_pitch,2_dets_simfire,3_prediction}.png`。

日志/trace：`/tmp/bruce_follow_<STAMP>.log`、`/tmp/bruce_follow_<STAMP>_trace.jsonl`，软链 `/tmp/bruce_follow_latest.log`、`/tmp/bruce_follow_latest_trace.jsonl`。原始帧录制：`/tmp/autoaim_capture/follow_<STAMP>/`（`AA_CAPTURE=0` 关闭）。

### 7.2 TensorRT Engine 入口

```bash
scripts/start_engine_follow.sh          # 启动 autoaim.live_simfire_engine（参数同 follow_test.sh）
scripts/start_engine_follow.sh stop|status|print|views
```

依赖：`weights/rm4pt_best_fp16_sm89.engine`（或 `AA_TRT_ENGINE` 指定）、`AA_TRT_LIBS`（默认 `/workspace/anaconda3/envs/robomasterc/lib/python3.11/site-packages/tensorrt_libs`）、`PYTHONPATH` 含 `third_party/trt_py310`。构建命令（在目标 GPU 机执行）：

```bash
/workspace/anaconda3/envs/robomasterc/bin/python tools/build_trt_engine.py \
    --onnx weights/rm4pt_best.onnx --out weights/rm4pt_best_fp16_sm89.engine
```

序列化 engine 与 GPU 架构、TensorRT 版本绑定，不可跨机拷贝。

### 7.3 离线 dry-run 与台架

```bash
./scripts/run.sh --config config/competition.yaml --seconds 5             # 合成相机 + 虚拟 MCU，dry_run
./scripts/run.sh --config config/competition_live.yaml --seconds 30 --fire --armed   # 会开火：两人制/急停
```

`autoaim.main` 参数：`--config`、`--seconds`、`--fire`、`--armed`、`--log`、`--inject-miss`、`--mode auto|follow`。

### 7.4 体检与链路工具

```bash
bash scripts/health_check.sh                        # 相机 / GPU / 串口只读体检
python3 scripts/check_link.py --list                # 列串口
python3 scripts/check_link.py                       # 被动监听 0x81 6 s
python3 scripts/check_link.py --echo-state 3        # 回显当前状态（fire=0）
python3 scripts/check_link.py --step-test           # 小步进验证方向符号（需清场）
python3 scripts/nuc_preflight.py                    # NUC 五件事预检（只读）
```

---

## 8. 安全说明（**必读，与 §1 安全边界一致**）

1. **离线全链路**（`autoaim.main` / `scripts/field_test.py`）：
   - 默认 `fire.enabled: false`、`serial.dry_run: true`（`competition.yaml`）；
   - 必须同时 `--fire --armed`（`field_test.py` 另需 `--live --fire --armed --yes`）才可能经 `FireGate` 发弹；
   - `FireGate` 多重锁：`mcu_ready`、反馈新鲜（`feedback_fresh_s: 0.5`）、热量预算、冷却、对准（`firmware` 0.1° 或 `hit_window` 预测落点脱靶量）。
2. **在线跟随主入口 `autoaim/live_simfire_best.py`（代码事实，必须如实说明）**：
   - `link.send(..., fire, ...)` 的 `fire` 参数取 `bool(cs_fire[0])`（第 3115 / 4168 / 4257 行）；`cs_fire[0]` 由视觉发弹位逻辑置 1；
   - `_fg_cond` 条件（约第 4091–4096 行）：`fire_enable > 0.5`（来自 `AA_TUNE_JSON` 热调表）且未刚切板且 yaw 判据 `|c_err_yaw| <= fire_yaw_deg` 且 `|e_p_ref| <= fire_pitch_deg` 且上次实发位置与当前编码器差 `<= fire_pos_deg`；
   - 满足并驻留 `fire_dwell_s` 后 `cs_fire[0]=1` 保持 `fire_min_pulse_s`，随后撤 0 并进入 `fire_rearm_guard_s` 冷却锁存；若状态帧 `status bit1`（firing）为 1，则无条件保持 `fire=1` 直到电控推弹结束；
   - 当前热调表 `config/aa_tune_model_spin_best.json` 中 `fire_enable = 1.0`，即**该配置下跟随测试具备真实发弹能力**；
   - `autoaim/live_simfire_best.py` 与 `autoaim/live_simfire.py` 的模块 docstring 仍写着“恒 `fire=False`”，与上述代码不一致（属文档滞后）；
   - **`autoaim/live_simfire.py`（及 `live_simfire_engine.py` 底层）中发送位恒为 `False`，无 `cs_fire` 发弹位**（`grep -c cs_fire autoaim/live_simfire.py = 0`）；`scripts/start_engine_follow.sh` 走的是这一路。
   - `scripts/follow_test.sh` 头部注释写“live_simfire 恒 fire=False，不会真发弹”，但它实际启动的是 `live_simfire_best_entry` → `live_simfire_best.py`，**不能据此认为不发弹**。
   - **如需彻底禁止发弹**：将热调 JSON 的 `fire_enable` 设为 `0`（或删除该键——代码默认 `ot.get('fire_enable', 1.0)`，**缺失时默认仍为 1.0**，所以必须显式写 `0`）。
3. **`serial_center.py` 不得发 `pitch=0`**（abs 模式 0 为抬头极限方向，会把云台打限位）；当前实现为 `yaw=0°, pitch=62.5°` 限速插值。
4. **不得因 `status`/`fault` 变化重置或重同步目标累加器**（`_cs_send_safe` 红线段）；仅按反馈新鲜度与超时处理。
5. 串口 300 ms 看门狗（C 板侧）与主机侧 0.15 s 停发保护构成最后一道保护；`0x81` 反馈超过 0.05 s 不用于预同步/重同步。

---

## 9. 测试与验收

### 9.1 测试入口

```bash
python3 tests/run_all.py [--fast]        # 12 个测试顺序执行，写 build/test_logs/run_all_*.log 与 summary_*.json
python3 tests/test_all.py                # 主回归（当前本机 179/181，见下）
python3 tests/test_governor_prediction.py
./scripts/selftest.sh [--fast]
```

`run_all.py` 的 12 个测试：`test_all`、`test_improvements`、`test_ballistics_realistic`、`test_parity`、`test_metrics`、`test_record`、`test_detection_model`、`test_league_sim`、`test_aim_fixes`、`test_simfire`、`test_antigyro_overlay_sim`、`test_hil`。

另有不列入 `run_all.py` 的测试文件（共 19 个 `test_*.py`）：`test_governor_prediction.py`、`test_aim_optimized.py`、`test_deblur.py`、`test_hero_sim.py`、`test_real_vision.py`、`test_simfire_ballistics_contract.py`、`test_simfire_reality_baseline.py`。`test_all.py` 中 ONNX 真实图检测只在 `detector.model_path` 指向的权重文件存在时运行，图用 `tests/assets/onnx_smoke.jpg`。

### 9.2 本机（Windows，Python 3.13，无 PIL/serial/termios/权重）实测结果

| 项 | 结果 |
|---|---|
| 全工程 `.py` AST 语法校验 | 0 错误 |
| `tests/test_all.py` | 179/181 PASS；2 项失败：① 三份配置 `ballistics/planner v0` 一致性（`competition_live.yaml` 为 `v0=12.0` 而 `planner.v0=15.0`）；② 启动脚本参数透传检查（`follow_test.sh` 当前 `--send-hz 200` / `yaw-v0 12.0` 与用例期望的旧值不一致，属用例滞后） |
| `tests/test_simfire.py` | ALL PASS（23/23） |
| `tests/test_governor_prediction.py`、`tests/test_hil.py` | 本机缺 `PIL` / `termios` 无法运行（Linux 环境必需） |

历史基线（`HANDOVER.md` §8，2026-12-26）：Bruce 机 `test_all.py` 166/166 PASS、`test_governor_prediction.py` 45/45 PASS；`run_all.py` 中存在若干环境相关既有失败（缺旧路径权重、缺标定 json、录像计数、`test_metrics` 门槛、`test_hil` 预期输出）。

### 9.3 实机测试包

`scripts/fieldtest.sh`（=`scripts/field_test.py`）分阶段：预检 → 全部测试 → 云台跟随仿真 → 弹道逼真仿真逐发台账 → dry 全链路 → ONNX 延迟基准 →（可选）实机；全部写日志到 `--out` 目录（`fieldtest.log`、`events.jsonl`、`report.json/md`、`ballistics_ledger.jsonl`、`gimbal_follow_*.jsonl` 等）。

```bash
./scripts/fieldtest.sh --out build/fieldtest/run1              # 离线全阶段
./scripts/fieldtest.sh --out build/fieldtest/run1_fast --fast  # 跳过 HIL
./scripts/fieldtest.sh --live --config config/competition_fieldtest.yaml --seconds 5
./scripts/fieldtest.sh --live --fire --armed --yes             # 实弹（两人制/急停）
./scripts/tui.sh                                               # 终端客户端（运行测试 / 拉取窗口 / 设置）
```

---

## 10. 依赖与安装

```bash
./scripts/install.sh     # venv + numpy opencv-python onnxruntime pyserial pyyaml
```

GPU 运行机（Bruce）额外依赖（不在 `install.sh` 中）：

- `onnxruntime-gpu`（CUDA EP / TRT EP）、CUDA/cuDNN 动态库（`scripts/gpu_env.sh` 注入）；
- `gxipy`（大恒 Galaxy SDK Python 绑定，`camera.driver: daheng` 需要）；
- `Pillow`（`scripts/plot_session.py`、`autoaim/live_timeline.py` 需要；`scripts/follow_test.sh` 用 `/usr/bin/python3` 调绘图脚本）；
- `pyserial`（`serial_link.py`、`scripts/check_link.py` 真实串口）；
- `third_party/trt_py310/`（仅 `.engine` 入口的 `PYTHONPATH` 需要）。

本机（Windows / 开发机）无大恒相机与真实串口时，只可运行离线/仿真路径与纯 Python 测试。

---

## 11. 标定与权重

1. **内参**：`competition_live.yaml` 的 `full_frame_intrinsics` 为单一真源（`fx=fy=1301.3619, cx=648.7832, cy=510.6067`，RMS 0.649 px）；ROI 内参必须等于全幅按 `OffsetX/OffsetY` 裁剪后的值。外参标定流程见 `docs/外参标定指南_重装_20261223.md`、拟合工具 `tools/calib_extrinsics_fit.py`。
2. **外参/炮口/延迟/散布**：`R/t`、`boresight_*`、`launch_delay_s`、`pre_fire_s`、`dp_sigma_yaw_deg=0.327`、`dp_sigma_pitch_deg=0.391`、`bias_init_pitch_deg=0.154`（15 m 实弹 20 发标定；`bias_init` 属单侧显著、需 5/10/15 m 复测，旧文档标记【待核】）。
3. **权重**：`rm4pt_best.onnx`（sha256 `e0ae5439c493e81ea47c424d3ce936e6a5e061ea3c32567fe872647073a3638c`，35,656,858 B）不随仓库分发；放置到 `weights/rm4pt_best.onnx` 即可被回退逻辑加载。TensorRT `.engine` 需在目标 GPU 上用 `tools/build_trt_engine.py` 构建。
4. **在线热调**：`AA_TUNE_JSON` 指向的 JSON 文件保存后即时生效（mtime 检测，50 ms 轮询）。

---

## 12. 已知问题与文档不一致项（如实记录）

1. `autoaim/live_simfire_best.py` 与 `autoaim/live_simfire.py` 模块 docstring、`scripts/follow_test.sh` 文件头均写“恒 `fire=False`”，与 `live_simfire_best.py` 中 `cs_fire` 发弹位及热调表 `fire_enable: 1.0` 的实际行为不符（见 §8.2）。
2. `autoaim/live_simfire.py` 的 `_cs_send_safe` 中存在一条冗余/极旧注释“线上 raw 被 C 板按 deg×1000 解包”，与实际 `rad` 口径无关，仅影响 dry 模式补偿；阅读时以 `angle_unit: rad` 为准。
3. 旧版 README（`docs/README_old_20261229.md`）引用了不存在的文件/目录：`tools/hero_view.py`、`tools/hero_view_static/`、`docs/hero_sim/`；以及过时的 169/169 测试口径与“真机未跑通”的早期结论。
4. `scripts/package.sh` 引用 `systemd/` 目录与 `../hero_autoaim_real/config/calibration.yaml`，两者在当前仓库均不存在，打包脚本当前不可直接运行。
5. `scripts/export_experiment.sh` 依赖 `scripts/package.sh --with-weights`，受上一条影响。
6. 测试 `test_all.py` 有两项用例与当前 `competition_live.yaml`/`follow_test.sh` 实际值不同步（见 §9.2），需按当前参数更新用例或配置后再判回归。
7. `config/competition.yaml` 与 `competition_fieldtest.yaml` 仍为 `angle_mode: delta`（C 板需累加 + SEQ 去重 + RESYNC），`competition_live.yaml` 为 `abs`；切换固件版本时主机与 C 板必须同批切换，不能混跑。
8. `scripts/follow_test.sh` 结尾写入的 `--sim-plate/--sim-distance/--sim-azimuth/--sim-armor-radius/--sim-pitch-level-deg` 是**模拟发弹统计**用的靶机参数（`simfire`），不影响真实串口的云台目标角；`sim_pitch_comp` 默认 `off`。
9. `planner` / 弹道 / 云台跟随仿真是模型级验证，非实车辨识参数；`hero_sim` / `league_sim` 为离线仿真链。
10. `weights/`、`build/`、`data/`、`exports/`、`dist/` 不随仓库分发。

---

## 13. 文档索引

| 文档 | 内容 |
|---|---|
| `README.md` | 本文件：架构、模块、协议、配置、启动、安全、测试、已知问题 |
| `HANDOVER.md` | 2026-12-26 交接：拓扑、代码对齐进度、修复时间线（12-24→12-26）、现场状态与待验证项、快速清单 |
| `FIRMWARE_V1.3_COMPAT.md` | 固件 Astra-v1.3 协议 1 逐字节表、拨杆与模式、上机验收顺序、§7 弧度迁移、§8 增量迁移 |
| `docs/外参标定指南_重装_20261223.md` | 外参 `R/t`、boresight、炮口偏移标定步骤 |
| `docs/REAL_VEHICLE_MIGRATION_20261223.md` | 真车视觉前端（去模糊/角点精修）迁移路线与验收门槛 |
| `docs/DEBLUR_RESEARCH_20261223.md` | 去模糊研究：PSF/反卷积/多帧/TPS/编码曝光/光流 |
| `docs/live_progress.md` | 2026-12-26 移动/旋转预测问题在线排查记录 |
| `docs/修改总结_20261226_motion_prediction.md` | 运动预测改动总结 |
| `docs/跟随链路技术文档_live_simfire_v3_20261222.html` | 跟随链路技术文档（HTML） |
| `docs/创新成果技术文档_写实装甲板与去模糊_20261223.html` | 写实装甲板与去模糊技术文档（HTML） |
| `docs/重装机器人外参3D示意.html` | 外参 3D 示意（HTML） |
| `docs/README_old_20261229.md` | **旧版 README 原样备份**（供对照恢复） |

---

*本文档按仓库当前文件逐项核对编写；如后续代码变更导致与本文不一致，以代码为准并请同步修订本节。*
