# 重装机器人自瞄（视觉 ↔ C 板）项目交接文档

- 文档日期：2026-12-26 01:45（GMT+8）
- 适用代码副本：`/Users/yuefeng/gordon-rm/deploy/autoaim_competition`（Mac 本地），部署于 `bruce:/home/bruce/autoaim/autoaim_competition`（Linux 机）
- 一句话概述：上位机视觉（大恒相机 + ONNX/TensorRT 检测 + PnP）通过 USB 串口以 **100 Hz 绝对角协议** 驱动 C 板云台闭环，完成 3.81 m 靶车装甲板跟踪与预测补偿；**恒 `fire=False`，永远不真发弹**。
- 本次交接前刚完成的关键修复：云台旋转图像补偿符号反向、漏检接续半径/近重合豁免、yaw 预测绝对目标直控（详见 §9）。

---

## 1. 系统拓扑与数据流

```
大恒相机 (1280x1024@100fps, 曝光 9ms, gain16)
   │  Frame(image, stamp, t_capture, exposure_s)
   ▼
ONNX 检测 rm4pt_best.onnx (TRT FP16, 640x640 letterbox)
   │  Detection(bbox, conf, corners×4, color, num)   # 49列 = bbox4+obj1+corners8+36class
   ▼
ROI 跟踪 + TargetLock (粘滞锁 + 正对相机选择 + 云台平移补偿)
   │  selected_det / None
   ▼
PnP (SOLVEPNP_IPPE, 编码器坐标系) → pose(yaw_deg, pitch_deg, distance_m, valid)
   ▼
TrackGovernor (TRACK / COAST / LOST)  +  自适应增益
   ▼
KalmanSmoother (yaw kf q30 r0.30; pitch kf q6.0 r0.9) → 预测绝对角 yaw_cmd/pitch_cmd
   ▼
中心伺服（每视觉帧 pose.valid 时提交增量到 pacer）
   ├─ yaw : KF 预测绝对目标直控 cs_track_des[0] → AbsTargetAccumulator.step_to_abs()
   └─ pitch: 像素误差 c_err_pitch 的 P+D 增量 c_dpitch（电控已验证 100%<0.01rad，保持不动）
   ▼
DeltaPacer 独立线程 @100 Hz（10ms 定拍）
   ▼
_cs_send_safe → AbsTargetAccumulator（预同步 / 出口硬限速 / 安全断言 / commit 记账）
   ▼
SerialLink 115200 8N1（下行 0x01 绝对角帧 14B，每发一帧 SEQ+1）
   ▼
C 板云台位置环（pitch: 越小越抬头；JM 前馈 ±9.8Nm；4ms 采用缓存目标）
   ▲ 0x81 上行状态帧（编码器 yaw/pitch，rad×1e-4，status/fault）
   └── SerialLink 解析 → GimbalState(t_recv, valid, yaw_deg, pitch_deg)
```

> 重要架构点：**视觉帧（约 65–100 fps）只负责解算并更新目标；实际串口发送是 100 Hz 独立线程**。识别率抖动、丢检不会直接改变发送节拍（100 Hz 心跳保持在线）。

---

## 2. 仓库目录速查

| 路径 | 作用 | 备注 |
|---|---|---|
| `autoaim/live_simfire.py` | **主入口**：相机→检测→锁定→PnP→KF→中心伺服→pacer 全链路；含 web 预览、trace/log、仿真发弹统计 | 132 KB，改动最频繁；参数、常量、中心伺服、`_cs_send_safe` 都在这里 |
| `autoaim/delta_pacer.py` | `DeltaPacer` 100Hz 发送线程 + `AbsTargetAccumulator`（abs 绝对目标累计、限速、预同步、断言） | 出口安全核心 |
| `autoaim/target_lock.py` | `TargetLock` 多目标粘滞锁定、正对相机选择、补偿、接续 | 参数常量在类顶部 |
| `autoaim/track_governor.py` | TRACK/COAST/LOST 三态 | 丢检确认帧数、q_scale |
| `autoaim/yaw_filter.py` | `KalmanSmoother`(KF) / `YawSmoother`(α-β) | 预测角速度、lead |
| `autoaim/protocol.py` | 0x01 下行 / 0x81 上行帧编解码（v13 14B；支持 rad/deg/deg1000，**live 必须 rad**） | 含 14B 流解析边界修复 |
| `autoaim/serial_link.py` | 串口线程、状态帧插值 `state_at(t_cap)`、`send()`（SEQ 提交） | 发送失败不推进 SEQ |
| `autoaim/pnp.py` | `PnPSolver`（quad_check + SOLVEPNP_IPPE + RMS 拒绝 + bbox fallback） | 坐标：编码器系 |
| `autoaim/motion_prediction.py` | `MotionPredictor`（旋转 spin 相位拟合 + 平移 move CV + 去旋转） | 前馈 `pred_ff_scale=0.6`；仿真靶不转时 spin 一般 0 |
| `autoaim/detector.py` | `OnnxDetector`：rm4pt 49 列解析；`CLASSES`/`NUMS` 36 类定义 | 见 §5 数字识别 |
| `autoaim/types.py` | `Detection / Pose / GimbalState` 数据类（`Detection.num/.color`） | |
| `autoaim/ballistics.py`、`aim_optimized.py` | v0=12 m/s 弹道查表/发射角 | simfire 用；中心伺服 pitch 不吃弹道偏置 |
| `autoaim/real_vision.py`、`deblur.py` | 曝光感知去模糊/角点精修前端（默认关） | `live_deblur.enable=false` |
| `scripts/follow_test.sh` | **一键启动**（清理旧进程→视觉自检→云台回中→启动+弹窗+生成时序图） | 见 §6 |
| `scripts/serial_center.py` | 启动前云台回安全悬停角 `yaw=0°, pitch=62.5°`（abs，限速插值） | **不得再写死 `pitch=0`**（见 §9） |
| `scripts/check_link.py` | 串口只读体检（`--list` 找串口） | |
| `scripts/vision_selfcheck.py` | 启动前抓 3 帧判识别/亮度/CUDA | |
| `scripts/plot_session.py` | 跑完自动出 3 张时序 PNG 到 Bruce 桌面 | 纯 Pillow |
| `config/competition_live.yaml` | 真机 live 全部配置（内参/外参/串口/相机/检测/去模糊） | `serial.angle_unit=rad`, `angle_mode=abs` |
| `weights/rm4pt_best.onnx` | 检测权重（35 MB） | **Bruce 实际加载此路径**（回退逻辑见 §4） |
| `tests/test_all.py` | 主回归 166 项 | 改动后必跑 |
| `tests/test_governor_prediction.py` | 预测/治理 45 项 | 改动后必跑 |
| `tests/run_all.py` | 全量入口 | 部分项为既有环境失败，见 §8 |
| `README.md` / `FIRMWARE_V1.3_COMPAT.md` | 早期总说明/固件兼容记录 | 历史背景，部分数值已过时，以本文档+代码为准 |
| `docs/` | 标定指南、链路技术文档、成果文档 | `外参标定指南_重装_20261223.md` 等 |
| `build/test_logs/`、`build/` | 测试日志、构建产物 | |
| `firmware/`、`tools/`、`dist/`、`data/`、`exports/`、`out/` | 固件、工具、旧导出/结果 | 非当前主链路 |

Bruce 站点额外有历史备份目录：`backup_20261226_absguard / compfix / facelock / predabs / yawsmooth`（均含 `autoaim/` 等子目录），回滚直接 `cp -r backup_xxx/. .`。

---

## 3. 环境与访问

| 项 | 值 |
|---|---|
| Mac 工作副本 | `/Users/yuefeng/gordon-rm/deploy/autoaim_competition`（**本机 python3 缺 numpy，不能跑测试**，只做编辑/编译） |
| 运行机别名 | `ssh bruce`（IP `100.99.135.105`；另有内网 `10.153.150.59` 供隧道） |
| 运行机仓库 | `/home/bruce/autoaim/autoaim_competition` |
| Python 环境 | `/opt/autoaim-gpu-venv/bin/python`（CUDA ORT + TRT 可用）；系统 `python3` 只有 CPU ORT（约 18fps，不可用） |
| 启动方式 | 桌面图标「**开启跟随程序**」`~/桌面/开始跟随测试.desktop` → `gnome-terminal -- ./scripts/follow_test.sh`；或 SSH 手动跑同脚本 |
| 停止方式 | 桌面「**停止跟随测试**」`follow_test_stop.sh`，或 Ctrl+C / `pkill -f 'autoaim.live_'` |
| Web 预览 | `http://127.0.0.1:8090/`：`/a` 识别、`/b` 弹道、`/view/c` 跟随实时线；Mac 侧先建隧道 `ssh -i ~/.ssh/id_ed25519_chassis -N -L 8090:127.0.0.1:8090 bruce@10.153.150.59` |
| 日志 / trace | `/tmp/bruce_follow_<STAMP>.log`、`_trace.jsonl`；软链 `/tmp/bruce_follow_latest.log`、`_trace.jsonl` |
| 桌面时序图 | 每次结束生成 `~/桌面/跟随时序_<session>_{1_yaw_pitch,2_dets_simfire,3_prediction}.png` |
| 相机/串口 | 大恒相机；USB-TTL 自动枚举 `/dev/serial/by-id/*` 或 `/dev/ttyUSB*` |
| 串口配置 | `config/competition_live.yaml → serial: {port: auto, baud: 115200, protocol: v13, send_hz: 60(实际被 pacer 100Hz 旁路), double_send: false, angle_unit: rad, angle_mode: abs}` |

### 模型路径回退（易踩坑）
`config/competition_live.yaml` 写 `model_path: ../../models/rm4pt/rm4pt_best.onnx`，但 **Bruce 上 `/home/bruce/models/rm4pt/rm4pt_best.onnx` 并不存在**；`live_simfire.py:1096` 有候选回退 `(配置值, "weights/rm4pt_best.onnx", "../../models/rm4pt/rm4pt_best.onnx")`，实际加载 **`weights/rm4pt_best.onnx`**。换机部署时把权重放到 `weights/` 即可，或同时建 `../../models/rm4pt/` 目录。

---

## 4. 串口协议与电控契约（**安全相关，务必严格遵守**）

### 4.1 下行 0x01 目标帧（v13，14 字节，**绝对角**）
```
AA 55  01  SEQ  08  yaw_lo yaw_hi  pitch_lo pitch_hi  fire  flags  00  00  FF
```
- `SEQ`：每成功发送一帧 +1，`0..255` 回绕；**只在串口写入成功后提交**（写失败不跳号）。SEQ **不是**识别次数——100Hz 心跳下约 10ms +1，丢检/预同步照样发。电控可用 SEQ 连续性/增长判活。
- `yaw`, `pitch`：`int16 LE = round(rad * 10000)`（单位 rad×1e-4，1 LSB=0.0057296°）。
- `fire=0`、`flags=0` 恒发（电控当前未使用 fire/flags；程序红线：**永远不发真弹**）。
- `double_send=false`（只发单帧）。
- 串口：USART1 115200 8N1，单帧连续写入、不夹文本。

### 4.2 上行 0x81 状态帧
- 编码器角 `rad×1e-4`，`SerialLink.state_at(t_cap)` 按曝光中点插值。
- `status / fault`：2026-12-26 电控已修误报，正常 `status=0x01 (READY), fault=0`。**但代码红线：任何地方不得因 `status` / `fault` 变化去重置或重同步目标累加器**（单测 AST 扫描守住此红线）。

### 4.3 坐标系与限位（编码器坐标，两侧完全一致）
- 下行 `aim_yaw = yaw_abs`、`aim_pitch = pitch_abs`，符号系数均为 `+1`，不取反、不累加（**abs 模式**）。
- **pitch 越小越抬头，越大越低头**；悬停平衡约 62–63°（`1.08–1.10 rad`）。
- 机械限位：yaw `[-0.87377, +0.83524] rad`（约 `[-50.06°, +47.86°]`），pitch `[0.27829, 1.32734] rad`（约 `[15.94°, 76.05°]`）。
- 代码软限位（留余量）：
  - `YAW_SOFT_LIMIT_DEG = (-48.13, 45.84)`（注意 yaw 软限位仅用于 abs 目标累计限幅；预同步不夹）
  - `PITCH_SOFT_LIMIT_DEG = (18.33, 73.34)`
- 协议建议内部工作区：yaw `[-0.84, 0.80] rad`、pitch `[0.32, 1.28] rad`。
- C 板视角：**300 ms 看门狗**（无帧则停/保持）；ZERO↔BACK 手拨开关切换时，ZERO 零力矩重力漂移，切回 BACK 电控 **4 ms 内直接采用串口缓存最后一帧**（无首帧平滑，新版固件才带 0.25s 平滑切入）。

### 4.4 绝对角迁移与电控历史验收标准
- `angle_unit` **必须 `rad`**：曾误配 `deg1000` 导致 pitch 环路增益 ×5.73 顶限位（`trace 224709` 证据）。
- 固件与视觉**必须同为绝对角**（`AIM_PITCH_SIGN=+1`），**严禁旧增量固件 + 绝对角视觉混跑**。
- 电控（C 板）内环已达标：pitch `|err|<0.005 rad` 占 97.4%、`<0.01 rad` 100%；yaw 跟随相关系数 0.9994+。**不要再怀疑电机内环，问题一律在视觉目标轨迹与交接。**
- yaw 目标验收（电控反馈）：换向频率已从 3.37 次/s 治理到纯 TRACK 窗口 0 次/s；20 ms 窗目标跳变 p99/max 硬上限 **0.01 rad**（对应 0.5 rad/s 限速）；通信帧率 ~99.5–100 Hz。
- 联调测试法：电控 EmberProbe 在线只读 + 操作员手动 ZERO→BACK 切换，检查：切换前最后帧目标与编码器差 `<0.005–0.01 rad`；切换后首秒冲击误差；无 >1 rad/s 帧间跳变；`status=0x01, fault=0`。

---

## 5. 详细模块与关键参数（当前生效默认值）

### 5.1 检测模型（`detector.py` + `detector:` 配置）
- `rm4pt_best.onnx`，输出 `[1, 25200, 49]`：`bbox4 + obj1 + 4角点(8) + 36类`。
- 36 类解码：`CLASSES = ["blue","red","extinguish","purple"]`（`cls//9`），`NUMS = ["sentry","one","two","three","four","five","outpost","base","not_armor"]`（`cls%9`）；`cls_i = argmax(rows[13:])`。
- 配置：`imgsz=640, conf=0.25, iou=0.45, color=null`（不按颜色过滤）, `device=cuda`（启动脚本传 `--detector-device trt`）。
- **数字识别能力**：模型本身每帧已输出 `Detection.num` / `.color`，但预览框标签只画 `T{tid} r{rank} {conf}`，**未显示数字**；选板也未按数字过滤/偏好（只有同板重识别 tie-break 用到 num/color）。前景建议见 §10。
- ROI 跟踪：`margin = max(210, int(2.5*max(bw,bh)))` 以预测中心裁 ±210px（覆盖两板间距 115–160px）；ROI 无结果才全图重检。边距过滤 `--edge-margin 4`。
- 角点顺序假设：`p0=右上, p1=左上, p2=左下, p3=右下`（`order_corners` 会按质心极角重排，`quad_check` 用 TL,TR,BR,BL）。

### 5.2 TargetLock（`target_lock.py`）
- 常量：
  - `grace_s` 默认由启动脚本传 **0.6**；`match_px=40`、`size_frac=0.8`、`motion_pad_frac=0.08`。
  - `SIZE_RATIO_MAX=1.45`（非锁定航迹尺寸比）。
  - `LOST_RADIUS_GROW=0.6`、`LOST_RADIUS_MAX_PX=120.0`。
  - 同板尺寸门限（`_size_ok_locked`）：高比 ≤1.30；连续跟踪宽比 ≤1.35；漏检接续 loose 宽比 `1/CONT_W_SHRINK(3.0) .. CONT_W_GROW(1.9)`。
  - **正对相机选择**（2026-12-26 旋转逻辑）：候选宽 ≥1.25× 且 `w/h` ≥1.20× 锁定板、宽 ≥20px、`hits≥3`、连续确认 **4 帧**（gap≤0.15s）、距上次锁定驻留 ≥**0.35s** 才切（`FACE_*` 常量）；只按驻留前累计、满即切；防止乒乓。
  - 位置重合豁免（2026-12-26）：中心距 ≤ `min(45px, 0.8×min(宽))` 且宽比 0.5–2.0 且 `conf≥0.40` 时跳过严格宽比，防 27↔53px 框宽跳变卡死。
- 云台平移补偿（2026-12-26 修正）：`dx = +dyaw*px_per_deg`、`dy = -dpitch*px_per_deg`（实测 `du/dyaw>0`、`dv/dpitch<0`）。
- 关键行为：锁定板可见时不因邻板更大而切（除正对相机规则）；锁定板短暂丢失进入 grace → 返回 `selected=None`（上层 hold，`pose=None`，不画预测框）；先看 `_find_continuation`（半径与 `_radius_for` 同公式、按 lost 放宽、上限 120px）静默接续，找不到再等 grace；超 grace 释放并按投影面积重选（`_pick_key`：area, same num/color, conf, hits, -tid）。

### 5.3 PnP（`pnp.py`）
- `rms_soft_px=1.0, rms_reject_px=2.0, allow_bbox_fallback=True, min_quad_area=30`。
- `quad_check`：`min_edge_ratio=0.35, max_edge_ratio=2.85`、对边比、`aspect_ratio 0.2..6`、`diag_ratio`、凸性；失败返回 `quality=rejected_quad`。RMS 超 2.0px 返回 `rejected_rms`。**角点存在但不合格时不会回退 bbox**。
- `yaw_sign: -1.0`（注意：这是 PnP 解算坐标到编码器坐标系的方向系数，与串口下行符号 `+1` 是两回事，已在配置/代码中长期验证，勿混改）。
- 输出 `Pose(yaw_deg, pitch_deg, distance_m, valid, reproj_px, quality, reject_reason)`；trace `ext.pose` 记录这些字段。

### 5.4 Governor（`track_governor.py`）+ 自适应增益
- 三态 TRACK/COAST/LOST；LOST 时即使 `pose.valid` 也立即用 P 提交（2026-12-26 改，重捕首段不盲等、去 D）。
- 自适应增益（`gain_scales`）：死区 0.12°；中误差阈值 0.6°（kp×1.4、step×1.6）；大误差阈值 3.0°（kp×1.7、step×2.5）。
- `--yaw-damp 0.02`。

### 5.5 KF 预测（`yaw_filter.py`）
- yaw：`q=30, r=0.30, gate_chi2=16, max_jump=12°, lead_rate_gate=8.0°/s`（预测直控模式下实际有效门限由 `--center-pred-rate-gate` 覆盖为 2.0）。
- pitch：`q=6.0, r=0.9, gate=9.0, lead_rate_gate=3.0°/s`。
- `lead_ms=35`（`lead_y = max(0.035, age+link_delay)`），`pitch_lead_ms=10`（`lead_p = max(0.010, age+link)`）。
- `predict` 仅在 `|rate| ≥ lead_rate_gate` 时加 `rate*dt`；`max_extrap_s=0.25`。
- 帧元数据后处理：`dist_alpha=0.08`，距离跳变 >0.25m 时保护更新。

### 5.6 中心伺服（`live_simfire.py`，核心）
参数（`follow_test.sh` 默认 → 进程命令行可见）：
| 参数 | 默认 | 说明 |
|---|---|---|
| `--center-servo` | 开 | 屏幕中心视觉伺服 |
| `--center-kp` / `--center-yaw-kp` | 0.14 / 0.14 | pitch/yaw 比例系数 |
| `--center-kd` | 0.12 | D 项（超前时间系数；重捕首段自动置 0） |
| `--center-ki` / `--center-i-max` | 2.0 / 3.0° | 旧 PI 路径参数（当前 pacer 路径主要用 P+D） |
| `--center-max-step` | 0.5° | 单视觉帧最大增量（再乘 dt_k、增益档位） |
| `--center-deadband` | 0.12° | 像素误差死区 |
| `--center-send-hz` | 100 | pacer 下发频率 |
| `--center-pred-abs` | **开**（`--no-center-pred-abs` 关） | yaw 用 KF 预测绝对目标直控 |
| `--center-pred-rate-gate` | 2.0°/s | 预测模式下 KF 外推速度门限 |
| `--center-pred-extra-lead-ms` | 0 | yaw 额外提前量（ms，可微调增加预判） |
| `--cs-yaw-slew-rad` | **0.5 rad/s** | yaw 出口硬限速（28.65°/s；任意 20ms 窗 ≤0.01rad） |
| `--cs-presync-after-s` | 0.35 s | 连续无有效观测超过此值才冻结进预同步（短丢检保持上一目标） |
| `--no-roi`(未开) | ROI 开 | `margin=max(210, 2.5*max(bw,bh))` |

**yaw 路径（预测直控，2026-12-26 新增）**：
- `pose.valid` 帧：`yaw_cmd = smoother.predict(t_cap + lead_y)`；`cs_track_des[0] = _wrap180(yaw_cmd + rate*extra_lead)`。
- `_cs_send_safe` 非预同步分支检测到 `cs_track_des[0] is not None` → 调 `AbsTargetAccumulator.step_to_abs(ty_des, dp, now, fb_y, fb_p)`：
  - yaw 候选直接取 `ty_des`（不再靠像素误差积分慢爬），与上一拍实发值过 `_limit_to_ref` 硬限速；
  - pitch 仍按 `tp_c = p - dp` 累计增量（`dp` 是 pacer 分摊的 `c_dpitch`），**pitch 控制律完全未变**（电控实测达标）。
- 丢检帧 `cs_track_des[0] = None`，回退原 pacer 保持/0.35s 预同步。

**像素误差计算**：
`c_err_yaw = deg(atan2(cx - u_c, fx))`（>0 偏左 → 正 yaw 增量左转）；`c_err_pitch = deg(atan2(cy - v_c, fy))`（>0 偏上 → 正 pitch 增量抬头）；`u_c,v_c` 为角点均值或 bbox 中心。
P+D：`c_dyaw/c_dpitch = clamp(kp*gain*dt_k*err + d, ±my_inc)`，`dt_k = clip(dt_tick/0.030, 0.2, 2.0)`。

### 5.7 DeltaPacer + AbsTargetAccumulator（`delta_pacer.py`，出口安全）
- `DeltaPacer(send_fn, hz=100, max_chunk_deg=1.5, corr_gain=0.2, flush_idle_s=0.035)`：
  - `submit(dy, dp, dt)`：记 `rate=delta/dt`、`pending+=delta`，并自动解冻。
  - `_next_chunk()`：`dy = rate*period + pending*corr_gain`，clamp ±`max_chunk`，`pending-=dy`（守恒）；冻结或闲置 >35ms 时排空残余后发 0。
  - `freeze()`：冻结，供预同步/待机；不是永久，`submit` 自动解冻。
- `AbsTargetAccumulator(resync_gap_s=0.25, yaw_lim, pitch_lim, slew_yaw_rad_s=0.5, slew_pitch_rad_s=1.0)`：
  - `SLEW_RAD_S=1.0`(pitch)、`SLEW_YAW_RAD_S=0.5`、`SLEW_DT_CAP_S=0.012`（单拍预算封顶 12ms，数学保证任意窗口 `|Δ| ≤ slew×Δt`）。
  - `fb_is_fresh(st, now)`：`valid` 且 `now - t_recv ≤ 0.05s`（且**不看 status/fault**）。
  - `step_presync(now, fb_y, fb_p)`：非跟踪/冻结态向最新鲜编码器角**限速收敛**（不夹软限位）；稳态后目标=编码器，保证手拨 ZERO→BACK 缓存目标≈当前编码器角。反馈 0.05–0.15s 抖动时重发 `last_out` 保活，超 0.15s 停发交看门狗。
  - `step_track(dy, dp, now, fb_y, fb_p)`：主动跟踪增量累计；预同步/停发超时首拍从编码器起步但 `_slew_ref` 不重置；候选夹软限位后 `_limit_to_ref`。
  - `step_to_abs(ty_des, dp, now, fb_y, fb_p)`：yaw 预测绝对目标直控（pitch 增量同 `step_track`）。
  - `_limit_to_ref`：唯一下行硬限速收口，相对 `_slew_ref`（上一拍成功发送值）限制每拍变化。
  - `apply_assert(out_y, out_p, now, fb_p)`：恢复窗口（0.5s）内 `|pitch_abs - 编码器| > 0.03 rad` 强制改发编码器 pitch 并打 `WARN [ABS_ASSERT]`。
  - `commit(y, p, now)`：**仅串口写成功后调用**，推进 `y/p/_slew_ref/last_tx`。
- 非跟踪逻辑：启动未锁/待机/丢检超 0.35s 后 pacer `freeze()` → 走预同步；丢检 <0.35s 不 freeze，pacer 平滑保持上一绝对目标。

### 5.8 SerialLink（`serial_link.py`）
- 发送线程/状态线程；`send(yaw_deg, pitch_deg, fire, flags, force=True)`：`encode_target` → 写串口 → 成功后才 `self.seq = (self.seq+1)&0xFF`。
- `state_at(t_cap)`：按曝光时刻插值编码器角（PnP 基准）；`state()` 最新反馈。
- 序列断流/重连抛 `SerialLinkError`，上层 `_cs_send_safe` 捕获记日志继续，不退出。

---

## 6. 一键启动脚本 `scripts/follow_test.sh`

流程：
1. 杀旧 `autoaim.live_*` 进程（等退出防相机占用）与旧浏览器预览 profile；
2. 找 USB 串口（`/dev/serial/by-id/*` `/dev/ttyUSB*` `/dev/ttyACM*`），无则提示 `check_link.py --list` 退出；
3. `AA_VISION_CHECK=1`（默认）→ `vision_selfcheck.py` 抓 3 帧；`SKIP_CENTER!=1` → `serial_center.py` 回悬停角；
4. 启动 `python -u -m autoaim.live_simfire ...`（参数见下方环境变量表），后台跑；自动打开 3 个浏览器窗口（`:1` DISPLAY）；结束后 `plot_session.py` 出图到桌面。

常用环境变量（全部可覆盖做 A/B）：
| 变量 | 默认 | 作用 |
|---|---|---|
| `AA_GPU_VENV` / `PY` / `AA_DEVICE` | `/opt/autoaim-gpu-venv` / venv python / `cuda` | 解释器与检测设备（脚本解释 `--detector-device` 时实际传 cuda/trt） |
| `AA_EXPOSURE` / `AA_FPS` | 9000 us / 100 | 曝光与帧率 |
| `AA_EXPOSURE_CALIB` / `AA_TARGET_MEAN` / `..._MIN/_MAX/_TOL` | 1 / 110 / 2000–9000 / 10 | 启动前自动曝光标定 |
| `AA_VISION_CHECK` | 1 | 启动前视觉自检 |
| `SKIP_CENTER` | 0 | 1 跳过回中 |
| `AA_FILTER` / `AA_KF_Q` / `AA_KF_R` / `AA_KF_GATE` | kf / 30 / 0.30 / 16 | yaw KF |
| `AA_PITCH_KF_Q` / `_R` / `_GATE` / `AA_PITCH_RATE_GATE` | 6.0 / 0.9 / 9.0 / 3.0 | pitch KF |
| `AA_RATE_GATE` | 8.0 | KF 外推门限（预测直控时 yaw 被 `center_pred_rate_gate` 覆盖） |
| `AA_LEAD_MS` / `AA_PITCH_LEAD_MS` | 35 / 10 | 提前量 |
| `AA_HOLD_MS` | 200 | 丢检保持目标窗口 |
| `AA_SEND_HZ` | 100 | 下发节拍 |
| `AA_LOCK_GRACE` | 0.6 | TargetLock 宽限期 |
| `AA_CENTER_SERVO` | 1 | 0 关闭中心伺服（退回旧 `cmd_tx` 路径，不推荐） |
| `AA_CENTER_PRED_ABS` | **1** | 0 关闭 yaw 预测绝对目标直控（回退像素 P 增量） |
| `CENTER_PRED_RATE_GATE` | 2.0 | 预测 KF 外推门限 |
| `CENTER_PRED_EXTRA_LEAD_MS` | 0 | 额外提前量（可试 10–20） |
| `CENTER_KP/YAW_KP/KD/KI/MAX_STEP/DEADBAND/SEND_HZ` | 0.14/0.14/0.12/2.0/0.5/0.12/100 | 中心伺服参数 |
| `AA_YAW_DAMP` / `AA_DIST_ALPHA` | 0.02 / 0.08 | |
| `AA_TX_TRIGGER` / `AA_TX_DEADBAND` / `AA_TX_PITCH_DEADBAND` / `AA_TX_MAX_STEP` / `AA_TX_DOUBLE_SEND` | frame / 0.03 / 0.12 / 1.4 / 0 | 旧直发通道参数 |
| `AA_VIEW` / `AA_PREVIEW_PORT` / `AA_NO_DISPLAY` | 1 / 8090 / 1 | 预览 |
| `AA_SIM_PITCH_COMP` | off | 仿真弹道补偿（不影响中心伺服串口输出） |

> 注意：`follow_test.sh` 末尾还有 `--sim-plate small --sim-spin 0 --sim-plates 1 --sim-distance 3.81 --sim-azimuth -9.0 --sim-armor-radius 0.35 --sim-gate track`——**这是仿真发弹统计用的靶机参数，不真发弹**。

---

## 7. 安全红线（不得违反）

1. **本程序恒不真发弹**：所有 `link.send(..., fire=False)`；`simfire` 只是离线弹道命中统计。不要改 `fire=True` 或接发弹机构。
2. **`angle_unit` 必须 `rad`、固件必须绝对角**：严禁 `deg1000`、严禁绝对角视觉 + 旧增量固件混跑（会顶限位）。
3. **离线限速不可破**：yaw 出口 0.5 rad/s、pitch 1.0 rad/s、`_limit_to_ref`（`SLEW_DT_CAP_S=0.012`）为电控验收硬指标（20ms 窗 ≤0.01 rad）；所有分支（预同步/重同步/直控/恢复）都必须经过它，`commit` 只在写成功后。
4. **反馈新鲜度 ≤0.05s**；超 0.15s 停发交给 C 板看门狗；不盲发。
5. **不得用 `status` / `fault` 触发任何重同步/重置**（红线，有 AST 单测守护）。
6. **`serial_center.py` 不得发 `pitch=0`**：abs 模式下 0 是抬头极限方向（机械下限 ~16°），会把云台打限位；使用 `yaw=0°, pitch=62.5°`。
7. **不要动 pitch 控制律**（电控实测已 100% <0.01 rad）；调参只调 yaw 侧。
8. 改完必跑 `tests/test_all.py` + `tests/test_governor_prediction.py`（Bruce 上），并核对本地/远端 MD5 一致。

---

## 8. 测试与验证

### 运行方式（在 Bruce 上，需要 venv/numpy）
```bash
ssh bruce "cd /home/bruce/autoaim/autoaim_competition && python3 tests/test_all.py 2>&1 | tail -3"
ssh bruce "cd /home/bruce/autoaim/autoaim_competition && python3 tests/test_governor_prediction.py 2>&1 | tail -2"
# 全量（含环境相关项）
ssh bruce "cd /home/bruce/autoaim/autoaim_competition && python3 tests/run_all.py 2>&1 | tail -20"
```
当前基线：`test_all.py` **166/166 PASS**、`test_governor_prediction.py` **45/45 PASS**、`py_compile` 通过。
`run_all.py` 里另有既有失败项（与本次改动无关）：缺 `/home/bruce/models/rm4pt/rm4pt_best.onnx` 旧路径、缺 `detection_model_params.json` 标定文件、录像帧数计数差 8 帧、`test_metrics` 合成门槛、`test_hil` 的预期断流报错输出。交接时**不要**把它们当新回归。

### 真机联调观察指标（看 `/tmp/bruce_follow_latest.log` 与网页 `/a`、`/view/c`）
- `t=... dets=... hit=... mode=roi/full dist=... yaw_raw ... yaw_cmd ... pitch_raw ... pitch_cmd ... lat=~5ms age=~10ms lead=35ms hold=N lock=T.. state=(yaw,pitch) dyaw=.. dpitch=.. cerr=(..) status=0x01 fault=0 tx=...`
- 正常：`status=0x01, fault=0`；`lat<10ms, age<15ms`；`mode=roi` 为主；`lock` 稳定；`cerr` 收敛到 0 附近；`center_pacer_stats.measured_hz≈100, max_gap_ms<15, send_fail=0`；`abs_guard` 统计 `slew_clamped` 正常、`guard_forced=0`、`resyncs` 少。
- trace 关键字段：`ext.det_list`（每框 id/conf/bbox）、`ext.pose`（valid/quality/reject_reason/reproj_px）、`pred`（MotionPredictor 输出）、`tx_yaw/tx_pitch`（真实实发）、`c_err_yaw/c_dyaw`、`state_yaw/state_pitch`、`gov/hold/lock/lock_switch`。
- 离线 trace 回放验证思路：按 `ext.det_list` 构造 `Detection` 顺序喂 `TargetLock`，比较 `selected=None` 比例与切换次数（本次改动用 012853 的 5.4 万帧序列验证：丢锁 23.6%→9.5%，切板 189→72）。

---

## 9. 关键修复时间线 / 踩坑记录（2026-12-24 → 12-26）

| 日期 | 现象/问题 | 根因 | 修复 |
|---|---|---|---|
| 12-24 | pitch 抬头、顶限位 | `angle_unit=deg1000` 误判（实为 rad×1e-4），环路增益 ×5.73 | 回 `angle_unit: rad` + 测试 `test_angle_unit_rad_physical` |
| 12-24/25 | pitch 顶 18°/23° 旧软限位 | 旧限位 `(-14,23)` 来自 deg1000 时代 | 改 `PITCH_SOFT_LIMIT_DEG=(18.33,73.34)`、yaw `(-48.13,45.84)` |
| 12-25 | 双板跳选、大板识别不上 | 旧副本抢检/宽松 grace/统一尺寸门限；ROI margin 80 裁掉大板 | 位置优先关联 + 粘滞锁 + ROI margin 170→210 + 窄→宽升级（后被正对相机规则替换） |
| 12-25 | 下发只有 22–25Hz、yaw 4.4Hz 极限环 | 主循环直发 + 30ms 门限量化 + kd=0.7 超前 0.15s | 100Hz DeltaPacer 发射律 + kd=0.12 + dt 归一化 + 自适应增益收敛 |
| 12-25 | 增量→绝对角迁移 | 电控改 abs | `AbsTargetAccumulator` + `_cs_send_safe` abs 分支 + `angle_mode: abs` |
| 12-26 00:33 | 启动瞬间到限位、云台锁死 18° | `serial_center.py` 写死 `send(0,0)` 在 abs 下=目标 pitch 0 rad→打机械下限；主程序首帧/冻结期把限位当保持目标 | `serial_center.py` 改回 62.5° 限速回中；`serial_center` 打限位后无扰重同步不再发生；`cs_pacer` 提前到 `link.open()` 后启动避免 300ms 看门狗空窗 |
| 12-26 01:00 | 电控反馈 yaw 换向 2.58→3.37 次/s、单帧跳变 0.0387 rad | ① `step_presync` 无相对上一拍限速，丢检第 1 帧就 freeze 跳回编码器；② `gov=LOST` 盲等 3 帧再带大误差突冲；③ 限速 dt 无上限 | 统一 `_limit_to_ref`（dt 封顶 12ms）、yaw/pitch 独立限速 0.5/1.0、`step_presync` 限速收敛、pose.valid 不再盲冻、丢检 0.35s 内保持不 freeze。回放 20ms 跳变 max/p99 → 0.0100 rad |
| 12-26 01:1x | 一板前转一板后转仍锁旧板 | 旧升级条件 `w/h<1 且 ≥2.2×` 太死 | 正对相机选择（宽≥1.25×、w/h≥1.20×、连续4帧、驻留0.35s） |
| 12-26 01:2x | 识别到板但 predict 像“只在快出视野才发生” | 中心伺服纯像素误差 P（误差<0.12°速率 0.18°/s、0.12–0.6°仅 3.5°/s），KF 预测角未接入；`lead_rate_gate=8°/s` 关闭低速外推 | yaw 预测绝对目标直控 `step_to_abs` + `cs_track_des`；`center_pred_rate_gate=2.0`；pitch 不动；pacer 保持/预同步不变 |
| 12-26 01:26 | 一识别到板就 FATAL 退出 | `wrap180` 拼写错（应为 `_wrap180`）；另 `cs_pacer` 闭包未绑定先被线程读到 | 改 `_wrap180`；`cs_pacer=None` 预绑定；加 AST 回归红线 |
| 12-26 01:3x | 画面上 PRED 只在正中轴/云台不转时出现 | ① `target_lock.py` 云台平移补偿 `dx/dy` 符号全反（实测 `du/dyaw>0, dv/dpitch<0`），云台一转航迹被反向推 2 倍位移→超半径丢锁→`selected=None`→`pose=None`→不画 PRED、停预测；② `_find_continuation` 固定 83px 不随丢失放宽 + 同位置框宽 27↔53（1.96>1.9）被拒，白等 0.6s grace | 改 `dx=+dyaw*px, dy=-dpitch*px`；接续半径对齐 `_radius_for` 放宽；位置重合豁免（宽比 0.5–2.0）。回放：丢锁 23.6%→9.5%（真漏检 7.8%）、切板 189→72 |

---

## 10. 当前现场状态与待验证 / 已知限制

### 当前现场
- Bruce 最新一轮：**2026-12-26 01:41:42 启动**（`follow_20261226_014142`，含 §9 最后两项修复后的代码），日志显示 `lock=T108 reidentified`、`cerr=(-0.18,+0.00)`、`lat=8.7ms age=13.6ms` 正常。
- 本地与远端已同步的文件：`live_simfire.py`、`delta_pacer.py`、`target_lock.py`、`serial_center.py`、`protocol.py`、`follow_test.sh`、`test_all.py`（每次部署均 MD5 核对）。
- 若新接手需要从干净状态开始：先确认 C 板固件为绝对角版（`AIM_PITCH_SIGN=+1`），再桌面一键启动。

### 待验证 / 后续建议（按优先级）
1. **实机回归验证最新两刀**：重启「开始跟随测试」后观察横向跟踪（靶车/旋转靶）过程中画面上 `PRED` 黄框是否持续出现、`lock` ID 不再每秒暴涨、`locker` 切换日志减少；与电控复测 yaw 换向次数/s 与 20ms 跳变。
2. **双板旋转选择实机验收**：正对相机规则（1.25×/1.20×/4帧/0.35s 驻留）目前只有单测与回放支撑，需在真实旋转靶（两板一正一侧、转速变化）上确认既切到更正对板又不来回摆；必要时微调 `FACE_MIN_DWELL_S` / `FACE_FRAMES`。
3. **数字标签与按号选板（能力已具备、UI/策略未做）**：`Detection` 已带 `num`（one..five/sentry/outpost/base/not_armor）和 `color`；预览框未显示。若要显示，改 `live_simfire.py` 绘制处加上 `d.num` 即可；若要“指定打某号/排除某号”，在 `TargetLock` 选板/候选过滤加条件，但建议只在宽正对板（宽≥30px、conf≥0.7）上用，窄侧视板数字易误分类，不要硬否决。
4. **MotionPredictor 自转/移动前馈**：`spin/move` 在当前仿真配置（`sim-spin=0, sim-plates=1`）下几乎不触发（上一跑 spin_on 7.6%、move_on 20.6%）；实机对小陀螺/平移靶才真正验证。`pred_ff_scale=0.6` 在中心伺服中仍受 `my_inc` 限幅，若 yaw 预测直控已足够可考虑关闭（`--no-pred-split`）做对照。
5. **弹道补偿一致性**：中心伺服 pitch 走像素误差闭环，不吃弹道偏置（`sim_pitch_comp=off`，`fire` 恒 0）；3.81 m 处若开仿真发弹统计显示偏低（`crossed_plane_miss`）属预期，与真机发弹无直接关系。发弹前需另设发射角偏置表。
6. **run_all 既有失败项清理**：补权重旧路径、标定 json、视频计数与 metrics 门槛；仅影响 CI 完整率，不影响真机链路。
7. **运动补偿参数的标定依据**：`dx/dy` 方向已由 012853 实测回归确认；`px_per_deg = fx*pi/180 ≈ 22.71 px/°` 来自内参 fx=1301.3619（全幅），回归斜率仅 11.3 是因 \|dyaw\| 含云台反馈滞后/滤波，方向正确即可；若更换镜头/分辨率需重标内参（见 `docs/外参标定指南_重装_20261223.md`）。

---

## 11. 接手快速清单（Checklist）

- [ ] 能 `ssh bruce`，确认 `pgrep -af autoaim.live_simfire` 与 `/tmp/bruce_follow_latest.log` 正常；
- [ ] 通读 §4（协议/坐标/红线）与 §5.6–5.7（中心伺服/pacer/限速）；
- [ ] 在 Bruce 跑通 `tests/test_all.py`（166）与 `tests/test_governor_prediction.py`（45）；
- [ ] 桌面「开启跟随程序」一键重启，看 `/a` 页面 `PRED` 黄框与 `lock` 号，看 `/view/c` 时序；
- [ ] 与电控确认固件版本（绝对角 + `AIM_PITCH_SIGN=+1`）与 `status=0x01/fault=0`；
- [ ] 做一轮手动 ZERO→BACK 切换 + 横向移动靶测试，核对 §8 指标；
- [ ] 检查 `follow_test.sh` 环境变量是否被现场改过（以实际 `pgrep -af` 命令行参数为准）；
- [ ] 需要回滚时用 Bruce `backup_20261226_*` 目录覆盖对应文件。

### 常用命令速查
```bash
# 看现场
ssh bruce "pgrep -af autoaim.live_simfire; tail -40 /tmp/bruce_follow_latest.log"
# 重启（先停再开）
ssh bruce "pkill -f 'autoaim.live_' || true"
# 桌面点「开启跟随程序」；或 ssh 直接跑：
ssh bruce "cd /home/bruce/autoaim/autoaim_competition && DISPLAY=:1 scripts/follow_test.sh"
# 同步本地改动（示例）
scp autoaim/live_simfire.py autoaim/delta_pacer.py autoaim/target_lock.py bruce:/home/bruce/autoaim/autoaim_competition/autoaim/
scp scripts/follow_test.sh bruce:/home/bruce/autoaim/autoaim_competition/scripts/
scp tests/test_all.py bruce:/home/bruce/autoaim/autoaim_competition/tests/
# 看 trace 某字段
ssh bruce "python3 - <<'EOF'
import json
for line in open('/tmp/bruce_follow_latest_trace.jsonl'):
    d=json.loads(line)
    if d.get('type')=='frame' and d.get('lock_switch'): print(d['t'], d.get('lock'))
EOF"
```

---

*本文档由 2026-12-24 ~ 2026-12-26 的协作排查/修复记录与现场核对整理；与 `README.md` / `FIRMWARE_V1.3_COMPAT.md` 冲突处以本文档与当前代码、现场启动参数为准。*
