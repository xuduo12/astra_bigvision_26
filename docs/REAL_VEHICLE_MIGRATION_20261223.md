# 真车迁移完整路线与实施进展（2026-12-23）

> 目标：把本轮仿真/离线研究中被验证有效的视觉技术（写实装甲板检测、模糊不变角点、
> 曝光感知 ROI 去模糊、分级放量门控）**安全地**迁移到真车链路（大恒相机 + ONNX 检测 +
> PnP/跟踪/串口），默认不影响现有基线；离线验证可复现，真车验证有明确门槛与回退开关。
>
> 原则：**不改 PnP / 跟踪 / 安全门 / 开火逻辑**；默认关闭（`detector.live_deblur.enable=false`）；
> 任何异常回退原检测；只接受已验证的 `exposure=uniform`；编码曝光仅留离线研究，待频闪快门硬件。

---

## 1. 资产盘点：哪些技术迁到真车、哪些只留离线

| 模块 / 技术 | 仿真期作用 | 真车去向 | 状态 |
|---|---|---|---|
| `autoaim/armor_art.py` | 程序化写实装甲板贴图、透视绘制、PNG 导出 | **不参与在线推理**；用于 P6 离线生成写实纹理训练/域适应数据 | 已完成（离线） |
| `autoaim/deblur.py`: `motion_psf` / `apply_blur` / `richardson_lucy` / `wiener_deconv` | 运动模糊建模与反卷积 | 被 `real_vision.py` 调用：曝光感知 PSF（只对 ROI 反卷积） | **已接入（P1）** |
| `autoaim/deblur.py`: `edge_profiles` / `refine_quad_lines` / `_fit_line_tls` | 模糊不变 50% 上升沿 + TLS 直线拟合角点 | 被 `real_vision.py` 调用：角点精修（分级 A 档） | **已接入（P1）** |
| `autoaim/deblur.py`: `detect_plate_quad` | 图像域亮度自适应阈值 + 轮廓直线拟合检测 | 离线基准/测试替身；真车仍用 ONNX 检测器（不做替换） | 已验证 |
| 多帧配准 / TPS / 曝光内 dense flow / 时空反卷积 | 离线闭环提升（仿真） | 需在线跟踪器/多帧缓存与目标关联，列 P5 研究项，**不在 P1 在线链路** | 待评估 |
| 编码曝光（`c21/a25/lit15/r25`）+ 轨迹先验 | 离线公平对比有效 | 真机需**频闪快门/LED 调制硬件**与曝光同步；列 P5，默认禁用 | 待硬件 |
| `Frame.exposure_s / t_capture / origin` | 曝光中点与帧元数据契约 | 真机链路数据契约（大恒读取曝光、ROI 原点、ROI 跟踪透传） | **已完成（P0）** |
| `detector.live_deblur` 配置 | —— | 真机 YAML 配置块（3 份配置均加，默认关闭） | **已完成（P0）** |
| `--live-deblur off|refine|deblur` | —— | 现场 A/B 放量开关（不编辑 YAML） | **已完成（P2/P4）** |
| `live_deblur_stats`（trace/日志） | —— | 退出时写 `trace.meta` 与日志，含 applied/errors/skipped 计数与耗时 | **已完成（P0）** |
| `scripts/nuc_preflight.py` | —— | 预检新增 `deploy.live_deblur` 项（关闭=PASS；coded=WARN） | **已完成（P0）** |

---

## 2. 分阶段路线（P0 → P6）

### P0 安全接入基线（已完成）

- 数据契约：`autoaim/types.py::Frame` 增加 `exposure_s`（秒，0=未知）与 `origin`（本帧图像左上角在整幅传感器图中的坐标，ROI 裁剪时=偏移）；`DahengCamera.read()` 写入 `exposure_s=config.exposure_us*1e-6`、`t_capture=t_grab-0.5*exposure_s`；自适应曝光/启动曝光标定均回写 `cfg["camera"]["exposure_us"]`，`DahengCamera.cfg` 同引用故每帧取到最新曝光。
- 真机循环透传：`live_follow.py` / `live_simfire.py` 的 ROI 裁剪路径构造 `Frame(crop, ..., origin=(x0,y0))`，保留曝光时长/曝光中点/整幅原点。
- 安全默认：三份配置（`competition_live.yaml` / `competition_fieldtest.yaml` / `competition.yaml`）新增 `detector.live_deblur`，`enable: false`；`maybe_wrap_detector` 在关闭时**直接返回原检测器对象**（零包装/零开销/行为等价）。
- 可观测：`trace.meta["detector"]["live_deblur"]` 记录开关与参数；退出时 `trace.meta["live_deblur_stats"]` + 日志 `live_deblur stats: {...}`；`nuc_preflight.py` 新增 `deploy.live_deblur`。

**验收（已完成）**：`test_real_vision.py` 36/36 PASS（含关闭态直通、`build_detector` 类型等价）；`test_all.py` 105/105、`test_record.py` 45/45 通过。

### P1 真机视觉前端 v1（已完成）

新增 `autoaim/real_vision.py`，包装在现有检测器外层（`ThresholdDetector`/`OnnxDetector` 均可用）：

1. **曝光感知 ROI 去模糊**（分级 B 档）：
   - 速度先验：对最近最多 4 帧中最高置信目标做跨帧最近邻关联，再对时间-中心坐标做线性回归得 `v=(vx,vy)`（抑制单帧角点噪声放大到 `blur_len=|v|·exposure_s`）；
   - 门控：无曝光 → `no_exposure`；先验不足/过期 → `no_prior` / `stale_prior`；`blur_len < min_blur_px` → `too_sharp`；`blur_len > max_blur_px` → `too_blur`；ROI 越界/过小 → `prior_out_of_frame` / `roi_small`；
   - 只对预测 bbox + `roi_margin·max(w,h)+roi_pad_px` 的 ROI 裁剪做 RL / Wiener 反卷积，再送底层检测器，检测结果坐标按 ROI 偏移还原（含 `origin` 链式映射）；
   - 配置 `rl_iters` 控时延，异常一律回退原帧检测（`reason=error`、`stats.errors++`）。
2. **角点直线拟合精修**（分级 A 档）：调用 `refine_quad_lines`（50% 上升沿 + Cauchy IRLS TLS），带守卫：短边 `< refine_min_edge_px` 跳过、NaN→invalid、最大位移 `refine_max_shift_px`、面积比 `1/refine_max_area_ratio..refine_max_area_ratio`、凸性检查；失败保留原检测角点并计入 `refine_rejected`。
3. **关键实测修正：反卷积后默认不再做 50% 上升沿精修**（`refine_after_deblur: false`）。离线基准显示 RL 振铃会偏置 50% 交点，使 12 px 模糊下角点 RMS 由 1.65 恶化到 2.2–2.6 px；关闭后为 1.58 px。因此精修只在未触发反卷积的帧上生效。
4. **分级开关**：`enable`（总开关）→ `deblur`（false=只精修不反卷积）→ `refine_corners`；对应 CLI `--live-deblur off|refine|deblur`。
5. **观测**：`DeblurDetector.last_meta` 给出 `reason/blur_px/angle_deg/roi/deblur_ms/detect_ms/total_ms/refined/refine_rejected`；`summary()` 聚合 `frames/applied/errors/refined/refine_rejected/skipped` 与均值耗时。

**验收（已完成，离线合成写实板）**：`tests/test_real_vision.py` 36/36 PASS；清晰运动序列中第 3 帧起 `applied`，估计 `blur_px=5.9–6.5`（真值 6 px）、`angle≈0°`；整幅角点 RMS 1.54→1.18 px（精修+去模糊）；全部门控/异常回退/守卫分支覆盖。

### P2 离线基准与阈值标定（工具已完成，待真实数据复标）

新增 `tools/live_vision_bench.py`：合成“写实装甲板 + 匀速运动 + 曝光模糊”序列，对比
`baseline / refine / deblur` 三档的检出率、角点 RMS（均值/p90）、应用帧数、去模糊与总耗时。

```bash
python3 tools/live_vision_bench.py --json /tmp/live_vision_bench.json
python3 tools/live_vision_bench.py --speeds 120,300,600 --exposures 5,10,20,40 --frames 12
```

**实测（本机 CPU，640×480 画布，板 128×50 px，10 帧，60 fps，噪声 σ=1.5，`rl_iters=6`；全部配置检出率 1.000）**：

| 真模糊 | 工况（速度×曝光） | baseline RMS | refine RMS | deblur RMS | 结论 |
|---:|---|---:|---:|---:|---|
| 1.5 px | 300×5 ms | 0.83 | **0.57** | 0.83※ | 精修收益大，反卷积无益 |
| 3 px | 300×10 ms | 0.83 | **0.57** | 0.82※ | 同上 |
| 6 px | 300×20 ms | 1.20 | **0.90** | 0.95※ | 精修最优 |
| 10 px | 500×20 ms | 1.54 | 1.71 | 1.70 | 中等模糊收益有限 |
| 12 px | 300×40 ms | 1.67 | 1.70 | **1.58** | 小幅收益 |
| 20 px | 500×40 ms | 2.94 | 2.42 | **1.35**（p90 2.43） | 大模糊显著收益 |

※ 基准中 `deblur` 档为对比强制放开 `min_blur_px=1.2` 的结果；**现场 YAML 已按此设 `min_blur_px: 8.0`**，小于 8 px 的帧只走精修（`refine` 列），大于 8 px 才反卷积。均值耗时（单帧）：baseline ≈2.1 ms；refine ≈4.5 ms（+2.3 ms，不改图像）；deblur 额外 +6–27 ms（ROI 约 338×258，随模糊长度增加）。

**`rl_iters` 观察**：12 px 模糊下 6 次迭代欠收敛（RMS 1.58–2.22 波动，20 次迭代可到 1.11–1.47）；20 px 下 6 次迭代已足够（0.95）。真机 `rl_iters` 建议先 6–8，若实际目标模糊常落在 10–14 px 可在 NUC 上用 bench 对比后再调高，代价是 ROI 反卷积耗时近似线性增长。

**YAML 基线（已写入三份配置）**：`enable: false, deblur: true, mode: rl, rl_iters: 6, min_blur_px: 8.0, max_blur_px: 24.0, exposure: uniform, refine_corners: true, refine_after_deblur: false, max_age_s: 0.20`。

### P3 台架 / 静态与运动靶验证（待现场执行）

1. **固定曝光基线采集（关闭前端）**：真实大恒 + 真实装甲板，分别 3 m/5 m，曝光 5/10/20/40/80 ms（`--exposure <us>`；每次同时 `--trace` 落盘，便于逐帧复盘）。
2. **A/B 同场对比**：同一段场景依次跑 `--live-deblur off` / `refine` / `deblur`（不改任何其他参数），对 trace/metrics 比对：检出率、PnP 重投影 RMS、位姿抖动（相邻帧 yaw/pitch 标准差）、每帧总耗时 P50/P95。
3. **动态工况**：云台低速/中速跟随、靶机旋转（对应 `spin4_144` 类运动）；观察 `live_deblur_stats` 的 `skipped` 分布与 `errors` 必须为 0 或 <0.1%。
4. **建议放量门槛（任一条不满足则停留当前档位）**：
   - 检出率不降（同一场景 ≥ baseline −0.5%）；
   - 有效帧角点/重投影精度不劣（目标：PNP 重投影 RMS 改善 ≥5% 或非劣 + 抖动下降）；
   - 时延：总帧时 P95 不超过基线 + 15 ms（refine 档目标 +5 ms 内），无 >2× 基线尖峰；
   - 稳定性：无崩溃、`errors=0`、回退日志可解释；`refine_rejected` 占比有记录且可接受。

### P4 真车分级放量（开关已就绪，按 P3 结果执行）

- **Stage A（仅精修）**：`--live-deblur refine`（或配置 `enable: true, deblur: false`）。零图像改动、+~2.3 ms；先把真实场景的角点/重投影稳定性跑 3 个 session 观察。
- **Stage B（ROI 反卷积 + 精修）**：`--live-deblur deblur`（或配置默认 `enable: true`）。只对 `blur_len ∈ [8, 24] px` 的帧触发；盯 `deblur_ms` P95 与 `applied` 占比。
- **即时回退**：`--live-deblur off`（或 YAML `enable: false`），无需改代码、无需重训；默认安全基线始终是关闭。
- 放量期间保持 `serial` 不接（或 `fire.enabled=false`）做视觉-only 录制，确认后再接入跟随；`fire` 安全门无任何改动。

### P5 在线能力深化（需要额外硬件/算法投入，未实现）

- **多帧融合 / TPS / 曝光内 dense flow**：当前 `real_vision` 是逐帧单帧处理；要在线用多帧需要跟踪器给出跨帧对应（实体 ID）与短时缓存，且旋转靶机的帧间形变已在离线证明需要 TPS 控制点；作为后续实验项，不混入 P1。
- **编码曝光**：需要频闪快门/LED 调制与曝光时钟同步（硬件改造 + 驱动）；当前配置若误设 `exposure=coded`，`nuc_preflight` 会 WARN。轨迹先验反卷积可复用 `deblur.trajectory_spacetime_deconv`，但同样待在线跟踪速度链建立后评估。
- **硬件时间戳**：当前 `t_capture = t_grab − 0.5·exposure_s`，`t_grab` 为主机收到时刻，未扣除读出/USB 传输延迟；P5 可接相机硬件时间戳/标定采集链路固定延迟，减小提前量误差（不影响 P1 前端逻辑）。
- **从跟踪器取速度**：当前速度先验来自检测中心的历史回归（最多 4 帧）；高速/短时遮挡下可由 `predictor` 的卡尔曼速度直接喂入（需接口改造，保持只读）。

### P6 数据闭环与域适应（下一步）

- 用真机录制 session（`scripts/record_session.sh` / `live_follow --record`）+ `tools/analyze_live_log.py` 复盘；
- 用 `armor_art.py` 生成多天气/多角度/多曝光的写实装甲板合成数据，做 ONNX 检测器微调/域适应（离线，不改变在线安全链路）；
- 依据真实数据重标 P2 的 `min_blur_px / max_blur_px / rl_iters` 与门限。

---

## 3. 当前已完成实现清单（代码 / 配置 / 测试）

- `autoaim/types.py`：`Frame.exposure_s`、`Frame.origin` 字段与默认值保持向后兼容。
- `autoaim/camera.py`：`DahengCamera.read()` 写入曝光时长与曝光中点。
- `autoaim/real_vision.py`（新，约 520 行）：`LiveVisionConfig`、`refine_corners_line_fit`、`DeblurDetector`、`apply_cli_override`、`maybe_wrap_detector`。
- `autoaim/detector.py`：导出 `maybe_wrap_detector`；`build_detector` 末尾按配置包装（默认关闭不包装）。
- `autoaim/live_follow.py` / `autoaim/live_simfire.py`：ROI 帧透传元数据；`--live-deblur off|refine|deblur`；结束时把 `live_deblur_stats` 写日志与 `trace.meta`；补齐 `--exposure-calib*` 参数。
- `config/competition_live.yaml` / `competition_fieldtest.yaml` / `competition.yaml`：`detector.live_deblur` 配置块（默认 `enable: false`、`min_blur_px: 8.0`、`max_blur_px: 24.0`、`refine_after_deblur: false`）。
- `scripts/nuc_preflight.py`：新增 `deploy.live_deblur` 预检项。
- `tools/live_vision_bench.py`（新）：离线基准（`--speeds/--exposures/--frames/--json`）。
- `tests/test_real_vision.py`（新）：36 项检查（配置/包装/直通/去模糊序列/门控/异常回退/精修守卫/分级开关/CLI 覆盖）。

**复现命令**：

```bash
python3 tests/test_real_vision.py                 # 36/36 PASS（离线合成写实板）
python3 tools/live_vision_bench.py --json /tmp/lvb.json
# 端到端（合成相机验证配置/台架无硬件冒烟）：
python3 -m autoaim.live_follow --config config/competition_live.yaml \
  --source synthetic --detector threshold --no-display --seconds 1 \
  --live-deblur refine --trace /tmp/ld_trace.jsonl --log /tmp/ld_log.txt
```

---

## 4. 风险、限制与回退

| 风险 | 现状 / 缓解 |
|---|---|
| 曝光时长不准（读出延迟、外部改曝光） | `DahengCamera` 按当前 `cfg["camera"]["exposure_us"]` 每帧生成 `exposure_s`；自适应曝光/启动标定均回写该配置；P5 接硬件时间戳 |
| 速度先验误估 / 目标切换 | 4 帧线性回归 + `max_age_s`/`max_speed_px_s` 门控 + `too_blur` 回退；`skipped` 分布可观测 |
| RL 振铃偏置角点 | `refine_after_deblur: false`；角点精修守卫（位移/面积/凸性）；异常整体回退原检测 |
| 时延超预算 | ROI 局部处理 + `rl_iters` 受限 + `min_blur_px` 门限；`--live-deblur off` 即时关闭 |
| 编码曝光误开 | 默认 `uniform`；`nuc_preflight` 对 `coded` 给 WARN |
| 合成基准≠真实场景 | P2 为离线标定参考，P3 必须用真机大恒录制重新标定门限 |
| 与旧链路兼容 | 关闭时 `maybe_wrap_detector` 返回原对象；回归套件 `test_all`/`test_record` 已覆盖通过 |

---

## 5. 路线图状态一览

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 元数据契约、安全默认、配置块、trace/preflight 可观测 | ✅ 已完成 |
| P1 | `real_vision.py` 真机视觉前端（ROI 去模糊 + 精修 + 守卫 + 回退） | ✅ 已完成（离线验证 36/36） |
| P2 | 离线基准工具与门限标定 | ✅ 工具/基线完成，待真机数据复标 |
| P3 | 真机台架静态/运动靶 A/B 验收 | ⏳ 待现场（需相机/靶机） |
| P4 | 分级放量 A→B 与即时回退 | 🟡 开关已就绪，按 P3 门槛执行 |
| P5 | 多帧/TPS/编码曝光/硬件时间戳/跟踪速度先验 | ⏳ 待硬件与接口评估 |
| P6 | 真实数据闭环与写实纹理域适应训练 | ⏳ 待真机数据 |

---

## 4. 部署记录：Bruce 真机（2026-12-23 23:47）

- 目标机：`bruce@10.153.5.3`（`/home/bruce/autoaim/autoaim_competition`）；备份
  `/tmp/bruce_backup_realvision_20261223_234630.tar.gz`。
- 已同步（保留 Bruce 原协议/单位与其他既有状态，未带入本地未提交的弧度协议改动）：
  `autoaim/real_vision.py`、`autoaim/deblur.py`、`autoaim/armor_art.py`、`autoaim/types.py`、
  `autoaim/detector.py`、`autoaim/live_simfire.py`、`autoaim/live_follow.py`、
  `tests/test_real_vision.py`、`tools/live_vision_bench.py`、`docs/REAL_VEHICLE_MIGRATION_20261223.md`；
  三份配置仅新增 `detector.live_deblur`（`enable: false`）；`scripts/nuc_preflight.py` 仅新增
  `deploy.live_deblur` 检查（未带入弧度字段改造）。
- Bruce 上验证：
  - `tests/test_real_vision.py` **36/36 PASS**；`tests/test_all.py` **96/96 PASS**；
    `tests/test_simfire.py` **23/23 PASS**；`tests/test_record.py` 44/45（失败项为
    `git_rev=None`，因 Bruce 部署目录不是 git 仓库，与本改动无关）。
  - `tools/live_vision_bench.py` 4.07 s 跑完，数值与本机一致（6 px：refine 1.20→0.90 px；
    20 px：deblur 2.94→1.35 px）。
  - `scripts/nuc_preflight.py --deploy . --skip camera,serial,mcu`：17 PASS / 3 WARN / 0 FAIL，
    `deploy.live_deblur` = PASS（disabled 安全基线）。
  - 无头合成链路冒烟：`live_follow --source synthetic --detector-device trt --live-deblur refine
    --no-display --seconds 3 --trace /tmp/live_deblur_smoke.jsonl` → rc=0；trace meta 含
    `detector.live_deblur`（enable=true/deblur=false/refine_corners=true）与退出统计
    `live_deblur_stats`（frames=253/errors=0/skipped.deblur_off=253）。
  - 开关等价性：默认 `build_detector` 返回 `OnnxDetector`；`enable=true, deblur=false` 返回
    `DeblurDetector`。
- **硬件阻塞（P3 待现场）**：`gxipy` 枚举到 0 台大恒相机、`/dev/ttyUSB*`/`/dev/ttyACM*` 为空，
  因此真机静态/运动靶 A/B 尚未执行；接上相机后按 §P3 用 `--live-deblur off|refine|deblur`
  逐档录制 trace 比对，默认仍保持关闭。
