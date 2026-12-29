# AutoAim competition package（本机部署包 + 实机测试包）

相机识别 → 装甲 PnP 测距/测角 → 15B 串口 → 射击后弹道识别/拟合 → 二次修正，一条完整链。
**权重不随包分发**：`detector.model_path` 指向本机 ONNX。

## 打包（源码 / 带权重）

```bash
./scripts/package.sh                  # 源码包（不含权重）
./scripts/package.sh --with-weights   # 带权重包：weights/rm4pt_best.onnx + MANIFEST.txt
```

带权重包会把配置里的 `detector.model_path` 改写成 `weights/rm4pt_best.onnx`；
`weights/MANIFEST.txt` 记录 sha256/大小。**TensorRT engine 不打包**（需在目标 GPU 上导出）。

## 安装

```bash
cd deploy/autoaim_competition
./scripts/install.sh                      # venv + numpy/opencv/onnxruntime/pyserial/pyyaml
# 大恒相机另装 gxipy（Galaxy SDK python 绑定）
```

## 运行

```bash
# 1) 离线 dry-run（合成相机 + 虚拟 MCU，默认不开火）
./scripts/run.sh --config config/competition.yaml --seconds 5

# 2) 台架/靶场（会开火！两人制、急停）
./scripts/run.sh --config config/competition_live.yaml --seconds 30 --fire --armed

# 3) 离线回放
#    camera.driver=video, source=xxx.mp4, detector.backend=onnx
```

## 实机测试包（全部阶段写日志）

`scripts/field_test.py`（包装脚本 `scripts/fieldtest.sh`）把「预检 → 包内全部测试 → 云台跟随仿真 →
弹道逼真仿真逐发台账 → dry 全链路（含虚拟 MCU 发弹）→ ONNX 延迟基准 →（可选）实机」一次跑完，
**每个阶段、每条检查项、每发弹都落盘**：

```bash
# 离线全阶段（默认 config=config/competition_fieldtest.yaml，不碰硬件；约 1 分钟，含 HIL 20 次注入）
./scripts/fieldtest.sh --out build/fieldtest/run1
# 快速（跳过 HIL）
./scripts/fieldtest.sh --out build/fieldtest/run1_fast --fast
# 实机链路（大恒相机 + 真实串口，fire 仍关；加 --fire --armed --yes 才实弹）
./scripts/fieldtest.sh --live --config config/competition_fieldtest.yaml --seconds 5
./scripts/fieldtest.sh --live --fire --armed --yes
```

产物（`<out>/`）：

| 文件 | 内容 |
|---|---|
| `fieldtest.log` / `events.jsonl` | 文本总日志 / 结构化事件（阶段 start/end、检查项、指标） |
| `report.json` / `report.md` | 总结报告（PASS/FAIL、每检查项、产物清单） |
| `selftest_logs/` | 全部测试的 `*.log` / `*.jsonl` 与 `run_all_*.log`、`summary_*.json` |
| `gimbal_follow_{step,track,sine}.jsonl` + `*_metrics.json` | 云台跟随仿真逐拍轨迹 + 指标（step settle/超调、track/sine p95） |
| `ballistics_ledger.jsonl` | 逼真弹道逐发台账：3/5/7 m 各 30 发（指令/实际 v0 与延迟/风/采样轨迹/落点偏差 mm） |
| `ballistics_summary.json` / `ballistics_sample_5m.json` | 散布统计（均值/σ/p95/CEP50/角度 p95/v0σ/延迟σ）/ 单发采样轨迹 |
| `dry/`、`dry_fire/` | dry 全链路 trace + events + 弹道台账（dry_fire 用虚拟 MCU 发弹，每发一条台账） |
| `onnx_bench`（事件内） | ONNX 推理延迟 p50/p95/max、模型 sha256 |

阶段判据（失败即 `report.json` 的 `ok=false`、退出码 1）：
preflight 内参字段/ROI 裁剪一致/模型 sha256/磁盘；selftest `run_all.py` rc=0；
云台 step `settle≤0.5 s 且超调≤15%`（实测 settle=0.132 s / 超调 0%）、track 60°/s（p95=0.05°）与 sine 0.5 Hz±15°（p95=0.094°）`p95≤0.1°`；
弹道 3/5/7 m 各 30 发且落点 `p95 < 3·d·tan(max(σ_yaw,σ_pitch))`（按 15 m 实弹 σ=0.327°/0.391° 缩放：3 m<61、5 m<102、7 m<143 mm；实测 40.9/67.1/92.7 mm）、台账 90 条；dry `det>0`、fire 关 0 发、
延迟分位单调、事件含 startup/health/summary；dry_fire `shots==launches≥1` 且台账条数=发数；
ONNX `p95>0`。

## 终端客户端（TUI：运行测试 / 拉取窗口 / 设置）

`scripts/tui.sh`（等价 `python3 scripts/fieldtest_tui.py`）把测试包做成纯终端界面，面向 NUC 本机、
SSH 远程、无桌面环境；只用标准库（`termios/select/glob/tarfile`），无第三方依赖：

```bash
./scripts/tui.sh                 # 进入 TUI：←→ 切标签，↑↓ 选择，Enter 确认，q 退出
./scripts/tui.sh --plain         # 强制编号菜单（非 TTY 管道/CI 会自动降级）
./scripts/tui.sh --config config/competition_live.yaml
```

- 三个标签：
  - `运行测试`：全部测试（含/不含 HIL）、5 个单项测试、实机测试包（离线全阶段 / `--fast` / `--live` / `--live --fire`）、自定义命令；
  - `拉取窗口`：最新 `report.json` 结构化视图、`fieldtest.log` 尾部、`events.jsonl`、弹道统计+逐发台账、云台跟随指标、`summary_*.json`、日志浏览（`[ / ]` 切文件）、日志打包 `build/logs_bundle_<ts>.tar.gz`、产物路径清单；
  - `设置`：循环切换 `config/*.yaml`、输出目录、live 秒数、dry 秒数、ONNX 基准帧数。
- 键位：`←→/Tab` 切标签，`↑↓` 选择，`Enter` 确认，`Esc` 返回列表，`r` 刷新产物，`q/Ctrl-C` 退出（运行中 = 中止子进程）；
  内容窗口 `↑↓/PgUp/PgDn` 滚动、`[ / ]` 切换日志文件。
- 运行输出实时流式刷新（非阻塞排空管道，一次读尽可用字节）；结束后按 `Esc/↑↓` 回到列表；
  实弹项 `--live --fire` 必须输入 `YES` 二次确认；`finally` 保证异常/中断时恢复终端（退出备用屏、光标可见）。
- 非 TTY 或 `--plain` 时自动降级为编号菜单，同一套 `App.items()` 菜单与产物加载逻辑，SSH 断线/窗口过小也能用。

## 电控固件 v1.3（2026-12-16，协议 1 已确认）

- **重装平射 = 协议 1**（14B：AA55 │ CMD │ SEQ │ LEN=8 │ 8B │ 0xFF，无 CRC），下行默认 60 Hz（command_tx 独立线程，≥60Hz 目标；100Hz 短测正常但长跑后 C 板断流，可 `--send-hz` 调），状态 100 Hz；**角度字段为弧度定点 int16（1 LSB = 1e-4 rad，2026-12-23 起），语义为增量 Δ（2026-12-24 起默认 `serial.angle_mode: delta`：主机发相对上一帧指令的 Δ，C 板累加；首帧/停发超 0.25 s 置 flags bit3=RESYNC 以 0 基准重同步；C 板需累加 + SEQ 去重 + 看门狗清零，详见 `FIRMWARE_V1.3_COMPAT.md` §8）；回退开关 `serial.angle_mode: abs`（绝对角）、`serial.angle_unit: deg`（旧 0.01°/LSB，见 §7）；主机与固件需同批切换**；
- live/fieldtest 到位判据对齐固件 **0.1°/轴**（两轴各自 ≤0.1°，代码按轴判定）；
- 不新增模式位；拨杆按源码：左 s[0] 上=小陀螺+云台自瞄（`--mode auto`），中=静止下电、下=跟随遥控（`--mode follow`，不发火）；右 s[1] 管发射（摩擦轮/拨盘/停）；
- 旧 15B CRC 仍兼容：`serial.protocol: v15`（或 `auto` 双解析）；
- 详见 [FIRMWARE_V1.3_COMPAT.md](FIRMWARE_V1.3_COMPAT.md)（含逐字节表、拨杆差异、上机顺序）。

## 重装机器人实时 3D 仿真（纯离线，不碰硬件）

在联盟赛仿真基础上增加整机建模与可视化（相机 / 炮口 / 云台 / 装甲板 / 弹丸）：

```bash
# 仅绑定 127.0.0.1，SSE 30 Hz 推流；打开浏览器查看左装甲板相机视图 + 右整机 3D
python3 tools/hero_view.py --port 8765 --open
# 可选参数：--preset spin4_144 | spin4_162 | spin4_180 | spin1_144 | static_3m | baseline_144
# URL 可叠加物理参数：?preset=spin4_144&v0=16.5&drag=0.0044&muzzle_up=-0.075&recoil=0.4&...
# 加 drawer=1 直接展开参数抽屉；抽屉内改参数松手即自动重跑（或点“⚡ 一键重跑仿真”）
python3 tests/test_hero_sim.py     # 增强物理/几何/闭环回归（25 项）
python3 tests/test_deblur.py       # 去模糊（PSF/反卷积/多帧配准/TPS/光流/写实装甲板/闭环接入）回归（63 项）
python3 tests/test_real_vision.py  # 真机视觉前端（分级开关/ROI 去模糊/门控/守卫/回退/CLI 覆盖）回归（36 项）
python3 tools/live_vision_bench.py # 真机视觉前端离线基准（baseline/refine/deblur × 速度/曝光）
```

- 左侧：机载 640×640 相机视图，实时叠加真实角点 / 检出角点（检测噪声）/ PnP 重投影四边形 / 姿态轴，以及 PnP 解算表（距离、yaw、pitch、重投影 RMS、质量、耗时）。
- **PnP 实时流水线动画**（循环播放，无需操作）：采集曝光 → 角点检出 → 角点排序 → IPPE 双解择优 → 重投影残差 → 输出位姿，六阶段进度条 + 阶段细节实时刷新；相机视图内同步演示曝光扫描条、检出框与角括号、IPPE 旋转解算弧与约束线、姿态轴生长、重投影四边形与残差箭头（残差放大 10 倍便于观察）。
- 右侧：Three.js 整机 3D（底盘四轮、云台 yaw/pitch、相机、炮管与炮口、视锥、炮口指向线、弹丸拖尾与命中环），带云台力矩/功率/饱和与弹道遥测。
- **真实靶机 TGT-01**：四轮底盘 + 云台立柱 + 旋转环（随装甲板角速度同步）+ 前部蓝灯/传感器盒 + 天线 + 黄色警示信标；命中瞬间板面震颤、发光闪光与火花粒子，右上 HUD 实时给出命中/脱靶计数、命中率与最新一发判定。
- **3D PnP 幽灵位姿**：把解算出的位姿（世界系）以黄色线框 + RGB 姿态轴 + 相机射线画在 3D 场景里，并标注 `PnP 估计 #N · 误差 X mm · Y px`（与真值对比的实测量）。
- 新增物理：炮口出膛与炮口-相机归零修正（75 mm 基线落差分补偿）、RK4 弹道（重力 / 阻力 / 风 / 自旋侧偏）、后坐俯仰瞬态冲量、云台惯量 / 阻尼 / 库仑摩擦 / 重力矩 / 力矩上限，以及曝光、帧率、延迟等相机链路参数，可在“⚙ 物理参数”抽屉中在线调整。
- **一键重跑 / 自动重跑**：抽屉里改动任一滑块或数字后松手即自动重跑（400 ms 防抖，只写非默认参数进 URL），也可点“⚡ 一键重跑仿真”；重跑后抽屉保持打开、播放从头继续。URL 带 `drawer=1` 可直接展开抽屉。
- **去模糊预处理（卷积复原）**：靶机高速旋转时曝光窗口内目标一直在动 → 成像拖尾。仿真器按曝光窗口内的图像速度生成**运动 PSF**，把窗口内各时刻的装甲板投影平均成"原始采集帧"（即运动模糊图），再用 **Richardson-Lucy / Wiener 正则反卷积**复原，然后交给检测。左侧面板实时显示"原始模糊帧 vs 复原帧"两幅真实图像与实测指标（运动模糊长度/方向、角点 RMS、等效模糊、清晰度、图像域检出成败）。参数抽屉里可开关并选择算法与 Wiener 正则系数。
  - 闭环口径：复原后的**残余模糊**（由复原图边缘斜率实测）回灌到实测标定的检测模型 → 检出率与角点噪声按标定曲线随之改善；关闭时随机流与既有基线逐位一致。
  - 实测（离线，spin4_144 / 3 m / 4 板 / 15 ms 曝光 / 写实装甲板）：图像域角点 RMS 4.50 → 3.42 px，等效模糊 5.7 → 5.1 px，标定检出率 0.993 → 0.995，视场内检出率 0.967 → 1.000，命中 6/6 不降。
- **写实装甲板建模（与实拍观感对齐）**：`autoaim/armor_art.py` 程序化生成 RoboMaster 风格装甲板贴图——深灰磨砂金属面板（细颗粒 + 横向拉丝 + 划痕/污渍）、外圈倒角金属边与内凹缝线、四角内六角螺丝、中央大号白色编号（自动最大字号 + 底影做旧）、左右竖向 LED 灯条（六颗灯珠 + 白黄→橙红渐变 + 外溢光晕层）。透视绘制走 2× 超采样 warp；左侧 2D 相机视图用带透明光晕的 RGBA 贴图仿射绘制（`GET /api/plate_texture`），右侧 3D 靶板用 surface/emissive 贴图材质。图像域检测器同步改为**亮度域**自适应阈值（外缘带 50% 亮度）→ 最小外接矩形粗定位 → 轮廓边界点 TLS 鲁棒直线拟合求交，清晰板角点 RMS ≈ 0.6–2 px、8 px 运动模糊下仍可稳定识别。
- **编码曝光（频闪快门）+ 轨迹先验反卷积**（`deblur_exposure=coded`、`deblur_code=c21|a25|lit15|r25`、`deblur_prior=traj`）：编码曝光把曝光窗按 0/1 码型开窗采样，PSF 非对称且频域无成片零点，可逆性优于均匀曝光（代价是占空比下降、散粒噪声升高）；轨迹先验用跟踪到的四边形序列构造每像素仿射轨迹，沿轨迹做时空反卷积（兼容编码曝光开窗时刻）。离线公平对比（spin4_144 / 4 s / 4 板）：`c21_traj` 角点 RMS 1.71 px（中位 1.22）、`a25_traj` 1.76 px，优于均匀单帧 RL（3.39 / 1.47）；`c21_rl` 等效模糊 4.23 px（均匀 5.05），所有配置检出率 1.000、命中 4/4。详见 [docs/DEBLUR_RESEARCH_20261223.md](docs/DEBLUR_RESEARCH_20261223.md)；汇总技术文档（含公式、截图与对比表）：[docs/创新成果技术文档_写实装甲板与去模糊_20261223.html](docs/创新成果技术文档_写实装甲板与去模糊_20261223.html)。
- **多帧配准融合 + 帧间光流复原**（`deblur_mode=multi` 等）：
  - 取最近 K 帧（默认 3 帧）各自的运动模糊帧 → 图像域检出 → **配准**（角点相似变换，或 Farneback 稠密**光流**精配准）→ 对齐平均 → 反卷积（RL/Wiener）→ 在融合图上检出；也提供"多帧联合反卷积" `F = Σconj(H_j)Y_j / (Σ|H_j|²+nsr)`（不同帧的模糊核互相填补频域零点）。
  - **离群帧剔除**：帧间缩放偏差 >4% 或配准残差 >1.2 px 的帧直接丢弃（高速旋转靶机帧间形状变化可达 12%–31%，全局配准配不上，硬融会把边缘抹糊）。
  - 实测：**平移靶**（合成）残余模糊 7.6 → 5.5 px、角点 RMS 2.17 → 2.07 px；**旋转靶机**残余模糊 7.1 → 5.2 px，但角点 RMS 1.81 → 2.63 px（配准残差占主导）——所以工程上多帧融合是**可开关的第二级**，与单帧复原二选一或叠加使用。
  - 左侧对比条会同时显示"原始模糊帧 / 单帧复原 / 多帧融合"三幅真实图像。
- **非刚性配准（TPS）+ 曝光内 dense flow 复原**（本轮新增）：
  - **薄板样条（TPS）非刚性配准**：以每块板的 **4 个角点 + 每边 3 个边缘采样点**（共 16 个控制点）作对应点，拟合 TPS（最小弯曲能），把各 burst 帧**按形状**对齐到参考帧——全局相似变换做不到的"旋转靶机帧间形状渐变"由它承担。逆映射用 TPS 解析雅可比的牛顿迭代求解（3–5 次收敛），支持低分辨率求映射再上采样（`map_scale=0.5`，约 2.8 ms/次）。
  - **曝光内 dense flow 重建**：把各帧裁剪图按**绝对位置**贴到同一张画布 → 求帧间 Farneback 光流 → 取平均帧间位移 → 乘以曝光/帧间隔 → 得到**曝光窗口内**的像素级位移场（幅值限幅，统计只在目标区）。
  - **时空反卷积**：按重建出的曝光内位移场，用流场加权的 Richardson-Lucy（正向算子沿流场回溯采样、伴随算子前向采样）把曝光内的拖尾沿轨迹拆开，专门对付**非平移**拖尾。
  - 实测（旋转靶机 spin4_144 / 3 m / 曝光 15 ms）：单帧 RL 残余模糊 7.1 px、角点 RMS 中位 1.81 px；多帧+TPS 残余模糊 5.3 px、RMS 2.23 px；**曝光内 flow + 时空反卷积残余模糊 4.7 px、RMS 1.93 px（残余模糊最优，角点精度与单帧持平）**。
- 实现：`autoaim/hero_physics.py`（整机规格与物理）、`autoaim/hero_sim.py`（增强版闭环仿真）、`autoaim/armor_art.py`（写实装甲板贴图/透视绘制/PNG 导出）、`autoaim/deblur.py`（图像域运动模糊 + 卷积复原 + 编码曝光/轨迹先验 + 图像域检出）、`tools/hero_view.py`（本地服务 + SSE，含 `pose_w` 世界系位姿换算与 `/api/deblur` 取图）、`tools/hero_view_static/`（前端）、`tests/test_hero_sim.py`、`tests/test_deblur.py`（回归测试）。
- 界面截图：[docs/hero_sim/](docs/hero_sim/)（`hero_view_deblur.png` 去模糊对比、`hero_view_deblur_zoom.png` 去模糊条放大、`hero_view_realistic_plate.png` 写实装甲板全景（2D 相机 + 3D 靶板）、`hero_view_realistic_plate_zoom.png` 板面特写、`hero_view_multiframe.png` 多帧配准融合、`hero_view_spacetime.png` 曝光内 flow + 时空反卷积、`hero_view_hit_moment.png` 命中瞬间、`hero_view_pnp_anim.png` PnP 流水线、`hero_view_pnp_stage_zoom.png` IPPE 阶段放大、`hero_view_target_hit.png` 靶机命中放大、`hero_view_physics_params.png` 参数抽屉）。

## 真车迁移（2026-12-23 起，默认关闭）

仿真/离线研究中的写实装甲板检测、模糊不变角点、曝光感知 ROI 去模糊已做成**可回退的真机视觉前端**，默认不启用、不改 PnP/跟踪/安全门/开火逻辑。完整路线与验收门槛见 [docs/REAL_VEHICLE_MIGRATION_20261223.md](docs/REAL_VEHICLE_MIGRATION_20261223.md)。

- 代码：`autoaim/real_vision.py`（`DeblurDetector` 包装层：`LiveVisionConfig` 分级开关 `enable`/`deblur`/`refine_corners`，最多 4 帧回归速度先验 → 仅对 ROI 做 PSF 反卷积（RL/Wiener）+ 亮度域 50% 上升沿 TLS 角点精修（带位移/面积/凸性守卫），异常一律回退原帧检测，`last_meta`/`summary()` 可观测）；`autoaim/detector.py::build_detector` 接入（关闭时原样返回原检测器）；`autoaim/types.py::Frame` 增加 `exposure_s`/`origin`，`autoaim/camera.py` 大恒写入曝光时长与曝光中点。
- 配置：`config/competition_live.yaml` / `competition_fieldtest.yaml` / `competition.yaml` 的 `detector.live_deblur`（默认 `enable: false`；`min_blur_px: 8.0`、`max_blur_px: 24.0`、`mode: rl`、`rl_iters: 6`、`refine_after_deblur: false`）。
- 现场分级放量：`live_follow.py` / `live_simfire.py` 增加 `--live-deblur off|refine|deblur`（off=原链路；refine=只角点精修不改图像；deblur=ROI 去模糊+精修），退出时把 `live_deblur_stats` 写入 `trace.meta` 与日志；`scripts/nuc_preflight.py` 新增 `deploy.live_deblur` 预检（coded 曝光给 WARN）。
- 离线基准：`tools/live_vision_bench.py`（写实装甲板匀速运动 + 曝光模糊，比较 baseline/refine/deblur 的 RMS 与耗时）；`tests/test_real_vision.py`（36 项：配置/包装/关闭直通/ROI 映射/门控/异常回退/守卫/分级开关）。
- 当前结论：清晰至 6 px 模糊下仅角点精修即把 RMS 降低约 30–45%（+2.3 ms/帧）；8 px 以上模糊才触发 ROI 反卷积（20 px 模糊 RMS 2.94→1.35 px，代价 +6–27 ms/帧）；反卷积后不再叠加 50% 上升沿精修（RL 振铃会偏置交点）。真机台架 A/B 与分级放量为 P3/P4 待现场执行项。

## 结构

```
autoaim/
  camera.py         daheng | opencv | video | synthetic，独立采图线程（含 dropped 计数）
  detector.py       onnx(rm4pt, 49 列，启动硬校验 shape/前向/列数) | threshold 回退
  pnp.py            quad_check（凸性/比例/面积）+ solvePnP(IPPE) + RMS 质量门 + bbox 回退
  predictor.py      CV 卡尔曼（马氏门限/Q）+ 实体层 EntityTracker + 提前量不动点迭代
  ballistics.py     RK4 3D 质点 + 风 + 二分（带缓存），pre_fire 提前账本
  ballistics_sim.py 逼真弹道仿真：v0/延迟/瞄准散布/指令量化/风 → 逐发 ShotRecord + 台账 + 统计
  hero_physics.py   重装机器人整机参数（底盘/云台惯量与力矩/相机/炮口/弹丸）与炮口弹道/后坐/遥测
  armor_art.py      写实装甲板程序化贴图（磨砂面板/倒角边/螺丝/编号/LED 灯条+光晕）+ 透视绘制 + PNG 导出
  deblur.py         图像域运动模糊建模 + 卷积复原（Wiener / Richardson-Lucy）+ 编码曝光/轨迹先验 + 多帧配准/光流/TPS 非刚性融合 + 曝光内 dense flow 时空反卷积 + 图像域角点检出与指标
  real_vision.py    真机视觉前端：曝光感知 ROI 去模糊 + 亮度域 TLS 角点精修 + 分级开关/门控/守卫/回退（默认关闭）
  hero_sim.py       增强版闭环仿真（炮口出膛 + 归零修正 + 后坐 + 云台力矩遥测）
  gimbal_sim.py     云台跟随仿真：二阶轴模型 + 延迟/限速/死区/编码器量化 + PID/前馈
  hil.py            pty 虚拟 MCU + 故障注入（断流/CRC/截断/错误 CMD/垃圾/fault/ready/过期/回绕）
  planner.py        首发就绪门 + 偏差/v0 估计 + 3 发 DP
  safety.py         三道锁 + 热量（10 Hz 量化冷却）+ 4 s + 340 ms 供电互锁（与 C++ fire_gate 对齐）
  serial_link.py    15B 编解码 + McuClock（u16 回绕展开/时钟偏移 RMS）+ 读线程 + 虚拟 MCU
  trajectory.py     射击后帧差找弹丸/弹着 → 拟合 → (dyaw,dpitch) + 命中分类/覆盖率汇总
  pipeline.py       100 Hz 控制环 + 事件日志(events.jsonl) + 健康快照 + 逐发弹道台账 + trace
config/
  competition.yaml           dry（合成/阈值）
  competition_live.yaml      真机（大恒/ONNX/真实串口）
  competition_fieldtest.yaml 实机测试包（大恒/ONNX/真实串口 + 测试日志路径，fire 关）
scripts/field_test.py         实机测试包主脚本
scripts/fieldtest_tui.py      终端客户端（运行测试 / 拉取窗口 / 设置；非 TTY 自动降级编号菜单）
scripts/tui.sh                启动终端客户端（自动进入 .venv 若存在）
scripts/selftest.sh           全部测试（tests/run_all.py）
tests/_log.py                 测试日志（build/test_logs/<name>_<ts>.log/.jsonl）
tests/run_all.py              顺序跑 5 个测试并写 summary_<ts>.json
  tests/test_real_vision.py     真机视觉前端回归（36 项）
tools/live_vision_bench.py      真机视觉前端离线基准（baseline/refine/deblur × 速度/曝光）
```

## 验收

```bash
./scripts/selftest.sh     # 169/169：test_all 42 + test_improvements 77 + test_ballistics_realistic 20
                          #          + test_parity 18 + test_hil 12（日志在 build/test_logs/）
./scripts/fieldtest.sh --out build/fieldtest/run1   # 实机测试包离线全阶段
./scripts/tui.sh             # 终端客户端：运行测试 / 拉取窗口 / 设置（--plain 为编号菜单）
```

覆盖：15B 金标帧/CRC、PnP 测距与质量门、7 m 弹道、热量边界、首发就绪、打低抬高、偏右左修、
DP 各向异性散布核（0.327°/0.391°）与旧键回退、bias_init 初始偏差（+0.154° 抬高 40.3 mm）、
射击后观测窗自适应（15 m=1.337 s）、弹道拟合与命中分类、全链路 dry-run（检测→开火→弹道分析→二次修正）、
fire 关闭 0 发、看门狗、
检测器启动校验、实体层多目标/换目标、KF 门限、提前量不动点、时钟回绕、事件/健康可观测性、
发射确认与逐发台账、标定单一真源、弹道逼真仿真、云台跟随仿真、HIL 10 类故障注入、两链门控 parity。

## 标定（必须做，否则只是“能跑”）

1. 内参：单一真源是 `deploy/hero_autoaim_real/config/camera_intrinsics.yaml`（fx=fy=1301.3619）。
   `competition_live.yaml` 用 640×640 ROI（OffsetX=320/OffsetY=192），其 `intrinsics` 必须等于
   `full_frame_intrinsics` 按 `cx' = cx - OffsetX`、`cy' = cy - OffsetY` 裁剪（焦距与畸变不变）；
   `repo_doctor C16` 校验全幅块=真源、ROI 块=裁剪值，`test_all` 同判据；pipeline 另校验分辨率一致。
   禁止在配置里放第二套标定（旧值 1268.97 会让中心偏 0.48°、7 m 距离偏 −174 mm）；
2. 外参 `R/t`、`boresight_*`、炮口偏移、v0、发弹延迟：单一真源 `deploy/hero_autoaim_real/config/calibration.yaml`
   （导出到比赛仓 `config/calibration.yaml`），`test_improvements` 校验两配置与 C++ hero 参数一致；
3. 首发：`planner.spinup_s / track_age_s / settle_frames / first_shot_bias_*` 用本车数据整定；
4. 弹道观测：`trajectory.observe_s`（近距下限 0.45 s）与 `observe_margin_s`（0.15 s）共同决定自适应观测窗
   `max(observe_s, launch_delay + flight + margin)`（15 m = 0.165+1.0225+0.15 = 1.337 s），ROI、面积阈值按真实光照调；
5. 弹道仿真环境（`ballistics_sim.DEFAULT_ENV`）：v0=16 m/s、Cd=0.22516、ρ=1.225、d=42.5 mm、
   m=44.5 g、launch_delay=165 ms、pre_fire=122 ms、瞄准 σ=0.327°/0.391°（15 m 实弹标定）、指令量化 0.01° —— 现场按实测替换；
6. 散布与初始偏差：`planner.dp_sigma_yaw_deg=0.327`、`dp_sigma_pitch_deg=0.391`、
   `bias_init_yaw_deg=0.0`、`bias_init_pitch_deg=0.154`（实测弹着偏低 40.4 mm，15 m 抬高 40.3 mm；
   基于 n=20 单侧显著，需 5/10/15 m 复测，若偏差实为 v0/Cd 误差则 5 m 约过补 13 mm）【待核】。

## 安全

- 默认 `fire.enabled=false`、`serial.dry_run=true`；`--fire --armed` 才可能发弹；field_test 实弹需 `--live --fire --armed --yes`；
- 门控只认编码器角 + 状态帧；视觉/弹道模块只影响“下一发往哪打”，不绕过门控；
- 串口 300 ms 看门狗：停发回中/禁射/fault=3；上位机反馈 0.5 s 过期拒发；
- 权重、标定数据、日志都不进包。

## 已验证的带权重包

```bash
tar xzf autoaim_competition_weights-20261217.tar.gz -C /opt/autoaim
cd /opt/autoaim && python3 tests/test_all.py    # 含 ONNX 真实图检测 + ROI 内参裁剪 + 大恒 Bayer 转换
```

权重 sha256：`e0ae5439c493e81ea47c424d3ce936e6a5e061ea3c32567fe872647073a3638c`（rm4pt_best.onnx，35,656,858 B）。

## 已知边界

- 尚未在真实相机/真实串口上跑通（本机无大恒设备）；live 分支按 SDK 接口写好，需现场验；
- 大恒彩色取流已按实机验证过的 `capture_once.py` 顺序改为 `raw.convert("RGB")` → BGR，
  并补了假 raw 单测；**真机仍需复验**（颜色顺序/曝光/增益是否生效）【待核：现场】；
- ONNX CPU 单帧约 38–65 ms（本机多次 `onnx_bench` 20 帧：p50 38–47 ms、p95 45–64 ms），NUC 建议 TensorRT 或降分辨率；
- 弹道仿真与云台仿真是**模型级**验证（RK4 质点 + 二阶轴 + 延迟/限速/量化），不是实车辨识结果，
  参数需用实车数据替换后才可作为“实机判据”【待核：现场】；
- 弹道识别默认“弹着光斑”；弹丸飞行跟踪需要高帧率/短曝光，当前只在合成测试验证；
- 视觉定位（localization/）不在此包，属于走位级功能，另行接入。
