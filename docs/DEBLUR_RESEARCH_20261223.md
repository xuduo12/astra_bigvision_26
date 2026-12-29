# 去模糊与写实装甲板仿真研究记录（2026-12-23）

> 范围：`deploy/autoaim_competition`，纯离线数值/图像仿真，不连接相机、串口或机器人，不发实弹。
> 代码：`autoaim/armor_art.py`、`autoaim/deblur.py`、`autoaim/league_sim.py`、`tools/hero_view.py`、`tools/hero_view_static/app.js`；回归：`tests/test_deblur.py`、`tests/test_hero_sim.py`、`tests/test_league_sim.py`、`tests/test_all.py`、`tests/test_simfire.py`。

## 1. 写实装甲板建模

目标：仿真画面里的装甲板从“纯红矩形 + 白条”升级为接近 RoboMaster 实拍观感的可识别目标。

`autoaim/armor_art.py` 程序化生成 720 px 宽贴图（固定 seed 可复现）：

| 部件 | 实现 |
| --- | --- |
| 面板 | 深灰偏冷金属基底（RGB 58/60/65）、渐变光照、细颗粒噪声、横向拉丝、划痕与低频污渍 |
| 轮廓 | 四角倒角八边形（倒角 6.5% 板高），外圈 3.2% 高倒角金属边 + 内凹缝线，边缘亮度随左上受光变化 |
| 螺丝 | 四角内六角沉孔螺丝（ROI 掩膜合成，含沉孔阴影与高光） |
| 编号 | 中央大号白色编号（`HERSHEY_DUPLEX`，按目标高度 0.78H / 宽度 0.46W 自动取最大字号），底影 + 轻微做旧 |
| LED | 左右竖向灯条：暗色六边形外壳、6 颗灯珠亮度调制、白黄→橙红渐变、1/4 分辨率两档 Gaussian 模糊生成外溢光晕（RGB 与独立 `glow` 层加色） |
| 队伍 | `red`（橙红）/ `blue`（青蓝）两套调色板 |

渲染链路：
- **2D 相机视图**：按透视投影四边形 `warpPerspective` 贴 `rgba` 贴图（透明背景 + 光晕 alpha，`GET /api/plate_texture` 提供 PNG）；小目标（<260 px）2× 超采样后 `INTER_AREA` 缩小。
- **3D 靶板**：Three.js 使用 `surface`（不透明合成）与 `emissive`（发光部件）两张贴图材质，LED 与编号自发光。
- **检测适配**：`detect_plate_quad` 从“红色显著度阈值”改为**亮度域**：背景中值/MAD 噪声估计阈值 → 距离变换取外缘带亮度做 50% 自适应阈值 → 最大连通域 → 最小外接旋转矩形粗四边形 → 轮廓边界点 Cauchy IRLS 总体最小二乘直线拟合 → 邻边求交。清晰写实板角点 RMS ≈ 0.6–2 px；8 px 运动模糊仍可识别（< 4 px）。
- **残余模糊度量**：`edge_profiles` 改为双线性插值 0.25 px 步长采样，并只统计穿过几何边界的单个正梯度连通瓣的 10%–90% 宽度（`w1090`），盒式等效 `w50 = w1090/0.8`，避免板面编号/灯条/倒角纹理与 RL 振铃污染宽度。

## 2. 编码曝光与轨迹先验

- **编码曝光**（`deblur_exposure=coded`）：把曝光窗切成 K 个等宽时间窗，按 0/1 码型开窗采样（`CODED_PATTERNS`：`c21` 21 位占空 0.48、`a25` 25 位占空 0.48、`lit15` 文献 15 位、`r25` 随机 25 位对照）。PSF 非对称、频域无成片零点，反卷积更可逆；代价是进光量按占空比下降、噪声按 `1/sqrt(duty)` 上升。`richardson_lucy` / `wiener_deconv` 均已支持非对称核（卷积而非相关）。
- **轨迹先验**（`deblur_prior=traj`）：由跟踪得到的曝光内四边形序列构造每像素仿射轨迹，沿轨迹展开拖尾做仿射时空反卷积（`trajectory_spacetime_deconv`），编码曝光时只对开窗时刻求和。对旋转/非平移拖尾更贴合。
- **多帧配准融合**：角点相似变换 / Farneback 光流 / 薄板样条（TPS，4 角 + 每边 3 采样点共 16 控制点）非刚性配准；离群帧剔除（缩放偏差 >4% 或残差 >1.2 px）；支持对齐平均、联合 Wiener、曝光内 dense flow 时空反卷积。

### 2.1 闭环公平对比（写实装甲板，spin4_144 / 3 m / 4 板 / 15 ms / 60 fps / 4 s / seed 0）

| 配置 | 视场内检出率 | 命中 | 角点 RMS 均值 (px) | 角点 RMS 中位 (px) | 等效模糊 `w50` (px) | 标定 p_det | 耗时 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 均匀曝光 + RL (`uniform_rl`) | 1.000 | 4/4 | 3.39 | 1.47 | 5.05 | 0.995 | 2.75 |
| 编码 c21 + RL (`c21_rl`) | 1.000 | 4/4 | 3.97 | 2.35 | 4.23 | 0.997 | 2.46 |
| 编码 a25 + RL (`a25_rl`) | 1.000 | 4/4 | 4.27 | 2.43 | 4.08 | 0.997 | 2.58 |
| 编码 lit15 + RL (`lit15_rl`) | 1.000 | 4/4 | 5.18 | 2.99 | 4.53 | 0.997 | 2.25 |
| 均匀曝光 + 轨迹先验 (`u_traj`) | 1.000 | 4/4 | 2.92 | 1.43 | 4.81 | 0.995 | 2.74 |
| 编码 c21 + 轨迹先验 (`c21_traj`) | 1.000 | 4/4 | **1.71** | **1.22** | 4.61 | 0.997 | 3.83 |
| 编码 a25 + 轨迹先验 (`a25_traj`) | 1.000 | 4/4 | 1.76 | 1.19 | 4.71 | 0.997 | 4.33 |
| 均匀曝光 + Wiener (`u_wiener`) | 1.000 | 4/4 | 4.14 | 2.02 | 4.59 | 0.996 | 1.66 |
| 编码 c21 + Wiener (`c21_wiener`) | 1.000 | 4/4 | 2.38 | 2.04 | 4.00 | 0.997 | 1.87 |

结论：
1. 所有配置检出率均 1.000、命中 4/4，说明写实装甲板在新检测器下稳定可识别；
2. 旋转靶机下**轨迹先验是角点精度的主要增益**（RMS 均值 3.39 → 1.71 px），编码曝光单独使用可降低等效模糊（5.05 → 4.23）但角点均值受少数离群帧影响；
3. `c21_traj` / `a25_traj` 综合最优；均匀曝光 + RL 速度更快（2.75 s），适合作为默认交互模式；
4. 所有实验同 seed 可复现。

### 2.2 闭环接入回归（`tests/test_deblur.py::test_closed_loop`）

| 指标 | 关闭/模糊图 | 开启/复原图 |
| --- | --- | --- |
| 图像域角点 RMS 均值 | 4.50 px | 3.42 px |
| 等效模糊 `w50` | 5.70 px | 5.07 px |
| 标定检出率 `p_det` | 0.993 | 0.995 |
| 视场内检出率 | 0.967（基线） | 1.000 |
| 命中 | 6/6 | 6/6 |

## 3. 界面与截图

- `tools/hero_view.py` 新增 `GET /api/plate_texture?n=&kind=surface|emissive|rgba&aspect=&team=`（PNG 缓存）；抽屉新增 `deblur_exposure`、`deblur_code`、`deblur_prior`，面板显示曝光方式/码型/先验。
- 2D 相机视图以写实 RGBA 贴图 + 轻量暗角/噪声绘制；3D 靶板使用写实贴图材质。
- 截图见 `docs/hero_sim/`：`hero_view_deblur.png`、`hero_view_deblur_zoom.png`、`hero_view_realistic_plate.png`（全景）、`hero_view_realistic_plate_zoom.png`（板面特写）、`hero_view_multiframe.png`、`hero_view_spacetime.png`。

## 4. 回归结果

| 套件 | 结果 |
| --- | --- |
| `tests/test_deblur.py` | 63/63 PASS |
| `tests/test_hero_sim.py` | 25/25 PASS |
| `tests/test_league_sim.py` | 41/41 PASS |
| `tests/test_all.py` | 97/97 PASS |
| `tests/test_simfire.py` | 23/23 PASS |

## 5. 局限与后续

- 写实板在 3 m 处仅约数十像素，外缘与灯条/编号纹理混叠，边缘宽度指标在部分姿态会波动（测试对写实纹理板留 +20% 波动容差）；角点 RMS 与检测率是更稳的指标。
- 编码曝光目前仅在离线仿真验证，真实相机需频闪快门/编码曝光硬件支持；占空比下降会牺牲信噪比，后续可结合多帧融合补偿。
- 旋转靶机多帧 TPS 配准仍有帧间形状残差，后续可尝试时空联合优化或学习式去模糊。
