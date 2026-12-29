# 电控固件 Astra-v1.3 对接说明（2026-12-16 版本）

来源：电控提供的 `tpid(1).zip`（STM32F407 工程，含 `英雄自瞄通信接口_v1.2.docx`）、
`Astra-v1.3(1).hex/.elf`；以及操作手口述的拨杆定义。

## 1. 结论先行

| 项 | 固件 v1.3 实际 | 我们原来的包 |
|---|---|---|
| 帧格式 | **14 B：AA55 │ CMD │ SEQ │ LEN=8 │ 8B │ 0xFF，无 CRC** | 15 B：AA55…CRC16 |
| 角度单位 | **弧度定点 int16：1 LSB = 1e-4 rad（≈0.00573°），2026-12-23 起** | 原 0.01°（固件需同步改） |
| 角度语义 | **增量 Δ（2026-12-24 起）：C 板累加 `goal += Δ`，flags bit3=RESYNC 清零重同步（§8）** | 原绝对目标角（`angle_mode: abs` 回退） |
| 下行频率 | 文档要求 **20–30 Hz** | 默认 60 Hz（曾 100 Hz 短测正常，长跑 5 min 后 C 板 0x81 断流 → 降回 60 Hz） |
| 状态帧 | 100 Hz；编码器角 + status/fault/mcu_ms | 同字段（15B 布局） |
| 到位判据 | 文档 **≤0.1°** | 我们门控 0.05°（更严，不会误开火） |
| 模式 | **状态帧没有模式位**；视觉无法知道拨杆位置 | 无模式概念 |
| 回退命令 | CMD=0x02/0x82（卡弹反转，可选） | 未实现（非自瞄必需） |
| 吊射协议 | AIM_PROTOCOL=2：9B/21B 裸二进制 | **本车不用**（已确认重装平射=协议 1） |

**已与电控确认：重装平射使用协议 1**（不是吊射协议 2）。
本包默认 v13（14B 无 CRC），同时兼容旧 15B（`serial.protocol: v15|auto`）；
下行限速 25 Hz；`fire` 帧优先立即发送；follow/auto 模式显式配置。

## 2. 协议 1（平射）逐字节

```
AA 55 | CMD | SEQ | LEN=8 | 数据 8B | 0xFF        整帧 14B，无校验
```
证据：`Library/Inc/UART_miniPC.h:63-70`、`Library/Src/UART_miniPC.c:88-115`。

**下行 0x01（算法→电控，20–30 Hz）**

| 字段 | 类型 | 说明 |
|---|---|---|
| yaw_delta | int16 | **1e-4 rad/LSB**，**增量 Δ**（相对上一帧指令）；C 板 `goal_yaw = wrap_pi(goal_yaw + Δ)`，累加后限位 ±90° |
| pitch_delta | int16 | **1e-4 rad/LSB**，**增量 Δ**（上正下负）；C 板 `goal_pitch += Δ`，累加后限位 −30°..+45° |
| fire | uint8 | 单发请求；电控仅 ready∧!fault∧到位 时执行并自动清 |
| flags | uint8 | bit0=request_arm，bit1=host_ready，bit2=debug，**bit3=delta_resync（先把累加目标清零再应用本帧 Δ）** |
| reserved | 2B | 0 |

> 增量语义（2026-12-24 起，详见 §8）：首帧、或主机停发超过 `delta_resync_s`（0.25 s）后的
> 下一帧会置 `flags bit3=RESYNC`，此时字段值 = 绝对目标角（相对 0 的增量）；同值保活/心跳
> 帧 Δ=0，不改变云台目标。C 板必须按 **SEQ 去重**（`double_send` 每帧连写两遍同一 SEQ，
> 重复帧只能应用一次），否则增量会被加两次。300 ms 看门狗触发时除回中外还要把累加目标清零。

**上行 0x81（电控→算法，100 Hz）**

| 字段 | 类型 | 说明 |
|---|---|---|
| yaw/pitch | int16 | **编码器真实角**，**1e-4 rad/LSB**（≈0.00573°/LSB） |
| status | uint8 | bit0=ready，bit1=firing，bit2=fault，bit3=armed，bit4=at_target |
| fault | uint8 | 0=none,1=over_current,2=encoder,3=comm_timeout,4=limit,5=other |
| mcu_ms | uint16 | 电控时间戳（回绕） |

> 代码实测：状态帧的 yaw 取 `data_ins.yaw_total`（**IMU 世界累计角**，回绕到 ±180），
> 不是电机相对底盘的角度；pitch 取编码器相对零位角。视觉发“绝对 yaw”，底盘小陀螺时仍一致。

看门狗：300 ms 无目标帧 → 回中 + 禁射（`UART_MINIPC_WATCHDOG_MS`）；
上位机侧反馈超时 0.5 s → HOLD。

**回退命令 0x02/0x82（可选）**：反转拨弹轮/清卡弹锁存，带 nonce 去重、必须 operator_confirmed。
本包未实现；若电控要用，按 `UART_miniPC.h:155-185` 的 8B 布局加即可。

## 3. 拨杆与模式（重点，已按源码 s[0]/s[1] 定稿）

电控确认：**不新增 status bit5/6**；拨杆最终映射按源码 `remote_control.c:143-155`：

### 左拨杆 s[0]（底盘 + 云台模式）

| s[0] 值 | 物理位置（DR16 惯例 1=上,2=中,3=下） | 底盘 | 云台 | 视觉应设 |
|---|---|---|---|---|
| 1 | 上 | 2 = 小陀螺（**有电**） | 2 = **自瞄** | `--mode auto` |
| 2 | 中 | 0 = 静止（电机电流 0，相当于下电） | 0 = 关闭 | `--mode follow` |
| 3 | 下 | 1 = 跟随 | 1 = 遥控 | `--mode follow` |

**纠正之前的理解**：“底盘下电”对应的是 **中间档**（chassis 0 = 电机 0 电流），
不是自瞄档；**自瞄档（上）是“小陀螺 + 云台自瞄”，底盘有电**。

### 右拨杆 s[1]（发射机构，与视觉无关）

| s[1] 值 | 位置 | 发射状态 |
|---|---|---|
| 1 | 上 | 2 = 拨盘（供弹） |
| 2 | 中 | 0 = 停止 |
| 3 | 下 | 1 = 摩擦轮 |

只有右拨杆在“摩擦轮/拨盘”位时，fire 才可能真正出弹；视觉看不到右拨杆，
所以**开火前必须由操作手确认右拨杆位置**。需要硬锁时把 `fire.launcher_ready: false` 写进配置。

### 因为没有模式位，软件只能人工对齐

- `--mode auto`：只在左拨杆**上**（小陀螺 + 云台自瞄）使用；
- `--mode follow`：左拨杆**中/下**（静止下电/跟随遥控）使用；不发 fire，只发 hold 帧维持 300 ms 看门狗；
- 两档都不绕过三道锁/热量/4 s/供电；
- **切拨杆必须同步切 `--mode`**（当前不做热切换；下一版可加 HMI 按钮或 SIGHUP）。

### 功率模型

自瞄档 = 小陀螺，底盘有电 → `power.chassis_powered_in_auto: true`（按 50 W 计）；
跟随档底盘也有电（跟随）→ 50 W；中间档底盘 0 电流，但视觉按 50 W 保守计（只会更早触发缓冲保护，不会漏保护）。

## 4. 我们改了什么

| 文件 | 改动 |
|---|---|
| `autoaim/protocol.py` | 新增 v13 编解码/解析（14B 无 CRC）、0x02/0x82 编解码、15B/14B 混合解析器 |
| `autoaim/serial_link.py` | `protocol: v13|v15|auto`；下行 60 Hz（`send_hz: 60`，command_tx 独立线程定拍）；fire 帧优先立即发 |
| `autoaim/pipeline.py` | `--mode auto|follow`；follow 不发 fire、只发 hold；auto 下底盘功率按 0 计 |
| `config/*.yaml` | `serial.protocol: v13`、`send_hz: 60`（competition.yaml/fieldtest 仍 100）；live/fieldtest 默认 `control.mode: follow` |
| `tests/test_all.py` | 新增 8 项：14B 金标/解码、混合解析、25 Hz 限速、fire 优先、follow 0 发、原因码 |

## 5. 上机验收顺序（别跳）

1. 只上电、不装弹：`--mode follow`，抓 0x81 帧，确认 **60 Hz 下行（或请求频率）时状态帧稳定、status bit4 不逐帧狂翻、fault=0**；
2. 拨到“上”（auto）：`--mode auto` 但 **不带 --fire**，看云台是否跟随视觉目标、到目标位后 status bit4=1；
3. 台架：`--fire --armed`，示波器/逻辑分析仪看 fire 帧 → 摩擦轮/拨弹动作，确认“一帧一发”；
4. 靶场：先 3 m 静止，再 5/7 m；用 trace 里的 `fire/reason/heat/corr_*` 复盘；
5. 任何一档切换后，**软件模式必须由操作手同步切**（`--mode` 不支持热切换；下一版加 SIGHUP 或 HMI 按钮）。

## 6. 已确认 / 仍待补

已确认（2026-12-20，电控/操作手）：
- 实车拨杆方向与源码一致（DR16 1=上 / 2=中 / 3=下）；
- **follow 档 MCU 会拦 fire**（我们视觉侧也不发，双保险）；
- at_target 0.1° 是**两轴各自 ≤0.1°**；代码已改为 `aligned_check()` 按轴判定并加测试，
  不再用 `max(两轴误差) ≤ 阈值` 的近似。

仍待补：
- v1.3 的 changelog（`版本更新.txt` 只到 V1.2）；
- 自瞄档小陀螺 + 340 ms/5 W 互锁窗口的实测影响（开火瞬间底盘掉速、云台残差）；
- `yaw_total` 上电零位与视觉“正前方=0”的对齐（boresight/云台零位标定）。


## 7. 角度单位迁移：度 → 弧度（2026-12-23）

主机侧 `autoaim/protocol.py` 已把 v13（14B）与旧 v15（15B）协议的角度字段统一改为
**弧度定点 int16**：`raw = round(rad / 1e-4)`，即 **1 LSB = 0.0001 rad ≈ 0.00573°**，
量程 ±3.2767 rad（±187.7°），分辨率比旧 0.01° 略高。帧布局、CRC（v15）、
`fire/flags/reserved`、频率、看门狗均不变，只改两个 int16 的解释。

- 主机内部控制/滤波/日志仍用**度**；转换只发生在 `SerialLink` 进出串口处：
  - 发送：`encode_target_v13(math.radians(yaw_deg), math.radians(pitch_deg), ...)`
  - 接收：`GimbalState(..., math.degrees(st.yaw_rad), math.degrees(st.pitch_rad), ...)`
- **C 板固件必须同步修改**，否则 raw 会按旧比例错读 1.745 倍（旧 1 LSB=0.01°=1.745e-4 rad，
  新 1 LSB=1e-4 rad；例：17.5° 旧 raw=1750，新 raw=3054，旧固件会把 3054 当 30.54°；
  反过来旧主机 raw=1750 被新固件读成 0.175 rad=10.03°）。电控侧改动点（`UART_miniPC.c` 一带）：
  1. 下行解包：目标角 `raw * 0.01f` → `raw * 0.0001f`（单位变 rad）；若固件内部用度，
     则改为 `raw * 0.0001f * 57.2957795f`。yaw 限位 ±90° → ±1.570796 rad（raw ±15708）。
  2. 上行打包：状态角 `deg * 100.0f` → `rad * 10000.0f`（若固件内部是 rad 则直接乘 10000；
     若仍是 deg 则 `deg * 0.0174532925f * 10000.0f`）。
  3. 回退命令 0x02/0x82 不含角度字段，不受影响。
- 迁移纪律：**主机与 C 板必须同一批次切换**；切换前先跑 `scripts/check_link.py` 读回
  `0x81` 状态，确认角度量级与物理姿态一致（例如水平 0 附近、非 57 倍偏差），
  再上档自瞄。旧固件 + 新主机或新固件 + 旧主机都会表现为“云台几乎不动/大幅打偏”。

**兼容开关（`serial.angle_unit`，2026-12-23 晚加）**：主机代码同一份，靠配置切换线上比例，
避免“新主机 + 未升级固件”时实车直接打偏：

| 配置 `serial.angle_unit` | 线上比例 | 适用 |
|---|---|---|
| `rad`（默认，config 已显式写出） | 1 LSB = 1e-4 rad | C 板固件已改为弧度 |
| `deg` | 1 LSB = 0.01°（与迁移前逐字节一致） | 固件仍是旧版，过渡期 |

- `SerialLink` 两个方向都按 `angle_unit` 走：发 `send()` 仍收度→转弧度→按 `rad/deg` 编码；
  收线程解析器 `stream_parser_v13(unit)` / `stream_parser(unit)` / `stream_parser_auto(unit)`
  按同一 unit 还原，`GimbalState` 对外仍为度；协议层函数默认 `unit="rad"`，不传参数的老调用不受影响。
- 体检工具同开关：`python3 scripts/check_link.py --unit deg ...`（默认 rad）。
  固件升级完毕把 config 改回 `angle_unit: rad`（或删掉该键）即可，无需改代码。
- 判据：同一物理角，rad 模式 raw ≈ deg 模式 raw × 1.745；读到对方比例不对时角度会差 1.745 倍。

## 8. 角度语义迁移：绝对目标角 → 增量 Δ（2026-12-24）

主机侧默认 `serial.angle_mode: delta`（三份 config 已显式写出）：`0x01` 帧的
`yaw/pitch` 两个 int16 不再是绝对目标角，而是**相对上一帧指令的增量 Δ**；
`fire/flags/reserved`、帧布局、单位（仍按 `angle_unit`，默认 1e-4 rad/LSB）、
频率、看门狗、0x81 状态帧（仍回传编码器/IMU 真实角）都不变。

**主机侧算法（`SerialLink.send`，入参仍是绝对目标角，单位度）**：
- `Δyaw = wrap180(yaw_target − yaw_last_cmd)`，`Δpitch = pitch_target − pitch_last_cmd`；
  yaw 过 ±180° 走回绕差分（179°→−179° 发 +2°，不是 −358°）；pitch 不回绕；
- 每次真正发出后记录 `last_cmd = target`；同目标心跳 Δ=0（保活不漂移）；
- 首帧、或距上次成功发送超过 `delta_resync_s`（默认 0.25 s，< C 板 300 ms 看门狗）后：
  置 `flags bit3 = 0x08 (FLAG_DELTA_RESYNC)`，且以 0 为基准发（Δ = 绝对目标角）；
- 发送失败/被限频丢弃不更新基线；`SerialLink.reset_delta_baseline()` 可人工强制下一帧重同步；
- 兼容回退：`serial.angle_mode: abs` 恢复绝对目标角（旧固件，无需改 C 板）。

**C 板固件需同步改（`UART_miniPC.c` 解析 0x01 一带）**：
1. 维护内部累加目标 `yaw_cmd`、`pitch_cmd`（上电/看门狗回中时清 0）；
2. 收到 `0x01`：先按 `flags & 0x08` 判断——置位则 `yaw_cmd = pitch_cmd = 0`；
   再按 `serial.angle_unit` 换算 `Δyaw/Δpitch`（rad 模式 ×0.0001 rad，deg 模式 ×0.01°），
   `yaw_cmd = wrap_pi(yaw_cmd + Δyaw)`、`pitch_cmd = clamp(pitch_cmd + Δpitch, 限位)`；
   后续位置/速度环继续用 `yaw_cmd/pitch_cmd`（替代原来直接取帧内绝对目标）；
3. **按 SEQ 去重**：`SEQ` 与上一帧相同则整帧忽略（`double_send` 双写 28B 同一帧，
   DMA offset14 残留也可能重读；不置位 RESYNC 的重复帧只能累加一次）；
4. 300 ms 看门狗（`UART_MINIPC_WATCHDOG_MS`）超时：回中 + 禁射 + `yaw_cmd = pitch_cmd = 0`；
5. `at_target`/`ready`/`fire` 判据不变，仍对累加后的 `yaw_cmd/pitch_cmd` 做到位判定。

**字节示例**（rad 模式，SEQ=7/8，fire=0）：
- 首帧/RESYNC：目标 yaw=+17.5°、pitch=−5.67°，flags=0x08
  `AA 55 01 07 08 EE 0B 22 FC 00 08 00 00 FF` → `aa55010708ee0b22fc00080000ff`
  （raw yaw=3054=0x0BEE、pitch=−990=0xFC22，字段值=绝对目标）
- 下一帧目标 18.5°/−5.17°：Δ=+1.0°/+0.5° → raw (+175,+87)=(0x00AF,0x0057)，flags=0x00
  `AA 55 01 08 08 AF 00 57 00 00 00 00 00 FF` → `aa55010808af00570000000000ff`
- 同目标保活：Δ=(0,0) → `AA 55 01 SEQ 08 00 00 00 00 00 00 00 00 FF`

**测试/工具**：`tests/test_all.py` 8.6d 覆盖首帧 RESYNC、差分、同值 Δ0、超时重同步、
±180° 回绕、abs 回退、非法值拒绝、dry-run 累加；HIL `VirtualMcu` 已按增量+SEQ 去重+
RESYNC 模拟；`scripts/check_link.py --echo-state/--step-test` 已改发增量帧。
**与 §7 一样要求主机与 C 板同批切换**：固件未改前不要用 delta 上实车
（旧绝对角固件会把 Δ 当作绝对目标，云台只动首帧/抖回 0 附近），先用 `angle_mode: abs` 过渡。
