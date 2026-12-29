#!/usr/bin/env bash
# 一键启动真机跟随测试（live_simfire + 串口闭环 + 自动弹出识别/弹道/实时时序三窗口）
# 安全红线：live_simfire 恒 fire=False，本脚本不会真发弹；fire.enabled=false。
# 参数：2026-12-22 v3 降噪三件套（曝光 15 ms @60 fps（60fps 下曝光上限，保证帧率≥60） 与电控接收同频 / KF q=30 r=0.30 / 角速度死区 8°/s /
#       帧触发下发每个新后验立即发 + 静止 0.03° 死区 / 下行 60 Hz /
#       dist_alpha=0.08 / ORT 8 线程 / 模拟靶 3.81 m, az -9.0°）。
# 2026-12-22 22:4x: 启动前先做一次自动调曝光（AA_EXPOSURE_CALIB=1 默认；画面平均亮度迭代到
#       AA_TARGET_MEAN=110 后固定；AA_EXPOSURE_CALIB=0 可恢复写死曝光）。
# 2026-12-23 15:0x: 启动前先做【视觉自检】vision_selfcheck.py（AA_VISION_CHECK=1 默认）：
#       抓 1 帧跑一次检测并打印判定（有没有看到装甲板 / 亮度够不够 / CUDA 是否生效），
#       把“识别不到装甲板”的原因在开跑前就说清楚；AA_VISION_CHECK=0 可跳过。
# 每次运行在 /tmp 生成带时间戳的 trace/log，并更新 /tmp/bruce_follow_latest*.{log,jsonl} 软链。
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO" || { echo "找不到目录 $REPO"; exit 1; }

# 最佳版（近2小时日志最优：model_spin 93355f25，233907 轮）专用热参，独立于 /tmp/aa_live_tune.json
export AA_TUNE_JSON="${AA_TUNE_JSON:-$REPO/config/aa_tune_model_spin_best.json}"

# 桌面会话变量（从 SSH 手动运行时自动补全）
export DISPLAY="${DISPLAY:-:1}"
if [ -z "${XAUTHORITY:-}" ] && [ -r "/run/user/$(id -u)/gdm/Xauthority" ]; then
  export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
# 默认走 GPU 虚拟环境（CUDA 检测 ~11-12 ms；系统 python3 若只有 CPU ORT 会退化到 ~50-80 ms / 18 fps）
# 强制 CPU 可这样跑：PY=/usr/bin/python3 AA_DEVICE=cpu scripts/follow_test.sh
GPU_PY="${AA_GPU_VENV:-/opt/autoaim-gpu-venv}/bin/python"
if [ -z "${PY:-}" ] && [ -x "$GPU_PY" ] && [ -r "$HERE/gpu_env.sh" ]; then
  # shellcheck disable=SC1091
  . "$HERE/gpu_env.sh"
fi
PY="${PY:-$(command -v python3)}"
PREVIEW_PORT="${AA_PREVIEW_PORT:-8090}"
VIEW="${AA_VIEW:-1}"          # 1=点击启动后自动弹出 Bruce 桌面实时窗口（识别 /a + 弹道 /b + 跟随时序实时线 /view/c）

# 1) 停掉旧的跟随测试进程（脚本自身 cmdline 不含 python…autoaim.live_，不会误杀）
#    必须等旧进程真正退出，否则大恒相机会报 "Device has been open"
pkill -f 'python[0-9.]*.*-m autoaim\.live_' 2>/dev/null || true
for _i in $(seq 1 30); do
  pgrep -f 'python[0-9.]*.*-m autoaim\.live_' >/dev/null 2>&1 || break
  sleep 0.1
done
if pgrep -f 'python[0-9.]*.*-m autoaim\.live_' >/dev/null 2>&1; then
  pkill -KILL -f 'python[0-9.]*.*-m autoaim\.live_' 2>/dev/null || true
fi
sleep 0.3
# 清理上一轮由本脚本弹出的预览窗口（只匹配专用 profile，不动用户自己的浏览器）
pkill -f "user-data-dir=/tmp/autoaim_view_${PREVIEW_PORT}_" 2>/dev/null || true
for _i in $(seq 1 20); do
  pgrep -f "user-data-dir=/tmp/autoaim_view_${PREVIEW_PORT}_" >/dev/null 2>&1 || break
  sleep 0.1
done

# 2) 设备检查（2026-12-23：换重装机器人后 USB-TTL 可能换芯片/枚举成 ttyUSB1，不再只认 CH340+ttyUSB0）
SERIAL_DEV="$(ls /dev/serial/by-id/* /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | head -1)"
if [ -z "$SERIAL_DEV" ]; then
  echo "⚠ 未检测到 USB 串口（/dev/serial/by-id/* 或 /dev/ttyUSB*/ttyACM* 为空）。请确认 C 板 USB-TTL 已插好后重试。"
  echo "   先做链路体检（只读，不发指令）：cd $REPO && $PY scripts/check_link.py --list"
  echo "   如只想看识别（不发串口指令），可手动运行："
  echo "   cd $REPO && python3 -m autoaim.live_simfire --config config/competition_live.yaml --source daheng --detector onnx --onnx-threads 8"
  read -r -t 30 -p "按回车关闭窗口（30 秒后自动关闭）…" _ || true
  exit 1
fi
echo "检测到串口: $SERIAL_DEV"

# 2.5) 云台回中，让靶机落进相机视场（SKIP_CENTER=1 可跳过；恒 fire=False）
if [ "${SKIP_CENTER:-0}" != "1" ]; then
  # 2.5) 视觉自检（只读相机，不发串口指令）：确认视野里到底有没有装甲板
  VISION_CHECK="${AA_VISION_CHECK:-1}"
  if [ "$VISION_CHECK" = "1" ]; then
    echo "---- 视觉自检（抓 1 帧跑一次检测，判定为什么识别不到装甲板）----"
    "$PY" "$HERE/vision_selfcheck.py" --config "$REPO/config/competition_live.yaml" \
          --frames 3 --out "/tmp/autoaim_vision_check.png" \
      || echo "（自检未识别到装甲板：按上面判定排查 —— 视野/灯条未点亮/板子姿态/曝光；图在 /tmp/autoaim_vision_check.png）"
    sleep 0.5
    echo "------------------------------------------------------------"
  fi

  "$PY" "$HERE/serial_center.py" || echo "（云台回中失败，已跳过，继续启动）"
fi

# 3) 日志 / trace（带时间戳，另保留 latest 软链）
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="/tmp/bruce_follow_${STAMP}.log"
TRACE="/tmp/bruce_follow_${STAMP}_trace.jsonl"
ln -sfn "$LOG" /tmp/bruce_follow_latest.log
ln -sfn "$TRACE" /tmp/bruce_follow_latest_trace.jsonl

# 自动采集录制：与跟随进程同生命周期启动/结束（原始帧 JPEG + 逐帧时间戳 + C板发火事件）
# 关闭录制：AA_CAPTURE=0；自定义根目录：AA_CAPTURE_ROOT=/path
CAPTURE_ROOT="${AA_CAPTURE_ROOT:-/tmp/autoaim_capture}"
if [ "${AA_CAPTURE:-1}" != "0" ]; then
  export AA_CAPTURE_DIR="$CAPTURE_ROOT"
  export AA_CAPTURE_SESSION="follow_${STAMP}"
else
  export AA_CAPTURE=0
fi

echo "=============================================================="
echo " 真机跟随测试 (live_simfire)   $(date '+%F %T')"
echo " 安全模式: 恒 fire=False（不会真发弹）"
echo " 日志:  $LOG"
echo " Trace: $TRACE"
echo " 采集录制: $CAPTURE_ROOT/follow_${STAMP}/（原始帧+时间戳+发火事件，AA_CAPTURE=0 可关）"
echo " 停止:  Ctrl+C 或桌面“停止跟随测试”图标"
echo " 解释器: $PY"
echo " 检测设备: ${AA_DEVICE:-cuda}（CUDA 检测 ~11ms @70fps；退化为 CPU 时约 18fps/延迟 70ms）"
echo " 实时窗口: 自动弹出 识别 /a + 弹道 /b + 跟随时序实时线 /view/c（http://127.0.0.1:${PREVIEW_PORT}/view/c，AA_VIEW=0 可关闭自动弹窗）"
echo " Mac 查看: 先开隧道 ssh -i ~/.ssh/id_ed25519_chassis -N -L ${PREVIEW_PORT}:127.0.0.1:${PREVIEW_PORT} bruce@10.153.150.59"
echo "            再开浏览器 http://127.0.0.1:${PREVIEW_PORT}/a"
echo "=============================================================="
echo

# 链路参数（2026-12-22 v3，压住 100Hz 下的高频微抖 + C 板长跑稳定性）：
#   - 检测：GPU CUDA EP 11–12 ms → 15 ms 曝光 @60 fps（电控确认接收 60Hz；帧率与下行 1:1 消拍频）；
#   - KF：q 250→30 deg/s²、r 0.20→0.30°，rate-gate 2→8°/s（|ω̂|<8°/s 只输出滤波角、不做 lead/外推）；
#   - 下行 60 Hz 帧触发（publish_track 即发，无独立定时器拍频；50ms 心跳保活）；
#   - 静止死区 0.03°（相对上一帧下发值），+ rate_gate 连续 2 帧确认；
#   - dist_alpha 0.2→0.08（压 bbox 宽度→距离→弹道 pitch 的抖动）。
# 可用环境变量覆盖做 A/B：AA_EXPOSURE / AA_FPS / AA_FILTER(ab|kf) / AA_KF_Q / AA_KF_R /
#   AA_RATE_GATE / AA_SEND_HZ / AA_LEAD_MS / AA_DIST_ALPHA / AA_TX_TRIGGER(frame|timer) / AA_TX_DEADBAND
EXPOSURE="${AA_EXPOSURE:-7500}"
FPS="${AA_FPS:-130}"
GAIN="${AA_GAIN:-32}"   # 2026-12-26：曝光降档提帧率时可经 AA_GAIN 同步提增益补偿亮度（默认16不变）
FILTER="${AA_FILTER:-kf}"
KF_Q="${AA_KF_Q:-30}"
KF_R="${AA_KF_R:-0.30}"
KF_GATE="${AA_KF_GATE:-16}"
RATE_GATE="${AA_RATE_GATE:-8.0}"
# P1（2026-12-22）：pitch 轴独立低带宽 KF + 测量质量门控 + 下发低通/死区
PITCH_KF_Q="${AA_PITCH_KF_Q:-6.0}"
PITCH_KF_R="${AA_PITCH_KF_R:-0.9}"
PITCH_KF_GATE="${AA_PITCH_KF_GATE:-9.0}"
PITCH_RATE_GATE="${AA_PITCH_RATE_GATE:-3.0}"
SEND_HZ="${AA_SEND_HZ:-200}"   # 2026-12-26：用户要求 >100Hz 发送，pacer 默认 200Hz（115200 波特下 14B 占 ~24% 带宽）
TX_TRIGGER="${AA_TX_TRIGGER:-frame}"
TX_DEADBAND="${AA_TX_DEADBAND:-0.03}"
TX_PITCH_DEADBAND="${AA_TX_PITCH_DEADBAND:-0.12}"
TX_MAX_STEP="${AA_TX_MAX_STEP:-1.4}"   # 下发逐帧步进限幅（60Hz 折算 84°/s）：重捕/换板阶跃摊平滑
TX_YAW_TAU_MS="${AA_TX_YAW_TAU_MS:-0}"     # yaw 低通 τ（0=关，保留 yaw 响应）
TX_PITCH_TAU_MS="${AA_TX_PITCH_TAU_MS:-90}" # pitch 低通 τ=50ms：限带宽，压 15–30Hz 抖动激励
TX_DOUBLE_SEND="${AA_TX_DOUBLE_SEND:-0}"    # 2026-12-24 默认改 0（单帧）：A/B 验证 C 板是否重复应用增量；设为 1 恢复双帧冲刷
LEAD_MS="${AA_LEAD_MS:-35}"
PITCH_LEAD_MS="${AA_PITCH_LEAD_MS:-10}"    # pitch 前馈下限降低（默认 35→10ms，少放大 pitch 速率噪声）
DIST_ALPHA="${AA_DIST_ALPHA:-0.08}"
# 启动前自动调曝光（只做一次）：按画面平均亮度迭代到目标 mean 后固定，替代写死 15ms 在暗场下欠曝
EXPOSURE_CALIB="${AA_EXPOSURE_CALIB:-0}"
TARGET_MEAN="${AA_TARGET_MEAN:-110}"
EXPOSURE_CALIB_MIN="${AA_EXPOSURE_CALIB_MIN:-2000}"
EXPOSURE_CALIB_MAX="${AA_EXPOSURE_CALIB_MAX:-12000}"
EXPOSURE_CALIB_TOL="${AA_EXPOSURE_CALIB_TOL:-10}"
if [ "$EXPOSURE_CALIB" = "1" ]; then
  CALIB_ARGS=(--exposure-calib --target-mean "$TARGET_MEAN" --exposure-calib-min "$EXPOSURE_CALIB_MIN" --exposure-calib-max "$EXPOSURE_CALIB_MAX" --exposure-calib-tol "$EXPOSURE_CALIB_TOL")
else
  CALIB_ARGS=(--no-exposure-calib --target-mean "$TARGET_MEAN")
fi
# 默认关闭 Bruce 本机 OpenCV 窗口（远程/无头看不到且 imshow 拖慢控制环 ~15ms），改看网页 MJPEG；
# 需要 Bruce 桌面窗口时设 AA_NO_DISPLAY=0。
NO_DISPLAY="${AA_NO_DISPLAY:-1}"
DISP_ARGS=()
[ "$NO_DISPLAY" = "1" ] && DISP_ARGS=(--no-display)
echo " 链路参数: filter=$FILTER yaw_kf(q=$KF_Q r=$KF_R gate=$KF_GATE rate_gate=$RATE_GATE) pitch_kf(q=$PITCH_KF_Q r=$PITCH_KF_R gate=$PITCH_KF_GATE rate_gate=$PITCH_RATE_GATE) send_hz=$SEND_HZ tx_trigger=$TX_TRIGGER tx_deadband=$TX_DEADBAND tx_pitch_deadband=$TX_PITCH_DEADBAND tx_max_step=$TX_MAX_STEP tx_yaw_tau_ms=$TX_YAW_TAU_MS tx_pitch_tau_ms=$TX_PITCH_TAU_MS tx_double_send=$TX_DOUBLE_SEND exp_calib=$EXPOSURE_CALIB(target_mean=$TARGET_MEAN range=$EXPOSURE_CALIB_MIN-$EXPOSURE_CALIB_MAX tol=$EXPOSURE_CALIB_TOL) fps=$FPS dist_alpha=$DIST_ALPHA lead_ms=$LEAD_MS/+$PITCH_LEAD_MS"

# 屏幕中心视觉伺服（默认开，AA_CENTER_SERVO=0 关闭）：识别上即把装甲板拉到屏幕中心
CENTER_ARGS=()
if [ "${AA_CENTER_PRED_ABS:-1}" != "1" ]; then
  CENTER_PRED_ARGS=(--no-center-pred-abs)
else
  CENTER_PRED_ARGS=(--center-pred-rate-gate "${CENTER_PRED_RATE_GATE:-6.0}" --center-pred-extra-lead-ms "${CENTER_PRED_EXTRA_LEAD_MS:-0}")
fi
if [ "${AA_CENTER_SERVO:-1}" = "1" ]; then
  CENTER_ARGS=(--center-servo --center-yaw-kp "${CENTER_YAW_KP:-0.14}" --center-kp "${CENTER_KP:-0.14}" --center-kd "${CENTER_KD:-0.12}" --center-send-hz "${CENTER_SEND_HZ:-200}" --center-ki "${CENTER_KI:-2.0}" --center-i-max "${CENTER_I_MAX:-3.0}" --center-max-step "${CENTER_MAX_STEP:-0.5}" --center-deadband "${CENTER_DEADBAND:-0.12}" --center-event-kick)
fi
# 2026-12-26 帧率提速（实测 trace 042640 证明）：
# 1) 相机 12ms 曝光下原生上限 82.9fps（帧周期=曝光12ms+0.06ms）；跟踪段掉到 50–67fps 是主循环未吃满相机：
#    非640尺寸 ROI crop 触发 letterbox+deblur（单次 infer_ms 8ms），ROI 落空同帧再跑全图双推理，耗时越过 12ms 节拍导致跳帧。
#    640×640 原生全图快路径免 letterbox（TensorRT 下实测 infer_ms 3.4ms、lat_ms 4.5ms），默认 --no-roi 走全图单次快路径（AA_NO_ROI=0 恢复 ROI）。
# 2) 若要突破 82.9fps 原生相机帧率：必须降低曝光并提增益补偿亮度，例如：
#    AA_EXPOSURE=7500 AA_GAIN=32 AA_FPS=130 AA_EXPOSURE_CALIB=0 bash scripts/follow_test.sh
# 关闭真机 deblur/精修包装（实测 trace 042640：反卷积去模糊在丢检后 max_age_s=0.2s 窗口内把 88% 慢帧推至 25–40ms；
# 且角点精修单块板另需 ~2.4ms。off 模式仅调 1 次底层 TRT 推理，与已实测满血 82.9fps 的全图直通段完全一致）；
# 需要恢复去模糊+精修设 AA_LIVE_DEBLUR=deblur，仅角点精修设 AA_LIVE_DEBLUR=refine。
DEBLUR_ARGS=(--live-deblur "${AA_LIVE_DEBLUR:-off}")
# 默认固定 AA_CAM_EXP_LAG_MS=6ms + MCU 硬件采样时刻插值（_history_mcu 已消除簇发插值抖动）；AA_CAM_LAG_AUTO=1 可开启在线自校准
CAM_LAG_AUTO_ARGS=(--no-cam-lag-auto)
[ "${AA_CAM_LAG_AUTO:-0}" = "1" ] && CAM_LAG_AUTO_ARGS=(--cam-lag-auto)
ROI_ARGS=()
[ "${AA_NO_ROI:-1}" = "1" ] && ROI_ARGS=(--no-roi)
CMD=("$PY" -u -m autoaim.live_simfire_best_entry
  --config config/competition_live.yaml
  --source daheng --detector onnx
  --detector-device "${AA_DEVICE:-trt}"
  "${DEBLUR_ARGS[@]}"
  --web-preview "$PREVIEW_PORT" "${DISP_ARGS[@]}"
  --serial
  "${ROI_ARGS[@]}"
  --gain "$GAIN" --exposure "$EXPOSURE" --fps "$FPS" --onnx-threads 8
  "${CALIB_ARGS[@]}"
  --lead-ms "$LEAD_MS" --pitch-lead-ms "$PITCH_LEAD_MS" --pitch-drop-frac "${AA_PITCH_DROP_FRAC:-0.1667}" --ag-motor-lag-comp-ms "${AA_AG_MOTOR_LAG_MS:-55}" --link-delay-ms "${AA_LINK_DELAY_MS:-6}" --hold-ms "${AA_HOLD_MS:-200}" --sim-pitch-comp "${SIM_PITCH_COMP:-off}" \
  --yaw-tof-scale "${AA_YAW_TOF_SCALE:-1.0}" --yaw-v0 "${AA_YAW_V0:-12.0}" --yaw-aim-tau-ms "${AA_YAW_AIM_TAU_MS:-12}" --yaw-mv-lead-cap "${AA_YAW_MV_LEAD_CAP:-5.0}" \
  --ag-horizon-comp-ms "${AA_AG_HCOMP_MS:-75}" --ag-orbit-comp-ms "${AA_AG_OCOMP_MS:-5}" \
  --ag-orbit-r-m "${AA_AG_ORBIT_R:-0.32}" --ag-n-slots "${AA_AG_N_SLOTS:-4}" --cs-soft-landing-kp "${AA_CS_GOV_KP:-30}" \
  --cam-exposure-lag-ms "${AA_CAM_EXP_LAG_MS:-3}" "${CAM_LAG_AUTO_ARGS[@]}" --ag-mv-lead-cap "${AA_AG_MV_CAP:-6.0}" --ag-max-total-lead-deg "${AA_AG_TOT_CAP:-7.0}" \
  --filter "$FILTER" --kf-q "$KF_Q" --kf-r "$KF_R" --kf-gate "$KF_GATE"
  --pitch-kf-q "$PITCH_KF_Q" --pitch-kf-r "$PITCH_KF_R" --pitch-kf-gate "$PITCH_KF_GATE" --pitch-rate-gate "$PITCH_RATE_GATE"
  --send-hz "$SEND_HZ" --tx-trigger "$TX_TRIGGER" --tx-deadband "$TX_DEADBAND" --tx-max-step "$TX_MAX_STEP"
  --tx-pitch-deadband "$TX_PITCH_DEADBAND" --tx-pitch-tau-ms "$TX_PITCH_TAU_MS" --tx-yaw-tau-ms "$TX_YAW_TAU_MS" --max-slew-dps 540
  --$([ "$TX_DOUBLE_SEND" = "1" ] && echo tx-double-send || echo no-tx-double-send)
  --rate-gate "$RATE_GATE" --lock-grace "${LOCK_GRACE:-0.25}" --yaw-damp "${YAW_DAMP:-0.02}" --dist-alpha "$DIST_ALPHA" "${CENTER_ARGS[@]}" "${CENTER_PRED_ARGS[@]}"
  --sim-plate small --sim-spin "${SIM_SPIN:-0}" --sim-plates "${SIM_PLATES:-4}"
  --sim-distance "${SIM_DISTANCE:-3.67}" --sim-azimuth "${SIM_AZIMUTH:--15.0}" --sim-armor-radius "${SIM_ARMOR_RADIUS:-0.255}"
  --sim-pitch-level-deg "${SIM_PITCH_LEVEL_DEG:-61.9}"
  --sim-gate track
  --trace "$TRACE" --log "$LOG" --session-id "follow_${STAMP}")

# 4) 启动；Ctrl+C / 关闭窗口 / 停止脚本 时连带结束子进程与预览窗口
"${CMD[@]}" &
CHILD=$!
VIEW_PIDS=()
PLOT_PY="${AA_PLOT_PY:-/usr/bin/python3}"        # Bruce 上带 Pillow 的解释器（无 matplotlib，脚本纯 Pillow）
PLOT_DIR="${AA_PLOT_DIR:-$HOME/桌面}"
PLOTTED=0
plot_results() {
  [ "$PLOTTED" = "1" ] && return 0
  PLOTTED=1
  if [ ! -s "$TRACE" ]; then
    echo "（trace 为空，跳过时序图生成）"
    return 0
  fi
  if [ ! -f "$HERE/plot_session.py" ]; then
    echo "（缺少 plot_session.py，跳过时序图生成）"
    return 0
  fi
  mkdir -p "$PLOT_DIR" 2>/dev/null || true
  echo " 正在生成时序图 → $PLOT_DIR/（yaw/pitch + dets/仿真命中率 + 旋转/移动预测指标）…"
  if "$PLOT_PY" "$HERE/plot_session.py" --trace "$TRACE" --out-dir "$PLOT_DIR" --label "follow_${STAMP}"; then
    echo " 时序图已保存到桌面：$PLOT_DIR/跟随时序_follow_${STAMP}_1_yaw_pitch.png"
    echo "                       $PLOT_DIR/跟随时序_follow_${STAMP}_2_dets_simfire.png"
    echo "                       $PLOT_DIR/跟随时序_follow_${STAMP}_3_prediction.png"
  else
    echo "（时序图生成失败，不影响测试结果）"
  fi
}
close_views() {
  for p in "${VIEW_PIDS[@]:-}"; do
    [ -n "$p" ] && kill -TERM "$p" 2>/dev/null || true
  done
  pkill -f "user-data-dir=/tmp/autoaim_view_${PREVIEW_PORT}_" 2>/dev/null || true
}
open_views() {
  [ "$VIEW" = "1" ] || return 0
  [ -n "${DISPLAY:-}" ] || return 0
  local chrome=""
  for b in google-chrome google-chrome-stable chromium chromium-browser microsoft-edge; do
    if command -v "$b" >/dev/null 2>&1; then chrome="$b"; break; fi
  done
  if [ -z "$chrome" ]; then
    echo "未找到浏览器，跳过实时窗口；可手动打开 http://127.0.0.1:${PREVIEW_PORT}/"
    return 0
  fi
  # 等网页预览就绪（最多 15 s；子进程提前退出则放弃）
  local ready=0
  for _i in $(seq 1 150); do
    kill -0 "$CHILD" 2>/dev/null || return 0
    if curl -fsS --max-time 0.3 "http://127.0.0.1:${PREVIEW_PORT}/" >/dev/null 2>&1; then
      ready=1; break
    fi
    sleep 0.1
  done
  [ "$ready" = "1" ] || { echo "网页预览未就绪，跳过实时窗口"; return 0; }
  local prof="/tmp/autoaim_view_${PREVIEW_PORT}"
  rm -rf "${prof}_a" "${prof}_b"
  "$chrome" --user-data-dir="${prof}_a" --no-first-run --no-default-browser-check \
      --password-store=basic --disable-dev-shm-usage \
      --app="http://127.0.0.1:${PREVIEW_PORT}/view/a" \
      --window-size=720,800 --window-position=30,70 >/dev/null 2>&1 &
  VIEW_PIDS+=("$!")
  "$chrome" --user-data-dir="${prof}_b" --no-first-run --no-default-browser-check \
      --password-store=basic --disable-dev-shm-usage \
      --app="http://127.0.0.1:${PREVIEW_PORT}/view/b" \
      --window-size=720,780 --window-position=770,70 >/dev/null 2>&1 &
  VIEW_PIDS+=("$!")
  "$chrome" --user-data-dir="${prof}_c" --no-first-run --no-default-browser-check \
      --password-store=basic --disable-dev-shm-usage \
      --app="http://127.0.0.1:${PREVIEW_PORT}/view/c" \
      --window-size=1000,640 --window-position=1510,70 >/dev/null 2>&1 &
  VIEW_PIDS+=("$!")
  echo " 实时窗口已弹出：识别窗口(A) /view/a ｜ 弹道窗口(B) /view/b ｜ 跟随时序实时线(C) /view/c（原始流 /a /b 仍可远程看）"
}
cleanup() {
  kill -TERM "$CHILD" 2>/dev/null || true
  wait "$CHILD" 2>/dev/null || true
  close_views
  plot_results
}
trap 'cleanup; exit 130' INT TERM HUP
open_views
wait "$CHILD"
RC=$?
trap - INT TERM HUP
close_views
plot_results

echo
echo "=== 跟随测试结束 (exit=$RC)  $(date '+%F %T') ==="
echo "日志:  $LOG"
echo "Trace: $TRACE"
if [ "$RC" -ne 0 ] && [ "$RC" -ne 130 ] && [ "$RC" -ne 143 ]; then
  read -r -t 40 -p "异常退出，按回车立即关闭（40 秒后自动关闭）…" _ || true
fi
exit "$RC"
