#!/usr/bin/env bash
# 新启动方式：与现网跟随启动参数完全一致，唯一区别是检测器改为加载预构建的
# FP16 TensorRT .engine（autoaim.live_simfire_engine 仅替换 OnnxDetector，其余原版代码不动）。
# 用法:
#   scripts/start_engine_follow.sh          # 停旧跟随进程 → 后台启动 .engine 版，日志/ trace 在 /tmp/bruce_follow_engine_*
#   scripts/start_engine_follow.sh stop     # 停止
#   scripts/start_engine_follow.sh status   # 查看
#   scripts/start_engine_follow.sh print    # 只打印将执行的命令
#   scripts/start_engine_follow.sh views    # 仅为当前运行的 .engine 进程弹出 A/B/C 三个实时窗口
# 环境变量:
#   AA_TRT_ENGINE   引擎路径（默认 weights/rm4pt_best_fp16_sm89.engine）
#   AA_ENGINE_PORT  预览端口（默认 8090，同原版）
#   AA_TRT_LIBS     TensorRT 动态库目录（默认自动探测 robomasterc/tensorrt_libs）
#   AA_VIEW=0       启动时不自动弹出识别/弹道/时序三个窗口
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO" || { echo "找不到目录 $REPO"; exit 1; }

# 桌面会话变量（与 scripts/follow_test.sh 一致，SSH 手动运行时自动补全）
export DISPLAY="${DISPLAY:-:1}"
if [ -z "${XAUTHORITY:-}" ] && [ -r "/run/user/$(id -u)/gdm/Xauthority" ]; then
  export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

MODE="${1:-start}"
[ "$MODE" = "status" ] || [ "$MODE" = "stop" ] || [ "$MODE" = "print" ] || [ "$MODE" = "views" ] || MODE="start"

# TensorRT 动态库（与 ORT TRT EP 用的是同一套 10.16.1 库）
TRT_LIBS="${AA_TRT_LIBS:-/workspace/anaconda3/envs/robomasterc/lib/python3.11/site-packages/tensorrt_libs}"
if [ ! -d "$TRT_LIBS" ]; then
  echo "找不到 TensorRT 库目录: $TRT_LIBS（可用 AA_TRT_LIBS 指定）"; exit 1
fi
export LD_LIBRARY_PATH="$TRT_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# py3.10 版 TensorRT Python 绑定放在仓库 third_party/trt_py310（仅新入口使用）
export PYTHONPATH="$REPO/third_party/trt_py310:$REPO${PYTHONPATH:+:$PYTHONPATH}"

GPU_PY="${AA_GPU_VENV:-/opt/autoaim-gpu-venv}/bin/python"
if [ -x "$GPU_PY" ] && [ -r "$HERE/gpu_env.sh" ]; then
  . "$HERE/gpu_env.sh"
fi
PY="${PY:-$(command -v python3)}"
PY="${PY:-$GPU_PY}"

ENGINE="${AA_TRT_ENGINE:-$REPO/weights/rm4pt_best_fp16_sm89.engine}"
if [ ! -f "$ENGINE" ]; then
  echo "找不到引擎文件: $ENGINE"
  echo "请先在目标机重建: /workspace/anaconda3/envs/robomasterc/bin/python tools/build_trt_engine.py --onnx weights/rm4pt_best.onnx --out weights/rm4pt_best_fp16_sm89.engine"
  exit 1
fi
export AA_TRT_ENGINE="$ENGINE"
PREVIEW_PORT="${AA_ENGINE_PORT:-8090}"
VIEW="${AA_VIEW:-1}"   # 1=启动后自动弹出识别 /view/a + 弹道 /view/b + 跟随时序 /view/c（同原版 follow_test.sh）

# 原版跟随启动参数（与正在运行的 python -m autoaim.live_simfire 命令逐项一致，仅入口模块不同）
run_args=(
  -m autoaim.live_simfire_engine
  --config config/competition_live.yaml
  --source daheng --detector onnx --detector-device trt --live-deblur off
  --web-preview "$PREVIEW_PORT" --no-display --serial --no-roi
  --gain 32 --exposure 7500 --fps 130 --onnx-threads 8
  --no-exposure-calib --target-mean 110
  --lead-ms 35 --pitch-lead-ms 10 --pitch-drop-frac 0.1667
  --ag-motor-lag-comp-ms 55 --link-delay-ms 10 --hold-ms 200
  --sim-pitch-comp off --yaw-tof-scale 1.0 --yaw-v0 12.0 --yaw-aim-tau-ms 12
  --yaw-mv-lead-cap 5.0 --ag-horizon-comp-ms 75 --ag-orbit-comp-ms 5
  --ag-orbit-r-m 0.32 --ag-n-slots 4 --cs-soft-landing-kp 30
  --cam-exposure-lag-ms 3 --no-cam-lag-auto --ag-mv-lead-cap 6.0
  --ag-max-total-lead-deg 7.0
  --filter kf --kf-q 30 --kf-r 0.30 --kf-gate 16
  --pitch-kf-q 6.0 --pitch-kf-r 0.9 --pitch-kf-gate 9.0 --pitch-rate-gate 3.0
  --send-hz 200 --tx-trigger frame --tx-deadband 0.03 --tx-max-step 1.4
  --tx-pitch-deadband 0.12 --tx-pitch-tau-ms 50 --tx-yaw-tau-ms 0
  --max-slew-dps 540 --no-tx-double-send --rate-gate 8.0 --lock-grace 0.25
  --yaw-damp 0.02 --dist-alpha 0.08
  --center-servo --center-yaw-kp 0.14 --center-kp 0.14 --center-kd 0.12
  --center-send-hz 200 --center-ki 2.0 --center-i-max 3.0 --center-max-step 0.5
  --center-deadband 0.12 --center-pred-rate-gate 6.0 --center-pred-extra-lead-ms 0
  --sim-plate small --sim-spin 0 --sim-plates 4 --sim-distance 3.67
  --sim-azimuth -15.0 --sim-armor-radius 0.255 --sim-pitch-level-deg 61.9
  --sim-gate track
)

open_views() {
  # 与原版 scripts/follow_test.sh 的 open_views 完全一致：三个 Chrome app 窗口（专用 profile）
  [ "$VIEW" = "1" ] || return 0
  [ -n "${DISPLAY:-}" ] || { echo "无 DISPLAY，跳过实时窗口"; return 0; }
  local chrome=""
  for b in google-chrome google-chrome-stable chromium chromium-browser microsoft-edge; do
    if command -v "$b" >/dev/null 2>&1; then chrome="$b"; break; fi
  done
  if [ -z "$chrome" ]; then
    echo "未找到浏览器，跳过实时窗口；可手动打开 http://127.0.0.1:${PREVIEW_PORT}/"
    return 0
  fi
  local ready=0
  for _i in $(seq 1 150); do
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
  "$chrome" --user-data-dir="${prof}_b" --no-first-run --no-default-browser-check \
      --password-store=basic --disable-dev-shm-usage \
      --app="http://127.0.0.1:${PREVIEW_PORT}/view/b" \
      --window-size=720,780 --window-position=770,70 >/dev/null 2>&1 &
  "$chrome" --user-data-dir="${prof}_c" --no-first-run --no-default-browser-check \
      --password-store=basic --disable-dev-shm-usage \
      --app="http://127.0.0.1:${PREVIEW_PORT}/view/c" \
      --window-size=1000,640 --window-position=1510,70 >/dev/null 2>&1 &
  echo " 实时窗口已弹出：识别窗口(A) /view/a ｜ 弹道窗口(B) /view/b ｜ 跟随时序实时线(C) /view/c（原始流 /a /b 仍可远程看）"
}

if [ "$MODE" = "views" ]; then
  open_views
  exit 0
fi

if [ "$MODE" = "print" ]; then
  echo "PYTHONPATH=$PYTHONPATH"
  echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
  echo "AA_TRT_ENGINE=$AA_TRT_ENGINE"
  echo "$PY ${run_args[*]}"
  exit 0
fi

if [ "$MODE" = "status" ]; then
  PIDFILE=/tmp/bruce_follow_engine.pid
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "engine 跟随运行中 PID=$(cat "$PIDFILE")"
    tail -n 3 /tmp/bruce_follow_engine_latest.log 2>/dev/null
  else
    echo "engine 跟随未运行"
  fi
  exit 0
fi

STOP_OLD="${AA_ENGINE_STOP_OLD:-1}"
if [ "$MODE" = "stop" ] || [ "$STOP_OLD" = "1" ]; then
  # 与 scripts/follow_test.sh 相同的停旧逻辑：停掉所有 autoaim.live_* 跟随进程（含原版），避免相机占用
  pkill -f 'python[0-9.]*.*-m autoaim\.live_' 2>/dev/null || true
  for _i in $(seq 1 30); do
    pgrep -f 'python[0-9.]*.*-m autoaim\.live_' >/dev/null 2>&1 || break
    sleep 0.1
  done
  if pgrep -f 'python[0-9.]*.*-m autoaim\.live_' >/dev/null 2>&1; then
    pkill -KILL -f 'python[0-9.]*.*-m autoaim\.live_' 2>/dev/null || true
  fi
  sleep 0.3
  [ "$MODE" = "stop" ] && { echo "已停止跟随进程"; exit 0; }
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="/tmp/bruce_follow_engine_${STAMP}.log"
TRACE="/tmp/bruce_follow_engine_${STAMP}_trace.jsonl"
ln -sfn "$LOG" /tmp/bruce_follow_engine_latest.log
ln -sfn "$TRACE" /tmp/bruce_follow_engine_latest_trace.jsonl

# 自动采集录制：与跟随进程同生命周期启动/结束（原始帧 JPEG + 逐帧时间戳 + C板发火事件）
# 关闭录制：AA_CAPTURE=0；自定义根目录：AA_CAPTURE_ROOT=/path
CAPTURE_ROOT="${AA_CAPTURE_ROOT:-/tmp/autoaim_capture}"
if [ "${AA_CAPTURE:-1}" != "0" ]; then
  export AA_CAPTURE_DIR="$CAPTURE_ROOT"
  export AA_CAPTURE_SESSION="engine_${STAMP}"
else
  export AA_CAPTURE=0
fi

echo "启动 .engine 跟随 ($(date '+%F %T'))"
echo "  引擎: $AA_TRT_ENGINE"
echo "  日志: $LOG"
echo "  Trace: $TRACE"
echo "  采集录制: $CAPTURE_ROOT/engine_${STAMP}/（原始帧+时间戳+发火事件，AA_CAPTURE=0 可关）"
nohup "$PY" -u "${run_args[@]}" --trace "$TRACE" --log "$LOG" \
  --session-id "engine_${STAMP}" >> "$LOG" 2>&1 &
NEWPID=$!
echo "$NEWPID" > /tmp/bruce_follow_engine.pid
sleep 3
if ! kill -0 "$NEWPID" 2>/dev/null; then
  echo "启动失败，日志尾部："
  tail -n 20 "$LOG"
  exit 1
fi
echo "  PID: $NEWPID"
grep -E "detector |Traceback|ERROR" "$LOG" | head -3
open_views
