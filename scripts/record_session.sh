#!/usr/bin/env bash
# 一键录制一个 session（契约 §7.3）：建目录 → live_follow 录视频+trace → meta → analyze → verify。
#
# 用法：scripts/record_session.sh <session_id> [static|dynamic|balanced|exp] [seconds]
# 例  ：scripts/record_session.sh 20261222_large_3m_0_static_80ms_r01 static 30
#       scripts/record_session.sh 20261222_small_3m_0_static_80ms_r01 exp 30
# exp = 2026-12-22 v3 降噪三件套（15ms@60fps / KF q30 r0.30 / 帧触发 60Hz + 0.03° 死区；见 config/experiment_20261222_follow.yaml）
#
# 环境变量（缺省 = 真机大恒相机）：
#   PYTHON=<python3>       解释器（NUC 上 /usr/bin/python3）
#   AA_DATA_ROOT=<dir>     session 根目录（默认 <AA_ROOT>/data）
#   AA_SOURCE=<source>     daheng|synthetic|video:<path>（默认 daheng）
#   AA_DETECTOR=<name>     onnx|threshold（空=按配置，不传 --detector）
#   AA_DISPLAY=1           有头显示（默认无头 --no-display）
#   AA_SERIAL=0|1          强制关/开 --serial；默认 daheng 源开、非 daheng 源关
#                          （本地合成/回放没有串口，强行 --serial 会打不开端口）
#   AA_PROFILE=<name>      不传第 2 个参数时的 profile
#   AA_EXTRA_ARGS="..."    追加给 live_follow 的额外参数（推荐值见
#                          docs/analysis/league/REAL_FOLLOW_PARETO_PARAMS.md；不影响既有 profile）
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: record_session.sh <session_id> [static|dynamic|balanced] [seconds]" >&2
  exit 2
fi
SID="$1"
PROFILE="${2:-${AA_PROFILE:-static}}"
SECS="${3:-30}"

AA_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
DATA_ROOT="${AA_DATA_ROOT:-$AA_ROOT/data}"
SOURCE="${AA_SOURCE:-daheng}"
DETECTOR="${AA_DETECTOR:-}"

case "$PROFILE" in
  static|dynamic|balanced|exp) ;;
  *) echo "[record] ERROR: unknown profile '$PROFILE'（static|dynamic|balanced|exp）" >&2; exit 2 ;;
esac
if ! [[ "$SID" =~ ^[0-9]{8}_ ]]; then
  echo "[record] ERROR: session_id 必须以 YYYYMMDD_ 开头（契约 §2）: $SID" >&2
  exit 2
fi
DATE_DIR="${SID:0:4}-${SID:4:2}-${SID:6:2}"
D="$DATA_ROOT/$DATE_DIR/$SID"
cd "$AA_ROOT"

if [ ! -f tools/session_meta.py ] || [ ! -f tools/verify_session.py ]; then
  echo "[record] ERROR: 缺少 tools/session_meta.py / tools/verify_session.py（部署包不完整）" >&2
  exit 2
fi
# 先校验 session_id（fail fast，别录完 30 s 才发现名字非法）
"$PY" tools/session_meta.py --session "$D" --validate >/dev/null || {
  echo "[record] ERROR: session_id 非法，见上一条错误；期望格式见契约 §2" >&2
  exit 2
}

mkdir -p "$D/raw" "$D/logs" "$D/raw/frames"
[ -f "$D/notes.md" ] || : > "$D/notes.md"

# ---- 参数组（沿用既有 static/dynamic/balanced 数值）----
COMMON=(--config config/competition_live.yaml --source "$SOURCE" --seconds "$SECS"
        --record "$D/raw/video.mp4"
        --trace "$D/logs/live_follow.trace.jsonl"
        --log "$D/logs/live_follow_detail.log"
        --session-id "$SID" --profile "$PROFILE")
if [ -n "$DETECTOR" ]; then
  COMMON+=(--detector "$DETECTOR")
fi
if [ "${AA_DISPLAY:-0}" != "1" ]; then
  COMMON+=(--no-display)
fi
# 录的是跟随视频，真机必须 --serial（只发目标、绝不发 fire；安全红线不变）。
# 非 daheng 源（合成/视频回放，本地冒烟）没有串口，默认不加，可用 AA_SERIAL=1 强制。
SERIAL_FLAG=()
if [ "${AA_SERIAL:-auto}" = "1" ]; then
  SERIAL_FLAG=(--serial)
elif [ "${AA_SERIAL:-auto}" = "0" ]; then
  echo "[record] AA_SERIAL=0：不加 --serial（dyaw/state 将为 null）"
elif [ "$SOURCE" = "daheng" ]; then
  SERIAL_FLAG=(--serial)
else
  echo "[record] source=$SOURCE 非 daheng：不加 --serial（本地无串口，dyaw 为 null）"
fi
COMMON+=("${SERIAL_FLAG[@]+"${SERIAL_FLAG[@]}"}")

case "$PROFILE" in
  static)
    PROFILE_ARGS=(--smooth-alpha 0.25 --smooth-beta 0.05 --max-step 3
                  --pitch-alpha 0.30 --pitch-max-step 1.5)
    MODE=static ;;
  dynamic)
    PROFILE_ARGS=(--fast --fps 50 --exposure 25000 --target-mean 90
                  --lead-ms 70 --pitch-lead-ms 50 --max-step 8 --smooth-beta 0.12
                  --lock-grace 0.50)
    MODE=dynamic ;;
  balanced)
    PROFILE_ARGS=(--fast --fps 50 --exposure 20000 --no-adaptive
                  --lead-ms 70 --pitch-lead-ms 50 --max-step 8 --smooth-beta 0.12
                  --lock-grace 0.50)
    MODE=dynamic ;;
  exp)
    # 2026-12-22 v3 降噪三件套（GPU 检测 11–12 ms → 15 ms 曝光 @60 fps 与电控接收同频 + CV 卡尔曼降噪
    # q=30/r=0.30 + 角速度死区 8°/s + 帧触发 60Hz / 静止 0.03° 死区 + dist_alpha 0.08；相机需补光）
    PROFILE_ARGS=(--gain 16 --exposure 15000 --fps 60 --no-adaptive --onnx-threads 8
                  --lead-ms 35 --pitch-lead-ms 35 --link-delay-ms 10 --hold-ms 250
                  --filter kf --kf-q 30 --kf-r 0.30 --kf-gate 16
                  --send-hz 60 --tx-trigger frame --tx-deadband 0.03 --max-slew-dps 540
                  --rate-gate 8.0 --lock-grace 0.45 --dist-alpha 0.08)
    MODE=static ;;
esac

on_error() {
  rc=$?
  printf '[record] ERROR: 步骤失败（exit=%s）；半成品保留在 %s\n' "$rc" "$D" >&2
  printf '[record] 排查：%s/logs/live_follow.log、tools/session_meta.py、tools/analyze_session.py\n' \
    "$D" >&2
  exit "${rc}"
}
trap on_error ERR

echo "[record] AA_ROOT=$AA_ROOT"
echo "[record] session=$SID profile=$PROFILE mode=$MODE seconds=$SECS source=$SOURCE"
echo "[record] dir=$D"
echo "[record] argv=$PY -m autoaim.live_follow ${COMMON[*]} ${PROFILE_ARGS[*]}"

# ---- 1. 录视频 + trace（tee 到 logs/live_follow.log，保留 live_follow 退出码）----
EXTRA_ARGS=()
if [ -n "${AA_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${AA_EXTRA_ARGS})
fi
echo "[record] extra_args=${EXTRA_ARGS[*]:-}"
set +e
"$PY" -m autoaim.live_follow "${COMMON[@]}" "${PROFILE_ARGS[@]}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 \
  | tee "$D/logs/live_follow.log"
RC=${PIPESTATUS[0]}
set -e
if [ "$RC" -ne 0 ]; then
  echo "[record] ERROR: live_follow 退出码 $RC（半成品保留在 $D）" >&2
  trap - ERR
  exit "$RC"
fi

# ---- 2. detail log 兼容：旧包写 ~/live_follow_detail.log；仅当 HOME 更新时覆盖 ----
HOME_DETAIL="$HOME/live_follow_detail.log"
DETAIL="$D/logs/live_follow_detail.log"
if [ -f "$HOME_DETAIL" ]; then
  if ! cmp -s "$HOME_DETAIL" "$DETAIL" 2>/dev/null; then
    if [ ! -f "$DETAIL" ] || [ "$HOME_DETAIL" -nt "$DETAIL" ]; then
      cp "$HOME_DETAIL" "$DETAIL"
      echo "[record] 兼容旧包：~/live_follow_detail.log 更新，覆盖 session detail"
    else
      echo "[record] note: ~/live_follow_detail.log 存在但较旧，保留 session 内 detail"
    fi
  fi
fi
if [ ! -f "$DETAIL" ]; then
  echo "[record] ERROR: 缺少 $DETAIL（live_follow 未产出 1 Hz 文本日志）" >&2
  trap - ERR
  exit 2
fi

# ---- 3. meta.json（解析 sid、填 git/固件/相机/参数；已存在则合并）----
"$PY" tools/session_meta.py --session "$D" --profile "$PROFILE"

# ---- 4. 指标复算（契约 §7.1；文件未就绪时明确报错，不静默跳过）----
if [ ! -f tools/analyze_session.py ]; then
  echo "[record] ERROR: tools/analyze_session.py 不存在（metrics 工作流未就绪）" >&2
  echo "[record] 半成品保留在 $D；analyze_session.py 就绪后重跑：" >&2
  echo "[record]   $PY tools/session_meta.py --session '$D' --profile '$PROFILE'" >&2
  echo "[record]   $PY tools/analyze_session.py --session '$D'" >&2
  echo "[record]   $PY tools/verify_session.py --session '$D'" >&2
  trap - ERR
  exit 2
fi
"$PY" tools/analyze_session.py --session "$D"

# ---- 5. G5 门禁（门禁 FAIL 是正常结果，不是脚本错误，故先关 ERR trap 再捕获退出码）----
trap - ERR
set +e
"$PY" tools/verify_session.py --session "$D"
VRC=$?
set -e

echo
echo "[record] session: $D"
echo "[record] video : $D/raw/video.mp4"
echo "[record] trace : $D/logs/live_follow.trace.jsonl"
echo "[record] logs  : $D/logs/live_follow.log / live_follow_detail.log"
if [ "$VRC" -eq 0 ]; then
  echo "[record] G5 gate: PASS"
else
  echo "[record] G5 gate: FAIL (verify_session rc=$VRC)"
fi
echo "[record] 下一步："
echo "[record]   1) 补 meta.json 人工字段：operator / safety_officer / target.color / lighting"
echo "[record]   2) 重跑门禁：$PY tools/verify_session.py --session '$D'"
echo "[record]   3) 归档 video（不进 git）+ meta/metrics/logs/trace（进 git，见契约 §8）"
exit "$VRC"