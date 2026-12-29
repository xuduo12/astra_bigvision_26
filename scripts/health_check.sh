#!/usr/bin/env bash
# 真机一键体检：相机 / GPU / 串口链路 三项一起查，输出 PASS/FAIL 汇总。
# 只读：不发任何串口指令、不动云台、不发弹。
# 用法（Bruce 上）：bash scripts/health_check.sh
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO" || exit 1
PY="${AA_PY:-/opt/autoaim-gpu-venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"

echo "=================== 真机体检 ==================="
echo "时间: $(date '+%F %T')   主机: $(hostname)   IP: $(hostname -I | awk '{print $1}')"

# 1) GPU / CUDA
CU=$( "$PY" - <<'EOF' 2>/dev/null
import ctypes
try:
    c = ctypes.CDLL("libcuda.so.1")
    rc = c.cuInit(0)
    n = ctypes.c_int()
    c.cuDeviceGetCount(ctypes.byref(n))
    print("OK %d" % n.value if rc == 0 else "FAIL rc=%d" % rc)
except Exception as e:
    print("FAIL %s" % e)
EOF
)
echo "[1/3] CUDA 推理: ${CU:-FAIL 未知}   (OK=GPU 可用；FAIL=需重启 Bruce，Xid 31/154)"

# 2) 相机：是否枚举 + USB 速率 + 能否打开
CAM_DEV=$(lsusb 2>/dev/null | grep -ci "daheng\|2ba2:4d55")
CAM_SPEED=$(lsusb -t 2>/dev/null | grep -B99 "Daheng" | tail -1 | grep -o "[0-9]*M" | head -1)
echo "[2/3] 大恒相机: 枚举=${CAM_DEV}  USB速率=${CAM_SPEED:-?}(需 5000M/10000M)"
if [ "$CAM_DEV" = "0" ]; then
  echo "      → 相机根本没插上/没枚举：插到 USB3.0 蓝色口（直连主板，勿经 USB2 hub）"
elif [ "${CAM_SPEED:-0}" != "5000M" ] && [ "${CAM_SPEED:-0}" != "10000M" ]; then
  echo "      → 相机挂在 USB2.0 总线上，MER-139 只允许 USB3.0：换到蓝色口"
fi
"$PY" "$HERE/vision_selfcheck.py" --frames 3 --out /tmp/autoaim_vision_check.png 2>&1 \
  | grep -E "^==|^CUDA|^相机已打开|^✗|^帧数|^检测:|^低阈值|^  [✓△✗⚠]" | sed 's/^/      /'

# 3) 串口链路（被动只读）
DEV=$(ls /dev/serial/by-id/* 2>/dev/null | head -1)
[ -z "$DEV" ] && DEV=$(ls /dev/ttyUSB* 2>/dev/null | head -1)
echo "[3/3] 串口: ${DEV:-未找到}"
if [ -n "$DEV" ]; then
  # 线上角度单位跟随 config（serial.angle_unit，默认 rad；旧固件过渡用 deg）
  UNIT=$(grep -o "angle_unit:[[:space:]]*[a-z]*" "$HERE/../config/competition_live.yaml" 2>/dev/null \
         | head -1 | sed 's/.*angle_unit:[[:space:]]*//')
  [ -z "$UNIT" ] && UNIT=rad
  echo "      角度单位: $UNIT（config serial.angle_unit；与 C 板固件不一致会差 1.745 倍）"
  "$PY" "$HERE/check_link.py" --port "$DEV" --seconds 4 --unit "$UNIT" 2>&1 \
    | grep -E "被动监听|判定 RX|帧率" | sed 's/^/      /'
  echo "      → 若 0 字节：模块 TXD→C 板 PG9(RX)、RXD→PG14(TX)、GND 共地；"
  echo "        也可把两根信号线对调再试（接反时正好表现为 0 字节）"
fi
echo "==============================================="
