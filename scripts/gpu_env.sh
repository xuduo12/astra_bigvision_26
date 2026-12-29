#!/usr/bin/env bash
# 在 Bruce 等带 NVIDIA GPU 的主机上，为 /opt/autoaim-gpu-venv 注入 CUDA/cuDNN 库路径。
# 用法：source scripts/gpu_env.sh   （然后 $PY 即 GPU venv 解释器）
# 说明：onnxruntime-gpu wheel 不含 CUDA/cuDNN 动态库；优先复用本机 conda 已安装的
#       nvidia-*-cu12 库（避免重复下载 2 GB），找不到时用 venv 自带的 nvidia 包。
VENV="${AA_GPU_VENV:-/opt/autoaim-gpu-venv}"
export PY="$VENV/bin/python"
LIBS=()
for BASE in "$VENV/lib/python3.10/site-packages/nvidia" \
            "/workspace/anaconda3/envs/robomaster/lib/python3.10/site-packages/nvidia"; do
  if [ -d "$BASE" ]; then
    for d in "$BASE"/*/lib; do
      [ -d "$d" ] && LIBS+=("$d")
    done
  fi
done
# 可选 TensorRT 10 库（本机 conda 已有；用于 device=trt，首次需构建 engine 缓存）
# 2026-12-23：TRT FP16 检测 p50 ~3 ms（原 CUDA EP ~9-11 ms），有 TRT 库时默认走 trt；
# 需要回退旧路径可显式传 AA_DEVICE=cuda。
if [ -d "/workspace/anaconda3/envs/robomasterc/lib/python3.11/site-packages/tensorrt_libs" ]; then
  LIBS+=("/workspace/anaconda3/envs/robomasterc/lib/python3.11/site-packages/tensorrt_libs")
  export AA_DEVICE="${AA_DEVICE:-trt}"
fi
if [ "${#LIBS[@]}" -gt 0 ]; then
  JOINED="$(IFS=:; echo "${LIBS[*]}")"
  export LD_LIBRARY_PATH="${JOINED}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# 可选：把 ORT 日志级别调高，便于确认 CUDAExecutionProvider 是否真正生效
export ORT_LOG_SEVERITY_LEVEL="${ORT_LOG_SEVERITY_LEVEL:-2}"
