#!/usr/bin/env bash
# 一键导出当前实验配置 + 可部署包（含权重）到独立目录，供 NX / 新主机复现。
# 用法：scripts/export_experiment.sh [out_dir]
# 默认：exports/experiment_20261222_follow
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-exports/experiment_20261222_follow}"
mkdir -p "$OUT"

EXP=config/experiment_20261222_follow.yaml
[ -f "$EXP" ] || { echo "缺少 $EXP"; exit 1; }

cp "$EXP" "$OUT/experiment.yaml"
cp config/competition_live.yaml "$OUT/competition_live.yaml"
cp scripts/record_session.sh scripts/follow_test.sh scripts/follow_test_stop.sh \
   scripts/serial_center.py "$OUT/"
cp config/experiment_20261222_follow.yaml "$OUT/config_snapshot.yaml"

echo "[export] 构建带权重部署包..."
PYTHON="${PYTHON:-python3}" bash scripts/package.sh --with-weights
STAMP="$(date +%Y%m%d)"
PKG="dist/autoaim_competition_weights-${STAMP}.tar.gz"
cp "$PKG" "$OUT/"
(cd "$OUT" && shasum -a 256 "$(basename "$PKG")" > package.sha256)
(cd "$OUT" && shasum -a 256 experiment.yaml competition_live.yaml > config.sha256)

cat > "$OUT/README.md" <<'EOF'
# 实验配置导出包（2026-12-22 重装自瞄）

来源：Bruce 真机验证（15 ms 曝光 @70 fps 控制环 / CV 卡尔曼 q30 r0.30 角速度死区 8°/s / 60 Hz 下行 / GPU 检测器）。
本目录可整体拷到 NX 或任意新主机，配合同名部署包 `autoaim_competition_weights-*.tar.gz` 复现。

## 1. 在目标机展开部署包
```bash
tar -xzf autoaim_competition_weights-*.tar.gz -C ~/autoaim/
cd ~/autoaim/autoaim_competition
# 核对权重 sha256（见 weights/MANIFEST.txt）与包 sha256（见 package.sha256）
```

## 2. 选择推理设备
- Bruce（RTX 4060 + onnxruntime-gpu）：`config/competition_live.yaml` 中 `detector.device: cuda`，
  使用 `/opt/autoaim-gpu-venv/bin/python` 启动，命令加 `--onnx-threads 8`。
- NX（Jetson）：按已装 ORT/TensorRT 选择 `device: trt` 或 `cpu`；无 CUDA EP 时代码自动回退 CPU。
- 录视频 trace 的 meta 行会记录 `detector.providers` / `device`，可核对实际生效后端。

## 3. 正式录视频（exp profile = v3 降噪链路：15ms@70fps + KF q30/r0.30 + 60Hz 下行）
```bash
cd ~/autoaim/autoaim_competition
PYTHON=/usr/bin/python3 scripts/record_session.sh \
  20261222_small_3m_0_static_15ms_r01 exp 30
```
注意：15 ms 短曝光需补光（80 ms 无补光 mean≈184 → 15 ms mean≈25）；无法补光时退回 `--exposure 25000 --fps 50`。
脚本自动完成：建目录 → live_follow 录视频+trace → session_meta → analyze_session → verify_session（G5）。

## 4. 必须记录的现场元数据（meta.json 人工字段，缺一即 G5 FAIL）
`operator`、`safety_officer`、`target.color`、`lighting.extra_light/lux_estimate`、`notes`、
`firmware_hex`（无则 "unknown" 并注明待核）；`distance_m` 必须与 session_id 一致（±0.1 m）。

## 5. 验收门禁
- 静态 G1/G2：hit_pct_frame≥95，dyaw_rms≤0.2，dpitch_rms≤0.2，no_det_gap_max≤0.5 s；
- 动态 G3：hit_pct_frame≥80，dyaw_rms≤1.5，max(|dyaw|,|dpitch|)≤3.0；
- G5：视频可解、帧数与 trace 一致、时长误差≤5%、meta 完整（verify_session.py 全 PASS）。
- 安全红线：follow 模式绝不发 fire；默认 fire=False / armed=False / dry_run=True；MCU 300 ms 看门狗。

完整契约见 `docs/plan/SESSION_PIPELINE_CONTRACT.md`，参数依据见 `config/experiment_20261222_follow.yaml`。
EOF

echo "[export] 完成：$OUT"
ls -lh "$OUT"
