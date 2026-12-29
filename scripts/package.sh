#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
WITH_WEIGHTS=0
[ "${1:-}" = "--with-weights" ] && WITH_WEIGHTS=1
STAMP="$(date +%Y%m%d)"
STAGE="dist/stage"
rm -rf "$STAGE"; mkdir -p "$STAGE"
cp -R autoaim config scripts tests systemd README.md FIRMWARE_V1.3_COMPAT.md "$STAGE"/
# 标定单一真源随包一份（独立部署环境 D5 自检用；仓库环境以 deploy/hero_autoaim_real/config/ 为准）
cp ../hero_autoaim_real/config/calibration.yaml "$STAGE/config/calibration.yaml"
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} +
if [ "$WITH_WEIGHTS" = "1" ]; then
  WEIGHTS="../../models/rm4pt/rm4pt_best.onnx"
  [ -f "$WEIGHTS" ] || { echo "weights not found: $WEIGHTS"; exit 1; }
  mkdir -p "$STAGE/weights"
  cp "$WEIGHTS" "$STAGE/weights/rm4pt_best.onnx"
  python3 - <<'PY'
import hashlib, os, sys
p = "dist/stage/weights/rm4pt_best.onnx"
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
open("dist/stage/weights/MANIFEST.txt", "w", encoding="utf-8").write(
    "rm4pt_best.onnx\n"
    f"sha256: {h}\n"
    f"size: {os.path.getsize(p)} bytes\n"
    "usage: detector.model_path=weights/rm4pt_best.onnx\n"
    "note: 仅推理权重；TensorRT engine 未包含（需在目标 GPU 上导出）\n")
for cfg in ("dist/stage/config/competition.yaml", "dist/stage/config/competition_live.yaml",
            "dist/stage/config/competition_fieldtest.yaml"):
    s = open(cfg, encoding="utf-8").read()
    s = s.replace("../../models/rm4pt/rm4pt_best.onnx", "weights/rm4pt_best.onnx")
    open(cfg, "w", encoding="utf-8").write(s)
print("weights manifest:", h)
PY
  OUT="dist/autoaim_competition_weights-${STAMP}.tar.gz"
else
  OUT="dist/autoaim_competition-${STAMP}.tar.gz"
fi
tar -C "$STAGE" -czf "$OUT" .
rm -rf "$STAGE"
ls -lh "$OUT"
shasum -a 256 "$OUT"
