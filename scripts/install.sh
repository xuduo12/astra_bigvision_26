#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install numpy opencv-python onnxruntime pyserial pyyaml
echo "optional: Daheng gxipy (Galaxy SDK python binding) for camera.driver=daheng"
echo "weights: put rm4pt_best.onnx at ../../models/rm4pt/ and set detector.model_path"
