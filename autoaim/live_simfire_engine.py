"""Entry point identical to autoaim.live_simfire, except the ONNX detector is
replaced by EngineDetector (prebuilt FP16 TensorRT .engine).

All other code paths (config, args, tracking, serial, preview, trace) are the
original autoaim.live_simfire implementation, imported and run unmodified.
Raw-frame capture (AA_CAPTURE_DIR) runs in the same process and stops with it.
"""
from __future__ import annotations

import sys
import traceback

from . import live_simfire as _ls
from .engine_detector import EngineDetector
from .capture_recorder import run_with_capture

_ls.OnnxDetector = EngineDetector


def main(argv=None):
    return run_with_capture(_ls.main, argv)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
