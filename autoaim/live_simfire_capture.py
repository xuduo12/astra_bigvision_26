"""Same entry as autoaim.live_simfire, with automatic raw-frame capture.

Capture is controlled by AA_CAPTURE_DIR / AA_CAPTURE_SESSION and is disabled
when AA_CAPTURE_DIR is empty; live_simfire itself is imported unmodified.
"""
from __future__ import annotations

import sys
import traceback

from . import live_simfire as _ls
from .capture_recorder import run_with_capture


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
