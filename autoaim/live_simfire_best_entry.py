"""Entry point: best-dated model_spin build (live_simfire_best.py, md5 93355f25)
plus automatic raw-frame capture. Keeps all other paths unchanged.
"""
from __future__ import annotations

import sys
import traceback

from . import live_simfire_best as _ls
from .capture_recorder import run_with_capture


def main(argv=None):
    return run_with_capture(_ls.main, argv)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        tb = traceback.format_exc()
        traceback.print_exc()
        try:
            _args = sys.argv[1:]
            if "--log" in _args:
                with open(_args[_args.index("--log") + 1], "a", encoding="utf-8") as _fh:
                    _fh.write("\n=== UNCAUGHT EXCEPTION ===\n" + tb + "\n")
        except Exception:
            pass
        raise SystemExit(1)
