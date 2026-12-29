#!/usr/bin/env python3
"""运行全部测试并汇总日志。

每个测试脚本自己通过 tests/_log.py 写 <name>_<ts>.log/.jsonl；
本 runner 额外写 run_all_<ts>.log 与 summary_<ts>.json（含每个测试的返回码/耗时/日志路径）。
用法：python3 tests/run_all.py [--fast]（--fast 跳过 HIL 20 次注入）
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TESTS = [
    ("test_all", "test_all.py"),
    ("test_improvements", "test_improvements.py"),
    ("test_ballistics_realistic", "test_ballistics_realistic.py"),
    ("test_parity", "test_parity.py"),
    ("test_metrics", "test_metrics.py"),
    ("test_record", "test_record.py"),
    ("test_detection_model", "test_detection_model.py"),
    ("test_league_sim", "test_league_sim.py"),
    ("test_aim_fixes", "test_aim_fixes.py"),
    ("test_simfire", "test_simfire.py"),
    ("test_antigyro_overlay_sim", "test_antigyro_overlay_sim.py"),
    ("test_hil", "test_hil.py"),
]


def main():
    fast = "--fast" in sys.argv
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_dir = os.environ.get("AA_TEST_LOG_DIR") or os.path.join(ROOT, "build", "test_logs")
    os.makedirs(log_dir, exist_ok=True)
    run_log = os.path.join(log_dir, f"run_all_{ts}.log")
    summary_path = os.path.join(log_dir, f"summary_{ts}.json")
    env = dict(os.environ)
    env["AA_TEST_LOG_DIR"] = log_dir
    results = []
    with open(run_log, "w", encoding="utf-8") as lf:
        def w(s):
            print(s, flush=True)
            lf.write(s + "\n")
            lf.flush()
        w(f"=== run_all start {time.strftime('%Y-%m-%d %H:%M:%S')} fast={fast} ===")
        for name, script in TESTS:
            if fast and name == "test_hil":
                w(f"[SKIP] {name} (--fast)")
                results.append({"name": name, "rc": None, "skipped": True})
                continue
            t0 = time.time()
            before = set(os.listdir(log_dir))
            p = subprocess.run([sys.executable, os.path.join(HERE, script)],
                               cwd=ROOT, env=env, capture_output=True, text=True)
            dt = time.time() - t0
            new_files = sorted(f for f in os.listdir(log_dir) if f not in before)
            w(f"\n----- {name} rc={p.returncode} {dt:.2f}s -----")
            for line in p.stdout.splitlines():
                w(line)
            if p.stderr.strip():
                w("[stderr] " + p.stderr.strip()[:2000])
            results.append({"name": name, "rc": p.returncode, "elapsed_s": round(dt, 3),
                            "log_files": new_files})
        ok = all(r.get("skipped") or r.get("rc") == 0 for r in results)
        w(f"\n=== run_all {'ALL PASS' if ok else 'FAILED'} ===")
        summary = {"ts": ts, "fast": fast, "ok": ok, "results": results, "run_log": run_log}
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        w(f"summary: {summary_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
