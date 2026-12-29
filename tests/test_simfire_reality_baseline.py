#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sim-only 三会话回放基线回归门禁（P2 验收锁定）。

运行（Bruce，仓库根）：
  /opt/autoaim-gpu-venv/bin/python tests/test_simfire_reality_baseline.py

只读 trace 与 sim-only 配置；不导入/不修改任何 live 模块，不启进程。
三会话 trace 任一缺失时打印 SKIP 并返回 0（数据不在≠回归）。
基线值来自 P2-h 定版（35fps 标注量化地板下的可达最优，见 sim_work/r13）。
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import simfire_reality_check as rc  # noqa: E402

GT = os.path.join(ROOT, "config", "sim_reality_sessions.json")

# 定版基线（P2-h）：命中集合与一致数必须逐位不变，否则回归。
EXPECT = {
    "003643": {
        "status": "replayed",
        "n_paired": 20,
        "n_agree": 17,
        "sim_hit_set": [2, 3, 5, 6, 7, 8, 9, 10, 14, 17],
    },
    "021209": {
        "status": "replayed",
        "sim_hit_count": 4,
        "sim_hit_split": {"static": 4, "spin": 0},
        "hit_split_match": True,
    },
    "035640": {
        "status": "replayed",
        "n_paired": 11,
        "n_agree": 10,
        "sim_hit_set": [1],
    },
}


def main():
    gt = rc.load_gt(GT)
    sess = gt.get("sessions", {})
    missing = [n for n in EXPECT if not os.path.exists(sess.get(n, {}).get("trace", ""))]
    if missing:
        print("[SKIP] trace missing for %s (no regression verdict)" % ",".join(missing))
        return 0
    rep = rc.run_all(GT, list(EXPECT.keys()))
    ok = True
    for name, exp in EXPECT.items():
        rec = rep["sessions"].get(name, {})
        cmp_ = rec.get("compare", {})
        bad = []
        for key, want in exp.items():
            got = rec.get(key) if key == "status" else cmp_.get(key)
            if got != want:
                bad.append("%s got=%r want=%r" % (key, got, want))
        if bad:
            ok = False
            print("[FAIL] %s: %s" % (name, "; ".join(bad)))
        else:
            print("[PASS] %s baseline locked: %s" % (
                name, {k: (rec.get(k) if k == "status" else cmp_.get(k)) for k in exp}))
    print("ALL PASS（%d/%d PASS）" % (len(EXPECT) if ok else 0, len(EXPECT)))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
