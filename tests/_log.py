"""测试日志统一助手：所有测试的每条 PASS/FAIL 与结构化事件同时落盘。

日志目录：环境变量 AA_TEST_LOG_DIR 或 <包根>/build/test_logs
每个脚本：<name>_<YYYYmmdd_HHMMSS>.log（文本）+ 同名 .jsonl（结构化）
"""
from __future__ import annotations
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestLog:
    def __init__(self, name, extra_dir=None):
        ts = time.strftime("%Y%m%d_%H%M%S")
        d = os.environ.get("AA_TEST_LOG_DIR") or extra_dir or os.path.join(ROOT, "build", "test_logs")
        os.makedirs(d, exist_ok=True)
        base = os.environ.get("AA_TEST_LOG_BASE") or os.path.join(d, f"{name}_{ts}")
        self.name = name
        self.path = base + ".log"
        self.jsonl_path = base + ".jsonl"
        self.fh = open(self.path, "w", encoding="utf-8")
        self.jfh = open(self.jsonl_path, "w", encoding="utf-8")
        self.pass_n = 0
        self.fail_n = 0
        self.start = time.time()
        self.line(f"=== {name} start {time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} ===")
        self.event("start", name=name, argv=sys.argv)

    def line(self, s=""):
        print(s, flush=True)
        self.fh.write(s + "\n")
        self.fh.flush()

    def event(self, kind, **kw):
        row = {"ts": time.time(), "kind": kind}
        row.update(kw)
        self.jfh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self.jfh.flush()

    def check(self, name, ok, detail=""):
        ok = bool(ok)
        if ok:
            self.pass_n += 1
        else:
            self.fail_n += 1
        self.line(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        self.event("check", name=name, ok=ok, detail=str(detail))
        return ok

    def finish(self):
        total = self.pass_n + self.fail_n
        ok = self.fail_n == 0
        self.line(f"\n{'ALL PASS' if ok else 'FAILED'}（{self.pass_n}/{total} PASS）")
        self.event("finish", pass_n=self.pass_n, fail_n=self.fail_n, total=total, ok=ok,
                   elapsed_s=round(time.time() - self.start, 3), log=self.path)
        self.fh.close()
        self.jfh.close()
        return 0 if ok else 1
