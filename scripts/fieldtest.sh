#!/usr/bin/env bash
# 实机测试包入口：等价于 python3 scripts/field_test.py "$@"（全部阶段写日志到 --out 目录）。
# 常用：
#   ./scripts/fieldtest.sh --out build/fieldtest/run1              # 离线全阶段（含全部测试+HIL）
#   ./scripts/fieldtest.sh --live --config config/competition_fieldtest.yaml --seconds 5
#   ./scripts/fieldtest.sh --live --fire --armed --yes             # 实弹（两人制/急停）
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && . .venv/bin/activate
exec python3 scripts/field_test.py "$@"
