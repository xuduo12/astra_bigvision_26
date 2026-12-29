#!/usr/bin/env bash
# 实机测试包终端客户端（方向键/数字选择 + 回车切换「运行测试」/「拉取窗口」）。
# 用法：./scripts/tui.sh [--config config/competition_fieldtest.yaml] [--out DIR] [--plain]
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && . .venv/bin/activate
exec python3 scripts/fieldtest_tui.py "$@"
