#!/usr/bin/env bash
# 跑全部测试（test_all / test_improvements / test_ballistics_realistic / test_parity / test_hil），
# 每个测试的日志落 build/test_logs/（可用 AA_TEST_LOG_DIR 重定向）。
# 用法：./scripts/selftest.sh [--fast]   （--fast 跳过 HIL 20 次注入）
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && . .venv/bin/activate
exec python3 tests/run_all.py "$@"
