#!/usr/bin/env bash
# 桌面“engine启动”图标调用的终端包装：启动 .engine 跟随并实时显示日志
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$REPO/scripts/start_engine_follow.sh"
rc=$?
if [ $rc -ne 0 ]; then
  echo
  echo "启动失败 rc=$rc"
  read -r -t 30 -p "按回车关闭窗口（30秒后自动关闭）…" _ || true
  exit $rc
fi
echo
echo "---- 实时日志（关闭本窗口不影响后台运行，停止请点桌面 engine停止）----"
exec tail -f /tmp/bruce_follow_engine_latest.log
