#!/usr/bin/env bash
# 一键停止 Engine 跟随（桌面“engine停止”图标调用）
export DISPLAY="${DISPLAY:-:1}"
# 关闭识别/弹道预览窗口（仅匹配专用 profile，不动用户浏览器）与日志查看窗口
pkill -f 'user-data-dir=/tmp/autoaim_view_' 2>/dev/null || true
pkill -f 'tail -f /tmp/bruce_follow_engine_latest.log' 2>/dev/null || true
if pkill -f 'python[0-9.]*.*-m autoaim\.live_' 2>/dev/null; then
  MSG="已停止 Engine 跟随"
else
  MSG="没有正在运行的跟随测试"
fi
rm -f /tmp/bruce_follow_engine.pid
echo "$MSG"
if command -v notify-send >/dev/null 2>&1 && [ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]; then
  notify-send -t 2500 "Engine 跟随" "$MSG" 2>/dev/null || true
fi
