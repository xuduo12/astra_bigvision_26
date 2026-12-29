#!/usr/bin/env bash
# 一键停止跟随测试（桌面“停止跟随测试”图标调用）
export DISPLAY="${DISPLAY:-:1}"
# 同时关闭本脚本/桌面图标弹出的识别+弹道预览窗口（仅匹配专用 profile，不动用户浏览器）
pkill -f 'user-data-dir=/tmp/autoaim_view_' 2>/dev/null || true
if pkill -f 'python[0-9.]*.*-m autoaim\.live_' 2>/dev/null; then
  MSG="已停止跟随测试"
else
  MSG="没有正在运行的跟随测试"
fi
echo "$MSG"
if command -v notify-send >/dev/null 2>&1 && [ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]; then
  notify-send -t 2500 "跟随测试" "$MSG" 2>/dev/null || true
fi
