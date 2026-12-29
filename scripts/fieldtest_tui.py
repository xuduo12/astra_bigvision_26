#!/usr/bin/env python3
"""实机测试包终端客户端（TUI）——方向键/数字选择 + 回车切换「运行测试」与「拉取窗口」。

为什么选终端 TUI 而不是 GUI 客户端：
  - 目标机是 NUC/工控机，常通过 SSH/串口/无桌面环境操作；TUI 不依赖显示器、Qt/WebView、浏览器；
  - 只用 Python 标准库（termios/select/subprocess），无第三方依赖，和比赛包安装脚本一致；
  - 可在 SSH 断线/窗口大小变化/无 TTY 环境下降级（非 TTY 自动走编号菜单），稳定性优于自绘 GUI。

功能：
  1) 运行测试：全部测试（run_all）/ 单个测试 / 实机测试包（离线、--fast、--live、实弹确认）/ 自定义命令；
     实时显示子进程输出，q/Ctrl-C 可中止；
  2) 拉取窗口：查看最新 fieldtest 报告/日志/事件/弹道台账/云台指标/测试汇总/任意测试日志，
     可滚动阅读、切换日志文件、把当前产物打包成 tar.gz；
  3) 设置：配置文件、输出目录、live/dry 秒数、ONNX 基准帧数。

操作：←/→ 或 Tab 切换顶部标签；↑/↓ 或 j/k 选择；Enter 执行/打开；Esc 返回；
      PgUp/PgDn 翻页；r 刷新；? 帮助；q 退出（运行中 q/Ctrl-C 中止子进程）。
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tarfile
import termios
import time
import tty
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
if PKG not in sys.path:
    sys.path.insert(0, PKG)

# ---------------- ANSI / 宽度工具 ----------------
RST = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
FG = {
    "cyan": "\x1b[38;5;81m", "green": "\x1b[38;5;78m", "yellow": "\x1b[38;5;221m",
    "red": "\x1b[38;5;203m", "gray": "\x1b[38;5;245m", "white": "\x1b[38;5;255m",
    "blue": "\x1b[38;5;111m", "magenta": "\x1b[38;5;213m",
}
BG_SEL = "\x1b[48;5;24m"
BG_TAB = "\x1b[48;5;237m"
BG_HEAD = "\x1b[48;5;236m"


def dw(s):
    """显示宽度（东亚宽字符算 2）。"""
    n = 0
    for ch in s:
        n += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return n


def fit(s, width):
    """截断/补齐到指定显示宽度（带 ANSI 转义的字符串请勿直接传入）。"""
    if width <= 0:
        return ""
    out, w = [], 0
    for ch in s:
        cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if w + cw > width:
            if width - w >= 1 and out:
                out[-1] = "…"
            break
        out.append(ch)
        w += cw
    s2 = "".join(out)
    return s2 + " " * max(0, width - dw(s2))


def wrap(text, width):
    """按显示宽度折行（保留原有换行）。"""
    if width <= 2:
        return [text]
    lines = []
    for raw in text.replace("\t", "    ").splitlines() or [""]:
        cur, w = "", 0
        for ch in raw:
            cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
            if w + cw > width:
                lines.append(cur)
                cur, w = ch, cw
            else:
                cur += ch
                w += cw
        lines.append(cur)
    return lines


# ---------------- 终端控制 ----------------
class Term:
    def __init__(self):
        self.is_tty = sys.stdin.isatty() and sys.stdout.isatty()
        self.fd = sys.stdin.fileno() if self.is_tty else None
        self.old = None
        self.active = False

    def enter(self):
        if not self.is_tty:
            return
        self.old = termios.tcgetattr(self.fd)
        tty.setraw(self.fd)
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
        sys.stdout.flush()
        self.active = True

    def leave(self):
        if self.is_tty and self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
        self.active = False

    def suspend(self):
        if self.is_tty and self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            sys.stdout.write("\x1b[?25h")
            sys.stdout.flush()

    def resume(self):
        if self.is_tty:
            tty.setraw(self.fd)
            sys.stdout.write("\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()

    def size(self):
        try:
            sz = shutil.get_terminal_size((110, 32))
            return max(60, sz.columns), max(16, sz.lines)
        except Exception:
            return 110, 32

    def key(self, timeout=None):
        if not self.is_tty:
            return None
        try:
            r, _, _ = select.select([self.fd], [], [], timeout)
        except Exception:
            return None
        if not r:
            return None
        try:
            ch = os.read(self.fd, 1)
        except Exception:
            return "EOF"
        if not ch:
            return "EOF"
        if ch == b"\x1b":
            seq = b""
            while True:
                r2, _, _ = select.select([self.fd], [], [], 0.012)
                if not r2:
                    break
                seq += os.read(self.fd, 1)
                if len(seq) >= 8:
                    break
            if seq.startswith(b"["):
                code = seq[1:].decode("ascii", "ignore")
                m = {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT",
                     "H": "HOME", "F": "END", "5~": "PGUP", "6~": "PGDN",
                     "Z": "TAB"}
                return m.get(code, "ESC_SEQ")
            if seq.startswith(b"O"):
                code = seq[1:].decode("ascii", "ignore")
                return {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT"}.get(code, "ESC_SEQ")
            return "ESC"
        if ch in (b"\r", b"\n"):
            return "ENTER"
        if ch == b"\x03":
            return "CTRL_C"
        if ch == b"\x04":
            return "EOF"
        if ch == b"\t":
            return "TAB"
        if ch in (b"\x7f", b"\x08"):
            return "BACKSPACE"
        if 32 <= ch[0] < 127:
            return ch.decode("ascii")
        return "?"


# ---------------- 产物发现与格式化 ----------------
def latest_dir(pattern, marker):
    best, best_t = None, -1
    for d in glob.glob(os.path.join(PKG, pattern)):
        if os.path.exists(os.path.join(d, marker)):
            t = os.path.getmtime(os.path.join(d, marker))
            if t > best_t:
                best, best_t = d, t
    return best


def latest_file(pattern):
    fs = sorted(glob.glob(os.path.join(PKG, pattern)), key=os.path.getmtime, reverse=True)
    return fs[0] if fs else None


def tail_text(path, n=200):
    if not path or not os.path.exists(path):
        return "(文件不存在: %s)" % path
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        return "\n".join(lines[-n:])
    except Exception as e:
        return "读取失败: %s" % e


def pretty_json(path, max_chars=12000):
    if not path or not os.path.exists(path):
        return "(文件不存在: %s)" % path
    try:
        d = json.load(open(path, encoding="utf-8"))
        s = json.dumps(d, ensure_ascii=False, indent=2)
    except Exception as e:
        return "JSON 解析失败: %s" % e
    return s[:max_chars] + ("\n…（已截断）" if len(s) > max_chars else "")


def format_fieldtest_report(d):
    """把 report.json 转成易读文本。"""
    if not d:
        return "(尚未生成 fieldtest 报告；先运行「实机测试包：离线全阶段」)"
    rp = os.path.join(d, "report.json")
    if not os.path.exists(rp):
        return "缺少 report.json: %s" % rp
    r = json.load(open(rp, encoding="utf-8"))
    out = []
    out.append("目录: %s" % d)
    out.append("结论: %s（%s/%s 检查通过）  模式: %s" % (
        "PASS" if r.get("ok") else "FAIL", r.get("checks_passed"), r.get("checks_total"),
        json.dumps(r.get("mode", {}), ensure_ascii=False)))
    out.append("时间: %s" % r.get("ts"))
    out.append("")
    out.append("阶段:")
    for k, v in (r.get("stages") or {}).items():
        out.append("  [%s] %s" % ("PASS" if v else "FAIL", k))
    out.append("")
    out.append("检查项:")
    for c in r.get("checks", []):
        out.append("  [%s] [%s] %s%s" % (
            "PASS" if c.get("ok") else "FAIL", c.get("stage"), c.get("name"),
            (" — " + str(c.get("detail"))) if c.get("detail") else ""))
    out.append("")
    out.append("产物: " + ", ".join(r.get("artifacts", [])))
    return "\n".join(out)


def format_ballistics(d):
    if not d:
        return "(尚未生成弹道台账；先运行实机测试包离线阶段)"
    out = []
    sp = os.path.join(d, "ballistics_summary.json")
    if os.path.exists(sp):
        s = json.load(open(sp, encoding="utf-8"))
        out.append("弹道仿真统计（%s）" % os.path.basename(sp))
        for dist, v in s.items():
            mr = v.get("miss_radius_mm", {})
            out.append("  %-4s n=%-3s mean=%-6s σ=%-6s p95=%-6s CEP50=%-6s max=%-6s mm | v0σ=%s delayσ=%s" % (
                dist, v.get("n"), mr.get("mean"), mr.get("std"), mr.get("p95"),
                mr.get("cep50"), mr.get("max"), v.get("v0_mps", {}).get("std"),
                v.get("launch_delay_s", {}).get("std")))
    led = os.path.join(d, "ballistics_ledger.jsonl")
    if os.path.exists(led):
        lines = [l for l in open(led, encoding="utf-8") if l.strip()]
        out.append("")
        out.append("逐发台账: %s（%d 条）" % (led, len(lines)))
        for l in lines[:2]:
            r = json.loads(l)
            out.append("  #%s d=%sm cmd=%s actual=%s impact=%s" % (
                r.get("shot_id"), r.get("distance_m"),
                json.dumps(r.get("command", {}), ensure_ascii=False)[:120],
                json.dumps(r.get("actual", {}), ensure_ascii=False)[:120],
                json.dumps(r.get("impact", {}), ensure_ascii=False)[:140]))
        if len(lines) > 2:
            out.append("  … 共 %d 条，完整内容见 ledger" % len(lines))
    return "\n".join(out)


def format_gimbal(d):
    if not d:
        return "(尚未生成云台跟随指标)"
    out = ["云台跟随仿真指标（%s）" % d, ""]
    found = False
    for name in ("step", "track", "sine"):
        p = os.path.join(d, "gimbal_follow_%s_metrics.json" % name)
        if not os.path.exists(p):
            continue
        found = True
        m = json.load(open(p, encoding="utf-8"))
        out.append("  %-5s p95=%-7s° max=%-7s° settle=%-6ss overshoot=%-5s%% steady=%-7s° passed=%s" % (
            name, m.get("err_p95_deg"), m.get("err_max_deg"), m.get("settle_time_s"),
            m.get("overshoot_pct"), m.get("steady_err_deg"), m.get("passed")))
        out.append("        trace: %s" % m.get("trace_file"))
    if not found:
        return "(未找到 gimbal_follow_*_metrics.json)"
    return "\n".join(out)


def format_selftest(d):
    sd = os.path.join(d, "selftest_logs") if d else os.path.join(PKG, "build", "test_logs")
    if not os.path.isdir(sd):
        sd = os.path.join(PKG, "build", "test_logs")
    sm = sorted(glob.glob(os.path.join(sd, "summary_*.json")), key=os.path.getmtime, reverse=True)
    out = ["测试日志目录: %s" % sd, ""]
    if sm:
        s = json.load(open(sm[0], encoding="utf-8"))
        out.append("最新汇总: %s" % os.path.basename(sm[0]))
        out.append("  fast=%s  ok=%s" % (s.get("fast"), s.get("ok")))
        for r in s.get("results", []):
            out.append("  %-26s rc=%-4s %ss %s" % (
                r.get("name"), "SKIP" if r.get("skipped") else r.get("rc"),
                r.get("elapsed_s", "-"), ",".join(r.get("log_files", []))))
    else:
        out.append("(还没有 summary_*.json)")
    logs = sorted(glob.glob(os.path.join(sd, "*.log")), key=os.path.getmtime, reverse=True)
    out.append("")
    out.append("最近日志文件（%d 个 .log）：" % len(logs))
    for p in logs[:12]:
        out.append("  %s  %.1f KB  %s" % (
            time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(p))),
            os.path.getsize(p) / 1024.0, os.path.basename(p)))
    return "\n".join(out)


def format_events(d, n=40):
    if not d:
        return "(尚未生成 events.jsonl)"
    p = os.path.join(d, "events.jsonl")
    if not os.path.exists(p):
        return "(缺少 events.jsonl: %s)" % p
    rows = []
    for line in open(p, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    out = ["events.jsonl: %s（共 %d 条，显示最近 %d 条）" % (p, len(rows), min(n, len(rows))), ""]
    for r in rows[-n:]:
        ev = r.get("event", "?")
        extra = {k: v for k, v in r.items() if k not in ("ts", "t", "event")}
        s = json.dumps(extra, ensure_ascii=False)
        if len(s) > 160:
            s = s[:160] + "…"
        out.append("  t=%-7s %-16s %s" % (r.get("t", ""), ev, s))
    return "\n".join(out)


def bundle_logs(d):
    """把最新 fieldtest 目录 + build/test_logs 打包，便于拉取/分享。"""
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(PKG, "build", "logs_bundle_%s.tar.gz" % ts)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    added = []
    with tarfile.open(out, "w:gz") as tf:
        for label, path in (("fieldtest", d), ("test_logs", os.path.join(PKG, "build", "test_logs"))):
            if path and os.path.isdir(path):
                tf.add(path, arcname=os.path.join(label, os.path.basename(path)))
                added.append(path)
    return out, added


# ---------------- 应用 ----------------
class App:
    TABS = ["运行测试", "拉取窗口", "设置"]

    def __init__(self, term, args):
        self.t = term
        self.args = args
        self.tab = 0
        self.sel = [0, 0, 0]
        self.focus = "list"          # list | content
        self.content = []            # 当前查看的文本行
        self.content_title = ""
        self.scroll = 0
        self.status = ""
        self.status_kind = "info"
        self.proc = None
        self.run_lines = []
        self.run_title = ""
        self.run_t0 = 0.0
        self.last_rc = None
        self.refresh_artifacts()
        self.settings = {
            "config": args.config or os.path.join(PKG, "config", "competition_fieldtest.yaml"),
            "out": args.out or "",
            "live_seconds": 5.0,
            "dry_seconds": 2.0,
            "onnx_n": 20,
            "fast_default": False,
        }
        if not os.path.isabs(self.settings["config"]):
            self.settings["config"] = os.path.normpath(os.path.join(PKG, self.settings["config"]))

    # ---- 产物发现 ----
    def refresh_artifacts(self):
        extra = []
        out = self.settings.get("out") if hasattr(self, "settings") else ""
        if out:
            p = out if os.path.isabs(out) else os.path.join(PKG, out)
            if os.path.isdir(p):
                extra.append(p)
        cands = [d for d in glob.glob(os.path.join(PKG, "build", "fieldtest", "*"))
                 if os.path.isdir(d)] + extra

        def latest(marker):
            best, best_t = None, -1
            for d in cands:
                m = os.path.join(d, marker)
                if os.path.exists(m) and os.path.getmtime(m) > best_t:
                    best, best_t = d, os.path.getmtime(m)
            return best

        self.ft_dir = latest("report.json")
        self.ft_dir_log = latest("fieldtest.log")
        self.log_dir = os.path.join(PKG, "build", "test_logs")
        self.test_logs = sorted(glob.glob(os.path.join(self.log_dir, "*.log")),
                                key=os.path.getmtime, reverse=True)
        self.log_idx = 0

    def py(self):
        return sys.executable

    def cfg_label(self):
        return os.path.basename(self.settings["config"])

    # ---- 菜单定义 ----
    def items(self, tab=None):
        tab = self.tab if tab is None else tab
        if tab == 0:
            return [
                {"id": "run_all", "label": "全部测试（5 个脚本，含 HIL）", "kind": "run",
                 "desc": "运行 tests/run_all.py：test_all / test_improvements / test_ballistics_realistic / test_parity / test_hil。\n"
                         "每条检查写 build/test_logs/<name>_<ts>.log/.jsonl 与 summary_<ts>.json。约 60 s。",
                 "cmd": lambda: [self.py(), os.path.join(PKG, "tests", "run_all.py")]},
                {"id": "run_all_fast", "label": "全部测试 --fast（跳过 HIL）", "kind": "run",
                 "desc": "同全部测试但跳过 test_hil（10 类故障注入 ×20 次，约 48 s）。约 10 s。",
                 "cmd": lambda: [self.py(), os.path.join(PKG, "tests", "run_all.py"), "--fast"]},
                {"id": "t_all", "label": "单项：test_all（协议/PnP/弹道/门控/全链路）", "kind": "run",
                 "desc": "部署包基础自检 35 项。",
                 "cmd": lambda: [self.py(), os.path.join(PKG, "tests", "test_all.py")]},
                {"id": "t_imp", "label": "单项：test_improvements（改进点/云台跟随）", "kind": "run",
                 "desc": "改进点与创新点回归 77 项（含 A1/A3/A5/B1/B2/D1/D5/C1/C2/D2、云台跟随）。",
                 "cmd": lambda: [self.py(), os.path.join(PKG, "tests", "test_improvements.py")]},
                {"id": "t_bal", "label": "单项：test_ballistics_realistic（弹道仿真）", "kind": "run",
                 "desc": "逼真弹道仿真 18 项（RK4 3D、风、散布、台账）。",
                 "cmd": lambda: [self.py(), os.path.join(PKG, "tests", "test_ballistics_realistic.py")]},
                {"id": "t_par", "label": "单项：test_parity（两链门控对拍）", "kind": "run",
                 "desc": "Python FireGate 与 C++ fire_gate.hpp 场景表对齐 16 项。",
                 "cmd": lambda: [self.py(), os.path.join(PKG, "tests", "test_parity.py")]},
                {"id": "t_hil", "label": "单项：test_hil（HIL 故障注入）", "kind": "run",
                 "desc": "pty 虚拟 MCU 10 类故障 ×20 次 + 竞赛模式 fire 位审计，12 项，约 48 s。",
                 "cmd": lambda: [self.py(), os.path.join(PKG, "tests", "test_hil.py")]},
                {"id": "ft_off", "label": "实机测试包：离线全阶段（含全部测试）", "kind": "run",
                 "desc": "scripts/field_test.py --config <cfg>：预检→自检→云台跟随→弹道台账→dry 全链路→ONNX 延迟。约 70 s。",
                 "cmd": lambda: self.cmd_fieldtest(fast=False, live=False)},
                {"id": "ft_fast", "label": "实机测试包：离线 --fast（跳过 HIL）", "kind": "run",
                 "desc": "同上但跳过 HIL，约 15 s；日常回归用。",
                 "cmd": lambda: self.cmd_fieldtest(fast=True, live=False)},
                {"id": "ft_live", "label": "实机测试包：--live（真实相机+串口，fire 关）", "kind": "run",
                 "desc": "需要大恒相机 gxipy 与真实串口设备；fire 关闭，只跑感知/串口/日志。",
                 "cmd": lambda: self.cmd_fieldtest(fast=True, live=True)},
                {"id": "ft_fire", "label": "实机测试包：--live --fire（实弹，需确认）", "kind": "run",
                 "desc": "实弹测试：需两人制 + 急停就位，运行前会二次确认。",
                 "cmd": lambda: self.cmd_fieldtest(fast=True, live=True, fire=True)},
                {"id": "custom", "label": "自定义命令（交互输入）", "kind": "custom",
                 "desc": "在当前包目录下执行任意 shell 命令（例如单跑某个脚本 / 加参数）。"},
            ]
        if tab == 1:
            return [
                {"id": "v_report", "label": "最新测试报告（report.md / report.json）", "kind": "view",
                 "desc": "拉取最新 fieldtest 报告并结构化展示；无报告时提示先运行离线阶段。",
                 "load": self.load_report},
                {"id": "v_ftlog", "label": "最新总日志（fieldtest.log 尾部）", "kind": "view",
                 "desc": "最近一次实机测试包的文本总日志（尾部 400 行）。",
                 "load": self.load_ftlog},
                {"id": "v_events", "label": "最新事件流（events.jsonl）", "kind": "view",
                 "desc": "结构化事件：阶段开始/结束、检查项、指标、健康快照（最近 40 条）。",
                 "load": self.load_events},
                {"id": "v_ball", "label": "弹道仿真统计 + 逐发台账", "kind": "view",
                 "desc": "ballistics_summary.json 的 3/5/7 m 统计 + ballistics_ledger.jsonl 条数与样例。",
                 "load": self.load_ball},
                {"id": "v_gimbal", "label": "云台跟随仿真指标（step/track/sine）", "kind": "view",
                 "desc": "gimbal_follow_*_metrics.json 三场景指标与 trace 路径。",
                 "load": self.load_gimbal},
                {"id": "v_selftest", "label": "最新测试汇总（summary + 日志列表）", "kind": "view",
                 "desc": "build/test_logs 或最新 fieldtest/selftest_logs 下的 summary_*.json 与最近日志。",
                 "load": self.load_selftest},
                {"id": "v_logs", "label": "浏览测试日志（[ / ] 切换文件）", "kind": "view",
                 "desc": "查看最近测试日志的尾部；在内容窗口按 [ / ] 切换到上/下一个日志文件。",
                 "load": self.load_logfile},
                {"id": "v_bundle", "label": "拉取打包：当前日志 → tar.gz", "kind": "action",
                 "desc": "把最新 fieldtest 目录 + build/test_logs 打包到 build/logs_bundle_<ts>.tar.gz，便于发给队友/留档。",
                 "action": self.action_bundle},
                {"id": "v_paths", "label": "显示产物路径与文件清单", "kind": "view",
                 "desc": "列出最新 fieldtest 目录下所有文件及大小，方便 scp/归档。",
                 "load": self.load_paths},
            ]
        return [
            {"id": "s_cfg", "label": "配置文件（循环切换 config/*.yaml）", "kind": "setting",
             "desc": "当前：%s\n可用：%s" % (self.cfg_label(), ", ".join(sorted(os.path.basename(p) for p in glob.glob(os.path.join(PKG, "config", "*.yaml"))))),
             "action": self.set_cycle_config},
            {"id": "s_out", "label": "输出目录（fieldtest --out）", "kind": "setting",
             "desc": "当前：%s\n留空则自动用 build/fieldtest/<时间戳>。" % (self.settings["out"] or "(自动 build/fieldtest/<ts>)"),
             "action": self.set_out},
            {"id": "s_live", "label": "live 阶段秒数", "kind": "setting",
             "desc": "当前：%s s（--live 时相机/串口运行时长）" % self.settings["live_seconds"],
             "action": self.set_live_seconds},
            {"id": "s_dry", "label": "dry 阶段秒数", "kind": "setting",
             "desc": "当前：%s s（离线 dry 全链路时长）" % self.settings["dry_seconds"],
             "action": self.set_dry_seconds},
            {"id": "s_onnx", "label": "ONNX 延迟基准帧数", "kind": "setting",
             "desc": "当前：%s 帧（onnx_bench 阶段）" % self.settings["onnx_n"],
             "action": self.set_onnx_n},
        ]

    # ---- 命令构建 ----
    def cmd_fieldtest(self, fast=False, live=False, fire=False):
        ts = time.strftime("%Y%m%d_%H%M%S")
        out = self.settings["out"] or os.path.join(PKG, "build", "fieldtest", ts)
        if not os.path.isabs(out):
            out = os.path.join(PKG, out)
        cmd = [self.py(), os.path.join(PKG, "scripts", "field_test.py"),
               "--config", self.settings["config"], "--out", out,
               "--dry-seconds", str(self.settings["dry_seconds"]),
               "--onnx-n", str(self.settings["onnx_n"])]
        if fast:
            cmd.append("--fast")
        if live:
            cmd += ["--live", "--seconds", str(self.settings["live_seconds"])]
        if fire:
            cmd += ["--fire", "--armed", "--yes"]
        self.last_out = out
        return cmd

    # ---- 拉取窗口加载器 ----
    def load_report(self):
        self.refresh_artifacts()
        return format_fieldtest_report(self.ft_dir)

    def load_ftlog(self):
        self.refresh_artifacts()
        d = self.ft_dir_log or self.ft_dir
        if not d:
            return "(尚未生成 fieldtest.log；先运行实机测试包)"
        return tail_text(os.path.join(d, "fieldtest.log"), 400)

    def load_events(self):
        self.refresh_artifacts()
        return format_events(self.ft_dir_log or self.ft_dir, 40)

    def load_ball(self):
        self.refresh_artifacts()
        return format_ballistics(self.ft_dir or self.ft_dir_log)

    def load_gimbal(self):
        self.refresh_artifacts()
        return format_gimbal(self.ft_dir or self.ft_dir_log)

    def load_selftest(self):
        self.refresh_artifacts()
        return format_selftest(self.ft_dir or self.ft_dir_log)

    def load_logfile(self):
        self.refresh_artifacts()
        if not self.test_logs:
            return "(还没有测试日志；先运行测试)"
        p = self.test_logs[self.log_idx % len(self.test_logs)]
        return "日志文件 [%d/%d]: %s\n%s" % (
            self.log_idx % len(self.test_logs) + 1, len(self.test_logs), p,
            tail_text(p, 300))

    def load_paths(self):
        self.refresh_artifacts()
        d = self.ft_dir or self.ft_dir_log
        out = ["包目录: %s" % PKG, "配置: %s" % self.settings["config"],
               "测试日志目录: %s" % self.log_dir, ""]
        if not d:
            out.append("(尚未生成 fieldtest 产物)")
            return "\n".join(out)
        out.append("最新 fieldtest 目录: %s" % d)
        for root, dirs, files in os.walk(d):
            rel = os.path.relpath(root, d)
            for fn in sorted(files):
                p = os.path.join(root, fn)
                out.append("  %-46s %8.1f KB" % (os.path.join(rel, fn) if rel != "." else fn,
                                                 os.path.getsize(p) / 1024.0))
        return "\n".join(out)

    # ---- 设置动作 ----
    def _prompt(self, label, default=""):
        self.t.suspend()
        try:
            sys.stdout.write("\n%s [%s]: " % (label, default))
            sys.stdout.flush()
            s = input()
        except Exception:
            s = ""
        finally:
            self.t.resume()
        return s.strip() or default

    def set_cycle_config(self):
        cfgs = sorted(glob.glob(os.path.join(PKG, "config", "*.yaml")))
        if not cfgs:
            self.flash("config/*.yaml 不存在", "red")
            return
        cur = os.path.abspath(self.settings["config"])
        idx = cfgs.index(cur) if cur in cfgs else -1
        self.settings["config"] = cfgs[(idx + 1) % len(cfgs)]
        self.flash("配置 → %s" % os.path.basename(self.settings["config"]), "green")

    def set_out(self):
        v = self._prompt("输出目录（相对包目录或绝对路径，留空=自动）", self.settings["out"] or "")
        self.settings["out"] = "" if v.strip() in ("", "auto") else v.strip()
        self.flash("输出目录 → %s" % (self.settings["out"] or "自动"), "green")

    def set_live_seconds(self):
        v = self._prompt("live 阶段秒数", str(self.settings["live_seconds"]))
        try:
            self.settings["live_seconds"] = max(1.0, float(v))
            self.flash("live 秒数 → %s" % self.settings["live_seconds"], "green")
        except Exception:
            self.flash("无效数字", "red")

    def set_dry_seconds(self):
        v = self._prompt("dry 阶段秒数", str(self.settings["dry_seconds"]))
        try:
            self.settings["dry_seconds"] = max(0.5, float(v))
            self.flash("dry 秒数 → %s" % self.settings["dry_seconds"], "green")
        except Exception:
            self.flash("无效数字", "red")

    def set_onnx_n(self):
        v = self._prompt("ONNX 基准帧数", str(self.settings["onnx_n"]))
        try:
            self.settings["onnx_n"] = max(1, int(float(v)))
            self.flash("ONNX 帧数 → %s" % self.settings["onnx_n"], "green")
        except Exception:
            self.flash("无效数字", "red")

    def action_bundle(self):
        self.refresh_artifacts()
        d = self.ft_dir or self.ft_dir_log
        out, added = bundle_logs(d)
        self.content_title = "日志打包"
        self.content = [
            "已生成: %s" % out,
            "大小: %.1f KB" % (os.path.getsize(out) / 1024.0),
            "包含目录:",
        ] + ["  " + a for a in added]
        self.focus = "content"
        self.scroll = 0
        self.flash("已打包日志 → %s" % out, "green")

    def flash(self, msg, kind="info"):
        self.status = msg
        self.status_kind = kind

    # ---- 运行子进程 ----
    def start_run(self, title, cmd, cwd=None, env=None):
        self.run_title = title
        self.run_lines = []
        self.run_t0 = time.time()
        self.last_rc = None
        self.status = "运行中…"
        self.status_kind = "yellow"
        self._run_buf = ""
        try:
            self.proc = subprocess.Popen(
                cmd, cwd=cwd or PKG, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                env=env or os.environ.copy())
            os.set_blocking(self.proc.stdout.fileno(), False)
        except Exception as e:
            self.run_lines.append("启动失败: %s" % e)
            self.proc = None
            self.last_rc = 127
            self.status = "启动失败"
            self.status_kind = "red"

    def _drain(self, fd):
        """把子进程管道里当前所有可用字节读入行缓冲（非阻塞）。"""
        while True:
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                break
            except OSError:
                break
            if not chunk:
                break
            self._run_buf += chunk.decode("utf-8", "replace")
        if self._run_buf:
            parts = self._run_buf.split("\n")
            self._run_buf = parts.pop()
            for ln in parts:
                self.run_lines.append(ln.rstrip("\r"))
            if len(self.run_lines) > 2000:
                self.run_lines = self.run_lines[-2000:]

    def poll_proc(self):
        if self.proc is None:
            return
        fd = self.proc.stdout.fileno()
        self._drain(fd)
        rc = self.proc.poll()
        if rc is not None:
            # 进程退出后把剩余输出读干净
            try:
                self._drain(fd)
                if self._run_buf:
                    self.run_lines.append(self._run_buf.rstrip("\r"))
                    self._run_buf = ""
                self.proc.stdout.close()
            except Exception:
                pass
            self.proc = None
            self.last_rc = rc
            self.refresh_artifacts()
            if rc == 0:
                self.status = "完成：PASS（%.1fs）· 按 Esc/↑↓ 返回列表" % (time.time() - self.run_t0)
                self.status_kind = "green"
            else:
                self.status = "完成：FAIL rc=%s（%.1fs）· 按 Esc/↑↓ 返回列表" % (rc, time.time() - self.run_t0)
                self.status_kind = "red"

    def stop_proc(self):
        if self.proc is None:
            return
        try:
            self.proc.send_signal(signal.SIGINT)
            time.sleep(0.25)
            if self.proc.poll() is None:
                self.proc.terminate()
                time.sleep(0.15)
            if self.proc.poll() is None:
                self.proc.kill()
        except Exception:
            pass
        self.proc = None
        self.last_rc = -1
        self.status = "已中止"
        self.status_kind = "yellow"

    # ---- 绘制 ----
    def color(self, s, c):
        return FG.get(c, "") + s + RST

    def draw(self):
        cols, rows = self.t.size()
        left_w = min(42, max(30, cols // 3))
        body_h = rows - 5  # header, tabs, footer, status, sep
        items = self.items()
        if self.sel[self.tab] >= len(items):
            self.sel[self.tab] = max(0, len(items) - 1)
        lines = []
        # header
        head = " 42mm 自瞄 · 实机测试包终端客户端 "
        cfg = "  cfg=%s  out=%s " % (self.cfg_label(), self.settings["out"] or "auto")
        pad = max(0, cols - dw(head) - dw(cfg))
        lines.append(BG_HEAD + BOLD + FG["white"] + head + " " * pad + cfg + RST)
        # tabs
        tab_line = ""
        for i, name in enumerate(self.TABS):
            label = " %s " % name
            if i == self.tab:
                tab_line += BG_SEL + BOLD + FG["cyan"] + label + RST
            else:
                tab_line += BG_TAB + FG["gray"] + label + RST
            tab_line += " "
        lines.append(fit_ansi(tab_line, cols, BG_TAB))
        # separator
        sep = "─" * cols
        lines.append(FG["gray"] + sep + RST)
        # body
        right_w = cols - left_w - 3
        body = []
        # left list
        for idx, it in enumerate(items):
            prefix = " ▶ " if idx == self.sel[self.tab] else "   "
            label = fit(prefix + it["label"], left_w - 1)
            if idx == self.sel[self.tab] and self.focus == "list":
                row = BG_SEL + BOLD + FG["white"] + label + RST
            elif idx == self.sel[self.tab]:
                row = FG["cyan"] + label + RST
            else:
                row = FG["white"] + label + RST
            body.append(row)
        while len(body) < body_h:
            body.append("")
        # right panel
        if self.proc is not None or (self.run_lines and self.last_rc is not None and self.focus == "run"):
            rlines = self.right_run(right_w, body_h)
        elif self.focus == "content":
            rlines = self.right_content(right_w, body_h)
        else:
            rlines = self.right_detail(items[self.sel[self.tab]], right_w, body_h)
        # combine
        for i in range(body_h):
            l = body[i] if i < len(body) else ""
            r = rlines[i] if i < len(rlines) else ""
            lines.append(fit_ansi(l, left_w) + FG["gray"] + " │ " + RST + r)
        # status
        st_color = {"green": "green", "red": "red", "yellow": "yellow"}.get(self.status_kind, "gray")
        st = self.status or "就绪"
        if self.proc is not None:
            st = "运行中 %.1fs · q/Ctrl-C 中止" % (time.time() - self.run_t0)
            st_color = "yellow"
        lines.append(FG[st_color] + fit(st, cols) + RST)
        # footer
        if self.focus == "content":
            hint = " ↑↓/PgUp PgDn 滚动  [ ] 切换日志  Esc 返回列表  r 刷新  q 退出"
        elif self.proc is not None:
            hint = " q/Ctrl-C 中止  （输出实时刷新）"
        elif self.focus == "run":
            hint = " 运行输出（↑↓ 换项并返回列表  Esc 返回列表  Enter 重跑/查看）"
        else:
            hint = " ←→/Tab 切换标签  ↑↓ 选择  Enter 确认  r 刷新  q 退出"
        lines.append(BG_TAB + FG["gray"] + fit(hint, cols) + RST)
        frame = "\x1b[H" + "\r\n".join(lines[:rows]) + "\x1b[J"
        sys.stdout.write(frame)
        sys.stdout.flush()

    def right_detail(self, it, width, height):
        out = []
        title = it["label"]
        out.append(BOLD + FG["cyan"] + fit(title, width) + RST)
        out.append(FG["gray"] + "─" * width + RST)
        for ln in wrap(it.get("desc", ""), width - 1):
            out.append(fit(ln, width))
        if it.get("kind") == "run" and it["id"].startswith("ft"):
            out.append("")
            out.append(FG["yellow"] + fit("命令预览:", width) + RST)
            try:
                cmd = it["cmd"]()
                for ln in wrap(" ".join(cmd), width - 1):
                    out.append(FG["gray"] + fit(ln, width) + RST)
            except Exception as e:
                out.append(str(e))
        out.append("")
        if self.ft_dir:
            out.append(FG["gray"] + fit("最新 fieldtest: %s" % self.ft_dir, width) + RST)
        if self.test_logs:
            out.append(FG["gray"] + fit("最近测试日志: %s" % os.path.basename(self.test_logs[0]), width) + RST)
        while len(out) < height:
            out.append("")
        return out[:height]

    def right_run(self, width, height):
        out = []
        title = self.run_title or "运行输出"
        out.append(BOLD + FG["cyan"] + fit(title, width) + RST)
        out.append(FG["gray"] + "─" * width + RST)
        avail = height - 2
        lines = []
        for raw in self.run_lines:
            lines.extend(wrap(raw, width - 1))
        tail = lines[-avail:] if avail > 0 else []
        for ln in tail:
            if ln.startswith("[FAIL]") or "FAILED" in ln or "Traceback" in ln:
                out.append(FG["red"] + fit(ln, width) + RST)
            elif ln.startswith("[PASS]") or "ALL PASS" in ln or "PASS" in ln and "fieldtest" in ln:
                out.append(FG["green"] + fit(ln, width) + RST)
            else:
                out.append(fit(ln, width))
        while len(out) < height:
            out.append("")
        return out[:height]

    def right_content(self, width, height):
        out = []
        out.append(BOLD + FG["cyan"] + fit(self.content_title or "查看", width) + RST)
        out.append(FG["gray"] + "─" * width + RST)
        avail = height - 2
        lines = []
        for raw in self.content:
            lines.extend(wrap(raw, width - 1))
        self.scroll = max(0, min(self.scroll, max(0, len(lines) - avail)))
        view = lines[self.scroll:self.scroll + avail]
        for ln in view:
            out.append(fit(ln, width))
        while len(out) < height:
            out.append("")
        return out[:height]

    # ---- 主循环 ----
    def run(self):
        self.t.enter()
        try:
            while True:
                self.poll_proc()
                self.draw()
                key = self.t.key(timeout=0.15 if self.proc is not None else None)
                if key is None:
                    continue
                if self.proc is not None:
                    if key in ("q", "CTRL_C", "ESC"):
                        self.stop_proc()
                    continue
                if key in ("q", "CTRL_C"):
                    if self.focus == "content":
                        self.focus = "list"
                        continue
                    break
                if key in ("LEFT", "RIGHT", "TAB"):
                    d = -1 if key == "LEFT" else 1
                    self.tab = (self.tab + d) % len(self.TABS)
                    self.focus = "list"
                    self.scroll = 0
                    self.content = []
                    self.content_title = ""
                    continue
                items = self.items()
                if self.focus == "content":
                    if key in ("UP", "k"):
                        self.scroll = max(0, self.scroll - 1)
                    elif key in ("DOWN", "j"):
                        self.scroll += 1
                    elif key == "PGUP":
                        self.scroll = max(0, self.scroll - 15)
                    elif key == "PGDN":
                        self.scroll += 15
                    elif key in ("ESC", "ENTER", "LEFT"):
                        self.focus = "list"
                    elif key == "r":
                        self.reload_content()
                    elif key in ("[", "]"):
                        if self.tab == 1 and items[self.sel[1]].get("id") == "v_logs":
                            self.log_idx += -1 if key == "[" else 1
                            self.reload_content()
                    continue
                # list focus（运行输出查看态下按任意键回到列表）
                was_run = (self.focus == "run")
                if was_run:
                    self.focus = "list"
                if key in ("UP", "k"):
                    self.sel[self.tab] = (self.sel[self.tab] - 1) % max(1, len(items))
                    self.focus = "list"
                    self.flash("", "info")
                elif key in ("DOWN", "j"):
                    self.sel[self.tab] = (self.sel[self.tab] + 1) % max(1, len(items))
                    self.focus = "list"
                    self.flash("", "info")
                elif key == "r":
                    self.refresh_artifacts()
                    self.flash("已刷新产物列表", "green")
                elif key == "ESC":
                    self.flash("", "info")
                elif key == "ENTER":
                    self.activate(items[self.sel[self.tab]])
        finally:
            if self.proc is not None:
                self.stop_proc()
            self.t.leave()

    def reload_content(self):
        items = self.items()
        it = items[self.sel[self.tab]]
        if it.get("kind") == "view":
            try:
                self.content = it["load"]().splitlines()
                self.content_title = it["label"]
                self.scroll = 0
            except Exception as e:
                self.content = ["加载失败: %s" % e]
                self.content_title = it["label"]

    def activate(self, it):
        kind = it["kind"]
        if kind == "run":
            cmd = it["cmd"]()
            if it["id"] == "ft_fire":
                ans = self._prompt("实弹测试确认：两人制/急停已就位？输入 YES 继续", "")
                if ans != "YES":
                    self.flash("已取消实弹测试", "yellow")
                    return
            self.focus = "run"
            self.start_run(it["label"], cmd)
            return
        if kind == "custom":
            line = self._prompt("命令（在包目录执行）", "python3 scripts/field_test.py --fast")
            if not line.strip():
                return
            self.focus = "run"
            self.start_run("自定义: " + line, ["bash", "-lc", line])
            return
        if kind == "view":
            self.reload_content()
            self.focus = "content"
            return
        if kind == "action":
            it["action"]()
            return
        if kind == "setting":
            it["action"]()
            return


def fit_ansi(s, width, fill_bg=""):
    """对含 ANSI 的整行做宽度补齐/截断（简单按可见字符计数）。"""
    # 去掉 ANSI 计算可见宽度
    import re
    vis = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", s)
    w = dw(vis)
    if w > width:
        # 退化：截断到无 ANSI 文本
        plain = vis
        return fit(plain, width)
    return s + " " * (width - w)


# ---------------- 非 TTY 降级：编号菜单 ----------------
def plain_menu(app):
    while True:
        print("\n=== 实机测试包终端客户端（非 TTY 降级：编号菜单） ===")
        for i, name in enumerate(app.TABS):
            print("  [%d] %s" % (i + 1, name))
        print("  [q] 退出")
        try:
            c = input("选择标签: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if c in ("q", "Q", ""):
            return 0
        try:
            tab = int(c) - 1
            if not (0 <= tab < len(app.TABS)):
                continue
        except ValueError:
            continue
        app.tab = tab
        items = app.items()
        for i, it in enumerate(items):
            print("  %2d) %s" % (i + 1, it["label"]))
        try:
            s = input("选择项目（回车返回）: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not s:
            continue
        try:
            idx = int(s) - 1
            it = items[idx]
        except Exception:
            continue
        kind = it["kind"]
        if kind == "run":
            cmd = it["cmd"]()
            print("$ " + " ".join(cmd))
            rc = subprocess.call(cmd, cwd=PKG)
            print("rc=%s" % rc)
        elif kind == "custom":
            line = input("命令: ").strip()
            if line:
                rc = subprocess.call(["bash", "-lc", line], cwd=PKG)
                print("rc=%s" % rc)
        elif kind == "view":
            try:
                print(it["load"]())
            except Exception as e:
                print("加载失败: %s" % e)
        elif kind == "action":
            it["action"]()
            if app.content:
                print("\n".join(app.content))
        elif kind == "setting":
            it["action"]()
            print(app.status)


def main(argv=None):
    ap = argparse.ArgumentParser("autoaim-fieldtest-tui")
    ap.add_argument("--config", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--plain", action="store_true", help="强制非 TTY 编号菜单")
    a = ap.parse_args(argv)
    term = Term()
    app = App(term, a)
    if a.plain or not term.is_tty:
        return plain_menu(app)
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        term.leave()
        print("TUI 异常: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
