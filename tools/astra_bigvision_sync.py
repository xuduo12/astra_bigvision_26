#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
gimbal 工程(代码) -> GitHub astra_bigvision_26 单向自动同步

做法: 在工程同级目录维护一个独立的镜像仓库(默认 F:/astra/code/6/astra_bigvision_26),
      把本工程的源码/文档按白名单复制进镜像, 提交后推送到
      https://github.com/xuduo12/astra_bigvision_26.git 的 main 分支。
      - 不修改本仓库的 origin / 历史, 不影响 tools/autosync.py
      - 只同步代码与文档: 不含 backup/、.workbuddy/、tools/bruce_sync/ 等非代码大目录
      - 本地源文件只读, 不删除任何源文件

用法:
    python tools/astra_bigvision_sync.py            # 持续监视, 检测到代码更新即自动同步
    python tools/astra_bigvision_sync.py --once     # 只同步一轮后退出

说明:
    - 本机无 SSH 私钥, 故远端使用 HTTPS(复用 Git Credential Manager 凭据)
    - 首次会 clone 远端已有内容(含 Initial commit 的 README), 新提交接在其后, 不需要 force push
    - 日志写入 F:/astra/code/6/astra_bigvision_26.sync.log
"""
import os
import subprocess
import sys
import time
import traceback
import datetime
import shutil

# 控制台中文输出: 直接写 UTF-8, 避免 Windows 下 GBK/UTF-8 混用导致乱码
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------- 配置 ----------------
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK_ROOT = os.path.dirname(REPO_DIR)
MIRROR_DIR = os.path.join(WORK_ROOT, "astra_bigvision_26")
LOG_FILE = os.path.join(WORK_ROOT, "astra_bigvision_26.sync.log")

REMOTE_NAME = "origin"
REMOTE_URL = "https://github.com/xuduo12/astra_bigvision_26.git"
BRANCH = "main"

# 提交信息统一使用 UTC+8 当前时间(精确到秒), 与 tools/autosync.py 保持一致
TZ_UTC8 = datetime.timezone(datetime.timedelta(hours=8))
DEBOUNCE_SEC = 3.0       # 本地最后一次改动后等待多久再同步(秒)
POLL_SEC = 1.0           # 本地文件轮询间隔(秒)
RETRY_SEC = 15.0         # 同步失败后的重试间隔(秒)
NET_TIMEOUT = 240        # 单个网络 git 命令超时(秒)

# 同步白名单: 只同步工程代码与文档
INCLUDE_DIRS = [
    "App", "Bsp", "Core", "Drivers", "Library", "Link",
    "Middlewares", "docs", "ref_sp25", "sp25_port", "tools",
]
INCLUDE_ROOT_FILES = [
    "Astra-v1.3.ioc", "Makefile", "README.md",
    "STM32F407IGHx_FLASH.ld", "startup_stm32f407xx.s",
    ".gitignore", ".mxproject", "使用须知.txt", "版本更新.txt",
]
# 排除目录名(任意层级)
EXCLUDE_DIR_NAMES = {".git", "__pycache__", ".vscode", ".idea", "node_modules"}
# 排除相对路径前缀(精确匹配到目录)
EXCLUDE_REL_DIRS = {"tools/bruce_sync", "tools/smc_sim_out"}
# 排除后缀
EXCLUDE_EXTS = {".pyc", ".pyo", ".log", ".tmp"}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 5 * 1024 * 1024:
            os.replace(LOG_FILE, LOG_FILE + ".old")
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(datetime.datetime.now(TZ_UTC8).strftime("%Y-%m-%d %H:%M:%S") + " " + msg + "\n")
    except Exception:
        pass


def git(*args, cwd=None, timeout=NET_TIMEOUT):
    """执行 git 命令, 返回 (returncode, stdout, stderr)"""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        p = subprocess.run(
            ["git", *args], cwd=cwd or MIRROR_DIR, capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=env,
        )
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except subprocess.TimeoutExpired:
        return 124, "", f"git {' '.join(args)} 超时"
    except FileNotFoundError:
        return 127, "", "PATH 中找不到 git"


def rev(revspec):
    rc, out, _ = git("rev-parse", revspec)
    return out if rc == 0 else None


def now_utc8():
    """当前时间, UTC+8, 精确到秒 -> '2026-11-06 09:26:13'"""
    return datetime.datetime.now(TZ_UTC8).strftime("%Y-%m-%d %H:%M:%S")


# ---------------- 源文件收集与快照 ----------------
def collect_src():
    """按白名单收集源工程待同步文件 -> {相对路径(posix): 绝对路径}"""
    out = {}
    for name in INCLUDE_ROOT_FILES:
        full = os.path.join(REPO_DIR, name)
        if os.path.isfile(full):
            out[name] = full
    for d in INCLUDE_DIRS:
        base = os.path.join(REPO_DIR, d)
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            rel_root = os.path.relpath(root, REPO_DIR).replace("\\", "/")
            dirs[:] = [
                x for x in dirs
                if x not in EXCLUDE_DIR_NAMES and f"{rel_root}/{x}" not in EXCLUDE_REL_DIRS
            ]
            for f in files:
                if os.path.splitext(f)[1].lower() in EXCLUDE_EXTS:
                    continue
                out[f"{rel_root}/{f}"] = os.path.join(root, f)
    return out


def snapshot():
    """源工程待同步文件状态 -> {相对路径: (mtime_ns, size)}"""
    state = {}
    for rel, full in collect_src().items():
        try:
            st = os.stat(full)
        except OSError:
            continue
        state[rel] = (st.st_mtime_ns, st.st_size)
    return state


# ---------------- 镜像仓库 ----------------
def prepare_mirror():
    """确保镜像仓库存在; 首次自动 clone 远端"""
    if os.path.isdir(os.path.join(MIRROR_DIR, ".git")):
        return True
    if os.path.exists(MIRROR_DIR) and os.listdir(MIRROR_DIR):
        log(f"错误: {MIRROR_DIR} 已存在但不是 git 仓库, 请先手工处理")
        return False
    log(f"首次运行: 克隆 {REMOTE_URL} -> {MIRROR_DIR}")
    rc, out, err = git(
        "clone", "--branch", BRANCH, REMOTE_URL, MIRROR_DIR,
        cwd=WORK_ROOT,
    )
    if rc != 0:
        log(f"clone 失败(稍后重试): {err or out}")
        return False
    rc, url, _ = git("remote", "get-url", REMOTE_NAME)
    if rc == 0 and url != REMOTE_URL:
        git("remote", "set-url", REMOTE_NAME, REMOTE_URL)
    return True


def ensure_identity():
    """镜像仓库缺少提交者身份时, 沿用本机全局配置或给默认值"""
    rc, email, _ = git("config", "user.email")
    if rc != 0 or not email:
        git("config", "user.email", "xuduogong1234@outlook.com")
    rc, name, _ = git("config", "user.name")
    if rc != 0 or not name:
        git("config", "user.name", "xuduo12")


def same_file(a, b):
    """按内容比较两个文件是否一致"""
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                x = fa.read(1 << 20)
                y = fb.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def mirror_sync():
    """把白名单文件复制进镜像仓库(增/改/删), 返回 (复制数, 删除数)"""
    src = collect_src()
    src_set = set(src.keys())

    # 镜像中现有文件(排除 .git)
    existing = set()
    for root, dirs, files in os.walk(MIRROR_DIR):
        dirs[:] = [d for d in dirs if d != ".git"]
        rel_root = os.path.relpath(root, MIRROR_DIR).replace("\\", "/")
        for f in files:
            rel = f if rel_root == "." else f"{rel_root}/{f}"
            existing.add(rel)

    copied = 0
    for rel, full in src.items():
        dst = os.path.join(MIRROR_DIR, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isfile(dst) and same_file(full, dst):
            continue
        shutil.copy2(full, dst)
        copied += 1

    removed = 0
    for rel in sorted(existing - src_set):
        dst = os.path.join(MIRROR_DIR, *rel.split("/"))
        try:
            os.remove(dst)
            removed += 1
        except OSError:
            pass

    # 清理空目录
    for root, dirs, files in os.walk(MIRROR_DIR, topdown=False):
        if ".git" in root.split(os.sep):
            continue
        try:
            if not os.listdir(root):
                os.rmdir(root)
        except OSError:
            pass

    return copied, removed


def commit_local():
    """镜像仓库有改动则提交; 提交信息 = 当前时间(UTC+8, 精确到秒)"""
    rc, out, _ = git("status", "--porcelain")
    if rc != 0 or not out.strip():
        return False
    rc, _, err = git("add", "-A")
    if rc != 0:
        log(f"git add 失败: {err}")
        return False
    rc, changed, _ = git("diff", "--cached", "--name-only")
    if rc != 0:
        return False
    files = [x for x in changed.splitlines() if x.strip()]
    if not files:
        return False
    stamp = now_utc8()
    rc, out, err = git("commit", "-q", f"--date={stamp} +0800", "-m", stamp)
    if rc != 0:
        log(f"commit 失败: {err or out}")
        return False
    log(f"已提交 {len(files)} 个文件 | {stamp}")
    return True


def align_with_remote():
    """fetch 远端并把远端新提交合入镜像; 返回 'ok' / 'conflict' / 'error'"""
    rc, _, err = git("fetch", REMOTE_NAME, BRANCH)
    if rc != 0:
        log(f"fetch 失败(稍后重试): {err}")
        return "error"
    remote = rev(f"{REMOTE_NAME}/{BRANCH}")
    local = rev("HEAD")
    if not remote or not local:
        return "error"
    if remote == local:
        return "ok"

    # 本地已包含远端 -> 直接等 push
    rc, _, _ = git("merge-base", "--is-ancestor", remote, local)
    if rc == 0:
        return "ok"

    # 无共同祖先(历史被改写) -> 不合并, 交给 push 用 force-with-lease
    rc3, _, _ = git("merge-base", remote, local)
    if rc3 != 0:
        log("镜像与远端无共同祖先, 跳过合并, 将在推送时用 force-with-lease")
        return "ok"

    # 远端领先 -> 快进或自动合并
    rc, out, err = git("merge", "--ff-only", f"{REMOTE_NAME}/{BRANCH}")
    if rc == 0:
        log("远端有新提交, 已快进合并")
        return "ok"
    rc, out, err = git("merge", "--no-edit", f"{REMOTE_NAME}/{BRANCH}", "-m", now_utc8())
    if rc == 0:
        log("远端与镜像分叉, 已自动合并")
        return "ok"
    if "CONFLICT" in (out + err) or "冲突" in (out + err):
        log("!!! 合并冲突, 已暂停自动同步。冲突详情:")
        log(out + "\n" + err)
        return "conflict"
    log(f"merge 失败: {err or out}")
    return "error"


def push():
    rc, out, err = git("push", REMOTE_NAME, f"HEAD:refs/heads/{BRANCH}")
    if rc == 0:
        log(f"已推送到 {REMOTE_URL} ({BRANCH})")
        return True

    combined = (out + err).lower()
    if any(k in combined for k in ("non-fast-forward", "rejected", "fetch first")):
        remote = rev(f"{REMOTE_NAME}/{BRANCH}")
        if remote:
            log("远端与镜像历史不一致, 使用 force-with-lease 推送(远端无新增提交才允许)")
            rc2, out2, err2 = git(
                "push", "--force-with-lease", REMOTE_NAME, f"HEAD:refs/heads/{BRANCH}")
            if rc2 == 0:
                log(f"已(强制)推送到 {REMOTE_URL} ({BRANCH})")
                return True
            log(f"force push 失败: {err2 or out2}")
            return False

    log(f"push 失败(稍后重试): {err or out}")
    return False


def sync_once():
    """完成一轮: 对齐远端 -> 复制白名单文件到镜像 -> 提交 -> 推送"""
    if not prepare_mirror():
        return False
    ensure_identity()

    st = align_with_remote()
    if st == "conflict":
        return False

    copied, removed = mirror_sync()
    if copied or removed:
        log(f"镜像已更新: 复制 {copied} 个, 删除 {removed} 个")

    commit_local()

    local = rev("HEAD")
    remote = rev(f"{REMOTE_NAME}/{BRANCH}")
    if not local:
        return False
    if remote == local and st == "ok":
        return True
    return push()


def main():
    once = "--once" in sys.argv
    _daemon = "--daemon" in sys.argv  # pythonw 启动时无控制台, 仅保持参数兼容

    rc, _, _ = git("rev-parse", "--git-dir", cwd=REPO_DIR)
    if rc != 0:
        log(f"错误: {REPO_DIR} 不是 git 仓库")
        return 1

    if once:
        ok = sync_once()
        return 0 if ok else 1

    log(f"源目录: {REPO_DIR}")
    log(f"镜像目录: {MIRROR_DIR}")
    log(f"同步目标: {REMOTE_URL} ({BRANCH}, 单向 本地->云端)")
    log(f"防抖 {DEBOUNCE_SEC:g}s | 轮询 {POLL_SEC:g}s | 重试 {RETRY_SEC:g}s")
    log("Ctrl+C 退出")

    baseline = snapshot()
    pending_since = None
    need_sync = True
    last_attempt = 0.0
    last_ok = False

    while True:
        time.sleep(POLL_SEC)
        try:
            cur = snapshot()
            now = time.time()

            # 本地有变化 -> 重置防抖计时
            if cur != baseline:
                baseline = cur
                pending_since = now
                continue

            fire = False
            if need_sync:
                fire = True
            elif pending_since is not None and now - pending_since >= DEBOUNCE_SEC:
                pending_since = None
                fire = True
            elif (not last_ok) and now - last_attempt >= RETRY_SEC:
                fire = True

            if fire:
                if pending_since is not None and now - pending_since < DEBOUNCE_SEC and not need_sync and last_ok:
                    continue
                last_attempt = now
                ok = sync_once()
                last_ok = ok
                need_sync = False
                if not ok:
                    log("同步未完成, 稍后重试")

        except KeyboardInterrupt:
            log("收到中断, 退出")
            return 0
        except Exception:
            log("异常(继续监视):")
            traceback.print_exc()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
