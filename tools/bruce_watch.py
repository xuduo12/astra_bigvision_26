#!/usr/bin/env python3
"""监控 Bruce:/home/bruce/autoaim/autoaim_competition 的源码改动。

用法:
    python bruce_watch.py            # 单次检查并更新基线
    python bruce_watch.py --loop 20  # 常驻，每 20s 检查一次，有改动就打印并备份改动文件到 bruce_sync/<ts>/

只关心源码/配置/脚本: *.py *.sh *.yaml *.json *.md *.c *.h *.txt（忽略 backup_*/build/__pycache__/weights/*.onnx|engine 与 ._ 开头的 macOS 资源叉）。
首次运行只建立基线，不报警。清单保存在 tools/.bruce_manifest.json。
"""
import json
import os
import shutil
import sys
import time

import paramiko

HOST = "100.99.135.105"
USER = "bruce"
PASS = "20051218"
REMOTE_ROOT = "/home/bruce/autoaim/autoaim_competition"
LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(LOCAL_DIR, ".bruce_manifest.json")
SYNC_ROOT = os.path.join(LOCAL_DIR, "bruce_sync")

INCLUDE_EXT = (".py", ".sh", ".yaml", ".yml", ".json", ".md", ".txt", ".c", ".h")
EXCLUDE_PARTS = ("/backup_", "/build/", "/__pycache__/", "/.git/", "/weights/", "/dist/", "/data/", "/exports/")


def ssh_cmd(c, cmd, timeout=60):
    _, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors="replace")
    err = e.read().decode(errors="replace")
    if err.strip():
        print("[stderr]", err.strip()[:300])
    return out


def scan(c):
    cmd = (
        "cd %s && find autoaim config scripts tests tools docs -type f "
        "\\( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.yml' -o -name '*.json' "
        "-o -name '*.md' -o -name '*.txt' -o -name '*.c' -o -name '*.h' \\) "
        "-not -path '*/__pycache__/*' -not -path '*/backup_*/*' -not -path '*/build/*' "
        "-not -name '._*' -printf '%%T@ %%s %%p\\n' 2>/dev/null" % REMOTE_ROOT
    )
    out = ssh_cmd(c, cmd)
    man = {}
    for line in out.splitlines():
        p = line.split(" ", 2)
        if len(p) != 3:
            continue
        try:
            man[p[2]] = [round(float(p[0]), 1), int(p[1])]
        except ValueError:
            continue
    return man


def fetch_changed(c, changed):
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst_root = os.path.join(SYNC_ROOT, ts)
    sftp = None
    saved = []
    for rel in changed:
        try:
            if sftp is None:
                sftp = c.open_sftp()
            data = None
            with sftp.open(os.path.join(REMOTE_ROOT, rel), "rb") as fh:
                if fh.stat().st_size <= 400 * 1024:
                    data = fh.read()
            if data is None:
                continue
            dst = os.path.join(dst_root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as fo:
                fo.write(data)
            saved.append(rel)
        except Exception as ex:
            print("  fetch fail", rel, type(ex).__name__, ex)
            sftp = None
    if sftp is not None:
        sftp.close()
    return dst_root, saved


def one_check(c, first=False):
    man = scan(c)
    if first or not os.path.exists(MANIFEST):
        with open(MANIFEST, "w", encoding="utf-8") as f:
            json.dump(man, f)
        print("[baseline] %d files @ %s" % (len(man), time.strftime("%F %T")))
        return False
    with open(MANIFEST, encoding="utf-8") as f:
        old = json.load(f)
    added = sorted(set(man) - set(old))
    removed = sorted(set(old) - set(man))
    modified = sorted(k for k in set(man) & set(old) if man[k] != old[k])
    if not (added or removed or modified):
        return False
    print("=" * 70)
    print("[%s] CHANGED: +%d ~%d -%d" % (time.strftime("%F %T"), len(added), len(modified), len(removed)))
    for k in added:
        print("  + %s  (%s)" % (k, man[k]))
    for k in modified:
        print("  ~ %s  (old %s -> new %s)" % (k, old[k], man[k]))
    for k in removed:
        print("  - %s" % k)
    dst, saved = fetch_changed(c, added + modified)
    if saved:
        print("  saved to %s" % dst)
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(man, f)
    return True


def connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=PASS, timeout=10)
    return c


def main():
    loop = None
    exit_on_change = "--exit-on-change" in sys.argv
    if "--loop" in sys.argv:
        loop = float(sys.argv[sys.argv.index("--loop") + 1])
    c = connect()
    if loop is None:
        one_check(c)
    else:
        while True:
            try:
                if c.get_transport() is None or not c.get_transport().is_active():
                    c = connect()
                changed = one_check(c)
                if changed and exit_on_change:
                    c.close()
                    return
            except Exception as ex:
                print("[watch] ssh error:", type(ex).__name__, ex)
                try:
                    c = connect()
                except Exception:
                    pass
            time.sleep(loop)
    c.close()


if __name__ == "__main__":
    main()
