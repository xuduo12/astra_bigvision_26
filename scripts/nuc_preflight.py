#!/usr/bin/env python3
"""NUC 环境预检（在 NUC 上运行；输出 JSON 到 stdout，人读摘要到 stderr）。

D1 用：SSH 恢复后第一件事，确认"NUC 可达 + 相机 + 串口 + 固件 + 部署包"五件事的真实状态，
为 G0/G1 复跑提供证据。设计原则：
  - 只读：不改配置、不取流、不写串口（MCU 检查只读 0x81 状态帧，最多 2 s）；
  - 逐项容错：单项失败不影响其他项，结果里明确 PASS/WARN/FAIL 与原因；
  - 可在 Mac 上自测（无相机/串口时全部为 FAIL/WARN，但不会崩）。

用法（NUC）：
  python3 nuc_preflight.py [--deploy ~/autoaim/autoaim_competition_weights-20261220]
                          [--json-out /tmp/nuc_preflight.json] [--mcu-seconds 2]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback

CHECKS: list[dict] = []


def add(cid: str, status: str, detail: str, extra: dict | None = None):
    CHECKS.append({"id": cid, "status": status, "detail": detail, **(extra or {})})


def sha256(path: str, limit: int | None = None) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()
    except Exception:
        return None


def check_system():
    try:
        uname = platform.uname()
        add("system.os", "PASS",
            f"{uname.system} {uname.release} {uname.machine}",
            {"node": uname.node, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    except Exception as e:
        add("system.os", "FAIL", f"{type(e).__name__}: {e}")
    try:
        out = open("/etc/os-release", encoding="utf-8").read()
        pretty = next((l.split("=", 1)[1].strip().strip('"') for l in out.splitlines()
                       if l.startswith("PRETTY_NAME=")), "?")
        add("system.distro", "PASS", pretty)
    except Exception as e:
        add("system.distro", "WARN", f"读不到 /etc/os-release: {e}")
    st = shutil.disk_usage(os.path.expanduser("~"))
    pct = st.used / st.total * 100
    add("system.disk", "PASS" if st.free > 5 << 30 else "WARN",
        f"free={st.free/2**30:.1f} GiB used={pct:.0f}% (录 30 s 视频约需 10–40 MB)")


def check_python(imports=("cv2", "numpy", "yaml", "serial", "gxipy", "onnxruntime")):
    v = sys.version.split()[0]
    add("python.version", "PASS" if sys.version_info >= (3, 8) else "FAIL", v)
    for mod in imports:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            extra = ""
            if mod == "cv2":
                extra = f" build={getattr(m, 'getBuildInformation', lambda: '')()[:0]}"
            add(f"python.import.{mod}", "PASS", str(ver) + extra)
        except Exception as e:
            add(f"python.import.{mod}", "FAIL", f"{type(e).__name__}: {e}")


def check_deploy(deploy: str):
    deploy = os.path.expanduser(deploy)
    if not os.path.isdir(deploy):
        add("deploy.dir", "FAIL", f"{deploy} 不存在（NUC 部署包路径）")
        return {}
    add("deploy.dir", "PASS", deploy)
    must = ["autoaim/live_follow.py", "autoaim/serial_link.py", "config/competition_live.yaml"]
    for rel in must:
        p = os.path.join(deploy, rel)
        add(f"deploy.file.{rel}", "PASS" if os.path.exists(p) else "FAIL",
            f"{'ok' if os.path.exists(p) else '缺失'}: {p}")

    cfg = {}
    cfg_path = os.path.join(deploy, "config/competition_live.yaml")
    try:
        import yaml
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8")) or {}
        cam = cfg.get("camera", {})
        add("deploy.config", "PASS",
            f"camera={cam.get('width')}x{cam.get('height')} exp={cam.get('exposure_us')}us "
            f"gain={cam.get('gain')} fps={cam.get('fps', 0)} roi=({cam.get('offset_x')},{cam.get('offset_y')}) "
            f"serial={cfg.get('serial', {}).get('port')} yaw_sign={cfg.get('pnp', {}).get('yaw_sign')}",
            {"config_sha256": sha256(cfg_path),
             "exposure_us": cam.get("exposure_us"), "fps": cam.get("fps", 0),
             "armor": cfg.get("armor", {}), "serial": cfg.get("serial", {}),
             "fire_enabled": cfg.get("fire", {}).get("enabled")})
        if cfg.get("fire", {}).get("enabled"):
            add("deploy.fire", "WARN", "fire.enabled=true（录制/跟随任务应保持 false）")
        else:
            add("deploy.fire", "PASS", "fire.enabled=false（安全基线）")
        ld = ((cfg.get("detector", {}) or {}).get("live_deblur") or {})
        if not isinstance(ld, dict) or not ld.get("enable"):
            add("deploy.live_deblur", "PASS", "disabled（安全基线：原检测链路）",
                {"live_deblur": ld if isinstance(ld, dict) else {}})
        elif str(ld.get("exposure", "uniform")).lower() == "coded":
            add("deploy.live_deblur", "WARN",
                "enable=true 且 exposure=coded：编码曝光需真实频闪快门验证后再上场",
                {"live_deblur": ld})
        else:
            add("deploy.live_deblur", "PASS",
                f"enable=true mode={ld.get('mode', 'rl')} deblur={ld.get('deblur', True)} "
                f"refine={ld.get('refine_corners', True)}",
                {"live_deblur": ld})
    except Exception as e:
        add("deploy.config", "FAIL", f"解析失败 {type(e).__name__}: {e}")

    # 权重
    wdir = os.path.join(deploy, "weights")
    onnx = sorted(glob.glob(os.path.join(wdir, "*.onnx")))
    if onnx:
        add("deploy.weights", "PASS", f"{len(onnx)} 个: " + ", ".join(
            f"{os.path.basename(p)}({os.path.getsize(p)/2**20:.1f} MiB)" for p in onnx),
            {"weights": {os.path.basename(p): sha256(p) for p in onnx}})
    else:
        mp = (cfg.get("detector", {}) or {}).get("model_path", "")
        add("deploy.weights", "WARN", f"weights/ 下无 *.onnx；config model_path={mp}")

    # 固件
    fw = sorted(glob.glob(os.path.join(deploy, "firmware", "*")))
    fw = [p for p in fw if os.path.isfile(p)]
    if fw:
        add("deploy.firmware", "PASS",
            "; ".join(f"{os.path.basename(p)}({os.path.getsize(p)} B)" for p in fw),
            {"firmware": {os.path.basename(p): sha256(p) for p in fw}})
    else:
        add("deploy.firmware", "WARN", f"{deploy}/firmware 为空（meta.firmware_hex 将记 unknown）")

    # git 版本（若部署包是 git 工作树）
    try:
        p = subprocess.run(["git", "-C", deploy, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        if p.returncode == 0:
            add("deploy.git", "PASS", p.stdout.strip())
        else:
            add("deploy.git", "WARN", "不是 git 工作树（NUC 部署包通常不是）")
    except Exception as e:
        add("deploy.git", "WARN", f"{type(e).__name__}: {e}")
    return cfg


def check_camera(cfg: dict):
    usb = []
    try:
        out = subprocess.run(["lsusb"], capture_output=True, text=True, timeout=5).stdout
        usb = [l for l in out.splitlines() if "2ba2" in l.lower() or "daheng" in l.lower()]
    except Exception:
        pass
    add("camera.usb", "PASS" if usb else "WARN",
        "; ".join(usb) if usb else "lsusb 未见大恒 2ba2（或 lsusb 不可用）")
    try:
        import gxipy as gx
        dm = gx.DeviceManager()
        r = dm.update_all_device_list(timeout=1000)
        infos = []
        if isinstance(r, tuple):          # gxipy>=2.4 returns (dev_num, device_info_list)
            n, infos = int(r[0] or 0), list(r[1] or [])
        else:
            n = int(r or 0)
            try:
                infos = dm.get_all_device_info() or []
            except Exception:
                pass
        models = []
        for i in infos:
            try:
                models.append(f"{i.get('model_name') or i.get('model')} sn={i.get('serial_number') or i.get('sn')}")
            except Exception:
                models.append(str(i)[:80])
        status = "PASS" if n and n > 0 else "FAIL"
        add("camera.enumerate", status,
            f"枚举到 {n} 台" + ((": " + "; ".join(models)) if models else ""),
            {"count": n, "models": models})
    except Exception as e:
        add("camera.enumerate", "FAIL", f"gxipy 枚举失败 {type(e).__name__}: {e}")


def check_serial(cfg: dict):
    ports = sorted(glob.glob("/dev/serial/by-id/*"))
    others = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    add("serial.by_id", "PASS" if ports else ("WARN" if others else "FAIL"),
        "; ".join(ports) if ports else ("只有 " + ", ".join(others) if others else "无串口设备"),
        {"ports": ports, "others": others})
    cfg_port = (cfg.get("serial", {}) or {}).get("port", "auto")
    if ports:
        import re
        m = re.search(r"usb-([0-9a-f]{4})_([0-9a-f]{4}|USB_Serial)", ports[0], re.I)
        if m and m.group(1) == "1a86" and (m.group(2).lower() == "7523" or m.group(2).upper() == "USB_SERIAL"):
            add("serial.ch340", "PASS", f"CH340 匹配（config port={cfg_port}）")
        else:
            add("serial.ch340", "WARN", f"首端口 VID/PID={m.groups() if m else '?'}，期望 1a86:7523")


def check_mcu(cfg: dict, seconds: float = 2.0, deploy: str = ""):
    """只读 0x81 状态帧，不写串口。"""
    try:
        import serial
    except Exception as e:
        add("mcu.read", "WARN", f"无 pyserial，跳过: {e}")
        return
    port = (cfg.get("serial", {}) or {}).get("port", "auto")
    if port in ("auto", "", None):
        cand = sorted(glob.glob("/dev/serial/by-id/*")) or \
            sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
        port = cand[0] if cand else None
    if not port:
        add("mcu.read", "FAIL", "无串口可读")
        return
    try:
        sys.path.insert(0, os.path.expanduser(deploy))
        from autoaim.protocol import stream_parser_v13  # noqa: E402
    except Exception as e:
        add("mcu.read", "WARN", f"无法导入 autoaim.protocol，跳过解码: {e}")
        return
    try:
        ser = serial.Serial(port, int((cfg.get("serial", {}) or {}).get("baud", 115200)), timeout=0.02)
    except Exception as e:
        add("mcu.read", "WARN", f"打开 {port} 失败（可能被 live_follow 占用）: {type(e).__name__}: {e}")
        return
    feed = stream_parser_v13()
    frames = 0
    last = None
    t0 = time.time()
    try:
        while time.time() - t0 < seconds:
            for st in feed(ser.read(256)):
                frames += 1
                last = st
    finally:
        ser.close()
    dt = max(1e-3, time.time() - t0)
    if last is None:
        add("mcu.read", "FAIL", f"{port} {seconds:.1f}s 内未收到 0x81 状态帧"
                                "（MCU 未上电/未烧该固件/波特率不符/接线错误）")
        return
    at = "Y" if (last.status or 0) & 0x10 else "N"
    yaw_deg, pitch_deg = math.degrees(last.yaw_rad), math.degrees(last.pitch_rad)
    add("mcu.read", "PASS" if frames >= 10 else "WARN",
        f"{port} {frames} 帧/{dt:.1f}s ≈{frames/dt:.0f} Hz yaw={yaw_deg:+.2f} "
        f"pitch={pitch_deg:+.2f} status=0x{last.status:02x} at_target={at} fault={last.fault}",
        {"frames": frames, "hz": round(frames / dt, 1), "yaw_deg": yaw_deg,
         "pitch_deg": pitch_deg, "mcu_status": last.status, "fault": last.fault,
         "at_target": bool((last.status or 0) & 0x10), "mcu_ms": getattr(last, "mcu_ms", None)})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy", default=os.environ.get(
        "AA_DEPLOY", os.path.expanduser("~/autoaim/autoaim_competition_weights-20261220")))
    ap.add_argument("--mcu-seconds", type=float, default=2.0)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--skip", default="", help="逗号分隔跳过：camera,serial,mcu")
    a = ap.parse_args(argv)
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}

    for fn, args in ((check_system, ()), (check_python, ()),
                     (check_deploy, (a.deploy,))):
        try:
            fn(*args)
        except Exception:
            add(fn.__name__, "FAIL", traceback.format_exc()[-400:])
    cfg: dict = {}
    try:
        cfg = (yaml_load(os.path.join(os.path.expanduser(a.deploy),
                                      "config/competition_live.yaml")) or {})
    except Exception:
        pass
    for name, fn, args in (("camera", check_camera, (cfg,)),
                           ("serial", check_serial, (cfg,)),
                           ("mcu", check_mcu, (cfg, a.mcu_seconds, a.deploy))):
        if name in skip:
            add(name, "SKIP", "按 --skip 跳过")
            continue
        try:
            fn(*args)
        except Exception:
            add(name, "FAIL", traceback.format_exc()[-400:])

    n_pass = sum(1 for c in CHECKS if c["status"] == "PASS")
    n_warn = sum(1 for c in CHECKS if c["status"] == "WARN")
    n_fail = sum(1 for c in CHECKS if c["status"] == "FAIL")
    result = {"ok": n_fail == 0, "summary": {"PASS": n_pass, "WARN": n_warn, "FAIL": n_fail},
              "deploy": os.path.expanduser(a.deploy), "checks": CHECKS,
              "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    for c in CHECKS:
        print(f"[{str(c['status']):4s}] {c['id']:26s} {c['detail']}", file=sys.stderr)
    print(f"# PREFLIGHT {n_pass} PASS / {n_warn} WARN / {n_fail} FAIL", file=sys.stderr)
    text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    if a.json_out:
        with open(os.path.expanduser(a.json_out), "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
    return 0


def yaml_load(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    raise SystemExit(main())