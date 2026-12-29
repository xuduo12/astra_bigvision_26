#!/usr/bin/env python3
"""视觉自检：抓一帧 → 跑一次检测 → 判定“为什么识别不到装甲板”。

用途：现场 5 秒分清三类问题
  1) 画面里根本没有装甲板（相机没看到目标 / 云台俯视 / 目标不在视场）
  2) 画面里有板子但模型不认（灯条没点亮、姿态不正、过曝/欠曝、被遮挡）
  3) 一切正常（检测到 N 个，conf 多少）

用法（Bruce 上）：
  /opt/autoaim-gpu-venv/bin/python scripts/vision_selfcheck.py \
      --config config/competition_live.yaml --frames 5 \
      --out /tmp/autoaim_vision_check.png

只读相机、不发任何串口指令、不动云台。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from autoaim.camera import DahengCamera          # noqa: E402
from autoaim.detector import OnnxDetector        # noqa: E402
from autoaim.types import Frame                  # noqa: E402


def cuda_status() -> str:
    """检查 CUDA 驱动初始化（onnxruntime 用不了 CUDA 时会静默回退 CPU）。"""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        rc = cuda.cuInit(0)
        if rc == 0:
            n = ctypes.c_int()
            cuda.cuDeviceGetCount(ctypes.byref(n))
            return "CUDA 可用（%d 卡）" % n.value
        return "CUDA 初始化失败 cuInit rc=%d（onnxruntime 会回退 CPU，检测 ~50-60 ms/帧）" % rc
    except Exception as exc:  # pragma: no cover
        return "CUDA 检查异常: %s" % exc


def camera_usb_hint() -> str:
    """打印相机所在的 USB 总线速率（USB2=480M 会导致大恒相机打不开）。"""
    import re
    import subprocess
    try:
        tree = subprocess.run(["lsusb", "-t"], capture_output=True, text=True, timeout=5).stdout
        devs = subprocess.run(["lsusb"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ""
    bus = None
    name = ""
    for line in devs.splitlines():
        if "Daheng" in line or "MER-139" in line:
            name = line.strip()
            m = re.search(r"Bus (\d+) Device (\d+)", line)
            if m:
                bus = m.group(1)
    speed = "?"
    if bus:
        bus2 = str(int(bus)).zfill(2)
        for line in tree.splitlines():
            m = re.match(r"/:\s+Bus (\d+)\.Port 1: Dev 1.*", line)
            if m and str(int(m.group(1))).zfill(2) == bus2:
                mm = re.search(r"(\d+)M", line)
                speed = (mm.group(1) + "M") if mm else "?"
    out = ["相机 USB: %s" % (name or "未找到大恒相机"), "  所在总线速率: %s（USB3.0 应为 5000M/10000M；480M = 插在 USB2 口或 USB2 hub 上）" % speed]
    out.append("  当前 USB 拓扑:\n" + tree.rstrip())
    return "\n".join(out)


def resolve_model(root: str, cfg_path: str) -> str:
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    mp = cfg["detector"]["model_path"]
    for cand in (mp, "weights/rm4pt_best.onnx", "../../models/rm4pt/rm4pt_best.onnx"):
        p = cand if os.path.isabs(cand) else os.path.join(root, cand)
        if os.path.exists(p):
            return p
    raise FileNotFoundError("找不到检测模型: %s" % mp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/competition_live.yaml")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--out", default="/tmp/autoaim_vision_check.png")
    ap.add_argument("--conf", type=float, default=None, help="检测阈值（默认取配置）")
    ap.add_argument("--low-conf", type=float, default=0.05, help="低阈值探针：看模型有没有“疑似”响应")
    ap.add_argument("--device", default=None, help="cuda|cpu|trt（默认取配置）")
    ap.add_argument("--exposure", type=float, default=None, help="覆盖曝光 us")
    ap.add_argument("--gain", type=float, default=None, help="覆盖增益")
    a = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    cam_cfg = dict(cfg["camera"])
    if a.exposure:
        cam_cfg["exposure_us"] = float(a.exposure)
    if a.gain:
        cam_cfg["gain"] = float(a.gain)

    print("== 视觉自检（只读相机，不发串口指令）==")
    print("CUDA:", cuda_status())

    cam = DahengCamera(cam_cfg)
    try:
        cam.open()
    except Exception as exc:
        print("✗ 相机打不开: %s" % exc)
        print(camera_usb_hint())
        print("→ 处理：把大恒相机插到 USB3.0（蓝色口）直连主板，不要经 USB2.0 hub；"
              "插好后用 lsusb -t 确认相机所在总线是 5000M/10000M。")
        return 2
    print("相机已打开: 曝光 %.0f us, 增益 %.0f" % (cam_cfg.get("exposure_us", 0), cam_cfg.get("gain", 0)))
    frames = []
    try:
        for _ in range(max(1, a.frames)):
            f = cam.read()
            if f is None:
                continue
            frames.append(f)
            time.sleep(0.05)
    finally:
        try:
            cam.close()
        except Exception:
            pass

    if not frames:
        print("✗ 没有取到任何帧：相机可能被占用/未插好（ls /dev/ttyUSB*、lx | grep daheng）")
        return 2

    img = frames[-1].image
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    p99 = float(np.percentile(gray, 99))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cv2.imwrite(a.out, img)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    cv2.imwrite(os.path.splitext(a.out)[0] + "_clahe.png", clahe)
    print("帧数 %d  尺寸 %dx%d  平均亮度 %.1f  p99 %.0f  最亮 %d" %
          (len(frames), img.shape[1], img.shape[0], mean, p99, int(gray.max())))
    print("图像已保存: %s（另有 CLAHE 提亮版 %s_clahe.png）" %
          (a.out, os.path.splitext(a.out)[0]))

    mp = resolve_model(root, a.config)
    conf = a.conf if a.conf is not None else float(cfg["detector"].get("conf", 0.25))
    dev = a.device or cfg["detector"].get("device", "cpu")
    det = OnnxDetector(mp, color=cfg["detector"].get("color"), conf=conf,
                       iou=float(cfg["detector"].get("iou", 0.45)),
                       imgsz=int(cfg["detector"].get("imgsz", 640)), device=dev)
    print("模型 %s  阈值 conf=%.2f  推理设备 %s（实际 %s）" %
          (os.path.basename(mp), conf, dev, det.version_info.get("providers")))

    t0 = time.perf_counter()
    ds = det.detect(Frame(img, 0.0))
    dt_ms = (time.perf_counter() - t0) * 1000
    print("检测: %d 个目标, 耗时 %.0f ms" % (len(ds), dt_ms))
    for d in ds[:8]:
        print("   conf=%.3f bbox=%s" % (float(d.conf), [int(v) for v in d.bbox]))

    probe = OnnxDetector(mp, color=cfg["detector"].get("color"), conf=a.low_conf,
                          iou=float(cfg["detector"].get("iou", 0.45)),
                          imgsz=int(cfg["detector"].get("imgsz", 640)), device=dev)
    pds = probe.detect(Frame(img, 0.0))
    pds = sorted(pds, key=lambda d: -float(d.conf))[:5]
    print("低阈值探针(conf=%.2f): %d 个候选, 最高 conf=%s" %
          (a.low_conf, len(pds), ("%.3f" % float(pds[0].conf)) if pds else "无"))

    # 判定
    verdict = []
    if len(ds) > 0:
        verdict.append("✓ 正常：已识别到 %d 个装甲板" % len(ds))
    elif pds and float(pds[0].conf) >= 0.10:
        verdict.append("△ 模型有疑似响应(conf=%.2f)但没过阈值 %.2f：可降阈值或改善灯条/曝光" %
                       (float(pds[0].conf), conf))
    else:
        verdict.append("✗ 模型完全没有响应：画面里没有“可识别的装甲板”——"
                       "常见原因：① 视野里没有板子（云台俯视/目标不在视场）"
                       "② 灯条没点亮（黑板白字不发光，模型只认发光的红/蓝灯条）"
                       "③ 板子平躺或严重倾斜（模型按正视图训练）")
    if mean < 25:
        verdict.append("⚠ 画面偏暗(mean=%.0f)：加补光或提高增益/曝光，否则真装甲板也可能不响应" % mean)
    if mean > 180:
        verdict.append("⚠ 画面偏亮(mean=%.0f)：降曝光或增益，避免灯条过曝糊成一片" % mean)
    if dt_ms > 40:
        verdict.append("⚠ 单帧检测 %.0f ms：CUDA 没生效（看上面 CUDA 状态），重启 Bruce 可恢复" % dt_ms)
    print("\n-- 判定 --")
    for v in verdict:
        print("  " + v)
    print(json.dumps({"mean": round(mean, 1), "dets": len(ds), "ms": round(dt_ms, 1),
                      "probe_conf": round(float(pds[0].conf), 3) if pds else None},
                     ensure_ascii=False))
    return 0 if len(ds) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
