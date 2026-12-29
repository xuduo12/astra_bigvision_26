#!/usr/bin/env python3
"""实机测试包主脚本：分阶段跑完预检 → 自检 → 云台跟随 → 弹道仿真记录 → dry 全链路 →（可选）实机。

全部阶段写日志：
  <out>/fieldtest.log            文本总日志
  <out>/events.jsonl             结构化事件（每阶段 start/end、检查项、指标）
  <out>/ballistics_ledger.jsonl  逼真弹道逐发台账（3/5/7 m 各 30 发）
  <out>/ballistics_summary.json  散布统计（均值/σ/p95/CEP50）
  <out>/gimbal_follow_*.jsonl    云台跟随仿真轨迹 + *_metrics.json
  <out>/dry_trace*.jsonl / *.events.jsonl  dry 全链路 trace/事件
  <out>/report.json / report.md  总结报告

用法：
  python3 scripts/field_test.py --out build/fieldtest/run1
  python3 scripts/field_test.py --live --config config/competition_live.yaml --seconds 5
  python3 scripts/field_test.py --live --fire --armed --yes   # 实弹（两人制/急停）
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

import yaml

from autoaim.ballistics_sim import BallisticsSim, summarize
from autoaim.gimbal_sim import simulate_follow, GimbalFollower
from autoaim.pipeline import Pipeline
from autoaim.pipeline import _pct


class FieldLog:
    def __init__(self, out_dir):
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.logf = open(os.path.join(out_dir, "fieldtest.log"), "w", encoding="utf-8")
        self.evf = open(os.path.join(out_dir, "events.jsonl"), "w", encoding="utf-8")
        self.t0 = time.time()
        self.checks = []

    def line(self, s=""):
        print(s, flush=True)
        self.logf.write(s + "\n")
        self.logf.flush()

    def event(self, event, **kw):
        row = {"ts": time.time(), "t": round(time.time() - self.t0, 3), "event": event}
        row.update(kw)
        self.evf.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self.evf.flush()

    def check(self, stage, name, ok, detail=""):
        ok = bool(ok)
        self.checks.append({"stage": stage, "name": name, "ok": ok, "detail": str(detail)})
        self.line(f"[{'PASS' if ok else 'FAIL'}] [{stage}] {name}" + (f" — {detail}" if detail else ""))
        self.event("check", stage=stage, name=name, ok=ok, detail=str(detail))
        return ok

    def close(self):
        self.logf.close()
        self.evf.close()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_preflight(fl, cfg, args):
    fl.line("\n=== Stage 1: preflight ===")
    fl.event("stage_start", stage="preflight")
    ok_all = True
    # 环境
    try:
        import numpy, cv2
        vers = {"python": sys.version.split()[0], "platform": platform.platform(),
                "numpy": numpy.__version__, "cv2": cv2.__version__}
        try:
            import onnxruntime
            vers["onnxruntime"] = onnxruntime.__version__
        except Exception:
            vers["onnxruntime"] = None
        try:
            import serial
            vers["pyserial"] = serial.__version__
        except Exception:
            vers["pyserial"] = None
        fl.line(f"versions: {vers}")
        fl.event("versions", **vers)
    except Exception as e:
        ok_all &= fl.check("preflight", "依赖导入", False, str(e))
    # 配置关键块
    intr = cfg.get("intrinsics", {})
    need = ("width", "height", "fx", "fy", "cx", "cy")
    ok = all(k in intr for k in need)
    ok_all &= fl.check("preflight", "内参字段齐全", ok, str({k: intr.get(k) for k in need}))
    if "full_frame_intrinsics" in cfg:
        full, cam = cfg["full_frame_intrinsics"], cfg.get("camera", {})
        ox, oy = cam.get("offset_x", 0), cam.get("offset_y", 0)
        ok = (abs(intr["cx"] - (full["cx"] - ox)) < 1e-3
              and abs(intr["cy"] - (full["cy"] - oy)) < 1e-3
              and abs(intr["fx"] - full["fx"]) < 1e-3)
        ok_all &= fl.check("preflight", "live ROI 内参 = 全幅裁剪", ok,
                           f"cx={intr['cx']} cy={intr['cy']}")
    # 模型
    det = cfg.get("detector", {})
    if det.get("backend") == "onnx":
        mp = det.get("model_path", "")
        if not os.path.isabs(mp):
            mp = os.path.normpath(os.path.join(PKG, mp))
        if os.path.exists(mp):
            h = sha256_file(mp)
            fl.line(f"model: {mp} sha256={h} size={os.path.getsize(mp)}")
            fl.event("model", path=mp, sha256=h, bytes=os.path.getsize(mp))
            ok_all &= fl.check("preflight", "ONNX 模型存在且可读", True, f"sha256={h[:12]}…")
        else:
            ok_all &= fl.check("preflight", "ONNX 模型存在", False, mp)
    # 相机 / 串口设备
    cam_drv = cfg.get("camera", {}).get("driver", "synthetic")
    if args.live and cam_drv == "daheng":
        try:
            import gxipy  # noqa: F401
            ok_all &= fl.check("preflight", "gxipy 已安装（大恒相机）", True)
        except Exception as e:
            ok_all &= fl.check("preflight", "gxipy 已安装（大恒相机）", False, str(e))
    port = cfg.get("serial", {}).get("port", "")
    if args.live and not cfg.get("serial", {}).get("dry_run", True) and port:
        ok_all &= fl.check("preflight", "串口设备节点存在", os.path.exists(port), port)
    # 磁盘
    free_mb = shutil.disk_usage(fl.out).free / (1024 * 1024)
    ok_all &= fl.check("preflight", "磁盘剩余 > 200 MB", free_mb > 200, f"{free_mb:.0f} MB")
    fl.event("stage_end", stage="preflight", ok=ok_all)
    return ok_all


def stage_selftest(fl, args):
    fl.line("\n=== Stage 2: 包内自检（全部测试，日志落盘） ===")
    fl.event("stage_start", stage="selftest")
    log_dir = os.path.join(fl.out, "selftest_logs")
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ)
    env["AA_TEST_LOG_DIR"] = log_dir
    cmd = [sys.executable, os.path.join(PKG, "tests", "run_all.py")]
    if args.fast:
        cmd.append("--fast")
    p = subprocess.run(cmd, cwd=PKG, env=env, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        fl.line("  " + line)
    if p.stderr.strip():
        fl.line("  [stderr] " + p.stderr.strip()[:2000])
    ok = fl.check("selftest", "run_all 全部通过", p.returncode == 0,
                  f"rc={p.returncode} logs={log_dir}")
    fl.event("stage_end", stage="selftest", ok=ok, rc=p.returncode, log_dir=log_dir)
    return ok


def stage_gimbal(fl, args):
    fl.line("\n=== Stage 3: 云台跟随仿真（step / track 60°/s / sine 0.5Hz±15°）===")
    fl.event("stage_start", stage="gimbal_follow")
    ok_all = True
    results = {}
    follower = GimbalFollower()
    specs = [("step", {"duration_s": 1.0, "step_deg": 20.0}),
             ("track", {"duration_s": 2.0, "rate_dps": 60.0}),
             ("sine", {"duration_s": 2.0, "amp_deg": 15.0, "freq_hz": 0.5})]
    for name, kw in specs:
        trace = os.path.join(fl.out, f"gimbal_follow_{name}.jsonl")
        m, rows = simulate_follow(name, follower=follower, trace_path=trace, **kw)
        # 重置 follower 积分状态（每个场景独立）
        follower = GimbalFollower()
        mj = os.path.join(fl.out, f"gimbal_follow_{name}_metrics.json")
        with open(mj, "w", encoding="utf-8") as f:
            json.dump(m.__dict__, f, ensure_ascii=False, indent=2)
        results[name] = m.__dict__
        fl.line(f"  {name}: p95={m.err_p95_deg}° max={m.err_max_deg}° "
                f"settle={m.settle_time_s}s overshoot={m.overshoot_pct}% passed={m.passed}")
        fl.event("gimbal_follow", **m.__dict__)
        detail = (f"settle={m.settle_time_s}s overshoot={m.overshoot_pct}%"
                  if name == "step" else f"p95={m.err_p95_deg}° max={m.err_max_deg}°")
        ok_all &= fl.check("gimbal_follow", f"{name} 指标通过", m.passed, detail)
    fl.event("stage_end", stage="gimbal_follow", ok=ok_all, results=results)
    return ok_all


def stage_ballistics(fl, args):
    fl.line("\n=== Stage 4: 弹道模拟仿真 + 逼真逐发记录（3/5/7 m × 30 发） ===")
    fl.event("stage_start", stage="ballistics_sim")
    # 瞄准散布 = 15 m 实弹实测（2026-12-17，20 发）：σ_yaw=0.327° / σ_pitch=0.391°
    sig_yaw, sig_pitch = 0.327, 0.391
    env = {"v0_sigma_mps": 0.05, "delay_sigma_s": 0.003,
           "aim_yaw_sigma_deg": sig_yaw, "aim_pitch_sigma_deg": sig_pitch,
           "wind_x_mps": 0.0, "wind_y_mps": 0.0}
    sim = BallisticsSim(env)
    ledger = os.path.join(fl.out, "ballistics_ledger.jsonl")
    if os.path.exists(ledger):
        os.remove(ledger)
    summaries = {}
    ok_all = True
    for dist in (3.0, 5.0, 7.0):
        recs, summ = sim.run_volley(n=30, distance=dist, seed=int(20261217 + dist * 10))
        sim.write_ledger(recs, ledger, append=True)
        summaries[f"{dist:.0f}m"] = summ
        fl.line(f"  {dist:.0f} m: mean={summ['miss_radius_mm']['mean']} mm "
                f"p95={summ['miss_radius_mm']['p95']} mm cep50={summ['miss_radius_mm']['cep50']} mm "
                f"v0σ={summ['v0_mps']['std']} delayσ={summ['launch_delay_s']['std']}")
        fl.event("ballistics_volley", **summ)
        # 判据按实测散布缩放：p95 < 3 × 距离 × tan(σ_max)（2D 正态 p95≈2.45σ，留 20% 余量）
        p95_bound = 3.0 * dist * 1000.0 * math.tan(math.radians(max(sig_yaw, sig_pitch)))
        ok_all &= fl.check("ballistics_sim", f"{dist:.0f} m 30 发统计生成",
                           summ["n"] == 30 and summ["miss_radius_mm"]["p95"] < p95_bound,
                           f"p95={summ['miss_radius_mm']['p95']} mm < {p95_bound:.0f} mm")
    summary_path = os.path.join(fl.out, "ballistics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    # 单发采样轨迹样例（可视化/复核）
    sample = sim.simulate_shot(5.0, 0.0, sim.predict(5.0)["pitch_deg"], rng=__import__("random").Random(7))
    with open(os.path.join(fl.out, "ballistics_sample_5m.json"), "w", encoding="utf-8") as f:
        json.dump(sample.to_dict(), f, ensure_ascii=False, indent=2)
    ok_all &= fl.check("ballistics_sim", "逐发台账落盘（90 条）",
                       os.path.exists(ledger) and sum(1 for _ in open(ledger)) == 90, ledger)
    fl.event("stage_end", stage="ballistics_sim", ok=ok_all)
    return ok_all


def _write_cfg_for_run(cfg, fl, out_sub, force_dry):
    c = json.loads(json.dumps(cfg))
    if force_dry:
        c.setdefault("camera", {})["driver"] = "synthetic"
        c.setdefault("detector", {})["backend"] = "threshold"
        c["detector"]["color"] = "red"
        c["serial"] = {"dry_run": True, "port": "", "baud": 115200}
    c["logging"] = {
        "health_every_s": 1.0, "trace_every": 5,
        "ballistics_ledger": os.path.join(out_sub, "ballistics_ledger.jsonl"),
        "events": os.path.join(out_sub, "events.jsonl"),
    }
    return c


def stage_dry_pipeline(fl, cfg, args):
    fl.line("\n=== Stage 5: dry 全链路（合成相机 + 虚拟 MCU，fire 关闭） ===")
    fl.event("stage_start", stage="dry_pipeline")
    sub = os.path.join(fl.out, "dry")
    os.makedirs(sub, exist_ok=True)
    c = _write_cfg_for_run(cfg, fl, sub, force_dry=True)
    c["trajectory"]["synthetic_inject"] = True
    p = Pipeline(c, fire=False, armed=False, log_path=os.path.join(sub, "trace.jsonl"))
    st = p.run(float(args.dry_seconds))
    fl.line(f"  stats: {json.dumps(st, ensure_ascii=False)}")
    fl.event("dry_pipeline", stats=st)
    ok = fl.check("dry_pipeline", "检测/跟踪/云台有输出", st["det"] > 0 and st["ticks"] > 0,
                  f"det={st['det']} ticks={st['ticks']}")
    ok &= fl.check("dry_pipeline", "fire 关闭时 0 发", st["shots"] == 0, str(st["shots"]))
    ok &= fl.check("dry_pipeline", "延迟分位已记录", st["latency_p95_ms"] >= st["latency_p50_ms"],
                   f"p50={st['latency_p50_ms']} p95={st['latency_p95_ms']} ms")
    evs = [json.loads(l) for l in open(os.path.join(sub, "events.jsonl"), encoding="utf-8") if l.strip()]
    ok &= fl.check("dry_pipeline", "事件日志含 startup/health/summary",
                   all(any(e["event"] == k for e in evs) for k in ("startup", "health", "summary")),
                   f"n={len(evs)}")
    # 带发射的 dry（虚拟 MCU + 弹道台账）
    sub2 = os.path.join(fl.out, "dry_fire")
    os.makedirs(sub2, exist_ok=True)
    c2 = _write_cfg_for_run(cfg, fl, sub2, force_dry=True)
    c2["trajectory"]["synthetic_inject"] = True
    p2 = Pipeline(c2, fire=True, armed=True, log_path=os.path.join(sub2, "trace.jsonl"))
    st2 = p2.run(float(args.dry_seconds) + 1.0)
    fl.line(f"  dry_fire stats: {json.dumps(st2, ensure_ascii=False)}")
    fl.event("dry_fire", stats=st2)
    ok &= fl.check("dry_fire", "虚拟 MCU 下发弹并确认 launch_ok",
                   st2["shots"] >= 1 and st2["launches"] == st2["shots"],
                   f"shots={st2['shots']} launches={st2['launches']}")
    led = os.path.join(sub2, "ballistics_ledger.jsonl")
    ok &= fl.check("dry_fire", "弹道台账每发一条", os.path.exists(led) and
                   sum(1 for _ in open(led)) == st2["shots"],
                   f"lines={sum(1 for _ in open(led)) if os.path.exists(led) else 0}")
    fl.event("stage_end", stage="dry_pipeline", ok=ok)
    return ok


def stage_onnx_bench(fl, cfg, args):
    fl.line("\n=== Stage 6: ONNX 推理延迟基准（n 帧） ===")
    fl.event("stage_start", stage="onnx_bench")
    det = cfg.get("detector", {})
    if det.get("backend") != "onnx":
        fl.line("  skip: detector.backend != onnx")
        fl.event("stage_end", stage="onnx_bench", ok=True, skipped=True)
        return True
    mp = det.get("model_path", "")
    if not os.path.isabs(mp):
        mp = os.path.normpath(os.path.join(PKG, mp))
    img_path = os.path.join(PKG, "tests", "assets", "onnx_smoke.jpg")
    if not (os.path.exists(mp) and os.path.exists(img_path)):
        fl.line(f"  skip: model or image missing ({mp})")
        fl.event("stage_end", stage="onnx_bench", ok=True, skipped=True)
        return True
    import cv2
    from autoaim.detector import OnnxDetector
    det_obj = OnnxDetector(mp, imgsz=det.get("imgsz", 640), conf=det.get("conf", 0.25),
                           iou=det.get("iou", 0.45), color=None, threads=det.get("threads", 0))
    img = cv2.imread(img_path)
    lat = []
    n_det = 0
    for _ in range(int(args.onnx_n)):
        t0 = time.perf_counter()
        ds = det_obj.detect(type("F", (), {"image": img, "stamp": time.time()})())
        lat.append((time.perf_counter() - t0) * 1000.0)
        n_det = len(ds)
    res = {"n": len(lat), "p50_ms": round(_pct(lat, 50), 2), "p95_ms": round(_pct(lat, 95), 2),
           "max_ms": round(max(lat), 2), "dets": n_det, "model_sha256": sha256_file(mp)[:16]}
    fl.line(f"  onnx latency: {res}")
    fl.event("onnx_bench", **res)
    ok = fl.check("onnx_bench", "p95 延迟已量化", res["p95_ms"] > 0, f"p50={res['p50_ms']} p95={res['p95_ms']} ms")
    fl.event("stage_end", stage="onnx_bench", ok=ok, **res)
    return ok


def stage_live(fl, cfg, args):
    fl.line("\n=== Stage 7: 实机链路（相机 + 真实串口） ===")
    fl.event("stage_start", stage="live")
    if not args.live:
        fl.line("  skip: 未加 --live（默认只跑离线/dry 阶段）")
        fl.event("stage_end", stage="live", ok=True, skipped=True)
        return True
    sub = os.path.join(fl.out, "live")
    os.makedirs(sub, exist_ok=True)
    c = _write_cfg_for_run(cfg, fl, sub, force_dry=False)
    fire = bool(args.fire and args.armed)
    if args.fire and not args.armed:
        fl.line("  --fire 需要同时 --armed 才会使能发射；本次按 fire=false 运行")
    if fire and not args.yes:
        fl.line("  --fire --armed 需要 --yes 确认（两人制/急停）；本次按 fire=false 运行")
        fire = False
    p = Pipeline(c, fire=fire, armed=bool(args.armed), log_path=os.path.join(sub, "trace.jsonl"))
    st = p.run(float(args.seconds))
    fl.line(f"  live stats: {json.dumps(st, ensure_ascii=False)}")
    fl.event("live_pipeline", stats=st, fire=fire, armed=bool(args.armed))
    ok = fl.check("live", "实机链路有检测输出", st["det"] > 0, f"det={st['det']}")
    ok &= fl.check("live", "延迟/时钟/丢帧指标已记录",
                   st["latency_p95_ms"] >= 0 and st["clock_rms_ms"] >= 0,
                   f"lat={st['latency_p50_ms']}/{st['latency_p95_ms']}ms clock_rms={st['clock_rms_ms']}ms")
    fl.event("stage_end", stage="live", ok=ok, stats=st)
    return ok


def write_report(fl, args, stage_ok):
    total = len(fl.checks)
    passed = sum(1 for c in fl.checks if c["ok"])
    ok = all(stage_ok.values()) and passed == total
    report = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "package": "autoaim_competition_fieldtest",
        "mode": {"live": bool(args.live), "fire": bool(args.fire), "armed": bool(args.armed),
                 "fast": bool(args.fast)},
        "ok": ok,
        "checks_total": total, "checks_passed": passed,
        "stages": stage_ok,
        "checks": fl.checks,
        "artifacts": sorted(os.listdir(fl.out)),
    }
    rp = os.path.join(fl.out, "report.json")
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    lines = [f"# 实机测试报告 {report['ts']}", "",
             f"- 结论：**{'PASS' if ok else 'FAIL'}**（{passed}/{total} 检查通过）",
             f"- 模式：live={args.live} fire={args.fire} armed={args.armed} fast={args.fast}", "",
             "## 阶段", ""]
    for k, v in stage_ok.items():
        lines.append(f"- {k}: {'PASS' if v else 'FAIL'}")
    lines += ["", "## 检查项", "", "| 阶段 | 检查 | 结果 | 详情 |", "|---|---|---|---|"]
    for c in fl.checks:
        d = c["detail"].replace("|", "/")[:120]
        lines.append(f"| {c['stage']} | {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {d} |")
    lines += ["", "## 产物", ""] + [f"- `{a}`" for a in sorted(os.listdir(fl.out))]
    md = os.path.join(fl.out, "report.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return ok, rp, md


def main(argv=None):
    ap = argparse.ArgumentParser("autoaim-field-test")
    ap.add_argument("--config", default=os.path.join(PKG, "config", "competition_live.yaml"))
    ap.add_argument("--out", default="")
    ap.add_argument("--seconds", type=float, default=5.0, help="live 阶段时长")
    ap.add_argument("--dry-seconds", type=float, default=2.0, help="dry 阶段时长")
    ap.add_argument("--onnx-n", type=int, default=20)
    ap.add_argument("--live", action="store_true", help="跑真实相机/串口阶段")
    ap.add_argument("--fire", action="store_true")
    ap.add_argument("--armed", action="store_true")
    ap.add_argument("--yes", action="store_true", help="确认实弹（两人制/急停已就位）")
    ap.add_argument("--fast", action="store_true", help="跳过 HIL 20 次注入")
    ap.add_argument("--skip-selftest", action="store_true")
    a = ap.parse_args(argv)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = a.out or os.path.join(PKG, "build", "fieldtest", ts)
    fl = FieldLog(out)
    fl.line(f"=== fieldtest start {ts} config={a.config} out={out} ===")
    try:
        cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    except Exception as e:
        fl.line(f"config load failed: {e}")
        fl.close()
        return 2
    fl.event("config", path=a.config, sections=sorted(cfg.keys()))
    stage_ok = {}
    stage_ok["preflight"] = stage_preflight(fl, cfg, a)
    stage_ok["selftest"] = True if a.skip_selftest else stage_selftest(fl, a)
    stage_ok["gimbal_follow"] = stage_gimbal(fl, a)
    stage_ok["ballistics_sim"] = stage_ballistics(fl, a)
    stage_ok["dry_pipeline"] = stage_dry_pipeline(fl, cfg, a)
    stage_ok["onnx_bench"] = stage_onnx_bench(fl, cfg, a)
    stage_ok["live"] = stage_live(fl, cfg, a)
    ok, rp, md = write_report(fl, a, stage_ok)
    fl.line(f"\n=== fieldtest {'PASS' if ok else 'FAIL'} → {rp} / {md} ===")
    fl.event("finish", ok=ok, report=rp)
    fl.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
