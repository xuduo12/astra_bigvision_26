#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联盟赛 42 mm 命中率闭环仿真 CLI（**纯软件 sim，不连相机/串口/网络**）。

示例
----
单场景（30 s，seed 0，读基线参考配置）::

    python3 tools/league_sim.py --scenario static_3m --seconds 30 --seed 0 \
        --json out/static_3m.json --csv out/static_3m.csv

大装甲 + manual pitch + 55 ms::

    python3 tools/league_sim.py --motion t1 --distance 3 --plate large \
        --pitch-mode manual --latency-ms 55 --seconds 30

矩阵（并行 4 进程，输出 JSON/CSV/markdown 报告）::

    python3 tools/league_sim.py --matrix baseline --seeds 0,1,2 --workers 4 \
        --json out/baseline.json --csv out/baseline.csv --report out/baseline.md

参数扫（逗号分隔多值，笛卡尔积）::

    python3 tools/league_sim.py --motion t1 --distance 3 --seconds 12 \
        --sweep exposure_ms=20,80 latency_ms=25,55

自检 + 端到端回放标定验证::

    python3 tools/league_sim.py --selfcheck
    python3 tools/league_sim.py --validate-e2e

所有输出都是 **sim** 值（纯软件仿真），不得当实弹数据引用。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)            # deploy/autoaim_competition
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)

from autoaim.league_sim import (  # noqa: E402
    ASSUMPTIONS, BASELINE_MOTIONS, BULLET_RADIUS_M, DEFAULT_CONTROL_CONFIG,
    DETECTION_CONDITIONS, EXPOSURE_PRESETS, MOTIONS, PLATE_NOTES, PLATE_SIZES,
    REFERENCE_DEFAULTS, ScenarioConfig, aggregate_csv, aggregate_markdown,
    aggregate_results, bottleneck_ranking, build_detection_model,
    detection_condition_validation, dispersion_selfcheck, fast_ball_accuracy,
    load_control_config, matrix_cells, pnp_roundtrip_selfcheck,
    replay_e2e_validation, run_cells, run_scenario, scenario_result_csv,
    single_shot_selfcheck,
)


def _parse_seeds(s: str):
    return tuple(int(x) for x in s.replace(" ", "").split(",") if x != "")


def _parse_floats(s: str):
    return tuple(float(x) for x in s.replace(" ", "").split(",") if x != "")


def _parse_levels(s: str):
    return tuple(x.strip() for x in (s or "").replace(" ", "").split(",") if x.strip())


def _controller_opts_from_args(a) -> dict:
    """CLI → controller_opts（目前只有 optimized 的 ablate；解析失败即报错）。"""
    items = tuple(x.strip().lower() for x in (a.ablate or "").replace(" ", "").split(",")
                  if x.strip())
    bad = [x for x in items if x not in ("o1", "o2", "o3", "o4", "o5")]
    if bad:
        raise SystemExit(f"--ablate 只接受 o1..o5，收到 {bad}")
    return {"ablate": list(items)}


def _parse_scenario(name: str):
    """``static_3m`` / ``spin100_5m`` / ``t1_3m_large`` → (motion, distance, plate)。"""
    parts = name.split("_")
    plate = "small"
    if parts and parts[-1] in PLATE_SIZES:
        plate = parts.pop()
    dist = None
    if parts and parts[-1].endswith("m"):
        try:
            dist = float(parts[-1][:-1])
            parts = parts[:-1]
        except ValueError:
            pass
    motion = "_".join(parts)
    return motion, dist, plate


def _add_scenario_args(ap):
    ap.add_argument("--scenario", default="", help="如 static_3m / t1_5m / spin100_3m_large")
    ap.add_argument("--motion", default="static", choices=MOTIONS)
    ap.add_argument("--distance", type=float, default=3.0, help="机器人中心距离 m")
    ap.add_argument("--azimuth", type=float, default=0.0, help="初始方位角 deg（0/±15）")
    ap.add_argument("--plate", default="small", choices=tuple(PLATE_SIZES))
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    # 相机/检测
    ap.add_argument("--exposure-ms", type=float, default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--latency-ms", type=float, default=None, help="推理延迟档 55/25/15")
    ap.add_argument("--mean-per-ms", type=float, default=None, help="画面均值/ms（补光 2.0，无补光 1.5）")
    ap.add_argument("--pnp-gimbal", default=None, choices=("proc", "exp"))
    ap.add_argument("--v-perp-mode", default=None, choices=("relative", "absolute"))
    # 云台/pitch
    ap.add_argument("--pitch-mode", default=None, choices=("auto", "manual"))
    ap.add_argument("--gimbal-model", default=None, choices=("ideal", "current"))
    ap.add_argument("--manual-sigma-deg", type=float, default=None)
    ap.add_argument("--manual-hold-sigma-deg", type=float, default=None)
    # 火控
    ap.add_argument("--gate-mode", default=None, choices=("hit_window", "firmware"))
    ap.add_argument("--predictor-lead-mode", default=None, choices=("tof", "full"))
    ap.add_argument("--fire-quantize-s", type=float, default=None)
    ap.add_argument("--controller", default=None, choices=("fire", "follow", "optimized"),
                    help="瞄准控制器：fire=基线火控链 / optimized=aim_optimized / follow=跟随对照")
    ap.add_argument("--ablate", default="",
                    help="关闭优化项（逗号分隔 o1,o2,o3,o4,o5；仅 --controller optimized 生效）")
    # 弹道散布
    ap.add_argument("--aim-sigma-yaw-deg", type=float, default=None)
    ap.add_argument("--aim-sigma-pitch-deg", type=float, default=None)
    ap.add_argument("--wind-x", type=float, default=None)
    ap.add_argument("--wind-y", type=float, default=None)
    # 目标参数
    ap.add_argument("--lane-m", type=float, default=None)
    ap.add_argument("--long-amp-m", type=float, default=None)
    ap.add_argument("--target-accel", type=float, default=None)
    ap.add_argument("--custom-spin-dps", type=float, default=None)
    ap.add_argument("--spin-plates", type=int, default=1, choices=(1, 4),
                    help="小陀螺装甲板数：1=既有单板（默认，结果逐位不变）/ 4=4 板 90° 等分 "
                         "（配合 spin_custom 或 --scenario spin4_540_3m；spin4_* 运动恒为 4 板）")
    # 其他
    ap.add_argument("--config", default=DEFAULT_CONTROL_CONFIG, help="control yaml 路径")
    ap.add_argument("--raw", action="store_true", help="打印完整逐发台账（默认只打印摘要）")


def _apply_overrides(scn: ScenarioConfig, a) -> ScenarioConfig:
    mapping = {
        "exposure_ms": a.exposure_ms, "fps": a.fps, "latency_ms": a.latency_ms,
        "mean_per_ms": a.mean_per_ms, "pnp_gimbal": a.pnp_gimbal,
        "v_perp_mode": a.v_perp_mode, "pitch_mode": a.pitch_mode,
        "gimbal_model": a.gimbal_model, "manual_sigma_deg": a.manual_sigma_deg,
        "manual_hold_sigma_deg": a.manual_hold_sigma_deg, "gate_mode": a.gate_mode,
        "predictor_lead_mode": a.predictor_lead_mode,
        "fire_quantize_s": a.fire_quantize_s,
        "aim_sigma_yaw_deg": a.aim_sigma_yaw_deg,
        "aim_sigma_pitch_deg": a.aim_sigma_pitch_deg,
        "wind_x_mps": a.wind_x, "wind_y_mps": a.wind_y,
        "lane_m": a.lane_m, "long_amp_m": a.long_amp_m,
        "target_accel_mps2": a.target_accel, "custom_spin_dps": a.custom_spin_dps,
        "plates": a.spin_plates if int(getattr(a, "spin_plates", 1)) != 1 else None,
    }
    kw = {k: v for k, v in mapping.items() if v is not None}
    return scn.with_(**kw) if kw else scn


def _summary(res: dict) -> dict:
    keys = ["cell", "controller", "motion", "distance_m", "plate", "seed", "duration_s",
            "plates", "omega_dps", "hit_plate_counts", "controller_detail",
            "shots", "hits_touch", "hits_strict", "hit_rate_touch", "hit_rate_strict",
            "ci95_touch", "cep50_mm", "cep90_mm", "shots_to_first_hit",
            "opportunity_util", "det_rate", "det_rate_inview", "in_fov_ratio",
            "visible_rate", "pose_rate", "mean_latency_ms", "mean_p_det", "mean_blur_px",
            "align_rate", "reacquires", "mean_tof_s", "failure_counts",
            "failure_fix_repairs", "wall_time_s",
            "predictor_lead_mode", "pnp_gimbal", "pitch_mode", "gate_mode"]
    out = {k: res.get(k) for k in keys if k in res}
    if "params" in res:
        for k in ("exposure_ms", "fps", "latency_ms", "v_perp_mode"):
            out[k] = res["params"].get(k)
    return out


def _print_human(res: dict):
    s = _summary(res)
    print("=" * 78)
    print(f"[sim] {s.get('cell')}  seed={s.get('seed')}  controller={s.get('controller')}")
    print(f"  靶面: {s.get('plate')} ({s.get('params', {}) if False else ''}"
          f"{PLATE_SIZES.get(s.get('plate'), ('?', '?'))[0]*1000:.1f}×"
          f"{PLATE_SIZES.get(s.get('plate'), ('?', '?'))[1]*1000:.1f} mm；"
          f"touch 膨胀 {BULLET_RADIUS_M*1000:.2f} mm)")
    print(f"  发数={s.get('shots')}  命中(touch)={s.get('hits_touch')}  "
          f"hit_rate_touch={s.get('hit_rate_touch')}  CI95={s.get('ci95_touch')}")
    print(f"  hit_strict={s.get('hit_rate_strict')}  CEP50={s.get('cep50_mm')} mm  "
          f"CEP90={s.get('cep90_mm')} mm  first_hit={s.get('shots_to_first_hit')}")
    print(f"  det_rate={s.get('det_rate')} (in_view {s.get('det_rate_inview')}, "
          f"fov {s.get('in_fov_ratio')})  pose_rate={s.get('pose_rate')}  "
          f"latency={s.get('mean_latency_ms')} ms  align={s.get('align_rate')}")
    print(f"  失败原因: {s.get('failure_counts')}   单因素可修复: {s.get('failure_fix_repairs')}")
    print(f"  引擎耗时: {s.get('wall_time_s')} s（30 s 场景目标 <2 s；所有数字 = sim）")
    print("=" * 78)


def _write_text(path: str, text: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _report_markdown(kind: str, cells, results, aggs,
                     json_path: str = "", csv_path: str = "",
                     report_path: str = "") -> str:
    det_prov = results[0].get("detection_model", {}) if results else {}
    plates = int(results[0].get("plates", 1)) if results else 1
    agg_keys = ("motion", "distance_m", "plate")
    if aggs and "plates" in aggs[0]:
        agg_keys = ("controller", "omega_dps", "plates", "distance_m", "plate")
    lines = [
        f"# 联盟赛命中率仿真矩阵（sim · {kind}）",
        "",
        "> **全部数字为纯软件仿真（sim），不是实弹命中率。**",
        "> 复算命令见文末；假设清单见 `docs/analysis/league/SIM_RESULTS.md`。",
        "",
        f"- 矩阵：`{kind}`；单元 {len(cells)} 个（{len(results)} 次场景运行）",
        f"- 检测模型：`{det_prov.get('source', '?')}`（fallback={det_prov.get('fallback')}）",
        f"- 参考配置：{json.dumps(REFERENCE_DEFAULTS, ensure_ascii=False)}",
        "",
        aggregate_markdown(aggs, keys=agg_keys, title=f"汇总（{kind}）", kind=kind),
        "",
        "## 瓶颈排序（按失弹归因汇总）",
        "",
    ]
    rows = bottleneck_ranking(results)
    lines.append("| 原因 | 失弹数 | 占比% | 单因素可修复 | 说明 |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['原因分类']} | {r['失弹数']} | {r['占失弹比例']} | "
                     f"{r['单因素可修复数']} | {r['说明']} |")
    lines += ["", "## 假设清单（仿真值解释边界）", ""]
    for s in ASSUMPTIONS:
        lines.append(f"- {s}")
    extra = f" --spin-plates {plates}" if kind == "spin4" else ""
    jp = json_path or f"out/{kind}.json"
    cp = csv_path or f"out/{kind}.csv"
    rp = report_path or f"out/{kind}.md"
    lines += ["", "## 复算", "", "```bash",
              f"python3 tools/league_sim.py --matrix {kind}{extra} --seeds 0,1,2 --workers 4 "
              f"--json {jp} --csv {cp} --report {rp}",
              "```", ""]
    return "\n".join(lines)


def _cmd_selfcheck(a) -> int:
    cfg = load_control_config(a.config)
    t0 = time.time()
    pnp = pnp_roundtrip_selfcheck(cfg)
    fb = fast_ball_accuracy(cfg)
    one = single_shot_selfcheck(cfg)
    disp = dispersion_selfcheck(cfg)
    det = detection_condition_validation(cfg)
    print("=== 仿真引擎自检（全部 sim） ===")
    print(f"[1a] 相机投影↔PnP 回路: ok={pnp['ok']} n={pnp['n']} "
          f"max|dyaw|={pnp['max_dyaw_deg']}° max|dpitch|={pnp['max_dpitch_deg']}° "
          f"max|ddist|={pnp['max_ddist_m']} m (判据 ≤0.05°/≤0.01 m)")
    print(f"[fast] 2D 弹道表 vs Ballistics: ok={fb['ok']} max|dpitch|={fb['max_dpitch_deg']}° "
          f"max|dflight|={fb['max_dflight_s']} s")
    print(f"[1b] 静止 3 m / 无延迟无噪声 单发必中: ok={one['ok']} shots={one['shots']} "
          f"hits={one['hits_touch']}")
    for c in disp["cases"]:
        print(f"[1c] {c['distance_m']:.0f} m 解析高斯: ok={c['ok']} "
              f"p_sim={c['p_touch_sim']:.4f} p_analytic={c['p_touch_analytic']:.4f} "
              f"(Δ={c['d_pp']}pp) σu={c['sigma_u_emp_mm']:.2f}/{c['sigma_u_pred_mm']:.2f} mm "
              f"σv={c['sigma_v_emp_mm']:.2f}/{c['sigma_v_pred_mm']:.2f} mm")
    print(f"[det] 4 组实测检测条件（在视场单帧 p_det，±8pp）: ok={det['ok']}")
    for c in det["cases"]:
        print(f"      {c['condition']:9s} blur_ratio={c['blur_ratio']:.4f} "
              f"p_model={c['p_det_model']:.4f} p_measured={c['p_det_measured']:.4f} "
              f"Δ={c['diff_pp']:+.1f}pp")
    ok = pnp["ok"] and fb["ok"] and one["ok"] and disp["ok"] and det["ok"]
    print(f"=== 自检 {'ALL PASS' if ok else 'FAILED'}（{time.time()-t0:.2f}s） ===")
    return 0 if ok else 1


def _cmd_validate_e2e(a) -> int:
    cfg = load_control_config(a.config)
    t0 = time.time()
    det = detection_condition_validation(cfg)
    e2e = replay_e2e_validation(cfg, seeds=_parse_seeds(a.seeds))
    print("=== 检测/延迟模型 4 组实测条件回放（全部 sim；只验趋势/量级） ===")
    print("\n[在视场单帧 p_det]")
    for c in det["cases"]:
        print(f"  {c['condition']:9s} model={c['p_det_model']:.3f} measured={c['p_det_measured']:.3f} "
              f"Δ={c['diff_pp']:+.1f}pp ok={c['ok']}")
    print("\n[端到端 det_rate 回放代理]")
    print("  cond       e2e_sim  e2e_measured  diff_pp  in_view_p_sim/measured  in_fov  ok")
    for row in e2e["rows"]:
        print(f"  {row['condition']:9s} {row['e2e_sim']:.3f}    {row['e2e_measured']:.3f}        "
              f"{row['diff_pp']:+6.1f}   {row['inview_p_sim']:.3f}/{row['inview_p_measured']:.3f}"
              f"           {row['in_fov_ratio_sim']:.3f}  {row['ok']}")
    print("  note:", e2e["note"])
    ok = det["ok"] and e2e["ok"]
    print(f"=== 回放验证 {'PASS' if ok else 'PARTIAL/FAIL'}（{time.time()-t0:.2f}s） ===")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="联盟赛 42mm 命中率闭环仿真（纯软件 sim；所有输出非实弹）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_scenario_args(ap)
    ap.add_argument("--json", default="", help="单场景/矩阵结果 JSON 输出路径")
    ap.add_argument("--csv", default="", help="矩阵汇总 CSV / 单场景逐发 CSV 输出路径")
    ap.add_argument("--report", default="", help="markdown 报告输出路径")
    ap.add_argument("--matrix", default="",
                    choices=("", "baseline", "gap", "opt", "gate", "lead", "ablation",
                             "spin4"))
    ap.add_argument("--seeds", default="0", help="矩阵 seeds，如 0,1,2")
    ap.add_argument("--motions", default="", help="矩阵运动子集（逗号分隔）")
    ap.add_argument("--distances", default="", help="矩阵距离子集，如 2,3,5,7")
    ap.add_argument("--plate-sizes", default="small,large", help="baseline 靶面档")
    ap.add_argument("--workers", type=int, default=1, help="并行进程数（≤4）")
    ap.add_argument("--levels", default="B0,B1,B2,B3,B4,B5",
                    help="ablation 矩阵档位（逗号分隔；Bcore=只开共用运动模型，诊断用）")
    ap.add_argument("--sweep", nargs="*", default=[], help="参数扫描 key=v1,v2,...")
    ap.add_argument("--selfcheck", action="store_true", help="跑 1a/1b/1c + 检测条件自检")
    ap.add_argument("--validate-e2e", action="store_true", help="4 组实测条件回放验证")
    a = ap.parse_args()

    if a.selfcheck:
        return _cmd_selfcheck(a)
    if a.validate_e2e:
        return _cmd_validate_e2e(a)

    cfg = load_control_config(a.config)
    controller_opts = _controller_opts_from_args(a)
    t0 = time.time()

    # ---------------- 矩阵 ----------------
    if a.matrix:
        seeds = _parse_seeds(a.seeds)
        motions = tuple(x for x in a.motions.replace(" ", "").split(",") if x) or None
        distances = _parse_floats(a.distances) if a.distances else None
        plates = tuple(x for x in a.plate_sizes.replace(" ", "").split(",") if x)
        cells = matrix_cells(a.matrix, seeds=seeds, duration_s=a.seconds,
                             motions=motions, distances=distances,
                             plate_sizes=plates if a.matrix in ("baseline", "ablation",
                                                                "spin4")
                             else ("small",),
                             levels=_parse_levels(a.levels) if a.matrix == "ablation" else None,
                             plates=int(a.spin_plates))
        print(f"[sim] 矩阵 {a.matrix}: {len(cells)} 个场景，workers={a.workers} ...", flush=True)
        results = run_cells(cells, workers=a.workers, cfg_path=a.config,
                            controller_kind=a.controller or "fire",
                            controller_opts=controller_opts)
        keys = ("motion", "distance_m", "plate")
        if a.matrix == "gap":
            keys = ("motion", "distance_m", "latency_setting_ms", "pitch_mode")
        elif a.matrix in ("gate", "lead"):
            keys = ("motion", "distance_m", "gate_mode" if a.matrix == "gate"
                    else "predictor_lead_mode")
        elif a.matrix == "opt":
            keys = ("motion", "distance_m", "mean_exposure_ms", "fps_setting",
                    "latency_setting_ms", "pitch_mode")
        elif a.matrix == "ablation":
            keys = ("level", "motion", "distance_m", "plate")
        elif a.matrix == "spin4":
            keys = ("controller", "omega_dps", "plates", "distance_m", "plate")
        # 结果里没有 latency_setting_ms / mean_exposure_ms 字段时用 params 补
        for r in results:
            p = r.get("params", {})
            r.setdefault("latency_setting_ms", p.get("latency_ms"))
            r.setdefault("mean_exposure_ms", p.get("exposure_ms"))
        aggs = aggregate_results(results, keys=keys)
        md = aggregate_markdown(aggs, keys=keys, title=f"{a.matrix} 矩阵汇总", kind=a.matrix)
        print(md)
        files = []
        if a.json:
            _write_text(a.json, json.dumps({"sim": True, "kind": a.matrix,
                                            "cells": len(cells), "seeds": list(seeds),
                                            "reference_defaults": REFERENCE_DEFAULTS,
                                            "aggregate": aggs, "results": results},
                                           ensure_ascii=False, indent=1))
            files.append(a.json)
        if a.csv:
            _write_text(a.csv, aggregate_csv(aggs, keys=keys))
            files.append(a.csv)
        if a.report:
            _write_text(a.report, _report_markdown(a.matrix, cells, results, aggs,
                                                    a.json, a.csv, a.report))
            files.append(a.report)
        print(f"\n[sim] 完成 {len(results)} 次运行，{time.time()-t0:.1f}s；输出: {files}")
        return 0

    # ---------------- 单场景（可 sweep）----------------
    motion, dist, plate = _parse_scenario(a.scenario) if a.scenario else (
        a.motion, a.distance, a.plate)
    if motion not in MOTIONS:
        ap.error(f"未知 motion {motion!r}；可选 {MOTIONS}")
    base = ScenarioConfig(motion=motion, distance_m=float(dist or a.distance),
                          plate=plate, azimuth_deg=float(a.azimuth),
                          duration_s=float(a.seconds), seed=int(a.seed))
    base = _apply_overrides(base, a)

    # --sweep 笛卡尔积
    sweep_kw = {}
    for item in a.sweep:
        if "=" not in item:
            ap.error(f"--sweep 需 key=v1,v2,...，收到 {item!r}")
        k, vs = item.split("=", 1)
        vals = []
        for v in vs.split(","):
            v = v.strip()
            if v == "":
                continue
            try:
                vals.append(float(v))
            except ValueError:
                vals.append(v)       # 字符串枚举参数
        sweep_kw[k] = vals
    combos = [{}]
    for k, vals in sweep_kw.items():
        if not hasattr(base, k):
            ap.error(f"--sweep 未知参数 {k!r}")
        combos = [dict(c, **{k: v}) for c in combos for v in vals]
    if len(combos) > 40:
        print(f"[sim] sweep 组合 {len(combos)} 个（>40，并行 {a.workers}）", flush=True)

    scens = [base.with_(**c) for c in combos]
    controller = a.controller or "fire"
    results = []
    for i, scn in enumerate(scens):
        r = run_scenario(scn, cfg, controller_kind=controller,
                         controller_opts=controller_opts)
        results.append(r)
        _print_human(r)
        if a.raw:
            print(json.dumps(r["shot_ledger"], ensure_ascii=False, indent=1))
    if len(results) > 1:
        # sweep 汇总表
        print("\n### sweep 汇总（sim）")
        print("| " + " | ".join(list(sweep_kw.keys()) + ["发数", "hit_touch", "det_rate", "CEP90"]) + " |")
        print("|" + "|".join(["---"] * (len(sweep_kw) + 4)) + "|")
        for scn, r in zip(scens, results):
            print("| " + " | ".join(
                [str(getattr(scn, k)) for k in sweep_kw] +
                [str(r["shots"]), f"{r['hit_rate_touch']:.3f}",
                 f"{r['det_rate']:.3f}", f"{r['cep90_mm']:.1f}"]) + " |")

    payload = {"sim": True, "assumptions": ASSUMPTIONS,
               "detection_model": results[0].get("detection_model"),
               "detection_model_params": results[0].get("detection_model_params"),
               "gimbal_provenance": results[0].get("gimbal_provenance"),
               "reference_defaults": REFERENCE_DEFAULTS,
               "results": results}
    files = []
    if a.json:
        _write_text(a.json, json.dumps(payload, ensure_ascii=False, indent=1))
        files.append(a.json)
    if a.csv:
        _write_text(a.csv, scenario_result_csv(results) if len(results) > 1
                    else scenario_result_csv(results))
        files.append(a.csv)
    if a.report:
        md = ["# 单场景仿真（sim）", "",
              "> 纯软件仿真（sim），不是实弹命中率。", ""]
        for r in results:
            s = _summary(r)
            md.append(f"## {s.get('cell')} seed={s.get('seed')}")
            md.append("```json")
            md.append(json.dumps(s, ensure_ascii=False, indent=1))
            md.append("```")
        _write_text(a.report, "\n".join(md) + "\n")
        files.append(a.report)
    print(f"[sim] 完成 {len(results)} 个场景，{time.time()-t0:.2f}s；输出: {files}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())