#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联盟赛 42 mm 命中率仿真引擎单测（spec §10 验收 1/2/3/4 + 端到端回放标定）。

覆盖：
1) 1a 相机投影↔PnP 无噪声回路（±0.05° / ±1 cm）
2) 1b 静止 3 m / pitch 精确补偿 / 无延迟无噪声 → 单发必中
3) 1c 解析高斯自检（落点 σ 与输入角噪声一致、命中率 vs 解析式 ≤3 pp）
4) fast 2D 弹道表 vs Ballistics 数值一致（Predictor 每 tick 用的表）
5) 静止 3 m / auto / 25 ms：小装甲 hit_touch ≥85%；大装甲同样 ≥85%（7 m 大装甲更高）
6) manual pitch 命中率比 auto 低 ≥15 个百分点（8 seeds 摊掉“操作手单次设定误差”的方差）
7) 同 seed 同参数两次运行逐位一致（确定性）
8) 单场景 30 s 仿真 < 2 s
9) 检测模型 4 组实测条件（在视场单帧 p_det）在 ±8 pp 内
10) 端到端回放验证：4 组实测条件的 det_rate 量级（static/highfps/balanced/dynamic），
    且不允许“过高”（>85%）——防止把“看不到/失锁”压进 p_det 造成虚高。
11) 矩阵工具冒烟（单进程 + fork 多进程路径、汇总/CSV/markdown）
12) CLI 冒烟（tools/league_sim.py 单场景 --json）

写法与 tests/test_all.py 一致：每条 [PASS]/[FAIL]，失败退出非零，可独立运行：
    python3 tests/test_league_sim.py
所有数字都是 **sim**（纯软件仿真），不是实弹数据。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)              # deploy/autoaim_competition
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog                                        # noqa: E402
from autoaim.league_sim import (                                # noqa: E402
    ASSUMPTIONS, EXPOSURE_PRESETS, PLATE_SIZES, REFERENCE_DEFAULTS, ScenarioConfig,
    aggregate_csv, aggregate_markdown, aggregate_results, detection_condition_validation,
    dispersion_selfcheck, fast_ball_accuracy, hit_test_any_plate, hit_test_move_plate,
    integrate_projectile, load_control_config, make_motion, matrix_cells,
    pnp_roundtrip_selfcheck, project_world_points, replay_e2e_validation, run_cells,
    run_scenario, single_shot_selfcheck,
)

LOG = None
TMP_DIRS = []


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def _tmpdir():
    d = tempfile.mkdtemp(prefix="league_sim_test_")
    TMP_DIRS.append(d)
    return d


def _baseline_cfg(**kw):
    """baseline 参考配置（20ms@50fps / 25ms / auto / exp PnP / tof lead / hit_window）。"""
    p = dict(duration_s=30.0, seed=0, plate="small")
    p.update(REFERENCE_DEFAULTS)
    p.update(kw)
    return ScenarioConfig(**p)


# ---------------------------------------------------------------------------
# 1a/1b/1c + 数值自检
# ---------------------------------------------------------------------------
def test_pnp_roundtrip():
    cfg = load_control_config()
    for plate in ("small", "large"):
        r = pnp_roundtrip_selfcheck(cfg, plate=plate)
        check(f"1a PnP 回路[{plate}] 48 组真值位姿 ±0.05°/±1cm",
              r["ok"], f"n={r['n']} max|dyaw|={r['max_dyaw_deg']:.5f}° "
                       f"max|dpitch|={r['max_dpitch_deg']:.5f}° "
                       f"max|ddist|={r['max_ddist_m']:.2e} m")


def test_fast_ball():
    r = fast_ball_accuracy()
    check("fast 2D 弹道表 vs Ballistics（≤0.01°/≤0.5ms）", r["ok"],
          f"max|dpitch|={r['max_dpitch_deg']:.6f}° max|dflight|={r['max_dflight_s']:.2e} s")


def test_single_shot():
    r = single_shot_selfcheck()
    first = r.get("first_shot") or {}
    impact = first.get("impact", {})
    check("1b 静止3m/无延迟/无噪声 → 首发必中", r["ok"],
          f"shots={r['shots']} hits={r['hits_touch']} "
          f"first_impact(u,v)=({impact.get('u_mm')},{impact.get('v_mm')})mm")


def test_dispersion():
    r = dispersion_selfcheck()
    for c in r["cases"]:
        check(f"1c 解析高斯 {c['distance_m']:.0f}m |Δp|≤3pp 且 σ 偏差≤5%", c["ok"],
              f"p_sim={c['p_touch_sim']:.4f} p_analytic={c['p_touch_analytic']:.4f} "
              f"Δ={c['d_pp']}pp σu={c['sigma_u_emp_mm']:.2f}/{c['sigma_u_pred_mm']:.2f}mm "
              f"σv={c['sigma_v_emp_mm']:.2f}/{c['sigma_v_pred_mm']:.2f}mm")


def test_detection_conditions():
    r = detection_condition_validation()
    check("检测模型 4 组实测条件在视场 p_det（±8pp）", r["ok"],
          "; ".join(f"{c['condition']}:{c['p_det_model']:.3f}/{c['p_det_measured']:.3f}"
                    f"({c['diff_pp']:+.1f}pp)" for c in r["cases"]))


# ---------------------------------------------------------------------------
# 验收：静止 3 m auto ≥85%、manual 明显更低
# ---------------------------------------------------------------------------
def test_static_3m_auto():
    outs = {}
    for plate in ("small", "large"):
        r = run_scenario(_baseline_cfg(plate=plate))
        outs[plate] = r
        check(f"静止3m/auto/25ms/20ms曝光 [{plate}] hit_touch≥85%",
              r["hit_rate_touch"] >= 0.85,
              f"shots={r['shots']} hits={r['hits_touch']} "
              f"rate={r['hit_rate_touch']:.3f} CI95={r['ci95_touch']} "
              f"det_rate={r['det_rate']:.3f}")
    # 7 m 大装甲应明显优于小装甲（模型/命中判据的靶面尺度检查）
    small7 = run_scenario(_baseline_cfg(distance_m=7.0, plate="small"))
    large7 = run_scenario(_baseline_cfg(distance_m=7.0, plate="large"))
    check("7m 静止 大装甲 hit_touch ≥ 小装甲（靶面尺度生效）",
          large7["hit_rate_touch"] >= small7["hit_rate_touch"] - 0.02,
          f"large={large7['hit_rate_touch']:.3f} small={small7['hit_rate_touch']:.3f}")


def test_manual_pitch_gap():
    """manual pitch vs auto：8 seeds 摊掉操作手“单次 hold 设定误差”的 session 方差。"""
    common = dict(motion="static", distance_m=3.0, duration_s=30.0, plate="small",
                  exposure_ms=80.0, fps=25.0, latency_ms=25.0, pnp_gimbal="exp")
    auto, manual = [], []
    for seed in range(8):
        auto.append(run_scenario(ScenarioConfig(seed=seed, pitch_mode="auto", **common))
                    ["hit_rate_touch"])
        manual.append(run_scenario(ScenarioConfig(seed=seed, pitch_mode="manual", **common))
                      ["hit_rate_touch"])
    a = sum(auto) / len(auto)
    m = sum(manual) / len(manual)
    check("manual pitch 比 auto 低 ≥15 个百分点（8 seeds 均值）", (a - m) >= 0.15,
          f"auto={a:.3f} manual={m:.3f} gap={100*(a-m):.1f}pp "
          f"auto={[round(x,2) for x in auto]} manual={[round(x,2) for x in manual]}")


# ---------------------------------------------------------------------------
# 确定性 / 性能
# ---------------------------------------------------------------------------
def test_determinism():
    scn = _baseline_cfg(motion="t1", distance_m=3.0, duration_s=8.0, seed=7)
    a = run_scenario(scn)
    b = run_scenario(scn)
    for r in (a, b):
        r.pop("wall_time_s", None)
    ja = json.dumps(a, sort_keys=True, ensure_ascii=False)
    jb = json.dumps(b, sort_keys=True, ensure_ascii=False)
    check("同 seed 两次运行结果逐位一致", ja == jb,
          f"len(json)={len(ja)} shots={a['shots']} rate={a['hit_rate_touch']}")


def test_scenario_speed():
    scn = _baseline_cfg(motion="static", distance_m=3.0, seed=0)
    t0 = time.perf_counter()
    r = run_scenario(scn)
    dt = time.perf_counter() - t0
    check("单场景 30 s 仿真 < 2 s", dt < 2.0, f"{dt:.2f}s（engine={r['wall_time_s']}s）")


# ---------------------------------------------------------------------------
# 端到端回放验证（4 组实测条件；只验趋势/量级）
# ---------------------------------------------------------------------------
def test_replay_e2e():
    r = replay_e2e_validation(seeds=(0, 1))
    for row in r["rows"]:
        check(f"回放[{row['condition']}] e2e 量级（±{row['tol_pp']:.0f}pp）", row["ok"],
              f"proxy={row['proxy']} e2e_sim={row['e2e_sim']:.3f} "
              f"measured={row['e2e_measured']:.3f} Δ={row['diff_pp']:+.1f}pp "
              f"in_fov={row['in_fov_ratio_sim']:.3f}")
    hi = [row for row in r["rows"] if row["condition"] in ("highfps", "balanced", "dynamic")]
    check("端到端回放：动态档 e2e 不得 >85%（防“看不到/失锁”损失被漏建模）",
          all(row["e2e_sim"] <= 0.85 for row in hi),
          ", ".join(f"{row['condition']}={row['e2e_sim']:.3f}" for row in hi))


# ---------------------------------------------------------------------------
# 矩阵/聚合/CLI 冒烟
# ---------------------------------------------------------------------------
def test_matrix_smoke():
    cells = matrix_cells("baseline", seeds=(0,), motions=("static", "t1"),
                         distances=(3.0,), plate_sizes=("small", "large"))
    check("矩阵生成 baseline 子集 4 单元", len(cells) == 4, f"{[c['label'] for c in cells]}")
    res = run_cells(cells, workers=1)
    check("矩阵串行执行 + label 附加", len(res) == 4 and all("cell_label" in x for x in res),
          f"labels={[x['cell_label'] for x in res]}")
    aggs = aggregate_results(res, keys=("motion", "distance_m", "plate"))
    md = aggregate_markdown(aggs, keys=("motion", "distance_m", "plate"), title="t")
    csv = aggregate_csv(aggs, keys=("motion", "distance_m", "plate"))
    check("汇总行数/CSV/markdown", len(aggs) == 4 and "hit_rate_touch_pooled" in csv
          and "sim" in md, f"rows={len(aggs)}")
    # fork 多进程路径（2 进程）
    res2 = run_cells(cells[:2], workers=2)
    check("矩阵并行执行（fork, 2 进程）", len(res2) == 2 and all("cell_label" in x for x in res2))


def test_cli_smoke():
    d = _tmpdir()
    out = os.path.join(d, "static_3m.json")
    cmd = [sys.executable, os.path.join(ROOT, "tools", "league_sim.py"),
           "--scenario", "static_3m", "--seconds", "2", "--seed", "0",
           "--json", out]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    ok = p.returncode == 0 and os.path.exists(out)
    payload = {}
    if ok:
        try:
            payload = json.load(open(out, encoding="utf-8"))
        except Exception as exc:                     # pragma: no cover
            ok = False
            p.stderr += f"\njson load failed: {exc}"
    check("CLI: --scenario static_3m --seconds 2 --json", ok,
          f"rc={p.returncode} scenarios={len(payload.get('results', []))} "
          f"stderr={p.stderr.strip()[:200]}")
    if ok:
        res = payload["results"][0]
        check("CLI JSON 带 sim 标记与核心指标",
              payload.get("sim") is True and "hit_rate_touch" in res
              and "det_rate_inview" in res and "failure_counts" in res,
              f"scenario={res.get('cell')}")


# ---------------------------------------------------------------------------
# LEAGUE_SPIN4_SPEC：4 板小陀螺（plates=4，opt-in；默认单板逐位不变）
# ---------------------------------------------------------------------------
def test_spin4_world_model():
    from autoaim import league_sim as LS
    from autoaim.league_sim import LeagueSimulator

    # 1) 参数校验 & 单板默认 key 不出现（逐位不变的接口面）
    try:
        ScenarioConfig(plates=5)
        raised = False
    except ValueError:
        raised = True
    check("spin4 参数校验：plates=5 拒绝（1|2|3|4）", raised)
    check("spin4 to_dict：默认单板不写 plates 键、4 板写 plates=4",
          "plates" not in ScenarioConfig(motion="static").to_dict()
          and ScenarioConfig(motion="spin4_540", plates=4).to_dict().get("plates") == 4)

    # 2) 4 板几何：90° 等分、板心 = C + R·n、法向径向向外
    scn = ScenarioConfig(motion="spin4_540", distance_m=5.0, plate="small", seed=0,
                         duration_s=1.0, plates=4)
    sim = LeagueSimulator(scn)
    m = make_motion(scn, sim.rng_motion)
    check("spin4 运动：4 块板 90° 等分 (0/90/180/270)",
          len(m.plate_offsets_deg) == 4
          and tuple(round(x, 6) for x in m.plate_offsets_deg) == (0.0, 90.0, 180.0, 270.0),
          str(m.plate_offsets_deg))
    max_off = 0.0
    min_radial = 1.0
    for t in (0.0, 0.13, 0.29, 0.47, 0.71):
        st = m.state(t)
        for pl in st.plates:
            rel = pl.center[:2] - np.array([m.x0, m.y0])
            nr = float(np.linalg.norm(rel))
            max_off = max(max_off, abs(nr - 0.35))
            min_radial = min(min_radial, float(rel[:2] @ pl.normal[:2]) / max(nr, 1e-9))
    check("spin4 几何：板心绕中心 R=0.35 m、法向径向向外",
          len(m.state(0.0).plates) == 4 and max_off < 1e-6 and min_radial > 0.999,
          f"max|r-R|={max_off:.2e} min_radial={min_radial:.6f}")

    # 3) 可见性：任一时刻 4 块板中必有一块最正对（最大 dot ≥ cos45°），plate_index_at 取最大
    ok_vis = True
    min_dot = 2.0
    for i in range(20):
        t = 0.037 * i
        st = m.state(t)
        dots = []
        for pl in st.plates:
            d = np.array([-pl.center[0], -pl.center[1]], float)
            d = d / max(1e-9, float(np.linalg.norm(d)))
            dots.append(float(pl.normal[:2] @ d))
        min_dot = min(min_dot, max(dots))
        if m.plate_index_at(t) != int(np.argmax(dots)):
            ok_vis = False
    check("spin4 可见性：最大正对 dot≥cos45° 且 plate_index_at 取最大者",
          ok_vis and min_dot >= math.cos(math.radians(45.0)) - 1e-6,
          f"min_max_dot={min_dot:.4f}")

    # 4) 验收 3：4 板下任何时刻至少一块整板在视场（相机对准靶机中心 + 弹道抬角）
    #    12 m/s 实弹：7 m 需抬角 14.6°，超过 640×640 ROI 垂直半视场 ~13.8°，目标会出视场；
    #    重装测试/比赛用 2–5 m（3/3.8 m），故在 2–5 m 范围验收。
    worst = 1.0
    for motion in ("spin4_360", "spin4_540", "spin4_900"):
        for dist in (2.0, 3.0, 5.0):
            for plate in ("small", "large"):
                sc = ScenarioConfig(motion=motion, distance_m=dist, plate=plate, seed=0,
                                    duration_s=1.0, plates=4)
                sd = LeagueSimulator(sc)
                mv = make_motion(sc, sd.rng_motion)
                pitch0 = (sd.fast_ball.solve(dist).pitch_deg
                          + math.degrees(math.atan2(0.30 - 0.35, dist)))
                sd.state = LS.GimbalState(valid=True, yaw_deg=0.0, pitch_deg=pitch0,
                                          status=1, fault=0, stamp=0.0, t_recv=0.0)
                n_ok = 0
                n_all = 30
                for i in range(n_all):
                    t = i / 30.0
                    st = mv.state(t)
                    any_fov = False
                    for pl in st.plates:
                        d = np.array([-pl.center[0], -pl.center[1]], float)
                        if float(pl.normal[:2] @ (d / np.linalg.norm(d))) <= 0.2:
                            continue
                        corners = sd._plate_corners(pl)
                        px = project_world_points(corners, sd.pivot, sd.state.yaw_deg,
                                                  sd.state.pitch_deg, sd.intr, sd.ext_r,
                                                  sd.ext_t)
                        if sd._in_fov(px):
                            any_fov = True
                            break
                    n_ok += 1 if any_fov else 0
                worst = min(worst, n_ok / n_all)
    check("spin4 验收3：几何在视场率（对中心瞄准）≥0.8（18 组合 2–5 m min=%.3f）" % worst,
          worst >= 0.8, f"worst={worst:.3f}")

    # 5) 单板路径 hit_test_any_plate 等价 hit_test_move_plate（逐位不变接口）
    sc1 = ScenarioConfig(motion="spin100", distance_m=3.0, plate="large", seed=0,
                         duration_s=1.0)
    sd1 = LeagueSimulator(sc1)
    mv1 = make_motion(sc1, sd1.rng_motion)
    idx = mv1.plate_index_at(0.5) or 0
    ts, pos, vel = integrate_projectile(0.5, sd1.launch_pos, 0.0, 0.5, sd1.ball.v0,
                                        sd1.wind, sd1.ball.k, sd1.ball.g, max_flight=0.5)
    h1 = hit_test_any_plate(mv1, idx, ts, pos, vel, sd1.armor_w, sd1.armor_h)
    h0 = hit_test_move_plate(mv1, idx, ts, pos, vel, sd1.armor_w, sd1.armor_h)

    def _same(a, b):
        if set(a.keys()) != set(b.keys()):
            return False, f"keys {sorted(a)} vs {sorted(b)}"
        for k in a:
            va, vb = a[k], b[k]
            if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
                if not np.array_equal(np.asarray(va), np.asarray(vb)):
                    return False, f"{k} array differs"
            else:
                try:
                    ne = (va != vb)
                except Exception:
                    return False, f"{k} incomparable"
                if isinstance(ne, np.ndarray):
                    if bool(np.any(ne)):
                        return False, f"{k} differs"
                elif bool(ne):
                    return False, f"{k} differs"
        return True, ""

    same, why = _same(h1, h0)
    check("spin 单板：hit_test_any_plate 与 hit_test_move_plate 等价",
          same, f"diff={why} crossed={h1.get('crossed')}")


def test_spin4_hit_and_phase():
    from autoaim import league_sim as LS
    from autoaim.aim_optimized import OptParams, PlatePhaseEstimator

    # 1) 高转速/远距离多次穿板：7 m / 900°/s 理想瞄准必须判命中（any_crossing，平面多次扫过弹道）
    scn = ScenarioConfig(motion="spin4_900", distance_m=7.0, plate="large", seed=0,
                         duration_s=1.2, plates=4)
    sim = LS.LeagueSimulator(scn)
    m = make_motion(scn, sim.rng_motion)
    t_fire = 1.0
    idx = m.plate_index_at(t_fire)
    iy, ip = sim._solve_ideal_dir(m, idx, t_fire, max_flight=0.8)
    ts, pos, vel = integrate_projectile(t_fire, sim.launch_pos, iy, ip, sim.ball.v0,
                                        sim.wind, sim.ball.k, sim.ball.g, max_flight=0.8)
    h = hit_test_any_plate(m, idx, ts, pos, vel, sim.armor_w, sim.armor_h)
    check("spin4 命中判定：7m/900°/s 理想瞄准 hit_touch=True（多板多次穿板）",
          bool(h["hit_touch"]) and "plate_hit_index" in h,
          f"hit={h['hit_touch']} u={h.get('u_mm', 0):.1f} v={h.get('v_mm', 0):.1f}")

    # 2) 多板带板号标签相位拟合：ω 符号可辨识、圆心/相位与真值一致
    scn5 = ScenarioConfig(motion="spin4_540", distance_m=5.0, plate="small", seed=0,
                          duration_s=1.0, plates=4)
    sim5 = LS.LeagueSimulator(scn5)
    m5 = make_motion(scn5, sim5.rng_motion)
    est = PlatePhaseEstimator(OptParams(), n_plates=4)
    est.pivot_z = 0.35
    est.cam_offset = 0.10
    for i in range(45):
        t = 0.02 * i
        st = m5.state(t)
        k = m5.plate_index_at(t)
        if k is None:
            continue
        pl = st.plates[k]
        rel = pl.center - np.array([0.0, 0.0, 0.35])
        dh = max(0.5, math.hypot(rel[0], rel[1]))
        yaw = math.degrees(math.atan2(-rel[0], rel[1]))
        pitch = math.degrees(math.atan2(rel[2], dh))
        dist = max(0.5, float(np.linalg.norm(rel)) - 0.10)
        est.add(t, yaw, pitch, dist, float(pl.center[2]), int(k),
                pos=pl.center.copy(), now=t)
    ok_fit = est.fit(0.9)
    e = est.est
    check("spin4 相位拟合（带板号）：ω≈+540°/s、圆心≈(0,5)、残差小",
          bool(ok_fit) and abs(e.omega_dps - 540.0) <= 10.0
          and abs(e.cx) <= 0.08 and abs(e.cy - 5.0) <= 0.10 and e.resid_deg <= 0.35,
          f"ok={ok_fit} c=({e.cx:.3f},{e.cy:.3f}) ω={e.omega_dps:.1f} resid={e.resid_deg:.3f}°")
    # 候选板预测 vs 真值（t=1.0）
    st1 = m5.state(1.0)
    max_err = 0.0
    for k, c, _n in e.candidates_at(1.0):
        max_err = max(max_err, float(np.linalg.norm(c - st1.plates[k].center)))
    check("spin4 相位候选：4 块板预测位置与真值偏差 ≤0.05 m",
          bool(ok_fit) and max_err <= 0.05, f"max_err={max_err:.4f} m")


def test_spin4_run_and_cli():
    # 1) 闭环运行：优化控制器锁相 → 持续发弹且命中；基线 fire 明显更差
    scn = ScenarioConfig(motion="spin4_540", distance_m=5.0, plate="small", seed=0,
                         duration_s=10.0, plates=4)
    ro = run_scenario(scn, None, "optimized", {})
    rf = run_scenario(scn, None, "fire", {})
    sum_hp = sum(int(v) for v in (ro.get("hit_plate_counts") or {}).values())
    check("spin4 闭环 optimized：5m/540°/s 小装甲 shots≥8、hit≥0.6、fov≥0.8",
          ro["shots"] >= 8 and ro["hit_rate_touch"] >= 0.6 and ro["in_fov_ratio"] >= 0.8,
          f"shots={ro['shots']} hit={ro['hit_rate_touch']:.3f} fov={ro['in_fov_ratio']:.3f} "
          f"fail={ro['failure_counts']}")
    check("spin4 结果字段：plates/det_per_frame/hit_plate_counts、det_rate 帧口径≤1",
          ro.get("plates") == 4 and "det_per_frame" in ro and "hit_plate_counts" in ro
          and ro["det_rate"] <= 1.0 and sum_hp == ro["hits_touch"],
          f"det_rate={ro['det_rate']:.3f} det_per_frame={ro['det_per_frame']:.3f} "
          f"hit_plate_counts={ro.get('hit_plate_counts')}")
    check("spin4 基线 fire 对照：optimized 命中率高于 fire",
          ro["hit_rate_touch"] > rf["hit_rate_touch"] + 0.3,
          f"fire shots={rf['shots']} hit={rf['hit_rate_touch']:.3f}; "
          f"opt hit={ro['hit_rate_touch']:.3f}")

    # 2) 同 seed 逐位一致（4 板）
    scn_d = ScenarioConfig(motion="spin4_900", distance_m=7.0, plate="large", seed=1,
                           duration_s=4.0, plates=4)
    a = run_scenario(scn_d, None, "optimized", {})
    b = run_scenario(scn_d, None, "optimized", {})
    a.pop("wall_time_s", None)
    b.pop("wall_time_s", None)
    check("spin4 确定性：同 seed 两次运行逐位一致",
          json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True),
          f"shots={a['shots']} hit={a['hit_rate_touch']:.3f}")

    # 3) 矩阵单元：spin4 plates=4 → 24 组合×2 控制器=48；plates=1 → 同转速单板对照
    c4 = matrix_cells("spin4", seeds=(0,), plates=4)
    c1 = matrix_cells("spin4", seeds=(0,), plates=1)
    ok_c4 = (len(c4) == 48 and all(c.get("plates") == 4 and c["scn"].get("plates") == 4
                                   and c["controller"] in ("fire", "optimized") for c in c4))
    ok_c1 = (len(c1) == 48 and all(c.get("plates") == 1 and c["scn"]["motion"] == "spin_custom"
                                   and "plates" not in c["scn"] for c in c1))
    check("spin4 矩阵单元：48 单元（ω×距×板×2 控制器），plates=1 对照走 spin_custom 单板",
          ok_c4 and ok_c1, f"plates4={len(c4)} plates1={len(c1)}")

    # 4) CLI 冒烟：单场景（--motion spin4_540 --spin-plates 4）与矩阵（--matrix spin4）
    d = _tmpdir()
    out_sc = os.path.join(d, "spin4_540_5m.json")
    cmd = [sys.executable, os.path.join(ROOT, "tools", "league_sim.py"),
           "--motion", "spin4_540", "--distance", "5", "--plate", "small",
           "--controller", "optimized", "--spin-plates", "4", "--seconds", "3",
           "--seed", "0", "--json", out_sc]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
    ok_cli = p.returncode == 0 and os.path.exists(out_sc)
    res_sc = {}
    if ok_cli:
        try:
            payload = json.load(open(out_sc, encoding="utf-8"))
            res_sc = payload["results"][0]
        except Exception as exc:                    # pragma: no cover
            ok_cli = False
            p.stderr += f"\njson load failed: {exc}"
    check("CLI: --motion spin4_540 --spin-plates 4 单场景",
          ok_cli and res_sc.get("plates") == 4 and "det_per_frame" in res_sc,
          f"rc={p.returncode} shots={res_sc.get('shots')} "
          f"stderr={p.stderr.strip()[:160]}")

    out_mx = os.path.join(d, "spin4_mx.json")
    out_md = os.path.join(d, "spin4_mx.md")
    cmd2 = [sys.executable, os.path.join(ROOT, "tools", "league_sim.py"),
            "--matrix", "spin4", "--spin-plates", "4", "--seeds", "0", "--seconds", "1",
            "--workers", "1", "--json", out_mx, "--report", out_md]
    p2 = subprocess.run(cmd2, cwd=ROOT, capture_output=True, text=True, timeout=240)
    ok_mx = p2.returncode == 0 and os.path.exists(out_mx) and os.path.exists(out_md)
    mx = {}
    md = ""
    if ok_mx:
        try:
            mx = json.load(open(out_mx, encoding="utf-8"))
            md = open(out_md, encoding="utf-8").read()
        except Exception as exc:                    # pragma: no cover
            ok_mx = False
            p2.stderr += f"\nload failed: {exc}"
    check("CLI: --matrix spin4 --spin-plates 4（48 单元、报告含 controller/ω/plates 列）",
          ok_mx and mx.get("cells") == 48 and len(mx.get("results", [])) == 48
          and "| controller | omega_dps | plates |" in md,
          f"rc={p2.returncode} cells={mx.get('cells')} stderr={p2.stderr.strip()[:160]}")


def main():
    global LOG
    LOG = TestLog("test_league_sim")
    LOG.line("注：本文件所有数值均为 sim（纯软件仿真），不是实弹命中率。")
    try:
        test_pnp_roundtrip()
        test_fast_ball()
        test_single_shot()
        test_dispersion()
        test_detection_conditions()
        test_static_3m_auto()
        test_manual_pitch_gap()
        test_determinism()
        test_scenario_speed()
        test_replay_e2e()
        test_matrix_smoke()
        test_cli_smoke()
        test_spin4_world_model()
        test_spin4_hit_and_phase()
        test_spin4_run_and_cli()
    finally:
        for d in TMP_DIRS:
            shutil.rmtree(d, ignore_errors=True)
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())