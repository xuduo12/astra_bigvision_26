#!/usr/bin/env python3
"""逼真弹道模拟与记录判据：物理阻力 k、30 发散布、风偏、逐发 JSONL 台账、命中三态。"""
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog
from autoaim.ballistics import Ballistics
from autoaim.ballistics_sim import (BallisticsSim, DEFAULT_ENV, drag_k, load_ledger,
                                    summarize, record_from_pipeline)
from autoaim.trajectory import classify_hit, summarize_hits

LOG = None


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def main():
    global LOG
    LOG = TestLog("test_ballistics_realistic")
    # 1. 物理阻力系数与旧标定常数一致
    k = drag_k(1.225, 0.22516, 0.0425, 0.0445)
    check("物理 k = 0.5ρCdA/m ≈ 0.0043965", abs(k - 0.0043965) / 0.0043965 < 0.002,
          f"k={k:.7f} 旧=0.0043965")
    b = Ballistics.from_physics(16.0, launch_delay_s=0.165, pre_fire_s=0.122)
    tr = b.solve(7.0)
    check("from_physics 7 m 抬角/飞行与旧模型一致",
          7.4 < tr.pitch_deg < 8.4 and 0.43 < tr.flight_s < 0.47,
          f"pitch={tr.pitch_deg:.4f}° flight={tr.flight_s:.5f}s")
    check("弹道输出含落速/顶点", tr.impact_speed_mps > 0 and tr.apex_m > 0,
          f"v_end={tr.impact_speed_mps:.2f} apex={tr.apex_m:.2f}")
    pts = b.sample_trajectory(7.0, n=16)
    check("轨迹采样 16 点且 x 单调到 7 m",
          len(pts) == 16 and pts[0][1] == 0.0 and abs(pts[-1][1] - 7.0) < 0.05,
          f"n={len(pts)} x_end={pts[-1][1]:.3f}")

    # 1b. 默认环境按 15m 实弹实测校准（2026-12-17，20 发：σ_yaw=0.327°/σ_pitch=0.391°）
    check("DEFAULT_ENV 瞄准 σ = 15m 实测（0.327°/0.391°）",
          abs(DEFAULT_ENV["aim_yaw_sigma_deg"] - 0.327) < 1e-9
          and abs(DEFAULT_ENV["aim_pitch_sigma_deg"] - 0.391) < 1e-9,
          f"{DEFAULT_ENV['aim_yaw_sigma_deg']}/{DEFAULT_ENV['aim_pitch_sigma_deg']}")
    sim_def = BallisticsSim()
    _, s15 = sim_def.run_volley(n=60, distance=15.0, seed=7)
    check("DEFAULT_ENV 15m 60 发 CEP50 与实测同量级（实测 99.5 mm，判据 70–150 mm）",
          70.0 <= s15["miss_radius_mm"]["cep50"] <= 150.0,
          f"cep50={s15['miss_radius_mm']['cep50']} p95={s15['miss_radius_mm']['p95']}")

    # 2. 30 发逼真连打
    sim = BallisticsSim({"v0_sigma_mps": 0.05, "delay_sigma_s": 0.003,
                         "aim_yaw_sigma_deg": 0.03, "aim_pitch_sigma_deg": 0.03,
                         "wind_x_mps": 0.0, "wind_y_mps": 0.0})
    recs, summ = sim.run_volley(n=30, distance=5.0, seed=20261217)
    check("30 发全部生成记录", summ["n"] == 30, str(summ["n"]))
    check("落点半径均值 < 20 mm（模拟散布）", 0 < summ["miss_radius_mm"]["mean"] < 20.0,
          f"mean={summ['miss_radius_mm']['mean']} p95={summ['miss_radius_mm']['p95']} "
          f"cep50={summ['miss_radius_mm']['cep50']}")
    check("初速散布 σ≈0.05 m/s", 0.03 < summ["v0_mps"]["std"] < 0.07,
          f"std={summ['v0_mps']['std']}")
    check("延迟散布 σ≈0.003 s", 0.001 < summ["launch_delay_s"]["std"] < 0.006,
          f"std={summ['launch_delay_s']['std']}")
    check("每发记录含 3D 采样点/落点/环境参数",
          all(len(r.samples) > 0 and "miss_y_mm" in r.impact and "cd" in r.env for r in recs),
          f"samples0={len(recs[0].samples)}")
    check("t_lead = pre_fire + delay + flight ≈ 0.7 s",
          abs(recs[0].trajectory["t_lead_s"] - 0.7) < 0.15,
          f"{recs[0].trajectory['t_lead_s']} s")

    # 3. 逐发 JSONL 台账落盘 + 读取
    tmp = tempfile.mkdtemp(prefix="aa_ball_")
    led = os.path.join(tmp, "ballistics_ledger.jsonl")
    n = sim.write_ledger(recs, led, append=False)
    back = load_ledger(led)
    check("台账 JSONL 写入/读回 30 条", n == 30 and len(back) == 30, f"n={n} read={len(back)}")
    check("台账字段完整（shot_id/ts/source/command/actual/impact/samples）",
          all(k in back[0] for k in ("shot_id", "ts", "source", "command", "actual",
                                     "impact", "samples", "env", "trajectory")),
          str(sorted(back[0].keys())))
    stats_path = os.path.join(tmp, "ballistics_summary.json")
    json.dump(summ, open(stats_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    check("统计 JSON 落盘", os.path.exists(stats_path) and os.path.getsize(stats_path) > 100)

    # 4. 风偏：横风把落点吹向 +y；纵风改变飞行时间
    sim_cross = BallisticsSim({"wind_y_mps": 5.0, "v0_sigma_mps": 0.0,
                               "delay_sigma_s": 0.0, "aim_yaw_sigma_deg": 0.0,
                               "aim_pitch_sigma_deg": 0.0})
    r_cross = sim_cross.simulate_shot(5.0, 0.0, sim.predict(5.0)["pitch_deg"], rng=__import__("random").Random(1))
    check("5 m/s 横风 → 落点向 +y 偏移", r_cross.impact["miss_y_mm"] > 5.0,
          f"miss_y={r_cross.impact['miss_y_mm']} mm")
    sim_head = BallisticsSim({"wind_x_mps": -5.0, "v0_sigma_mps": 0.0,
                              "delay_sigma_s": 0.0, "aim_yaw_sigma_deg": 0.0,
                              "aim_pitch_sigma_deg": 0.0})
    r_head = sim_head.simulate_shot(5.0, 0.0, sim.predict(5.0)["pitch_deg"], rng=__import__("random").Random(1))
    r_calm = BallisticsSim({"v0_sigma_mps": 0.0, "delay_sigma_s": 0.0,
                            "aim_yaw_sigma_deg": 0.0, "aim_pitch_sigma_deg": 0.0}).simulate_shot(
        5.0, 0.0, sim.predict(5.0)["pitch_deg"], rng=__import__("random").Random(1))
    check("逆风 5 m/s → 飞行时间变长", r_head.trajectory["flight_s"] > r_calm.trajectory["flight_s"],
          f"head={r_head.trajectory['flight_s']} calm={r_calm.trajectory['flight_s']}")

    # 5. 命中三态 + 覆盖率
    states = [classify_hit(r.impact["miss_y_mm"], r.impact["miss_z_mm"], 0.0, launches=30)
              for r in recs]
    hs = summarize_hits(states)
    check("30 发命中判定三态 + 覆盖率=1.0",
          hs["coverage"] == 1.0 and hs["n"] == 30 and hs["hit_rate"] is not None, str(hs))
    check("命中率落在 [0,1]", 0.0 <= hs["hit_rate"] <= 1.0, f"{hs['hit_rate']:.2f}")

    # 6. pipeline 实机记录结构（record_from_pipeline）
    from autoaim.types import Aim, GimbalState
    from autoaim.safety import GateDecision
    aim = Aim(valid=True, yaw_deg=1.234, pitch_deg=2.345, distance_m=5.0, t_lead_s=0.71,
              lead_distance_m=5.0, motion_model="cv", iterations=2, converged=True)
    st = GimbalState(valid=True, yaw_deg=1.2, pitch_deg=2.3, stamp=1.0, t_recv=1.0)
    dec = GateDecision(True, "ok", 100.0, 1, False)
    rec = record_from_pipeline(1, 100.0, {"v0": 16.0, "k_drag": 0.0043965, "g": 9.81,
                                          "launch_delay_s": 0.165, "pre_fire_s": 0.122},
                               aim, st, dec, observed={"valid": True, "dyaw_deg": 0.1})
    check("实机每发记录含命令/状态/弹道/观测",
          rec["command"]["t_lead_s"] == 0.71 and rec["observed"]["valid"]
          and rec["trajectory"]["flight_s"] > 0 and rec["env"]["pre_fire_s"] == 0.122,
          str(rec["trajectory"]))
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())
