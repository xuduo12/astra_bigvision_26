#!/usr/bin/env python3
"""两链语义对拍：Python FireGate vs C++ fire_gate.hpp 判定顺序/原因码 + 规则参数一致性。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import yaml
from _log import TestLog
from autoaim.safety import FireGate

LOG = None


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def load(rel):
    return yaml.safe_load(open(os.path.join(ROOT, rel), encoding="utf-8"))


def main():
    global LOG
    LOG = TestLog("test_parity")
    cfg = {"heat_q0": 300, "heat_q2": 500, "cool_per_s": 100, "shot_heat": 100,
           "sustain_s": 4.0, "cooldown_s": 1.0, "quantize_10hz": True,
           "pitch_tol_deg": 0.05, "yaw_tol_deg": 0.05, "feedback_fresh_s": 0.5}

    # 与 C++ evaluate() 顺序逐条对齐的场景表（C++ 侧：enabled→launcher→weak→perm→soft→cooldown→settled→heat_budget）
    scenarios = [
        ("ok", dict(), dict(), "ok", True),
        ("disabled", dict(), dict(enabled=False), "disabled", False),
        ("launcher_locked", dict(), dict(launcher_ready=False), "launcher_locked", False),
        ("weak", dict(), dict(weak=True), "weak", False),
        ("permanent_overheat", dict(heat=600), dict(), "permanent_overheat", False),
        ("soft_overheat", dict(heat=350), dict(), "soft_overheat", False),
        ("cooldown", dict(shot_at=0.0, now=0.5), dict(), "cooldown", False),
        ("not_settled", dict(), dict(aligned=False), "not_settled", False),
        ("heat_budget", dict(heat=250), dict(), "heat_budget", False),
        ("sustain_required", dict(shot_at=-5.0, now=0.0), dict(), "ok", True),
    ]
    for label, prep, kw, want_reason, want_fire in scenarios:
        g = FireGate(cfg)
        if "heat" in prep:
            g.inject_heat(prep["heat"])
        now = prep.get("now", 0.0)
        if "shot_at" in prep:
            g.last_shot_t = prep["shot_at"]
        args = dict(aligned=True, enabled=True, armed=True, mcu_ready=True, fresh=True,
                    want_fire=True)
        args.update(kw)
        d = g.update(now, args["aligned"], args["enabled"], args["armed"], args["mcu_ready"],
                     args["fresh"], args["want_fire"],
                     weak=args.get("weak", False),
                     launcher_ready=args.get("launcher_ready", True))
        check(f"parity {label}: fire={want_fire} reason={want_reason}",
              d.fire == want_fire and d.reason == want_reason, f"{d.fire}/{d.reason}")
        if label == "sustain_required":
            check("parity sustain_required 与 C++ 一致（≥4 s 未发）", d.sustain_required,
                  f"age={g.sustain_age(now):.1f}")

    # 10 Hz 量化冷却：tick(0.05) 冷却 10，tick(0.1) 累计到 20（与 C++ heat_acc_ 同逻辑）
    g = FireGate(cfg)
    g.inject_heat(100.0)
    g.last_t = 0.0
    g.tick(0.05)
    h1 = g.heat
    g.tick(0.10)
    h2 = g.heat
    check("parity 10 Hz 量化冷却（+50 ms 不冷却，+100 ms 冷却 10）",
          abs(h1 - 100.0) < 1e-6 and abs(h2 - 90.0) < 1e-6, f"h1={h1} h2={h2}")

    # 规则参数跨链一致：Python 配置 vs C++ hero_42_params.yaml
    live = load("config/competition_live.yaml")["fire"]
    dry = load("config/competition.yaml")["fire"]
    hp_path = os.path.join(ROOT, "..", "..", "perception", "rmoss_auto_aim", "config",
                           "hero_42_params.yaml")
    hp = load(os.path.join("..", "..", "perception", "rmoss_auto_aim", "config",
                           "hero_42_params.yaml"))["simple_auto_aim"]["ros__parameters"] \
        if os.path.exists(hp_path) else None
    if hp is None:
        LOG.line("[SKIP] 独立部署包环境无 C++ hero_42_params.yaml，跳过跨链参数一致性（Python 语义对拍仍全部执行）")
    else:
        pairs = [("heat_q0", "heat_limit"), ("shot_heat", "heat_per_shot"),
                 ("cool_per_s", "cooling_per_sec"), ("sustain_s", "sustain_window_sec")]
        ok = all(abs(live[a] - hp[b]) < 1e-9 and abs(dry[a] - hp[b]) < 1e-9 for a, b in pairs)
        check("parity 热量/冷却/维持窗口 两链三处一致", ok,
              str({a: (live[a], hp[b]) for a, b in pairs}))
        check("parity Q2 = Q0 + 200", abs(live["heat_q2"] - (hp["heat_limit"] + hp["heat_soft_extra"])) < 1e-9,
              f"{live['heat_q2']}")
        check("parity 单发 projectile_num=1 且 auto_fire=false",
              hp["projectile_num"] == 1 and hp["auto_fire"] is False and hp["start_enabled"] is False,
              f"{hp['projectile_num']}/{hp['auto_fire']}/{hp['start_enabled']}")
        # 弹道物理参数跨链一致（v0/口径/质量/Cd/rho）
        bb = load("config/competition_live.yaml")["ballistics"]
        ok_b = (abs(hp["projectile_speed"] - bb["v0"]) < 1e-9
                and abs(hp["proj_cd"] - 0.22516) < 1e-9 and abs(hp["proj_rho"] - 1.225) < 1e-9
                and abs(hp["proj_diameter"] - 0.0425) < 1e-9
                and abs(hp["proj_mass"] - 0.0445) < 1e-9)
        check("parity 弹道物理参数（v0/Cd/ρ/口径/质量）两链一致", ok_b,
              f"v0={hp['projectile_speed']} cd={hp['proj_cd']} d={hp['proj_diameter']}")
        # [2026-12-17] 15m 实弹标定同步：C++ hero_42_params.yaml 的 planner/观测窗参数
        # 必须与 Python 配置（live/dry 的 planner 段、trajectory 段、ballistics 段）一致
        dry_cfg = load("config/competition.yaml")
        live_cfg = load("config/competition_live.yaml")
        p_keys = [("dp_sigma_yaw_deg", "dp_sigma_yaw_deg"),
                  ("dp_sigma_pitch_deg", "dp_sigma_pitch_deg"),
                  ("bias_init_yaw_deg", "bias_init_yaw_deg"),
                  ("bias_init_pitch_deg", "bias_init_pitch_deg"),
                  ("bias_limit_deg", "bias_limit_deg"),
                  ("dp_learn", "dp_learn"), ("dp_cost", "dp_cost"),
                  ("dp_horizon", "dp_horizon"),
                  ("first_shot_bias_yaw_deg", "first_shot_bias_yaw_deg"),
                  ("first_shot_bias_pitch_deg", "first_shot_bias_pitch_deg")]
        bad_p = []
        for py_k, cpp_k in p_keys:
            for nm, c in (("live", live_cfg), ("dry", dry_cfg)):
                if cpp_k not in hp or abs(float(hp[cpp_k]) - float(c["planner"][py_k])) > 1e-9:
                    bad_p.append(f"{nm}.{py_k}={c['planner'].get(py_k)} vs cpp.{cpp_k}={hp.get(cpp_k)}")
        check("parity planner 散布核/初偏/DP 参数两链三处一致（0.327/0.391/+0.154）",
              not bad_p, "; ".join(bad_p) if bad_p else
              f"sigma=({hp['dp_sigma_yaw_deg']},{hp['dp_sigma_pitch_deg']}) "
              f"bias_init=({hp['bias_init_yaw_deg']},{hp['bias_init_pitch_deg']})")
        bad_o = []
        for nm, c in (("live", live_cfg), ("dry", dry_cfg)):
            for k in ("observe_s", "observe_margin_s"):
                if k not in hp or abs(float(hp[k]) - float(c["trajectory"][k])) > 1e-9:
                    bad_o.append(f"{nm}.{k}={c['trajectory'].get(k)} vs cpp.{k}={hp.get(k)}")
        for nm, c in (("live", live_cfg), ("dry", dry_cfg)):
            if "launch_delay_s" not in hp or \
                    abs(float(hp["launch_delay_s"]) - float(c["ballistics"]["launch_delay_s"])) > 1e-9:
                bad_o.append(f"{nm}.launch_delay_s={c['ballistics'].get('launch_delay_s')} "
                             f"vs cpp.launch_delay_s={hp.get('launch_delay_s')}")
        check("parity 观测窗/发弹延迟两链三处一致（observe_s=0.45, margin=0.15, delay=0.165）",
              not bad_o, "; ".join(bad_o) if bad_o else
              f"observe=({hp['observe_s']},{hp['observe_margin_s']}) delay={hp['launch_delay_s']}")
    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())
