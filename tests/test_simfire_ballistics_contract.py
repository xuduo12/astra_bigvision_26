#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-d 弹道口径契约测试（sim-only，不改 live、不改 tests/test_simfire.py）。

锁定两件事，防口径漂移：
1) `config/simfire_ballistics.json` 是 sim 弹道数值唯一来源：
   - 引擎独立运行默认（v0/k_drag/g/launch_delay_s/pre_fire_s/muzzle_*）== JSON 键值
     == SimFireConfig() 默认值 == simfire._SIM_BALLISTICS_FALLBACK 缺失时的回退值；
   - 回放兜底口径（replay_v0/replay_k_drag）== 实弹标定源 config/competition_live.yaml::ballistics
     的 v0/k_drag，且 tools/sim_replay_check._replay_ballistics_defaults() 实际取到同一对值。
2) P2-d 默认切换门禁（客观条件，非人为约定）：
   - 3 m 静止靶“只按视线角直瞄、不做俯仰补偿”的落点 v_mm 在旧口径 16.0/0.0043965 下落在
     tests/test_simfire.py 3b 的断言窗口 (-200, -100) mm 内；
   - 换成实弹口径 12.0/0.0047718 后同一几何 v_mm < -200 mm，越出 3b 断言窗口。
   结论：在 3b 未按实弹口径重标前，SimFireConfig 默认必须保持旧口径（回放工具已单独取实弹口径）。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _log import TestLog                                        # noqa: E402
from autoaim.simfire import (                                   # noqa: E402
    _SIM_BALLISTICS_FALLBACK, SimFireConfig, SimFireEngine)

LOG = None
BAL_JSON = os.path.join(ROOT, "config", "simfire_ballistics.json")
LIVE_YAML = os.path.join(ROOT, "config", "competition_live.yaml")


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def _los_v_mm(v0, k_drag):
    """3 m 静止单板：只按视线角直瞄（不补偿）的 v_mm 与 hit_touch。"""
    cfg = SimFireConfig(plate="small", distance_m=3.0, spin_dps=0.0, n_plates=1,
                        v0=v0, k_drag=k_drag)
    eng = SimFireEngine(cfg, t0_wall=100.0)
    target = eng.plate_state_at(0.0)["plates"][0]["center"]
    rel = np.asarray(target, float) - np.asarray(eng.pivot, float)
    yaw = math.degrees(math.atan2(-rel[0], rel[1]))
    pitch = math.degrees(math.atan2(rel[2], math.hypot(rel[0], rel[1])))
    e = SimFireEngine(cfg, t0_wall=100.0)
    e.request_shot(100.0, yaw, pitch)
    e.update(100.4, yaw, pitch)
    s = e.shots[0] if e.shots else {}
    return float((s.get("impact") or {}).get("v_mm", 0.0)), bool(s.get("hit_touch"))


def run():
    global LOG
    LOG = TestLog("test_simfire_ballistics_contract")

    with open(BAL_JSON, encoding="utf-8") as fh:
        raw = json.load(fh)
    check("simfire_ballistics.json schema v1 with legacy + replay keys",
          raw.get("schema") == "simfire_ballistics/v1" and
          all(k in raw for k in ("v0", "k_drag", "g", "launch_delay_s", "pre_fire_s",
                                 "muzzle_forward_m", "muzzle_up_m",
                                 "replay_v0", "replay_k_drag")),
          f"schema={raw.get('schema')} keys={sorted(raw)[:14]}")

    c = SimFireConfig()
    keys = (("v0", c.v0), ("k_drag", c.k_drag), ("g", c.g),
            ("launch_delay_s", c.launch_delay_s), ("pre_fire_s", c.pre_fire_s),
            ("muzzle_forward_m", c.muzzle_forward_m), ("muzzle_up_m", c.muzzle_up_m))
    bad = [k for k, v in keys if abs(float(raw[k]) - float(v)) > 1e-12]
    fb_bad = [k for k, v in keys if abs(float(_SIM_BALLISTICS_FALLBACK[k]) - float(v)) > 1e-12]
    check("SimFireConfig defaults == JSON legacy values == builtin fallback",
          not bad and not fb_bad,
          f"mismatch_json={bad} mismatch_fallback={fb_bad} v0={c.v0} k={c.k_drag}")

    try:
        import yaml
        with open(LIVE_YAML, encoding="utf-8") as fh:
            live = yaml.safe_load(fh) or {}
        lb = live.get("ballistics") or {}
    except Exception as exc:                                   # pragma: no cover
        lb = {}
        LOG.line(f"[warn] load yaml failed: {exc}")
    pair_ok = (abs(float(lb.get("v0", -1)) - float(raw["replay_v0"])) < 1e-12 and
               abs(float(lb.get("k_drag", -1)) - float(raw["replay_k_drag"])) < 1e-12)
    check("replay_v0/replay_k_drag == competition_live.yaml ballistics (single source)",
          pair_ok,
          f"json=({raw['replay_v0']},{raw['replay_k_drag']}) "
          f"yaml=({lb.get('v0')},{lb.get('k_drag')})")

    check("engine default != replay default (two calibers kept separate by design)",
          abs(float(raw["v0"]) - float(raw["replay_v0"])) > 1e-6 or
          abs(float(raw["k_drag"]) - float(raw["replay_k_drag"])) > 1e-9,
          f"engine=({raw['v0']},{raw['k_drag']}) replay=({raw['replay_v0']},{raw['replay_k_drag']})")

    try:
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import sim_replay_check as src                          # noqa: E402
        rv0, rk, rsrc = src._replay_ballistics_defaults()
        tool_ok = (abs(rv0 - float(raw["replay_v0"])) < 1e-12 and
                   abs(rk - float(raw["replay_k_drag"])) < 1e-12 and
                   rsrc == "config/simfire_ballistics.json")
    except Exception as exc:                                   # pragma: no cover
        rv0 = rk = None
        rsrc = f"error:{exc}"
        tool_ok = False
    check("sim_replay_check reads replay caliber from simfire_ballistics.json",
          tool_ok, f"got=({rv0},{rk}) src={rsrc}")

    v_old, hit_old = _los_v_mm(float(c.v0), float(c.k_drag))
    v_real, hit_real = _los_v_mm(float(raw["replay_v0"]), float(raw["replay_k_drag"]))
    check("3b window holds for engine default (LOS-only lands 100-200mm low)",
          (not hit_old) and -200.0 < v_old < -100.0,
          f"v_mm={v_old:.2f} hit={hit_old}")
    check("real-ammo caliber exits 3b window -> default switch gated on 3b re-baseline",
          (not hit_real) and v_real < -200.0,
          f"v_real_mm={v_real:.2f} hit={hit_real}")

    LOG.finish()
    return 0 if LOG.fail_n == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run())
