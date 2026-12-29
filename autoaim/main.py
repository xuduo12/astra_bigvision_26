from __future__ import annotations
import argparse
import sys
import yaml
from .pipeline import Pipeline


def main(argv=None):
    ap = argparse.ArgumentParser("autoaim-competition")
    ap.add_argument("--config", default="config/competition.yaml")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--fire", action="store_true", help="enable launcher (bench/match only)")
    ap.add_argument("--armed", action="store_true", help="arm for 30 s")
    ap.add_argument("--log", default="build/autoaim_trace.jsonl")
    ap.add_argument("--inject-miss", default="", help="dyaw,dpitch[,distance] after first shot (dry)")
    ap.add_argument("--mode", choices=["auto", "follow"], default=None,
                    help="auto=视觉控云台+可开火；follow=跟随（不控云台/不开火）")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    inj = None
    if a.inject_miss:
        vals = [float(x) for x in a.inject_miss.split(",")]
        inj = (vals[0], vals[1], vals[2] if len(vals) > 2 else None)
    p = Pipeline(cfg, fire=a.fire, armed=a.armed, inject_miss=inj, log_path=a.log, mode=a.mode)
    print(f"mode={p.mode} protocol={cfg.get('serial',{}).get('protocol','v13')} "
          f"tx={cfg.get('serial',{}).get('send_hz',25)}Hz")
    stats = p.run(a.seconds)
    print(f"ticks={stats['ticks']} det={stats['det']} shots={stats['shots']} "
          f"max_heat={stats['max_heat']:.0f} aligned={stats['aligned']/max(1,stats['ticks'])*100:.0f}% "
          f"traj={stats['traj_fits']} miss_updates={stats['miss_updates']} "
          f"v0_est={p.planner.v0_est:.2f} corr=({p.last_corr[0]:+.3f},{p.last_corr[1]:+.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
