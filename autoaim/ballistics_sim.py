"""逼真弹道模拟与逐发记录（教科书 8.1/8.2/8.7）。

特点：
  - 3D 质点弹道 RK4：重力 + 速度平方阻力（Cd/rho/口径/质量 → k）+ 风（横风/纵风）
  - 真实感扰动：初速散布、发弹延迟抖动、瞄准零位误差、指令量化（0.01°/1 ms）
  - 每发写完整 JSONL 账本（参数/指令/实际/采样点/落点/残差），并给统计（均值/σ/p95/CEP）
  - 既能用于离线 30 发统计，也能被实机 pipeline 调用记录真实每发数据
"""
from __future__ import annotations
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict, field

from .ballistics import Ballistics

DEFAULT_ENV = {
    "model": "rk4_3d_drag",
    "g": 9.81,
    "rho": 1.225,
    "cd": 0.22516,
    "diameter_m": 0.0425,
    "mass_kg": 0.0445,
    "v0_mps": 16.0,
    "launch_delay_s": 0.165,
    "pre_fire_s": 0.122,
    "wind_x_mps": 0.0,      # 纵风（顺风为正）
    "wind_y_mps": 0.0,      # 横风（向右为正）
    "v0_sigma_mps": 0.05,
    "delay_sigma_s": 0.003,
    # 15 m 实弹实测（2026-12-17，20 发，装甲外框尺度标定）：
    # σ_yaw=0.3268°（85.6 mm）、σ_pitch=0.3913°（102.4 mm）。
    # 旧默认 0.03° 比实测乐观约一个数量级（15 m 命中率 96% vs 实测 25–40%），已按实测校准；
    # v0/延迟散布保留（与实测总 σ 略有重复计入，偏保守）。
    "aim_yaw_sigma_deg": 0.327,
    "aim_pitch_sigma_deg": 0.391,
    "yaw_bias_deg": 0.0,
    "pitch_bias_deg": 0.0,
    "cmd_resolution_deg": 0.01,
    "dt": 5e-4,
}


def drag_k(rho, cd, diameter_m, mass_kg):
    area = math.pi * diameter_m * diameter_m / 4.0
    return 0.5 * rho * cd * area / mass_kg


def _rk4_3d(distance, yaw_rad, pitch_rad, v0, k, g, wind, dt=5e-4, max_t=3.0):
    """返回 (t, impact_y, impact_z, samples)；samples=[(t,x,y,z,v)]。"""
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    vx = v0 * cp * cy
    vy = v0 * cp * sy
    vz = v0 * sp
    x = y = z = 0.0
    t = 0.0
    wx, wy, wz = wind
    samples = [(0.0, 0.0, 0.0, 0.0, v0)]
    px = py = pz = 0.0
    pt = 0.0
    while x < distance and t < max_t:
        px, py, pz, pt = x, y, z, t

        def f(x_, y_, z_, vx_, vy_, vz_):
            rx, ry, rz = vx_ - wx, vy_ - wy, vz_ - wz
            sp = math.sqrt(rx * rx + ry * ry + rz * rz)
            return (vx_, vy_, vz_, -k * sp * rx, -k * sp * ry, -g - k * sp * rz)

        a1 = f(x, y, z, vx, vy, vz)
        a2 = f(x + dt / 2 * a1[0], y + dt / 2 * a1[1], z + dt / 2 * a1[2],
               vx + dt / 2 * a1[3], vy + dt / 2 * a1[4], vz + dt / 2 * a1[5])
        a3 = f(x + dt / 2 * a2[0], y + dt / 2 * a2[1], z + dt / 2 * a2[2],
               vx + dt / 2 * a2[3], vy + dt / 2 * a2[4], vz + dt / 2 * a2[5])
        a4 = f(x + dt * a3[0], y + dt * a3[1], z + dt * a3[2],
               vx + dt * a3[3], vy + dt * a3[4], vz + dt * a3[5])
        x += dt * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0]) / 6
        y += dt * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1]) / 6
        z += dt * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2]) / 6
        vx += dt * (a1[3] + 2 * a2[3] + 2 * a3[3] + a4[3]) / 6
        vy += dt * (a1[4] + 2 * a2[4] + 2 * a3[4] + a4[4]) / 6
        vz += dt * (a1[5] + 2 * a2[5] + 2 * a3[5] + a4[5]) / 6
        t += dt
        if len(samples) < 4000 and int(t / dt) % 20 == 0:
            samples.append((round(t, 4), round(x, 4), round(y, 4), round(z, 4),
                            round(math.sqrt(vx * vx + vy * vy + vz * vz), 2)))
    frac = (distance - px) / (x - px) if abs(x - px) > 1e-12 else 0.0
    yh = py + frac * (y - py)
    zh = pz + frac * (z - pz)
    th = pt + frac * (t - pt)
    return th, yh, zh, samples


@dataclass
class ShotRecord:
    shot_id: int
    ts: float
    source: str
    distance_m: float
    env: dict
    command: dict
    actual: dict
    trajectory: dict
    samples: list = field(default_factory=list)
    impact: dict = field(default_factory=dict)
    observed: dict = field(default_factory=dict)
    notes: str = ""

    def to_dict(self):
        return asdict(self)


class BallisticsSim:
    def __init__(self, env=None):
        self.env = dict(DEFAULT_ENV)
        if env:
            self.env.update(env)
        self.k = drag_k(self.env["rho"], self.env["cd"], self.env["diameter_m"],
                        self.env["mass_kg"])
        self._id = 0

    def _ball(self, v0=None):
        e = self.env
        return Ballistics(v0=e["v0_mps"] if v0 is None else v0, k_drag=self.k, g=e["g"],
                          launch_delay_s=e["launch_delay_s"], dt=e["dt"],
                          pre_fire_s=e["pre_fire_s"], rho=e["rho"], cd=e["cd"],
                          diameter=e["diameter_m"], mass=e["mass_kg"],
                          wind_mps=e["wind_x_mps"])

    def predict(self, distance, v0=None, yaw_deg=0.0):
        """理想解算：返回俯仰抬角/飞行时间/提前时间。"""
        b = self._ball(v0)
        tr = b.solve(distance)
        return {"pitch_deg": tr.pitch_deg, "flight_s": tr.flight_s,
                "impact_speed_mps": tr.impact_speed_mps, "apex_m": tr.apex_m,
                "t_lead_s": b.pre_fire_s + b.delay + tr.flight_s}

    def simulate_shot(self, distance, yaw_cmd_deg=0.0, pitch_cmd_deg=0.0, rng=None,
                      shot_id=None, source="sim", observed=None, notes=""):
        """按指令角 + 扰动生成一发记录；impact 是目标平面上的落点偏差（mm，y 右/ z 上）。"""
        e = self.env
        rng = rng or random.Random(0)
        if shot_id is None:
            self._id += 1
            shot_id = self._id
        v0 = e["v0_mps"] + rng.gauss(0.0, e["v0_sigma_mps"])
        delay = max(0.0, e["launch_delay_s"] + rng.gauss(0.0, e["delay_sigma_s"]))
        delay = round(delay, 3)                      # 1 ms 量化
        yaw_act = (yaw_cmd_deg + e["yaw_bias_deg"] + rng.gauss(0.0, e["aim_yaw_sigma_deg"]))
        pitch_act = (pitch_cmd_deg + e["pitch_bias_deg"]
                     + rng.gauss(0.0, e["aim_pitch_sigma_deg"]))
        res = e["cmd_resolution_deg"]
        yaw_q = round(yaw_act / res) * res
        pitch_q = round(pitch_act / res) * res
        wind = (e["wind_x_mps"], e["wind_y_mps"], 0.0)
        t_hit, y_hit, z_hit, samples = _rk4_3d(
            distance, math.radians(yaw_q), math.radians(pitch_q), v0, self.k, e["g"],
            wind, e["dt"])
        flight = max(0.0, t_hit)          # RK4 积分的是出膛后飞行段
        miss_y_mm = y_hit * 1000.0
        miss_z_mm = z_hit * 1000.0
        rec = ShotRecord(
            shot_id=shot_id, ts=time.time(), source=source, distance_m=float(distance),
            env=dict(e), command={"yaw_deg": yaw_cmd_deg, "pitch_deg": pitch_cmd_deg},
            actual={"v0_mps": round(v0, 4), "launch_delay_s": delay,
                    "yaw_deg": round(yaw_q, 3), "pitch_deg": round(pitch_q, 3)},
            trajectory={"flight_s": round(flight, 5), "total_time_s": round(delay + flight, 5),
                        "t_lead_s": round(e["pre_fire_s"] + delay + flight, 5),
                        "wind_mps": [e["wind_x_mps"], e["wind_y_mps"], 0.0]},
            samples=samples[::4],
            impact={"miss_y_mm": round(miss_y_mm, 2), "miss_z_mm": round(miss_z_mm, 2),
                    "miss_radius_mm": round(math.hypot(miss_y_mm, miss_z_mm), 2),
                    "dyaw_deg": round(math.degrees(math.atan2(miss_y_mm / 1000.0, distance)), 4),
                    "dpitch_deg": round(math.degrees(math.atan2(miss_z_mm / 1000.0, distance)), 4)},
            observed=observed or {}, notes=notes)
        return rec

    def run_volley(self, n=30, distance=5.0, seed=20261217, yaw_cmd_deg=0.0,
                   pitch_cmd_deg=None, source="sim"):
        """连打 n 发：pitch_cmd 缺省用理想弹道抬角（相当于完美瞄准），返回 (records, summary)。"""
        rng = random.Random(seed)
        if pitch_cmd_deg is None:
            pitch_cmd_deg = self.predict(distance)["pitch_deg"]
        recs = []
        for i in range(n):
            recs.append(self.simulate_shot(distance, yaw_cmd_deg, pitch_cmd_deg, rng=rng,
                                           shot_id=i + 1, source=source))
        return recs, summarize(recs)

    def write_ledger(self, records, path, append=True):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        mode = "a" if append else "w"
        with open(path, mode, encoding="utf-8") as f:
            for r in records:
                d = r.to_dict() if isinstance(r, ShotRecord) else dict(r)
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return len(records)


def _pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return float(s[k])


def summarize(records):
    """逐发统计：落点半径均值/σ/p95、CEP50、角度 p95、初速/延迟散布。"""
    recs = [r.to_dict() if isinstance(r, ShotRecord) else r for r in records]
    rad = [r["impact"]["miss_radius_mm"] for r in recs]
    dy = [abs(r["impact"]["dyaw_deg"]) for r in recs]
    dp = [abs(r["impact"]["dpitch_deg"]) for r in recs]
    v0 = [r["actual"]["v0_mps"] for r in recs]
    dl = [r["actual"]["launch_delay_s"] for r in recs]
    n = len(rad)

    def mean(x):
        return sum(x) / len(x) if x else 0.0

    def std(x):
        if len(x) < 2:
            return 0.0
        m = mean(x)
        return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))

    return {
        "n": n,
        "distance_m": recs[0]["distance_m"] if recs else 0.0,
        "miss_radius_mm": {"mean": round(mean(rad), 2), "std": round(std(rad), 2),
                           "p95": round(_pct(rad, 95), 2),
                           "cep50": round(_pct(rad, 50), 2),
                           "max": round(max(rad), 2) if rad else 0.0},
        "dyaw_deg": {"mean_abs": round(mean(dy), 4), "p95_abs": round(_pct(dy, 95), 4)},
        "dpitch_deg": {"mean_abs": round(mean(dp), 4), "p95_abs": round(_pct(dp, 95), 4)},
        "v0_mps": {"mean": round(mean(v0), 4), "std": round(std(v0), 4)},
        "launch_delay_s": {"mean": round(mean(dl), 4), "std": round(std(dl), 4),
                           "p95": round(_pct(dl, 95), 4)},
        "params": recs[0]["env"] if recs else {},
        "model": recs[0]["env"]["model"] if recs else "",
    }


def load_ledger(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def record_from_pipeline(shot_id, ts, cfg_ball, aim, state, decision, observed=None,
                         source="field"):
    """实机 pipeline 每发记录：把指令/解算/门控/观测合成逼真账本条目。"""
    b = Ballistics(cfg_ball.get("v0", 16.0), cfg_ball.get("k_drag", 0.0043965),
                   cfg_ball.get("g", 9.81), cfg_ball.get("launch_delay_s", 0.165),
                   pre_fire_s=cfg_ball.get("pre_fire_s", 0.0))
    e = dict(DEFAULT_ENV)
    e.update({
        "model": "rk4_2d_drag(online)",
        "g": b.g, "rho": b.rho, "cd": b.cd, "diameter_m": b.diameter, "mass_kg": b.mass,
        "v0_mps": b.v0, "launch_delay_s": b.delay, "pre_fire_s": b.pre_fire_s,
        "k_drag": b.k,
    })
    tr = b.solve(aim.distance_m or 4.0)
    rec = {
        "shot_id": shot_id, "ts": ts, "source": source, "distance_m": round(aim.distance_m, 3),
        "env": e,
        "command": {"yaw_deg": round(aim.yaw_deg, 4), "pitch_deg": round(aim.pitch_deg, 4),
                    "t_lead_s": round(aim.t_lead_s, 4),
                    "lead_distance_m": round(aim.lead_distance_m, 3),
                    "motion_model": aim.motion_model, "iterations": aim.iterations,
                    "converged": aim.converged},
        "actual": {"yaw_deg": round(state.yaw_deg, 4), "pitch_deg": round(state.pitch_deg, 4),
                   "v0_mps": round(b.v0, 4), "launch_delay_s": b.delay},
        "trajectory": {"pitch_deg": round(tr.pitch_deg, 4),
                       "flight_s": round(tr.flight_s, 5),
                       "apex_m": round(tr.apex_m, 4),
                       "impact_speed_mps": round(tr.impact_speed_mps, 3)},
        "samples": [],
        "impact": {},
        "observed": observed or {},
        "notes": f"gate_reason={decision.reason} heat={decision.heat:.0f}",
    }
    return rec
