from __future__ import annotations
import math
from dataclasses import dataclass


@dataclass
class Trajectory:
    pitch_deg: float
    flight_s: float
    impact_speed_mps: float = 0.0
    apex_m: float = 0.0


class Ballistics:
    """42mm 弹丸 2D 质点弹道（阻力 ∝ v^2，RK4 + 二分）。

    物理口径：k = 0.5 * rho * Cd * A / m（A = π d² / 4）。
    默认值对应 42.5mm 英雄弹：d=0.0425 m, m=0.0445 kg, Cd=0.22516, rho=1.225
      → k = 0.0043957 ≈ 旧标定常数 0.0043965（误差 0.02%），保证向后兼容。
    完整提前时间 = pre_fire_s（发射前延迟，机械/拨弹/通信）+ launch_delay_s
                  + flight_s；默认 pre_fire_s=0.0 保持旧行为，live 配置显式给值。
    """

    def __init__(self, v0=16.0, k_drag=0.0043965, g=9.81, launch_delay_s=0.165, dt=5e-4,
                 pre_fire_s=0.0, rho=1.225, cd=0.22516, diameter=0.0425, mass=0.0445,
                 wind_mps=0.0):
        self.v0, self.k, self.g = float(v0), float(k_drag), float(g)
        self.delay, self.dt = float(launch_delay_s), float(dt)
        self.pre_fire_s = float(pre_fire_s)
        self.rho, self.cd = float(rho), float(cd)
        self.diameter, self.mass = float(diameter), float(mass)
        self.wind_mps = float(wind_mps)
        self._cache = {}

    @classmethod
    def from_physics(cls, v0, cd=0.22516, rho=1.225, diameter=0.0425, mass=0.0445, **kw):
        area = math.pi * diameter * diameter / 4.0
        k = 0.5 * rho * cd * area / mass
        return cls(v0=v0, k_drag=k, rho=rho, cd=cd, diameter=diameter, mass=mass, **kw)

    def drag_k(self):
        area = math.pi * self.diameter * self.diameter / 4.0
        return 0.5 * self.rho * self.cd * area / self.mass

    def _sim(self, theta, distance, v0, wind_mps=0.0, points=None):
        x = y = 0.0
        vx, vy = v0 * math.cos(theta), v0 * math.sin(theta)
        t = 0.0
        xp = yp = tp = 0.0
        vxp = vyp = 0.0
        apex = 0.0
        if points is not None:
            points.append((0.0, 0.0, 0.0, v0))
        while x < distance and t < 3.0:
            xp, yp, tp = x, y, t
            vxp, vyp = vx, vy
            apex = max(apex, y)

            def f(x_, y_, vx_, vy_):
                vrx, vry = vx_ - wind_mps, vy_
                vv = math.hypot(vrx, vry)
                return vx_, vy_, -self.k * vv * vrx, -self.g - self.k * vv * vry

            k1 = f(x, y, vx, vy)
            k2 = f(x + self.dt / 2 * k1[0], y + self.dt / 2 * k1[1],
                   vx + self.dt / 2 * k1[2], vy + self.dt / 2 * k1[3])
            k3 = f(x + self.dt / 2 * k2[0], y + self.dt / 2 * k2[1],
                   vx + self.dt / 2 * k2[2], vy + self.dt / 2 * k2[3])
            k4 = f(x + self.dt * k3[0], y + self.dt * k3[1],
                   vx + self.dt * k3[2], vy + self.dt * k3[3])
            x += self.dt * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
            y += self.dt * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
            vx += self.dt * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6
            vy += self.dt * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) / 6
            t += self.dt
            if points is not None:
                points.append((t, x, y, math.hypot(vx, vy)))
        frac = (distance - xp) / (x - xp) if abs(x - xp) > 1e-12 else 0.0
        y_hit = yp + frac * (y - yp)
        t_hit = tp + frac * (t - tp)
        spd = math.hypot(vxp, vyp)
        return y_hit, t_hit, spd, apex

    def solve(self, distance, v0=None, wind_mps=None):
        if distance <= 0.2:
            return Trajectory(0.0, 0.0)
        v0 = self.v0 if v0 is None else v0
        wind = self.wind_mps if wind_mps is None else wind_mps
        key = (round(distance, 2), round(v0, 3), round(wind, 2))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        lo, hi = -math.radians(10), math.radians(30)
        for _ in range(26):
            mid = (lo + hi) / 2
            y, _, _, _ = self._sim(mid, distance, v0, wind)
            if y < 0:
                lo = mid
            else:
                hi = mid
        theta = (lo + hi) / 2
        y, t, spd, apex = self._sim(theta, distance, v0, wind)
        out = Trajectory(math.degrees(theta), t, spd, apex)
        if len(self._cache) > 4000:
            self._cache.clear()
        self._cache[key] = out
        return out

    def solve_at_v0(self, distance, v0):
        return self.solve(distance, v0)

    def lead_deg(self, distance, speed_mps):
        tr = self.solve(distance)
        return math.degrees(math.atan2(speed_mps * (tr.flight_s + self.delay), max(0.5, distance)))

    def total_lead_s(self, distance, v0=None, wind_mps=None):
        tr = self.solve(distance, v0, wind_mps)
        return self.pre_fire_s + self.delay + tr.flight_s

    def sample_trajectory(self, distance, v0=None, n=32, wind_mps=None):
        """返回 [(t, x, y, speed)] 采样点，用于逼真弹道记录/可视化。"""
        tr = self.solve(distance, v0, wind_mps)
        pts = []
        self._sim(math.radians(tr.pitch_deg), distance,
                  self.v0 if v0 is None else v0,
                  self.wind_mps if wind_mps is None else wind_mps, points=pts)
        if len(pts) <= n:
            return pts
        step = (len(pts) - 1) / (n - 1)
        return [pts[int(round(i * step))] for i in range(n)]
