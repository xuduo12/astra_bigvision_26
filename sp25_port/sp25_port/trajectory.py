"""tools/trajectory.cpp 移植：无空气阻力、低伸解、抬头为正。"""
from __future__ import annotations

import math

G = 9.7833


class Trajectory:
    __slots__ = ("unsolvable", "fly_time", "pitch")

    def __init__(self, v0: float, d: float, h: float):
        v0 = float(v0)
        d = float(d)
        h = float(h)
        a = G * d * d / (2.0 * v0 * v0)
        b = -d
        c = a + h
        delta = b * b - 4.0 * a * c
        if delta < 0.0:
            self.unsolvable = True
            self.fly_time = 0.0
            self.pitch = 0.0
            return
        self.unsolvable = False
        tan1 = (-b + math.sqrt(delta)) / (2.0 * a)
        tan2 = (-b - math.sqrt(delta)) / (2.0 * a)
        p1 = math.atan(tan1)
        p2 = math.atan(tan2)
        t1 = d / (v0 * math.cos(p1))
        t2 = d / (v0 * math.cos(p2))
        if t1 < t2:
            self.pitch, self.fly_time = p1, t1
        else:
            self.pitch, self.fly_time = p2, t2
