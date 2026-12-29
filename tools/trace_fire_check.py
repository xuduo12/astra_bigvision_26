# -*- coding: utf-8 -*-
"""Parse Bruce visual trace jsonl: count fire=1 frames and error ranges."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

path = sys.argv[1] if len(sys.argv) > 1 else None
if not path:
    print("usage: trace_fire_check.py <trace.jsonl>")
    sys.exit(1)

if not os.path.exists(path):
    print("MISSING", path)
    sys.exit(2)

n = 0
fire_true = 0
fire_keys = {}
cerr_y = []
cerr_p = []
fire_samples = []
with open(path, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        n += 1
        for k in d.keys():
            if "fire" in k.lower():
                fire_keys[k] = fire_keys.get(k, 0) + 1
        fired = False
        for k, v in d.items():
            if "fire" in k.lower():
                if v in (True, 1, 1.0, "1", "true", "True"):
                    fired = True
        if fired:
            fire_true += 1
            if len(fire_samples) < 10:
                fire_samples.append(d)
        c = d.get("cerr")
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            try:
                cerr_y.append(float(c[0]))
                cerr_p.append(float(c[1]))
            except Exception:
                pass

print("lines:", n)
print("fire_true_frames:", fire_true)
print("keys_with_fire:", fire_keys)
if cerr_y:
    print("cerr_y count=%d min=%.3f max=%.3f" % (len(cerr_y), min(cerr_y), max(cerr_y)))
    print("cerr_p count=%d min=%.3f max=%.3f" % (len(cerr_p), min(cerr_p), max(cerr_p)))
    in_y = sum(1 for v in cerr_y if abs(v) <= 1.0)
    in_p = sum(1 for v in cerr_p if abs(v) <= 0.35)
    both = sum(1 for a, b in zip(cerr_y, cerr_p) if abs(a) <= 1.0 and abs(b) <= 0.35)
    print("within |y|<1.0: %d  within |p|<0.35: %d  both: %d" % (in_y, in_p, both))
for s in fire_samples:
    print("FIRE_SAMPLE:", json.dumps(s, ensure_ascii=False)[:400])
print("sample_first:", json.dumps(d, ensure_ascii=False)[:600] if n else "")
