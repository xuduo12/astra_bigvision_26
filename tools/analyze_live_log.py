#!/usr/bin/env python3
"""分析 live_follow_detail.log：检出连续性、dyaw/dpitch、raw/cmd 滞后、锁定切换。"""
from __future__ import annotations
import argparse, math, re, statistics

NUM = re.compile(r'([a-zA-Z_]+)=([^\s]+)')

def fnum(d, k):
    try:
        return float(d[k])
    except Exception:
        return None

def parse(path):
    rows = []
    for line in open(path, encoding='utf-8', errors='ignore'):
        if not line.startswith('t='):
            continue
        d = dict(NUM.findall(line))
        st = re.search(r'state=\(([-+\d.]+),([-+\d.]+)\)', line)
        if st:
            d['state_yaw'] = st.group(1); d['state_pitch'] = st.group(2)
        rows.append(d)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='~/live_follow_detail.log')
    ap.add_argument('--mode', choices=['static', 'dynamic'], default='dynamic')
    a = ap.parse_args()
    rows = parse(a.log)
    if not rows:
        print('no rows:', a.log); return 1
    t = [fnum(r, 't') for r in rows]
    dets = [int(fnum(r, 'dets') or 0) for r in rows]
    times = [x for x in t if x is not None]
    total = len(rows)
    n0 = sum(1 for x in dets if x == 0)
    # 连续无检测段（按日志行时间近似）
    gaps = []
    i = 0
    while i < total:
        if dets[i] == 0:
            j = i
            while j + 1 < total and dets[j + 1] == 0:
                j += 1
            t0 = t[i] if i < len(t) else 0
            t1 = t[j] if j < len(t) else t0
            gaps.append(max(0.0, (t1 or 0) - (t0 or 0)))
            i = j + 1
        else:
            i += 1
    dy = [fnum(r, 'dyaw') for r in rows if fnum(r, 'dyaw') is not None]
    dp = [fnum(r, 'dpitch') for r in rows if fnum(r, 'dpitch') is not None]
    raw = [fnum(r, 'yaw_raw') for r in rows if fnum(r, 'yaw_raw') is not None]
    cmd = [fnum(r, 'yaw_cmd') for r in rows if fnum(r, 'yaw_cmd') is not None]
    lag = [abs(c - r) for r, c in zip(raw, cmd) if abs(c - r) > 2.0]
    sy = [fnum(r, 'state_yaw') for r in rows if fnum(r, 'state_yaw') is not None]
    sp = [fnum(r, 'state_pitch') for r in rows if fnum(r, 'state_pitch') is not None]
    locks = [r.get('lock') for r in rows if r.get('lock')]
    switch = sum(1 for i in range(1, len(locks)) if locks[i] != locks[i-1])

    def rms(v):
        return math.sqrt(sum(x*x for x in v) / len(v)) if v else 0.0
    def rng(v):
        return (min(v), max(v)) if v else (0, 0)

    print(f'log={a.log} mode={a.mode} rows={total} no_det={n0} ({n0/max(1,total)*100:.1f}%)')
    print(f'no-det gap max={max(gaps) if gaps else 0:.2f}s  top={sorted(gaps, reverse=True)[:5]}')
    print(f'dyaw n={len(dy)} mean={statistics.mean(dy) if dy else 0:+.2f} rms={rms(dy):.2f} max={max(map(abs,dy)) if dy else 0:.2f}')
    print(f'dpitch n={len(dp)} mean={statistics.mean(dp) if dp else 0:+.2f} rms={rms(dp):.2f} max={max(map(abs,dp)) if dp else 0:.2f}')
    print(f'yaw_raw range={rng([x for x in raw if x is not None])} yaw_cmd range={rng([x for x in cmd if x is not None])}')
    print(f'raw-cmd lag>2deg count={len(lag)} max={max(lag) if lag else 0:.2f}')
    print(f'state_yaw range={rng([x for x in sy if x is not None])} state_pitch range={rng([x for x in sp if x is not None])}')
    print(f'lock switches={switch} last={locks[-1] if locks else None}')
    # 判定
    ok_gap = (max(gaps) if gaps else 0) <= 0.5
    ok_yaw = rms(dy) <= (0.2 if a.mode == 'static' else 1.5)
    ok_lag = (max(lag) if lag else 0) <= 3.0
    print('PASS/FAIL: detection_gap', 'PASS' if ok_gap else 'FAIL',
          '| dyaw_rms', 'PASS' if ok_yaw else 'FAIL',
          '| raw_cmd_lag', 'PASS' if ok_lag else 'FAIL')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
