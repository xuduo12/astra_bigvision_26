#!/usr/bin/env python3
"""按发弹事件裁剪录制会话：只保留 fb_on..fb_off 窗口，导出 mp4 并删除窗口外帧。

用法:
  python tools/trim_nonfire.py <session_dir>                # 导出 mp4 并删除窗口外帧
  python tools/trim_nonfire.py <session_dir> --no-delete    # 仅导出 mp4，不删帧
  python tools/trim_nonfire.py <session_dir> --out DIR      # 指定 mp4 输出目录
规则:
  - 窗口 = [fire_fb_on - 0.05s, fire_fb_off + 0.95s]；无 fb_off 的用 on+1.0s；重叠窗口合并。
  - 若没有任何 fire_fb_on，则不做任何修改并退出(保留原片)。
  - 删除仅限 session_dir/frames 下窗口外的 jpg；窗口内帧保留作为复核。
"""
import argparse, json, os, sys

def load_events(d):
    p = os.path.join(d, "fire_events.jsonl")
    ev = []
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            try:
                ev.append(json.loads(line))
            except Exception:
                pass
    return ev

def make_windows(ev, pre=0.05, post=0.95):
    on = [e["wall"] for e in ev if e.get("type") == "fire_fb_on"]
    off = [e["wall"] for e in ev if e.get("type") == "fire_fb_off"]
    wins = []
    for a in on:
        b = min([x for x in off if x > a] or [a + 1.0])
        wins.append((a - pre, b + post))
    wins.sort()
    merged = []
    for a, b in wins:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged, len(on)

def inside(t, wins):
    for a, b in wins:
        if a <= t <= b:
            return True
    return False

def trim(session_dir, out_dir=None, delete=True):
    import cv2
    d = os.path.abspath(session_dir)
    fm_path = os.path.join(d, "frames.jsonl")
    if not os.path.exists(fm_path):
        print("[trim] skip: no frames.jsonl in %s" % d)
        return None
    ev = load_events(d)
    wins, n_on = make_windows(ev)
    if not wins:
        print("[trim] skip: no fire_fb_on in %s" % d)
        return None
    fm = [json.loads(l) for l in open(fm_path, encoding="utf-8") if l.strip()]
    keep = [x for x in fm if inside(float(x["stamp"]), wins)]
    if not keep:
        print("[trim] skip: no frames inside fire windows in %s" % d)
        return None
    out_dir = out_dir or os.environ.get("AA_TRIM_OUT") or os.path.join(os.path.dirname(d), "trimmed")
    os.makedirs(out_dir, exist_ok=True)
    mp4 = os.path.join(out_dir, os.path.basename(d.rstrip("/")) + "_shots.mp4")
    w = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), 35, (640, 480))
    n = 0
    for x in keep[::2]:
        im = cv2.imread(os.path.join(d, "frames", x["file"]))
        if im is None:
            continue
        if im.shape[1] != 640 or im.shape[0] != 480:
            im = cv2.resize(im, (640, 480))
        w.write(im); n += 1
    w.release()
    removed = 0
    if delete:
        keepset = {x["file"] for x in keep}
        fdir = os.path.join(d, "frames")
        for fn in os.listdir(fdir):
            if fn not in keepset:
                try:
                    os.remove(os.path.join(fdir, fn)); removed += 1
                except Exception:
                    pass
    print("[trim] %s shots=%d windows=%d keep=%d clip_frames=%d removed=%d mp4=%s (%.1fMB)" % (
        os.path.basename(d), n_on, len(wins), len(keep), n, removed, mp4, os.path.getsize(mp4) / 1e6))
    return mp4

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-delete", action="store_true")
    a = ap.parse_args()
    trim(a.session_dir, a.out, delete=not a.no_delete)

if __name__ == "__main__":
    main()
