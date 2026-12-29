"""Standalone signed turret spin fitter (CPU subprocess: zero GIL contention on main loop)."""
import os, sys, json, math
import numpy as np

KS = np.array([0.0, 90.0, 180.0, 270.0])

def cost_batch(ws, chis, dts, oa, cxw, cyw, R):
    n_ok = max(1.0, float(np.mean((~np.isnan(oa)).sum(axis=1))))
    P = len(ws); out = np.empty(P)
    for s in range(0, P, 384):
        e = min(P, s + 384)
        phi = chis[s:e, None] + ws[s:e, None] * dts[None, :]
        ang = np.radians(phi[:, :, None] + KS[None, None, :])
        mx = cxw - R * np.sin(ang); my = cyw + R * np.cos(ang)
        maz = np.degrees(np.arctan2(-mx, my))
        dd = (oa[None, :, :, None] - maz[:, :, None, :] + 180.0) % 360.0 - 180.0
        dm = np.min(np.where(np.isnan(oa)[None, :, :, None], np.inf, dd * dd), axis=3)
        out[s:e] = np.where(np.isfinite(dm), dm, 0.0).sum(axis=(1, 2)) / (n_ok * len(dts))
    return out

def _fit_dir(dts, oa, cxw, cyw, R, sign):
    """固定符号方向(w 与 sign 同号, |w|>=6)做网格+细化搜索，返回 (w, cost, chi)。"""
    wg = np.arange(6.0, 360.01, 6.0) * sign
    cg = np.arange(0.0, 90.0, 5.0)
    W, C = np.meshgrid(wg, cg, indexing="ij")
    b1 = cost_batch(W.ravel(), C.ravel(), dts, oa, cxw, cyw, R)
    i = int(np.argmin(b1)); w0 = abs(float(W.ravel()[i])); c0 = float(C.ravel()[i])
    lo = max(6.0, w0 - 7.0); hi = min(360.0, w0 + 7.0)
    wr = np.arange(lo, hi + 0.01, 1.0) * sign
    cr = np.arange(max(0.0, c0 - 5.0), min(90.0, c0 + 5.0) + 0.01, 0.5)
    W2, C2 = np.meshgrid(wr, cr, indexing="ij")
    b2 = cost_batch(W2.ravel(), C2.ravel(), dts, oa, cxw, cyw, R)
    j = int(np.argmin(b2))
    return float(W2.ravel()[j]), float(b2[j]), float(C2.ravel()[j])


def fit(d):
    dts = np.asarray(d["dts"], float)
    azs = d["azs"]; N = len(dts)
    K = max(len(a) for a in azs)
    oa = np.full((N, K), np.nan)
    for i, a in enumerate(azs):
        oa[i, :len(a)] = a
    R = float(d.get("R", 0.255)); dc = max(1.0, min(8.0, float(d.get("d_c", 3.6))))
    allaz = np.concatenate([np.asarray(a, float) for a in azs])
    azc = 0.5 * (float(np.percentile(allaz, 10)) + float(np.percentile(allaz, 90)))
    cxw = d["cx"] if d.get("cx") is not None else -dc * math.sin(math.radians(azc))
    cyw = d["cy"] if d.get("cy") is not None else dc * math.cos(math.radians(azc))
    # 2026-12-28 08:1x：正负方向分别求最优，供上层做方向滞回（靶车同向旋转时镜像解代价仅差 ~8%，
    # 不能简单的“谁小谁赢”，否则 w 会在 ±150°/s 间翻转）。
    wn, cn, chin = _fit_dir(dts, oa, cxw, cyw, R, -1.0)
    wp, cp, chip = _fit_dir(dts, oa, cxw, cyw, R, +1.0)
    if cn <= cp:
        w, cw, chi = wn, cn, chin
    else:
        w, cw, chi = wp, cp, chip
    b0 = cost_batch(np.zeros(45), np.arange(0.0, 90.0, 2.0), dts, oa, cxw, cyw, R)
    return {"t_ref": d["t_ref"], "w": w, "cw": cw,
            "c0": float(np.min(b0)), "chi": chi,
            "wn": wn, "cn": cn, "chin": chin,
            "wp": wp, "cp": cp, "chip": chip}

if __name__ == "__main__":
    try:
        os.nice(10)
    except Exception:
        pass
    for line in sys.stdin:
        try:
            d = json.loads(line)
            r = fit(d)
            sys.stdout.write(json.dumps(r, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        except BrokenPipeError:
            break
        except Exception as e:
            try:
                sys.stdout.write(json.dumps({"err": str(e)}) + "\n")
                sys.stdout.flush()
            except Exception:
                break
