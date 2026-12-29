import json, numpy as np, sys
p=sys.argv[1]
rows=[]
with open(p) as f:
    for line in f:
        try: d=json.loads(line)
        except: continue
        if d.get("type")=="meta" or "t" not in d: continue
        rows.append(d)
t=np.array([r["t"] for r in rows])
def arr(k): return np.array([np.nan if r.get(k) is None else float(r.get(k)) for r in rows],dtype=float)
print("keys sample", {k:rows[10].get(k) for k in ["t","stamp","wall","t_cap","tx_pitch","pitch_cmd","pitch_raw","state_pitch","c_err_pitch","c_dpitch","servo_aim","lat_ms","age_ms","yaw_cmd","c_err_yaw","link_ms","ms_replay_ok"]})
for a,b in [("t","stamp"),("t","wall"),("t","t_cap"),("stamp","t_cap"),("t_cap","wall"),("stamp","wall")]:
    A=arr(a);B=arr(b);m=~np.isnan(A)&~np.isnan(B)
    d=(B[m]-A[m])*1000
    print("%s->%s mean %.1fms med %.1f p5 %.1f p95 %.1f"%(a,b,np.mean(d),np.median(d),np.percentile(d,5),np.percentile(d,95)))
# lag cross corr in seconds using wall
def xcorr_lag(a,b,maxlag=30):
    A=arr(a);B=arr(b); out=[]
    for lag in range(-maxlag,maxlag+1):
        if lag>=0: x=A[lag:]; y=B[:len(B)-lag]
        else: x=A[:len(A)+lag]; y=B[-lag:]
        m=~np.isnan(x)&~np.isnan(y)
        if m.sum()>50:
            xv=x[m];yv=y[m]
            if np.std(xv)>1e-9 and np.std(yv)>1e-9:
                out.append((lag,round(float(np.corrcoef(xv,yv)[0,1]),3)))
    return sorted(out,key=lambda z:-abs(z[1]))[:4]
print("xcorr tx_pitch vs state_pitch",xcorr_lag("tx_pitch","state_pitch"))
print("xcorr pitch_cmd vs tx_pitch",xcorr_lag("pitch_cmd","tx_pitch"))
print("xcorr tx_yaw vs state_yaw",xcorr_lag("tx_yaw","state_yaw"))
print("xcorr pitch_raw vs pitch_cmd",xcorr_lag("pitch_raw","pitch_cmd"))
print("xcorr pitch_raw vs c_dpitch",xcorr_lag("pitch_raw","c_dpitch"))
print("xcorr state_pitch vs tx_pitch(+1..)",xcorr_lag("state_pitch","tx_pitch"))
# per-frame relationship: is tx_pitch a lagged/limited version of pitch_cmd?
pc=arr("pitch_cmd"); tx=arr("tx_pitch"); st=arr("state_pitch")
print("tx_pitch-pitch_cmd mean %.3f std %.3f"%(np.nanmean(tx-pc),np.nanstd(tx-pc)))
print("state_pitch-tx_pitch mean %.3f std %.3f"%(np.nanmean(st-tx),np.nanstd(st-tx)))
