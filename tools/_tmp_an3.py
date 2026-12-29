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
def arr(k): return np.array([np.nan if r.get(k) is None else float(r.get(k)) for r in rows])
pr=arr("pitch_raw"); pc=arr("pitch_cmd"); dets=arr("dets"); T=arr("ms_replay_T"); ok=arr("ms_replay_ok")
print("ms_replay_T", np.nanmin(T), np.nanmedian(T), np.nanmax(T), "ok mean", np.nanmean(ok))
for d in [1,2]:
    m=dets==d
    print("dets=%d n=%d pitch_raw mean %.3f std %.3f min %.2f max %.2f | pitch_cmd mean %.3f std %.3f | c_err mean %.3f"%(d,m.sum(),np.nanmean(pr[m]),np.nanstd(pr[m]),np.nanmin(pr[m]),np.nanmax(pr[m]),np.nanmean(pc[m]),np.nanstd(pc[m]),np.nanmean(arr("c_err_pitch")[m])))
# autocorrelation of pitch_cmd
v=pc.copy(); m=~np.isnan(v); v=v[m]; v=v-np.mean(v)
best=[]
for lag in range(2,80):
    best.append((lag,round(float(np.corrcoef(v[:-lag],v[lag:])[0,1]),3)))
print("autocorr pitch_cmd (lag frames:corr)", sorted(best,key=lambda z:-z[1])[:8])
# print a 60-frame sample with dets to see square pattern
i0=len(t)//2
print("idx t pr pc dets lsw lock")
for i in range(i0,i0+60):
    print("%4d %6.2f %7.3f %7.3f %d %d %d"%(i,t[i],pr[i],pc[i],int(dets[i]),int(arr("lock_switch")[i] or 0),int(arr("lock")[i] or 0)))
# what jumps: consecutive diff of pitch_raw vs dets changes
dp=np.diff(pr); dm=(np.diff(dets)!=0)
print("mean |dpitch_raw| when dets changes %.3f, else %.3f"%(np.nanmean(np.abs(dp[dm])),np.nanmean(np.abs(dp[~dm]))))
# links to status/fault/at_target
print("status", np.unique(arr("status"),return_counts=True))
