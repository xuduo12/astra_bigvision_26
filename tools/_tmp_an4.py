import json, numpy as np, sys
p=sys.argv[1]
rows=[]
with open(p) as f:
    for line in f:
        try: d=json.loads(line)
        except: continue
        if d.get("type")=="meta" or "t" not in d: continue
        rows.append(d)
def arr(k): return np.array([np.nan if r.get(k) is None else float(r.get(k)) for r in rows],dtype=float)
pr=arr("pitch_raw"); pc=arr("pitch_cmd"); dets=arr("dets")
dp=np.diff(pr)
idx=[i for i in range(1,len(pr)-1) if not (np.isnan(dp[i-1]) or np.isnan(dp[i])) and abs(dp[i])>0.25]
print("jumps >0.25deg in pitch_raw:",len(idx))
for i in idx[:15]:
    print("  i=%d t=%.2f dets %d->%d dp=%.3f pitch_raw %.3f->%.3f"%(i,rows[i]["t"],dets[i-1] if not np.isnan(dets[i-1]) else -1,dets[i] if not np.isnan(dets[i]) else -1,dp[i],pr[i],pr[i+1]))
dm=np.diff(dets)
print("dets transitions",len(np.where(dm!=0)[0]))
print("|dp| at dets transition mean %.3f, elsewhere %.3f"%(np.nanmean(np.abs(dp[dm!=0])),np.nanmean(np.abs(dp[dm==0]))))
# pitch_cmd oscillation per dets state
print("pitch_raw dets1 mean %.3f dets2 mean %.3f diff %.3f"%(np.nanmean(pr[dets==1]),np.nanmean(pr[dets==2]),np.nanmean(pr[dets==2])-np.nanmean(pr[dets==1])))
print("pitch_cmd dets1 mean %.3f dets2 mean %.3f"%(np.nanmean(pc[dets==1]),np.nanmean(pc[dets==2])))
