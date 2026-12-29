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
b=arr("pitch_aim_bias_deg"); d=arr("pitch_drop_comp_deg"); pr=arr("pitch_raw"); pc=arr("pitch_cmd")
print("bias unique", sorted(set(np.round(b[~np.isnan(b)],3)))[:10], "count 0:",int((b==0).sum()),"n",len(b))
nz=np.where(b==0)[0]
print("bias==0 idx first", nz[:10], "t", [round(rows[i]["t"],2) for i in nz[:10]])
print("bias==0 last idx", nz[-5:] if len(nz) else None)
# where are bias zero: tail?
if len(nz): print("tail? min idx",nz.min(),"max",nz.max(),"len rows",len(rows))
# check pitch_aim_bias vs pitch_raw step when bias switches
idx=np.where(np.diff(b)!=0)[0]+1
print("bias changes",len(idx),[(round(rows[i]["t"],2), round(b[i-1],2), round(b[i],2), round(pr[i]-pr[i-1],2)) for i in idx[:10]])
# count frames fire_cmd true via trace? use fire_events summary only
