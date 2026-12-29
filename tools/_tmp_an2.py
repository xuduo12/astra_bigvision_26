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
C={}
for k in ["pitch_cmd","pitch_raw","tx_pitch","state_pitch","c_err_pitch","c_dpitch","yaw_cmd","c_err_yaw","dist_filt_m","age_ms","loop_ms","pitch_drop_comp_deg","pitch_aim_bias_deg","servo_aim","mean","exp_us","gain_p","gain_y","fps","ms_replay_T","pitch_cmd","status","fault"]:
    C[k]=arr(k)
C["lock"]=arr("lock"); C["lsw"]=arr("lock_switch"); C["dets"]=arr("dets")
# lock switch count & whether pitch jumps at switch
lsw=C["lsw"]; sw=np.where(np.diff(lsw)!=0)[0]+1
print("lock_switch events",len(sw),"at t", [round(float(t[i]),2) for i in sw[:20]])
for i in sw[:15]:
    print("  sw@%.2f pitch_cmd before %.3f after %.3f delta %.3f | pitch_raw %.3f -> %.3f"%(t[i], C["pitch_cmd"][max(0,i-1)], C["pitch_cmd"][min(len(t)-1,i+2)], C["pitch_cmd"][min(len(t)-1,i+2)]-C["pitch_cmd"][max(0,i-1)], C["pitch_raw"][max(0,i-1)], C["pitch_raw"][min(len(t)-1,i+2)]))
# correlation matrix selected
def corr(a,b):
    m=~np.isnan(a)&~np.isnan(b)
    if m.sum()<30: return np.nan
    return float(np.corrcoef(a[m],b[m])[0,1])
print("\ncorr with pitch_cmd / pitch_raw / c_err_pitch:")
for k in ["yaw_cmd","servo_aim","dist_filt_m","age_ms","loop_ms","mean","fps","dets","lock","lsw","exp_us"]:
    print("  %-18s pc %6.3f pr %6.3f errp %6.3f"%(k,corr(C[k],C["pitch_cmd"]),corr(C[k],C["pitch_raw"]),corr(C[k],C["c_err_pitch"])))
# yaw rate vs pitch
dy=np.gradient(C["yaw_cmd"],t)
print("corr dyaw/dt vs pitch_cmd", corr(dy,C["pitch_cmd"]), "vs errp", corr(dy,C["c_err_pitch"]))
# dets distribution
print("dets counts", {int(v):int((C["dets"]==v).sum()) for v in np.unique(C["dets"]) if not np.isnan(v)})
# lock switch every frame?
print("lock_switch mean",np.nanmean(C["lsw"]),"nonzero",int(np.nansum(C["lsw"]>0)))
# window
i0=int(sys.argv[2]) if len(sys.argv)>2 else 0
n=int(sys.argv[3]) if len(sys.argv)>3 else 100
print("\nidx  t    pr      pc      tx      st    errp  dyaw   dist  dets lsw  age")
for i in range(i0,min(len(t),i0+n)):
    print("%4d %6.2f %7.3f %7.3f %7.3f %7.3f %6.3f %6.3f %5.2f %3d  %2d %5.0f"%(
        i,t[i],C["pitch_raw"][i],C["pitch_cmd"][i],C["tx_pitch"][i],C["state_pitch"][i],
        C["c_err_pitch"][i],dy[i],C["dist_filt_m"][i],C["dets"][i],C["lsw"][i],C["age_ms"][i]))
