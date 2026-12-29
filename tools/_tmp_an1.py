import json, numpy as np, os, sys
p=sys.argv[1]
rows=[]
with open(p) as f:
    for line in f:
        try: d=json.loads(line)
        except: continue
        if d.get("type")=="meta": continue
        if "t" not in d: continue
        rows.append(d)
print("rows",len(rows))
t=np.array([r["t"] for r in rows])
def arr(k): return np.array([np.nan if r.get(k) is None else float(r.get(k)) for r in rows])
dt=np.diff(t); print("dur %.2f dt_med %.2f fps %.2f"%(t[-1]-t[0],np.median(dt),1/np.mean(dt)))
for k in ["pitch_raw","pitch_cmd","tx_pitch","state_pitch","servo_aim","c_err_pitch","c_dpitch","pitch_drop_comp_deg","pitch_aim_bias_deg","dist_filt_m","age_ms","loop_ms","state_yaw","tx_yaw","yaw_cmd","c_err_yaw","c_dyaw","fps"]:
    v=arr(k)
    if np.all(np.isnan(v)): print(k,"all NaN"); continue
    print("%-22s mean %8.3f std %7.3f min %8.3f max %8.3f p2p %7.3f"%(k,np.nanmean(v),np.nanstd(v),np.nanmin(v),np.nanmax(v),np.nanmax(v)-np.nanmin(v)))
def xcorr(a,b,maxlag=30):
    a=a-np.nanmean(a); b=b-np.nanmean(b); out=[]
    for lag in range(-maxlag,maxlag+1):
        if lag>=0: x=a[lag:]; y=b[:len(b)-lag]
        else: x=a[:len(a)+lag]; y=b[-lag:]
        m=~np.isnan(x)&~np.isnan(y)
        if m.sum()>50:
            xv=x[m]; yv=y[m]
            if np.std(xv)>1e-9 and np.std(yv)>1e-9: out.append((lag,round(float(np.corrcoef(xv,yv)[0,1]),3)))
    return sorted(out,key=lambda z:-abs(z[1]))[:5]
for a,b in [("tx_yaw","state_yaw"),("tx_pitch","state_pitch"),("pitch_cmd","tx_pitch"),("c_err_pitch","pitch_cmd"),("pitch_raw","pitch_cmd"),("servo_aim","pitch_cmd"),("c_dyaw","c_dpitch")]:
    print("xcorr",a,b,xcorr(arr(a),arr(b)))
# detect oscillation: count zero crossings / dominant freq of pitch_cmd
v=arr("pitch_cmd"); v=v[~np.isnan(v)]
if len(v)>20:
    d=np.diff(v); zc=int(((d[:-1]*d[1:])<0).sum())
    print("pitch_cmd zero-crossings",zc,"dur",t[-1]-t[0],"~freq %.2f Hz"%(zc/2/(t[-1]-t[0])))
    # fft
    fs=1/np.median(dt); x=v-np.mean(v)
    F=np.abs(np.fft.rfft(x*np.hanning(len(x)))); fr=np.fft.rfftfreq(len(x),1/fs)
    idx=np.argsort(F)[-6:][::-1]
    print("top freqs", [(round(float(fr[i]),2), round(float(F[i]),1)) for i in idx])
