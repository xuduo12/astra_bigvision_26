"""最终推荐参数（yaw: lam=20 K=6 phi=0.10；pitch: lam=20 K=6 phi=0.10 + 积分）
的 MIT vs SMC 对比汇总（修正速度低通后）。"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smc_vs_mit_sim as S

TAU_LSB = S.TAU_LSB

class SMCv:
    """最终版：速度反馈一阶低通(fc≈0.30/拍@200Hz)，τ=ff+int+b*ref_v+J*lam*(om_f-ref_v)-K*sat((om_f-ref_v+lam*e)/phi)"""
    def __init__(self, lam, K, phi, J, b, ki=0.0, i_gate=0.03, i_min=-2.2, i_max=3.5, fc=0.30):
        self.lam,self.K,self.phi,self.J,self.b=lam,K,phi,J,b
        self.ki,self.i_gate,self.i_min,self.i_max,self.fc=ki,i_gate,i_min,i_max,fc
        self.om_f=0.0; self.init=False; self.i_out=0.0; self.last_tau=0.0
    def __call__(self, th, om, ref, ref_v, ref_a, ff, dt):
        if not self.init: self.om_f=om; self.init=True
        self.om_f += self.fc*(om-self.om_f)
        e=th-ref
        if self.ki>0 and abs(e)<self.i_gate:
            self.i_out=float(np.clip(self.i_out+self.ki*e*dt,self.i_min,self.i_max))
        de=self.om_f-ref_v
        s=de+self.lam*e
        tau=ff+self.i_out+self.b*ref_v+self.J*self.lam*de - self.K*max(-1.0,min(1.0,s/self.phi))
        self.last_tau=S.quant_tau(tau)
        return self.last_tau

def run(ctrl, plant, tg, ref, ref_v, dist=None, skip=0.3):
    p=S.Plant(**plant)
    n=len(tg); ths=np.empty(n); errs=np.empty(n); taus=np.empty(n)
    for k in range(n):
        tau=ctrl(p.th,p.om,float(ref[k]),float(ref_v[k]),0.0,0.0,S.DT)
        p.step(tau, dist(tg[k]) if dist else 0.0, S.DT)
        ths[k]=p.th; taus[k]=tau; errs[k]=p.th-ref[k]
    i0=int(skip/S.DT); e=errs[i0:]
    return dict(rms=float(np.sqrt(np.mean(e**2))), p90=float(np.percentile(np.abs(e),90)),
                maxe=float(np.max(np.abs(e))),
                chatter=float(np.sqrt(np.mean(np.diff(taus[i0:])**2))))

def main():
    out={}
    tg,ref=S.load_yaw_ref(8.0); vf,_=S.filt_ref(tg,ref)
    cases={
        "yaw_track_nodist": (None,),
        "yaw_track_dist2Nm5Hz": (lambda t: 2.0*math.sin(2*math.pi*5*t),),
    }
    print("=== yaw（推荐 SMC: lam=20 K=6 phi=0.10；MIT kp220 kd2.5） ===")
    for cname,(dist,) in cases.items():
        rows={}
        for tag,ctrl in [("MIT",S.MITCtrl(S.KP_YAW,S.KD_YAW)),
                         ("SMC",SMCv(20,6,0.10,S.YAW["J"],S.YAW["b"]))]:
            r=run(ctrl,S.YAW,tg,ref,vf,dist=dist)
            rows[tag]={k:float(np.degrees(v)) if k!="chatter" else v for k,v in r.items()}
            print(f"  {cname:24s} {tag}: RMS={np.degrees(r['rms']):.4f}° p90={np.degrees(r['p90']):.4f}° "
                  f"max={np.degrees(r['maxe']):.3f}° 抖振={r['chatter']:.2f}")
        out[cname]=rows
    # 阶跃
    tg0=np.arange(0,1.0,S.DT); ref0=np.full_like(tg0,0.05); v0,_=S.filt_ref(tg0,ref0)
    print("\n=== yaw 阶跃 0.05rad ===")
    for tag,ctrl in [("MIT",S.MITCtrl(S.KP_YAW,S.KD_YAW)),("SMC",SMCv(20,6,0.10,S.YAW["J"],S.YAW["b"]))]:
        r=run(ctrl,S.YAW,tg0,ref0,v0,skip=0.6)
        print(f"  {tag}: 末段RMS={np.degrees(r['rms']):.4f}° 抖振={r['chatter']:.2f}")
        out["yaw_step_"+tag]={k:float(np.degrees(v)) if k!="chatter" else v for k,v in r.items()}
    # pitch 阶跃
    tg2=np.arange(0,1.2,S.DT); ref2=np.full_like(tg2,0.02); v2,_=S.filt_ref(tg2,ref2)
    print("\n=== pitch 阶跃 0.02rad（重力前馈误差 +0.3N·m） ===")
    for tag,ctrl in [("MIT+ki40",S.MITCtrl(S.KP_PITCH,S.KD_PITCH,ki=40.0)),
                     ("SMC+ki40",SMCv(20,6,0.10,S.PITCH["J"],S.PITCH["b"],ki=40.0))]:
        r=run(ctrl,S.PITCH,tg2,ref2,v2,skip=0.8)
        print(f"  {tag:10s}: RMS={np.degrees(r['rms']):.4f}° p90={np.degrees(r['p90']):.4f}° max={np.degrees(r['maxe']):.3f}°")
        out["pitch_step_"+tag]={k:float(np.degrees(v)) if k!="chatter" else v for k,v in r.items()}
    os.makedirs(S.OUT,exist_ok=True)
    with open(os.path.join(S.OUT,"final_compare.json"),"w",encoding="utf-8") as f:
        json.dump(out,f,ensure_ascii=False,indent=2)
    print("\nsaved:",os.path.join(S.OUT,"final_compare.json"))

if __name__=="__main__": main()
