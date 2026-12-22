"""Equal velocity-RMS synthetic trajectories; no fitted parameters."""
import argparse,json
from pathlib import Path
import torch
from models.correlated_sticking import sticking_nll

def main():
    p=argparse.ArgumentParser();p.add_argument('--sigma-position',type=float,required=True)
    p.add_argument('--sigma-stick',type=float,default=0.032643504440784454);p.add_argument('--velocity-rms',type=float,default=.05)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    t=torch.arange(21,dtype=torch.double)
    paths=dict(glide=t,parabola=t**2,return_glide=torch.sin(torch.pi*t/20),
               brief_return=torch.where(t<=3,t,torch.where(t<=6,6-t,0.)),
               alternating=(-1.)**t)
    rows={}
    for k,p in paths.items():
        p=(p-p[0]);p=p*(a.velocity_rms/(torch.diff(p).square().mean().sqrt()/.05))
        v=torch.diff(p)/.05
        vv=torch.stack((v,torch.zeros_like(v)),-1)[None,None]
        mask=torch.ones(1,1,len(v),dtype=torch.bool)
        rows[k]=dict(velocity_rms_m_s=float(v.square().mean().sqrt()),
          excursion_m=float(p.abs().max()),endpoint_m=float(p[-1].abs()),
          duration_s=len(v)*.05,
          independent=float(sticking_nll(vv,mask,a.sigma_stick,0.)),
          correlated=float(sticking_nll(vv,mask,a.sigma_stick,a.sigma_position)))
    a.out.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
