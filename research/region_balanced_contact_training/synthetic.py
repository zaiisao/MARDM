"""SMPL-consistent contact fixtures, evaluated without pressure or text labels."""
import json
from pathlib import Path
import numpy as np
import torch
from models.foot_contact.geometry import flat_ankle_to_toe_angle,support_point_positions
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.region_balanced_contact_training.train import STORE,SEEDS
from research.region_balanced_contact_training.chain_fast import marginals
from research.region_balanced_contact_training.prior import FactorPrior
from models.foot_contact.prior import ContactMarkovPrior
from research.region_balanced_contact_training.pressure_metrics import posterior

def fixture(g):
    # Resolve the heel-pad and pad-tip level angles from actual support geometry.
    p=g.reshape(3,2)
    flat=float(flat_ankle_to_toe_angle(g[None])[0])
    tip_cross=float(torch.atan(-(p[1,1]-p[2,1])/(p[1,0]-p[2,0])))
    if tip_cross>=flat:raise ValueError('No feasible forefoot interval for this geometry')
    angles=[flat,flat,(flat+tip_cross)/2,(flat+tip_cross)/2,tip_cross-.18,tip_cross-.18]
    a=[];z=[];labels=[];inside=[]
    for state in range(7):
        theta=-.2 if state==0 else angles[state-1]
        direction=torch.tensor([np.cos(theta),np.sin(theta),0.],dtype=g.dtype)
        t=torch.arange(24,dtype=g.dtype)
        ank=torch.zeros(24,3,dtype=g.dtype)
        ank[:,0]=t*(.015 if state==0 else (.25/20 if state in (2,4,6) else 0))
        toe=ank+.20*direction
        pts=support_point_positions(ank[None],toe[None],g[None])[0]
        if state==0:ank[:,1]+=.12-pts[:,:,1].min();toe[:,1]+=.12-pts[:,:,1].min()
        else:
            sp=0 if state in (1,2) else (1 if state in (3,4) else 2)
            if state in (1,2):sp=0
            offset=pts[:,sp,1].clone()
            ank[:,1]-=offset;toe[:,1]-=offset
        check=support_point_positions(ank[None],toe[None],g[None])[0]
        assert check[...,1].min()>-1e-5, (state,check[...,1].min())
        a.append(ank);z.append(toe);labels.extend([state]*24)
        inside.extend([2<=i<22 for i in range(24)])
    return torch.cat(a)[None],torch.cat(z)[None],np.array(labels),np.array(inside)

@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0';means=load_smpl_buffers()[0].to(d)
    out={}
    for seed in SEEDS:
        for arm in ('A','B','C'):
            sd=torch.load(STORE/f'{arm}_stage2_{seed}.pt',map_location=d,weights_only=True)
            lik=PhysicalObservationLikelihood().to(d);lik.load_state_dict({k:v for k,v in sd.items() if k in dict(lik.named_parameters())})
            prior=(FactorPrior() if arm=='C' else ContactMarkovPrior()).to(d).eval()
            prior.load_state_dict({k.removeprefix('contact_prior.'):v for k,v in sd.items() if k.startswith('contact_prior.')})
            key=f'{arm}_{seed}';out[key]={}
            for noise in (0.,.005):
                cm=np.zeros((7,7),int)
                for side in (0,1):
                    a,z,y,valid=fixture(means[side].cpu())
                    gen=torch.Generator().manual_seed(91)
                    if noise:
                        a=a+noise*torch.randn(a.shape,generator=gen)
                        z=z+noise*torch.randn(z.shape,generator=gen)
                    a,z=a.to(d),z.to(d);s=torch.tensor([side],device=d);g=means[s]
                    l=torch.tensor([a.shape[1]],device=d)
                    f,e=lik.compatibility(a,z,g,l)
                    # No caption exists for synthetic trajectories. Use a fixed zero embedding.
                    ini,edge=prior(torch.zeros(1,512,device=d),g,s,a.shape[1])
                    gamma,_=marginals(ini,f,edge+e,l)
                    pred=gamma[0].argmax(-1).cpu().numpy()
                    cm+=np.bincount(7*y[valid]+pred[valid],minlength=49).reshape(7,7)
                n=cm.sum();idx=np.arange(7);ground=(cm[0,0]+cm[1:,1:].sum())/n
                mask=(idx[:,None]>0)&(idx[None,:]>0)
                stick=lambda v:(v>0)&(v%2==1)
                eq=stick(idx)[:,None]==stick(idx)[None,:]
                out[key][str(noise)]=dict(confusion=cm.tolist(),accuracy=float(cm.trace()/n),
                  grounded_accuracy=float(ground),stick_slide_accuracy_given_grounded_prediction=float(cm[mask&eq].sum()/max(cm[mask].sum(),1)),
                  grounded_prediction_rate_on_ground=float(cm[1:,1:].sum()/cm[1:].sum()))
    (Path(__file__).parent/'synthetic_results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
