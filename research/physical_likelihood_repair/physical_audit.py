"""Geometry-only residual audit; fixed state weights are posterior probabilities, not truth."""
import json
from pathlib import Path
import numpy as np
import torch
from .evaluate import DATA, posterior, SEEDS
from .likelihood import compatibility, VARIANTS
from models.foot_contact.semantics import classify_contact_transitions, STICK, SLIDE
from models.foot_contact.geometry import support_point_positions, foot_frame, flat_ankle_to_toe_angle
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.underpressure_supervised_contact.train_and_eval import load_initial_lik

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    torch.set_num_threads(2);d=a.device
    data=torch.load(DATA+'/dataset_20hz.pt',map_location='cpu',weights_only=False)[a.split]
    g=load_smpl_buffers()[0].to(d);lik=load_initial_lik(SEEDS[0],d).eval()
    q=np.log(np.ones(7)/7);trans=np.broadcast_to(q,(7,7))
    classes=classify_contact_transitions(torch.arange(7)[:,None],torch.arange(7)[None,:]).numpy()
    velocity={v:np.zeros(4) for v in VARIANTS}
    raw={}; raw_speed={}; raw_pitch={}; weighted={v:[] for v in VARIANTS}
    active=((1,),(0,1),(0,1),(1,),(1,),(2,),(2,))
    with torch.no_grad():
        for start in range(0,len(data),64):
            ws=data[start:start+64];ank=torch.stack([w['ankle'] for w in ws]).to(d)
            toe=torch.stack([w['toe'] for w in ws]).to(d);s=torch.tensor([w['side'] for w in ws],device=d)
            lens=torch.tensor([w['len'] for w in ws],device=d);geom=g[s]
            pts=support_point_positions(ank,toe,geom)
            h=pts[...,1].cpu().numpy()
            speed=((pts[:,1:]-pts[:,:-1])[...,[0,2]]*20).norm(dim=-1).cpu().numpy()
            pitch=(foot_frame(ank,toe)[3].squeeze(-1)-flat_ankle_to_toe_angle(geom)[:,None]).cpu().numpy()
            for i,w in enumerate(ws):
                if w['is_stairs']:continue
                for c in range(5):
                    ix=w['cat'].numpy()==c
                    if ix.any():
                        raw.setdefault(str(c),[]).append(h[i,ix])
                        raw_pitch.setdefault(str(c),[]).append(pitch[i,ix])
                    edge_ix=ix[1:] & ix[:-1]
                    if edge_ix.any():raw_speed.setdefault(str(c),[]).append(speed[i,edge_ix])
            for v in VARIANTS:
                f,e=compatibility(lik,ank,toe,geom,lens,v)
                ga,xi,_=posterior(q,trans,f.double().cpu().numpy(),e.double().cpu().numpy())
                for i,w in enumerate(ws):
                    if w['is_stairs']:continue
                    for old in range(7):
                        for new in range(7):
                            c=classes[old,new]
                            if c not in (STICK,SLIDE):continue
                            prob=xi[i,:,old,new]
                            sp=speed[i][:,list(active[new])].mean(-1)
                            ix=0 if c==STICK else 2
                            velocity[v][ix]+=prob.sum()
                            velocity[v][ix+1]+=(prob*sp).sum()
                    # State-weighted physical violations; not independent validation of state identity.
                    for state in range(7):
                        weights=ga[i,:,state]
                        ah=np.abs(h[i][:,list(active[state])]).mean(-1)
                        pen=np.maximum(-h[i],0).mean(-1)
                        if state==0:
                            clear=np.maximum(.02-h[i].min(-1),0)
                        else:clear=np.zeros_like(pen)
                        weighted[v].append([weights.sum(),(weights*ah).sum(),(weights*pen).sum(),
                                             (weights*clear).sum()])
    out={'scope':'Level-ground geometry in meters. Category summaries use measured pressure categories. State-weighted residuals are model-relative; air active absolute height is not a contact error.',
         'point_order':['heel','pad','tip'],'categories':{},'posterior_weighted':{}}
    for c,parts in raw.items():
        x=np.concatenate(parts)
        out['categories'][c]=dict(n=len(x),mean=x.mean(0).tolist(),sd=x.std(0).tolist(),
          quantiles=np.quantile(x,[.01,.05,.5,.95,.99],axis=0).tolist(),
          penetration_over_20mm=(x<-.02).mean(0).tolist(),clearance_over_20mm=(x>.02).mean(0).tolist())
    for c,parts in raw_speed.items():
        x=np.concatenate(parts);out['categories'][c]['horizontal_speed_m_s']=dict(n=len(x),mean=x.mean(0).tolist(),quantiles=np.quantile(x,[.05,.5,.95],axis=0).tolist())
    for c,parts in raw_pitch.items():
        x=np.concatenate(parts);out['categories'][c]['relative_pitch_rad']=dict(mean=float(x.mean()),sd=float(x.std()))
    out['posterior_velocity_m_s']={v:dict(stick=float(a[1]/max(a[0],1e-20)),slide=float(a[3]/max(a[2],1e-20))) for v,a in velocity.items()}
    for v,rows in weighted.items():
        total=np.sum(rows,axis=0);out['posterior_weighted'][v]=dict(active_abs_height_m=float(total[1]/total[0]),
            mean_penetration_m=float(total[2]/total[0]),air_clearance_deficit_m=float(total[3]/total[0]))
    Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
