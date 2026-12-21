"""Descriptive residual calibration and frozen-checkpoint gradients. No optimizer."""
import json
from pathlib import Path
import sys
import math
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from physmard_direct_profile import load_profile
from models.foot_contact.geometry import support_point_positions, foot_frame, flat_ankle_to_toe_angle
from models.foot_contact.semantics import support_indices, classify_contact_transitions, STICK, SLIDE
from utils.motion_process import recover_from_ric
from models.PhysMARD import PENETRATION_HEIGHT_BIAS_M, PENETRATION_HEIGHT_SIGMA_M
from archived_metrics import metrics

HERE=Path(__file__).parent
CACHE=Path('/disk3/jaehoon/full_dataset_contact_20261221')
DATA=Path('/disk4/jaehoon/HumanML3D')
ARCHIVE=Path('/disk1/jaehoon/direct_only_contact_training_20261222/generation')


def collect(world, geometry, states, scales, stage, timestep, store, model):
    # Inputs are unpadded, one source. Match contact_sticking_residual conventions.
    t=len(world)
    a=world[:,[7,8]].transpose(0,1)
    b=world[:,[10,11]].transpose(0,1)
    pts=support_point_positions(a,b,geometry.reshape(2,6))
    idx=support_indices(states)
    selected=pts.gather(2,idx[...,None,None].expand(-1,-1,1,3)).squeeze(2)
    height=selected[...,1]
    pitch=foot_frame(a,b)[-1][...,0]
    flat=(states==1)|(states==2)
    air=states==0
    hm=torch.where(air,scales['air_height_mean'],0.)
    hs=torch.where(air,scales['air_height_sd'],scales['contact_height_sd'])
    pm=torch.where(flat,flat_ankle_to_toe_angle(geometry.reshape(2,6))[:,None],scales['other_pitch_mean'])
    ps=torch.where(flat,scales['flat_pitch_sd'],scales['other_pitch_sd'])
    def add(name,mask,value,mean,sd):
        if not mask.any():return
        v=value[mask]; m=torch.broadcast_to(mean,value.shape)[mask]; sd=torch.broadcast_to(sd,value.shape)[mask]
        key=f'{stage}|{timestep}|{name}'
        store.setdefault(key,[]).append(torch.stack((v,m,sd),-1).cpu().numpy())
    for state in range(7):
        mask=states==state
        add(f'height_state{state}',mask,height,hm,hs)
        add(f'pitch_state{state}',mask,pitch,pm,ps)
    dst=idx[:,1:,None,None].expand(-1,-1,1,3)
    vel=(pts[:,1:].gather(2,dst)-pts[:,:-1].gather(2,dst)).squeeze(2)/.05
    tc=classify_contact_transitions(states[:,:-1],states[:,1:])
    sd=torch.where(tc==STICK,scales['stick_speed_sd'],
         torch.where(tc==SLIDE,scales['slide_speed_sd'],scales['free_speed_sd']))
    for k,name in ((STICK,'stick'),(SLIDE,'slide'),(2,'free')):
        mask=tc==k
        for axis,i in (('x',0),('z',2)):
            add(f'velocity_{name}_{axis}',mask,vel[...,i],torch.zeros_like(sd),sd)
        # Magnitude has a Rayleigh reference for independent isotropic Gaussian axes.
        add(f'speed_{name}_rayleigh',mask,vel[...,[0,2]].norm(dim=-1),torch.zeros_like(sd),sd)
    y=world[:,[7,10,8,11],1]
    bias=PENETRATION_HEIGHT_BIAS_M
    sigma=PENETRATION_HEIGHT_SIGMA_M
    add('penetration_joint_height',torch.ones_like(y,dtype=torch.bool),y,
        torch.full_like(y,bias),torch.full_like(y,sigma))
    lengths=torch.tensor([t],device=world.device)
    terms=model.contact_sticking_residual(world[None],geometry.reshape(1,2,6),states[None],
        lengths,contact_calibration=scales,return_terms=True)
    pen=model.ground_penetration_nll(world[None],lengths,
        torch.tensor([0 if timestep=="none" else int(timestep)],device=world.device))
    return dict(height_nll=float(terms['height_nll'].mean()),
                pitch_nll=float(terms['pitch_nll'].mean()),
                velocity_nll=float(terms['velocity_nll'].mean()),
                optional_penetration_nll=float(pen))


def summarize(values,name):
    x,m,s=values.T
    z=(x-m)/s
    if 'rayleigh' in name:
        # Magnitude is Rayleigh(scale=s), not a zero-mean normal.
        r=np.maximum(x/s,1e-12)
        nll=np.log(s)-np.log(r)+.5*r*r
        coverage=float((r<=math.sqrt(-2*math.log(.05))).mean())
        reference='Rayleigh scale; upper 95% bound'
    elif 'penetration_joint_height' in name:
        nll=-torch.special.log_ndtr(torch.from_numpy(z)).numpy()
        coverage=float((z>=0).mean())
        reference='probit clearance likelihood; fraction above bias (nominal not 95%)'
    else:
        nll=.5*z*z+np.log(s)+.5*math.log(2*math.pi)
        coverage=float((np.abs(z)<=1.95996398454).mean())
        reference='Gaussian central 95% interval'
    return dict(n=len(x),target_mean_average=float(m.mean()),target_sd_average=float(s.mean()),
                empirical_mean=float(x.mean()),empirical_sd=float(x.std()),
                standardized_mean=float(z.mean()),standardized_sd=float(z.std()),
                standardized_quantiles=np.quantile(z,[.025,.5,.975]).tolist(),
                coverage=coverage,reference=reference,mean_nll=float(nll.mean()))


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    d='cuda:0'
    model,ae,teacher,_=load_profile(device=d)
    model.encode_text=lambda x:x
    ds=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    panel=json.loads((HERE/'panel_manifest.json').read_text())['rows']
    scales=teacher.scales()
    store={}
    nll_by_source=[]
    reference_checks=[]
    comparison=[]
    for start in range(0,len(panel),4):
        rows=panel[start:start+4]
        ar=np.load(ARCHIVE/f'step_02000_{start:03d}.npz')
        lens=torch.tensor(ar['lengths'],device=d).long()
        nt=int(lens.max())
        raw=torch.zeros(len(rows),nt,67,device=d)
        for j,row in enumerate(rows):
            i,_,a,b=row['entry']
            if b-a>196:b=a+196
            length=int(lens[j])
            mid=ds['motions'][i]['mid']
            raw[j,:length]=torch.from_numpy(np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[a:a+length,:67].astype('float32')).to(d)
        z=ae.encode((raw-mu)/sd)
        lengths=lens//4
        text=emb[[r['entry'][1] for r in rows]].to(d,dtype=torch.float32)
        states=torch.tensor(ar['states'],device=d).long()
        geom=teacher.smpl_mean.reshape(1,12).expand(len(rows),-1)
        recon=ae.decode_for_valid_lengths(z,lengths)
        worlds={'recorded':recover_from_ric(raw,22),
                'ae':recover_from_ric(recon*sd+mu,22),
                'generated':torch.tensor(ar['world'],device=d)}
        reference=torch.tensor(ar['reference'],device=d)
        for j,L in enumerate(lens.tolist()):
            reference_checks.append(float((worlds['recorded'][j,:L]-reference[j,:L]).abs().max()))
            for stage in ('recorded','ae'):
                comparison.append(dict(source=rows[j]['source'],stage=stage,
                    metrics=metrics(worlds[stage][j,:L],geom[j],states[j,:,:L],{k:float(v) for k,v in scales.items()})))
        for stage,world in worlds.items():
            for j,L in enumerate(lens.tolist()):
                nll=collect(world[j,:L],geom[j],states[j,:,:L],scales,stage,'none',store,model)
                nll_by_source.append(dict(source=rows[j]['source'],stage=stage,timestep=None,**nll))
        for t in (0,12,25,49):
            torch.manual_seed(2026122106+start+t)
            noise=torch.randn_like(z)
            _,_,_,_=None,None,None,None
            motion,_,_,_=model.differentiable_physics_proxy(z,text,lengths,
                decoder=lambda v:ae.decode_for_valid_lengths(v,lengths),
                mean=mu,std=sd,geometry=geom,contact_states=states,contact_calibration=scales,
                sequence_t=torch.full((len(rows),),t,device=d),noise=noise)
            world=recover_from_ric(motion*sd+mu,22)
            for j,L in enumerate(lens.tolist()):
                nll=collect(world[j,:L],geom[j],states[j,:,:L],scales,'proxy',str(t),store,model)
                nll_by_source.append(dict(source=rows[j]['source'],stage='proxy',timestep=t,**nll))
    summary={k:summarize(np.concatenate(v),k) for k,v in store.items()}
    (HERE/'physical_residuals.json').write_text(json.dumps(dict(
        scope='48 archived sources; fixed plans; pooled observations descriptive, not independent samples',
        units='meters, radians, meters/second; native 20 Hz',
        penetration='Optional historical probit, t=0 scale here; actual implementation scales sigma by alpha_bar',
        max_recorded_archive_difference_m=max(reference_checks), reference_metrics=comparison,
        nll_by_source=nll_by_source,
        scales={k:float(v) for k,v in scales.items()},results=summary),indent=2)+'\n')


if __name__=='__main__':main()
