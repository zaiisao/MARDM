"""Matched teacher-forced and native generation velocity diagnostics."""
import gzip,json,math
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from models.MARDM import MARDM
from models.nelbo import reduce_sequence_vlb
from models.root_velocity_oracle import root_velocity,enforce_root_velocity
from research.complete_root_velocity_oracle.common import panel_batches,variant_velocity,extra_measure
from research.oracle_root_velocity.probe import components
from utils.motion_process import recover_from_ric

KINDS=('correct','zero','half','increased','shifted','other')

def prepare_panel(s,val):
    batches=list(panel_batches(s,val,[0,20,40]))
    entries=[(start+j,int(L),v[j,1:L].detach().clone())
             for start,_,_,_,_,lens,_,v,_,_ in batches for j,L in enumerate(lens.tolist())]
    n=len(entries)
    # Exact minimum-duration-mismatch derangement, independent of model outputs.
    from scipy.optimize import linear_sum_assignment
    cost=np.abs(np.array([e[1] for e in entries])[:,None]-np.array([e[1] for e in entries])[None,:]).astype(float)
    np.fill_diagonal(cost,1e9)
    ii,jj=linear_sum_assignment(cost)
    other={entries[i][0]:entries[j] for i,j in zip(ii,jj)}
    result=[]
    for start,batch,_,raw,ref,lens,st,v,txt,g in batches:
        ov=torch.zeros_like(v);mapping=[]
        for j,L in enumerate(lens.tolist()):
            src,sl,seq=other[start+j]
            assert src!=start+j
            resized=F.interpolate(seq.T[None],size=L-1,mode='linear',align_corners=True)[0].T
            ov[j,1:L]=resized
            mapping.append(dict(source=batch[j]['source'],other_panel_index=src,
                                source_frames=L,other_frames=sl))
        result.append((start,batch,raw,ref,lens,st,v,ov,txt,g,mapping))
    return result

def condition(v,ov,lens,kind):
    return ov if kind=='other' else variant_velocity(v,lens,kind)

def rms(x):
    return float(x.square().sum(-1).mean().sqrt()*100) if x.numel() else None

def direction(delta,expected):
    den=float(expected.square().sum())
    dn=float(delta.square().sum())
    dot=float((delta*expected).sum())
    return dict(projection=dot/den if den>1e-12 else None,
                cosine=dot/math.sqrt(den*dn) if den*dn>1e-20 else None)

@torch.no_grad()
def teacher(s,panel):
    was=s.m.training;s.m.eval();rows=[]
    T=s.m.DiffMLPs.train_diffusion.num_timesteps
    times=sorted(set([0,T//4,T//2,3*T//4,T-1]))
    with torch.random.fork_rng(devices=[s.d.index]):
        for start,batch,raw,ref,lens,st,v,ov,txt,g,_ in panel:
            l=lens//4;frames=int(l.max())*4;st=st[...,:frames]
            z=s.ae.encode((raw-s.mu)/s.sd)
            gt=components(ref[:,:frames],g,st,lens)
            for t in times:
                preds={};metrics={}
                for kind in KINDS:
                    vel=condition(v,ov,lens,kind)[:,:frames]
                    torch.manual_seed(92000+start);torch.cuda.manual_seed_all(92000+start)
                    per=[]
                    def reduce(*args,**kwargs):
                        out=reduce_sequence_vlb(*args,**kwargs);per.append(out[1]);return out
                    forward=s.m.DiffMLPs.forward
                    def fixed_time(*args,**kwargs):
                        kwargs['t']=torch.full((kwargs['target'].shape[0],),t,device=s.d,dtype=torch.long)
                        return forward(*args,**kwargs)
                    with patch.object(s.m.DiffMLPs,'forward',side_effect=fixed_time), \
                         patch('models.nelbo.reduce_sequence_vlb',side_effect=reduce):
                        _,pred,mask,valid,vlb=MARDM.forward_loss(s.m,z,txt,l,geometry=g,
                            contact_states=st,root_velocity=vel,return_prediction=True,return_vlb=True)
                    assert len(per)==1
                    ps=[components(recover_from_ric(s.ae.decode_for_valid_lengths(p,l)*s.sd+s.mu,22),
                                   g,st,lens) for p in pred]
                    vf=torch.stack([p['vf'] for p in ps]);vr=torch.stack([p['vr'] for p in ps])
                    u=torch.stack([p['u'] for p in ps])
                    preds[kind]=vf
                    mse=((pred-z[None]).square()*mask[None,:,None,:]).sum((0,2,3))
                    mse=mse/(mask.sum(1)*z.shape[1]*pred.shape[0]).clamp_min(1)
                    metrics[kind]=[]
                    for j,L in enumerate(lens.tolist()):
                        edge=gt['edge'][j];stick=gt['stick'][j]
                        metrics[kind].append(dict(reconstruction_nll=float(per[0][j]),native_mse=float(mse[j]),
                            root_error_cm_s=rms((vr[:,j]-gt['vr'][j])[:,edge]),
                            relative_error_cm_s=rms((vf[:,j]-gt['vf'][j])[:,stick]),
                            stick_cm_s=rms(u[:,j][:,stick])))
                for j,r in enumerate(batch):
                    mask=gt['stick'][j]
                    if not mask.any():continue
                    correct=preds['correct'][:,j,mask]
                    for kind in KINDS:
                        delta=correct-preds[kind][:,j,mask]
                        expected=-(v[j,1:frames]-condition(v,ov,lens,kind)[j,1:frames])
                        expected=expected[None].expand_as(preds[kind][:,j])[...,mask,:]
                        rows.append(dict(source=r['source'],timestep=t,condition=kind,
                            **metrics[kind][j],direction=direction(delta,expected)))
    s.m.train(was);s.m.clip_model.eval()
    return dict(timesteps=times,rows=rows,
        note='Same masks and Gaussian draws for all conditions and timesteps; NLL is the production uniform-timestep estimator evaluated at fixed t. MSE is selected-token mean.')

@torch.no_grad()
def generation(s,panel,semantic):
    was=s.m.training;s.m.eval();rows=[];responses=[]
    sc={k:float(v) for k,v in s.teacher.scales().items()}
    with torch.random.fork_rng(devices=[s.d.index]):
        for start,batch,raw,ref,lens,st,v,ov,txt,g,_ in panel:
            l=lens//4;T=int(l.max())*4;st=st[...,:T]
            ps={}
            for kind in KINDS:
                if kind=='other':continue
                vel=condition(v,ov,lens,kind)[:,:T]
                torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
                pri=torch.rand(len(batch),int(l.max()),device=s.d)
                z=s.m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=pri,root_velocity=vel)
                dec=s.ae.decode_for_valid_lengths(z,l)
                world=recover_from_ric(dec*s.sd+s.mu,22)
                fixed=enforce_root_velocity(world,vel)
                p=components(world,g,st,lens);ps[kind]=p
                scores=torch.nn.functional.cosine_similarity(semantic.encode_motion(dec,lens),
                    semantic.encode_text([r['caption'] for r in batch])).tolist()
                for j,L in enumerate(lens.tolist()):
                    for mode,w in [('native',world[j,:L]),('enforced',fixed[j,:L])]:
                        row=extra_measure(w,ref[j,:L],g[j],st[j,:,:L],sc)
                        row.update(source=batch[j]['source'],condition=kind,root_mode=mode,
                            text_cosine=scores[j],text_score_basis='native latent',
                            supplied_root_error_cm_s=rms((root_velocity(w[None])[0,1:]-
                                vel[j,1:L])),
                            enforced_max_error_m_s=float((root_velocity(fixed[j:j+1,:L])[0,1:]-vel[j,1:L]).abs().max()))
                        rows.append(row)
            for j,r in enumerate(batch):
                mask=ps['correct']['stick'][j]
                if not mask.any():continue
                for kind,p in ps.items():
                    if kind=='correct':continue
                    delta=ps['correct']['vf'][j][mask]-p['vf'][j][mask]
                    dv=-(v[j,1:T]-condition(v,ov,lens,kind)[j,1:T])
                    expect=dv[None].expand(2,-1,-1)[mask]
                    root_delta=ps['correct']['vr'][j][mask]-p['vr'][j][mask]
                    responses.append(dict(source=r['source'],condition=kind,
                        relative_change_cm_s=rms(delta),direction=direction(delta,expect),
                        native_root_change_cm_s=rms(root_delta),
                        native_root_direction=direction(root_delta,-expect)))
            from research.canonical_corrected_training.evaluate import plans,direction as contact_direction
            variants=plans(st,lens)
            worlds={}
            for mode in ('correct','shifted','side_swapped'):
                torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
                pri=torch.rand(len(batch),int(l.max()),device=s.d)
                z=s.m.generate(txt,l,18,1.,geometry=g,contact_states=variants[mode],
                    initial_priorities=pri,root_velocity=v[:,:T])
                worlds[mode]=recover_from_ric(s.ae.decode_for_valid_lengths(z,l)*s.sd+s.mu,22)
            for j,L in enumerate(lens.tolist()):
                for mode in ('shifted','side_swapped'):
                    value=contact_direction(worlds['correct'][j,:L],worlds[mode][j,:L],
                        g[j],st[j,:,:L],variants[mode][j,:,:L])
                    responses.append(dict(source=batch[j]['source'],condition='contact_'+mode,
                                          contact_response=value))
    s.m.train(was);s.m.clip_model.eval()
    return dict(rows=rows,responses=responses,cfg=1.,mar=18,ddpm=50,
        note='Enforced views integrate the supplied condition. Text scores use native latent features.')
