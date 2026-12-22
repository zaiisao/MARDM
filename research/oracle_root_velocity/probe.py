"""Frozen root-velocity oracle diagnostic. No persistent parameter updates."""
import argparse,json,math
from pathlib import Path
from unittest.mock import patch
import torch
from models.derived_nll import derived_nll
from models import canonical_objective as co
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK
from physmard_coupling_probe import grads,dot,norm,cosine,actual_first_delta,load_delta
from research.upstream_aligned_continuation.run import Setup,schedule,load_semantic,write
from utils.motion_process import recover_from_ric

def components(world,g,states,lens):
    b,f=world.shape[:2];dev=world.device
    valid=(torch.arange(f,device=dev)[None,None]<lens[:,None,None]).expand(b,2,f)
    st=states[...,:f]
    a=world[:,:,[7,8]].transpose(1,2);t=world[:,:,[10,11]].transpose(1,2)
    a=torch.where(valid[...,None],a,torch.zeros_like(a))
    unit=torch.zeros_like(a);unit[...,0]=1
    t=torch.where(valid[...,None],t,a+unit)
    pts=support_point_positions(a.reshape(b*2,f,3),t.reshape(b*2,f,3),
        g.reshape(b*2,6)).reshape(b,2,f,3,3)
    ix=support_indices(st[...,1:])[...,None,None].expand(-1,-1,-1,1,3)
    p0=pts[:,:,:-1].gather(3,ix).squeeze(3)[...,[0,2]]
    p1=pts[:,:,1:].gather(3,ix).squeeze(3)[...,[0,2]]
    root=world[:,:,0,:][...,[0,2]][:,None].expand(-1,2,-1,-1)
    f0=p0-root[:,:,:-1];f1=p1-root[:,:,1:]
    vr=(root[:,:,1:]-root[:,:,:-1])*20
    vf=(f1-f0)*20
    u=(p1-p0)*20
    edge=valid[...,1:]&valid[...,:-1]
    stick=(classify_contact_transitions(st[...,:-1],st[...,1:])==STICK)&edge
    swing=(st[...,:-1]==0)&(st[...,1:]==0)&edge
    torch.testing.assert_close(u,vr+vf,rtol=2e-4,atol=2e-5)
    return dict(u=u,vr=vr,vf=vf,p0=p0,p1=p1,stick=stick,edge=edge,swing=swing,world=world)

def mean_energy(x,mask):
    return (x.square().sum(-1)*mask).sum()/mask.sum().clamp_min(1)

def measure(parts,gt):
    vals={k:[] for k in ('actual2','oracle2','root2','swing2','body2','root_error2','relative_error2')}
    for p in parts:
        vals['actual2'].append(mean_energy(p['u'],p['stick']))
        vals['oracle2'].append(mean_energy(gt['vr']+p['vf'],p['stick']))
        vals['root2'].append(mean_energy(p['vr'],p['edge']))
        vals['swing2'].append(mean_energy(p['u'],p['swing']))
        vals['root_error2'].append(mean_energy(p['vr']-gt['vr'],p['edge']))
        vals['relative_error2'].append(mean_energy(p['vf']-gt['vf'],p['stick']))
        world=p['world'];valid=p['edge'][:,0]
        body=((world[:,1:]-world[:,:-1])*20).square().sum(-1).mean(-1)
        vals['body2'].append((body*valid).sum()/valid.sum().clamp_min(1))
    return {k:torch.stack(v).mean() for k,v in vals.items()}

def excursion(p):
    rows=[]
    import numpy as np
    mask=p['stick'].detach().cpu().numpy();u=p['u'].detach().cpu().numpy()
    for b in range(mask.shape[0]):
        for foot in range(2):
            d=np.diff(np.pad(mask[b,foot].astype(np.int8),(1,1)))
            for lo,hi in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)):
                x=np.concatenate([np.zeros((1,2)),np.cumsum(u[b,foot,lo:hi]*.05,axis=0)])
                sm=np.stack([np.convolve(np.pad(x[:,k],(2,2),mode='edge'),np.ones(5)/5,'valid') for k in range(2)],-1)
                peak=float(np.linalg.norm(x,axis=-1).max());net=float(np.linalg.norm(x[-1]))
                rows.append((peak,net,float(np.sqrt(np.mean(np.sum((x-sm)**2,axis=-1)))),(hi-lo)*.05))
    if not rows:return dict(episodes=0)
    import numpy as np
    a=np.asarray(rows)
    return dict(episodes=len(rows),mean_peak_cm=float(a[:,0].mean()*100),
        max_peak_cm=float(a[:,0].max()*100),mean_net_cm=float(a[:,1].mean()*100),
        mean_return_excursion_cm=float((a[:,0]-a[:,1]).mean()*100),
        mean_jitter_rms_cm=float(a[:,2].mean()*100),mean_duration_s=float(a[:,3].mean()))

def gd(y,x):
    return torch.autograd.grad(y,x,retain_graph=True,allow_unused=True)

def dotg(a,b):
    terms=[(x*y).sum(dtype=torch.float64) for x,y in zip(a,b) if x is not None and y is not None]
    return float(torch.stack(terms).sum()) if terms else 0.

def capture(s,b,gt):
    z,l,txt,g,st,lens=b;worlds=[];features=[];selected=[]
    original=co.recover_from_ric
    def rec(*a,**kw):
        w=original(*a,**kw);worlds.append(w);return w
    def regularizer(x,**kw):
        features.append(x);return co.generation_regularizers(x,**kw)
    hook=s.m.DiffMLPs.net.register_forward_hook(lambda mod,inp,out:selected.append(out))
    try:
        with patch('models.canonical_objective.recover_from_ric',side_effect=rec), \
             patch('models.derived_nll.generation_regularizers',side_effect=regularizer):
            total,t=derived_nll(s.m,z,txt,l,g,st,decoder=lambda x:s.ae.decode_for_valid_lengths(x,l),
                mean=s.mu,std=s.sd,scales=s.teacher.scales())
    finally:hook.remove()
    assert len(selected)==1 and len(worlds)==len(features)==4
    pred=t['predicted_replicas'].transpose(-1,-2)[:,t['mask']].reshape_as(selected[0])
    torch.testing.assert_close(pred,selected[0],rtol=0,atol=0)
    parts=[components(w,g,st,lens) for w in worlds]
    ss=s.teacher.scales()['stick_speed_sd']
    orig=torch.stack([.5*((p['u']/ss).square().sum(-1)*p['stick']).sum()/len(l) for p in parts]).mean()
    oracle=torch.stack([.5*(((gt['vr']+p['vf'])/ss).square().sum(-1)*p['stick']).sum()/len(l) for p in parts]).mean()
    torch.testing.assert_close(orig,t['velocity'],rtol=4e-6,atol=2e-4)
    metrics=measure(parts,gt)
    return total,t,orig,oracle,metrics,parts,dict(decoded=features,latent=selected,parameter=s.params)

def snapshot(metrics,parts):
    return dict(energy={k:float(v.detach()) for k,v in metrics.items()},
                excursions=[excursion(p) for p in parts])

def inspect(s,b,gt,label,scratch,ae=None):
    d=s.d
    before=(torch.random.get_rng_state(),torch.cuda.get_rng_state(d))
    total,t,orig,oracle,metrics,parts,stages=capture(s,b,gt)
    base=snapshot(metrics,parts)
    row=dict(label=label,base=base,losses=dict(reconstruction=float(t['reconstruction'].detach()),
        original_stick=float(orig.detach()),oracle_stick=float(oracle.detach()),physical=float(t['physical'].detach())),
        stages={})
    def one(p,i):
        return {k:v[i:i+1] for k,v in p.items()}
    substituted=[components(p['world'] +
        (gt['world'][:,:,0:1,:]-p['world'][:,:,0:1,:]),b[3],b[4],b[5]) for p in parts]
    forward={}
    for i in range(len(b[1])):
        ref=one(gt,i)
        entry={}
        for name,ps in [('recorded',[gt]),('ae',[ae]),('predicted',parts),
                        ('root_substitution',substituted)]:
            if ps[0] is None: continue
            sub=[one(p,i) for p in ps]
            entry[name]=snapshot(measure(sub,ref),sub)
        forward[str(i)]=entry
    row['forward_per_source']=forward
    for name,inputs in stages.items():
        og=gd(orig,inputs);qg=gd(oracle,inputs)
        on=math.sqrt(max(dotg(og,og),0));qn=math.sqrt(max(dotg(qg,qg),0))
        r=dict(original_norm=on,oracle_norm=qn,
               cosine=dotg(og,qg)/(on*qn) if on*qn else None,directional={})
        for k,v in metrics.items():
            mg=gd(v,inputs)
            od=-dotg(mg,og);qd=-dotg(mg,qg)
            mn=math.sqrt(max(dotg(mg,mg),0))
            r['directional'][k]=dict(original=od,oracle=qd,metric_norm=mn,
                original_cosine=-od/(mn*on) if mn*on else None,
                oracle_cosine=-qd/(mn*qn) if mn*qn else None)
        for method in ('original','oracle'):
            den=-r['directional']['actual2'][method]
            for k in metrics:
                r['directional'][k][method+'_per_actual_reduction']=r['directional'][k][method]/den if den>0 else None
                own=-r['directional'][method=='original' and 'actual2' or 'oracle2'][method]
                r['directional'][k][method+'_per_own_energy_reduction']=r['directional'][k][method]/own if own>0 else None
        row['stages'][name]=r
        del og,qg,mg
    if scratch:
        # Only the parameter copies are stepped. Original parameters are restored
        # even if a replay fails. All three objectives share this forward draw.
        losses=dict(reconstruction=t['reconstruction'],original=total,
            oracle=t['reconstruction']+t['physical']-t['velocity']+oracle)
        deltas={};adam={}
        for name,loss in losses.items():
            gg=grads(loss,s.params)
            delta,gn,clip=actual_first_delta(s.params,gg,d)
            deltas[name]=delta;adam[name]=dict(gradient_norm=gn,clip=clip,delta_norm=norm(delta))
            del gg
        saved=[p.detach().cpu().clone() for p in s.params]
        del total,t,orig,oracle,metrics,parts,stages,losses
        try:
            with torch.no_grad():
                for name,delta in deltas.items():
                    for p,v,change in zip(s.params,saved,delta):
                        p.copy_(v.to(d) if change is None else (v+change).to(d))
                    torch.random.set_rng_state(before[0]);torch.cuda.set_rng_state(before[1],d)
                    _,_,o,q,m,ps,_=capture(s,b,gt)
                    adam[name]['after']=snapshot(m,ps)
                    adam[name]['original_stick_nll']=float(o);adam[name]['oracle_stick_nll']=float(q)
                    adam[name]['change']={k:float(v)-base['energy'][k] for k,v in m.items()}
        finally:
            with torch.no_grad():
                for p,v in zip(s.params,saved):p.copy_(v)
        row['scratch_adamw']=adam
    return row

def main():
    from physmard_coupling_probe import LOGS
    from physmard_direct_profile import verify_dependencies
    from research.upstream_aligned_continuation.run import DATA,CACHE
    import torch.nn.functional as F
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:2')
    p.add_argument('--batches',type=int,default=8)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    assert 1<=args.batches<=8
    verify_dependencies([DATA/'Mean.npy',DATA/'Std.npy',CACHE/'caption_embs.pt',
        Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')])
    d=torch.device(args.device);s=Setup(d,0.);s.mode()
    semantic=load_semantic(d);del semantic
    batches=schedule(s.tr,2,16)
    rows=[]
    archive={k:json.loads(v.read_text().splitlines()[0]) for k,v in LOGS.items()}
    def save():
        write(args.out,dict(device=str(d),rows=rows,completed=len(rows)==args.batches+2,
            definitions='Energies are mean squared speed (m²/s²); horizontal except body2 (3D joint mean). '
            'Oracle substitutes GT horizontal root velocity only. Four native token replicas averaged. '
            'Directional derivatives use negative raw Euclidean loss gradients; ratios use positive '
            'actual or own energy decrease. Scratch AdamW uses fresh state and restores parameters. '
            'Excursions use destination support, 5-frame edge-padded boxcar jitter, peak from episode start.'))
    for j in range(args.batches):
        seed=13408+j
        if j:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        items=batches[2964+j]
        _,l,txt,g,st,raw,lens=s.adapter.batch(items,seed_value=seed,crop=True)
        valid=torch.arange(raw.shape[1],device=d)[None]<lens[:,None]
        normalized=torch.where(valid[...,None],(raw-s.mu)/s.sd,0.)
        padded=F.pad(normalized,(0,0,0,196-normalized.shape[1]))
        st=F.pad(st,(0,196-st.shape[-1]))
        with torch.no_grad():
            z=s.ae.encode(padded)
            frames=int(l.max())*4
            gtworld=recover_from_ric(F.pad(raw,(0,0,0,196-raw.shape[1]))[:,:frames],22)
            aeworld=recover_from_ric(s.ae.decode_for_valid_lengths(z,l)*s.sd+s.mu,22)
            gt=components(gtworld,g,st,lens)
            ae=components(aeworld,g,st,lens)
        b=(z,l,txt,g,st,lens)
        rng=(torch.random.get_rng_state(),torch.cuda.get_rng_state(d))
        if j==0: first=(b,gt,ae,rng,items)
        row=inspect(s,b,gt,'initial/'+str(j),True,ae)
        row['batch_items']=[repr(v) for v in items]
        if j==0:
            for key,expected in [('reconstruction',archive['joint']['reconstruction']),
                ('original_stick',archive['joint']['velocity']),('physical',archive['joint']['physical'])]:
                assert math.isclose(row['losses'][key],expected,rel_tol=2e-5,abs_tol=2e-5),('archive parity',key,row['losses'][key],expected)
            row['archived_loss_parity']=True
        rows.append(row);save();print(row['label'],'complete',flush=True)
        del b,gt,ae
    b,gt,ae,rng,items=first
    for variant in ('reconstruction25','joint25'):
        raw=load_delta(s,variant)
        with torch.no_grad():
            for p,v in zip(s.params,raw):p.copy_(v)
        del raw
        torch.random.set_rng_state(rng[0]);torch.cuda.set_rng_state(rng[1],d);s.mode()
        row=inspect(s,b,gt,variant,False,ae)
        row['batch_items']=[repr(v) for v in items]
        rows.append(row);save();print(variant,'complete',flush=True)
if __name__=='__main__':main()
