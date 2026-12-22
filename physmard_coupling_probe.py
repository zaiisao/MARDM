"""Read-only PhysMARD current-NLL coupling diagnostic.
Run from pinned repository root. No model optimizer is stepped; AdamW is
applied to isolated parameter copies solely to reconstruct first-step deltas.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import math
import torch

from models.derived_nll import derived_nll
from models import canonical_objective as co
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices, classify_contact_transitions, STICK
from physmard_direct_profile import sha256, verify_dependencies
from research.upstream_aligned_continuation.run import Setup, schedule, load_semantic, DATA, CACHE

BASE = Path("research/derived_nll_verification")
MANIFESTS = {
    "reconstruction25": BASE/"reconstruction_control_results/checkpoint_manifest.json",
    "joint25": BASE/"results/checkpoint_manifest.json",
}
LOGS = {
    "reconstruction": BASE/"reconstruction_control_results/train_log.jsonl",
    "joint": BASE/"results/train_log.jsonl",
}
METRICS = ('u2','w2','root2','swing2')
LOSSES = ('reconstruction','velocity','physical')


def load_delta(s, variant):
    man = json.loads(MANIFESTS[variant].read_text())
    assert sha256(man['path']) == man['sha256']
    ck = torch.load(man['path'],map_location='cpu',weights_only=False)
    assert list(ck['names']) == list(s.names) and int(ck['step']) == 25
    assert len(ck['raw']) == len(s.params)
    return ck['raw']


def measure(worlds, g, states, lengths):
    """Use actual destination support point; r is world horizontal root velocity.
    f=u-r includes relative motion AND yaw; no ankle-only proxy."""
    roots, us, ws, rels, masks, swingmasks, valids = [],[],[],[],[],[],[]
    for world in worlds:
        b,f,_,_=world.shape
        valid=(torch.arange(f,device=world.device)[None,None]<lengths[:,None,None]).expand(b,2,f)
        st=states[...,:f]
        a=world[:,:,[7,8]].transpose(1,2)
        t=world[:,:,[10,11]].transpose(1,2)
        a=torch.where(valid[...,None],a,torch.zeros_like(a))
        unit=torch.zeros_like(a); unit[...,0]=1
        t=torch.where(valid[...,None],t,a+unit)
        points=support_point_positions(a.reshape(b*2,f,3),t.reshape(b*2,f,3),
                                      g.reshape(b*2,6)).reshape(b,2,f,3,3)
        dest=support_indices(st[...,1:])[...,None,None].expand(-1,-1,-1,1,3)
        u=(points[:,:,1:].gather(3,dest)-points[:,:,:-1].gather(3,dest)).squeeze(3)[...,[0,2]]/.05
        r=(torch.diff(world[:,:,0],dim=1)[..., [0,2]]/.05)[:,None].expand_as(u)
        valid_edge=valid[...,1:] & valid[...,:-1]
        stick=(classify_contact_transitions(st[...,:-1],st[...,1:])==STICK)&valid_edge
        swing=(st[...,:-1]==0)&(st[...,1:]==0)&valid_edge
        roots.append(r); us.append(u); rels.append(u-r); ws.append(2*r-u)
        masks.append(stick); swingmasks.append(swing); valids.append(valid_edge)
    r,u,rel,w,stick,swing,valid=map(torch.stack,(roots,us,rels,ws,masks,swingmasks,valids))
    assert stick.any() and swing.any()
    def avg(x,mask): return (x.square().sum(-1)*mask).sum()/mask.sum()
    return dict(u2=avg(u,stick),w2=avg(w,stick),root2=avg(r,valid),
                swing2=avg(u,swing)),(r,rel,u,w,stick)


def capture(s,b):
    z,l,text,g,st,lens=b
    decoded,worlds,selected=[],[],[]
    original=co.recover_from_ric
    def rec(*a,**kw):
        v=original(*a,**kw); worlds.append(v); return v
    def reg(x,**kw):
        decoded.append(x); return co.generation_regularizers(x,**kw)
    hook=s.m.DiffMLPs.net.register_forward_hook(lambda mod,args,out:selected.append(out))
    try:
        with patch('models.canonical_objective.recover_from_ric',side_effect=rec), \
             patch('models.derived_nll.generation_regularizers',side_effect=reg):
            total,terms=derived_nll(s.m,z,text,l,g,st,decoder=lambda x:s.ae.decode_for_valid_lengths(x,l),
                                      mean=s.mu,std=s.sd,scales=s.teacher.scales())
    finally: hook.remove()
    assert len(selected)==1 and len(worlds)==len(decoded)==terms['predicted_replicas'].shape[0]
    pred=terms['predicted_replicas'].transpose(-1,-2)[:,terms['mask']].reshape_as(selected[0])
    torch.testing.assert_close(pred,selected[0],rtol=0,atol=0)
    metric, vels=measure(worlds,g.detach(),st,lens)
    r,f,u,w,mask=vels
    sd=s.teacher.scales()['stick_speed_sd'].detach()
    check=((u/sd).square().sum(-1)*mask).sum()/(2*u.shape[0]*u.shape[1])
    torch.testing.assert_close(check,terms['velocity'],rtol=2e-6,atol=1e-4)
    return total,terms,metric,vels,dict(world=worlds,decoded=decoded,latent=selected,parameter=s.params)


def grads(y, inputs):
    gg=torch.autograd.grad(y,inputs,retain_graph=True,allow_unused=True)
    return tuple(None if x is None else x.detach().cpu() for x in gg)

def dot(a,b):
    return math.fsum(float((x.double().flatten() @ y.double().flatten()))
                     for x,y in zip(a,b) if x is not None and y is not None)
def norm(a): return math.sqrt(max(dot(a,a),0.))
def cosine(a,b):
    den=norm(a)*norm(b)
    return dot(a,b)/den if den else None
def minus(a,b):
    return tuple(None if x is None and y is None else
                 -y if x is None else x if y is None else x-y for x,y in zip(a,b))

def actual_first_delta(params,gg,device):
    """PyTorch AdamW on scratch copies, same fresh moments, lr and clipping.
    No production model parameter or optimizer state is modified."""
    with torch.no_grad():
        # Match clip_grad_norm_ float dtype and device; compute each tensor norm
        # on CUDA without keeping a second full parameter set resident.
        norms=[torch.linalg.vector_norm(x.to(device)) for x in gg if x is not None]
        gn=torch.linalg.vector_norm(torch.stack(norms))
        clip=torch.clamp(1./(gn+1e-6),max=1.)
    delta=[]
    for p,x in zip(params,gg):
        if x is None: delta.append(None); continue
        scratch=torch.nn.Parameter(p.detach().clone())
        scratch.grad=x.to(device)*clip
        opt=torch.optim.AdamW([scratch],lr=2e-5,betas=(.9,.99),weight_decay=0.)
        opt.step()
        delta.append((scratch.detach()-p.detach()).cpu())
        del opt,scratch
    return tuple(delta),float(gn),float(clip)


def direct_reference(vels,sd):
    r,f,u,w,mask=vels
    r=r.detach().requires_grad_(True); f=f.detach().requires_grad_(True)
    u=r+f; w=r-f
    assert mask.any()
    loss=((u/sd).square().sum(-1)*mask).sum()/(2*u.shape[0]*u.shape[1])
    w2=(w.square().sum(-1)*mask).sum()/mask.sum()
    gu=torch.autograd.grad(loss,(r,f),retain_graph=True)
    gw=torch.autograd.grad(w2,(r,f))
    # Elementwise cancellation, not merely a low aggregate cosine.
    change_w=gu[1]-gu[0]
    return dict(w2_negative_gradient=-float(sum((a*b).sum() for a,b in zip(gu,gw))),
                vector_leakage_max=float(change_w.abs().max()),
                stick_gradient_norm=float(torch.sqrt(sum(x.square().sum() for x in gu))))


def snapshot(metric,vels):
    _,_,u,w,stick=vels
    return ({k:float(v.detach()) for k,v in metric.items()},
            u[stick].detach().cpu(),w[stick].detach().cpu())


def flux_fd(inputs, gg, evaluate, base):
    """Matrix-free central directional finite difference of the full u,w vectors.
    Normalize the perturbation in each stage's own coordinates, then divide
    by its scalar step size. Compare two step sizes to expose roundoff.
    No parameter or latent gradient is changed in training."""
    gn=norm(gg)
    if gn==0: return None
    scale=max(math.sqrt(math.fsum(float(x.detach().float().norm())**2 for x in inputs)),1.)
    results=[]; previous=None
    for rel in (1e-3,5e-4):
        h=rel*scale/gn
        plus=evaluate(-h); minus_=evaluate(h)
        du=(plus[1]-minus_[1]).double()/(2*h)
        dw=(plus[2]-minus_[2]).double()/(2*h)
        uu,ww=float(du.norm()),float(dw.norm())
        row=dict(relative_input_step=rel,step=h,du_norm=uu,dw_norm=ww,
                 leakage_ratio=ww/uu if uu else None,
                 w2_direction=(plus[0]['w2']-minus_[0]['w2'])/(2*h))
        if previous is not None:
            row['relative_change_dw']=float((dw-previous).norm())/max(ww,1e-30)
        previous=dw
        results.append(row)
    return results


def inspect(s,b,variant,archived=None):
    before=(torch.random.get_rng_state(),torch.cuda.get_rng_state(s.d))
    total,terms,metric,vels,stages=capture(s,b)
    row=dict(variant=variant,values={k:float(terms[k].detach()) for k in
             ('reconstruction','native_mse','physical','height','pitch','velocity','penetration')},
             metrics={k:float(v.detach()) for k,v in metric.items()},
             stick_edges=int(vels[-1].sum()),stages={},
             direct_velocity=direct_reference(vels,s.teacher.scales()['stick_speed_sd'].detach()))
    if archived is not None:
        for k,value in row['values'].items():
            expected=archived['joint'][k]
            assert math.isclose(value,expected,rel_tol=2e-5,abs_tol=2e-5),('initial loss parity',k,value,expected)
    base=snapshot(metric,vels)
    z,l,text,g,st,lens=b
    full=terms['predicted_replicas'].detach()
    mask=terms['mask']
    after=(torch.random.get_rng_state(),torch.cuda.get_rng_state(s.d))
    def decode_full(p):
        return [s.m.decoder_time_major(s.ae.decode_for_valid_lengths(v,l)) for v in p]
    def read_decoded(xs):
        return snapshot(*measure([co.recover_from_ric(v.float()*s.sd+s.mu,22)
                                  for v in xs],g,st,lens))
    # Stage-specific Euclidean descent; latent is only the actual selected
    # denoiser output (not the full assembled sequence with fixed visible tokens).
    for stage,x in stages.items():
        lg={k:grads(terms[k],x) for k in LOSSES}
        other=minus(lg['physical'],lg['velocity'])
        lg['other_physics']=other
        rec=lg['reconstruction']; phys=lg['physical']
        sr=dict(norms={k:norm(v) for k,v in lg.items()},recon_physical_cosine=cosine(rec,phys),
                reconstruction_downstream_absent=all(v is None for v in rec),directional={})
        del other
        if stage=='latent' and archived is not None:
            recorded=archived['joint']['prediction_gradient']
            for k,name in [('reconstruction','diffusion'),('physical','physical')]:
                assert math.isclose(sr['norms'][k],recorded[name],rel_tol=2e-5),('latent gradient parity',k,sr['norms'][k],recorded[name])
            assert math.isclose(sr['recon_physical_cosine'],recorded['cosine'],rel_tol=2e-4,abs_tol=2e-6)
        if stage=='parameter' and archived is not None:
            # Fresh AdamW actual implementation on detached copies.
            # Joint gradient from actual sum, not a hand-added approximation.
            joint=grads(total,x)
            dr,nr,cr=actual_first_delta(x,rec,s.d)
            dj,nj,cj=actual_first_delta(x,joint,s.d)
            del joint
            # Strong sanity gate: exact shared objective and gradient norms
            # against the recorded first update (allow FP reduction tolerance).
            expected=archived
            assert math.isclose(nr,expected['reconstruction']['gradient_norm'],rel_tol=2e-5)
            assert math.isclose(nj,expected['joint']['gradient_norm'],rel_tol=2e-5)
            sr['first_adamw']=dict(reconstruction_norm=nr,joint_norm=nj,
                reconstruction_clip=cr,joint_clip=cj,parity=True,
                reconstruction_delta_norm=norm(dr),joint_delta_norm=norm(dj))
            # The actual observed cumulative 25-update weight displacement
            # is evaluated as a local projection at initialization. No
            # optimizer state exists for recovering separate later steps.
            cumulative={}
            for name in MANIFESTS:
                final=load_delta(s,name)
                cumulative[name]=tuple(v-p.detach().cpu() for v,p in zip(final,x))
                del final
        for k,v in metric.items():
            mg=grads(v,x)
            sr['directional'][k]={name:(None if all(y is None for y in gg) else -dot(mg,gg))
                                   for name,gg in lg.items()}
            if stage=='parameter' and archived is not None:
                ar=sr['first_adamw'].setdefault('linear_movement',{})
                ar[k]=dict(reconstruction=dot(mg,dr),joint=dot(mg,dj),
                           incremental_physics=dot(mg,dj)-dot(mg,dr),
                           observed_cumulative_reconstruction25=dot(mg,cumulative['reconstruction25']),
                           observed_cumulative_joint25=dot(mg,cumulative['joint25']))
            del mg
        # Full vector coupling in all four spaces, evaluated at initialization.
        # Endpoints need only exact scalar projections; avoid redundant probes.
        if archived is not None:
            stick_grad=lg['velocity']
            with torch.no_grad():
                if stage=='world':
                    def probe(h):
                        xs=[q.detach()+h*v.to(q.device) if v is not None else q.detach()
                            for q,v in zip(x,stick_grad)]
                        return snapshot(*measure(xs,g,st,lens))
                elif stage=='decoded':
                    def probe(h):
                        xs=[q.detach()+h*v.to(q.device) if v is not None else q.detach()
                            for q,v in zip(x,stick_grad)]
                        return read_decoded(xs)
                elif stage=='latent':
                    def probe(h):
                        p=full.transpose(-1,-2).clone()
                        q=x[0].detach()+h*stick_grad[0].to(s.d)
                        p[:,mask]=q.reshape_as(p[:,mask])
                        return read_decoded(decode_full(p.transpose(-1,-2)))
                else:
                    # All autograd is finished before temporary weight
                    # interventions. Restore model and RNG in finally.
                    original=tuple(p.detach().cpu().clone() for p in x)
                    def read_delta(delta, factor):
                        try:
                            for p,o,v in zip(x,original,delta):
                                p.copy_(o.to(p.device) if v is None else
                                        o.to(p.device)+factor*v.to(p.device))
                            torch.random.set_rng_state(before[0]); torch.cuda.set_rng_state(before[1],s.d)
                            _,_,mm,vv,_=capture(s,b)
                            return snapshot(mm,vv)
                        finally:
                            for p,o in zip(x,original): p.copy_(o)
                            torch.random.set_rng_state(after[0]); torch.cuda.set_rng_state(after[1],s.d)
                    def probe(h): return read_delta(stick_grad,h)
                    # Exact finite forward change after replay of each first
                    # AdamW step (no native rollout, no persistent training).
                    ar=sr['first_adamw']
                    for label,delta in (('reconstruction',dr),('joint',dj)):
                        vv=read_delta(delta,1.)
                        ar.setdefault('finite_proxy_movement',{})[label]={
                            k:vv[0][k]-base[0][k] for k in METRICS}
                    ar['finite_proxy_movement']['incremental_physics']={
                        k:ar['finite_proxy_movement']['joint'][k]-ar['finite_proxy_movement']['reconstruction'][k]
                        for k in METRICS}
                check=probe(0.)
                for k in METRICS:
                    assert math.isclose(check[0][k],base[0][k],rel_tol=2e-5,abs_tol=2e-6),(stage,k)
                sr['stick_full_vector_finite_difference']=flux_fd(x,stick_grad,probe,base)
                if stage=='parameter':
                    del original,dr,dj,cumulative
        row['stages'][stage]=sr
        del lg,rec,phys
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:2')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    verify_dependencies([DATA/'Mean.npy',DATA/'Std.npy',CACHE/'caption_embs.pt',
        Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')])
    d=torch.device(a.device); s=Setup(d,0.); s.mode()
    # Original runners instantiate semantic evaluator before the fork_rng
    # baseline evaluation; its construction can consume RNG. Do the same.
    semantic=load_semantic(d); del semantic
    batches=schedule(s.tr,2,16)
    b=s.prepare(batches[2964],13408)
    rng=(torch.random.get_rng_state(),torch.cuda.get_rng_state(d))
    archive={k:json.loads(v.read_text().splitlines()[0]) for k,v in LOGS.items()}
    rows=[]
    for variant in ('initial','reconstruction25','joint25'):
        if variant!='initial':
            raw=load_delta(s,variant)
            with torch.no_grad():
                for p,v in zip(s.params,raw): p.copy_(v)
            del raw
        torch.random.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1],d)
        s.mode()
        rows.append(inspect(s,b,variant,archive if variant=='initial' else None))
        # Write incremental results; no model/checkpoint is saved.
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(dict(rows=rows,completed=len(rows)==3,
            units='raw negative Euclidean gradient directional derivative; AdamW actual scratch-copy delta first-order readout',
            batch_items=[repr(v) for v in batches[2964]],
            scope='one matched original training batch; current masked predictions, not MAR generation'),indent=2,allow_nan=False)+'\n')
        print(variant,'complete',flush=True)

if __name__=='__main__': main()
