"""Disposable matched velocity directions at reconstruction-100. No persistent updates."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from physmard_direct_profile import load_canonical_profile, generator_trainable_names, sha256
from research.canonical_corrected_training.train import STORE, INITIAL_COEF
from research.canonical_physics_continuation.evaluate import PANEL
from research.physics_ready_contract.adapter import CanonicalAdapter, DATA
from research.physics_ready_contract.calibrate import CACHE
from models.canonical_objective import generation_regularizers
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices, classify_contact_transitions, STICK
from utils.motion_process import recover_from_ric

OUT=Path(__file__).resolve().parent
INDICES=(0,2,4,7,8,9,15,34)
SEED=57119

def metrics(w,geom,states):
    root=torch.diff(w[:,0],dim=0)[:,[0,2]]*20
    pts=support_point_positions(w[:,[7,8]].transpose(0,1),
                                w[:,[10,11]].transpose(0,1),geom.reshape(2,6))
    idx=support_indices(states[:,1:])[...,None,None].expand(-1,-1,1,3)
    velocity=(pts[:,1:].gather(2,idx)-pts[:,:-1].gather(2,idx)).squeeze(2)[...,[0,2]]*20
    cls=classify_contact_transitions(states[:,:-1],states[:,1:])
    stick=cls==STICK
    rel=velocity-root[None]
    air=(states[:,:-1]==0)&(states[:,1:]==0)
    def speed(v,mask):
        return v.norm(dim=-1)[mask].mean() if bool(mask.any()) else None
    def avg(v):return float(v.detach()) if v is not None else None
    rs=root[None].expand_as(velocity)
    body=torch.diff(w,dim=0)*20
    return {k:avg(v) for k,v in dict(
        stick_speed=speed(velocity,stick),root_speed=speed(rs,stick),
        relative_support_speed=speed(rel,stick),
        counterbalanced_speed=speed(rs-rel,stick),
        physical_sum_speed=speed(rs+rel,stick),
        swing_speed=speed(velocity,air),body_speed=body.norm(dim=-1).mean()
    ).items()}

def dot(a,b):
    return sum(float((x.detach()*y.detach()).sum()) for x,y in zip(a,b) if x is not None and y is not None)
def negate(a):return [None if x is None else -x.detach() for x in a]
def gradients(loss,params,retain=True):
    return torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args()
    d=torch.device(a.device)
    if d.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.set_device(d);torch.set_num_threads(2)
    m,ae,teacher,_=load_canonical_profile(device=d)
    m.encode_text=lambda x:x
    names=list(generator_trainable_names(m));named=dict(m.named_parameters())
    ck=torch.load(str(STORE/'recon_00100.pt'),map_location='cpu',weights_only=False,mmap=True)
    assert ck['names']==names
    params=[named[n] for n in names]
    with torch.no_grad():
        for p,v in zip(params,ck['raw']):p.copy_(v)
    del ck
    m.train();m.clip_model.eval();ae.eval()
    va=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    adapter=CanonicalAdapter(va,emb,teacher,ae,mu,sd,d)
    panel=json.loads(PANEL.read_text())['rows'];rows=[panel[i] for i in INDICES]
    # Fixed corrected reference posterior paths, independent of batch composition.
    b=adapter.batch([r['entry'] for r in rows],seed_value=90017)
    z,l,txt,g,st,raw,lens=b
    assert m.joint_objective=='shared_prediction_regularized'
    def forward():
        torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        return m.canonical_shared_loss(z,txt,l,g,st,
            decoder=lambda x:ae.decode_for_valid_lengths(x,l),mean=mu,std=sd,
            scales=teacher.scales(),coefficient=INITIAL_COEF)
    def decode(x):
        return ae.decode_for_valid_lengths(x,l)
    def observations(decoded):
        w=recover_from_ric(decoded*sd+mu,22)
        return [metrics(w[j,:L],g[j],st[j,:,:L]) for j,L in enumerate(lens.tolist())]
    def latent_eval(x):
        dec=decode(x)
        reg=generation_regularizers(dec,lengths=lens,mean=mu,std=sd,geometry=g,states=st,scales=teacher.scales())
        return reg['velocity'],observations(dec)
    total,terms=forward()
    initial_pred=terms['predicted'].detach().clone()
    stick=terms['velocity'];base_loss=float(stick.detach())
    if base_loss<=0:raise RuntimeError('No sticking loss')
    baseline=observations(terms['decoded'].detach())
    refs=observations(raw)
    pred_var=initial_pred.detach().requires_grad_(True)
    latent_loss,_=latent_eval(pred_var)
    torch.testing.assert_close(latent_loss.detach(),stick.detach(),rtol=1e-5,atol=1e-6)
    ld=-gradients(latent_loss,[pred_var],False)[0].detach()
    sdirection=negate(gradients(stick,params))
    combined=gradients(total,params,False)
    # Reproduce the configured fresh AdamW step, including clipping and moments.
    original=[p.detach().clone() for p in params]
    opt=torch.optim.AdamW(params,lr=2e-5,betas=(.9,.99),weight_decay=0.)
    for p,grad in zip(params,combined):p.grad=None if grad is None else grad.detach().clone()
    clipnorm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    opt.step()
    adam=[p.detach()-q for p,q in zip(params,original)]
    def restore():
        with torch.no_grad():
            for p,q in zip(params,original):p.copy_(q)
    restore()
    for p in params:p.grad=None
    del opt,combined,total,terms,stick
    with torch.no_grad():
        _,replay=forward()
        torch.testing.assert_close(replay['predicted'],initial_pred,rtol=0,atol=0)
        del replay
    # A step parameter h is expressed in units of the chosen direction.
    def evaluate(op,h):
        with torch.no_grad():
            if op=='latent':
                loss,met=latent_eval(initial_pred+h*ld)
            else:
                direction={'parameter_stick':sdirection,'parameter_combined':cd,'adamw':adam}[op]
                for p,q,v in zip(params,original,direction):
                    p.copy_(q if v is None else q+h*v)
                _,tt=forward();loss=tt['velocity'];met=observations(tt['decoded'])
            return float(loss),met
    # Recompute combined gradient without retaining a second graph.
    _,tt=forward()
    cd=negate(gradients(_ ,params,False))
    del tt,_
    dirs={'latent':None,'parameter_stick':sdirection,'parameter_combined':cd,'adamw':adam}
    analytical={'latent':-dot([ld],[ld])}
    _,tt=forward()
    sg=gradients(tt['velocity'],params,False)
    for op,v in dirs.items():
        if v is not None:analytical[op]=dot(sg,v)
    del sg,tt
    outputs={}
    for op in dirs:
        slope=analytical[op]
        if not np.isfinite(slope):raise RuntimeError(op)
        # Local finite differences at 0.5% and 1% predicted sticking change.
        h0=0.005*base_loss/max(abs(slope),1e-30)
        probes=[]
        for h in (h0,h0*2):
            lp,mp=evaluate(op,h);lm,mm=evaluate(op,-h)
            deriv={}
            for key in baseline[0]:
                vals=[(x[key]-y[key])/(2*h) for x,y in zip(mp,mm) if x[key] is not None and y[key] is not None]
                deriv[key]=float(np.mean(vals)) if vals else None
            probes.append(dict(h=h,stick_central=(lp-lm)/(2*h),movement_central=deriv))
        matched=[]
        for fraction in (.005,.01,.02):
            if slope>=0:
                matched.append(dict(target=fraction,status='non_descent_local'));continue
            target=base_loss*(1-fraction)
            lo=0.;hi=fraction*base_loss/-slope
            loss,met=evaluate(op,hi)
            for k in range(8):
                if loss<=target:break
                hi*=2;loss,met=evaluate(op,hi)
            if loss>target:
                matched.append(dict(target=fraction,status='not_bracketed',loss=loss));continue
            for k in range(16):
                mid=(lo+hi)/2;loss,met=evaluate(op,mid)
                if loss>target:lo=mid
                else:hi=mid
            loss,met=evaluate(op,hi)
            matched.append(dict(target=fraction,status='matched',h=hi,loss=loss,metrics=met))
        full=None
        if op=='adamw':
            loss,met=evaluate(op,1.)
            full=dict(loss=loss,metrics=met)
        outputs[op]=dict(analytic_stick_derivative=slope,finite_differences=probes,matched=matched,full_step=full)
        restore()
        print(op,slope,flush=True)
    restore()
    result=dict(device=str(d),gpu=torch.cuda.get_device_name(d),seed=SEED,
        checkpoint=str(STORE/'recon_00100.pt'),checkpoint_sha256=sha256(STORE/'recon_00100.pt'),
        coefficient=INITIAL_COEF,clip_pre_norm=clipnorm,indices=INDICES,
        sources=[dict(source=r['source'],caption=r['caption']) for r in rows],
        lengths=lens.tolist(),timesteps='shared objective draws sequence-level t from seed',
        protocol='One batch of eight, fixed corrected posterior plans, training-mode stochastic replay; fresh AdamW on this batch, not historical batch-16 bitwise replay.',
        metrics_definition='m/s on sticking transitions except swing on both-airborne transitions and body on all frames. Relative support = support velocity minus root velocity; counterbalanced = root minus relative support as requested. Physical sum also reported.',
        base_loss=base_loss,baseline=baseline,recorded=refs,operations=outputs)
    (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
