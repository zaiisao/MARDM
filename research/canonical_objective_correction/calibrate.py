"""Read-only training-mode calibration. No optimizer is stepped."""
import argparse, json, statistics
import numpy as np
import torch
from physmard_direct_profile import load_profile, generator_trainable_names
from research.physics_ready_contract.adapter import Adapter, DATA
from research.physics_ready_contract.calibrate import CACHE
from research.physics_ready_contract.historical_sampling import schedule
from research.canonical_physics_continuation.train import norm, cosine
from models.canonical_objective import shared_objective
from utils.motion_process import recover_from_ric


def dot(a,b):
    return sum(float((x.detach().float()*y.detach().float()).sum()) for x,y in zip(a,b)
               if x is not None and y is not None)


def movement(decoded, mu, sd, lengths, states):
    w=recover_from_ric(decoded*sd+mu,22)
    v=torch.diff(w,dim=1)*20
    valid=torch.arange(v.shape[1],device=w.device)[None] < (lengths*4-1)[:,None]
    root=v[:,:,0][:,:,[0,2]]
    relative=v[:,:,[7,8]][...,[0,2]]-root[:,:,None,:]
    body=v.square().sum(-1).mean(-1)
    denom=valid.sum(1).clamp_min(1)
    return {k:((val*valid).sum(1)/denom).mean() for k,val in {
        'root_speed2':root.square().sum(-1),
        'relative_foot_speed2':relative.square().sum(-1).mean(-1),
        'body_speed2':body}.items()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:2')
    ap.add_argument('--coefficient',type=float,default=1.)
    ap.add_argument('--out',default='research/canonical_objective_correction/calibration.json')
    args=ap.parse_args()
    d=torch.device(args.device);torch.cuda.set_device(d);torch.set_num_threads(2)
    torch.manual_seed(3407);np.random.seed(3407)
    m,ae,teacher,_=load_profile(device=d);m.encode_text=lambda x:x
    names=set(generator_trainable_names(m))
    for n,p in m.named_parameters():p.requires_grad_(n in names)
    params=[p for p in m.parameters() if p.requires_grad]
    m.train();m.clip_model.eval();ae.eval()
    tr=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    adapter=Adapter(tr,emb,teacher,ae,mu,sd,d,corrected=True)
    batches=schedule(tr,2,16)
    order=sorted(range(len(batches)),key=lambda i:np.median([min(b-a,196) for _,_,a,b in batches[i]]))
    chosen=[order[round(i*(len(order)-1)/7)] for i in range(8)]
    rows=[]
    for j,idx in enumerate(chosen):
        b=adapter.batch(batches[idx],seed_value=13407+j,crop=True)
        z,l,txt,g,st,_,lens=b
        # Stratified sequence-level timesteps, with random within-bin offsets.
        steps=m.DiffMLPs.train_diffusion.num_timesteps
        lo=(j*steps)//8;hi=((j+1)*steps)//8
        t=torch.randint(lo,hi,(len(l),),device=d)
        _,terms=shared_objective(m,z,txt,l,g,st,decoder=lambda x:ae.decode_for_valid_lengths(x,l),
                                  mean=mu,std=sd,scales=teacher.scales(),coefficient=args.coefficient,sequence_t=t)
        losses={k:terms[k] for k in ('reconstruction','height','pitch','velocity','penetration','physical')}
        mov=movement(terms['decoded'],mu,sd,l,st)
        gradients={k:torch.autograd.grad(v,params,retain_graph=True,allow_unused=True) for k,v in losses.items()}
        mg={k:torch.autograd.grad(v,params,retain_graph=True,allow_unused=True) for k,v in mov.items()}
        ng=gradients['reconstruction'];pg=gradients['physical']
        # Fresh AdamW, zero moments, beta=(.9,.99), no decay. First-step
        # bias correction reduces to sign-normalized gradients, with epsilon.
        combined=[(a if b is None else args.coefficient*b if a is None else a+args.coefficient*b) for a,b in zip(ng,pg)]
        directions={}
        for k,gg in gradients.items():
            directions[k]={v:-dot(gg,mg[v]) for v in mg}
        clip=min(1.,1./(norm(combined)+1e-6))
        adam=[None if x is None else -2e-5*(clip*x)/((clip*x).abs()+1e-8) for x in combined]
        row=dict(batch_index=idx,lengths=lens.tolist(),timesteps=t.tolist(),
                 losses={k:float(v.detach()) for k,v in losses.items()},
                 gradient_norms={k:norm(v) for k,v in gradients.items()},
                 native_physical_cosine=cosine(ng,pg),adamw_clip_scale=clip,
                 negative_gradient_movement_derivatives=directions,
                 fresh_adamw_movement_delta={k:dot(adam,v) for k,v in mg.items()})
        row['ratio']=norm(ng)/max(norm(pg),1e-30)
        rows.append(row)
        print(j,row['ratio'],flush=True)
    coef=statistics.median(r['ratio'] for r in rows)
    # Recompute combined AdamW directions analytically from recorded per-batch
    # gradients at the calibrated coefficient in a second deterministic pass
    # is deliberately avoided: dropout/noise would differ. Per-batch raw
    # directional derivatives and first-step uncalibrated AdamW are recorded.
    from pathlib import Path
    Path(args.out).write_text(json.dumps(dict(device=str(d),gpu=torch.cuda.get_device_name(d),
        optimizer_steps=0,mode='training, frozen CLIP/AE',coefficient=coef,
        adamw_coefficient=args.coefficient,adamw_note='fresh moments, norm clipping at 1, hypothetical first step only',
        selection='8 length-stratified train batches, batch 16, stratified sequence timesteps',
        rows=rows),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
