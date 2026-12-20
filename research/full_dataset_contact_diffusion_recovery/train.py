"""Single native-MSE full-data continuation, with resumable checkpoints."""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
import torch
from research.full_dataset_contact_diffusion_recovery.common import *
from research.full_dataset_contact_diffusion_recovery.phase1 import context,objectives
from models.MARDM import MARDM

CONFIG=dict(seed=3407,updates=10000,batch=16,lr=2e-5,betas=[.9,.99],weight_decay=0.,
 clip=1.,ema=.999,objective='native feature-mean xstart MSE, uniform t',
 demanding_probability=0.,mar_training='production ordinary cosine mask',
 trainable='all generator parameters except frozen CLIP',geometry='fixed side-specific SMPL mean',
 paths='exact frozen Arm C posterior, one FFBS path cached per motion-caption-segment crop',
 milestones=[0,1000,3000,5000,10000],sampling='all valid caption pairs, length bucketed per epoch; max 196 frames, stride 4',
 initialization='corrected P0 EMA overlay on S2-B',device='cuda')
def schedule(ds,epoch,batch):
    items=entries(ds)
    rng=np.random.default_rng(3407+epoch)
    lens=np.array([min(b-a,196) for i,c,a,b in items])
    order=np.argsort(lens+rng.uniform(-4,4,len(lens)))
    batches=[order[i:i+batch].tolist() for i in range(0,len(order),batch)]
    rng.shuffle(batches)
    return [[items[i] for i in b] for b in batches]
def slim(m):
    return {k:v.detach().cpu() for k,v in m.state_dict().items() if not k.startswith('clip_model.')}
@torch.no_grad()
def validate(m,adapter,items):
    m.eval();out=[]
    for start in range(0,len(items),8):
        z,l,txt,g,st,*_=adapter.batch(items[start:start+8])
        z=z.transpose(1,2);B,T,D=z.shape
        # Fixed random masks/noise across all checkpoints and conditions.
        from utils.train_utils import lengths_to_mask
        valid=lengths_to_mask(l,T)
        for ratio in (.5,1.):
            torch.manual_seed(1212+start)
            priority=torch.rand(B,T,device=z.device).masked_fill(~valid,2.)
            rank=priority.argsort(1).argsort(1)
            mask=(rank<torch.ceil(l*ratio)[:,None])&valid
            inp=torch.where(mask[...,None],m.mask_latent.expand(B,T,-1),z)
            contexts={}
            for name,states in [('correct',st),('shifted',st.roll(12,-1)),
                                ('shuffled',st[:,:,torch.randperm(st.shape[-1],device=z.device)]),
                                ('absent',None)]:
                c=m.contact_tokens(g,states if states is not None else st,~valid)
                if states is None:c=(c[0],None,None)
                contexts[name]=m.forward(inp,txt,~valid,contact=c)[mask]
            target=z[mask]
            for t in (0,12,25,49):
                ts=torch.full((len(target),),t,device=z.device,dtype=torch.long)
                noise=torch.randn_like(target)
                xt=m.DiffMLPs.train_diffusion.q_sample(target,ts,noise=noise)
                losses={k:(m.DiffMLPs.net(xt,ts,c=c)-target).square().mean().item() for k,c in contexts.items()}
                out.append(dict(start=start,ratio=ratio,t=t,**losses))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--stop',type=int,default=10000)
    args=p.parse_args()
    torch.set_num_threads(2);seed();verify();STORE.mkdir(parents=True,exist_ok=True)
    d='cuda:0'
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    train=Adapter(tr,emb,teacher,ae,mu,sd,d);val=Adapter(va,emb,teacher,ae,mu,sd,d)
    m=generator(d);m.encode_text=lambda x:x
    named=[(k,v) for k,v in m.named_parameters() if v.requires_grad]
    params=[v for k,v in named]
    ema=[v.detach().clone() for v in params]
    opt=torch.optim.AdamW(params,lr=CONFIG['lr'],betas=tuple(CONFIG['betas']),weight_decay=0.)
    valitems=[x for x in entries(va) if 32<=x[3]-x[2]<=196]
    # One caption per distinct source, chosen before inspecting model results.
    rng=np.random.default_rng(717);rng.shuffle(valitems);seen=set();panel=[]
    for x in valitems:
        src=va['motions'][x[0]]['src']
        if src not in seen:panel.append(x);seen.add(src)
        if len(panel)==32:break
    (OUT/'TRAINING_CONFIG.json').write_text(json.dumps(dict(CONFIG,trainable_parameters=sum(p.numel() for p in params),
        train_motion_entries=len(tr['motions']),train_caption_pairs=len(entries(tr)),validation_panel=panel,
        validation_sources=sorted(seen),frozen_posterior=str(C1),deployment_prior=str(C2)),indent=2)+'\n')
    step=epoch=offset=0;log=[];evals={}
    latest=STORE/'resume.pt'
    if args.resume:
        ck=torch.load(latest,map_location='cpu',weights_only=False)
        m.load_state_dict(ck['raw'],strict=False);opt.load_state_dict(ck['optimizer'])
        ema=[v.to(d) for v in ck['ema']]
        step,epoch,offset=ck['step'],ck['epoch'],ck['offset']
        log=ck['log'];evals=ck['evals']
        torch.set_rng_state(ck['rng_cpu']);torch.cuda.set_rng_state_all(ck['rng_cuda'])
    def persist(final=False):
        data=dict(step=step,epoch=epoch,offset=offset,raw=slim(m),
          ema=[v.detach().cpu() for v in ema],optimizer=opt.state_dict(),
          rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),log=log,evals=evals)
        tmp=STORE/'resume.tmp';torch.save(data,tmp);os.replace(tmp,latest)
    def milestone():
        # Validation on EMA, restoring exact raw parameters afterwards.
        raw=[p.detach().clone() for p in params]
        with torch.no_grad():
            for p,v in zip(params,ema):p.copy_(v)
        ev=validate(m,val,panel)
        evals[str(step)]=ev
        ep=STORE/f'step_{step:05d}.pt'
        torch.save(dict(model=slim(m),step=step,kind='ema'),ep)
        with torch.no_grad():
            for p,v in zip(params,raw):p.copy_(v)
        del raw
        if step:
            torch.save(dict(model=slim(m),step=step,kind='raw'),STORE/f'raw_{step:05d}.pt')
        (OUT/'validation.json').write_text(json.dumps(evals,indent=2)+'\n')
        print('milestone',step,'validation rows',len(ev),flush=True)
    if not args.resume:
        milestone()
    t0=time.time();m.train();m.clip_model.eval()
    while step<args.stop:
        batches=schedule(tr,epoch,CONFIG['batch'])
        while offset<len(batches) and step<args.stop:
            items=batches[offset]
            z,l,txt,g,st,*_=train.batch(items,seed_value=3407+step,crop=True)
            opt.zero_grad(set_to_none=True)
            loss=MARDM.forward_loss(m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')
            if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss at {step}')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,CONFIG['clip'],error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_mul_(ema,CONFIG['ema'])
                torch._foreach_add_(ema,[p.detach() for p in params],alpha=1-CONFIG['ema'])
            step+=1;offset+=1
            if step%25==0:
                log.append(dict(step=step,epoch=epoch,loss=float(loss.detach()),gradient_norm=float(norm),
                                elapsed_seconds=time.time()-t0))
            if step in CONFIG['milestones']:
                milestone();m.train();m.clip_model.eval()
            if step%250==0 or step==args.stop:
                persist()
                (OUT/'train_log.json').write_text(json.dumps(log,indent=2)+'\n')
                print('step',step,'epoch',epoch,'loss',float(loss.detach()),'seconds',round(time.time()-t0,1),flush=True)
        if offset==len(batches):epoch+=1;offset=0
    print('training stopped at',step,flush=True)
if __name__=='__main__':main()
