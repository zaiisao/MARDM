"""One resumed native-MSE + production physical-likelihood continuation."""
import argparse,copy,json,os,time
import numpy as np
import torch
from research.physical_likelihood_continuation.common import *
from research.full_dataset_contact_diffusion_recovery.train import schedule,slim
from research.full_dataset_contact_diffusion_recovery.evaluate import metrics

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--updates',type=int,default=5000)
    args=p.parse_args()
    torch.set_num_threads(2);seed();verify();STORE.mkdir(parents=True,exist_ok=True)
    if not args.resume and (STORE/'resume.pt').exists():raise RuntimeError('Continuation exists; use --resume')
    coef=json.loads((OUT/'CALIBRATION.json').read_text())['coefficient']
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen('cuda:0')
    train=Adapter(tr,emb,teacher,ae,mu,sd,'cuda:0');val=Adapter(va,emb,teacher,ae,mu,sd,'cuda:0')
    m=generator('cuda:0');m.encode_text=lambda x:x
    named=[(n,p) for n,p in m.named_parameters() if p.requires_grad];params=[p for _,p in named]
    opt=torch.optim.AdamW(params,lr=2e-5,betas=(.9,.99),weight_decay=0.)
    ck=torch.load(STORE/'resume.pt' if args.resume else SOURCE,map_location='cpu',weights_only=False)
    inc=m.load_state_dict(ck['raw'],strict=False)
    if inc.unexpected_keys or any(not k.startswith('clip_model.') for k in inc.missing_keys):raise RuntimeError(str(inc))
    opt.load_state_dict(ck['optimizer'])
    ema=[v.to('cuda:0') for v in ck['ema']]
    if len(ema)!=len(params):raise RuntimeError('EMA parameter mismatch')
    step,epoch,offset=ck['step']-10000,ck['epoch'],ck['offset']
    history=ck.get('monitor',[]) if args.resume else []
    torch.set_rng_state(ck['rng_cpu']);torch.cuda.set_rng_state_all(ck['rng_cuda']);del ck
    panel=json.loads((ROOT/'research/full_dataset_contact_diffusion_recovery/TRAINING_CONFIG.json').read_text())['validation_panel'][:8]
    sc={k:float(v) for k,v in teacher.scales().items()}
    def monitor():
        was=m.training;m.eval()
        with torch.random.fork_rng(devices=[0]),torch.no_grad():
            torch.manual_seed(73019)
            b=val.batch(panel);t=torch.full((len(panel),),25,device='cuda:0',dtype=torch.long)
            pred,pl,met,_=physical(m,b,ae,mu,sd,teacher,sequence_t=t)
            move=movement(pred,b,mu,sd)
            world=recover_from_ric(pred*sd+mu,22);_,_,_,g,st,_,lens=b
            rows=[metrics(world[j,:L],g[j],st[j,:,:L],sc) for j,L in enumerate(lens.tolist())]
            vals={k:float(np.mean([r[k] for r in rows if r[k] is not None]))
                  for k in ('contact_event_f1_100ms','stick_cm_s','stick_episode_drift_cm','penetration_cm')}
            result=dict(step=step,**move,**vals,physical=float(pl),kind='raw fixed teacher-forced full-mask t25 proxy')
        m.train(was);m.clip_model.eval()
        history.append(result)
        (OUT/'monitor.json').write_text(json.dumps(history,indent=2)+'\n')
        print('monitor',result,flush=True)
    def save():
        raw=slim(m);avg=dict(raw)
        for (name,_),v in zip(named,ema):avg[name]=v.detach().cpu()
        atomic_save(dict(model=raw,step=10000+step,kind='raw'),STORE/f'raw_{step:05d}.pt')
        atomic_save(dict(model=avg,step=10000+step,kind='ema'),STORE/f'step_{step:05d}.pt')
        atomic_save(dict(raw=raw,ema=[v.detach().cpu() for v in ema],optimizer=opt.state_dict(),
          step=10000+step,epoch=epoch,offset=offset,rng_cpu=torch.get_rng_state(),
          rng_cuda=torch.cuda.get_rng_state_all(),monitor=history),STORE/'resume.pt')
    if not args.resume:
        (STORE/'step_00000.pt').symlink_to(SOURCE.parent/'step_10000.pt')
        monitor()
    m.train();m.clip_model.eval()
    start=time.time();stop=False
    logpath=OUT/'train_log.jsonl'
    while step<args.updates and not stop:
        batches=schedule(tr,epoch,16)
        while offset<len(batches) and step<args.updates:
            b=train.batch(batches[offset],seed_value=3407+10000+step,crop=True)
            log=(step%100==0)
            opt.zero_grad(set_to_none=True)
            nl=native(m,b)
            if not torch.isfinite(nl):raise RuntimeError('nonfinite native loss')
            nl.backward()
            ng=[None if p.grad is None else p.grad.detach().clone() for p in params] if log else None
            if log:opt.zero_grad(set_to_none=True)
            pred,pl,met,_=physical(m,b,ae,mu,sd,teacher)
            if not torch.isfinite(pl):raise RuntimeError('nonfinite physics loss')
            row=None
            if log:
                comp={}
                for key in ('height','pitch','velocity'):
                    gs=torch.autograd.grad(met[f'contact_{key}_nll_graph'],params,retain_graph=True,allow_unused=True)
                    comp[key]=dict(norm=norm(gs),cosine_native=cosine(ng,gs));del gs
                pl.backward()
                pg=grads(m)
                row=dict(step=step+1,native=float(nl.detach()),physical=float(pl.detach()),
                    height=float(met['contact_height_nll_graph'].detach()),
                    pitch=float(met['contact_pitch_nll_graph'].detach()),
                    velocity=float(met['contact_velocity_nll_graph'].detach()),
                    native_norm=norm(ng),physical_norm=norm(pg),cosine_native_physical=cosine(ng,pg),
                    component_gradients=comp,**movement(pred.detach(),b,mu,sd))
                with torch.no_grad():
                    for p,gn in zip(params,ng):
                        if p.grad is not None:p.grad.mul_(coef)
                        if gn is not None:
                            if p.grad is None:p.grad=gn
                            else:p.grad.add_(gn)
                del ng,pg
            else:
                (coef*pl).backward()
            gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_mul_(ema,.999);torch._foreach_add_(ema,[p.detach() for p in params],alpha=.001)
            step+=1;offset+=1
            if row:
                row.update(total_grad_norm=float(gn),coefficient=coef,seconds=time.time()-start)
                with logpath.open('a') as f:f.write(json.dumps(row)+'\n')
                print('update',step,'native',row['native'],'physical',row['physical'],'seconds',round(time.time()-start,1),flush=True)
            del b,nl,pred,pl,met
            if step%250==0:
                monitor()
                base=history[0];last=history[-2:]
                collapse=len(last)==2 and all(any(r[k] is not None and base[k] is not None and
                    r[k]<.5*base[k] for k in ('root_m_s','swing_m_s')) for r in last)
                if collapse:stop=True;print('Severe sustained movement collapse',flush=True)
            if step in (1000,3000,5000) or stop or step==args.updates:
                save()
                print('saved',step,flush=True)
            if stop:break
        if offset==len(batches):epoch+=1;offset=0
    print('finished',step,'early_stop',stop,flush=True)
if __name__=='__main__':main()
