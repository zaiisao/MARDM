"""Eight matched frozen batches; no persistent updates."""
import argparse,json,math
from pathlib import Path
import torch
import torch.nn.functional as F
from models.MARDM import MARDM
from models.root_velocity_oracle import root_velocity
from research.upstream_aligned_continuation.run import Setup,schedule,load_semantic
from research.complete_root_velocity_oracle.run import load_start
from research.explicit_velocity_supervision.objective import setup_trainable,load_chol,velocity_nll
from research.oracle_root_velocity.probe import components
from models.canonical_objective import generation_regularizers
from utils.motion_process import recover_from_ric

def batch(s,items,seed):
    _,l,txt,g,st,raw,lens=s.adapter.batch(items,seed_value=seed,crop=True)
    valid=torch.arange(raw.shape[1],device=s.d)[None]<lens[:,None]
    x=torch.where(valid[...,None],(raw-s.mu)/s.sd,0.)
    x=F.pad(x,(0,0,0,196-x.shape[1]));st=F.pad(st,(0,196-st.shape[-1]))
    with torch.no_grad():
        z=s.ae.encode(x)
        gt=recover_from_ric(F.pad(raw,(0,0,0,196-raw.shape[1])),22)
        v=root_velocity(gt);v=torch.where((torch.arange(196,device=s.d)[None]<lens[:,None])[...,None],v,0.)
    return (z,l,txt,g,st,lens,v),gt

def evaluate(s,b,gt,chol):
    z,l,txt,g,st,lens,v=b
    native,pred,mask,valid,rec=MARDM.forward_loss(s.m,z,txt,l,geometry=g,
        contact_states=st,root_velocity=v,return_prediction=True,return_vlb=True)
    decs=[s.ae.decode_for_valid_lengths(p,l) for p in pred.unbind(0)]
    worlds=[recover_from_ric(x.float()*s.sd+s.mu,22) for x in decs]
    vel=velocity_nll(worlds,v,lens,chol)
    regs=[generation_regularizers(x,lengths=l*4,mean=s.mu,std=s.sd,geometry=g.detach(),
        states=st,scales=s.teacher.scales(),sequence_sums=True) for x in decs]
    phys=sum(.5*torch.stack([t[k] for t in regs]).mean() for k in regs[0])
    ref=components(gt[:,:worlds[0].shape[1]],g,st,lens)
    parts=[components(w,g,st,lens) for w in worlds]
    def avg(x,m):return (x.square().sum(-1)*m).sum()/m.sum().clamp_min(1)
    def av(fn):return torch.stack([fn(p) for p in parts]).mean()
    measures=dict(root_error=av(lambda p:avg(p['vr']-ref['vr'],p['edge'])),
        root_energy=av(lambda p:avg(p['vr'],p['edge'])),
        sticking=av(lambda p:avg(p['u'],p['stick'])),
        relative_error=av(lambda p:avg(p['vf']-ref['vf'],p['stick'])),
        swing=av(lambda p:avg(p['u'],p['swing'])),
        relative_body=av(lambda p:avg(torch.diff(p['world']-p['world'][:,:,0:1],dim=1).flatten(2)*20,
                                      p['edge'][:,0])/22))
    # Per-speed-bin errors and energies use recorded velocities, never generated bin labels.
    bins={}
    speed=ref['vr'].norm(dim=-1)
    for lo,hi in [(0.,.1),(.1,.5),(.5,1.),(1.,2.),(2.,float('inf'))]:
        def sub(p,key):
            m=p['edge'] & (speed>=lo)&(speed<hi)
            return avg(p['vr']-ref['vr'] if key=='error' else p['vr'],m)
        count=int((ref['edge'] & (speed>=lo)&(speed<hi)).sum())
        if count:bins[f'{lo:g}-{hi:g}']=dict(edges=count,error=av(lambda p:sub(p,'error')),
                                              energy=av(lambda p:sub(p,'energy')))
    return dict(reconstruction=rec,velocity=vel,physical=phys),measures,bins

def getgrad(x,ps):
    return torch.autograd.grad(x,ps,retain_graph=True,allow_unused=True)
def dot(a,b):
    vals=[(x*y).sum() for x,y in zip(a,b) if x is not None and y is not None]
    return float(torch.stack(vals).sum()) if vals else 0.
def norm(a):return math.sqrt(max(dot(a,a),0.))
def floats(x):return {k:float(v.detach()) for k,v in x.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--calibration',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=torch.device(a.device);s=Setup(d,0.);load_start(s)
    mlp,vp=setup_trainable(s);ps=mlp+[vp];s.mode();chol=load_chol(a.calibration,d)
    # Same batch schedule as the original coupling probe, eight fixed batches.
    batches=schedule(s.tr,2,16);rows=[]
    for i in range(8):
        idx=2964+i;seed=13408+i
        b,gt=batch(s,batches[idx],seed)
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        losses,metrics,bins=evaluate(s,b,gt,chol)
        all_loss=dict(losses)
        all_loss['reconstruction_velocity']=losses['reconstruction']+losses['velocity']
        all_loss['reconstruction_velocity_physical']=all_loss['reconstruction_velocity']+losses['physical']
        gg={k:getgrad(v,ps) for k,v in all_loss.items()}
        norms={k:norm(v) for k,v in gg.items()}
        cos={k:{j:dot(x,y)/(norms[k]*norms[j]) if norms[k]*norms[j] else None
                for j,y in gg.items()} for k,x in gg.items()}
        directional={}
        for k,v in metrics.items():
            mg=getgrad(v,ps)
            directional[k]={j:-dot(mg,x) for j,x in gg.items()}
            del mg
        bin_deriv={}
        for k,bb in bins.items():
            bin_deriv[k]={'edges':bb['edges']}
            for field in ('error','energy'):
                mg=getgrad(bb[field],ps)
                bin_deriv[k][field]={j:-dot(mg,x) for j,x in gg.items()}
                del mg
        base=floats(metrics);values=floats(all_loss)
        # Actual scratch first AdamW updates, restoring weights after every step.
        original=[p.detach().cpu().clone() for p in ps]
        scratch={}
        del losses,metrics,bins,all_loss
        for name in ('reconstruction','reconstruction_velocity','reconstruction_velocity_physical'):
            opt=torch.optim.AdamW([dict(params=mlp,lr=2e-5),dict(params=[vp],lr=2e-4)],
                                  betas=(.9,.99),weight_decay=0.)
            for p,grad in zip(ps,gg[name]):p.grad=None if grad is None else grad.detach().clone()
            gn=float(torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True));opt.step()
            with torch.no_grad(),torch.random.fork_rng(devices=[d.index]):
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                ll,mm,_=evaluate(s,b,gt,chol)
                scratch[name]=dict(gradient_norm=gn,losses=floats(ll),
                    change={k:float(mm[k])-base[k] for k in base})
            del opt,ll,mm
            with torch.no_grad():
                for p,old in zip(ps,original):p.copy_(old)
            for p in ps:p.grad=None
        rows.append(dict(batch_index=idx,seed=seed,losses=values,metrics=base,
                         gradient_norms=norms,cosines=cos,directional=directional,
                         speed_bin_directional=bin_deriv,scratch_adamw=scratch))
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(dict(completed=len(rows)==8,rows=rows,
            note='Directional derivatives along negative raw parameter gradients; energies in (m/s)^2. Scratch steps use fresh AdamW, clipping 1 and two learning rates.'),indent=2,allow_nan=False)+'\n')
        print('diagnostic',i,norms,flush=True)
        del gg,original,b,gt
if __name__=='__main__':main()
