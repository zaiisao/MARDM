"""Read-only first-batch directional and scratch AdamW comparisons."""
import argparse,json
from pathlib import Path
from unittest.mock import patch
import torch
from models.empirical_sticking import empirical_derived_nll,load_covariance
from models.correlated_sticking import sticking_nll
from physmard_coupling_probe import measure,grads,dot,actual_first_delta,norm
from research.upstream_aligned_continuation.run import Setup,schedule,load_semantic,write

def run(s,b,cov):
    z,l,txt,g,st,lens=b
    kw=dict(decoder=lambda x:s.ae.decode_for_valid_lengths(x,l),mean=s.mu,std=s.sd,scales=s.teacher.scales())
    import models.empirical_sticking as mod
    original=mod.decoded_velocity
    def capture():
        worlds=[];vel=[]
        def dv(dec,**kwargs):
            v,m=original(dec,**kwargs);vel.append((v,m))
            worlds.append(mod_recover(dec.float()*s.sd+s.mu,22))
            return v,m
        with patch.object(mod,'decoded_velocity',side_effect=dv):
            total,t=empirical_derived_nll(s.m,z,txt,l,g,st,covariance=cov,**kw)
        metrics,_=measure(worlds,g,st,lens)
        valid=(torch.arange(worlds[0].shape[1],device=s.d)[None]<lens[:,None])
        metrics['body2']=torch.stack([((w[:,1:]-w[:,:-1])*20).square().sum(-1)
            [valid[:,1:]].mean() for w in worlds]).mean()
        ss=s.teacher.scales()['stick_speed_sd']
        old=torch.stack([sticking_nll(v,m,ss,0.) for v,m in vel]).mean()
        prev=torch.stack([sticking_nll(v,m,ss,0.014039623280147436) for v,m in vel]).mean()
        return total,t,metrics,dict(original=old,previous=prev,empirical=t['velocity'])
    from utils.motion_process import recover_from_ric as mod_recover
    with torch.random.fork_rng(devices=[s.d.index]):
        cpu=torch.random.get_rng_state();gpu=torch.cuda.get_rng_state(s.d)
        total,t,metrics,losses=capture()
        values={k:float(v.detach()) for k,v in metrics.items()}
        mg={k:grads(v,s.params) for k,v in metrics.items()}
        rows={};deltas={}
        for name,loss in losses.items():
            sg=grads(loss,s.params)
            pg=grads(t['physical']-t['velocity']+loss,s.params)
            jg=grads(t['reconstruction']+t['physical']-t['velocity']+loss,s.params)
            delta,gn,clip=actual_first_delta(s.params,jg,s.d)
            deltas[name]=delta
            dirs={k:dict(sticking=-dot(v,sg),physical=-dot(v,pg),
                          adamw_linear=dot(v,delta)) for k,v in mg.items()}
            rows[name]=dict(sticking_nll=float(loss.detach()),sticking_gradient_norm=norm(sg),
               joint_gradient_norm=gn,clip=clip,adamw_delta_norm=norm(delta),directions=dirs,
               suppression_per_stick_reduction={k:dirs[k]['sticking']/(-dirs['u2']['sticking'])
                   if dirs['u2']['sticking']<0 else None for k in ('root2','swing2','body2')})
            del sg,pg,jg
        del total,t,metrics,losses,mg
        saved=[p.detach().cpu().clone() for p in s.params]
        try:
            with torch.no_grad():
                for name,delta in deltas.items():
                    for p,base,d in zip(s.params,saved,delta):
                        p.copy_(base.to(s.d) if d is None else (base+d).to(s.d))
                    torch.random.set_rng_state(cpu);torch.cuda.set_rng_state(gpu,s.d)
                    _,_,m,_=capture()
                    rows[name]['adamw_finite_change']={k:float(v)-values[k] for k,v in m.items()}
        finally:
            with torch.no_grad():
                for p,base in zip(s.params,saved):p.copy_(base)
        return dict(metrics=values,variants=rows,units='Squared m/s; u2 is sticking support velocity energy. AdamW uses fresh clipped joint gradients on scratch copies; finite changes replay the same batch noise.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2');p.add_argument('--covariance',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    s=Setup(torch.device(a.device),0.);s.mode();semantic=load_semantic(s.d)
    b=s.prepare(schedule(s.tr,2,16)[2964],13408)
    result=run(s,b,load_covariance(a.covariance));write(a.out,result)
if __name__=='__main__':main()
