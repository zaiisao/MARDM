"""Targeted frozen Config A prior diagnostics. Run from repository root."""
import json, gzip
from pathlib import Path
import numpy as np
import torch
import clip
from research.region_balanced_contact_training.train import STORE,SEEDS,data_cache,build
from research.region_balanced_contact_training.eval_prior import (
    n,safe_log,prior_marginals,posterior_logs,sample,sample_posterior)
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import compute_feature_stats,make_batch,DATA_ROOT

OUT=Path(__file__).parent
GROUPS=[np.arange(7),np.array([0,1,2,1,2,1,2]),np.array([0,1,1,1,1,1,1])]
PAIRS={
 'balance':['A person balances on the {s} leg.','Someone stands on their {s} leg.'],
 'raise':['A person raises their {s} foot.','Someone lifts their {s} foot off the floor.'],
 'step':['A person steps forward with the {s} foot.','Someone takes a step with their {s} foot.'],
 'hop':['A person hops on the {s} leg.','Someone repeatedly hops on their {s} foot.'],
 'kick':['A person kicks with the {s} foot.','Someone kicks forward with their {s} leg.']}
CONTROLS=['A person balances on both legs.','A person raises a foot.','A person walks forward.',
          'A person hops on both feet.','A person kicks forward.']
TEMP=['A person stands still.','A person walks forward.','A person walks then stops.',
      'A person jumps once and lands.','A person jumps repeatedly.','A person walks then runs.']

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def avg(v):return float(np.mean(v)) if len(v) else None

def trace(pr,txt,g,s,T):
    h=pr.text_projection(txt)+pr.geometry_projection(g)+pr.side_embedding(s)
    comb=h
    from models.foot_contact.geometry_distributions import _sinusoidal_positions
    h=pr.encoder(h[:,None].expand(-1,T,-1)+_sinusoidal_positions(T,h.shape[-1],h.device,h.dtype)[None])
    ini,ed=pr(txt,g,s,T)
    return [n(txt),n(pr.text_projection(txt)),n(comb),n(h),n(ini.exp()),n(ed.exp()),
            prior_marginals(n(ini),n(ed))]

def prompt_trace(model,encoder,seed):
    pr=model.contact_prior; d=model.smpl_mean.device; T=120
    rows=[]
    for action,templates in PAIRS.items():
        for template in templates:
            caps=[template.format(s='left'),template.format(s='right')]
            txt=encoder.encode_text(clip.tokenize(caps,truncate=True).to(d)).float().repeat_interleave(2,0)
            sides=torch.tensor([0,1,0,1],device=d);g=model.smpl_mean[sides]
            layers=trace(pr,txt,g,sides,T)
            ini,ed=pr(txt,g,sides,T)
            u=np.random.default_rng(9182).random((2,64,T))
            paths=sample(n(ini),n(ed),np.concatenate([u,u],axis=0))
            # left instruction's left/right vs right instruction's left/right
            rep=[]
            for layer in layers[:4]:
                a,b=layer[:2],layer[2:]
                rep.append(dict(same_side_rms=float(np.sqrt(np.mean((a-b)**2))),
                   swap_rms=float(np.sqrt(np.mean((a-b[::-1])**2)))))
            phys=[]
            for layer in layers[4:]:
                a,b=layer[:2],layer[2:]
                # TV over last probability dimension; edge rows unweighted
                phys.append(dict(same_side_tv=float(np.abs(a-b).sum(-1).mean()/2),
                                 mirror_tv=float(np.abs(a-b[::-1]).sum(-1).mean()/2)))
            marg=layers[-1]; ground=1-marg[...,0]; stick=marg[..., [1,3,5]].sum(-1)
            # Positive means instructed side is more grounded for balance/hop.
            # Raise/kick/step describe moving leg, so signed expectations differ.
            delta=lambda v:float(((v[0]-v[1])-(v[2]-v[3])).mean()/2)
            pg=(paths!=0).mean((1,2))
            rows.append(dict(action=action,prompts=caps,representation=rep,probability=phys,
                grounding_instructed_minus_other=delta(ground),
                sticking_instructed_minus_other=delta(stick),
                sampled_grounding_contrast=float(((pg[0]-pg[1])-(pg[2]-pg[3]))/2)))
    controls={}
    txt=encoder.encode_text(clip.tokenize(CONTROLS,truncate=True).to(d)).float()
    sides=torch.tensor([0,1]*len(CONTROLS),device=d)
    ini,ed=pr(txt.repeat_interleave(2,0),model.smpl_mean[sides],sides,T)
    m=prior_marginals(n(ini),n(ed)).reshape(len(CONTROLS),2,T,7)
    for cap,mm in zip(CONTROLS,m):controls[cap]=dict(ground=float((1-mm[...,0]).mean()),stick=float(mm[..., [1,3,5]].sum(-1).mean()))
    return dict(seed=seed,rows=rows,controls=controls)

def runs(row):
    cuts=np.r_[0,np.flatnonzero(np.diff(row))+1,len(row)]
    return np.diff(cuts),row[cuts[:-1]]
def temporal(paths):
    # [draw,foot,time], valid frames only; source-level statistics
    out={}
    for name,lookup in zip(('seven','physical','ground'),GROUPS):
        p=lookup[paths]; dur=[];states=[];rapid=0;trans=0;den=0
        for row in p.reshape(-1,p.shape[-1]):
            ds,ss=runs(row);dur.extend(ds);states.extend(ss)
            rapid+=int(np.sum((ss[2:]==ss[:-2]) & (ds[1:-1]<=2)))
            trans+=len(ds)-1;den+=max(len(row)-1,0)
        dur=np.asarray(dur);states=np.asarray(states)
        out[name]=dict(transitions_per_second=20*trans/max(den,1),
           duration_frames_q=np.quantile(dur,[.1,.5,.9]).tolist(),
           short_fraction=float((dur<=2).mean()),rapid_reversals_per_second=20*rapid/max(den,1),
           state_duration_mean_frames=[avg(dur[states==k]) for k in range(int(lookup.max())+1)],
           episode_counts=np.bincount(states,minlength=int(lookup.max())+1).tolist(),
           duration_hist=np.bincount(dur,minlength=197).tolist())
    a,b=paths[:,0],paths[:,1];ga=a!=0;gb=b!=0
    out['bilateral']=dict(both_air=float((~ga & ~gb).mean()),both_ground=float((ga & gb).mean()),
       unilateral=float((ga^gb).mean()),
       alternating_switches_per_second=float(20*((ga[:,:-1]!=ga[:,1:]) &
         (gb[:,:-1]!=gb[:,1:]) & (ga[:,:-1]!=gb[:,:-1])).mean()),
       region_only_fraction_of_transitions=float(((a[:,1:]!=a[:,:-1]) &
         (GROUPS[1][a[:,1:]]==GROUPS[1][a[:,:-1]])).sum()/max((a[:,1:]!=a[:,:-1]).sum(),1)))
    return out

def evaluate(model,ds,limit,seed):
    rng=np.random.default_rng(1337);rows=[]
    for start in range(0,limit,16):
        ids=list(range(start,min(start+16,limit)))
        a,z,l,s,txt=make_batch(ds,ids,model.smpl_mean.device)
        g=model.smpl_mean[s];T=a.shape[1]
        f,e=model.compatibility(a,z,g,l)
        ini,edge=model.contact_prior(txt,g,s,T)
        # Same fixed posterior reference for stage comparison set by caller
        fi,fe,ff,ee,ii,ed=map(n,(ini,edge,f,e,ini,edge))
        lens=l.cpu().numpy()
        q,x,lg,lc=posterior_logs(fi,ff,fe+ee,lens)
        pm=prior_marginals(ii,ed)
        other=[(i+2)%len(ds['lens']) for i in ids]
        di,de=model.contact_prior(ds['text'][other].to(l.device),g,s,T)
        di,de=map(n,(di,de))
        u=rng.random((len(ids),16,T))
        pp=sample(ii,ed,u);qq=sample_posterior(q,x,u)
        for j,L in enumerate(lens):
            if j%2:continue
            L=int(min(L,lens[j+1]));sl=slice(j,j+2)
            # expected CE difference, divided by valid frames
            init_delta=-(q[sl,0]*(di[sl]-ii[sl])).sum(-1)
            edge_delta=-(x[sl,:L-1]*(de[sl,:L-1]-ed[sl,:L-1])).sum((-1,-2,-3))
            rows.append(dict(index=(start+j)//2,length=L,
                text_advantage=float(((init_delta+edge_delta)/L).mean()),
                marginal_tv=float(np.abs(pm[sl,:L]-q[sl,:L]).sum(-1).mean()/2),
                prior=temporal(pp[sl,:,:L].transpose(1,0,2)),
                posterior=temporal(qq[sl,:,:L].transpose(1,0,2))))
    return rows

def audit(ds,manifest):
    ids=manifest['train_ids'];caps=ds['caps']; out=[]
    import re
    for i,(mid,cap) in enumerate(zip(ids,caps[::2])):
        if not re.search(r'\b(left|right)\b',cap,re.I):continue
        side='left' if re.search(r'\bleft\b',cap,re.I) else 'right'
        if re.search(r'(balanc|stand|hop).*\b(left|right) (leg|foot)',cap,re.I):kind='possible_support'
        elif re.search(r'(kick|rais|lift|step).*\b(left|right) (leg|foot)',cap,re.I):kind='possible_moving'
        else:kind='ambiguous'
        mirror=('M'+mid) if not mid.startswith('M') else mid[1:]
        pair=ids.index(mirror) if mirror in ids else None
        out.append(dict(id=mid,caption=cap,side=side,heuristic=kind,mirror_in_cache=pair is not None,
            mirror_caption=caps[2*pair] if pair is not None else None))
    return out

@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0'
    train,val=data_cache(d);feat,sd=compute_feature_stats(train);mean,cov,*_=load_smpl_buffers()
    manifest=json.loads((OUT.parent/'region_balanced_contact_training/training_manifest.json').read_text())
    dump('caption_audit.json',dict(note='First cached caption only; heuristic role labels require manual review. Mirrored IDs canonicalized.',
        train=audit(train,manifest),val=audit(val,{'train_ids':manifest['val_ids']})))
    enc,_=clip.load('ViT-B/32',device=d,jit=False);enc.eval()
    traces={};results={}
    for seed in SEEDS:
        for stage in (1,2):
            m=build('A',mean,cov,feat,sd,d).eval()
            m.load_state_dict(torch.load(STORE/f'A_stage{stage}_{seed}.pt',map_location=d,weights_only=True))
            key=f'{seed}_stage{stage}'
            traces[key]=prompt_trace(m,enc,seed)
            results[key]={}
            for split,ds,limit in [('val',val,len(val['lens'])),('train64',train,128)]:
                results[key][split]=evaluate(m,ds,limit,seed)
            print(key,'complete',flush=True)
            dump('laterality.json',traces)
            with gzip.open(OUT/'source_results.json.gz','wt') as f:json.dump(results,f,separators=(',',':'))
if __name__=='__main__':main()
