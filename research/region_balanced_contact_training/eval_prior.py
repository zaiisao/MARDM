"""Evaluate normalized priors against own and common Stage-I baseline posteriors."""
import json
from pathlib import Path
import numpy as np
import torch
import clip
from research.region_balanced_contact_training.train import STORE,SEEDS,data_cache,build
from research.region_balanced_contact_training.chain_fast import marginals
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import compute_feature_stats,make_batch

ROOT=Path(__file__).parent
GROUP=np.array([0,1,1,2,2,2,2])
PROMPTS=['A person stands still.','A person walks forward.','A person walks then stops.',
 'A person jumps once and lands.','A person jumps repeatedly.','A person balances on the left leg.',
 'A person balances on the right leg.','A person walks then runs.']

def n(x):return x.detach().double().cpu().numpy()
def safe_log(x):return np.log(np.maximum(x,1e-300))

def prior_marginals(init,edge):
    b,t,k,_=edge.shape
    p=np.empty((b,t+1,k));p[:,0]=np.exp(init)
    tr=np.exp(edge)
    for i in range(t):p[:,i+1]=np.einsum('bi,bij->bj',p[:,i],tr[:,i])
    return p

def posterior_logs(init,frame,edge,length):
    # Log-space messages retain probabilities below floating-point exp underflow.
    b,t,k=frame.shape
    alpha=np.empty_like(frame);alpha[:,0]=init+frame[:,0]
    for i in range(1,t):
        nxt=np.logaddexp.reduce(alpha[:,i-1,:,None]+edge[:,i-1],axis=1)+frame[:,i]
        alpha[:,i]=np.where((length>i)[:,None],nxt,alpha[:,i-1])
    beta=np.zeros_like(frame)
    for i in range(t-2,-1,-1):
        nxt=np.logaddexp.reduce(edge[:,i]+frame[:,i+1,None,:]+beta[:,i+1,None,:],axis=-1)
        beta[:,i]=np.where((length>i+1)[:,None],nxt,0)
    z=np.logaddexp.reduce(alpha[:,-1],axis=-1)
    lg=alpha+beta-z[:,None,None]
    lc=edge+frame[:,1:,None,:]+beta[:,1:,None,:]-beta[:,:-1,:,None]
    lx=alpha[:,:-1,:,None]+edge+frame[:,1:,None,:]+beta[:,1:,None,:]-z[:,None,None,None]
    valid=np.arange(1,t)[None]<length[:,None]
    return np.exp(lg),np.where(valid[...,None,None],np.exp(lx),0),lg,lc

def compare(g,x,init,edge,prior_m,length,logg,logcond):
    # KL(q(path)||p(path)) decomposes into initial and conditional transitions.
    li=-(g[:,0]*init).sum(-1)
    lt=-(x*edge).sum((-1,-2))
    hi=-(g[:,0]*safe_log(g[:,0])).sum(-1)
    cond=x/np.maximum(g[:,:-1,:,None],1e-300)
    ht=-(x*safe_log(cond)).sum((-1,-2))
    valid=np.arange(g.shape[1])[None]<length[:,None]
    ev=np.arange(x.shape[1])[None]<(length[:,None]-1)
    init_kl=li-hi
    trans_kl=((lt-ht)*ev).sum(-1)
    marginal=((g*(safe_log(g)-safe_log(prior_m))).sum(-1)*valid).sum(-1)/length
    p0=prior_m[:,0]
    reverse_i=(p0*(safe_log(p0)-logg[:,0])).sum(-1)
    qc=x/np.maximum(g[:,:-1,:,None],1e-300)
    px=prior_m[:,:-1,:,None]*np.exp(edge)
    reverse_t=(px*(edge-logcond)).sum((-1,-2))
    reverse_m=((prior_m*(safe_log(prior_m)-logg)).sum(-1)*valid).sum(-1)/length
    return dict(reverse_initial_kl=reverse_i,reverse_transition_kl=(reverse_t*ev).sum(-1),
                reverse_sequence_kl=(reverse_i+(reverse_t*ev).sum(-1))/length,
                reverse_marginal_kl=reverse_m,ce=(li+(lt*ev).sum(-1))/length,
                initial_kl=init_kl,transition_kl=trans_kl,
                sequence_kl=(init_kl+trans_kl)/length,marginal_kl=marginal)

def sample(init,edge,uniform):
    # init [B,7], edge [B,T-1,7,7], uniform [B,S,T]
    b,s,t=uniform.shape
    paths=np.zeros((b,s,t),dtype=np.int64)
    paths[:,:,0]=(uniform[:,:,0,None]>np.cumsum(np.exp(init),-1)[:,None,:]).sum(-1).clip(0,6)
    probs=np.exp(edge);bi=np.arange(b)[:,None]
    for i in range(1,t):
        p=probs[bi,i-1,paths[:,:,i-1]]
        paths[:,:,i]=(uniform[:,:,i,None]>np.cumsum(p,-1)).sum(-1).clip(0,6)
    return paths

def sample_posterior(g,x,u):
    init=safe_log(g[:,0]);cond=x/np.maximum(g[:,:-1,:,None],1e-300)
    cond=cond/np.maximum(cond.sum(-1,keepdims=True),1e-300)
    # Unreachable rows do not affect valid paths.
    cond=np.where(cond.sum(-1,keepdims=True)>0,cond,1/7)
    return sample(init,safe_log(cond),u)

def path_stats(paths,length):
    out=[]
    for i,l in enumerate(length):
        p=paths[i,:,:l];r=GROUP[p];sw=np.diff(p,axis=-1)!=0
        durations=[]
        for row in p:
            cuts=np.r_[0,np.where(np.diff(row)!=0)[0]+1,l];durations.extend(np.diff(cuts)/20)
        out.append(dict(switch=float(sw.mean()),ground=float((p!=0).mean()),
          region=np.bincount(r.ravel(),minlength=3).astype(float).tolist(),
          duration_quantiles=np.quantile(durations,[.1,.5,.9]).tolist(),
          state=np.bincount(p.ravel(),minlength=7)/p.size,
          transition=np.bincount((7*p[:,:-1]+p[:,1:]).ravel(),minlength=49).reshape(7,7)/max(p[:,:-1].size,1)))
    return out

def summarize_paths(paths,length,sides):
    st=path_stats(paths,length)
    # Batches contain adjacent left/right feet from the same source.
    pairs=[]
    for i in range(0,len(length)-1,2):
        l=min(length[i],length[i+1])
        a=paths[i,:,:l]!=0;b=paths[i+1,:,:l]!=0
        pairs.append([float((a!=b).mean()),float((a&b).mean())])
    return st,pairs

def mean_tree(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}

@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0'
    train,val=data_cache(d);feat,sd=compute_feature_stats(train);mean,cov,*_=load_smpl_buffers()
    results={};cases={}
    for seed in SEEDS:
        ref=build('A',mean,cov,feat,sd,d).eval()
        ref.load_state_dict(torch.load(STORE/f'A_stage1_{seed}.pt',map_location=d,weights_only=True))
        for arm in ('A','B','C'):
            for stage in (1,2):
                model=build(arm,mean,cov,feat,sd,d).eval()
                model.load_state_dict(torch.load(STORE/f'{arm}_stage{stage}_{seed}.pt',map_location=d,weights_only=True))
                rows=[];pair_rows=[];rng=np.random.default_rng(20261221)
                for start in range(0,len(val['lens']),16):
                    ids=list(range(start,min(start+16,len(val['lens']))))
                    a,z,l,s,txt=make_batch(val,ids,d);g=model.smpl_mean[s];T=a.shape[1]
                    f,e=model.compatibility(a,z,g,l)
                    ri,re=ref.contact_prior(txt,g,s,T)

                    ci,ce=model.contact_prior(txt,g,s,T)

                    # Derange by source pair, keeping the two feet on the same caption.
                    other=[(i+2)%len(val['lens']) for i in ids]
                    di,de=model.contact_prior(val['text'][other].to(d),g,s,T)
                    ci,ce,di,de,ri,re,oi,oe,ff,ee=map(n,(ci,ce,di,de,ri,re,ci,ce,f,e))
                    lens=l.cpu().numpy()
                    rg,rx,rlg,rlc=posterior_logs(ri,ff,re+ee,lens)
                    og,ox,olg,olc=posterior_logs(oi,ff,oe+ee,lens)
                    pm=prior_marginals(ci,ce)
                    cr=compare(rg,rx,ci,ce,pm,lens,rlg,rlc);co=compare(og,ox,ci,ce,pm,lens,olg,olc)
                    cd=compare(rg,rx,di,de,prior_marginals(di,de),lens,rlg,rlc)
                    u=rng.random((len(ids),32,T))
                    ps=sample(ci,ce,u);qs=sample_posterior(rg,rx,u)
                    pst,pp=summarize_paths(ps,lens,None);qst,qp=summarize_paths(qs,lens,None)
                    for j in range(len(ids)):
                        rows.append(dict(source=(start+j)//2,side=int(s[j]),**{'reference_'+k:float(v[j]) for k,v in cr.items()},
                          **{'own_'+k:float(v[j]) for k,v in co.items()},
                          text_advantage=float(cd['ce'][j]-cr['ce'][j]),
                          prior_switch=pst[j]['switch'],reference_switch=qst[j]['switch'],
                          prior_ground=pst[j]['ground'],reference_ground=qst[j]['ground'],
                          prior_duration_median=pst[j]['duration_quantiles'][1],
                          reference_duration_median=qst[j]['duration_quantiles'][1],
                          prior_duration_quantiles=pst[j]['duration_quantiles'],
                          reference_duration_quantiles=qst[j]['duration_quantiles'],
                          prior_state=pst[j]['state'].tolist(),reference_state=qst[j]['state'].tolist(),
                          prior_transition=pst[j]['transition'].tolist(),
                          reference_transition=qst[j]['transition'].tolist(),
                          prior_region=(np.array(pst[j]['region'])/sum(pst[j]['region'])).tolist(),
                          reference_region=(np.array(qst[j]['region'])/sum(qst[j]['region'])).tolist()))
                    pair_rows.extend(zip(pp,qp))
                key=f'{arm}_stage{stage}_{seed}';cases[key]=rows
                numeric=[{k:v for k,v in r.items() if k not in ('source','side') and np.isscalar(v)} for r in rows]
                stats=mean_tree(numeric)
                for k in ('prior_region','reference_region','prior_duration_quantiles','reference_duration_quantiles',
                          'prior_state','reference_state','prior_transition','reference_transition'):
                    stats[k]=np.mean([r[k] for r in rows],0).tolist()
                for k in ('prior_switch','reference_switch','prior_ground','reference_ground'):
                    stats[k+'_source_quantiles']=np.quantile([r[k] for r in rows],[.1,.5,.9]).tolist()
                if pair_rows:
                    pairs=np.asarray(pair_rows);stats['bilateral_prior']=pairs[:,0].mean(0).tolist()
                    stats['bilateral_reference']=pairs[:,1].mean(0).tolist()
                results[key]=stats
                print(key,stats['reference_sequence_kl'],stats['text_advantage'],flush=True)
    (ROOT/'prior_results.json').write_text(json.dumps(results,indent=2)+'\n')
    import gzip
    with gzip.open(ROOT/'prior_cases.json.gz','wt') as f:json.dump(cases,f,separators=(',',':'))
    prompt_results={}
    tokenizer,_=clip.load('ViT-B/32',device=d,jit=False)
    text=tokenizer.encode_text(clip.tokenize(PROMPTS,truncate=True).to(d)).float()
    del tokenizer
    for seed in SEEDS:
        for arm in ('A','B','C'):
            model=build(arm,mean,cov,feat,sd,d).eval()
            model.load_state_dict(torch.load(STORE/f'{arm}_stage2_{seed}.pt',map_location=d,weights_only=True))
            prompt_results[f'{arm}_{seed}']={}
            for pi,prompt in enumerate(PROMPTS):
                txt=text[pi:pi+1].repeat(2,1);s=torch.tensor([0,1],device=d)
                ini,edge=model.contact_prior(txt,model.smpl_mean[s],s,120)
                u=np.random.default_rng(20261221).random((2,64,120))
                p=sample(n(ini),n(edge),u);ground=p!=0
                prompt_results[f'{arm}_{seed}'][prompt]=dict(ground_by_side=ground.mean((1,2)).tolist(),
                  early_ground=ground[:,:,:30].mean((1,2)).tolist(),late_ground=ground[:,:,-30:].mean((1,2)).tolist(),
                  switch_by_side=(np.diff(p,axis=-1)!=0).mean((1,2)).tolist(),
                  bilateral_alternation=float((ground[0]!=ground[1]).mean()))
    (ROOT/'prompt_results.json').write_text(json.dumps(prompt_results,indent=2)+'\n')
if __name__=='__main__':main()
