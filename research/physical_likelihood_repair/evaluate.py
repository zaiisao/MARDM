"""Frozen evaluation on measured pressure; labels are used only for reporting."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.metrics import confusion_matrix
from .likelihood import compatibility, VARIANTS
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from models.foot_contact.geometry import support_point_positions, foot_frame
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.underpressure_supervised_contact.train_and_eval import load_initial_lik

ROOT=Path(__file__).resolve().parent
DATA='/disk3/jaehoon/underpressure_supervised_20261220'
SEEDS=(3407,3408,3409)

def posterior(init, transition, frame, edge):
    # All inputs are CPU float64 arrays; fixed-length windows.
    n,t,k=frame.shape
    f=np.empty_like(frame); f[:,0]=init+frame[:,0]
    for i in range(1,t):
        f[:,i]=np.logaddexp.reduce(f[:,i-1,:,None]+transition+edge[:,i-1],axis=1)+frame[:,i]
    b=np.zeros_like(frame)
    for i in range(t-2,-1,-1):
        b[:,i]=np.logaddexp.reduce(transition+edge[:,i]+frame[:,i+1,None,:]+b[:,i+1,None,:],axis=2)
    z=logsumexp(f[:,-1],axis=-1)
    gamma=np.exp(f+b-z[:,None,None])
    xi=np.exp(f[:,:-1,:,None]+transition+edge+frame[:,1:,None,:]+b[:,1:,None,:]-z[:,None,None,None])
    return gamma,xi,z

def events(ref,pred,valid):
    # Greedy nearest matching, at most 5 frames (250 ms). Missing events reported separately.
    pairs=[]
    for sign in (1,-1):
        r=np.where((np.diff(ref.astype(int))==sign)&valid[:-1]&valid[1:])[0]
        p=np.where((np.diff(pred.astype(int))==sign)&valid[:-1]&valid[1:])[0]
        choices=sorted((abs(int(a)-int(b)),i,j) for i,a in enumerate(r) for j,b in enumerate(p)
                       if abs(int(a)-int(b))<=5)
        usedr=set();usedp=set();err=[]
        for d,i,j in choices:
            if i not in usedr and j not in usedp:
                usedr.add(i);usedp.add(j);err.append(d/20)
        pairs.append([len(r),len(err),sum(err),len(p)])
    return pairs

def score(w,gamma,xi):
    cat=w['cat'].numpy(); mask=w['mask'].numpy()
    p=np.stack((gamma[:,0],gamma[:,1:3].sum(1),gamma[:,3:].sum(1)),axis=-1)
    pb=np.clip(1-gamma[:,0],1e-9,1-1e-9)
    y=np.isin(cat,[1,2,3]); v=cat!=4; vr=np.isin(cat,[0,1,2])
    cm=np.bincount(2*y[v].astype(int)+(pb[v]>=.5),minlength=4).reshape(2,2)
    cr=np.bincount(3*cat[vr]+p[vr].argmax(-1),minlength=9).reshape(3,3)
    return dict(subject=w['subject'],sequence=w['sequence'],stairs=w['is_stairs'],
        binary_cm=cm.tolist(),region_cm=cr.tolist(),
        n=int(v.sum()),nr=int(vr.sum()),brier=float(((pb[v]-y[v])**2).sum()),
        nll=float(-(y[v]*np.log(pb[v])+(~y[v])*np.log1p(-pb[v])).sum()),
        mass=float((gamma*mask).sum()),entropy=float(-(gamma*np.log(gamma.clip(1e-300))).sum()),
        frames=len(cat),occupancy=gamma.sum(0).tolist(),transitions=xi.sum(0).tolist(),
        events=events(y,pb>=.5,v))

def summary(rows):
    if not rows:return {}
    cm=np.sum([r['binary_cm'] for r in rows],0); cr=np.sum([r['region_cm'] for r in rows],0)
    def div(a,b):return float(a/max(float(b),1e-15))
    def f1(c):
        return 2*np.diag(c)/np.maximum(c.sum(0)+c.sum(1),1)
    n=sum(r['n'] for r in rows); frames=sum(r['frames'] for r in rows)
    ev=np.sum([r['events'] for r in rows],0)
    tr=np.sum([r['transitions'] for r in rows],0)
    return dict(windows=len(rows),sequences=len(set((r['subject'],r['sequence']) for r in rows)),
        binary_f1=float(f1(cm)[1]),balanced_accuracy=float((np.diag(cm)/np.maximum(cm.sum(1),1)).mean()),
        precision=div(cm[1,1],cm[:,1].sum()),recall=div(cm[1,1],cm[1].sum()),
        brier=div(sum(r['brier'] for r in rows),n),nll=div(sum(r['nll'] for r in rows),n),
        regional_macro_f1=float(f1(cr).mean()),class_f1=f1(cr).tolist(),binary_confusion=cm.tolist(),
        regional_confusion=cr.tolist(),compatible_mass=div(sum(r['mass'] for r in rows),frames),
        entropy=div(sum(r['entropy'] for r in rows),frames),
        occupancy=(np.sum([r['occupancy'] for r in rows],0)/frames).tolist(),
        transition_frequency=(tr/max(tr.sum(),1)).tolist(),
        stick_fraction=div(sum(tr[i,i] for i in (1,3,5)),tr.sum()),
        slide_fraction=div(sum(tr[i,j] for i,j in ((1,2),(2,1),(2,2),(3,4),(4,3),(4,4),(5,6),(6,5),(6,6))),tr.sum()),
        onset_offset=[dict(reference=int(a),matched=int(b),predicted=int(d),
          missed_rate=1-div(b,a),mae_s=div(c,b) if b else None) for a,b,c,d in ev])

def bootstrap(rows,base,seed=20261220):
    # Resample paired source sequences, retaining both feet and all windows.
    keys=sorted(set((r['subject'],r['sequence']) for r in rows))
    if not keys:return {}
    def group(rs):
        out={k:[] for k in keys}
        for r in rs:
            k=(r['subject'],r['sequence'])
            if k in out:out[k].append(r)
        return out
    a,b=group(rows),group(base)
    # Compact sufficient statistics avoid repeated full summaries.
    def stats(g):
        return np.array([np.r_[np.sum([r['binary_cm'] for r in g[k]],axis=0).ravel(),
                                 np.sum([r['region_cm'] for r in g[k]],axis=0).ravel(),
                                 sum(r['brier'] for r in g[k]),sum(r['nll'] for r in g[k]),
                                 sum(r['n'] for r in g[k])] for k in keys])
    def metric(x):
        c=x[...,:4].reshape(*x.shape[:-1],2,2); d=x[...,4:13].reshape(*x.shape[:-1],3,3)
        return np.stack([2*c[...,1,1]/np.maximum(c[...,1,:].sum(-1)+c[...,:,1].sum(-1),1),
          (2*np.diagonal(d,axis1=-2,axis2=-1)/np.maximum(d.sum(-1)+d.sum(-2),1)).mean(-1),
          x[...,13]/np.maximum(x[...,15],1),x[...,14]/np.maximum(x[...,15],1)],-1)
    a,b=stats(a),stats(b); rng=np.random.default_rng(seed); ix=rng.integers(len(keys),size=(2000,len(keys)))
    delta=metric(a[ix].sum(1))-metric(b[ix].sum(1))
    point=metric(a.sum(0))-metric(b.sum(0))
    return {k:dict(delta=float(v),ci95=np.quantile(delta[:,i],[.025,.975]).tolist())
            for i,(k,v) in enumerate(zip(('binary_f1','regional_macro_f1','brier','nll'),point))}

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch',type=int,default=64)
    p.add_argument('--calibrated',default=None,help='Optional directory of unsupervised checkpoints')
    p.add_argument('--out',required=True); args=p.parse_args()
    torch.set_num_threads(2); device=torch.device(args.device)
    data=torch.load(DATA+'/dataset_20hz.pt',map_location='cpu',weights_only=False)[args.split]
    geom=load_smpl_buffers()[0].to(device)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    all_results={}
    for seed in SEEDS:
        orig=load_initial_lik(seed,device).eval()
        models={'original':orig}
        for name,prefix in [('supervised','B_supervised'),('unsupervised','D_unsupervised')]:
            m=PhysicalObservationLikelihood().to(device)
            m.load_state_dict(torch.load(DATA+f'/{prefix}_seed{seed}.pt',map_location=device,weights_only=True));models[name]=m.eval()
        if args.calibrated:
            for name in ('original_fit','height_fit','velocity_fit','no_pitch_fit'):
                m=PhysicalObservationLikelihood().to(device)
                m.load_state_dict(torch.load(Path(args.calibrated)/f'{name}_seed{seed}.pt',map_location=device,weights_only=True))
                models[name]=m.eval()
        configs=[(n,m,'baseline',False) for n,m in models.items()]
        configs += [('region_uniform',orig,'baseline',True)]
        configs += [(v,orig,v,False) for v in VARIANTS if v!='baseline']
        if args.calibrated:
            configs += [(n+'_variant',models[n],v,False) for n,v in
                [('height_fit','height'),('velocity_fit','height_velocity'),('no_pitch_fit','height_velocity_no_pitch')]]
        seed_results={}
        for name,model,variant,balanced in configs:
            rows=[]
            with torch.no_grad():
                for start in range(0,len(data),args.batch):
                    ws=data[start:start+args.batch]
                    a=torch.stack([w['ankle'] for w in ws]).to(device)
                    t=torch.stack([w['toe'] for w in ws]).to(device)
                    side=torch.tensor([w['side'] for w in ws],device=device)
                    lens=torch.tensor([w['len'] for w in ws],device=device)
                    f,e=compatibility(model,a,t,geom[side],lens,variant)
                    f=f.double().cpu().numpy();e=e.double().cpu().numpy()
                    # Independent region-balanced categorical prior at every step.
                    q=np.array([1/3,1/6,1/6,1/12,1/12,1/12,1/12]) if balanced else np.ones(7)/7
                    init=np.log(q); trans=np.broadcast_to(np.log(q),(7,7))
                    gam,xi,_=posterior(init,trans,f,e)
                    rows.extend(score(w,g,x) for w,g,x in zip(ws,gam,xi))
            seed_results[name]=rows
            print(seed,name,'windows',len(rows),flush=True)
        all_results[str(seed)]=seed_results
    # Per-window sufficient statistics retained for reproducibility, outside compact summary.
    import gzip
    with gzip.open(out/'cases.json.gz','wt') as f:json.dump(all_results,f,separators=(',',':'))
    report={}
    for seed,models in all_results.items():
        report[seed]={}
        for name,rows in models.items():
            scopes={}
            for scope,subset in [('level',[r for r in rows if not r['stairs']]),('stairs',[r for r in rows if r['stairs']]),('all',rows)]:
                baseline=[r for r in models['original'] if scope=='all' or r['stairs']==(scope=='stairs')]
                scopes[scope]=dict(metrics=summary(subset),paired_vs_original=bootstrap(subset,baseline) if subset else {},
                  subjects={s:summary([r for r in subset if r['subject']==s]) for s in sorted(set(r['subject'] for r in subset))})
            report[seed][name]=scopes
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
