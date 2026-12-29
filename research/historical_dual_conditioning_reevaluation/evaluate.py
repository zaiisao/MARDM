#!/usr/bin/env python3
"""CPU-only reevaluation of the four saved December 2026 contact arms."""
import csv, json
from pathlib import Path
import numpy as np

ROOT = Path('/disk1/jaehoon')
ARMS = {
    'A': ROOT/'direct_only_contact_training_20261222/mar_only',
    'B': ROOT/'direct_denoiser_contact_20261221/generation',
    'C': ROOT/'direct_only_contact_20261222/generation',
    'D': ROOT/'direct_only_contact_training_20261222/generation',
}
PANEL = Path(__file__).resolve().parent/'panel_manifest.json'
OUT = Path(__file__).resolve().parent/'results'
FPS, SD = 20, 0.020287618041038513
FEET = [7, 10, 8, 11]
NONFOOT = [i for i in range(22) if i not in (7, 8, 10, 11)]

def both(x): return x[:, :-1] & x[:, 1:]
def plans(s):
    p,q=s[:,:-1],s[:,1:]
    stick=(p==q)&np.isin(p,[1,3,5]); same=(p>0)&(q>0)&((p-1)//2==(q-1)//2)
    slide=(p==q)&np.isin(p,[2,4,6])
    return {'ALL':np.ones_like(stick),'AIR':both(s==0),'STICK':stick,'SLIDE':slide,'MIXED':same&~(stick|slide),'SLIDE_LEGACY':same&~stick}
def summarize_motion(w,s):
    # Supplied evaluator's ankle/toe calculations; no geometry path available.
    x=w.astype(float)[:,FEET].reshape(len(w),2,2,3).transpose(1,0,2,3)
    v=np.diff(x,axis=1)*FPS
    return {'x':x,'speed_m_s':np.linalg.norm(v,axis=-1),
            'horizontal_m_s':np.linalg.norm(v[...,[0,2]],axis=-1),
            'abs_vertical_m_s':np.abs(v[...,1]),
            'acc':np.linalg.norm(np.diff(v,axis=1)*FPS,axis=-1)}
def metric(f,mask,key): return float(f[key][mask].mean()) if mask.any() else None
def root_metrics(w):
    r=w[:,0];v=np.diff(r,axis=0)*FPS
    return float(np.linalg.norm(r[-1,[0,2]]-r[0,[0,2]])),float(np.linalg.norm(v[:,[0,2]],axis=-1).mean())
def body_speed(w): return float(np.linalg.norm(np.diff(w[:,NONFOOT],axis=0)*FPS,axis=-1).mean())
def rows_for(w,s,source,arm,kind):
    f=summarize_motion(w,s); rows=[]
    for name,m in plans(s).items():
        if not m.any(): continue
        contact=name in ('STICK','SLIDE','MIXED','SLIDE_LEGACY')
        spans=[]
        for side,mask in enumerate(m):
            bounds=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
            for start,end in bounds:
                for point in range(2):
                    delta=f['x'][side,end,point]-f['x'][side,start,point]
                    spans.append(float(np.linalg.norm(delta[[0,2]])))
        row=dict(source=source,arm=arm,motion=kind,plan=name,foot_edges=int(m.sum()),
                 ankle_toe_3d_m_s=metric(f,m,'speed_m_s'),horizontal_m_s=metric(f,m,'horizontal_m_s'),
                 abs_vertical_m_s=metric(f,m,'abs_vertical_m_s'))
        # Acceleration samples are centered on adjacent eligible velocity edges.
        am=m[:,:-1]&m[:,1:]
        row['acceleration_m_s2']=float(f['acc'][am].mean()) if am.any() else None
        row['ankle_toe_episode_net_horizontal_m']=float(np.mean(spans)) if spans else None
        root=w[:,0];rv=np.diff(root,axis=0)*FPS; eligible=m.any(axis=0)
        row['root_travel_m']=root_metrics(w)[0] if name=='ALL' else None
        row['root_speed_m_s']=float(np.linalg.norm(rv[eligible][:,[0,2]],axis=-1).mean()) if eligible.any() else None
        nv=np.diff(w[:,NONFOOT],axis=0)*FPS
        row['nonfoot_speed_m_s']=float(np.linalg.norm(nv[eligible],axis=-1).mean()) if eligible.any() else None
        rows.append(row)
    return rows
def boot(d, seed=3407, n=20000):
    d=np.asarray(d,float);d=d[np.isfinite(d)]
    if not len(d):return dict(n=0,mean=None,median=None,ci95=[None,None],wins=0,losses=0,ties=0)
    rng=np.random.default_rng(seed); means=np.mean(d[rng.integers(0,len(d),(n,len(d)))],axis=1)
    return dict(n=len(d),mean=float(d.mean()),median=float(np.median(d)),ci95=np.percentile(means,[2.5,97.5]).tolist(),wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()))
def main():
    panel=json.loads(PANEL.read_text())['rows']; assert len(panel)==48
    out=[]; ids={a:[] for a in ARMS}; plan_ref={}
    for start in range(0,48,4):
        fn=f'step_02000_{start:03d}.npz'
        arrays={a:np.load(d/(f'step_00000_{start:03d}.npz' if a=='A' else fn)) for a,d in ARMS.items()}
        b=arrays['B']
        for a,z in arrays.items():
            assert np.array_equal(z['states'],b['states']) and np.array_equal(z['lengths'],b['lengths']),f'unmatched {a} {start}'
            assert z['world'].shape==b['world'].shape
            assert np.isfinite(z['world']).all() and np.isfinite(z['states']).all()
            if 'reference' in z: assert z['reference'].shape==b['reference'].shape
            assert np.isin(z['states'],range(7)).all()
        for j,L in enumerate(b['lengths']):
            src=panel[start+j]['source']
            s=b['states'][j,:,:L]
            for a,z in arrays.items():
                ids[a].append(src)
                out += rows_for(z['world'][j,:L],s,src,a,'generated')
            out += rows_for((b if 'reference' in b else next(z for z in arrays.values() if 'reference' in z))['reference'][j,:L],s,src,'REF','reference_inferred_plan')
    for a in ARMS: assert len(ids[a])==48 and set(ids[a])==set(ids['B']), (a,len(ids[a]),len(ids['B']))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'per_source.csv').open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in out for k in r))
        wr=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');wr.writeheader();wr.writerows(out)
    summary={}
    lookup={(r['arm'],r['source'],r['plan']):r for r in out if r['motion']=='generated'}
    refs={ (r['source'],r['plan']):r for r in out if r['motion'].startswith('reference') }
    for plan in ('STICK','AIR','SLIDE','MIXED','ALL'):
        summary[plan]={}
        for metric in ('horizontal_m_s','abs_vertical_m_s','ankle_toe_3d_m_s','acceleration_m_s2','ankle_toe_episode_net_horizontal_m','root_travel_m','root_speed_m_s','nonfoot_speed_m_s'):
            summary[plan][metric]={}
            for a in ARMS:
                vals=np.asarray([r[metric] for (aa,_,pp),r in lookup.items() if aa==a and pp==plan and r[metric] is not None])
                if vals.size: summary[plan][metric][a]=dict(n=int(vals.size),mean=float(vals.mean()),median=float(np.median(vals)))
            vals=np.asarray([r[metric] for (src,pp),r in refs.items() if pp==plan and r[metric] is not None])
            if vals.size: summary[plan][metric]['REF']=dict(n=int(vals.size),mean=float(vals.mean()),median=float(np.median(vals)))
            for comp in ('B-D','B-A','B-C'):
                aa,bb={'B-D':('B','D'),'B-A':('B','A'),'B-C':('B','C')}[comp]
                common=sorted(src for src in ({src for ar,src,p in lookup if ar==aa and p==plan}&{src for ar,src,p in lookup if ar==bb and p==plan})
                              if lookup[(aa,src,plan)][metric] is not None and lookup[(bb,src,plan)][metric] is not None)
                d=[lookup[(aa,s,plan)][metric]-lookup[(bb,s,plan)][metric] for s in common]
                summary[plan][metric][comp]=boot(d)
            if metric in ('horizontal_m_s','abs_vertical_m_s','ankle_toe_3d_m_s'):
                errs={}
                for a in ARMS:
                    vals=[]
                    for (aa,src,pp),row in lookup.items():
                        ref=refs.get((src,pp))
                        if aa==a and pp==plan and ref and row[metric] is not None and ref[metric] is not None:
                            vals.append(abs(row[metric]-ref[metric]))
                    if vals: errs[a]=dict(n=len(vals),mean=float(np.mean(vals)),median=float(np.median(vals)))
                for comp,(aa,bb) in {'B-D':('B','D'),'B-A':('B','A'),'B-C':('B','C')}.items():
                    common=sorted(src for ar,src,pp in lookup if ar==aa and pp==plan and (src,plan) in refs and (bb,src,plan) in lookup)
                    ds=[abs(lookup[(aa,src,plan)][metric]-refs[(src,plan)][metric])-abs(lookup[(bb,src,plan)][metric]-refs[(src,plan)][metric]) for src in common]
                    errs[comp]=boot(ds)
                summary[plan].setdefault('absolute_error_to_reference',{})[metric]=errs
        sep={}
        for a in (*ARMS,'REF'):
            vals=[]
            srcs=({s for ar,s,p in lookup if ar==a} if a!='REF' else {s for s,p in refs})
            for src in sorted(srcs):
                tab=lookup if a!='REF' else refs
                st=tab.get((a,src,'STICK')) if a!='REF' else tab.get((src,'STICK'))
                air=tab.get((a,src,'AIR')) if a!='REF' else tab.get((src,'AIR'))
                if st and air and st['horizontal_m_s'] is not None and air['horizontal_m_s'] is not None: vals.append(air['horizontal_m_s']-st['horizontal_m_s'])
            sep[a]=dict(n=len(vals),mean=float(np.mean(vals)) if vals else None,median=float(np.median(vals)) if vals else None)
        pairs={}
        for name,(left,right) in {'B-D':('B','D'),'B-A':('B','A'),'B-C':('B','C')}.items():
            def difference(a,src):
                st=lookup.get((a,src,'STICK')); air=lookup.get((a,src,'AIR'))
                if a=='REF': st=refs.get((src,'STICK')); air=refs.get((src,'AIR'))
                if not st or not air:return None
                return air['horizontal_m_s']-st['horizontal_m_s']
            common=sorted(set(s for a,s,p in lookup if a==left and p=='STICK') & set(s for a,s,p in lookup if a==right and p=='STICK'))
            ds=[difference(left,src)-difference(right,src) for src in common if difference(left,src) is not None and difference(right,src) is not None]
            pairs[name]=boot(ds)
        sep['contrasts']=pairs
        summary[plan]['air_minus_stick']=sep
    summary['validation']={'sources':len(set(ids['B'])),'batches_per_arm':12,'frames_per_second':FPS,'geometry_available':False,'historical_support_reproduction':'unavailable: original geometry g is absent from saved NPZ arrays and no cache was located','secondary_grounding_clearance':'unavailable: requires original geometry'}
    (OUT/'bootstrap_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary['validation']))
if __name__=='__main__':main()
