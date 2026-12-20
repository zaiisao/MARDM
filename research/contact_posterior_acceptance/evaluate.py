"""Frozen posterior physical consistency diagnostics. No optimization."""
import json,gzip,re,os
from pathlib import Path
import numpy as np
import torch
from research.region_balanced_contact_training.train import STORE,SEEDS,data_cache,build
from research.region_balanced_contact_training.eval_prior import n,posterior_logs,sample_posterior
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import compute_feature_stats,make_batch
from models.foot_contact.semantics import classify_contact_transitions
OUT=Path(__file__).parent
BASE=OUT
if os.environ.get("POSTERIOR_EXPANDED")=="1":OUT=BASE/"expanded";OUT.mkdir(exist_ok=True)
FPS=20
CLASS=np.asarray(classify_contact_transitions(torch.arange(7)[:,None],torch.arange(7)[None,:]))
POINT=np.array([1,1,1,1,1,2,2])
THRESH=[1,2,5,10,20]
PATTERNS={
 'standing':r'\b(stand\w*|stood|stationary|still)\b',
 'walking_running':r'\b(walk\w*|run\w*|ran|jog\w*)\b',
 'turning_pivoting':r'\b(turn\w*|pivot\w*|spin\w*|rotat\w*)\b',
 'jumping_landing':r'\b(jump\w*|land\w*|leap\w*|hop\w*)\b',
 'sliding_shuffling':r'\b(slid\w*|shuffl\w*|skate\w*)\b',
 'single_leg':r'\b(one|single|left|right) (leg|foot)\b'}
def positions(ank,toe,g):
    # Independent NumPy implementation. Geometry coefficients are in foot lengths.
    d=toe-ank; length=np.linalg.norm(d,axis=-1,keepdims=True);u=d/length
    up=np.zeros_like(u);up[...,1]=1
    v=up-(up*u).sum(-1,keepdims=True)*u
    v=v/np.linalg.norm(v,axis=-1,keepdims=True)
    co=g.reshape(3,2)
    return ank[:,None,:]+length[:,None,:]*(co[None,:,0,None]*u[:,None,:]+co[None,:,1,None]*v[:,None,:])
def quant(v,w):
    v=np.asarray(v).ravel();w=np.asarray(w).ravel()
    keep=(w>1e-10)&np.isfinite(v);v=v[keep];w=w[keep]
    if not len(v):return dict(weight=0.,q=None,mean=None)
    ix=np.argsort(v);v=v[ix];w=w[ix];c=np.cumsum(w);total=c[-1]
    return dict(weight=float(total),mean=float(np.dot(v,w)/total),
       q=np.interp(np.array([.1,.5,.9,.99])*total,c,v).tolist())
def totals(v,w):
    return dict(sum=float(np.sum(w)),weighted=float(np.sum(v*w)))
def stat(ank,toe,g,q,x,paths,sc):
    pts=positions(ank,toe,g);L=len(ank)
    vel=np.linalg.norm(np.diff(pts[:,:,[0,2]],axis=0),axis=-1)*FPS*100
    vertical=np.abs(np.diff(pts[...,1],axis=0))*FPS*100
    # Each edge uses the CURRENT state's support point, exactly as production.
    selected=vel[:,POINT];selv=vertical[:,POINT]
    x=x[:L-1]; q=q[:L]
    w=x.reshape(L-1,49)
    speed=np.broadcast_to(selected[:,None,:],(L-1,7,7)).reshape(L-1,49)
    vs=np.broadcast_to(selv[:,None,:],(L-1,7,7)).reshape(L-1,49)
    classes=CLASS.ravel()
    def byclass(values):
        return {name:quant(values[:,classes==i],w[:,classes==i]) for i,name in enumerate(('STICK','SLIDE','FREE'))}
    out={'frames':L,'edge_class':{},'windows':{},'thresholds':{},'state':{}}
    out['landmarks']={str(p):dict(height_cm=quant(pts[:,p,1]*100,np.ones(L)),
       speed_cm_s=quant(vel[:,p],np.ones(L-1)),
       vertical_cm_s=quant(vertical[:,p],np.ones(L-1))) for p in range(3)}
    current_ground=np.broadcast_to((np.arange(7)>0)[None,:],(7,7)).ravel()
    region_change=(CLASS==2) & (np.arange(7)[:,None]>0) & (np.arange(7)[None,:]>0)
    out['release']=dict(grounded_edge_weight=float(w[:,current_ground].sum()),
      region_change_weight=float(x[:,region_change].sum()),
      stationary_grounded_free_weight=float((w[:,(classes==2)&current_ground]*
        (speed[:,(classes==2)&current_ground]<=2)).sum()),
      stationary_grounded_slide_weight=float((w[:,(classes==1)&current_ground]*
        (speed[:,(classes==1)&current_ground]<=2)).sum()))
    for i,name in enumerate(('STICK','SLIDE','FREE')):
        mask=classes==i;ww=w[:,mask];vv=speed[:,mask]
        gm=mask&current_ground
        out['edge_class'][name]=dict(grounded_weight=float(w[:,gm].sum()),
          stationary_le2_weight=float((w[:,gm]*(speed[:,gm]<=2)).sum()),
          moving_gt20_weight=float((w[:,gm]*(speed[:,gm]>20)).sum()),
          speed_cm_s=quant(vv,ww),vertical_cm_s=quant(vs[:,mask],ww),
          above_cm_s={str(t):float(ww[vv>t].sum()/max(ww.sum(),1e-12)) for t in THRESH})
    d=toe-ank;unit=d/np.linalg.norm(d,axis=-1,keepdims=True)
    pitch=np.arcsin(np.clip(unit[:,1],-1,1))
    co=g.reshape(3,2);flat=np.arctan(-(co[0,1]-co[1,1])/(co[0,0]-co[1,0]))
    out['physical_residuals']={}
    for k in range(7):
        p=POINT[k]
        target=flat if k in (1,2) else sc['other_pitch_mean']
        htarget=sc['air_height_mean'] if k==0 else 0.
        out['physical_residuals'][str(k)]=dict(
          height_residual_cm=quant((pts[:,p,1]-htarget)*100,q[:,k]),
          pitch_residual_rad=quant(pitch-target,q[:,k]))
    dv=np.diff(pts,axis=0)[...,[0,2]]*FPS
    out['velocity_components_m_s']={}
    for ci,name in enumerate(('STICK','SLIDE','FREE')):
        cw=x[:,CLASS==ci]
        components=np.broadcast_to(dv[:,POINT][:,None,:,:],(L-1,7,7,2))[:,CLASS==ci,:]
        out['velocity_components_m_s'][name]={axis:quant(components[...,j],cw)
          for j,axis in enumerate(('x','z'))}
    for k in range(7):
        p=POINT[k]
        out['state'][str(k)]=dict(speed_cm_s=quant(vel[:,p],q[1:,k]),
           height_cm=quant(pts[:,p,1]*100,q[:,k]),vertical_cm_s=quant(vertical[:,p],q[1:,k]))
    out['displacement_curve']={}
    # Fixed pad and tip; bins are average net horizontal speed over each window.
    # Store weighted counts for pooling without averaging ratios.
    bins=[0,1,2,5,10,20,50,np.inf]
    for point in (1,2):
      for window in (1,2,4,10):
        if L<=window:continue
        net=np.linalg.norm(pts[window:,point][:,[0,2]]-pts[:-window,point][:,[0,2]],axis=-1)*100
        speed=net*FPS/window; gw=q[window:,1:].sum(-1)
        sw=q[window:][:,[1,3,5]].sum(-1)
        out['displacement_curve'][f'point{point}_{window*50}ms']={
           'ground':np.histogram(speed,bins,weights=gw)[0].tolist(),
           'stick':np.histogram(speed,bins,weights=sw)[0].tolist()}
    out['persistent_stick']={}
    # STICK transitions require the same odd state throughout the window.
    # Exact probability of each constant-state path segment.
    for window in (2,4,10):
      if L<=window:continue
      accs=[];nets=[];weights=[]
      for k in (1,3,5):
        point=POINT[k]
        weight=q[:-window,k].copy()
        cond=x[:,k,k]/np.maximum(q[:-1,k],1e-300)
        for offset in range(window):weight*=cond[offset:offset+L-window]
        acc=np.convolve(vel[:,point]/FPS,np.ones(window),mode='valid')
        net=np.linalg.norm((pts[window:,point][:,[0,2]]-pts[:-window,point][:,[0,2]]),axis=-1)*100
        accs.extend(acc);nets.extend(net);weights.extend(weight)
      accs=np.asarray(accs);nets=np.asarray(nets);weights=np.asarray(weights)
      out['persistent_stick'][str(window*50)]=dict(acc_cm=quant(accs,weights),net_cm=quant(nets,weights),
        above_cm_s={str(t):float(weights[accs>t*window/FPS].sum()) for t in THRESH})
    # Frame-grounded proxy uses pad for all states; repeat with tip independently.
    ground=q[:,1:].sum(-1);stick=q[:,[1,3,5]].sum(-1)
    for point in (1,2):
        for window in (1,2,4,10): # 50,100,200,500 ms
            if L<=window:continue
            delta=pts[window:,point][:,[0,2]]-pts[:-window,point][:,[0,2]]
            net=np.linalg.norm(delta,axis=-1)*100
            acc=np.convolve(vel[:,point]/FPS,np.ones(window),mode='valid')
            key=f'point{point}_{window*50}ms'
            # Endpoint posterior, no assertion of persistent contact.
            gw=ground[window:];sw=stick[window:];sl=q[window:,[2,4,6]].sum(-1)
            out['windows'][key]=dict(stick_acc_cm=quant(acc,sw),slide_acc_cm=quant(acc,sl),
              stick_net_cm=quant(net,sw),slide_net_cm=quant(net,sl))
        for t in THRESH:
            v=vel[:,point];gw=ground[1:];sw=stick[1:];lw=q[1:,[2,4,6]].sum(-1)
            slow=v<=t;pred=sw>=lw
            out['thresholds'][f'point{point}_{t}']=dict(
              slow_weight=float(gw[slow].sum()),fast_weight=float(gw[~slow].sum()),
              slow_stick=float(sw[slow].sum()),fast_stick=float(sw[~slow].sum()),
              slow_correct=float(gw[slow & pred].sum()),fast_correct=float(gw[(~slow)&(~pred)].sum()),
              stick_probability_slow=float(sw[slow].sum()/max(gw[slow].sum(),1e-12)),
              stick_probability_fast=float(sw[~slow].sum()/max(gw[~slow].sum(),1e-12)))
    # Sampled paths provide a separate realization check.
    sp=paths[:,:L];cl=CLASS[sp[:,:-1],sp[:,1:]]
    chosen=vel[np.arange(L-1)[None,:],POINT[sp[:,1:]]]
    out['sampled']=dict(stick_fraction=float((cl==0).mean()),
      stick_above_5=float(((cl==0)&(chosen>5)).sum()/max((cl==0).sum(),1)),
      stick_above_20=float(((cl==0)&(chosen>20)).sum()/max((cl==0).sum(),1)))
    return out

def proxy_scores(ank,toe,g,q,vq):
    pts=positions(ank,toe,g);L=len(ank);out={}
    for window in (1,2,4,10):
      if L<=window:continue
      dist=np.linalg.norm(pts[window:,1][:,[0,2]]-pts[:-window,1][:,[0,2]],axis=-1)*100
      gw=q[window:,1:].sum(-1)
      for threshold in THRESH:
        moving=dist>threshold*window/FPS
        step=np.linalg.norm(pts[window:,1][:,[0,2]]-pts[window-1:-1,1][:,[0,2]],axis=-1)*100*FPS
        full=q[window:][:,[1,3,5]].sum(-1)/np.maximum(gw,1e-12)
        vg=vq[window:,1:].sum(-1)
        vel=vq[window:][:,[1,3,5]].sum(-1)/np.maximum(vg,1e-12)
        for name,pred in [('full',full>=.5),('velocity_only',vel>=.5),('geometric',step<=threshold)]:
          out[f'{window*50}ms_{threshold}_{name}']=dict(
             slow=float(gw[~moving].sum()),fast=float(gw[moving].sum()),
             slow_correct=float(gw[(~moving)&pred].sum()),fast_correct=float(gw[moving&(~pred)].sum()))
    return out

def gradient(model,a,z,g,l,q,x):
    # Detached posterior expected physical NLL, differentiate only recorded coordinates.
    a=a.detach().requires_grad_(True);z=z.detach().requires_grad_(True)
    f,e=model.compatibility(a,z,g,l)
    qt=torch.as_tensor(q,device=a.device,dtype=a.dtype)
    xt=torch.as_tensor(x,device=a.device,dtype=a.dtype)
    valid=torch.arange(a.shape[1],device=a.device)[None]<l[:,None]
    ev=torch.arange(a.shape[1]-1,device=a.device)[None]+1<l[:,None]
    ct=torch.as_tensor(CLASS,device=a.device)
    losses={'frame':-(f*qt*valid[...,None]).sum((1,2))}
    for i,name in enumerate(('STICK','SLIDE','FREE')):
        losses[name]=-(e*xt*(ct==i)*ev[...,None,None]).sum((1,2,3))
    # Restrict additional edge diagnostics to independently measured fast
    # supports. The posterior is detached throughout.
    from models.foot_contact.geometry import support_point_positions
    with torch.no_grad():
        safe_z=torch.where(valid[...,None],z,a+a.new_tensor([1,0,0]))
        pts=support_point_positions(a,safe_z,g)
        dv=(pts[:,1:]-pts[:,:-1])[...,[0,2]]
        v=torch.linalg.vector_norm(dv,dim=-1)*FPS*100
        ids=torch.as_tensor(POINT,device=a.device)
        speed=v[:,:,ids][:,:,None,:]
    for threshold in (5,10,20):
        mask=(ct==0)[None,None] & (speed>threshold) & ev[...,None,None]
        losses[f'STICK_gt{threshold}']=-(e*xt*mask).sum((1,2,3))
    # Horizontal trajectory expansion, same translation applied to ankle and toe
    # preserves foot orientation and vertical coordinates.
    da=a.detach()-a.detach()[:,:1];dt=da
    mask=a.new_tensor([1,0,1]);res={}
    for name,loss in losses.items():
        ga,gz=torch.autograd.grad(loss.sum(),(a,z),retain_graph=True)
        direction=((ga*da+gz*dt)*mask*valid[...,None]).sum((1,2))
        norm=((ga.square()+gz.square())*valid[...,None]).sum((1,2)).sqrt()
        res[name]=dict(nll=loss.detach().cpu().tolist(), dilation_derivative=direction.detach().cpu().tolist(),
            coordinate_gradient_norm=norm.detach().cpu().tolist())
    return res

@torch.no_grad()
def infer(model,a,z,g,l,txt,s,velocity_only=False):
    f,e=model.compatibility(a,z,g,l);i,t=model.contact_prior(txt,g,s,a.shape[1])
    if velocity_only:f=torch.zeros_like(f)
    q,x,*_=posterior_logs(n(i),n(f),n(t+e),l.cpu().numpy())
    return q,x
def main():
    torch.set_num_threads(2);d='cuda:0'
    tr,va=data_cache(d);feat,sd=compute_feature_stats(tr);mean,cov,*_=load_smpl_buffers()
    manifest=json.loads((BASE.parent/'region_balanced_contact_training/training_manifest.json').read_text())
    ids=manifest['val_ids']
    if os.environ.get("POSTERIOR_EXPANDED")=="1":
        from research.contact_posterior_acceptance.extra_panel import load
        va,ids=load(tr,va)
    from research.contact_posterior_acceptance.extra_panel import tags
    labels=[tags(cap) for cap in va['caps'][::2]]
    (OUT/'panel.json').write_text(json.dumps(dict(ids=ids,categories=labels,
      category_note='Overlapping first-caption regex tags, not independent movement annotations.',
      training_overlap=manifest['canonical_source_overlap'],fps=FPS),indent=2)+'\n')
    allrows={};perturb={}
    for seed in SEEDS:
      for stage in (1,2):
        m=build('A',mean,cov,feat,sd,d).eval()
        m.load_state_dict(torch.load(STORE/f'A_stage{stage}_{seed}.pt',map_location=d,weights_only=True))
        m.requires_grad_(False);rows=[];pr=[]
        sc={k:float(v) for k,v in m.scales().items()}
        for start in range(0,len(va['lens']),8):
            ix=list(range(start,min(start+8,len(va['lens']))))
            a,z,l,s,txt=make_batch(va,ix,d);g=m.smpl_mean[s]
            q,x=infer(m,a,z,g,l,txt,s)
            with torch.enable_grad():gr=gradient(m,a,z,g,l,q,x)
            rng=np.random.default_rng(20261221+start)
            paths=sample_posterior(q,x,rng.random((len(ix),16,a.shape[1])))
            velq,velx=infer(m,a,z,g,l,txt,s,True)
            for j,idx in enumerate(ix):
                L=int(l[j]);side=int(s[j])
                with torch.no_grad():
                    aa=n(a[j,:L]);zz=n(z[j,:L]);gg=n(g[j])
                r=stat(aa,zz,gg,q[j],x[j],paths[j],sc)
                r.update(index=idx,source=ids[idx//2],side=side,categories=labels[idx//2],
                  proxy=proxy_scores(aa,zz,gg,q[j,:L],velq[j,:L]),
                  gradients={k:{v:vv[j] for v,vv in val.items()} for k,val in gr.items()},
                  velocity_only_ground_tv=float(np.abs(q[j,:L,1:].sum(-1)-velq[j,:L,1:].sum(-1)).mean()))
                rows.append(r)
            # Correlated ankle/toe translation, independent per frame; not measured noise.
            for mm in (1,2,5):
                gen=torch.Generator(device=d).manual_seed(777+start)
                noise=torch.randn(a.shape,device=d,generator=gen)*(mm/1000)
                pq,px=infer(m,a+noise,z+noise,g,l,txt,s)
                for j,idx in enumerate(ix):
                    L=int(l[j]);valid=L-1
                    pr.append(dict(index=idx,mm=mm,
                      node_tv=float(np.abs(pq[j,:L]-q[j,:L]).sum(-1).mean()/2),
                      stick_change=float((pq[j,:L][:,[1,3,5]].sum(-1)-q[j,:L][:,[1,3,5]].sum(-1)).mean()),
                      transition_tv=float(np.abs(px[j,:valid]-x[j,:valid]).sum((-1,-2)).mean()/2)))
        key=f'{seed}_stage{stage}';allrows[key]=rows;perturb[key]=pr
        print(key,len(rows),flush=True)
        with gzip.open(OUT/'cases.json.gz','wt') as f:json.dump(allrows,f,separators=(',',':'),allow_nan=False)
        with gzip.open(OUT/'perturbations.json.gz','wt') as f:json.dump(perturb,f,separators=(',',':'),allow_nan=False)
if __name__=='__main__':
    with torch.no_grad():main()
