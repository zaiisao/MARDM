"""Matched native MAR/DDPM generation and fixed-plan metrics."""
import argparse,gzip,json,re
from functools import lru_cache
from unittest.mock import patch
import numpy as np
import torch
from research.full_dataset_contact_diffusion_recovery.common import *
from research.full_dataset_contact_training.build_full_dataset import parse_captions
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.semantics import classify_contact_transitions,STICK,SLIDE,support_indices
from research.region_balanced_contact_training.eval_prior import sample
from models.foot_contact.geometry import FPS
from utils.evaluators import MotionCLIP

PAT=[r'\b(walk\w*|stroll\w*)\b',r'\b(run\w*|ran|jog\w*)\b',
     r'\b(jump\w*|hop\w*|leap\w*)\b',r'\b(stand\w*|still|stationary)\b',
     r'\b(turn\w*|pivot\w*|spin\w*)\b',r'\b(slid\w*|shuffl\w*)\b']
BONES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),
       (9,12),(9,13),(9,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]
@lru_cache(maxsize=5000)
def cached_caps(mid,length):
    return parse_captions(DATA/"texts"/f"{mid}.txt",length)
def caption_for(ds,item):
    i,c,a,b=item;m=ds['motions'][i]
    caps=cached_caps(m['mid'],m['len'])
    for pair,cap in zip(ds['pairs'][i],caps):
        if pair[0]==c and pair[1]==a and pair[2]==b:return cap[0]
    return 'caption unavailable'
def panel(ds,count):
    pool=entries(ds);rng=np.random.default_rng(90017);rng.shuffle(pool)
    labeled=[(it,caption_for(ds,it)) for it in pool if 32<=it[3]-it[2]<=196]
    chosen=[];used=set()
    for pat in PAT:
        for it,cap in labeled:
            src=ds['motions'][it[0]]['src']
            if src not in used and re.search(pat,cap,re.I):
                chosen.append((it,cap));used.add(src)
                if sum(bool(re.search(pat,c,re.I)) for _,c in chosen)>=max(1,count//len(PAT)):break
    for it,cap in labeled:
        if len(chosen)>=count:break
        src=ds['motions'][it[0]]['src']
        if src not in used:chosen.append((it,cap));used.add(src)
    return chosen[:count]
def events(a,b):
    nr=npred=tp=0;errs=[]
    for aa,bb in zip(a,b):
        for direct in (1,-1):
            r=np.flatnonzero(np.diff(aa.astype(int))==direct)+1
            p=np.flatnonzero(np.diff(bb.astype(int))==direct)+1
            nr+=len(r);npred+=len(p);ri=set();pi=set()
            for d,i,j in sorted((abs(int(x-y)),i,j) for i,x in enumerate(r) for j,y in enumerate(p)):
                if i in ri or j in pi:continue
                ri.add(i);pi.add(j);tp+=d<=2;errs.append(min(d/20,.5))
            errs.extend([.5]*(len(r)+len(p)-len(ri)-len(pi)))
    return (2*tp/(nr+npred) if nr+npred else None,float(np.mean(errs)) if errs else None)
@torch.no_grad()
def metrics(world,geom,states,sc):
    # One unpadded source, states [2,T]. All physical tests use supplied plans.
    L=len(world);a=world[:,[7,8]].transpose(0,1);t=world[:,[10,11]].transpose(0,1)
    pts=support_point_positions(a,t,geom.reshape(2,6))
    idx=support_indices(states)
    chosen=pts.gather(2,idx[...,None,None].expand(-1,-1,1,3)).squeeze(2)
    dst=idx[:,1:,None,None].expand(-1,-1,1,3)
    vel=(pts[:,1:].gather(2,dst)-pts[:,:-1].gather(2,dst)).squeeze(2)[...,[0,2]]*20
    speed=vel.norm(dim=-1);tc=classify_contact_transitions(states[:,:-1],states[:,1:])
    height=chosen[...,1];low=pts[...,1].min(-1).values
    grounded=low.abs()<=.04;proxy_stick=grounded[:,1:] & grounded[:,:-1] & (speed<=.12)
    stick=tc==STICK;slide=tc==SLIDE;air=states==0;contact=~air
    def avg(v,mask):return float(v[mask].mean()) if mask.any() else None
    onset,terr=events(contact.cpu().numpy(),grounded.cpu().numpy())
    ref_stick=(states[:,1:]>0)&(states[:,1:]%2==1)
    stick_f1=float(2*(ref_stick&proxy_stick).sum()/(ref_stick.sum()+proxy_stick.sum()).clamp_min(1))
    _,_,_,pitch=foot_frame(a,t);pitch=pitch[...,0]
    flat=(states==1)|(states==2)
    fp=flat_ankle_to_toe_angle(geom.reshape(2,6))[:,None]
    pres=pitch-torch.where(flat,fp,torch.full_like(pitch,sc['other_pitch_mean']))
    root=world[:,0].clone();root[:,1]=0
    bodyv=torch.diff(world,dim=0)*20
    bone=torch.stack([(world[:,i]-world[:,j]).norm(dim=-1) for i,j in BONES],-1)
    drifts=[]
    for foot in range(2):
        m=stick[foot].cpu().numpy();start=0
        while start<len(m):
            if not m[start]:start+=1;continue
            end=start+1
            while end<len(m) and m[end]:end+=1
            drifts.append(float((chosen[foot,end,[0,2]]-chosen[foot,start,[0,2]]).norm()*100))
            start=end
    htarget=torch.where(air,torch.full_like(height,sc['air_height_mean']),torch.zeros_like(height))
    return dict(stick_cm_s=avg(speed*100,stick),slide_cm_s=avg(speed*100,slide),
      stick_episode_drift_cm=float(np.mean(drifts)) if drifts else None,
      penetration_cm=float(torch.relu(-pts[...,1]).mean()*100),
      contact_height_abs_cm=avg(height.abs()*100,contact),air_clearance_cm=avg(height*100,air),
      pitch_abs_error_rad=float(pres.abs().mean()),height_residual_rms_cm=float((height-htarget).square().mean().sqrt()*100),
      contact_event_f1_100ms=onset,event_error_s=terr,stick_proxy_f1=stick_f1,
      unnecessary_ground_events=int((torch.diff(grounded.int(),dim=1)!=0).sum()),
      root_speed_m_s=float(torch.diff(root,dim=0).norm(dim=-1).mean()*20),
      root_travel_m=float(torch.diff(root,dim=0).norm(dim=-1).sum()),
      swing_speed_m_s=avg(speed,(air[:,1:]&air[:,:-1])),
      body_speed_m_s=float(bodyv.norm(dim=-1).mean()),
      jerk_m_s3=float(torch.diff(world,n=3,dim=0).norm(dim=-1).mean()*8000),
      bone_length_sd_m=float(bone.std(dim=0).mean()),
      grounding_adherence=float((grounded==contact).float().mean()),
      airborne_adherence=avg((~grounded).float(),air),
      sticking_adherence=avg(proxy_stick.float(),ref_stick),
      velocity_residual_rms_cm_s=float(speed.square().mean().sqrt()*100))
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,default=10000);p.add_argument('--count',type=int,default=18)
    p.add_argument('--variant',choices=['trained','J3'],default='trained')
    p.add_argument('--checkpoint',default=None,help='Optional explicit generator checkpoint');p.add_argument('--suffix',default='');p.add_argument('--cfg',type=float,default=1.);p.add_argument('--device',default='cuda:0');p.add_argument('--controls',default='correct,shifted,shuffled,absent,prior,side_swapped')
    args=p.parse_args();torch.set_num_threads(2);seed();verify();d=args.device
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    adapter=Adapter(va,emb,teacher,ae,mu,sd,d);pan=panel(va,args.count)
    m=generator(d).eval();m.encode_text=lambda x:x
    if args.variant=='J3':
        path=Path('/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/J3/checkpoint_001000.pt')
        ck=torch.load(path,map_location='cpu',weights_only=False)
        inc=m.load_state_dict(ck['ema_trainable'],strict=False)
        if inc.unexpected_keys:raise RuntimeError(str(inc))
    else:
        path=Path(args.checkpoint) if args.checkpoint else STORE/f'step_{args.step:05d}.pt'
        ck=torch.load(path,map_location='cpu',weights_only=False)
        inc=m.load_state_dict(ck['model'],strict=False)
    if args.variant=='trained' and (any(not k.startswith('clip_model.') for k in inc.missing_keys) or inc.unexpected_keys):raise RuntimeError(str(inc))
    del ck
    semantic=None
    sempath=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')
    if sempath.exists():
        semantic=MotionCLIP(67).to(d).eval().requires_grad_(False)
        semantic.load_state_dict(torch.load(sempath,map_location='cpu',weights_only=False)['contrast_model'])
    sc={k:float(v) for k,v in teacher.scales().items()}
    out=[];motions=[];plans=[];manifest=[]
    for i,(it,cap) in enumerate(pan):
        manifest.append(dict(index=i,source=va['motions'][it[0]]['src'],mid=va['motions'][it[0]]['mid'],entry=it,caption=cap))
    (OUT/f'eval_panel_{args.count}.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for start in range(0,len(pan),4):
        its=[it for it,_ in pan[start:start+4]]
        z,l,txt,g,st,raw,lens=adapter.batch(its,seed_value=90017)
        for mode in ['recorded','ae']+args.controls.split(','):
            plan=st.clone()
            if mode=='shifted':
                for j,L in enumerate(lens.tolist()):plan[j,:,:L]=st[j,:,:L].roll(12,-1)
            elif mode=='reversed':
                # Time reversal has a reference kinematic witness: reversed recorded motion.
                for j,L in enumerate(lens.tolist()):plan[j,:,:L]=st[j,:,:L].flip(-1)
            elif mode=='side_swapped':
                plan=st.flip(1)
            elif mode=='shuffled':
                rng=np.random.default_rng(90017)
                for j,L in enumerate(lens.tolist()):plan[j,:,:L]=st[j,:,torch.as_tensor(rng.permutation(L),device=d)]
            elif mode=='prior':
                sides=torch.tensor([0,1]*len(l),device=d);gg=g.reshape(-1,6)
                ini,ed=dep.contact_prior(txt.repeat_interleave(2,0),gg,sides,st.shape[-1])
                u=np.random.default_rng(90017).random((len(l)*2,1,st.shape[-1]))
                plan=torch.as_tensor(sample(n(ini),n(ed),u)[:,0],device=d).reshape_as(st)
            if mode=='recorded':decoded=(raw-mu)/sd
            elif mode=='ae':decoded=ae.decode_for_valid_lengths(z,l)
            else:
                torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
                priorities=torch.rand(len(l),int(l.max()),device=d)
                if mode=='absent':
                    original=m.contact_tokens
                    with patch.object(m,'contact_tokens',lambda gg,ss,p:(original(gg,ss,p)[0],None,None)):
                        lat=m.generate(txt,l,18,args.cfg,geometry=g,contact_states=plan,initial_priorities=priorities)
                else:lat=m.generate(txt,l,18,args.cfg,geometry=g,contact_states=plan,initial_priorities=priorities)
                decoded=ae.decode_for_valid_lengths(lat,l)
            phys=recover_from_ric(decoded*sd+mu,22)
            captions=[cap for _,cap in pan[start:start+len(l)]]
            scores=None
            if semantic:
                me=semantic.encode_motion(decoded,lens);te=semantic.encode_text(captions)
                scores=torch.nn.functional.cosine_similarity(me,te).tolist()
            for j,L in enumerate(lens.tolist()):
                row=metrics(phys[j,:L],g[j],plan[j,:,:L],sc)
                row.update(index=start+j,source=manifest[start+j]['source'],mode=mode,
                   text_cosine=None if scores is None else scores[j])
                out.append(row)
            motions.append(dict(mode=mode,start=start,motion=decoded.cpu().numpy(),states=plan.cpu().numpy(),
                                lengths=lens.cpu().numpy(),geometry=g.cpu().numpy()))
        print('generation batch',start,flush=True)
    tag=f'{"J3" if args.variant=="J3" else f"{args.step:05d}"}_cfg{args.cfg:g}_n{args.count}{args.suffix}'
    with gzip.open(OUT/f'metrics_{tag}.json.gz','wt') as f:json.dump(out,f,separators=(',',':'),allow_nan=False)
    folder=STORE/'generation';folder.mkdir(exist_ok=True)
    for v in motions:np.savez_compressed(folder/f"{tag}_{v['start']:03d}_{v['mode']}.npz",**v)
if __name__=='__main__':main()
