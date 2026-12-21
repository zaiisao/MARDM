"""Historical frozen-Arm-C crop and posterior-path adapter."""
from pathlib import Path
import numpy as np
import torch
from utils.motion_process import recover_from_ric
DATA=Path('/disk4/jaehoon/HumanML3D')

def entries(ds):
    return [(i,c,a,b) for i,pairs in enumerate(ds['pairs']) for c,a,b,_,_ in pairs if b-a>=4]

def n(x): return x.detach().double().cpu().numpy()

from .historical_sampling import posterior_logs, sample_posterior

class Adapter:
    def __init__(self,ds,emb,teacher,ae,mu,sd,device,*,corrected=False):
        self.ds=ds;self.emb=emb;self.teacher=teacher;self.ae=ae;self.mu=mu;self.sd=sd;self.d=device
        self.raw={};self.paths={};self.corrected=corrected
    def raw_motion(self,i):
        if i not in self.raw:
            mid=self.ds['motions'][i]['mid']
            self.raw[i]=np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[:,:67].astype('float32')
        return self.raw[i]
    @torch.no_grad()
    def batch(self,items,seed_value=0,crop=False):
        rng=np.random.default_rng(seed_value);selected=[]
        for i,c,a,b in items:
            if b-a>196:
                a+=int(rng.integers(0,b-a-196+1)) if crop else 0;b=a+196
            b=a+((b-a)//4)*4
            selected.append((i,c,a,b))
        lens=torch.tensor([b-a for i,c,a,b in selected],device=self.d)
        T=int(lens.max());B=len(selected)
        raw=torch.zeros(B,T,67,device=self.d)
        for j,(i,c,a,b) in enumerate(selected):
            raw[j,:b-a]=torch.from_numpy(self.raw_motion(i)[a:b]).to(self.d)
        txt=self.emb[[c for i,c,a,b in selected]].to(self.d,dtype=torch.float32)
        states=torch.zeros(B,2,T,dtype=torch.long,device=self.d)
        if self.corrected:
            # Each source/crop has its own reproducible stream, independent of cache
            # misses, batch ordering, and the maximum duration of other samples.
            import hashlib
            from models.foot_contact.lengths import contact_prior_for_lengths
            world=recover_from_ric(raw,22)
            for j,key in enumerate(selected):
                cache_key=(int(seed_value),key)
                L=key[3]-key[2]
                if cache_key not in self.paths:
                    ankles=torch.stack((world[j,:L,7],world[j,:L,8]))
                    toes=torch.stack((world[j,:L,10],world[j,:L,11]))
                    sides=torch.arange(2,device=self.d)
                    gg=self.teacher.smpl_mean[sides]
                    ll=lens[j].expand(2)
                    f,e=self.teacher.compatibility(ankles,toes,gg,ll)
                    ini,edge=contact_prior_for_lengths(self.teacher.contact_prior,
                        txt[j:j+1].expand(2,-1),gg,sides,L,ll)
                    q,x,*_=posterior_logs(n(ini),n(f),n(edge+e),ll.cpu().numpy())
                    digest=hashlib.sha256(repr(cache_key).encode()).digest()
                    rng_key=np.random.default_rng(int.from_bytes(digest[:8],'little'))
                    self.paths[cache_key]=sample_posterior(q,x,rng_key.random((2,1,L)))[:,0].copy()
                states[j,:,:L]=torch.from_numpy(self.paths[cache_key]).to(self.d)
            geom=self.teacher.smpl_mean[torch.tensor([0,1],device=self.d)].reshape(1,12).expand(B,-1)
            z=self.ae.encode_for_valid_lengths((raw-self.mu)/self.sd,lens)
            return z,lens//4,txt,geom,states,raw,lens
        missing=[j for j,key in enumerate(selected) if key not in self.paths]
        if missing:
            world=recover_from_ric(raw,22)
            ix=torch.tensor(missing,device=self.d)
            ankles=torch.stack((world[ix,:,7],world[ix,:,8]),dim=1).reshape(-1,T,3)
            toes=torch.stack((world[ix,:,10],world[ix,:,11]),dim=1).reshape(-1,T,3)
            sides=torch.tensor([0,1]*len(missing),device=self.d)
            ll=lens[ix].repeat_interleave(2);gg=self.teacher.smpl_mean[sides]
            f,e=self.teacher.compatibility(ankles,toes,gg,ll)
            ini,edge=self.teacher.contact_prior(txt[ix].repeat_interleave(2,0),gg,sides,T)
            q,x,*_=posterior_logs(n(ini),n(f),n(edge+e),ll.cpu().numpy())
            u=rng.random((len(missing)*2,1,T))
            paths=sample_posterior(q,x,u)[:,0].reshape(len(missing),2,T)
            for mi,j in enumerate(missing):
                key=selected[j];L=key[3]-key[2]
                self.paths[key]=paths[mi,:,:L].copy()
        for j,key in enumerate(selected):
            L=key[3]-key[2]
            states[j,:,:L]=torch.from_numpy(self.paths[key]).to(self.d)
        geom=self.teacher.smpl_mean[torch.tensor([0,1],device=self.d)].reshape(1,12).expand(B,-1)
        z=self.ae.encode((raw-self.mu)/self.sd)
        return z,lens//4,txt,geom,states,raw,lens


class CanonicalAdapter(Adapter):
    """Corrected length-aware targets and reproducible source/crop posterior paths."""
    def __init__(self, ds, emb, teacher, ae, mu, sd, device):
        super().__init__(ds, emb, teacher, ae, mu, sd, device, corrected=True)
