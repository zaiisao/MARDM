"""Matched HumanML3D-only Stage I fitting and Stage II prior distillation."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
import clip
from models.foot_contact.chain import chain_log_partition
from models.foot_contact.prior import ContactMarkovPrior,marginal_distillation_loss
from research.fixed_geometry_contact.models_abc import ContactModelABC,load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import load_split_dataset,make_batch,compute_feature_stats,seed_all
from research.region_balanced_contact_training.prior import FactorPrior,initialize_heads
from research.region_balanced_contact_training.chain_fast import marginals

STORE=Path('/disk3/jaehoon/region_balanced_contact_20261221')
SEEDS=(3407,3408,3409)

def build(arm,mean,cov,feat,sd,device):
    m=ContactModelABC('C_det_smpl_mean',feat,sd,mean,cov)
    if arm=='C':
        original=m.contact_prior.state_dict()
        factor=FactorPrior()
        factor.load_state_dict(original,strict=True)
        m.contact_prior=factor
    m=m.to(device)
    initialize_heads(m.contact_prior,arm)
    return m

def data_cache(device):
    path=STORE/'humanml_cache.pt'
    if path.exists():return torch.load(path,map_location='cpu',weights_only=False)
    c,_=clip.load('ViT-B/32',device=device,jit=False);c.eval()
    train=load_split_dataset('train.txt',512,c,device)
    val=load_split_dataset('val.txt',128,c,device)
    torch.save((train,val),path)
    return train,val

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');a=p.parse_args()
    torch.set_num_threads(2);d=a.device;STORE.mkdir(parents=True,exist_ok=True)
    train,val=data_cache(d);feat,sd=compute_feature_stats(train)
    mean,cov,*_=load_smpl_buffers()
    for seed in SEEDS:
        for arm in ('A','B','C'):
            p1=STORE/f'{arm}_stage1_{seed}.pt';p2=STORE/f'{arm}_stage2_{seed}.pt'
            if p2.exists():continue
            seed_all(seed);model=build(arm,mean,cov,feat,sd,d)
            if p1.exists():
                model.load_state_dict(torch.load(p1,map_location=d,weights_only=True))
            else:
                opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0.)
                rng=np.random.default_rng(seed);losses=[]
                for step in range(400):
                    ids=rng.integers(len(train['lens']),size=16).tolist()
                    an,to,l,s,txt=make_batch(train,ids,d);g=model.smpl_mean[s]
                    f,e=model.compatibility(an,to,g,l)
                    ini,edge=model.contact_prior(txt,g,s,an.shape[1])
                    loss=-chain_log_partition(ini,f,edge+e,l).mean()
                    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                    if step in (0,99,199,299,399):
                        losses.append([step+1,float(loss.detach())]);print(seed,arm,'stage1',step+1,losses[-1][1],flush=True)
                torch.save(model.state_dict(),p1)
                p1.with_suffix('.json').write_text(json.dumps(dict(seed=seed,arm=arm,steps=400,lr=.001,batch=16,losses=losses),indent=2))
            teacher=copy.deepcopy(model).eval().requires_grad_(False)
            model.requires_grad_(False);model.contact_prior.requires_grad_(True);model.train()
            opt=torch.optim.Adam(model.contact_prior.parameters(),lr=.0005)
            rng=np.random.default_rng(seed+20000);losses=[]
            for step in range(150):
                ids=rng.choice(len(train['lens']),size=16,replace=False).tolist()
                an,to,l,s,txt=make_batch(train,ids,d);g=model.smpl_mean[s]
                with torch.no_grad():
                    f,e=teacher.compatibility(an,to,g,l);ini,edge=teacher.contact_prior(txt,g,s,an.shape[1])
                    gamma,xi=marginals(ini,f,edge+e,l)
                si,se=model.contact_prior(txt,g,s,an.shape[1])
                loss=marginal_distillation_loss(gamma,xi,si,se,l)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.contact_prior.parameters(),1.);opt.step()
                if step in (0,49,99,149):
                    losses.append([step+1,float(loss.detach())]);print(seed,arm,'stage2',step+1,losses[-1][1],flush=True)
            torch.save(model.state_dict(),p2)
            p2.with_suffix('.json').write_text(json.dumps(dict(seed=seed,arm=arm,steps=150,lr=.0005,batch=16,losses=losses),indent=2))
if __name__=='__main__':main()
