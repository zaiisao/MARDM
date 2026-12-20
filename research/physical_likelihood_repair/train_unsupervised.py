"""Optional Phase II runner. Not run in this campaign after the frozen screen failed.

Uses HumanML3D only, identical motion draws per arm, fixed physical means and
scales parameterized by the original likelihood. No pressure labels are read.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from utils.motion_process import recover_from_ric
from models.foot_contact.chain import chain_log_partition_forward
from research.underpressure_supervised_contact.train_and_eval import load_initial_lik
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import DATA_ROOT
from .likelihood import compatibility

SCALES=('raw_air_sd','raw_contact_sd','raw_flat_pitch_sd','raw_other_pitch_sd',
        'raw_stick_sd','raw_slide_increment','raw_free_increment')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--steps',type=int,default=300);p.add_argument('--motions',type=int,default=512)
    p.add_argument('--variants',nargs='+',default=['baseline','height','height_velocity','height_velocity_no_pitch'])
    a=p.parse_args();torch.set_num_threads(2);d=a.device
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    ids=(DATA_ROOT/'train.txt').read_text().splitlines()
    np.random.default_rng(12345).shuffle(ids);feet=[]
    for mid in ids:
        file=DATA_ROOT/'new_joint_vecs'/f'{mid.strip()}.npy'
        if not file.exists():continue
        x=np.load(file)[:,:67].astype('float32')
        if not 16<=len(x)<=196 or not np.isfinite(x).all():continue
        j=recover_from_ric(torch.from_numpy(x)[None],22)[0]
        for side,(ank,toe) in enumerate(((7,10),(8,11))):
            delta=j[:,toe]-j[:,ank];ln=delta.norm(dim=-1)
            if (ln<1e-4).any() or (delta[:,1].abs()/ln.clamp_min(1e-8)>.99).any():continue
            feet.append((j[:,ank],j[:,toe],side,mid.strip()))
        if len(feet)>=2*a.motions:break
    if not feet:raise RuntimeError('No valid training feet')
    geom=load_smpl_buffers()[0].to(d)
    for seed in (3407,3408,3409):
        for variant in a.variants:
            model=load_initial_lik(seed,d)
            for n,v in model.named_parameters():v.requires_grad_(n in SCALES)
            opt=torch.optim.Adam([v for v in model.parameters() if v.requires_grad],lr=.02)
            rng=np.random.default_rng(seed+9123);losses=[]
            for step in range(a.steps):
                ix=rng.choice(len(feet),16,replace=len(feet)<16)
                rows=[feet[i] for i in ix];length=torch.tensor([len(r[0]) for r in rows],device=d)
                t=int(length.max());ank=torch.zeros(len(rows),t,3,device=d);toe=torch.zeros_like(ank)
                for i,(u,v,_,_) in enumerate(rows):
                    ank[i,:len(u)]=u.to(d);toe[i,:len(v)]=v.to(d)
                g=geom[torch.tensor([r[2] for r in rows],device=d)]
                f,e=compatibility(model,ank,toe,g,length,variant)
                init=torch.full((len(rows),7),-np.log(7.),device=d)
                loss=-chain_log_partition_forward(init,f,e-np.log(7.),length).sum()/length.sum()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                losses.append(float(loss.detach()))
            torch.save(model.state_dict(),out/f'{variant}_seed{seed}.pt')
            (out/f'{variant}_seed{seed}.json').write_text(json.dumps(dict(seed=seed,variant=variant,
              steps=a.steps,lr=.02,trainable=SCALES,loss=losses,motion_ids=sorted(set(r[3] for r in feet)),
              objective='negative chain log partition per frame; nonbaseline is a compatibility potential'),indent=2))
if __name__=='__main__':main()
