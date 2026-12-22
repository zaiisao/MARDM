"""Joint diffusion/velocity reconstruction adaptation, bounded at 1000 updates."""
import argparse,gzip,json
from pathlib import Path
import torch
from models.MARDM import MARDM
from physmard_direct_profile import sha256,verify_dependencies
from research.upstream_aligned_continuation.run import (
    Setup,schedule,load_semantic,atomic,write,CACHE,DATA)
from research.complete_root_velocity_oracle.run import load_start
from research.complete_root_velocity_oracle.common import batch_train
from research.joint_velocity_conditioning.diagnostics import prepare_panel,teacher,generation

STEPS=(0,25,100,250,500,1000)

def dump(path,data):
    with gzip.open(path,'wt') as f:json.dump(data,f,separators=(',',':'),allow_nan=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=torch.device(a.device)
    if d.type!='cuda' or d.index is None or not torch.cuda.is_available():raise RuntimeError('CUDA required')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    verify_dependencies([DATA/'Mean.npy',DATA/'Std.npy',CACHE/'caption_embs.pt',
        Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')])
    s=Setup(d,0.);s.mode();base=load_start(s)
    s.m.DiffMLPs.net.enable_root_velocity()
    for p in s.m.parameters():p.requires_grad_(False)
    net=s.m.DiffMLPs.net
    vp=net.velocity_embed.weight
    mlp=[p for n,p in net.named_parameters() if not n.startswith(('contact_embed.','velocity_embed.'))]
    for p in mlp:p.requires_grad_(True)
    vp.requires_grad_(True)
    assert not net.contact_embed.weight.requires_grad
    assert all(not p.requires_grad for p in s.ae.parameters())
    opt=torch.optim.AdamW([dict(params=mlp,lr=2e-5),dict(params=[vp],lr=2e-4)],
                          betas=(.9,.99),weight_decay=0.)
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    semantic=load_semantic(d)
    panel=prepare_panel(s,val);batches=schedule(s.tr,2,16)
    write(out/'config.json',dict(base=base,device=str(d),updates=1000,eval_steps=STEPS,
        batch=16,epoch=2,offset=2000,seed_base=53000,optimizer='AdamW',betas=[.9,.99],
        lr_mlp=2e-5,lr_velocity=2e-4,weight_decay=0.,clip=1.,
        objective='derived diffusion reconstruction NLL only',physics=False,
        trainable_mlp_names=[n for n,p in net.named_parameters()
                             if p.requires_grad and n!='velocity_embed.weight'],
        panel='fixed archive batch starts 0,20,40',timesteps='0,T//4,T//2,3T//4,T-1',
        conditioning_gate='Previous gate plus teacher improvement, meaningful magnitude and preservation screens; see report.'))
    write(out/'panel_mapping.json',[m for *_,mapping in panel for m in mapping])
    def check(label,generate=False):
        dump(out/f'teacher_{label}.json.gz',teacher(s,panel))
        if generate:dump(out/f'generation_{label}.json.gz',generation(s,panel,semantic))
        s.mode();print('evaluation',label,flush=True)
    # Compare with the identical pre-adaptation initialization and the archived
    # projection-only model using the same diagnostic draws.
    check('initial',True)
    old=torch.load('research/complete_root_velocity_oracle/results/velocity_01000.pt',
                   map_location=d,weights_only=False)['velocity_weight']
    with torch.no_grad():vp.copy_(old)
    check('projection_only',True)
    with torch.no_grad():vp.zero_()
    del old
    for step in range(1,1001):
        torch.manual_seed(53000+step);torch.cuda.manual_seed_all(53000+step)
        z,l,txt,g,st,lens,v=batch_train(s,batches[2000+step-1],53000+step)
        opt.zero_grad(set_to_none=True)
        *_,loss=MARDM.forward_loss(s.m,z,txt,l,geometry=g,contact_states=st,
            root_velocity=v,return_prediction=True,return_vlb=True)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite reconstruction')
        loss.backward()
        gn=float(torch.nn.utils.clip_grad_norm_(mlp+[vp],1.,error_if_nonfinite=True))
        opt.step()
        with (out/'train_log.jsonl').open('a') as f:
            f.write(json.dumps(dict(step=step,reconstruction=float(loss.detach()),gradient_norm=gn))+'\n')
        if step in STEPS:
            # A single rolling checkpoint includes optimizer moments for recovery.
            atomic(dict(step=step,network={n:p.detach().cpu() for n,p in net.named_parameters()
                        if p.requires_grad},optimizer=opt.state_dict()),out/'checkpoint.pt')
            check(f'{step:05d}',step==1000)
    ck=out/'checkpoint.pt'
    write(out/'checkpoint_manifest.json',dict(path=str(ck),sha256=sha256(ck),step=1000,
        contents='trainable diffusion MLP and velocity projection, continuous optimizer state',
        base=base))
    print('completed 1000 reconstruction updates',flush=True)
if __name__=='__main__':main()
