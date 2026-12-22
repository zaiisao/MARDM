"""One explicit-velocity adaptation; no physical gradient or root enforcement."""
import argparse,gzip,json
from pathlib import Path
import torch
from models.MARDM import MARDM
from models.root_velocity_oracle import root_velocity
from utils.motion_process import recover_from_ric
from physmard_direct_profile import sha256,verify_dependencies
from research.upstream_aligned_continuation.run import Setup,schedule,load_semantic,atomic,write,CACHE,DATA
from research.complete_root_velocity_oracle.run import load_start
from research.complete_root_velocity_oracle.common import batch_train
from research.joint_velocity_conditioning.diagnostics import prepare_panel,teacher,generation
from research.explicit_velocity_supervision.objective import setup_trainable,load_chol,velocity_nll,decode_grouped

STEPS=(0,25,100,250,500,1000)
def dump(path,data):
    with gzip.open(path,'wt') as f:json.dump(data,f,separators=(',',':'),allow_nan=False)

def losses(s,b,chol):
    z,l,txt,g,st,lens,v=b
    native,pred,mask,valid,rec=MARDM.forward_loss(s.m,z,txt,l,geometry=g,
        contact_states=st,root_velocity=v,return_prediction=True,return_vlb=True)
    worlds=[recover_from_ric(decode_grouped(s.ae,p,l).float()*s.sd+s.mu,22)
            for p in pred.unbind(0)]
    vel=velocity_nll(worlds,v,lens,chol)
    return rec,vel,native,worlds

def gnorm(gs):
    return float(torch.stack([x.detach().norm() for x in gs if x is not None]).norm())

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--calibration',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=torch.device(a.device)
    if d.type!='cuda' or d.index is None or not torch.cuda.is_available():raise RuntimeError('CUDA required')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    verify_dependencies([DATA/'Mean.npy',DATA/'Std.npy',CACHE/'caption_embs.pt',
        Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')])
    s=Setup(d,0.);s.mode();base=load_start(s)
    mlp,vp=setup_trainable(s);params=mlp+[vp];chol=load_chol(a.calibration,d)
    opt=torch.optim.AdamW([dict(params=mlp,lr=2e-5),dict(params=[vp],lr=2e-4)],
                          betas=(.9,.99),weight_decay=0.)
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    semantic=load_semantic(d);panel=prepare_panel(s,val);batches=schedule(s.tr,2,16)
    write(out/'config.json',dict(base=base,device=str(d),updates=1000,eval_steps=STEPS,batch=16,
        offset=2000,seed_base=53000,lr_mlp=2e-5,lr_velocity=2e-4,betas=[.9,.99],clip=1.,
        weight_decay=0.,calibration_sha256=sha256(a.calibration),calibration=str(a.calibration),
        objective='derived reconstruction NLL + Gaussian velocity NLL, unit coefficient',
        reduction='sum valid destination frames per sequence, mean batch and replicas',
        physics=False,root_enforcement=False,optimizer='AdamW',panel='fixed 12 sources',
        trainable='diffusion MLP and velocity projection only'))
    # Verify grouped decoding preserves single-length behavior before optimization.
    b=batch_train(s,batches[2000],53001);z,l=b[:2]
    with torch.no_grad():
        x=decode_grouped(s.ae,z,l);y=s.ae.decode_for_valid_lengths(z,l)
        torch.testing.assert_close(x,y,rtol=2e-4,atol=2e-5)
    del b,z,l,x,y
    def check(label):
        dump(out/f'teacher_{label}.json.gz',teacher(s,panel))
        dump(out/f'generation_{label}.json.gz',generation(s,panel,semantic))
        s.mode();print('evaluation',label,flush=True)
    check('initial')
    for step in range(1,1001):
        seed=53000+step;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        b=batch_train(s,batches[2000+step-1],seed)
        opt.zero_grad(set_to_none=True)
        rec,vel,native,worlds=losses(s,b,chol)
        loss=rec+vel
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
        norms={}
        if step==1 or step in STEPS:
            for name,term in [('reconstruction',rec),('velocity',vel)]:
                gg=torch.autograd.grad(term,params,retain_graph=True,allow_unused=True)
                norms[name]=gnorm(gg);del gg
        loss.backward()
        gn=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        opt.step()
        with (out/'train_log.jsonl').open('a') as f:
            f.write(json.dumps(dict(step=step,reconstruction=float(rec.detach()),velocity=float(vel.detach()),
                native_mse=float(native.detach()),gradient_norm=gn,component_gradient_norms=norms))+'\n')
        del b,rec,vel,native,worlds,loss
        if step in STEPS:
            atomic(dict(step=step,network={n:p.detach().cpu() for n,p in s.m.DiffMLPs.net.named_parameters()
                if p.requires_grad},optimizer=opt.state_dict()),out/'checkpoint.pt')
            check(f'{step:05d}')
    write(out/'checkpoint_manifest.json',dict(path=str(out/'checkpoint.pt'),sha256=sha256(out/'checkpoint.pt'),
        step=1000,base=base,contents='trainable MLP, velocity projection, optimizer'))
    print('complete',flush=True)
if __name__=='__main__':main()
