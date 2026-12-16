"""Compare shared joint_posterior_terms with train_physmard's inline C/D path."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import physmard_manuscript
from models.foot_contact import load_posterior, recover_world_joints, feet_from_world_joints
from models.foot_contact.chain import chain_log_partition_forward, ffbs_sample
from models.foot_contact.geometry_distributions import full_covariance_kl
from models.joint_objective import joint_posterior_terms, joint_parameter_groups

DATA=Path('/disk4/jaehoon/HumanML3D')
P3='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt'
BASE='/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar'
P0='/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt'
AE='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'


def grad_group(loss, groups):
    result={}
    for name, params in groups.items():
        grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        result[name]=float(torch.sqrt(sum((g.detach().float().square().sum() for g in grads if g is not None), torch.zeros((),device=loss.device))))
    return result


def main():
    torch.set_num_threads(2)
    device=torch.device('cpu')
    clip_id=next(x.strip() for x in (DATA/'test.txt').read_text().splitlines() if x.strip())
    raw=np.load(DATA/'new_joint_vecs'/f'{clip_id}.npy').astype('float32')[:,:67]
    raw=raw[:min(len(raw),196)]; frames=(len(raw)//4)*4; raw=raw[:frames]
    mean_np=np.load(DATA/'Mean.npy').astype('float32'); std_np=np.load(DATA/'Std.npy').astype('float32')
    mean=torch.tensor(mean_np); std=torch.tensor(std_np)
    motion=torch.tensor((raw-mean_np)/std_np)[None]
    length=torch.tensor([frames]); token_length=length//4
    ae=AE_models['AE_Model'](input_width=67)
    aep=torch.load(AE,map_location='cpu',weights_only=False); ae.load_state_dict(aep['ae'],strict=True); ae.eval().requires_grad_(False)
    with torch.no_grad(): latent=ae.encode(motion)
    caption_path=DATA/'texts'/f'{clip_id}.txt'
    caption=next(line.split('#')[0].strip() for line in caption_path.read_text().splitlines() if line.split('#')[0].strip())
    import clip
    clip_model,_=clip.load('ViT-B/32',device='cpu',jit=False); clip_model.eval().requires_grad_(False)
    with torch.no_grad(): text=clip_model.encode_text(clip.tokenize([caption],truncate=True)).float()
    posterior,_,_=load_posterior(P3,'cpu')
    posterior.requires_grad_(True)
    joints=recover_world_joints(motion,length,mean,std)
    ankle,toe,sides=feet_from_world_joints(joints)
    flat_ankle=ankle.reshape(2,frames,3); flat_toe=toe.reshape(2,frames,3)
    flat_lengths=length[:,None].expand(-1,2).reshape(-1); flat_text=text.repeat_interleave(2,0)
    geo1=torch.Generator().manual_seed(717); path1=torch.Generator().manual_seed(919)
    geom,states,negz,kl_floor,detail=joint_posterior_terms(posterior,flat_ankle,flat_toe,length,text,
        geometry_generator=geo1,path_generator=path1)

    # Faithful inline duplicate from train_physmard.py, with matched dedicated RNG streams.
    geo2=torch.Generator().manual_seed(717); path2=torch.Generator().manual_seed(919)
    qmu,qchol=posterior.geometry_encoder(flat_ankle,flat_toe,flat_lengths,sides)
    eps=torch.randn(qmu.shape,device=qmu.device,dtype=qmu.dtype,generator=geo2)
    qgeom=qmu+torch.matmul(qchol,eps.unsqueeze(-1)).squeeze(-1)
    pmu,pchol=posterior.geometry_population(flat_text,sides)
    kl=full_covariance_kl(qmu,qchol,pmu,pchol)
    frame,obs=posterior.compatibility(flat_ankle,flat_toe,qgeom,flat_lengths)
    init,trans=posterior.contact_prior(flat_text,qgeom,sides,frames)
    with torch.no_grad(): path=ffbs_sample(init.detach(),frame.detach(),(trans+obs).detach(),flat_lengths,1,generator=path2)[0]
    negz_dup=-chain_log_partition_forward(init,frame,trans+obs,flat_lengths).mean()
    d_dup=torch.relu(kl-.1).mean()
    matched={'geometry_max_abs':float((qgeom.reshape(1,2,6).reshape(1,12)-geom).abs().max()),
        'path_equal':bool(torch.equal(path.reshape(1,2,frames),states)),
        'negative_log_measurement_abs_diff':float((negz_dup-negz).abs()),'kl_floor_abs_diff':float((d_dup-kl_floor).abs())}
    groups=joint_parameter_groups(posterior)
    # Compare C/D gradients by group across the two implementations.
    helper_grads={term:grad_group(value,groups) for term,value in (('-C',negz),('D',kl_floor))}
    duplicate_grads={term:grad_group(value,groups) for term,value in (('-C',negz_dup),('D',d_dup))}
    graddiff={term:{g:abs(helper_grads[term][g]-duplicate_grads[term][g]) for g in groups} for term in groups and ('-C','D')}

    # One real P0/A-E CPU loss smoke for A/B and all requested gradient groups.
    MARDM.load_and_freeze_clip=lambda self,version: nn.Identity()
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
        contact_conditioning=True,contact_attention_mode='aligned_local').cpu()
    model.encode_text=lambda captions: text.repeat(len(captions),1)
    base=torch.load(BASE,map_location='cpu',weights_only=False)['ema_mardm']
    current=model.state_dict(); sub={k:v for k,v in base.items() if k in current and current[k].shape==v.shape}
    model.load_state_dict(sub,strict=False)
    p0=torch.load(P0,map_location='cpu',weights_only=False)
    model.load_state_dict(p0['ema_contact'],strict=False)
    names=set(p0['metadata']['trainable_names'])
    for n,p in model.named_parameters(): p.requires_grad_(n in names)
    for p in posterior.parameters(): p.requires_grad_(True)
    model.train()
    # Recompute A+B once. Geometry and sampled path are the same values as C/D.
    losses=model.forward_loss(latent,[caption],token_length,decoder=ae.decode,mean=mean,std=std,
        geometry=geom,contact_states=states,contact_calibration=posterior.scales(),return_terms=True)
    _,metrics,A,B=losses
    groups_all={'generator':[p for n,p in model.named_parameters() if n in names],**groups}
    terms={'A':A,'B':B,'-C':negz,'D':kl_floor}
    norms={term:grad_group(value,groups_all) for term,value in terms.items()}
    result={'clip_id':clip_id,'frames':frames,'device':'cpu','matched_randomness':matched,
        'shared_helper_values':{'negative_log_measurement':float(negz.detach()),'kl_floor_D':float(kl_floor.detach())},
        'train_physmard_duplicate_values':{'negative_log_measurement':float(negz_dup.detach()),'kl_floor_D':float(d_dup.detach())},
        'C_D_gradient_norms_helper':helper_grads,'C_D_gradient_norms_duplicate':duplicate_grads,
        'C_D_gradient_norm_absolute_differences':graddiff,
        'real_checkpoint_A_B_values':{'A_native':float(A.detach()),'B_physics':float(B.detach())},
        'gradient_norms_by_term_and_parameter_group':norms,
        'checkpoint_paths':{'P3':P3,'base':BASE,'P0':P0,'AE':AE},
        'optimizer_step_performed':False}
    Path('audit/results').mkdir(parents=True,exist_ok=True)
    Path('audit/results/joint_objective_path.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
