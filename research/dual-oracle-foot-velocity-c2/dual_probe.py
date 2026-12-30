"""Matched decoded-motion and MAR/MLP pathway interventions at +0/+1/+5/+10."""
import csv,gzip,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'research/human-rewrite-gradient-conflict'))
sys.path.insert(0,str(ROOT/'research/frozen-velocity-counterbalance'))
import run as training
import run_replay as replay
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
CKPT=Path('/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt')
DUAL=Path('/disk2/janine/mardm_dual_oracle_foot_velocity_c2')
DIRECT=Path('/disk2/janine/mardm_oracle_foot_velocity_c2')
C=0.0003890523122530724
VARIANTS=[('V0_neither','A','A',1.),('V1_mar_only','B','A',1.),('V2_mlp_only','A','B',1.),
 ('V3_both_correct','B','B',1.),('V4_both_shuffled','C','C',1.),('V5_both_half','B','B',.5),
 ('V6_both_1p5x','B','B',1.5),('V7_mar_shuffled','C','B',1.),('V8_mlp_shuffled','B','C',1.)]

def load_model(ae,post,path,dual,device):
    ck=torch.load(str(path),map_location='cpu',weights_only=False,mmap=True)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',
        temporal_stride=ae.temporal_stride,contact_model=post,velocity_conditioning=True,
        contact_conditioning=dual).to(device)
    missing,unexpected=model.load_state_dict(ck['mardm'],strict=False)
    allowed=lambda k:(k.startswith('clip_model.') or (dual and (k.startswith('contact_adapter.') or
                 k=='DiffMLPs.net.velocity_embed.weight')))
    if unexpected or any(not allowed(k) for k in missing):raise RuntimeError(f'load mismatch {missing}/{unexpected} {path}')
    model.train();model.clip_model.eval()
    return model,ck

def predict(model,ae,post,batch,mean,std,seed,arms=('A','A',1.),baseline=None,variant='V0',
            mar_shift=0,mlp_shift=0,use_mar=True):
    contexts=[]
    hook=None
    if model.contact_adapter is not None:
        hook=model.contact_adapter.register_forward_hook(lambda _m,_i,o:contexts.append(o.detach()))
    ma,ml,scale=arms
    with torch.no_grad():
        recon,terms,times,trace,pred,states,geom=training.objective(model,ae,post,batch,mean,std,C,seed,
            include_air_height=True,include_c2=True,return_details=True,
            mar_velocity_arm=ma,mlp_velocity_arm=ml,mar_velocity_scale=scale,mlp_velocity_scale=scale,
            mar_state_shift=mar_shift,mlp_state_shift=mlp_shift,use_mar_conditioning=use_mar)
        r,b,l,d=pred.shape;decoded=ae.decode(pred.reshape(r*b,l,d).transpose(1,2)).float()
        lengths=batch[2].repeat(r);world=replay.build_world_motion(decoded,lengths,mean,std)
        contextual=contexts[-1] if contexts else None
        if hook is not None:hook.remove()
        reference=replay.build_world_motion(batch[1],batch[2],mean,std)
        # C2 block records use original sampled states/geometry and update-2000 speed categories.
        rep_states=states.repeat(r,1,1);rep_geom=geom.repeat(r,1)
        metric_rows=[]
        if baseline is not None:
            metric_rows=replay.c2_reference_metrics(world,reference.repeat(r,1,1,1),rep_states,lengths,
                rep_geom,baseline,b)
        return {'recon':float(recon),'terms':{k:float(v) for k,v in terms.items()},'times':times,
            'trace':trace,'pred':pred.detach(),'states':states,'geometry':geom,'world':world,
            'reference_world':reference,'context':contextual,'metric_rows':metric_rows}

