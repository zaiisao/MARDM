"""Compact matched fixed-draw oracle-use probe at update 2010."""
import csv, gzip, json, sys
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
OUT=Path('/disk2/janine/mardm_oracle_foot_velocity_c2')
C=0.0003890523122530724

def load_model(ae,post,checkpoint,device):
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',
        temporal_stride=ae.temporal_stride,contact_model=post,velocity_conditioning=True).to(device)
    missing,unexpected=model.load_state_dict(checkpoint['mardm'],strict=False)
    if unexpected or any(not (k.startswith('clip_model.') or k=='DiffMLPs.net.velocity_embed.weight') for k in missing):
        raise RuntimeError(f'checkpoint restore mismatch: {missing}/{unexpected}')
    model.train();model.clip_model.eval()
    return model

def prediction_world(model,ae,post,batch,mean,std,seed,mode,scale=1.):
    with torch.no_grad():
        recon,terms,times,trace,pred,states,geom=training.objective(model,ae,post,batch,mean,std,C,seed,
            include_air_height=True,include_c2=True,return_details=True,
            oracle_arm=mode,velocity_scale=scale)
        r,b,l,d=pred.shape
        decoded=ae.decode(pred.reshape(r*b,l,d).transpose(1,2)).float()
        lengths=batch[2].repeat(r)
        world=replay.build_world_motion(decoded,lengths,mean,std)
        return world, {k:float(v.detach()) for k,v in terms.items()},trace,states,geom

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU diagnostics')
    device=torch.device('cuda:0');torch.cuda.set_device(device);torch.set_num_threads(2)
    mean_np=np.load(training.NORMALIZER/'Mean.npy').astype('float32');std_np=np.load(training.NORMALIZER/'Std.npy').astype('float32')
    mean=torch.tensor(mean_np,device=device);std=torch.tensor(std_np,device=device)
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(training.AE,map_location='cpu',weights_only=False)['ae'],strict=True)
    ae.to(device).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(training.POST,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    post.to(device).eval().requires_grad_(False)
    train=training.dataset('train',mean_np,std_np);val=training.dataset('val',mean_np,std_np)
    order=np.random.default_rng(3407+5).permutation(len(train))
    val_indices=np.random.default_rng(7319).choice(len(val),64,replace=False)
    indices={'train':order[5440:5504], 'validation':val_indices}
    batches={
      'train':training.batch_at(train,indices['train'],301001,device),
      'validation':training.batch_at(val,indices['validation'],301002,device)}
    base_ck=torch.load(str(CKPT),map_location='cpu',weights_only=False,mmap=True)
    rows=[];parity=[]
    for split,batch in batches.items():
        # Baseline predictions establish fixed under/over-prediction categories.
        base_model=load_model(ae,post,base_ck,device)
        base_world,_,_,_,_=prediction_world(base_model,ae,post,batch,mean,std,310001 if split=='train' else 310002,'A')
        del base_model;torch.cuda.empty_cache()
        motion=batch[1];lens=batch[2];b=motion.shape[0]
        ref_world=training.recover_from_ric(motion*std+mean,22)
        seed_value=310001 if split=='train' else 310002
        variants=[('zero','A',1.),('correct','B',1.),('shuffled','C',1.),('correct_0.5x','B',.5),('correct_1.5x','B',1.5)]
        for arm in 'ABC':
            ck=torch.load(str(OUT/arm/'step_2010.pt'),map_location='cpu',weights_only=False,mmap=True)
            model=load_model(ae,post,ck,device);del ck
            for label,mode,scale in variants:
                world,terms,trace,states,geom=prediction_world(model,ae,post,batch,mean,std,seed_value,mode,scale)
                r=world.shape[0]//b;rep_len=lens.repeat(r)
                states_hash=trace['states_sha256'];geometry_hash=trace['geometry_sha256']
                rep_states=states.repeat(r,1,1);rep_geom=geom.repeat(r,1)
                metrics=replay.c2_reference_metrics(world,ref_world.repeat(r,1,1,1),rep_states,rep_len,rep_geom,
                    base_world,b)
                for row in metrics:
                    row.update(split=split,trained_arm=arm,input_variant=label,input_mode=mode,input_scale=scale,
                        source_id=int(indices[split][row['source_batch_item']]),
                        c2_nll=terms.get('C2'),air_nll=terms.get('air_height'),
                        states_sha256=states_hash,geometry_sha256=geometry_hash)
                    rows.append(row)
                parity.append(dict(split=split,trained_arm=arm,input_variant=label,
                    states_sha256=states_hash,geometry_sha256=geometry_hash,
                    velocity_condition_sha256=trace.get('velocity_condition_sha256'),c2_nll=terms.get('C2')))
            del model;torch.cuda.empty_cache()
    path=ROOT/'research/oracle-foot-velocity-c2/results/oracle_probe_blocks.csv.gz'
    fields=list(rows[0].keys())
    with gzip.open(path,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summaries=[]
    for split in ('train','validation'):
      for arm in 'ABC':
       for label,_,_ in variants:
        subset=[x for x in rows if x['split']==split and x['trained_arm']==arm and x['input_variant']==label and x['family'] in ('AIR','SLIDE')]
        if subset:
            summaries.append(dict(split=split,trained_arm=arm,input_variant=label,blocks=len(subset),
                AIR_blocks=sum(x['family']=='AIR' for x in subset),SLIDE_blocks=sum(x['family']=='SLIDE' for x in subset),
                mean_speed_abs_error_cm_s=100*np.mean([x['absolute_speed_error_m_s'] for x in subset]),
                mean_toward_fraction=float(np.mean([x['moves_toward_reference'] for x in subset])),
                mean_pred_speed_cm_s=100*np.mean([x['pred_speed_m_s'] for x in subset]),
                mean_reference_speed_cm_s=100*np.mean([x['reference_speed_m_s'] for x in subset])))
    out={'checkpoint_sha256':training.sha256_file(CKPT),'step':2010,'device':torch.cuda.get_device_name(device),
        'draws':parity,'summary':summaries,'block_file':str(path)}
    (ROOT/'research/oracle-foot-velocity-c2/results/oracle_probe_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'device':out['device'],'block_count':len(rows),'summary':summaries},indent=2))

if __name__=='__main__':main()
