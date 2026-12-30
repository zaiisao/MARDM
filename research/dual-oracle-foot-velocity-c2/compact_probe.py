"""Small held-out +10 MAR/MLP velocity and contact-state intervention probe."""
import csv, gzip, json, sys
from pathlib import Path
import numpy as np
import torch
from dual_probe import ROOT, DUAL, DIRECT, C, training, replay, load_model, predict
from models.AE import AE_models
from models.foot_contact import ContactModel

def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required; refusing CPU probe')
    device=torch.device('cuda:0'); torch.cuda.set_device(device); torch.set_num_threads(2)
    mean_np=np.load(training.NORMALIZER/'Mean.npy').astype('float32'); std_np=np.load(training.NORMALIZER/'Std.npy').astype('float32')
    mean=torch.tensor(mean_np,device=device); std=torch.tensor(std_np,device=device)
    ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(torch.load(training.AE,map_location='cpu',weights_only=False)['ae'],strict=True)
    ae.to(device).eval().requires_grad_(False)
    post=ContactModel(); post.load_state_dict(torch.load(training.POST,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    post.to(device).eval().requires_grad_(False)
    val=training.dataset('val',mean_np,std_np); ix=np.random.default_rng(7319).choice(len(val),64,replace=False)[:16]
    batch=training.batch_at(val,ix,301002,device); seed=310002
    base_model,base_ck=load_model(ae,post,Path('/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt'),True,device)
    base=predict(base_model,ae,post,batch,mean,std,seed,('A','A',1.))['world']
    del base_model,base_ck; torch.cuda.empty_cache()
    variants=[
      ('zero','A','A',0,0,True),('mar_velocity_only','B','A',0,0,True),
      ('mlp_velocity_only','A','B',0,0,True),('both_correct','B','B',0,0,True),
      ('both_shuffled','C','C',0,0,True),('mar_shuffled_mlp_correct','C','B',0,0,True),
      ('mar_correct_mlp_shuffled','B','C',0,0,True),('mar_state_plus4','B','B',4,0,True),
      ('mar_state_minus4','B','B',-4,0,True),('mlp_state_plus4','B','B',0,4,True),
      ('both_state_plus4','B','B',4,4,True),('mar_condition_disabled','B','B',0,0,False)]
    rows=[]; summaries=[]
    for arm in 'ABC':
        model,ck=load_model(ae,post,DUAL/arm/'step_2010.pt',True,device)
        zero=predict(model,ae,post,batch,mean,std,seed,('A','A',1.),base,'zero')
        correct_context=None
        for label,ma,ml,mshift,lshift,usemar in variants:
            result=predict(model,ae,post,batch,mean,std,seed,(ma,ml,1.),base,label,mshift,lshift,usemar)
            ctx0,ctx=result['context'],zero['context']
            context_rel=float((ctx0-ctx).norm()/ctx.norm().clamp_min(1e-12)) if ctx0 is not None and ctx is not None else None
            if label=='both_correct':correct_context=ctx0.detach()
            state_context_rel=(float((ctx0-correct_context).norm()/correct_context.norm().clamp_min(1e-12))
                if label in ('mar_state_plus4','mar_state_minus4','mlp_state_plus4','both_state_plus4') and ctx0 is not None and correct_context is not None else None)
            r=result['world'].shape[0]//len(batch[0]); rep_len=batch[2].repeat(r)
            rep_states=result['states'].repeat(r,1,1); rep_geom=result['geometry'].repeat(r,1)
            blocks=replay.c2_reference_metrics(result['world'],result['reference_world'].repeat(r,1,1,1),
                rep_states,rep_len,rep_geom,base,len(batch[0]))
            for row in blocks:
                row.update(arm=arm,step=2010,variant=label,source_id=int(ix[row['source_batch_item']]),
                    mar_velocity=ma,mlp_velocity=ml,mar_state_shift=mshift,mlp_state_shift=lshift,
                    mar_conditioning=usemar,context_relative_l2_change=context_rel,
                    context_relative_change_vs_both_correct=state_context_rel,
                    c2_nll=float(result['terms']['C2']),air_nll=float(result['terms']['air_height']))
                rows.append(row)
            subset=[x for x in blocks if x['family'] in ('AIR','SLIDE')]
            if subset:
                bysource={}
                for x in subset:bysource.setdefault(x['source_batch_item'],[]).append(x['absolute_speed_error_m_s'])
                vals=np.array([np.mean(v)*100 for v in bysource.values()]); rng=np.random.default_rng(9917)
                boots=np.array([np.mean(rng.choice(vals,len(vals),replace=True)) for _ in range(2000)])
                summaries.append(dict(arm=arm,variant=label,sources=len(vals),blocks=len(subset),
                    mean_abs_error_cm_s=float(vals.mean()),ci95_cm_s=np.quantile(boots,[.025,.975]).tolist(),
                    context_relative_l2_change=context_rel,context_relative_change_vs_both_correct=state_context_rel))
        del model,ck; torch.cuda.empty_cache()
    out=ROOT/'research/dual-oracle-foot-velocity-c2/results'; out.mkdir(parents=True,exist_ok=True)
    with gzip.open(out/'compact_validation_blocks.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    direct_path=DIRECT/'oracle_probe_blocks.csv.gz'; direct=[]
    with gzip.open(direct_path,'rt') as f:
        for x in csv.DictReader(f):
            if x['split']=='validation' and int(x['source_id']) in set(map(int,ix)) and x['input_variant'] in ('zero','correct','shuffled'):
                direct.append(x)
    direct_summary=[]
    for arm in 'ABC':
      for variant in ('zero','correct','shuffled'):
        vals={}
        for x in direct:
            if x['trained_arm']==arm and x['input_variant']==variant and x['family'] in ('AIR','SLIDE'):
                vals.setdefault(int(x['source_id']),[]).append(float(x['absolute_speed_error_m_s'])*100)
        m=np.array([np.mean(v) for v in vals.values()])
        if len(m):direct_summary.append(dict(arm=arm,variant=variant,sources=len(m),mean_abs_error_cm_s=float(m.mean())))
    payload={'device':torch.cuda.get_device_name(device),'validation_source_ids':list(map(int,ix)),
        'batch_seed':301002,'forward_seed':seed,'metrics':'C2 reference AIR/SLIDE blocks; source-cluster bootstrap',
        'dual_summary':summaries,'direct_only_reused_summary':direct_summary,
        'direct_only_source':'/disk2/janine/mardm_oracle_foot_velocity_c2/oracle_probe_blocks.csv.gz'}
    (out/'compact_validation_summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({'device':payload['device'],'rows':len(rows),'variants':len(summaries),'direct_reused':len(direct_summary)},indent=2))
if __name__=='__main__':main()
