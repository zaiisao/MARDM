"""Reevaluate saved continuation checkpoints with each panel's saved forward seed."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'research/five-objective-gradient-correction'))
import run_continuation as rc

OUT=Path('/disk2/janine/mardm_five_objective_continuation/deterministic_validation')
UPDATES=(2001,2005,2010,2025,2050,2100)

def save_result(path,result):
    data=dict(result); rows=data.pop('edge_rows'); data.pop('objective_masks',None); pred=data.pop('prediction_x4',None)
    if pred is not None: data['prediction_support_velocity_sha256']=rc.tensor_sha(pred)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(rc.finite(data),indent=2,allow_nan=False)+'\n')
    if rows:
        with path.with_name(path.stem+'_edges.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows

def max_metric_diff(a,b):
    vals=[]
    for key in ('reconstruction','c2','total'):
        vals.append(abs(float(a[key])-float(b[key])))
    for group in ('objective_values','physical','motion_metrics'):
        aa,bb=a[group],b[group]
        for key,v in aa.items():
            if isinstance(v,(int,float)) and isinstance(bb.get(key),(int,float)):
                vals.append(abs(float(v)-float(bb[key])))
    return max(vals,default=0.)

def baseline(args,device,payload,components):
    _,ae,post,model,_,_,_,mean,std,*_=components
    model.train();model.clip_model.eval()
    p=payload['panels']['fixed']; batch=(p['captions'],p['motion'].to(device),p['lengths'].to(device),p['batch_sha256'])
    ctx=(p['latent'].to(device),p['text'].to(device),p['geometry'].to(device),p['states'].to(device),p['times'].to(device),p['lengths'].to(device))
    seed=int(p['forward_seed']); ids=np.asarray(p['source_indices'],dtype=np.int64)
    # Show the old failure mode: no explicit panel seed means an unrelated
    # intervening RNG draw changes train-mode dropout/noise and predictions.
    unseeded0=rc.eval_panel(model,ae,post,batch,ctx,mean,std,ids)
    torch.rand(4096,device=device); torch.rand(4096)
    unseeded1=rc.eval_panel(model,ae,post,batch,ctx,mean,std,ids)
    unseeded_equal=torch.equal(unseeded0['prediction_x4'],unseeded1['prediction_x4'])
    torch.rand(8192,device=device); torch.rand(8192)
    rng_before=rc.rng_hash(device)
    result0=rc.eval_panel(model,ae,post,batch,ctx,mean,std,ids,forward_seed=seed)
    rng_after=rc.rng_hash(device)
    torch.rand(2048,device=device); torch.rand(2048)
    result1=rc.eval_panel(model,ae,post,batch,ctx,mean,std,ids,forward_seed=seed)
    seeded_equal=torch.equal(result0['prediction_x4'],result1['prediction_x4'])
    metric_diff=max_metric_diff(result0,result1)
    saved_edge_path=Path('/disk2/janine/mardm_five_objective_continuation/common_baseline_fixed_edges.csv')
    saved={tuple([int(x['source_id']),int(x['replica']),int(x['foot_index']),int(x['state']),int(x['edge'])]):x for x in csv.DictReader(saved_edge_path.open())}
    max_edge_speed_diff=0.; compared=0
    for x in result0['edge_rows']:
        k=(x['source_id'],x['replica'],x['foot_index'],x['state'],x['edge'])
        if k in saved:
            max_edge_speed_diff=max(max_edge_speed_diff,abs(x['predicted_speed_m_s']-float(saved[k]['predicted_speed_m_s']))); compared+=1
    outdir=OUT/'BASE'; outdir.mkdir(parents=True,exist_ok=True)
    rows=save_result(outdir/'fixed_2000.json',result0)
    categories={(x['source_id'],x['replica'],x['foot_index'],x['state'],x['edge']):{'category':x['dynamic_category'],'speed':x['predicted_speed_m_s']} for x in rows}
    meta={'fixed_forward_seed':seed,'old_unseeded_repeat_predictions_bitwise_equal':unseeded_equal,
      'seeded_repeat_predictions_bitwise_equal':seeded_equal,'seeded_repeat_max_metric_abs_difference':metric_diff,
      'caller_rng_restored':rng_before==rng_after,'common_baseline_rows_compared':compared,
      'max_speed_difference_vs_existing_common_baseline_m_s':max_edge_speed_diff,
      'checkpoint_sha256':rc.CKPT_SHA,'model_mode':'train; clip model eval (existing denoising semantics)',
      'saved_new_baseline_path':str(outdir/'fixed_2000_edges.csv')}
    (outdir/'reproducibility.json').write_text(json.dumps(meta,indent=2)+'\n')
    return categories,meta

def panel_result(model,ae,post,mean,std,payload,name,categories=None):
    p=payload['panels'][name]; device=mean.device
    batch=(p['captions'],p['motion'].to(device),p['lengths'].to(device),p['batch_sha256'])
    ctx=(p['latent'].to(device),p['text'].to(device),p['geometry'].to(device),p['states'].to(device),p['times'].to(device),p['lengths'].to(device))
    return rc.eval_panel(model,ae,post,batch,ctx,mean,std,np.asarray(p['source_indices'],dtype=np.int64),categories,int(p['forward_seed']))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['BASE','A','C','D'],required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--panel-file',type=Path,default=Path('/disk2/janine/mardm_five_objective_continuation/panels.pt'));args=ap.parse_args()
    device=torch.device(args.device);torch.cuda.set_device(device);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    payload=torch.load(args.panel_file,map_location='cpu',weights_only=False)
    components=rc.load_components(device);_,ae,post,model,_,_,_,mean,std,*_=components
    panel_seeds={k:int(v['forward_seed']) for k,v in payload['panels'].items()}
    if args.arm=='BASE':
        categories,meta=baseline(args,device,payload,components)
        p=payload['panels']['unseen']; u=panel_result(model,ae,post,mean,std,payload,'unseen')
        save_result(OUT/'BASE'/'unseen_2000.json',u)
        meta['unseen_forward_seed']=panel_seeds['unseen'];meta['unseen_rows']=len(u['edge_rows'])
        (OUT/'BASE'/'reproducibility.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(json.dumps(meta,indent=2),flush=True);return
    expected=json.loads((ROOT/'research/five-objective-gradient-correction/results/continuation/continuation_checkpoint_manifest.json').read_text())['arms'][args.arm]
    outdir=OUT/args.arm;outdir.mkdir(parents=True,exist_ok=True)
    records=[]
    for update in UPDATES:
        path=Path(expected['final_checkpoint_path']).parent/f'step_{update}.pt'
        if not path.exists(): raise FileNotFoundError(path)
        if update==2100 and rc.sha(path)!=expected['final_checkpoint_sha256']:
            raise RuntimeError(f'checkpoint hash mismatch: {path}')
        saved=torch.load(path,map_location='cpu',weights_only=False)
        missing,unexpected=model.load_state_dict(saved['mardm'],strict=False)
        if unexpected or any(not x.startswith('clip_model.') for x in missing): raise RuntimeError(f'raw checkpoint load mismatch {missing}/{unexpected}')
        model.train();model.clip_model.eval()
        basecsv=OUT/'BASE'/'fixed_2000_edges.csv'
        base_rows=list(csv.DictReader(basecsv.open()))
        categories={(int(x['source_id']),int(x['replica']),int(x['foot_index']),int(x['state']),int(x['edge'])):{'category':x['dynamic_category'],'speed':float(x['predicted_speed_m_s'])} for x in base_rows}
        r=panel_result(model,ae,post,mean,std,payload,'fixed',categories)
        save_result(outdir/f'fixed_{update}.json',r)
        records.append({'arm':args.arm,'global_update':update,'checkpoint':str(path),'checkpoint_sha256':rc.sha(path),'fixed_forward_seed':panel_seeds['fixed'],'edges':len(r['edge_rows'])})
        if update==2100:
            u=panel_result(model,ae,post,mean,std,payload,'unseen')
            save_result(outdir/'unseen_2100.json',u)
            records.append({'arm':args.arm,'global_update':update,'checkpoint':str(path),'checkpoint_sha256':rc.sha(path),'unseen_forward_seed':panel_seeds['unseen'],'edges':len(u['edge_rows'])})
    (outdir/'manifest.json').write_text(json.dumps({'arm':args.arm,'initial_sha256':rc.CKPT_SHA,'checkpoints':records,'panel_seeds':panel_seeds,'raw_weights':True},indent=2)+'\n')
    print(json.dumps(records,indent=2),flush=True)
if __name__=='__main__': main()
