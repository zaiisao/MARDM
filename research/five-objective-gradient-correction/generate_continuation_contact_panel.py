"""Generate the established prescribed-contact panel for continuation checkpoints."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/five-objective-gradient-correction'))
import run_continuation as cont
sys.path.insert(0,str(ROOT/'research/prescribed-contact-execution'))
import run_prescribed_contact as prescribed

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=('A','C','D'),required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--out-root',type=Path,default=Path('/disk2/janine/mardm_five_objective_continuation/generation'));args=ap.parse_args()
 device=torch.device(args.device)
 if device.type!='cuda' or not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 torch.cuda.set_device(device);torch.set_num_threads(2)
 ck,ae,post,model,ema,opt,sched,mean,std,mean_np,std_np,params,selected,inds,digest=cont.load_components(device)
 path=cont.OUT_ROOT/args.arm/'step_2100.pt'; saved=torch.load(path,map_location='cpu',weights_only=False)
 if int(saved['total_it'])!=2100 or saved.get('arm')!=args.arm: raise RuntimeError(f'checkpoint identity mismatch: {path}')
 missing,unexpected=model.load_state_dict(saved['mardm'],strict=False)
 if unexpected or any(not x.startswith('clip_model.') for x in missing): raise RuntimeError(f'raw weights mismatch {missing}/{unexpected}')
 model.eval().requires_grad_(False)
 plan_manifest=ROOT/'research/prescribed-contact-execution/plan_manifest.json'
 manifest={'arm':args.arm,'checkpoint':str(path),'checkpoint_sha256':sha(path),'global_update':2100,'initial_checkpoint_sha256':cont.CKPT_SHA,'raw_model_digest':cont.replay.digest_params(model),'plan_manifest_sha256':sha(plan_manifest),'seeds':list(prescribed.SEEDS),'plans':list(prescribed.PLANS),'cfg':1.0,'mar_iterations':18,'ddpm_steps':50,'temperature':1.0,'device':torch.cuda.get_device_name(device)}
 out=args.out_root/'step_2100'/f'arm_{args.arm}';out.mkdir(parents=True,exist_ok=True)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 for plan in prescribed.PLANS:
  for seed in prescribed.SEEDS:
   dst=out/plan/f'seed_{seed}.npz';dst.parent.mkdir(parents=True,exist_ok=True)
   if dst.exists(): continue
   arrays=prescribed.generate_one(model,ae,post,plan,seed,device,(mean_np,std_np))
   tmp=dst.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);tmp.replace(dst)
   print(json.dumps({'arm':args.arm,'plan':plan,'seed':seed,'completed':str(dst)}),flush=True)
 print(json.dumps({'arm':args.arm,'files':sum(1 for _ in out.rglob('*.npz')),'checkpoint_sha256':sha(path),'device':torch.cuda.get_device_name(device)}),flush=True)
if __name__=='__main__': main()
