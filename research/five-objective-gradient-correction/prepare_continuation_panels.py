"""Freeze the two common denoising validation panels once for all arms."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"research/five-objective-gradient-correction"))
import run_continuation as rc
import run as training

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:3');ap.add_argument('--out',type=Path,default=Path('/disk2/janine/mardm_five_objective_continuation/panels.pt'));a=ap.parse_args()
    device=torch.device(a.device);torch.cuda.set_device(device);torch.set_num_threads(2)
    data=Path(__file__).resolve().parent/'results/continuation/panel_manifest.json'
    manifest=json.loads(data.read_text())
    _,ae,post,model,_,_,_,mean,std,mean_np,std_np,*_=rc.load_components(device)
    val=training.dataset('val',mean_np,std_np)
    if len(val)!=manifest['validation_dataset_length']:
        raise RuntimeError(f"canonical validation dataset length differs: {len(val)} vs {manifest['validation_dataset_length']}")
    panels={}
    for name,ids,bseed,cseed,fseed in (
        ('fixed',manifest['fixed_replicate3_source_indices'],731907,732907,736907),
        ('unseen',manifest['unseen_source_indices'],821131,821132,821133)):
        batch,ctx=rc.build_panel(val,'val',np.asarray(ids,dtype=np.int64),bseed,cseed,fseed,model,ae,post,device,mean,std)
        if name=='fixed' and batch[3]!=manifest['fixed_expected_batch_sha256']:
            raise RuntimeError(f"fixed validation batch hash mismatch: {batch[3]}")
        panels[name]={'captions':batch[0],'motion':batch[1].detach().cpu(),'lengths':batch[2].detach().cpu(),
            'batch_sha256':batch[3],'source_indices':list(map(int,ids)),
            'latent':ctx[0].detach().cpu(),'text':ctx[1].detach().cpu(),'geometry':ctx[2].detach().cpu(),
            'states':ctx[3].detach().cpu(),'times':ctx[4].detach().cpu(),
            'contact_seed':cseed,'forward_seed':fseed}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'checkpoint_sha256':rc.CKPT_SHA,'manifest':manifest,'panels':panels},a.out)
    print(json.dumps({k:{'batch_sha256':v['batch_sha256'],'source_indices':v['source_indices'][:5],
        'states_sha256':rc.tensor_sha(v['states']),'geometry_sha256':rc.tensor_sha(v['geometry']),
        'timesteps_sha256':rc.tensor_sha(v['times'])} for k,v in panels.items()},indent=2),flush=True)
if __name__=='__main__':main()
