"""Evaluate the initial and reconstruction-adapted models after a failed gate."""
import argparse,json
from pathlib import Path
import torch
from research.upstream_aligned_continuation.run import Setup,load_semantic,CACHE,write
from research.complete_root_velocity_oracle.run import load_start
from research.complete_root_velocity_oracle.evaluation import evaluate
from physmard_direct_profile import sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    out=a.run/'evaluation';out.mkdir(exist_ok=True);assert not (out/'initial.json.gz').exists()
    d=torch.device(a.device);s=Setup(d,0.);s.mode();load_start(s)
    s.m.DiffMLPs.net.enable_root_velocity()
    vp=s.m.DiffMLPs.net.velocity_embed.weight
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    semantic=load_semantic(d)
    evaluate(s,val,semantic,out/'initial.json.gz',out/'initial_vis')
    ckpath=a.run/'velocity_01000.pt'
    ck=torch.load(ckpath,map_location=d,weights_only=False)
    with torch.no_grad():vp.copy_(ck['velocity_weight'])
    evaluate(s,val,semantic,out/'adapted.json.gz',out/'adapted_vis')
    write(out/'manifest.json',dict(device=str(d),velocity_checkpoint=str(ckpath),
        sha256=sha256(ckpath),physics_training=False,
        reason='Conditioning gate failed at 1000 reconstruction-only updates'))
if __name__=='__main__':main()
