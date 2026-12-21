"""Smaller finite differences to distinguish curvature from a missing descent direction."""
import json,torch
from .common import Context,OUT
from .latent_directions import run
ctx=Context('cuda:0');ctx.m.requires_grad_(False)
dest=OUT/'latent_local_results';dest.mkdir(exist_ok=True)
for i in range(48):
    p=dest/f'{i:03d}.json'
    if p.exists():continue
    r=run(ctx,i,(.0001,.001))
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False)+'\n');tmp.replace(p)
    print(i,flush=True)
