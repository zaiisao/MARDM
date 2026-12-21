"""Eight-batch fixed gradient-scale calibration. No optimizer updates."""
import json,torch,numpy as np
from research.physical_likelihood_continuation.common import *
from research.full_dataset_contact_diffusion_recovery.train import schedule

def main():
    torch.set_num_threads(2);seed();verify()
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen('cuda:0')
    ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
    m=generator('cuda:0').eval();m.encode_text=lambda x:x
    m.load_state_dict(ck['raw'],strict=False)
    batches=schedule(tr,ck['epoch'],16)
    offsets=np.linspace(0,len(batches)-1,8,dtype=int)
    adapter=Adapter(tr,emb,teacher,ae,mu,sd,'cuda:0');rows=[]
    for j,off in enumerate(offsets):
        seed(91000+j)
        b=adapter.batch(batches[off],seed_value=91000+j,crop=True)
        m.zero_grad(set_to_none=True);loss=native(m,b);loss.backward()
        gn=norm(grads(m));nv=float(loss.detach())
        m.zero_grad(set_to_none=True)
        pred,pl,met,t=physical(m,b,ae,mu,sd,teacher)
        pl.backward();gp=norm(grads(m))
        row=dict(offset=int(off),native=nv,physical=float(pl.detach()),native_norm=gn,physical_norm=gp,ratio=gn/gp)
        rows.append(row);print(row,flush=True)
        del pred,pl,met,loss,b
    coef=float(np.median([r['ratio'] for r in rows]))
    if not np.isfinite(coef) or coef<=0:raise RuntimeError('Invalid coefficient')
    (OUT/'CALIBRATION.json').write_text(json.dumps(dict(coefficient=coef,rows=rows,
        method='median native/physical full-generator gradient L2 ratio, eight evenly spaced batches in the shuffled length-bucketed training schedule; eval mode, no updates'),indent=2)+'\n')
if __name__=='__main__':main()
