"""Per-source matched held-out reconstruction advantage by noise and masking."""
import argparse,json,re
import torch
from research.full_dataset_contact_diffusion_recovery.common import *
from utils.train_utils import lengths_to_mask
from research.full_dataset_contact_diffusion_recovery.evaluate import caption_for,PAT

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,default=10000);p.add_argument('--device',default='cuda:0')
    a=p.parse_args();torch.set_num_threads(2);seed();d=a.device
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    adapter=Adapter(va,emb,teacher,ae,mu,sd,d)
    m=generator(d).eval()
    ck=torch.load(STORE/f'step_{a.step:05d}.pt',map_location='cpu',weights_only=False)
    inc=m.load_state_dict(ck['model'],strict=False)
    if inc.unexpected_keys or any(not k.startswith('clip_model.') for k in inc.missing_keys):raise RuntimeError(str(inc))
    items=json.loads((OUT/'TRAINING_CONFIG.json').read_text())['validation_panel']
    rows=[]
    for start in range(0,len(items),8):
        z,l,txt,g,st,*_=adapter.batch(items[start:start+8])
        z=z.transpose(1,2);B,T,D=z.shape;valid=lengths_to_mask(l,T)
        for ratio in (.5,1.):
            torch.manual_seed(1212+start)
            priority=torch.rand(B,T,device=d).masked_fill(~valid,2.)
            mask=(priority.argsort(1).argsort(1)<torch.ceil(l*ratio)[:,None])&valid
            inp=torch.where(mask[...,None],m.mask_latent.expand(B,T,-1),z)
            shifted=st.clone();shuffled=st.clone()
            for j,nt in enumerate(l.tolist()):
                frames=4*nt
                shifted[j,:,:frames]=st[j,:,:frames].roll(12,-1)
                shuffled[j,:,:frames]=st[j,:,torch.randperm(frames,device=d)]
            ctx={}
            for name,s in [('correct',st),('shifted',shifted),('shuffled',shuffled),('absent',st)]:
                c=m.contact_tokens(g,s,~valid)
                if name=='absent':c=(c[0],None,None)
                ctx[name]=m.forward(inp,txt,~valid,contact=c)
            target=z[mask];owner=mask.nonzero()[:,0]
            for t in (0,12,25,49):
                ts=torch.full((len(target),),t,device=d,dtype=torch.long)
                xt=m.DiffMLPs.train_diffusion.q_sample(target,ts,noise=torch.randn_like(target))
                errors={}
                for name,c in ctx.items():
                    pred=m.DiffMLPs.net(xt,ts,c=c[mask])
                    err=(pred-target).square().mean(-1)
                    errors[name]=[float(err[owner==j].mean()) for j in range(B)]
                for j,item in enumerate(items[start:start+B]):
                    cap=caption_for(va,item)
                    category=next((name for name,pat in zip(('walk','run','jump','stand','turn','slide'),PAT) if re.search(pat,cap,re.I)),'other')
                    rows.append(dict(source=va['motions'][item[0]]['src'],index=start+j,ratio=ratio,t=t,category=category,
                                     **{k:v[j] for k,v in errors.items()}))
    (OUT/f'teacher_{a.step:05d}.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
