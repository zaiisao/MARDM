"""One-source native xstart capacity with decoded physical supervision."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *


def main():
    torch.set_num_threads(2);torch.manual_seed(2026125000)
    d,model,post,ae=setup();examples,m,sd=prepare(d,model,post,ae)
    # Selection is based on the AE/reference contract, not generated performance.
    ex=None
    with torch.no_grad():
        for item in examples:
            zz=ae.encode(item['x'][:,:64])
            yy=torch.nn.functional.pad(ae.decode(zz),(0,0,0,132))
            lo,*_=observe_y(yy,item['l'],item['st'],item['g'],m,sd)
            ref=(item['st'][0,:,:64]!=0).cpu().numpy()
            _,f=event_error(ref,(lo[0,:,:64].abs()<=.04).cpu().numpy())
            if f is not None and f>=.9:ex=item;break
    if ex is None:raise RuntimeError('No selected source passes the AE event contract')
    model.eval().requires_grad_(False)
    train=[]
    for n,p in model.named_parameters():
        if n.startswith('DiffMLPs.') or n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:
            p.requires_grad_(True);train.append(p)
    caption='A person moves on a level floor.'
    with torch.no_grad():
        txt=model.encode_text([caption]).detach()
        z=ae.encode(ex['x'][:,:64]).transpose(1,2).contiguous()
        target=ex['x']
        lo0,j0,_,_,tr0,sw0,pen0=observe_y(target,ex['l'],ex['st'],ex['g'],m,sd)
    model.encode_text=lambda caps:txt.expand(len(caps),-1)
    opt=torch.optim.AdamW(train,lr=1e-4,weight_decay=0.)
    def evaluate():
        vals=[]
        with torch.no_grad():
            for seed in (301,302,303):
                torch.manual_seed(seed)
                lat=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),
                                   contact_states=ex['st'][:,:,:64])
                yy=torch.nn.functional.pad(ae.decode_for_valid_lengths(lat,ex['l']//4),(0,0,0,132))
                lo,j,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
                e,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
                vals.append(dict(mse=float((yy[:,:64]-target[:,:64]).square().mean()),event_error_s=e,event_f1=f,
                    stick_cm_s=float(sp[0]*100),root_travel_m=float(tr[0]),swing_m_s=float(sw[0]),
                    penetration_m=float(pen[0]),joint_rmse_m=float((j[:,:64]-j0[:,:64]).square().mean().sqrt())))
        return vals
    before=evaluate();hist=[]
    for step in range(400):
        zz=z.expand(2,-1,-1).contiguous()
        lens=torch.full((2,),16,device=d,dtype=torch.long)
        n=model.DiffMLPs.train_diffusion.num_timesteps
        ts=torch.randint(n,(2,),device=d)
        # Include the terminal noise level in every update.
        ts[0]=n-1
        idx,noisy,t,hidden=model.full_mask_probe(zz,[caption]*2,lens,ts,
            ex['g'].expand(2,-1,-1).reshape(2,12),ex['st'].expand(2,-1,-1)[:,:,:64])
        pred=model.DiffMLPs.net(noisy,t,c=hidden).reshape(2,16,-1)
        yy=torch.nn.functional.pad(ae.decode(pred.transpose(1,2)),(0,0,0,132))
        lo,j,_,_,tr,sw,pen=observe_y(yy,ex['l'].expand(2),ex['st'].expand(2,-1,-1),
                                    ex['g'].expand(2,-1,-1),m,sd)
        refj=j0[:,:64].expand(2,-1,-1,-1)
        joint=((j[:,:64]-refj)/.02).square().mean()
        vel=((torch.diff(j[:,:64],dim=1)-torch.diff(refj,dim=1))*20/.12).square().mean()
        height=((lo[:,:,:64]-lo0[:,:,:64].expand(2,-1,-1))/.04).square().mean()
        latent=(pred-zz).square().mean()
        loss=latent+joint+vel+height
        opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(train,1.)
        if not torch.isfinite(gn):raise RuntimeError('Nonfinite gradient')
        opt.step()
        if (step+1)%50==0:hist.append(dict(step=step+1,loss=float(loss.detach()),latent=float(latent.detach()),
          joint=float(joint.detach()),velocity=float(vel.detach()),height=float(height.detach())))
    after=evaluate()
    path=STORE/'native_physical_capacity.pt'
    torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},path)
    out=dict(source=ex['id'],before=before,after=after,history=hist,sha256=sha(path),checkpoint=str(path),
      scope='One training source selected for AE event F1 >= 0.9. Full native DDPM/MAR evaluation. Not held-out or a production repair.')
    dump(HERE/'results/native_physical_capacity.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
