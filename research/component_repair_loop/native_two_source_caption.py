"""Increase native physical capacity from one to two coherent sources."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *
import types


def main():
    torch.set_num_threads(2);torch.manual_seed(2026125800)
    d,model,post,ae=setup()
    examples,m,sd=prepare(d,model,post,ae,count=8)
    ids=('013673','009240')
    examples=[next(e for e in examples if e['id']==sid) for sid in ids]
    model.load_state_dict(torch.load(STORE/'native_second_exact_capacity.pt',map_location=d,weights_only=True),strict=False)
    model.DiffMLPs.net.load_state_dict(torch.load(STORE/'native_second_preserve.pt',map_location=d,weights_only=True))
    model.eval().requires_grad_(False)
    rows=read(HERE/'manifests/splits.json')['splits']['train']
    captions=[next(r['caption'] for r in rows if r['source_id']==sid) for sid in ids]
    with torch.no_grad():texts=model.encode_text(captions).detach()
    lookup={c:texts[i:i+1] for i,c in enumerate(captions)}
    model.encode_text=lambda caps:torch.cat([lookup[c] for c in caps],0)
    diff=model.DiffMLPs.gen_diffusion;original_mean=diff.p_mean_variance
    original_cfg=model.forward_with_CFG
    current={};cache=[];reference=[]
    with torch.no_grad():
        for ex in examples:
            z=ae.encode(ex['x'][:,:64]).transpose(1,2).contiguous()
            lo0,j,_,sp,tr,sw,pen=observe_y(ex['x'],ex['l'],ex['st'],ex['g'],m,sd)
            reference.append(dict(z=z,lo=lo0[:,:,:64],j=j[:,:64],speed=sp,travel=tr,swing=sw,pen=pen))
    def cfg(self,latents,*args,**kwargs):
        current.update(mask=kwargs['mask'].clone(),latents=latents.clone())
        return original_cfg(latents,*args,**kwargs)
    def mean(*args,**kwargs):
        x,t=args[1:3];ti=int(t[0])
        if ti in (0,diff.num_timesteps//2,diff.num_timesteps-1):
            cache.append(dict(source=current['source'],x=x.detach().clone(),t=ti,
                c=kwargs['model_kwargs']['c'].detach().clone(),mask=current['mask'].clone(),
                latents=current['latents'].clone()))
        return original_mean(*args,**kwargs)
    model.forward_with_CFG=types.MethodType(cfg,model);diff.p_mean_variance=mean
    with torch.no_grad():
        for i,ex in enumerate(examples):
            caption=captions[i]
            current['source']=i
            for seed in range(2610,2622):
                torch.manual_seed(seed)
                model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),
                               contact_states=ex['st'][:,:,:64])
    model.forward_with_CFG=original_cfg;diff.p_mean_variance=original_mean
    assert len(cache)>0 and all(any(c['source']==i for c in cache) for i in range(2))
    def evaluate():
        out=[]
        with torch.no_grad():
            for i,ex in enumerate(examples):
                vals=[]
                for seed in (2701,2702,2703):
                    torch.manual_seed(seed)
                    lat=model.generate([captions[i]],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),
                        contact_states=ex['st'][:,:,:64])
                    yy=torch.nn.functional.pad(ae.decode(lat),(0,0,0,132))
                    lo,j,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
                    e,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
                    vals.append(dict(seed=seed,event_error_s=e,event_f1=f,stick_cm_s=float(sp[0]*100),
                        root_travel_m=float(tr[0]),swing_m_s=float(sw[0]),penetration_m=float(pen[0]),
                        motion_mse=float((yy[:,:64]-ex['x'][:,:64]).square().mean())))
                out.append(dict(id=ex['id'],values=vals))
        return out
    before=evaluate()
    net=model.DiffMLPs.net;net.requires_grad_(True)
    for name,p in model.named_parameters():
        if name.startswith('contact_adapter.') or '.contact_cross_attn.' in name:p.requires_grad_(True)
    train=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(train,lr=1e-5,weight_decay=0.)
    groups=[[c for c in cache if c['source']==i] for i in range(2)]
    rng=np.random.default_rng(2026125800);history=[]
    for step in range(800):
        i=step%2;ex=examples[i];ref=reference[i];group=groups[i]
        item=group[int(rng.integers(len(group)))];mask=item['mask']
        ti=torch.full((len(item['x']),),int(diff.timestep_map[item['t']]),device=d,dtype=torch.long)
        pad=torch.zeros((1,16),device=d,dtype=torch.bool)
        ct=model.contact_tokens(ex['g'].reshape(1,12),ex['st'][:,:,:64],pad)
        hidden=model.forward(item['latents'],texts[i:i+1],pad,contact=ct)[mask]
        pred=net(item['x'],ti,c=hidden);full=item['latents'].clone();full[mask]=pred
        yy=torch.nn.functional.pad(ae.decode(full.transpose(1,2)),(0,0,0,132))
        lo,j,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
        target=ref['j'];latent=(pred-ref['z'][mask]).square().mean()
        joint=((j[:,:64]-target)/.02).square().mean()
        velocity=((torch.diff(j[:,:64],dim=1)-torch.diff(target,dim=1))*20/.12).square().mean()
        st=ex['st'][:,:,:64];low=lo[:,:,:64]
        margin=torch.where(st!=0,(low.abs()-.03).clamp_min(0),(.05-low).clamp_min(0))/.04
        penetration=((pen-ref['pen']-.01).clamp_min(0)/.01).square().mean()
        root=((.9*ref['travel']-tr).clamp_min(0)/(.1*ref['travel']).clamp_min(.01)).square().mean()
        swing=((.9*ref['swing']-sw).clamp_min(0)/(.1*ref['swing']).clamp_min(.01)).square().mean()
        active=(st!=0).float()
        boundary=torch.nn.functional.pad((active[:,:,1:]!=active[:,:,:-1]).float(),(1,0))
        boundary=torch.nn.functional.max_pool1d(boundary,5,stride=1,padding=2)
        timing=(((low-ref['lo'])/.02).square()*boundary).sum()/boundary.sum().clamp_min(1)
        loss=timing+latent+joint+velocity+margin.square().mean()+(sp/.12).square().mean()+penetration+root+swing
        opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(train,1.)
        if not torch.isfinite(gn):raise RuntimeError('Nonfinite gradient')
        opt.step()
        if (step+1)%100==0:history.append(dict(step=step+1,source=i,loss=float(loss.detach()),gradient=float(gn)))
    after=evaluate()
    path=STORE/'native_two_source_caption.pt';torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},path)
    refs=[dict(id=ex['id'],root_travel_m=float(r['travel'][0]),swing_m_s=float(r['swing'][0]),
               penetration_m=float(r['pen'][0])) for ex,r in zip(examples,reference)]
    out=dict(references=refs,before=before,after=after,history=history,sha256=sha(path),checkpoint=str(path),
      captions=captions,scope='Two training sources with recorded captions and three unseen noise seeds. Full native DDPM/MAR, no output correction.')
    dump(HERE/'results/native_two_source_caption.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
