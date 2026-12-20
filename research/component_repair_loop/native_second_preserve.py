"""Fit the diffusion head on actual native reverse states for one source."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *
import types


def main():
    torch.set_num_threads(2);torch.manual_seed(2026125600)
    d,model,post,ae=setup();examples,m,sd=prepare(d,model,post,ae,count=8)
    ex=next(e for e in examples if e['id']=='009240')
    model.load_state_dict(torch.load(STORE/'native_second_exact_capacity.pt',map_location=d,weights_only=True),strict=False)
    model.DiffMLPs.net.load_state_dict(torch.load(STORE/'native_second_boundary.pt',map_location=d,weights_only=True))
    model.eval().requires_grad_(False)
    caption='A person moves on a level floor.'
    with torch.no_grad():txt=model.encode_text([caption]).detach()
    model.encode_text=lambda caps:txt.expand(len(caps),-1)
    z=ae.encode(ex['x'][:,:64]).transpose(1,2).contiguous()
    diffusion=model.DiffMLPs.gen_diffusion
    orig_mean=diffusion.p_mean_variance;orig_cfg=model.forward_with_CFG
    current={};cache=[]
    def cfg(self,latents,*args,**kwargs):
        current.update(mask=kwargs['mask'].clone(),latents=latents.clone())
        return orig_cfg(latents,*args,**kwargs)
    def mean(*args,**kwargs):
        x,t=args[1:3]
        ti=int(t[0])
        if ti in (0,diffusion.num_timesteps//2,diffusion.num_timesteps-1):
            cache.append(dict(x=x.detach().clone(),t=ti,c=kwargs['model_kwargs']['c'].detach().clone(),
                mask=current['mask'].clone(),latents=current['latents'].clone()))
        return orig_mean(*args,**kwargs)
    model.forward_with_CFG=types.MethodType(cfg,model);diffusion.p_mean_variance=mean
    with torch.no_grad():
        for seed in range(2110,2122):
            torch.manual_seed(seed)
            model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
    model.forward_with_CFG=orig_cfg;diffusion.p_mean_variance=orig_mean
    assert cache
    net=model.DiffMLPs.net
    net.requires_grad_(True);opt=torch.optim.AdamW(net.parameters(),lr=1e-5,weight_decay=0.)
    with torch.no_grad():
        lo0,j0,_,_,tr0,sw0,pen0=observe_y(ex['x'],ex['l'],ex['st'],ex['g'],m,sd)
    def evaluate():
        vals=[]
        with torch.no_grad():
            for seed in (2201,2202,2203):
                torch.manual_seed(seed)
                lat=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
                yy=torch.nn.functional.pad(ae.decode(lat),(0,0,0,132))
                lo,j,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
                e,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
                vals.append(dict(event_error_s=e,event_f1=f,stick_cm_s=float(sp[0]*100),
                   root_travel_m=float(tr[0]),swing_m_s=float(sw[0]),penetration_m=float(pen[0]),
                   motion_mse=float((yy[:,:64]-ex['x'][:,:64]).square().mean())))
        return vals
    before=evaluate();rng=np.random.default_rng(2026125600);history=[]
    for step in range(400):
        item=cache[int(rng.integers(len(cache)))];mask=item['mask']
        ti=torch.full((len(item['x']),),int(diffusion.timestep_map[item['t']]),device=d,dtype=torch.long)
        pred=net(item['x'],ti,c=item['c'])
        full=item['latents'].clone();full[mask]=pred
        yy=torch.nn.functional.pad(ae.decode(full.transpose(1,2)),(0,0,0,132))
        lo,j,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
        ref=j0[:,:64]
        latent=(pred-z[mask]).square().mean()
        joint=((j[:,:64]-ref)/.02).square().mean()
        velocity=((torch.diff(j[:,:64],dim=1)-torch.diff(ref,dim=1))*20/.12).square().mean()
        height=(lo[:,:,:64]/.04).square()*(ex['st'][:,:,:64]!=0)
        states=ex['st'][:,:,:64]
        margin=torch.where(states!=0,(lo[:,:,:64].abs()-.03).clamp_min(0),
                           (.05-lo[:,:,:64]).clamp_min(0))/.04
        penetration=((pen-pen0-.01).clamp_min(0)/.01).square().mean()
        swing=((.9*sw0-sw).clamp_min(0)/(.1*sw0).clamp_min(.01)).square().mean()
        root=((.9*tr0-tr).clamp_min(0)/(.1*tr0).clamp_min(.01)).square().mean()
        # Focus on contact boundaries where the broad margin permits timing errors.
        active=(states!=0).float()
        boundary=torch.nn.functional.pad((active[:,:,1:]!=active[:,:,:-1]).float(),(1,0))
        boundary=torch.nn.functional.max_pool1d(boundary,5,stride=1,padding=2)
        timing=((lo[:,:,:64]-lo0[:,:,:64])/.02).square()
        timing=(timing*boundary).sum()/boundary.sum().clamp_min(1)
        loss=timing+latent+joint+velocity+height.mean()+(sp/.12).square().mean()+margin.square().mean()+penetration+swing+root
        opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if not torch.isfinite(gn):raise RuntimeError('Nonfinite gradient')
        opt.step()
        if (step+1)%50==0:history.append(dict(step=step+1,loss=float(loss.detach()),gradient=float(gn)))
    after=evaluate()
    path=STORE/'native_second_preserve.pt';torch.save(net.state_dict(),path)
    out=dict(source=ex['id'],cache_states=len(cache),before=before,after=after,history=history,sha256=sha(path),checkpoint=str(path),
      scope='Single-source training on detached native reverse states. Evaluation uses unseen noise seeds and complete native sampling.')
    dump(HERE/'results/native_second_preserve.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
