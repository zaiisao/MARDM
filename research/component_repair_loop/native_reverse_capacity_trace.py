"""Trace actual native reverse steps and MAR commits on the capacity fit."""
from native_capacity_ladder import prepare
from generator import setup
from common import *
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
import types


@torch.no_grad()
def main():
    torch.set_num_threads(2);d,model,post,ae=setup()
    examples,m,sd=prepare(d,model,post,ae)
    ex=next(e for e in examples if e['id']=='013673')
    model.load_state_dict(torch.load(STORE/'native_physical_capacity.pt',map_location=d,weights_only=True),strict=False)
    model.eval()
    caption='A person moves on a level floor.'
    txt=model.encode_text([caption]).detach()
    model.encode_text=lambda caps:txt.expand(len(caps),-1)
    z=ae.encode(ex['x'][:,:64]).transpose(1,2).contiguous()
    diffusion=model.DiffMLPs.gen_diffusion
    orig_mean=diffusion.p_mean_variance
    orig_cfg=model.forward_with_CFG
    current={};rows=[]

    def cfg(self,latents,*args,**kwargs):
        current.update(mask=kwargs['mask'].clone(),latents=latents.clone(),
                       commit=current.get('commit',-1)+1)
        return orig_cfg(latents,*args,**kwargs)

    def mean(*args,**kwargs):
        result=orig_mean(*args,**kwargs)
        t=args[2] if len(args)>2 else kwargs['t']
        if int(t[0]) in (diffusion.num_timesteps-1,diffusion.num_timesteps//2,0):
            mask=current['mask'];pred=result['pred_xstart']
            target=z[mask]
            visible=~mask
            row=dict(commit=current['commit'],t=int(t[0]),masked_tokens=int(mask.sum()),
                     masked_xstart_mse=float((pred-target).square().mean()),
                     visible_mse=float((current['latents'][visible]-z[visible]).square().mean()) if visible.any() else None)
            if int(t[0])==0:
                full=current['latents'].clone();full[mask]=pred
                yy=torch.nn.functional.pad(ae.decode(full.transpose(1,2)),(0,0,0,132))
                lo,_,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
                e,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
                row.update(hybrid_event_error=e,hybrid_event_f1=f,hybrid_stick_cm_s=float(sp[0]*100))
            rows.append(row)
        return result
    model.forward_with_CFG=types.MethodType(cfg,model)
    diffusion.p_mean_variance=mean
    torch.manual_seed(301)
    lat=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
    diffusion.p_mean_variance=orig_mean;model.forward_with_CFG=orig_cfg
    out=dict(source=ex['id'],steps=diffusion.num_timesteps,rows=rows,
      scope='Actual native reverse predictions on one training source. Intermediate decoded hybrids retain native committed tokens and use current predicted xstart for masked tokens.')
    dump(HERE/'results/native_reverse_capacity_trace.json',out)
    print(json.dumps(out),flush=True)

if __name__=='__main__':main()
