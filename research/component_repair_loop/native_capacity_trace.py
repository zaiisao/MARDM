"""Localize native capacity failure across MAR commitment and visible context."""
from native_capacity_ladder import prepare
from generator import setup
from common import *
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error


@torch.no_grad()
def main():
    torch.set_num_threads(2);d,model,post,ae=setup()
    examples,m,sd=prepare(d,model,post,ae)
    state=torch.load(STORE/'native_capacity_ladder.pt',map_location=d,weights_only=True)
    missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected
    model.eval()
    caption='A person moves on a level floor.'
    txt=model.encode_text([caption]).detach()
    model.encode_text=lambda caps:txt.expand(len(caps),-1)
    results=[]
    for ex in examples:
        z=ae.encode(ex['x'][:,:64]).transpose(1,2).contiguous()
        refy=torch.nn.functional.pad(ae.decode(z.transpose(1,2)),(0,0,0,132))
        low,*_=observe_y(refy,ex['l'],ex['st'],ex['g'],m,sd)
        st=ex['st'];g=ex['g'].reshape(1,12)
        ref=(st[0,:,:64]!=0).cpu().numpy()
        floor=event_error(ref,(low[0,:,:64].abs()<=.04).cpu().numpy())
        row=dict(id=ex['id'],ae_event_error=floor[0],ae_event_f1=floor[1],sampling={},teacher={})
        for mar in (1,18):
            vals=[]
            for seed in (301,302,303):
                torch.manual_seed(seed)
                lat=model.generate([caption],ex['l']//4,mar,1,geometry=g,contact_states=st[:,:,:64])
                y=torch.nn.functional.pad(ae.decode_for_valid_lengths(lat,ex['l']//4),(0,0,0,132))
                lo,_,_,sp,tr,sw,pen=observe_y(y,ex['l'],st,ex['g'],m,sd)
                e,f=event_error(ref,(lo[0,:,:64].abs()<=.04).cpu().numpy())
                vals.append(dict(latent_mse=float((lat-z.transpose(1,2)).square().mean()),
                  motion_mse=float((y[:,:64]-ex['x'][:,:64]).square().mean()),event_error_s=e,event_f1=f,
                  stick_cm_s=float(sp[0]*100),root_travel_m=float(tr[0]),swing_m_s=float(sw[0])))
            row['sampling'][str(mar)]=vals
        for visible in ('none','alternating_reference'):
            inp=model.mask_latent.expand_as(z).clone()
            if visible!='none':inp[:,::2]=z[:,::2]
            pad=torch.zeros(1,16,device=d,dtype=torch.bool)
            ct=model.contact_tokens(g,st[:,:,:64],pad)
            h=model.forward(inp,txt,pad,contact=ct)[0]
            ids=torch.arange(16,device=d) if visible=='none' else torch.arange(1,16,2,device=d)
            target=z[0,ids];cond=h[ids]
            vals={}
            nsteps=model.DiffMLPs.train_diffusion.num_timesteps
            for t in (0,nsteps//2,nsteps-1):
                torch.manual_seed(400+t)
                ts=torch.full((len(ids),),t,device=d,dtype=torch.long)
                noisy=model.DiffMLPs.train_diffusion.q_sample(target,ts)
                pred=model.DiffMLPs.net(noisy,ts,c=cond)
                if model.DiffMLPs.prediction=='epsilon':
                    pred=model.DiffMLPs.train_diffusion._predict_xstart_from_eps(noisy,ts,pred)
                vals[str(t)]=float((pred-target).square().mean())
            row['teacher'][visible]=vals
        results.append(row)
    out=dict(cases=results,prediction=model.DiffMLPs.prediction,
      scope='Two training examples after stage 2. One versus 18 native MAR commits with complete DDPM; teacher errors use reference latents. No held-out claim.')
    dump(HERE/'results/native_capacity_trace.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
