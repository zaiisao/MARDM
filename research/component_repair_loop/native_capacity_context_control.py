"""Replace only visible conditioning context in a native capacity diagnostic."""
from native_capacity_ladder import prepare
from generator import setup
from common import *
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
import types


@torch.no_grad()
def main():
    torch.set_num_threads(2);d,model,post,ae=setup()
    examples,m,sd=prepare(d,model,post,ae);ex=next(e for e in examples if e['id']=='013673')
    model.load_state_dict(torch.load(STORE/'native_physical_capacity.pt',map_location=d,weights_only=True),strict=False)
    model.eval();caption='A person moves on a level floor.'
    txt=model.encode_text([caption]).detach();model.encode_text=lambda caps:txt.expand(len(caps),-1)
    z=ae.encode(ex['x'][:,:64]).transpose(1,2).contiguous()
    original=model.forward_with_CFG
    def oracle(self,latents,*args,**kwargs):
        mask=kwargs['mask']
        inp=torch.where(mask[...,None],latents,z)
        return original(inp,*args,**kwargs)
    records=[]
    for seed in (301,302,303):
        entry=dict(seed=seed)
        for mode in ('native','reference_visible'):
            model.forward_with_CFG=original if mode=='native' else types.MethodType(oracle,model)
            torch.manual_seed(seed)
            lat=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
            yy=torch.nn.functional.pad(ae.decode_for_valid_lengths(lat,ex['l']//4),(0,0,0,132))
            lo,j,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
            e,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
            entry[mode]=dict(event_error_s=e,event_f1=f,stick_cm_s=float(sp[0]*100),root_travel_m=float(tr[0]),
                swing_m_s=float(sw[0]),penetration_m=float(pen[0]),motion_mse=float((yy[:,:64]-ex['x'][:,:64]).square().mean()))
        records.append(entry)
    model.forward_with_CFG=original
    out=dict(source=ex['id'],cases=records,scope='Oracle reference visible tokens are supplied only to the transformer; committed output tokens remain sampled. This is a causal diagnostic, not native generation.')
    dump(HERE/'results/native_capacity_context_control.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
