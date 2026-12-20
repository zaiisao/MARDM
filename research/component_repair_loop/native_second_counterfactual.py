"""Test whether the fitted native model follows a shifted contact input."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *


@torch.no_grad()
def main():
    torch.set_num_threads(2);d,model,post,ae=setup()
    examples,m,sd=prepare(d,model,post,ae,count=8);ex=next(e for e in examples if e['id']=='009240')
    model.load_state_dict(torch.load(STORE/'native_second_exact_capacity.pt',map_location=d,weights_only=True),strict=False)
    model.DiffMLPs.net.load_state_dict(torch.load(STORE/'native_second_preserve.pt',map_location=d,weights_only=True))
    model.eval();caption='A person moves on a level floor.'
    txt=model.encode_text([caption]).detach();model.encode_text=lambda caps:txt.expand(len(caps),-1)
    original=ex['st'][:,:,:64];shifted=torch.roll(original,8,dims=-1)
    rows=[]
    for seed in (2301,2302,2303):
        lows=[];metrics=[]
        for st in (original,shifted):
            torch.manual_seed(seed)
            lat=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=st)
            yy=torch.nn.functional.pad(ae.decode(lat),(0,0,0,132))
            ss=ex['st'].clone();ss[:,:,:64]=st
            lo,_,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ss,ex['g'],m,sd)
            e,f=event_error((st[0]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
            lows.append(lo[:,:,:64]);metrics.append(dict(error=e,f1=f,stick_cm_s=float(sp[0]*100),
                root_travel_m=float(tr[0]),swing_m_s=float(sw[0]),penetration_m=float(pen[0])))
        target=(shifted==0).float()-(original==0).float()
        response=float(((lows[1]-lows[0])*target).sum()/target.square().sum().clamp_min(1))
        rows.append(dict(seed=seed,original=metrics[0],shifted=metrics[1],height_response_m=response))
    out=dict(source=ex['id'],cases=rows,scope='Single training source. Shift is a counterfactual plan, not a validated full-body target. Matched native seeds; positive height response means the foot moves up on newly airborne frames.')
    dump(HERE/'results/native_second_counterfactual.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
