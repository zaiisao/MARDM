"""Screen the single-source fit on additional coherent, untrained sources."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *


@torch.no_grad()
def main():
    torch.set_num_threads(2);d,model,post,ae=setup()
    examples,m,sd=prepare(d,model,post,ae,count=8)
    selected=[]
    for ex in examples:
        if ex['id'] in ('010772','013673'):continue
        yy=torch.nn.functional.pad(ae.decode(ae.encode(ex['x'][:,:64])),(0,0,0,132))
        lo,*_=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
        _,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
        if f is not None and f>=.9:selected.append(ex)
        if len(selected)==2:break
    if not selected:raise RuntimeError('No additional AE-compatible sources')
    caption='A person moves on a level floor.'
    txt=model.encode_text([caption]).detach();model.encode_text=lambda caps:txt.expand(len(caps),-1)
    rows=[]
    for label in ('P0','single_source'):
        if label=='single_source':
            model.load_state_dict(torch.load(STORE/'native_physical_capacity.pt',map_location=d,weights_only=True),strict=False)
            model.DiffMLPs.net.load_state_dict(torch.load(STORE/'native_reverse_root.pt',map_location=d,weights_only=True))
        model.eval()
        for ex in selected:
            vals=[]
            for seed in (1201,1202):
                torch.manual_seed(seed)
                lat=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
                yy=torch.nn.functional.pad(ae.decode(lat),(0,0,0,132))
                lo,_,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
                e,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
                vals.append(dict(seed=seed,event_error_s=e,event_f1=f,stick_cm_s=float(sp[0]*100),
                    root_travel_m=float(tr[0]),swing_m_s=float(sw[0]),penetration_m=float(pen[0]),
                    motion_mse=float((yy[:,:64]-ex['x'][:,:64]).square().mean())))
            rows.append(dict(id=ex['id'],arm=label,values=vals))
    dump(HERE/'results/native_capacity_transfer.json',dict(cases=rows,
        scope='Two additional official training sources unseen by this fit. Selected by preexisting physical and AE contracts, not model performance. No generalization claim.'))
    print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
