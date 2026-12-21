"""Hypothetical corrected-objective AdamW updates using historical saved moments."""
import json
from pathlib import Path
import torch
from models.canonical_objective import shared_objective
from research.reconstruction_motion_preservation_diagnostic.common import Context
from research.canonical_objective_correction.calibrate import movement
from research.canonical_physics_continuation.train import norm

OUT=Path(__file__).resolve().parent
def main():
    ctx=Context('cuda:2');coef=json.loads((OUT/'calibration.json').read_text())['coefficient']
    rows=[]
    for variant in ('00000_raw','00100_raw','00250_raw'):
        ck=ctx.load(variant);opt=ck['optimizer'];group=opt['param_groups'][0]
        assert len(group['params'])==len(ctx.params) and group['weight_decay']==0
        beta1,beta2=group['betas'];lr=group['lr'];eps=group['eps']
        for i in (0,8,20,36):
            z,l,txt,g,st,raw,lens=ctx.batch(i)
            for t in (5,25,45):
                for frac in (.5,1.):
                    torch.manual_seed(91000+i)
                    valid=torch.arange(int(l.max()),device=ctx.d)[None]<l[:,None]
                    mask=valid & (torch.arange(int(l.max()),device=ctx.d)[None]%2==0) if frac==.5 else valid
                    loss,terms=shared_objective(ctx.m,z,txt,l,g,st,
                        decoder=lambda x:ctx.ae.decode_for_valid_lengths(x,l),mean=ctx.mu,std=ctx.sd,
                        scales=ctx.teacher.scales(),coefficient=coef,
                        sequence_t=torch.tensor([t],device=ctx.d),mask=mask)
                    grad=torch.autograd.grad(loss,ctx.params,retain_graph=True,allow_unused=True)
                    mv=movement(terms['decoded'],ctx.mu,ctx.sd,l,st)
                    mg={k:torch.autograd.grad(v,ctx.params,retain_graph=True,allow_unused=True) for k,v in mv.items()}
                    gn=norm(grad);clip=min(1.,1./(gn+1e-6))
                    delta={k:0. for k in mg};sgd={k:0. for k in mg};norm2=0.
                    with torch.no_grad():
                        for j,(idx,gg) in enumerate(zip(group['params'],grad)):
                            if gg is None:continue
                            state=opt['state'].get(idx,{})
                            step=int(state.get('step',0))+1
                            a=gg*clip
                            m=state.get('exp_avg')
                            v=state.get('exp_avg_sq')
                            m=(torch.zeros_like(a) if m is None else m.to(ctx.d))*beta1+(1-beta1)*a
                            v=(torch.zeros_like(a) if v is None else v.to(ctx.d))*beta2+(1-beta2)*a.square()
                            upd=-lr*(m/(1-beta1**step))/((v/(1-beta2**step)).sqrt()+eps)
                            norm2+=float(upd.square().sum())
                            for k,gs in mg.items():
                                if gs[j] is not None:
                                    delta[k]+=float((upd*gs[j]).sum())
                                    sgd[k]+=float((-lr*a*gs[j]).sum())
                    rows.append(dict(variant=variant,source=ctx.panel[i]['source'],t=t,mask_fraction=frac,
                        gradient_norm=gn,clip=clip,adam_update_norm=norm2**.5,
                        adam_linear_movement=delta,clipped_sgd_linear_movement=sgd))
        print(variant,flush=True)
    (OUT/'results/adam_probe.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
