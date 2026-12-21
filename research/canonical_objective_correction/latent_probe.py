"""Test local physical descent while projecting out movement-energy gradients."""
import json
from pathlib import Path
import torch
from models.canonical_objective import shared_prediction,generation_regularizers
from research.reconstruction_motion_preservation_diagnostic.common import Context
from research.canonical_objective_correction.calibrate import movement

OUT=Path(__file__).resolve().parent

def main():
    ctx=Context('cuda:2');rows=[]
    for i in range(48):
        z,l,txt,g,st,raw,lens=ctx.batch(i)
        torch.manual_seed(61000+i)
        with torch.no_grad():
            p,mask,valid=shared_prediction(ctx.m,z,txt,l,g,st,
                sequence_t=torch.tensor([25],device=ctx.d),mask=torch.ones_like(
                    torch.arange(int(l.max()),device=ctx.d)[None],dtype=torch.bool))
        p=p.detach().requires_grad_(True)
        def evaluate(x):
            dec=ctx.ae.decode_for_valid_lengths(x,l)
            terms=generation_regularizers(dec,lengths=lens,mean=ctx.mu,std=ctx.sd,
                                          geometry=g,states=st,scales=ctx.teacher.scales())
            mov=movement(dec,ctx.mu,ctx.sd,l,st)
            rec=(((x-z).square().mean(1)*mask).sum(1)/valid.sum(1)).mean()
            return sum(terms.values()),mov,rec
        ph,mov,rec=evaluate(p)
        grad=torch.autograd.grad(ph,p,retain_graph=True)[0]
        mg=[torch.autograd.grad(v,p,retain_graph=True)[0].reshape(-1) for v in mov.values()]
        mat=torch.stack(mg)
        # Orthogonal projection in latent Euclidean coordinates.
        gd=grad.reshape(-1)
        projected=gd-mat.T@(torch.linalg.pinv(mat@mat.T)@(mat@gd))
        direction=-projected.reshape_as(p)
        rms=direction.square().mean().sqrt()
        direction=direction/rms.clamp_min(1e-20)
        analytic=float((grad*direction).sum())
        base=dict(physical=float(ph.detach()),reconstruction=float(rec.detach()),
                  **{k:float(v.detach()) for k,v in mov.items()})
        trials={}
        with torch.no_grad():
            for h in (.0001,.001,.01):
                pp,mm,rr=evaluate(p+h*direction)
                trials[str(h)]=dict(physical=float(pp)-base['physical'],
                    reconstruction=float(rr)-base['reconstruction'],
                    **{k:float(v)-base[k] for k,v in mm.items()})
            plus=evaluate(p+.0001*direction)[0]
            minus=evaluate(p-.0001*direction)[0]
        rows.append(dict(source=ctx.panel[i]['source'],analytic=analytic,
            central_difference=float((plus-minus)/.0002),base=base,trials=trials))
    (OUT/'results/latent_probe.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
