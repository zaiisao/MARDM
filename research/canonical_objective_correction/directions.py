"""Read-only local parameter/latent directional comparisons on matched inputs."""
import argparse,json
from pathlib import Path
import torch
from models.canonical_objective import shared_objective
from research.reconstruction_motion_preservation_diagnostic.common import Context,VARIANTS
from research.canonical_objective_correction.calibrate import movement,dot
from research.canonical_physics_continuation.train import norm,cosine

OUT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2');a=p.parse_args()
    ctx=Context(a.device);coef=json.loads((OUT/'calibration.json').read_text())['coefficient']
    dest=OUT/'results'/'directions';dest.mkdir(parents=True,exist_ok=True)
    names=[n for n,_ in ctx.named];params=ctx.params
    groups={'output':[j for j,n in enumerate(names) if 'DiffMLPs.net.final_layer' in n],
            'direct':[j for j,n in enumerate(names) if 'contact_embed' in n],
            'all':list(range(len(params)))}
    groups['other']=[j for j in groups['all'] if j not in groups['output']+groups['direct']]
    for variant in VARIANTS:
        ctx.load(variant)
        for i in (0,8,20,36):
            z,l,txt,g,st,raw,lens=ctx.batch(i)
            for t in (5,25,45):
                for fraction in (.5,1.):
                    file=dest/f'{variant}_{i:03d}_{t:02d}_{fraction}.json'
                    if file.exists():continue
                    torch.manual_seed(91000+i)
                    valid=torch.arange(int(l.max()),device=ctx.d)[None]<l[:,None]
                    mask=valid & (torch.arange(int(l.max()),device=ctx.d)[None] % 2 == 0) if fraction==.5 else valid
                    total,terms=shared_objective(ctx.m,z,txt,l,g,st,
                        decoder=lambda x:ctx.ae.decode_for_valid_lengths(x,l),
                        mean=ctx.mu,std=ctx.sd,scales=ctx.teacher.scales(),coefficient=coef,
                        sequence_t=torch.tensor([t],device=ctx.d),mask=mask)
                    mv=movement(terms['decoded'],ctx.mu,ctx.sd,l,st)
                    mg={k:torch.autograd.grad(v,params,retain_graph=True,allow_unused=True) for k,v in mv.items()}
                    rows={}
                    for key in ('reconstruction','height','pitch','velocity','penetration','physical'):
                        grad=torch.autograd.grad(terms[key],params,retain_graph=True,allow_unused=True)
                        lat=torch.autograd.grad(terms[key],terms['predicted'],retain_graph=True,allow_unused=True)[0]
                        rows[key]=dict(value=float(terms[key].detach()),norm=norm(grad),
                            predicted_gradient_norm=float(lat.norm()) if lat is not None else None,
                            parameter_group_norms={k:norm([grad[j] for j in ix]) for k,ix in groups.items()},
                            negative_gradient_movement={k:-dot(grad,v) for k,v in mg.items()})
                    ng=torch.autograd.grad(terms['reconstruction'],params,retain_graph=True,allow_unused=True)
                    pg=torch.autograd.grad(terms['physical'],params,retain_graph=True,allow_unused=True)
                    combined=[(x if y is None else coef*y if x is None else x+coef*y) for x,y in zip(ng,pg)]
                    row=dict(source=ctx.panel[i]['source'],variant=variant,t=t,mask_fraction=fraction,
                             coefficient=coef,terms=rows,native_physical_cosine=cosine(ng,pg),
                             combined_negative_gradient_movement={k:-dot(combined,v) for k,v in mg.items()})
                    file.write_text(json.dumps(row,allow_nan=False)+'\n')
        print(variant,flush=True)
if __name__=='__main__':main()
