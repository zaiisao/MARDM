"""Frozen real-checkpoint integration and gradient contract; no optimizer."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from models.MARDM import MARDM
from physmard_direct_profile import configure_canonical_objective
from models import canonical_objective as obj
from research.reconstruction_motion_preservation_diagnostic.common import Context

OUT=Path(__file__).resolve().parent

def main():
    ctx=Context('cuda:2');m=ctx.m
    z,l,txt,g,st,raw,lens=ctx.batch(0)
    kw=dict(decoder=lambda x:ctx.ae.decode_for_valid_lengths(x,l),mean=ctx.mu,std=ctx.sd,
            geometry=g,contact_states=st,contact_calibration=ctx.teacher.scales())
    torch.manual_seed(17)
    native=MARDM.forward_loss(m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')
    torch.manual_seed(17)
    historical,_=m.forward_loss(z,txt,l)
    torch.manual_seed(17)
    historical_conditioned,_=m.forward_loss(z,txt,l,geometry=g,contact_states=st)
    torch.testing.assert_close(native,historical_conditioned)
    configure_canonical_objective(m)
    torch.manual_seed(19)
    captured=[]
    def decoder(x):
        captured.append(x)
        return ctx.ae.decode_for_valid_lengths(x,l)
    with patch.object(obj,'shared_prediction',wraps=obj.shared_prediction) as calls:
        total,metrics,recon,phys=m.forward_loss(z,txt,l,**dict(kw,decoder=decoder),return_terms=True)
    assert calls.call_count==1 and len(captured)==1
    gradients=torch.autograd.grad(total,ctx.params,allow_unused=True)
    finite=all(bool(torch.isfinite(x).all()) for x in gradients if x is not None)
    nonzero=[n for (n,_),x in zip(ctx.named,gradients) if x is not None and bool(x.abs().sum()>0)]
    assert finite and any('contact_embed' in n for n in nonzero)
    assert any('DiffMLPs.net.final_layer' in n for n in nonzero)
    result=dict(source=ctx.panel[0]['source'],device=str(ctx.d),optimizer_steps=0,
        prediction_calls=calls.call_count,decoder_calls=len(captured),native_legacy=float(native),
        native_wrapper=float(historical_conditioned),shared_reconstruction=float(recon),
        shared_physical=float(phys),finite_gradients=finite,nonzero_parameter_tensors=len(nonzero),
        direct_projection_gradient=True,output_layer_gradient=True)
    (OUT/'integration.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
