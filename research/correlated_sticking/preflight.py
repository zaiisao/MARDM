"""Read-only first-batch parity and signed Euclidean gradient directions."""
import json, math
from unittest.mock import patch
import torch
from models.derived_nll import derived_nll
from models.correlated_sticking import correlated_derived_nll
from physmard_coupling_probe import measure

def run(s,b,sigma):
    z,l,txt,g,st,lens=b
    kw=dict(decoder=lambda x:s.ae.decode_for_valid_lengths(x,l),
            mean=s.mu,std=s.sd,scales=s.teacher.scales())
    dev=s.d.index
    with torch.random.fork_rng(devices=[dev]):
        cpu=torch.random.get_rng_state();gpu=torch.cuda.get_rng_state(dev)
        old,ot=derived_nll(s.m,z,txt,l,g,st,**kw)
        old_values={k:float(ot[k].detach()) for k in ('reconstruction','native_mse','physical','height','pitch','velocity','penetration')}
        og,=torch.autograd.grad(old,ot['predicted_replicas'])
        del old,ot
        torch.random.set_rng_state(cpu);torch.cuda.set_rng_state(gpu,dev)
        zero,zt=correlated_derived_nll(s.m,z,txt,l,g,st,sigma_position=0.,**kw)
        zg,=torch.autograd.grad(zero,zt['predicted_replicas'])
        grad_error=dict(relative_l2=float((og-zg).norm()/og.norm().clamp_min(1e-12)),
                        max_absolute=float((og-zg).abs().max()),
                        max_gradient=float(og.abs().max()))
        print('zero covariance gradient parity',grad_error,flush=True)
        if grad_error['relative_l2']>3e-5 or grad_error['max_absolute']>3e-5*grad_error['max_gradient']:
            raise RuntimeError(f'Zero covariance gradient mismatch: {grad_error}')
        for k,v in old_values.items():
            torch.testing.assert_close(zt[k].detach(),torch.tensor(v,device=s.d),rtol=3e-6,atol=2e-4)
        archived=json.loads(open('research/derived_nll_verification/results/train_log.jsonl').readline())
        for k,v in old_values.items():
            if not math.isclose(v,archived[k],rel_tol=3e-5,abs_tol=3e-4):
                raise RuntimeError(f'Historical first batch mismatch: {k}: {v} vs {archived[k]}')
        del zero,zt,og,zg
        torch.random.set_rng_state(cpu);torch.cuda.set_rng_state(gpu,dev)
        import models.correlated_sticking as module
        original=module.recover_from_ric
        worlds=[];selected=[]
        def rec(*a,**k):
            x=original(*a,**k);worlds.append(x);return x
        h=s.m.DiffMLPs.net.register_forward_hook(lambda mod,inp,out:selected.append(out))
        try:
            with patch.object(module,'recover_from_ric',side_effect=rec):
                total,terms=correlated_derived_nll(s.m,z,txt,l,g,st,sigma_position=sigma,**kw)
        finally:h.remove()
        metric,_=measure(worlds,g.detach(),st,lens)
        loss=terms['velocity']
        result={}
        for stage,inputs in [('latent',selected),('parameter',s.params)]:
            lg=torch.autograd.grad(loss,inputs,retain_graph=True,allow_unused=True)
            directions={}
            for name,value in metric.items():
                mg=torch.autograd.grad(value,inputs,retain_graph=True,allow_unused=True)
                directions[name]=-sum(float((a.detach()*b.detach()).sum()) for a,b in zip(lg,mg) if a is not None and b is not None)
            result[stage]=directions
            del lg,mg
        prior=json.load(open('research/derived_nll_verification/coupling_probe.json'))['rows'][0]['stages']
        result['historical']={stage:{k:prior[stage]['directional'][k]['velocity'] for k in metric}
                              for stage in ('latent','parameter')}
        return dict(parity=True,zero_covariance_gradient_error=grad_error,original_first_batch=old_values,correlated_velocity=float(loss.detach()),
                    metric_values={k:float(v.detach()) for k,v in metric.items()},
                    direction_negative_euclidean_gradient=result,
                    units='directional derivatives of squared m/s metrics per unit raw gradient step; u=world support, w=2root-u')
