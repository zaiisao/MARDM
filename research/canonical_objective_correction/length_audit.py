"""Measure legacy padding effects and corrected invariance on real frozen inputs."""
import json
from pathlib import Path
import numpy as np
import torch
from models.foot_contact.lengths import contact_prior_for_lengths
from models.foot_contact.inference import posterior_contact_marginals
from research.physics_ready_contract.historical_sampling import posterior_logs,sample_posterior
from research.reconstruction_motion_preservation_diagnostic.common import Context
from utils.motion_process import recover_from_ric

OUT=Path(__file__).resolve().parent

@torch.no_grad()
def main():
    ctx=Context('cuda:2');b1=ctx.batch(0);b2=ctx.batch(8)
    z,l,txt,g,st,raw,lens=b1
    L=int(lens[0]);T=L+32
    x=(raw[:,:L]-ctx.mu)/ctx.sd
    padded=torch.nn.functional.pad(x,(0,0,0,32))
    # Nonzero unrelated content in a second, longer sequence.
    other=torch.randn_like(padded)
    batch=torch.cat((padded,other),0)
    ref=ctx.ae.encode(x)
    legacy=ctx.ae.encode(batch)[:1,:,:L//4]
    fixed=ctx.ae.encode_for_valid_lengths(batch,[L,T])[:1,:,:L//4]
    out=dict(source=ctx.panel[0]['source'],frames=L,
        ae_legacy_max=float((legacy-ref).abs().max()),
        ae_fixed_max=float((fixed-ref).abs().max()),
        ae_legacy_boundary_rms=float((legacy[:,:,-4:]-ref[:,:,-4:]).square().mean().sqrt()))
    for key,value in [('legacy',legacy),('fixed',fixed)]:
        dec=ctx.ae.decode(value)*ctx.sd+ctx.mu
        refdec=ctx.ae.decode(ref)*ctx.sd+ctx.mu
        out[key+'_decoded_world_rms_m']=float((recover_from_ric(dec,22)-recover_from_ric(refdec,22)).square().mean().sqrt())
    p=ctx.teacher.contact_prior
    text=txt.repeat_interleave(2,0);geo=g.reshape(2,6);side=torch.arange(2,device=ctx.d)
    lengths=torch.tensor([L,L],device=ctx.d)
    a,e=p(text,geo,side,L)
    al,el=p(text,geo,side,T)
    ac,ec=contact_prior_for_lengths(p,text,geo,side,T,lengths)
    out.update(prior_legacy_init_max=float((a-al).abs().max()),
        prior_legacy_edge_max=float((e-el[:,:L-1]).abs().max()),
        prior_fixed_init_max=float((a-ac).abs().max()),
        prior_fixed_edge_max=float((e-ec[:,:L-1]).abs().max()))
    w=recover_from_ric(raw[:,:L],22)
    ankle=w[:,:,[7,8]].transpose(1,2).reshape(2,L,3)
    toe=w[:,:,[10,11]].transpose(1,2).reshape(2,L,3)
    f,elobs=ctx.teacher.compatibility(ankle,toe,geo,lengths)
    fpad=torch.nn.functional.pad(f,(0,0,0,32))
    epad=torch.nn.functional.pad(elobs,(0,0,0,0,0,32))
    alog=a.double().cpu().numpy();elog=e.double().cpu().numpy()
    n=lambda x:x.double().cpu().numpy()
    q,x,*_=posterior_logs(alog,n(f),elog+n(elobs),n(lengths).astype(int))
    ql,xl,*_=posterior_logs(n(al),n(fpad),n(el+epad),n(lengths).astype(int))
    qc,xc,*_=posterior_logs(n(ac),n(fpad),n(ec+epad),n(lengths).astype(int))
    u=np.random.default_rng(13).random((2,1,T))
    ur=u[:,:,:L]
    refpath=sample_posterior(q,x,ur)
    out.update(posterior_legacy_max=float(np.max(np.abs(q[:,:L]-ql[:,:L]))),
        posterior_fixed_max=float(np.max(np.abs(q[:,:L]-qc[:,:L]))),
        legacy_path_disagreement=float(np.mean(refpath!=sample_posterior(ql[:,:L],xl[:,:L-1],ur))),
        fixed_path_disagreement=float(np.mean(refpath!=sample_posterior(qc[:,:L],xc[:,:L-1],ur))))
    (OUT/'length_audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
