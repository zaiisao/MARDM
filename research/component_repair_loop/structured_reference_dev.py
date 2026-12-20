"""Check sampled-plan agreement on the already exposed native development panel."""
from structured_posterior_fit import observe_y
from generator import setup
from cv_stats import sample_chain
from physical_native import bone_error
from diagnostics.motion_metrics import event_error
from common import *


@torch.no_grad()
def main():
    torch.set_num_threads(2);d,model,post,ae=setup()
    rows=read(HERE/'manifests/splits.json')['splits']['development'][:24]
    out=[]
    for start in range(0,len(rows),4):
        rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d)
        _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
        g,_=post.geometry_encoder(a,t,fl,side);gc=g.reshape(-1,2,6)
        frame,vel=post.compatibility(a,t,g,fl)
        txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0)
        ini,edge=post.contact_prior(txt,g,side,196)
        st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,
            torch.Generator().manual_seed(2026124600+start))[0].reshape(len(rr),2,196).to(d)
        rec=torch.zeros_like(x)
        for i,n in enumerate(l.tolist()):
            n4=n//4*4;rec[i:i+1,:n4]=ae.decode(ae.encode(x[i:i+1,:n4]))
        lo,*_=observe_y(x,l,st,gc,m,sd);lr,*_=observe_y(rec,l,st,gc,m,sd)
        for i,n in enumerate(l.tolist()):
            n=n//4*4;ref=(st[i,:,:n]!=0).cpu().numpy();entry=dict(id=rr[i]['source_id'])
            for label,low in [('recorded',lo),('ae',lr)]:
                pred=(low[i,:,:n].abs()<=.04).cpu().numpy();e,f=event_error(ref,pred)
                entry[label]=dict(event_error_s=e,event_f1=f,frame_agreement=float((ref==pred).mean()))
            out.append(entry)
    summary={label:{k:ci([r[label][k] for r in out if r[label][k] is not None])
                     for k in ('event_error_s','event_f1','frame_agreement')} for label in ('recorded','ae')}
    dump(HERE/'results/structured_reference_dev.json',dict(summary=summary,cases=out,
        scope='Previously exposed 24-source development panel. Proxy agreement only.'))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
