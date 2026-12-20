"""Measure posterior-plan timing against recorded motion and its AE reconstruction."""
from structured_posterior_fit import observe_y
from physical_target_projected import decoder
from diagnostics.motion_metrics import event_error
from common import *


@torch.no_grad()
def main():
    torch.set_num_threads(2);d=device();ae=decoder().to(d)
    files=sorted((STORE/'structured_posterior_train').glob('*.pt'))
    z=[torch.load(f,map_location='cpu',weights_only=True) for f in files]
    ids=[i for p in z for i in p['ids']]
    states=torch.cat([p['states'] for p in z])
    geometry=torch.cat([p['geometry'] for p in z])
    rows=read(HERE/'manifests/splits.json')['splits']['train'][688:944]
    assert ids==[r['source_id'] for r in rows]
    out=[]
    for start in range(0,len(rows),4):
        x,l,m,sd=baseline.tensors(rows[start:start+4],d)
        st=states[start:start+len(x)].to(d);g=geometry[start:start+len(x)].to(d)
        rec=torch.zeros_like(x)
        for i,n in enumerate(l.tolist()):
            n4=n//4*4
            rec[i:i+1,:n4]=ae.decode(ae.encode(x[i:i+1,:n4]))
        lo,*_=observe_y(x,l,st,g,m,sd)
        lr,*_=observe_y(rec,l,st,g,m,sd)
        for i,n in enumerate(l.tolist()):
            n=n//4*4
            ref=(st[i,:,:n]!=0).cpu().numpy()
            entry=dict(id=ids[start+i])
            for label,low in [('recorded',lo),('ae',lr)]:
                pred=(low[i,:,:n].abs()<=.04).cpu().numpy()
                e,f=event_error(ref,pred)
                entry[label]=dict(event_error_s=e,event_f1=f,
                    frame_agreement=float((ref==pred).mean()))
            out.append(entry)
    summary={label:{k:ci([r[label][k] for r in out if r[label][k] is not None])
                      for k in ('event_error_s','event_f1','frame_agreement')}
             for label in ('recorded','ae')}
    dump(HERE/'results/structured_reference_timing.json',dict(summary=summary,cases=out,
      scope='Official training sources, sampled P3 posterior plans. Fixed 4 cm geometric proxy, not independent contact truth.'))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
