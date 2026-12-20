"""Separate threshold chatter from plan disagreement on recorded motions."""
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *


def count(a):
    return int(np.count_nonzero(np.diff(a.astype(int),axis=-1)))


@torch.no_grad()
def main():
    torch.set_num_threads(2);d=device()
    paths=sorted((STORE/'structured_posterior_train').glob('*.pt'))
    z=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    ids=[i for v in z for i in v['ids']]
    st=torch.cat([v['states'] for v in z]);g=torch.cat([v['geometry'] for v in z])
    rows=read(HERE/'manifests/splits.json')['splits']['train'][688:944]
    assert ids==[r['source_id'] for r in rows]
    result=[]
    for start in range(0,len(rows),4):
        x,l,m,sd=baseline.tensors(rows[start:start+4],d)
        ss=st[start:start+len(x)].to(d);gg=g[start:start+len(x)].to(d)
        low,*_=observe_y(x,l,ss,gg,m,sd)
        for i,n in enumerate(l.tolist()):
            n=n//4*4
            plan=(ss[i,:,:n]!=0).cpu().numpy()
            ground=(low[i,:,:n].abs()<=.04).cpu().numpy()
            pad=np.pad(ground,((0,0),(1,1)),mode='edge')
            smooth=(pad[:,:-2].astype(int)+pad[:,1:-1]+pad[:,2:])>=2
            entry=dict(id=ids[start+i],plan_events=count(plan))
            for label,pred in [('raw',ground),('median3',smooth)]:
                e,f=event_error(plan,pred)
                entry[label]=dict(event_error_s=e,event_f1=f,events=count(pred),
                    agreement=float((plan==pred).mean()))
            result.append(entry)
    summary={label:{k:ci([r[label][k] for r in result if r[label][k] is not None])
                    for k in ('event_error_s','event_f1','events','agreement')} for label in ('raw','median3')}
    paired=ci([r['median3']['event_error_s']-r['raw']['event_error_s'] for r in result
               if r['median3']['event_error_s'] is not None and r['raw']['event_error_s'] is not None])
    dump(HERE/'results/structured_proxy_chatter.json',dict(summary=summary,paired_error=paired,cases=result,
        scope='Exploratory training-only diagnostic. Three-frame median is not used in the acceptance gate.'))
    print(json.dumps(dict(summary=summary,paired_error=paired)),flush=True)

if __name__=='__main__':main()
