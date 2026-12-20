"""Test whether posterior path sampling explains reference timing disagreement."""
from structured_posterior_fit import observe_y
from generator import setup
from cv_stats import sample_chain
from diagnostics.motion_metrics import event_error
from common import *


def viterbi(init,frame,edge,lengths):
    b,t,k=frame.shape
    out=torch.zeros(b,t,dtype=torch.long)
    scores=[]
    for row,n in enumerate(lengths.tolist()):
        val=init[row]+frame[row,0];backs=[]
        for i in range(1,n):
            val,idx=(val[:,None]+edge[row,i-1]).max(0)
            val=val+frame[row,i];backs.append(idx)
        q=int(val.argmax());scores.append(float(val[q]))
        out[row,n-1]=q
        for i in range(n-2,-1,-1):
            q=int(backs[i][q]);out[row,i]=q
    return out,scores


@torch.no_grad()
def main():
    d,model,post,ae=setup();rows=read(HERE/'manifests/splits.json')['splits']['development'][:24];out=[]
    for start in range(0,len(rows),4):
        rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d)
        _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
        g,_=post.geometry_encoder(a,t,fl,side)
        frame,vel=post.compatibility(a,t,g,fl)
        txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0)
        ini,edge=post.contact_prior(txt,g,side,196)
        ini,frame,edge,fl=ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu()
        sample=sample_chain(ini,frame,edge,fl,1,torch.Generator().manual_seed(2026124600+start))[0]
        best,scores=viterbi(ini,frame,edge,fl)
        gc=g.reshape(-1,2,6);low,*_=observe_y(x,l,sample.reshape(-1,2,196).to(d),gc,m,sd)
        for i,n in enumerate(l.tolist()):
            n=n//4*4;pred=(low[i,:,:n].abs()<=.04).cpu().numpy();entry=dict(id=rr[i]['source_id'])
            for name,path in [('sample',sample),('map',best)]:
                ref=(path.reshape(-1,2,196)[i,:,:n]!=0).numpy();e,f=event_error(ref,pred)
                entry[name]=dict(event_error_s=e,event_f1=f,agreement=float((ref==pred).mean()))
            out.append(entry)
    summary={label:{k:ci([r[label][k] for r in out if r[label][k] is not None])
        for k in ('event_error_s','event_f1','agreement')} for label in ('sample','map')}
    paired={k:ci([r['map'][k]-r['sample'][k] for r in out if r['map'][k] is not None and r['sample'][k] is not None])
        for k in ('event_error_s','event_f1','agreement')}
    dump(HERE/'results/structured_map_timing.json',dict(summary=summary,paired=paired,cases=out,
        scope='Exposed development only. MAP is a diagnostic path, not independent truth or a production replacement.'))
    print(json.dumps(dict(summary=summary,paired=paired)),flush=True)

if __name__=='__main__':main()
