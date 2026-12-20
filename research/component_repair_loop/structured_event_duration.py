"""Measure timing errors by reference contact/airborne run duration."""
from structured_posterior_fit import load_train, decode, observe_y, project, root_contract, predict
from physical_target_projected import decoder
from common import *


def score(ref, pred):
    bins={k:[] for k in ('short_1_2','medium_3_5','long_6_plus')}
    extras=0
    for a,b in zip(ref,pred):
        for direction in (1,-1):
            rr=np.flatnonzero(np.diff(a.astype(int))==direction)+1
            pp=np.flatnonzero(np.diff(b.astype(int))==direction)+1
            pairs=sorted((abs(int(x-y)),i,j) for i,x in enumerate(rr) for j,y in enumerate(pp))
            used_r=set();used_p=set();distance={}
            for dist,i,j in pairs:
                if i in used_r or j in used_p:continue
                used_r.add(i);used_p.add(j);distance[i]=dist
            extras+=len(pp)-len(used_p)
            changes=np.r_[0,np.flatnonzero(np.diff(a.astype(int))!=0)+1,len(a)]
            for i,pos in enumerate(rr):
                c=int(np.searchsorted(changes,pos))
                duration=min(pos-changes[c-1],changes[c+1]-pos)
                key='short_1_2' if duration<=2 else 'medium_3_5' if duration<=5 else 'long_6_plus'
                bins[key].append(distance.get(i,999))
    return dict(bins=bins,extra=extras)


@torch.no_grad()
def main():
    torch.set_num_threads(2);d=device();ae=decoder().to(d);z=load_train(d,ae)
    model=torch.load(STORE/'structured_margin_fit.pt',map_location=d,weights_only=True)
    rows=[]
    for start in range(0,256,4):
        sl=slice(start,start+4)
        x,st,l,g=(z[k][sl] for k in ('x','states','length','geometry'))
        m,sd=z['m'],z['sd'];y0=decode(ae,x,l)
        f=torch.cat((z['hf'][sl],z['f'][sl],x),-1)
        tok=torch.arange(49,device=d)[None,:,None]<l[:,None,None]//4
        y=project(root_contract(decode(ae,x+predict(f,model)*tok,l),y0),y0,m,sd)
        lo0,*_=observe_y(y0,l,st,g,m,sd);lo,*_=observe_y(y,l,st,g,m,sd)
        for i,n in enumerate(l.tolist()):
            ref=(st[i,:,:n]!=0).cpu().numpy()
            for label,low in [('baseline',lo0),('margin',lo)]:
                out=score(ref,(low[i,:,:n].abs()<=.04).cpu().numpy())
                rows.append(dict(id=z['ids'][start+i],label=label,**out))
    summary={}
    for label in ('baseline','margin'):
        summary[label]={}
        for key in ('short_1_2','medium_3_5','long_6_plus'):
            vals=[r['bins'][key] for r in rows if r['label']==label and r['bins'][key]]
            summary[label][key]=dict(events=sum(map(len,vals)),sources=len(vals),
                hit_100ms=ci([np.mean(np.asarray(v)<=2) for v in vals]),
                mean_capped_error_s=ci([np.minimum(np.asarray(v)/20,.5).mean() for v in vals]))
    dump(HERE/'results/structured_event_duration.json',dict(summary=summary,cases=rows,
      scope='Training-only. Duration is the shorter adjacent run around each event; per-source bootstrap. Unmatched events count as misses.'))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
