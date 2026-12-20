"""Decompose native constructive-plan contact event errors on cached sources."""
from common import *
from native_event_fit import load,decode
from physical_target_projected import decoder
from native_event_physical_features import features as physical_features

def count(ref,pred):
 total=dict(reference=0,predicted=0,matched_100ms=0,unmatched_reference=0,unmatched_predicted=0,
  matched_late=0,matched_early=0,matched_abs_frames=0)
 for a,b in zip(ref,pred):
  for direction in (-1,1):
   r=(np.flatnonzero(np.diff(a.astype(int))==direction)+1).tolist()
   p=(np.flatnonzero(np.diff(b.astype(int))==direction)+1).tolist()
   total['reference']+=len(r);total['predicted']+=len(p);ri=set();pi=set()
   for dist,i,j in sorted((abs(x-y),i,j) for i,x in enumerate(r) for j,y in enumerate(p)):
    if i in ri or j in pi:continue
    ri.add(i);pi.add(j);delta=p[j]-r[i]
    total['matched_abs_frames']+=abs(delta)
    total['matched_early']+=int(delta<0);total['matched_late']+=int(delta>0)
    total['matched_100ms']+=int(dist<=2)
   total['unmatched_reference']+=len(r)-len(ri);total['unmatched_predicted']+=len(p)-len(pi)
 return total

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d=device();ae=decoder().to(d)
 ew=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 rows=[]
 for split in ('train','calibration','development'):
  z=load(split,d,ae);out=[]
  for start in range(0,min(32,len(z['x'])),4):
   ix=slice(start,start+4);x,f,st,l,g=[z[k][ix] for k in ('x','f','states','length','geometry')]
   x=x+f@(ew+nw);b=len(x)
   xx=x.reshape(-1,49,512);ss=st.reshape(-1,2,196);ll=l.repeat_interleave(4);gg=g.repeat_interleave(4,0)
   pf=physical_features(ae,xx,ll,ss,gg,z['m'],z['sd'])
   xc=(xx+pf@fw).reshape_as(x)
   low=decode(ae,xc,l,st,g,z['m'],z['sd'])[0]
   for i,n in enumerate(l.tolist()):
    vals=[]
    for k in range(4):
     ref=(st[i,k,:,:n]!=0).cpu().numpy();pred=(low[i,k,:,:n].abs()<=.04).cpu().numpy()
     vals.append(count(ref,pred))
    out.append(dict(id=z['ids'][start+i],counts={k:sum(v[k] for v in vals) for k in vals[0]}))
  keys=out[0]['counts']
  agg={k:sum(r['counts'][k] for r in out) for k in keys}
  agg['precision_100ms']=agg['matched_100ms']/max(1,agg['predicted'])
  agg['recall_100ms']=agg['matched_100ms']/max(1,agg['reference'])
  agg['mean_nearest_error_s']=agg['matched_abs_frames']/20/max(1,agg['reference']-agg['unmatched_reference'])
  rows.append((split,dict(n=len(out),counts=agg,per_source=out)))
 result=dict(rows);dump(HERE/'results/native_event_error_breakdown.json',result)
 print(json.dumps({k:v['counts'] for k,v in result.items()}),flush=True)
if __name__=='__main__':main()
