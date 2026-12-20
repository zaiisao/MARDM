"""Audit the event-physical offline screen against native evaluation metrics."""
from common import *
from event_physical_fit import load
from physical_target_projected import decoder
from physical_direct import observe
from physical import observations

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=load('development',d)
 w=torch.load(STORE/'event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 sc=read(baseline.STORE/'scales_64.json');rows=[]
 for start in range(0,len(z['x']),4):
  ix=np.arange(start,min(start+4,len(z['x'])))
  x,f,l,st,g,valid=[z[k][ix] for k in ('x','features','length','states','geometry','valid')]
  delta=(f@w)*valid[...,None];m=z['m'];sd=z['sd']
  vals={}
  for label,lat in [('base',x),('repair',x+delta)]:
   sq,*_=observe(ae,lat,l,st,g,m,sd)
   yy=ae.decode_for_valid_lengths(lat.transpose(1,2),l//4)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
   _,mov=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),g.cpu(),st.cpu(),sc)
   vals[label]=(sq.cpu().numpy(),mov)
  for k,i in enumerate(ix):
   a,am=vals['base'];b,bm=vals['repair']
   if am[k]['stick_cm_s'] and bm[k]['stick_cm_s'] is not None:
    rows.append(dict(id=z['ids'][i],rms_reduction=1-np.sqrt(b[k]/max(a[k],1e-9)),
     mean_speed_reduction=1-bm[k]['stick_cm_s']/am[k]['stick_cm_s'],
     episode_change=bm[k]['episode_cm']-am[k]['episode_cm']))
 out={k:ci([r[k] for r in rows]) for k in rows[0] if k!='id'}
 out['scope']='Same cached native event-conditioned commitments. RMS speed uses full-padded decode; mean speed uses valid-length decode, matching native evaluation. One balanced plan per source versus four in native integration.'
 dump(STORE/'event_physical_metric_audit_cases.json',rows)
 dump(HERE/'results/event_physical_metric_audit.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
