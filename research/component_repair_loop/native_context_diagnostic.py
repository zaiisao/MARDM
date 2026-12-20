"""Screen the frozen readout on cached native predictions without feeding it back."""
from common import *
from physical_target_projected import decoder,measure
from physical_velocity_features import features
from native_context_cache import STAGES
@torch.no_grad()
def main(commit=False):
 torch.set_num_threads(2);ae=decoder()
 w=torch.load(STORE/'physical_velocity_features_constrained.pt',weights_only=True)['w']
 m=torch.tensor(np.load(DATA/'Mean.npy')).float();sd=torch.tensor(np.load(DATA/'Std.npy')).float()
 rows=[]
 for f in sorted((STORE/('native_commit_development' if commit else 'native_context_development')).glob('*.pt')):
  z=torch.load(f,weights_only=True)
  for j,stage in enumerate(STAGES):
   x=z['x'][:,j];mask=z['mask'][:,j];l=z['length'];st=z['states'];g=z['geometry']
   ff=features(ae,x,l,st,g,m,sd);cand=x+(ff@w)*mask[...,None]
   a,j0,tr,sw,has,_=measure(ae,x,l,st,g,m,sd)
   b,j1,tt,ww,_,_=measure(ae,cand,l,st,g,m,sd)
   valid=torch.arange(196)[None]<l[:,None]
   root=(((j1[:,:,0]-j0[:,:,0]).square().mean(-1)*valid).sum(-1)/l).sqrt()
   for k,src in enumerate(z['ids']):
    rows.append(dict(source=src,stage=stage,has_stick=bool(has[k]),reduction=float(1-b[k].sqrt()/a[k].sqrt().clamp_min(1e-9)) if has[k] and a[k]>1e-10 else None,
     root_rmse=float(root[k]),travel_margin=float(tt[k]-.9*tr[k]),swing_margin=float(ww[k]-.9*sw[k])))
 out=dict(stages={str(s):{k:ci([r[k] for r in rows if r['stage']==s and r[k] is not None])
  for k in ('reduction','root_rmse','travel_margin','swing_margin')} for s in STAGES},
  scope='Native baseline completed MAR predictions, frozen readout applied offline to the actual masked tokens. No candidate output is fed back or used as generated motion.')
 tag='commit' if commit else 'context'
 dump(STORE/f'native_{tag}_diagnostic_cases.json',rows);dump(HERE/f'results/native_{tag}_diagnostic.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--commit',action='store_true');main(p.parse_args().commit)
