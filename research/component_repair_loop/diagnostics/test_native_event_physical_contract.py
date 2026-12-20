"""Parity test for the opt-in native event/physical output interface."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from physical_target_projected import decoder
from event_physical_fit import load as load_cache
from native_event_physical_features import features as reference_features
from temporal_plan import ordered
from event_plan import features as event_features
from repairs import native_event_physical_v1 as repair

@torch.no_grad()
def main():
 d=device();ae=decoder().to(d);z=load_cache('development',d);w=repair.load(d)
 x=z['x'][:4].transpose(1,2);st=z['states'][:4];l=z['length'][:4];g=z['geometry'][:4]
 m,sd=z['m'],z['sd']
 n=x.shape[-1];valid=torch.arange(n,device=d)[None]<l[:,None]//4
 ef=event_features(ordered(st[:,:,:4*n],n))
 event=x+((ef@(w['event']['decoded_event']['w']+w['event']['native_event']['w']))*valid[...,None]).transpose(1,2)
 pf=reference_features(ae,event.transpose(1,2),l,st,g,m,sd)
 expected=event+((pf[:,:n]@w['physical'])*valid[...,None]).transpose(1,2)
 actual=repair.finish(x,st,l,g,ae,m,sd,w)
 err=float((actual-expected).abs().max())
 assert err<2e-5,err
 print(json.dumps(dict(max_abs_error=err,device=str(d),n=len(x),scope='Cached output interface parity')))
if __name__=='__main__':main()
