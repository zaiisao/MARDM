"""Read-only episode metrics for the two already trained controls."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from research.upstream_aligned_continuation.run import Setup,read,write
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE
from research.correlated_sticking.metrics import extended_metrics
from physmard_direct_profile import sha256
from utils.motion_process import recover_from_ric

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();d=torch.device(a.device);s=Setup(d,0.);s.m.eval()
    rows=json.loads(PANEL.read_text())['rows'];sc={k:float(v) for k,v in s.teacher.scales().items()}
    base=Path('research/derived_nll_verification')
    out={}
    for name,folder in [('joint','results'),('reconstruction','reconstruction_control_results')]:
        man=json.loads((base/folder/'checkpoint_manifest.json').read_text())
        assert sha256(man['path'])==man['sha256']
        ck=torch.load(man['path'],map_location='cpu',weights_only=False)
        assert ck['names']==s.names and ck['step']==25
        for kind in ('raw','ema'):
            for p,x in zip(s.params,ck[kind]):p.copy_(x)
            historical={r['source']:r for r in read(base/folder/f'00025_{kind}.json.gz') if r['mode']=='correct'}
            result=[];maxerr=0.
            for start in range(0,len(rows),4):
                batch=rows[start:start+4]
                with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as f:
                    lens=torch.as_tensor(f['lengths'],device=d).long()
                    st=torch.as_tensor(f['states'],device=d).long()
                l=lens//4;g=s.teacher.smpl_mean.reshape(1,12).expand(len(batch),-1)
                txt=s.emb[[r['entry'][1] for r in batch]].to(d,dtype=torch.float32)
                with torch.random.fork_rng(devices=[d.index]):
                    torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
                    pri=torch.rand(len(batch),int(l.max()),device=d)
                    z=s.m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=pri)
                dec=s.ae.decode_for_valid_lengths(z,l)
                world=recover_from_ric(dec*s.sd+s.mu,22)
                for j,L in enumerate(lens.tolist()):
                    met=extended_metrics(world[j,:L],g[j],st[j,:,:L],sc)
                    old=historical[batch[j]['source']]
                    for k,v in met.items():
                        if k in old and v is not None and old[k] is not None:
                            maxerr=max(maxerr,abs(v-old[k]))
                    met.update(source=batch[j]['source'],mode='correct')
                    result.append(met)
            out[name+'_'+kind]=dict(rows=result,maximum_historical_metric_absolute_error=maxerr,
                                     checkpoint=man)
            print(name,kind,'max historical metric error',maxerr,flush=True)
            write(a.out,out)
            if maxerr>2e-4:
                raise RuntimeError('Historical generation parity failed; partial results saved')
        del ck
if __name__=='__main__':main()
