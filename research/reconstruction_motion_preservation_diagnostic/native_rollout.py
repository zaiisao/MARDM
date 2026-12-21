"""Reproduce correct-plan native rollouts for component NLL, checking archived parity."""
import gzip,json
import numpy as np
import torch
from .common import Context,OUT,VARIANTS,ROOT
from research.canonical_physics_continuation.evaluate import ARCHIVE
from verification.direct_consolidation.archived_metrics import metrics
from utils.motion_process import recover_from_ric

@torch.no_grad()
def main():
    ctx=Context('cuda:2');ctx.m.requires_grad_(False)
    dest=OUT/'rollout_results';dest.mkdir(exist_ok=True)
    for v in VARIANTS:
        ctx.load(v)
        step,kind=v.split('_')
        with gzip.open(ROOT/f'research/canonical_physics_continuation/results/step_{step}_{kind}.json.gz','rt') as f:
            archive={r['source']:r for r in json.load(f)['rows'] if r['mode']=='correct'}
        for start in range(0,48,4):
            f=dest/f'{v}_{start:03d}.json'
            if f.exists():continue
            rows=ctx.panel[start:start+4]
            with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as a:
                lens=torch.as_tensor(a['lengths'],device=ctx.d).long()
                st=torch.as_tensor(a['states'],device=ctx.d).long()
            l=lens//4;g=ctx.teacher.smpl_mean.reshape(1,12).expand(len(rows),-1)
            txt=ctx.emb[[r['entry'][1] for r in rows]].to(ctx.d,dtype=torch.float32)
            torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
            pri=torch.rand(len(rows),int(l.max()),device=ctx.d)
            z=ctx.m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=pri)
            dec=ctx.ae.decode_for_valid_lengths(z,l)
            _,terms=ctx.m.physics_nll(dec,frame_lengths=lens,mean=ctx.mu,std=ctx.sd,
                sequence_t=torch.zeros(len(rows),device=ctx.d,dtype=torch.long),
                geometry=g,contact_states=st,contact_calibration=ctx.teacher.scales())
            world=recover_from_ric(dec*ctx.sd+ctx.mu,22)
            result=[]
            for j,L in enumerate(lens.tolist()):
                met=metrics(world[j,:L],g[j],st[j,:,:L],{k:float(v) for k,v in ctx.teacher.scales().items()})
                ref=archive[rows[j]['source']]
                diff=abs(met['root_speed_m_s']-ref['root_speed_m_s'])
                if diff>1e-4:raise RuntimeError(f'rollout parity failure {v} {start+j}: {diff}')
                result.append(dict(source=rows[j]['source'],parity_root_abs=diff,
                    **{k:float(terms['contact_'+k+'_nll_per_sequence_graph'][j]) for k in ('height','pitch','velocity')}))
            tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(f)
            print(v,start,flush=True)
if __name__=='__main__':main()
