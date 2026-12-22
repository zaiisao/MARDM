"""Evaluate the frozen consolidated pipeline on the fixed 48-source panel."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from physmard_direct_profile import ARTIFACTS,sha256,verify_dependencies
from research.upstream_aligned_continuation.run import Setup,CACHE,DATA,PANEL,load_semantic
from research.canonical_physics_continuation.evaluate import ARCHIVE
from research.canonical_corrected_training.evaluate import direction,slide_direction
from verification.direct_consolidation.archived_metrics import metrics
from research.oracle_root_velocity_training.evaluation import episode_stats
from .pipeline import generate,refine
from .correction import decode,episodes
from .summarize import write_json

CONTROL=Path('research/upstream_aligned_continuation/reconstruction_control/checkpoints.jsonl')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:2');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    for sub in ('generated','cases','motions'): (out/sub).mkdir(exist_ok=True)
    verify_dependencies([DATA/'Mean.npy',DATA/'Std.npy',CACHE/'caption_embs.pt',
        Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')])
    s=Setup(d,0.);s.m.eval().requires_grad_(False)
    man=[json.loads(x) for x in CONTROL.read_text().splitlines()]
    ck=next(x for x in man if x['step']==1000)
    assert sha256(ck['path'])==ck['sha256']
    state=torch.load(ck['path'],map_location='cpu',weights_only=False)
    assert state['step']==1000 and state['names']==s.names
    with torch.no_grad():
        for param,value in zip(s.params,state['raw']):param.copy_(value)
    del state
    sem=load_semantic(d);sem.eval()
    rows=json.loads(PANEL.read_text())['rows']
    moving={r['source'] for r in rows if r['source'] in set(json.loads(
        Path('research/upstream_aligned_continuation/reconstruction_control/config.json').read_text())['moving_sources'])}
    scales={k:float(v) for k,v in s.teacher.scales().items()}
    write_json(out/'manifest.json',dict(checkpoint=ck,weights='raw',device=str(d),cfg=1.,mar=18,ddpm=50,
        panel_sha256=sha256(PANEL),sources=[r['source'] for r in rows],moving=sorted(moving),
        dependencies=ARTIFACTS,geometry='fixed side-specific SMPL mean',
        correction='historical F2 root-detached sticking gradient, Adam lr=.01 up to 200 steps or 25% RMS improvement, followed by 9-point trust search',
        guards=dict(root_rmse_m=.005,noncontact_rmse_m=.005,max_bone_change_m=.01,
                    movement_relative_change=.1,episode_worsening_tolerance=1e-6),
        note='Only latent tensors optimized. Prior plans primary, archived posterior plans diagnostic.'))
    for start in range(0,len(rows),4):
        batch=rows[start:start+4]
        with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as ar:
            lens=torch.as_tensor(ar['lengths'],device=d).long()
            posterior=torch.as_tensor(ar['states'],device=d).long()
        T=int(lens.max());l=lens//4
        txt=s.emb[[r['entry'][1] for r in batch]].to(d,dtype=torch.float32)
        torch.manual_seed(71000+start);torch.cuda.manual_seed_all(71000+start)
        g,prior=s.prior.deployment(txt,lens,T)
        plans={'prior':prior,'posterior':posterior[:,:,:T]}
        paired={}
        for mode,st in plans.items():
            cache=out/'generated'/f'{start:03d}_{mode}.npz'
            if cache.exists():
                with np.load(cache) as f:z=torch.as_tensor(f['latent'],device=d)
            else:
                torch.cuda.synchronize(d);t0=time.perf_counter()
                z=generate(s,txt,lens,g,st,81000+start)
                torch.cuda.synchronize(d);elapsed=time.perf_counter()-t0
                np.savez_compressed(cache,latent=z.cpu().numpy(),states=st.cpu().numpy(),
                    geometry=g.cpu().numpy(),lengths=lens.cpu().numpy(),seconds=elapsed)
            with np.load(cache) as f:
                torch.testing.assert_close(torch.as_tensor(f['states'],device=d),st)
                torch.testing.assert_close(torch.as_tensor(f['geometry'],device=d),g)
                gen_seconds=float(f['seconds'])
            for j,L in enumerate(lens.tolist()):
                case=out/'cases'/f'{start+j:03d}_{mode}.json'
                saved=out/'motions'/f'{start+j:03d}_{mode}.npz'
                if case.exists() and saved.exists():
                    with np.load(saved) as f:
                        paired[(j,mode)]=(torch.as_tensor(f['before_world'],device=d),
                            torch.as_tensor(f['after_world'],device=d),st[j,:,:L])
                    continue
                latent=z[j:j+1,:,:L//4];geom=g[j].reshape(2,6);states=st[j,:,:L]
                torch.cuda.synchronize(d);t0=time.perf_counter()
                corrected,detail=refine(s,latent,geom,states)
                torch.cuda.synchronize(d);seconds=time.perf_counter()-t0
                with torch.no_grad():
                    ph0,w0=decode(s,latent);ph1,w1=decode(s,corrected)
                    w0=w0[0];w1=w1[0]
                    score0=torch.nn.functional.cosine_similarity(sem.encode_motion((ph0-s.mu)/s.sd,lens[j:j+1]),
                        sem.encode_text([batch[j]['caption']])).item()
                    score1=torch.nn.functional.cosine_similarity(sem.encode_motion((ph1-s.mu)/s.sd,lens[j:j+1]),
                        sem.encode_text([batch[j]['caption']])).item()
                    def met(w,score):
                        m=metrics(w,geom,states,scales)
                        m.update(episode_stats({'stick':__import__('research.oracle_root_velocity.probe',
                            fromlist=['components']).components(w[None],geom.reshape(1,12),states[None],
                            torch.tensor([L],device=d))['stick'],
                            'u':__import__('research.oracle_root_velocity.probe',
                            fromlist=['components']).components(w[None],geom.reshape(1,12),states[None],
                            torch.tensor([L],device=d))['u']}))
                        m.update(text_cosine=score,penetration_frequency=float(
                            ( __import__('models.foot_contact.geometry',fromlist=['support_point_positions'])
                              .support_point_positions(w[:,[7,8]].transpose(0,1),
                              w[:,[10,11]].transpose(0,1),geom)[...,1]<0).float().mean()))
                        return m
                    before=met(w0,score0);after=met(w1,score1)
                np.savez_compressed(saved,before_world=w0.cpu().numpy(),after_world=w1.cpu().numpy(),
                    before_latent=latent.cpu().numpy(),after_latent=corrected.cpu().numpy(),
                    states=states.cpu().numpy(),geometry=geom.cpu().numpy())
                write_json(case,dict(source=batch[j]['source'],caption=batch[j]['caption'],mode=mode,
                    moving=batch[j]['source'] in moving,seed=81000+start,
                    generation_batch_seconds=gen_seconds,correction_seconds=seconds,
                    before=before,after=after,correction=detail))
                paired[(j,mode)]=(w0,w1,states)
                print('case',start+j,mode,'alpha',detail['alpha'],flush=True)
        for j,L in enumerate(lens.tolist()):
            a0,a1,sa=paired[j,'prior'];b0,b1,sb=paired[j,'posterior'];geom=g[j].reshape(2,6)
            resp={}
            for label,x,y in [('before',a0,b0),('after',a1,b1)]:
                resp[label]=dict(grounding=direction(x,y,geom,sa,sb),
                    sliding=slide_direction(x,y,geom,sa,sb))
            write_json(out/'cases'/f'{start+j:03d}_response.json',
                dict(source=batch[j]['source'],**resp))
    print('complete',flush=True)
if __name__=='__main__':main()
