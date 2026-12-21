"""Matched native generation on the pinned 48-source panel."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import torch
from physmard_direct_profile import ROOT, sha256
from utils.motion_process import recover_from_ric

sys.path.insert(0, str(ROOT / 'verification/direct_consolidation'))
from archived_metrics import metrics, plans, direction, slide_direction

PANEL = ROOT / 'verification/direct_consolidation/panel_manifest.json'
ARCHIVE = Path('/disk1/jaehoon/direct_only_contact_training_20261222/generation')
SEM = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')

def load_semantic(device):
    if sha256(SEM) != 'c3568681166d7d50510700167fb6fa926081a3789047a3bca34ce4fdb2136a87':
        raise RuntimeError('semantic evaluator mismatch')
    from utils.evaluators import MotionCLIP
    model = MotionCLIP(67).to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(SEM,map_location='cpu',weights_only=False)['contrast_model'])
    return model

@torch.no_grad()
def evaluate(model, ae, teacher, embeddings, mu, sd, semantic, device, out, artifact_dir):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True,exist_ok=True)
    rows = json.loads(PANEL.read_text())['rows']
    scales = {k:float(v) for k,v in teacher.scales().items()}
    results, manifests = [], []
    was = model.training
    model.eval()
    with torch.random.fork_rng(devices=[device.index or 0]):
        for start in range(0,len(rows),4):
            batch=rows[start:start+4]
            path=ARCHIVE/f'step_02000_{start:03d}.npz'
            with np.load(path) as f:
                lens=torch.as_tensor(f['lengths'],device=device).long()
                states=torch.as_tensor(f['states'],device=device).long()
            lengths=lens//4
            geom=teacher.smpl_mean.reshape(1,12).expand(len(batch),-1)
            txt=embeddings[[r['entry'][1] for r in batch]].to(device,dtype=torch.float32)
            variants=plans(states,lens)
            worlds={}
            for mode,plan in variants.items():
                torch.manual_seed(81000+start)
                torch.cuda.manual_seed_all(81000+start)
                pri=torch.rand(len(batch),int(lengths.max()),device=device)
                z=model.generate(txt,lengths,18,1.,geometry=geom,contact_states=plan,initial_priorities=pri)
                decoded=ae.decode_for_valid_lengths(z,lengths)
                world=recover_from_ric(decoded*sd+mu,22)
                worlds[mode]=world
                scores=torch.nn.functional.cosine_similarity(semantic.encode_motion(decoded,lens),
                    semantic.encode_text([r['caption'] for r in batch])).tolist()
                for j,L in enumerate(lens.tolist()):
                    row=metrics(world[j,:L],geom[j],plan[j,:,:L],scales)
                    row.update(source=batch[j]['source'],mode=mode,text_cosine=scores[j])
                    results.append(row)
            for j,L in enumerate(lens.tolist()):
                resp={}
                for mode in ('shifted','side_swapped','slide_swapped'):
                    fn=slide_direction if mode=='slide_swapped' else direction
                    resp[mode]=fn(worlds['correct'][j,:L],worlds[mode][j,:L],geom[j],
                                  states[j,:,:L],variants[mode][j,:,:L])
                results.append(dict(source=batch[j]['source'],mode='response',**resp))
            # Deterministic representative batch, retained outside Git for rendering.
            if start==0:
                np.savez_compressed(artifact_dir/'examples.npz',lengths=lens.cpu().numpy(),
                    states=states.cpu().numpy(),sources=np.array([r['source'] for r in batch]),
                    **{k:v.cpu().numpy() for k,v in worlds.items()})
            manifests.append(dict(start=start,archive=str(path),sha256=sha256(path),seed=81000+start))
    model.train(was)
    model.clip_model.eval()
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp')
    with gzip.open(tmp,'wt') as f:json.dump(dict(rows=results,inputs=manifests,device=str(device),cfg=1.,mar=18),f,allow_nan=False)
    tmp.replace(out)
