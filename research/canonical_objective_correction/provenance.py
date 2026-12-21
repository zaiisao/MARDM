"""Record source mapping, calibration component ratios and pinned checkpoint hashes."""
import argparse,hashlib,json
from pathlib import Path
from physmard_direct_profile import ARTIFACTS,sha256
from research.canonical_physics_continuation.evaluate import PANEL
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-checkpoints',action='store_true');a=p.parse_args()
    old=json.loads((ROOT/'research/reconstruction_motion_preservation_diagnostic/manifest.json').read_text())
    panel=json.loads(PANEL.read_text())['rows']
    cal=json.loads((OUT/'calibration_weighted.json').read_text())
    coef=json.loads((OUT/'calibration.json').read_text())['coefficient']
    rows=[]
    for r in cal['rows']:
        n=r['gradient_norms']
        rows.append(dict(batch_index=r['batch_index'],timesteps=r['timesteps'],
            weighted_component_to_reconstruction={k:coef*n[k]/n['reconstruction']
              for k in ('height','pitch','velocity','penetration','physical')},
            negative_gradient_movement_derivatives=r['negative_gradient_movement_derivatives'],
            predicted_adamw_movement_delta=r['fresh_adamw_movement_delta'],
            adamw_clip_scale=r['adamw_clip_scale']))
    (OUT/'calibration_analysis.json').write_text(json.dumps(rows,indent=2)+'\n')
    manifest=dict(base_commit=old['base_commit'],panel_path=str(PANEL.relative_to(ROOT)),
        panel_sha256=sha256(PANEL),sources=[dict(index=i,source=r['source']) for i,r in enumerate(panel)],
        checkpoint_manifest=old['checkpoint_manifest'],milestones=old['checkpoints'],
        frozen_artifacts=old['frozen_artifacts'],inputs=old['inputs'],coefficient=coef,
        calibration_sha256=sha256(OUT/'calibration.json'),device='CUDA RTX A6000, GPU 0 and 2',
        optimizer_steps=0)
    if a.verify_checkpoints:
        for item in old['checkpoints']:
            assert sha256(item['path'])==item['sha256'],item['path']
        for item in old['frozen_artifacts'].values():
            assert sha256(item['path'])==item['sha256'],item['path']
        manifest['checkpoint_hashes_verified']=True
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
