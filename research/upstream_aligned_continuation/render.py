"""Render already-saved matched native-generation examples; no model execution."""
import json
from pathlib import Path
import numpy as np
from physmard_direct_profile import sha256
from research.upstream_aligned_continuation.run import STORE,OUT
from research.canonical_corrected_training.animations import render

def main():
    base=STORE/'00000_raw_vis'/'examples.npz'
    if not base.exists():raise FileNotFoundError(base)
    dest=STORE/'animations';dest.mkdir(exist_ok=True)
    manifest=[]
    with np.load(base) as b:
        for path in sorted(STORE.glob('*_vis/examples.npz')):
            if not path.parent.name[:5].isdigit():continue
            if path==base:continue
            tag=path.parent.name.removesuffix('_vis')
            with np.load(path) as c:
                assert np.array_equal(b['sources'],c['sources'])
                for j,source in enumerate(c['sources']):
                    L=int(c['lengths'][j])
                    assert L==int(b['lengths'][j])
                    out=dest/f'{tag}_{source}.gif'
                    if not out.exists():
                        render([b['correct'][j,:L],c['correct'][j,:L]],c['states'][j,:,:L],str(source),out)
                    manifest.append(dict(checkpoint=tag,source=str(source),path=str(out),sha256=sha256(out)))
    (OUT/'animations.json').write_text(json.dumps(dict(
        baseline='00000_raw',selection='first four fixed panel sources from saved native-generation batches',
        artifacts=manifest),indent=2)+'\n')
if __name__=='__main__':main()
