from pathlib import Path
from research.direct_only_contact_conditioning_training.train import HERE,STORE,SOURCE_STORE,sha,dump

def main():
    paths=[*sorted(STORE.glob('projection_*.pt')),*sorted((STORE/'generation').glob('*.npz')),
           *sorted((STORE/'mar_only').glob('*.npz')),SOURCE_STORE/'paired_current.npz']
    dump(HERE/'artifact_manifest.json',dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in paths],
      baseline='Original step-10000 EMA and dual projection hashes are in the prior experiment manifests.',
      device='Host GPU 2 training and final native evaluation, GPU 0 reference and milestone evaluation'))
if __name__=='__main__':main()
