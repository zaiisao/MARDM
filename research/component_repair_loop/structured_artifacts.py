"""Hash the expanded native cache and fitted readout without copying binaries."""
from common import *

def main():
 files=[STORE/'native_structured_expanded_fit.pt',STORE/'native_head_physical_fit.pt',
  STORE/'native_head_fit.pt',STORE/'native_oracle_scale_prepared.pt',STORE/'native_oracle_scale_fit.pt']
 for folder in ('native_head_extra','native_head_capture_train','native_head_capture_calibration'):
  files.extend(sorted((STORE/folder).glob('*.pt')))
 out=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
 dump(HERE/'manifests/native_structured_artifacts.json',dict(artifacts=out,
  source_manifest='manifests/splits.json, train indices 304:688 plus 160:192 and 208:304',
  base_checkpoints='See component_validation_pipeline/manifests/checkpoints.json',
  scope='Cache and rejected/experimental readout artifacts. No checkpoint binaries are committed.'))
 print('hashed',len(out),flush=True)
if __name__=='__main__':main()
