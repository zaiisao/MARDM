"""Record server artifact hashes without copying large arrays into Git."""
from common import *
def main():
 names=['direct_plan_residual.pt','text_protected_plan.pt','temporal_plan.pt','event_plan.pt',
  'contextual_plan.pt','contact_context_residual.pt','contact_joint_residual.pt','contact_duration.pt',
  'contact_loading_readout.npz','contact_loading_chain.npy','physical_target_projected.pt',
  'physical_target_residual.pt','paired_local_train.npz','paired_local_development.npz',
  'contextual_native_train.npz','contextual_native_development.npz']
 out={}
 for name in names:
  p=STORE/name
  if p.exists():out[name]=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
 folder=STORE/'physical_target_chunks'
 if folder.exists():
  fs=sorted(folder.glob('*.pt'))
  # Only record completed target sets.
  n=len(np.load(STORE/'paired_local_train.npz')['indices'])
  if len(fs)==(n+15)//16:
   out['physical_target_chunks']=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in fs]
 dump(HERE/'manifests/continuation_artifacts.json',dict(artifacts=out,
  base_checkpoints='See manifests/checkpoints.json and previous provenance manifests.',
  devices='Native plan generation: CUDA GPU 0. Small sensor and physical-target diagnostics: CPU, two threads.'))
 print('recorded',len(out))
if __name__=='__main__':main()
