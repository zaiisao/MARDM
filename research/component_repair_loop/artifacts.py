"""Record server artifact hashes and training provenance without committing tensors."""
from common import *
import shutil
def main():
 logs=STORE/'logs';logs.mkdir(exist_ok=True)
 for name in ('repair_generator','repair_generator_fit','repair_generator_eval','repair_gen_reg',
              'repair_fit_diag','repair_geo_down','repair_geo_hist','repair_phase','repair_phase_eval',
              'repair_retime','repair_retime_eval','repair_local','repair_local_eval','repair_regression_tests',
              'repair_pair_diag','repair_pair_grad','repair_contrast','repair_contrast_diag','repair_positive','repair_shared','repair_shared_native'):
  p=Path('/tmp')/(name+'.log')
  if p.exists():shutil.copy2(p,logs/(name+'.log'))
 fits={}
 for name in ('geometry_fit','geometry_cov_fit','contact_fit','contact_lag_fit','contact_phase_fit',
              'sensor_fit','generator_fit','retimed_fit','paired_local_fit','contrast_fit','shared_noise_fit'):
  p=STORE/(name+'.json')
  if p.exists():fits[name]=read(p)
 dump(HERE/'manifests/fits.json',fits)
 screens={}
 for name in ('generator_train','generator_development','retimed_train','retimed_development','paired_local_train','paired_local_development'):
  p=STORE/(name+'_screen.json')
  if p.exists():
   rows=read(p);screens[name]=dict(total=len(rows),accepted=sum(bool(r['accepted']) for r in rows))
 dump(HERE/'manifests/screens.json',screens)
 files=[]
 for p in sorted(STORE.rglob('*')):
  if not p.is_file() or p.name=='pipeline_state.json' or p.suffix=='.tmp':continue
  files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
 inherited=read(ROOT/'research/component_validation_pipeline/manifests/checkpoint_manifest.json')
 dump(HERE/'manifests/artifacts.json',dict(server_root=str(STORE),files=files,
  inherited_checkpoint_manifest=inherited,checkpoint_hash_provenance='Inherited verified component-validation manifest; adapters hashed in this campaign.',
  data=dict(humanml3d=str(DATA),underpressure='/disk4/jaehoon/physmard_sensor_research/UnderPressure'),
  execution=dict(python='/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python',
   device='CUDA GPUs 0 and 2, exposed separately as cuda:0',seed_base=2026122001)))
if __name__=='__main__':main()
