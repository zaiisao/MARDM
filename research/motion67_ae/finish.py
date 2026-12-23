"""Wait for the already-running matched checkpoints, then evaluate and summarize."""
import os,sys,time,subprocess,zipfile,json
from pathlib import Path
from common import BASE
ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'research/motion67_ae/results'
N=BASE/'native_trainonly/run/native'
S=Path('/home/sogang/.tmp/motion67-ae/research/motion67_ae/results')
ENV=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(ROOT))
def run(script,*args):
 print('RUN',script,*args,flush=True)
 subprocess.run([sys.executable,'-u',str(ROOT/'research/motion67_ae'/script),*map(str,args)],cwd=ROOT,env=ENV,check=True)
def ready(f):
 try:return f.exists() and zipfile.is_zipfile(f)
 except OSError:return False
def wait(f):
 while not ready(f):time.sleep(10)
def main():
 nr=R/'trainonly';nr.mkdir(exist_ok=True)
 for step in [1000,2000,5000,10000]:
  wait(N/f'ae_step{step:05d}.pt')
  run('evaluate.py','--arms','native','--steps',step,'--device','cuda:1','--out',nr)
  run('movement.py','--arms','native','--steps',step,'--device','cuda:1','--out',nr)
 wait(S/'motion67/ae_step10000.pt')
 run('archive.py')
 run('evaluate.py','--arms','motion67','--steps',10000,'--device','cuda:1','--out',R)
 run('movement.py','--arms','motion67','--steps',10000,'--device','cuda:1','--out',R)
 for arm in ['native','motion67']:
  run('decoder_probe.py','--arm',arm,'--device','cuda:1','--out',R/f'decoder_{arm}_final_fp64.json')
 run('summarize.py','--dir',R,'--native-dir',nr,'--steps',1000,2000,5000,10000,'--out',R/'summary_final.json')
 run('plot.py','--summary',R/'summary_final.json','--out',R/'comparison.png')
 # Explicit names avoid ambiguity in the compact summary.
 print('FINISHED',flush=True)
if __name__=='__main__':main()
