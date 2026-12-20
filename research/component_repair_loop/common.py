import sys,os,json,hashlib,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'research/component_validation_pipeline'))
import numpy as np
import torch
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('validation_common',ROOT/'research/component_validation_pipeline/common.py')
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
STORE=Path(os.environ.get('REPAIR_STORE','/disk3/jaehoon/component_repair_loop_20261220'))
DATA=baseline.DATA
dump=baseline.dump
sha=baseline.sha
def read(p):return json.loads(Path(p).read_text())
def device():
 d=torch.device(os.environ.get('REPAIR_DEVICE','cuda:0'))
 if d.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 torch.set_num_threads(2)
 return d
def ci(values):
 x=np.asarray(values,dtype=float);x=x[np.isfinite(x)]
 if not len(x):return dict(n=0,mean=None,ci95=None)
 rng=np.random.default_rng(2026122001)
 m=x[rng.integers(len(x),size=(2000,len(x)))].mean(1)
 return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(m,[.025,.975]).tolist())
