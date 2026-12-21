"""Read-only access to the pinned canonical panel and checkpoint states."""
import json
from pathlib import Path
import numpy as np
import torch
from physmard_direct_profile import ROOT,load_profile,generator_trainable_names
from research.physics_ready_contract.adapter import Adapter,DATA
from research.physics_ready_contract.calibrate import CACHE
from research.canonical_physics_continuation.train import STORE,native,physical
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE

OUT=Path(__file__).resolve().parent
VARIANTS=('00000_raw','00100_raw','00100_ema','00250_raw','00250_ema')
LAM=8.147538346047993e-8

class Context:
    def __init__(self,device):
        self.d=torch.device(device);torch.cuda.set_device(self.d);torch.set_num_threads(2)
        self.m,self.ae,self.teacher,_=load_profile(device=self.d)
        self.m.encode_text=lambda x:x
        self.names=generator_trainable_names(self.m)
        self.named=[(n,p) for n,p in self.m.named_parameters() if n in set(self.names)]
        self.params=[p for n,p in self.named]
        for p in self.params:p.requires_grad_(True)
        va=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
        self.emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
        self.mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=self.d,dtype=torch.float32)
        self.sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=self.d,dtype=torch.float32)
        self.adapter=Adapter(va,self.emb,self.teacher,self.ae,self.mu,self.sd,self.d)
        self.panel=json.loads(PANEL.read_text())['rows']
        self.m.eval()
    @torch.no_grad()
    def load(self,variant):
        step,kind=variant.split('_')
        ck=torch.load(str(STORE/f'milestone_{step}.pt'),map_location='cpu',weights_only=False,mmap=True)
        if ck['names']!=list(self.names):raise RuntimeError('parameter policy mismatch')
        for p,v in zip(self.params,ck[kind]):p.copy_(v)
        return ck
    def batch(self,i):
        row=self.panel[i]
        b=list(self.adapter.batch([row['entry']],seed_value=90017))
        start=(i//4)*4
        with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as f:
            st=torch.as_tensor(f['states'][i-start:i-start+1],device=self.d).long()
        b[4]=st[:,:,:int(b[6][0])]
        return tuple(b)
