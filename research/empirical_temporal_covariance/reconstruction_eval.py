"""Read-only native VLB on the same held-out sources, with matched random draws."""
import argparse,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from models.MARDM import MARDM
import models.nelbo as nelbo
from physmard_direct_profile import sha256
from research.upstream_aligned_continuation.run import Setup,load_semantic,CACHE,DATA,write
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=torch.device(a.device);s=Setup(d,0.);s.mode()
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    rows=json.loads(PANEL.read_text())['rows'];batches=[]
    for start in range(0,len(rows),4):
        batch=rows[start:start+4]
        with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as f:
            lens=torch.as_tensor(f['lengths'],device=d).long()
            st=torch.as_tensor(f['states'],device=d).long()
        st=F.pad(st,(0,196-st.shape[-1]))
        raw=torch.zeros(len(batch),196,67,device=d)
        for j,(row,L) in enumerate(zip(batch,lens.tolist())):
            i,c,lo,hi=row['entry'];mid=str(val['motions'][i]['mid'])
            assert str(val['motions'][i]['src'])==row['source']
            x=np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[lo:lo+L,:67].astype('float32')
            assert len(x)==L
            raw[j,:L]=torch.from_numpy(x).to(d)
        valid=torch.arange(196,device=d)[None]<lens[:,None]
        z=s.ae.encode(torch.where(valid[...,None],(raw-s.mu)/s.sd,0.))
        txt=s.emb[[r['entry'][1] for r in batch]].to(d,dtype=torch.float32)
        g=s.teacher.smpl_mean.reshape(1,12).expand(len(batch),-1)
        batches.append((start,batch,z,lens//4,txt,g,st))
    paths={
      'reconstruction':Path('/disk1/jaehoon/derived_reconstruction_control_20261222/step_00025.pt'),
      'original':Path('/disk1/jaehoon/derived_nll_25_20261222/step_00025.pt'),
      'previous':Path('/disk1/jaehoon/correlated_sticking_20261222/step_00025.pt'),
      'empirical':a.run/'step_00025.pt'}
    original=[p.detach().cpu().clone() for p in s.params]
    result={};reducer=nelbo.reduce_sequence_vlb
    for name,path in [('initial',None),*paths.items()]:
        ck=torch.load(path,map_location='cpu',weights_only=False) if path else None
        if ck is not None:assert list(ck['names'])==list(s.names)
        for kind in (('raw','ema') if ck else ('raw',)):
            for p0,base,v in zip(s.params,original,ck[kind] if ck else original):p0.copy_(v)
            vals=[]
            for start,batch,z,l,txt,g,st in batches:
                per=[]
                def capture(*args,**kw):
                    loss,seq=reducer(*args,**kw);per.append(seq.detach());return loss,seq
                with torch.random.fork_rng(devices=[d.index]),patch.object(nelbo,'reduce_sequence_vlb',side_effect=capture):
                    torch.manual_seed(92000+start);torch.cuda.manual_seed_all(92000+start)
                    native,pred,mask,valid,vlb=MARDM.forward_loss(s.m,z,txt,l,geometry=g,
                        contact_states=st,return_prediction=True,return_vlb=True)
                assert len(per)==1
                # MSE is a token/feature mean on the selected native mask.
                err=(pred-z[None]).square().mean(2).mean(0)
                mse=(err*mask).sum(1)/mask.sum(1).clamp_min(1)
                for j,row in enumerate(batch):
                    vals.append(dict(source=row['source'],vlb=float(per[0][j]),native_mse=float(mse[j])))
            result[name+'_'+kind]=vals
        del ck
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
