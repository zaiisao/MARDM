"""Generate one explicitly standing reference for synchronized videos."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_arm
from vg_common import *
@torch.no_grad()
def main():
 device=torch.device('cuda:0');torch.cuda.set_device(device)
 torch.cuda.set_per_process_memory_fraction(.38,device);torch.set_num_threads(2)
 model,post,ae,mean,std,names=init(device,False)
 name='011132';d=Path(DATA)/'HumanML3D'
 raw=np.load(d/'new_joint_vecs'/(name+'.npy')).astype('float32')[:,:67]
 n=min(196,len(raw)//4*4)
 x=torch.zeros(1,196,67,device=device);x[0,:n]=(torch.tensor(raw[:n],device=device)-mean)/std
 l=torch.tensor([n],device=device);caps=['man stands still without motion.']
 ankle,toe=motion_feet(x,l,mean,std);text=model.encode_text(caps)
 seed(SEED+500);g,s,*_=joint_posterior_terms(post,ankle,toe,l,text)
 root=Path(OUT)/'evaluation'
 for arm in ('P0','A','B','C','D'):
  load_arm(model,arm,'ema');seed(SEED+20000)
  priority=torch.rand(1,n//4,device=device)
  z=model.generate(caps,l//4,18,1.,geometry=g,contact_states=s[...,:n],initial_priorities=priority)
  y=ae.decode_for_valid_lengths(z,l//4)
  dest=root/arm/'standing_examples.npz'
  np.savez_compressed(dest,motion=y.cpu().numpy(),geometry=g.cpu().numpy(),states=s.cpu().numpy(),
    lengths=l.cpu().numpy(),ids=np.array([name]),mean=mean.cpu().numpy(),std=std.cpu().numpy())
  print(dest,flush=True)
if __name__=='__main__':main()
