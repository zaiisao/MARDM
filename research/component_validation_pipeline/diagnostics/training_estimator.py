"""Exact production full-mask physical proxy and native corrupted-context reconstruction estimator."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from models.MARDM import sample_training_mask
from models.nelbo import continuous_token_vlb
from utils.train_utils import lengths_to_mask,get_mask_subset_prob
from physical import save_observations

@torch.inference_mode()
def main():
 device=seed_device();z=dict(np.load(STORE/'plans_24.npz'));rows=panel(24)
 sc=json.loads((STORE/'scales_24.json').read_text());res=[]
 for which in ('P0','J3'):
  model,post,ae=models(device,which);model.physics_ddim_steps=0
  model.train();model.clip_model.eval()
  diff=model.DiffMLPs.train_diffusion
  for start in range(0,24,4):
   sl=slice(start,start+4);x=torch.tensor(z['x'][sl],device=device);l=torch.tensor(z['lengths'][sl],device=device)
   g=torch.tensor(z['geometry'][sl],device=device).reshape(-1,12);s=torch.tensor(z['states'][sl],device=device)
   caps=[r['caption'] for r in rows[sl]];latent=ae.encode(x);b,_,nt=latent.shape
   target=latent.permute(0,2,1);valid=lengths_to_mask(l//4,nt)
   for draw in range(2):
    seed(SEED+start*100+draw)
    _,mask=sample_training_mask(l//4,nt,non_pad_mask=valid)
    random_mask=get_mask_subset_prob(mask,.1)
    masked=get_mask_subset_prob(mask&~random_mask,.88)
    noise_lat=torch.randn_like(target)
    inp=torch.where(valid[...,None],target,torch.zeros_like(target))
    inp=torch.where(random_mask[...,None],noise_lat,inp)
    inp=torch.where(masked[...,None],model.mask_latent.expand(b,nt,-1),inp)
    txt=model.encode_text(caps)
    ti=torch.randint(diff.num_timesteps,(int(mask.sum()),),device=device)
    noise=torch.randn_like(target[mask]);noisy=diff.q_sample(target[mask],ti,noise=noise)
    ids=mask.nonzero()[:,0]
    for mode,key in [('correct','states'),('shifted','shifted')]:
     st=torch.tensor(z[key][sl],device=device)
     contact=model.contact_tokens(g,st,~valid)
     seed(SEED+start*100+draw+70000)
     hid=model.forward(inp,txt,~valid,contact=contact)
     pred=model.DiffMLPs.net(noisy,ti,c=hid[mask])
     mse=(pred-target[mask]).square().mean(-1)
     vlb=continuous_token_vlb(target[mask],noisy,pred,ti,diff)
     for i in range(b):
      for lo,hi in ((0,49),(0,9),(10,24),(25,39),(40,49)):
       ix=(ids==i)&(ti>=lo)&(ti<=hi)
       if ix.any():
        res.append(dict(model=which,source=start+i,draw=draw,condition=mode,lo=lo,hi=hi,
          tokens=int(ix.sum()),native_mse=float(mse[ix].mean()),vlb_sum_per_token=float(vlb[ix].mean()),
          endpoint_n=int((ix&(ti==0)).sum()),endpoint_nll=float(vlb[ix&(ti==0)].mean()) if (ix&(ti==0)).any() else None,
          reverse_kl=float(vlb[ix&(ti>0)].mean()) if (ix&(ti>0)).any() else None))
    # The actual production physics estimator uses one timestep per sequence and a full mask.
    seed(SEED+start*100+draw+50000)
    seqt=torch.randint(diff.num_timesteps,(b,),device=device);eps=torch.randn_like(target)
    for mode,key in [('correct','states'),('shifted','shifted')]:
     st=torch.tensor(z[key][sl],device=device)
     seed(SEED+start*100+draw+80000)
     pred,nll,metrics,_=model.differentiable_physics_proxy(latent,caps,l//4,decoder=ae.decode,
      mean=torch.tensor(z['mean'],device=device),std=torch.tensor(z['std'],device=device),geometry=g,
      contact_states=st,contact_calibration=sc,sequence_t=seqt,noise=eps)
     for i in range(b):
      res.append(dict(model=which,source=start+i,draw=draw,condition=mode,physics_t=int(seqt[i]),
       height_nll=float(metrics['contact_height_nll_per_sequence_graph'][i]),
       pitch_nll=float(metrics['contact_pitch_nll_per_sequence_graph'][i]),
       velocity_nll=float(metrics['contact_velocity_nll_per_sequence_graph'][i])))
     if mode=='correct':
      path=STORE/f'proxy_{which}_d{draw}_{start:03d}.npz'
      save_observations(path,pred.cpu(),l.cpu(),torch.tensor(z['mean']),torch.tensor(z['std']),g.cpu(),
       st.cpu(),sc,np.arange(start,start+b))
   print('proxy',which,start+b,flush=True)
 dump(STORE/'training_estimator.json',res)
 dump(STORE/'training_estimator_complete.json',dict(native='Production mask distribution, random replacement, masked replacement, text dropout and uniform per-token timesteps; two draws.',
  physics='Production full-mask DDIM estimator, reduced steps 0, uniform per-sequence timestep; constant variance, sequence-summed NLL. Frozen EMA parameters with training-mode dropout, matched dropout draws, no updates.'))
if __name__=='__main__':main()
