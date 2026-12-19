"""Adaptive localization of conditioning transmission and within-token ordering."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci
from models.foot_contact.inference import recover_world_joints

@torch.inference_mode()
def main():
 device=seed_device();z=dict(np.load(STORE/'plans_24.npz'));rows=panel(24);res=[]
 for which in ('P0','J3'):
  model,post,ae=models(device,which)
  for start in range(0,24,4):
   sl=slice(start,start+4);x=torch.tensor(z['x'][sl],device=device);l=torch.tensor(z['lengths'][sl],device=device)
   g=torch.tensor(z['geometry'][sl],device=device).reshape(-1,12);st=torch.tensor(z['states'][sl],device=device)
   caps=[r['caption'] for r in rows[sl]];txt=model.encode_text(caps)
   target=ae.encode(x).permute(0,2,1);b,nt,d=target.shape
   valid=torch.arange(nt,device=device)[None]<l[:,None]//4;pad=~valid
   inp=model.mask_latent.expand(b,nt,-1)
   rev=st.reshape(b,2,nt,4).flip(-1).reshape_as(st)
   left=st.clone();left[:,0]=torch.tensor(z['shifted'][sl],device=device)[:,0]
   modes={'correct':st,'within_token_reverse':rev,'left_shift':left,
          'shifted':torch.tensor(z['shifted'][sl],device=device)}
   for ti in (25,49):
    seed(SEED+start*100+ti);noise=torch.randn_like(target)
    times=torch.full((int(valid.sum()),),ti,device=device,dtype=torch.long)
    noisy=model.DiffMLPs.train_diffusion.q_sample(target[valid],times,noise=noise[valid])
    outputs={}
    for name,state in modes.items():
     layers=[];hooks=[]
     contact=model.contact_tokens(g,state,pad)
     layers.append(contact[1].clone())
     for block in model.MARTransformer:
      hooks.append(block.register_forward_hook(lambda mod,inp,out:layers.append(out.permute(1,0,2).clone())))
     hidden=model.forward(inp,txt,pad,contact=contact)
     for h in hooks:h.remove()
     pred=model.DiffMLPs.net(noisy,times,c=hidden[valid])
     lat=target.clone();lat[valid]=pred
     yy=ae.decode_for_valid_lengths(lat.permute(0,2,1),l//4)
     yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
     j=recover_world_joints(yy,l,torch.tensor(z['mean'],device=device),torch.tensor(z['std'],device=device))
     outputs[name]=(state,layers,hidden,pred,lat,j)
    base=outputs['correct']
    for name,(state,layers,hidden,pred,lat,j) in outputs.items():
     if name=='correct':continue
     for i in range(b):
      n=int(l[i]);nt1=n//4;changed=(state[i,:,:n]!=st[i,:,:n]).reshape(2,nt1,4).any(-1)
      layer_rms=[float((layers[0][i]-base[1][0][i]).square().mean().sqrt())]
      layer_rms += [float((a[i,:nt1]-bb[i,:nt1]).square().mean().sqrt()) for a,bb in zip(layers[1:],base[1][1:])]
      dh=(hidden[i,:nt1]-base[2][i,:nt1]).square().mean(-1)
      dl=(lat[i,:nt1]-base[4][i,:nt1]).square().mean(-1)
      changed_any=changed.any(0)
      dj=(j[i,:n]-base[5][i,:n]).square().sum(-1).sqrt()
      def av(v,mask):return float(v[mask].mean()) if mask.any() else None
      res.append(dict(source=start+i,model=which,t=ti,condition=name,layer_rms=layer_rms,
       hidden_changed_rms=av(dh.sqrt(),changed_any),hidden_unchanged_rms=av(dh.sqrt(),~changed_any),
       latent_changed_rms=av(dl.sqrt(),changed_any),latent_unchanged_rms=av(dl.sqrt(),~changed_any),
       left_foot_delta_m=float(dj[:,[7,10]].mean()),right_foot_delta_m=float(dj[:,[8,11]].mean()),
       upper_delta_m=float(dj[:,[12,13,14,16,17,18,19,20,21]].mean())))
 dump(STORE/'signal.json',res)
 print('signal complete',flush=True)
if __name__=='__main__':main()
