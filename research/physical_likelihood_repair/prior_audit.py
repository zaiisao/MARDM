"""Captioned HumanML3D validation prior audit. No UnderPressure captions are synthesized."""
import json
from pathlib import Path
import numpy as np
import torch
import clip
from research.fixed_geometry_contact.train_and_eval_abc import load_split_dataset, make_batch, CKPT_DIR, SEEDS
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from models.foot_contact.prior import ContactMarkovPrior
from models.foot_contact.likelihood import PhysicalObservationLikelihood

def logz(init,edge,f,e,lengths):
    alpha=init+f[:,0]
    for i in range(1,f.shape[1]):
        updated=np.logaddexp.reduce(alpha[:,:,None]+edge[:,i-1]+e[:,i-1],axis=1)+f[:,i]
        alpha=np.where((lengths>i)[:,None],updated,alpha)
    return np.logaddexp.reduce(alpha,axis=-1)

@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0'
    clip_model,_=clip.load('ViT-B/32',device=d,jit=False);clip_model.eval()
    ds=load_split_dataset('val.txt',128,clip_model,d)
    del clip_model
    geom=load_smpl_buffers()[0].to(d)
    perm=np.random.default_rng(20261220).permutation(len(ds['lens']))
    result={}
    for seed in SEEDS:
        sd=torch.load(CKPT_DIR/f'C_det_smpl_mean_seed{seed}.pt',map_location='cpu',weights_only=False)['state_dict']
        prior=ContactMarkovPrior().to(d).eval()
        prior.load_state_dict({k.removeprefix('contact_prior.'):v for k,v in sd.items() if k.startswith('contact_prior.')})
        lik=PhysicalObservationLikelihood().to(d).eval()
        lik.load_state_dict({k:v for k,v in sd.items() if k in dict(lik.named_parameters())})
        scores={k:[] for k in ('learned','shuffled_text','uniform7','uniform_region')}
        for start in range(0,len(perm),16):
            ids=list(range(start,min(start+16,len(perm))))
            a,z,l,s,txt=make_batch(ds,ids,d);g=geom[s]
            f,e=lik.compatibility(a,z,g,l)
            for name,text in [('learned',txt),('shuffled_text',ds['text'][perm[ids]].to(d))]:
                ini,tr=prior(text,g,s,a.shape[1])
                zz=logz(ini.double().cpu().numpy(),tr.double().cpu().numpy(),f.double().cpu().numpy(),
                        e.double().cpu().numpy(),l.cpu().numpy())
                scores[name].extend((zz/l.cpu().numpy()).tolist())
            for name,q in [('uniform7',np.ones(7)/7),('uniform_region',np.array([1/3,1/6,1/6,1/12,1/12,1/12,1/12]))]:
                b,t=a.shape[:2];ini=np.broadcast_to(np.log(q),(b,7));tr=np.broadcast_to(np.log(q),(b,t-1,7,7))
                zz=logz(ini,tr,f.double().cpu().numpy(),e.double().cpu().numpy(),l.cpu().numpy())
                scores[name].extend((zz/l.cpu().numpy()).tolist())
        result[str(seed)]={k:float(np.mean(v)) for k,v in scores.items()}
        result[str(seed)]['learned_minus_shuffled']=float(np.mean(np.array(scores['learned'])-scores['shuffled_text']))
    out=dict(n_feet=len(perm),scope='HumanML3D val, same fixed C likelihood; mean log partition per foot-frame, not independent contact accuracy. Shuffling is across feet and may retain mirrored captions.',seeds=result)
    Path(__file__).with_name('results').joinpath('humanml_prior.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
