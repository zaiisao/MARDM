"""Matched generator-gradient calibration and checkpoint diagnostics for PIDM B."""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_physmard import load_generator, motion_feet, _gradient_vector, _gradient_norm, _gradient_cosine
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.joint_objective import joint_posterior_terms
from utils.datasets import Text2MotionDataset

TIMESTEPS = (0, 4, 9, 19, 24, 29, 39, 44, 49)
def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--coefficient', type=float)
    p.add_argument('--device', default='cuda:0')
    a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text()); device=torch.device(a.device)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    seed(cfg['seed'])
    data=Path(cfg['dataset_dir'])/'HumanML3D'
    mn=np.load(data/'Mean.npy').astype('float32'); sd=np.load(data/'Std.npy').astype('float32')
    mean=torch.tensor(mn,device=device); std=torch.tensor(sd,device=device)
    ds=Text2MotionDataset(mn,sd,str(data/'train.txt'),'t2m',str(data/'new_joint_vecs'),
                          str(data/'texts'),4,196,20,evaluation=False)
    loader=DataLoader(ds,batch_size=cfg['batch_size'],shuffle=True,drop_last=True,num_workers=0,
                      generator=torch.Generator().manual_seed(cfg['seed']))
    ae=AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(cfg['ae_checkpoint'],map_location='cpu',weights_only=False)['ae'])
    ae.to(device).eval().requires_grad_(False)
    model=physmard_manuscript(ae_dim=ae.output_emb_width,cond_mode='text',prediction='xstart',
                             use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local').to(device)
    p0=load_generator(model,cfg['base_checkpoint'],cfg['p0_checkpoint'])
    posterior=P3PosteriorConditioner(cfg['p3_checkpoint'],cfg['p3_config'],device).posterior
    names=set(p0['metadata']['trainable_names'])
    for n,v in model.named_parameters(): v.requires_grad_(n in names)
    model.train()
    parameters=[v for v in model.parameters() if v.requires_grad]
    rows=[]; batches=[]
    for b,(captions,motion,lengths) in enumerate(loader):
        if b==4: break
        motion=motion.to(device).float(); lengths=lengths.to(device).long()
        seed(cfg['seed']+1000+b)
        with torch.no_grad():
            latent=ae.encode(motion); text=model.encode_text(captions)
            ankle,toe=motion_feet(motion,lengths,mean,std)
            geom,states,*_=joint_posterior_terms(posterior,ankle,toe,lengths,text)
            noise=torch.randn_like(latent)
        batches.append((captions,lengths,latent,geom,states,noise))
    if a.checkpoint:
        ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model']); posterior.load_state_dict(ck['posterior']); del ck
    def measure(coef, times, phase):
        for b,(captions,lengths,latent,geom,states,noise) in enumerate(batches):
            for k in times:
                seed(cfg['seed']+2000+b)
                _,_,A,_=model.forward_loss(latent,captions,lengths//4,
                    decoder=None,geometry=geom,contact_states=states,return_terms=True)
                seq=torch.full((len(lengths),),k,device=device,dtype=torch.long)
                seed(cfg['seed']+3000+b)
                model.physical_variance='pidm'; model.c_pidm=coef
                _,B,metrics,_=model.differentiable_physics_proxy(latent,captions,lengths//4,
                    decoder=lambda z:ae.decode_for_valid_lengths(z,lengths//4),mean=mean,std=std,
                    geometry=geom,contact_states=states,contact_calibration=posterior.scales(),
                    sequence_t=seq,noise=noise)
                ag=_gradient_vector(A,parameters); bg=_gradient_vector(B,parameters)
                an=_gradient_norm(ag); bn=_gradient_norm(bg)
                comp={}
                for name in ('height','pitch','velocity'):
                    cg=_gradient_vector(metrics['contact_'+name+'_nll_graph'],parameters)
                    comp[name]={'norm':_gradient_norm(cg),'cosine_A':_gradient_cosine(ag,cg)}
                sigma=float(model.physics_variance(seq,device,torch.float32)[0])
                rows.append(dict(batch=b,timestep=k,phase=phase,coefficient=coef,
                    sigma=sigma,A=float(A.detach()),B=float(B.detach()),A_norm=an,B_norm=bn,
                    ratio=bn/an if an else None,cosine=_gradient_cosine(ag,bg),components=comp))
                del ag,bg,A,B,metrics
    measure(1.,TIMESTEPS,'calibration')
    ratios=np.array([r['ratio'] for r in rows],dtype=float)
    if not np.isfinite(ratios).all() or (ratios<=0).any(): raise RuntimeError('invalid gradient ratios')
    median=float(np.median(ratios)); maximum=float(ratios.max())
    candidates={'median':0.075/median,'maximum':0.20/maximum}
    selected=min(candidates,key=candidates.get)
    coef=a.coefficient if a.coefficient is not None else candidates[selected]
    measure(coef,(0,24,49),'direct_verification')
    result=dict(checkpoint=a.checkpoint,device=torch.cuda.get_device_name(device),timesteps=TIMESTEPS,
                parameter_count=sum(p.numel() for p in parameters),batches=4,
                candidates=candidates,criterion=selected,calibrated_coefficient=candidates[selected],
                applied_coefficient=coef,median_ratio_c1=median,max_ratio_c1=maximum,records=rows)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    for b in range(4):
        r=[x for x in rows if x['batch']==b and x['phase']=='calibration']
        ax.plot([x['timestep'] for x in r],[x['ratio'] for x in r],alpha=.7,label=f'batch {b}')
    ax.set(xlabel='Timestep',ylabel='B/A gradient norm at c=1',yscale='log');ax.legend()
    fig.tight_layout();fig.savefig(out.with_suffix('.png'));plt.close(fig)
if __name__=='__main__': main()
