#!/usr/bin/env python3
"""Run from either MARDM worktree; no optimizer or checkpoint writes."""
import argparse, json, math, random, sys, inspect
from pathlib import Path
from contextlib import contextmanager
from itertools import combinations

sys.path.insert(0, str(Path.cwd()))
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_physmard import (load_generator, motion_feet, AE_models,
    physmard_manuscript, P3PosteriorConditioner, joint_parameter_groups,
    set_joint_trainability, Text2MotionDataset)

try:
    from models.joint_objective import joint_posterior_terms
except ImportError:
    # 06-physmard predates the shared helper. Mirror that branch's training
    # pathway, including its original mean-over-feet reductions.
    from models.foot_contact.chain import chain_log_partition_forward, ffbs_sample
    from models.foot_contact.geometry_distributions import full_covariance_kl

    def joint_posterior_terms(posterior, ankle, toe, lengths, text):
        batch, frames = lengths.shape[0], ankle.shape[1]
        sides = torch.arange(2, device=ankle.device).repeat(batch)
        flat_lengths = lengths[:, None].expand(-1, 2).reshape(-1)
        flat_text = text.repeat_interleave(2, dim=0)
        q_mu, q_chol = posterior.geometry_encoder(ankle, toe, flat_lengths, sides)
        eps = torch.randn_like(q_mu)
        geometry = q_mu + (q_chol @ eps.unsqueeze(-1)).squeeze(-1)
        p_mu, p_chol = posterior.geometry_population(flat_text, sides)
        kl = full_covariance_kl(q_mu, q_chol, p_mu, p_chol)
        frame, obs = posterior.compatibility(ankle, toe, geometry, flat_lengths)
        init, trans = posterior.contact_prior(flat_text, geometry, sides, frames)
        with torch.no_grad():
            paths = ffbs_sample(init.detach(), frame.detach(),
                                (trans + obs).detach(), flat_lengths, 1)[0]
        neglogz = -chain_log_partition_forward(
            init, frame, trans + obs, flat_lengths).mean()
        kl_floor = torch.relu(kl - 0.1).mean()
        return (geometry.reshape(batch, 12), paths.reshape(batch, 2, frames),
                neglogz, kl_floor, {})


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@contextmanager
def fixed_timesteps(t, T):
    # Restrict interception to the two verified diffusion timestep call sites.
    original = torch.randint
    hits = {'A': 0, 'B': 0}
    def randint(*args, **kwargs):
        out = original(*args, **kwargs)
        frame = sys._getframe(1)
        filename = Path(frame.f_code.co_filename).name
        high = args[1] if len(args) >= 3 else (args[0] if args else kwargs.get('high'))
        if high == T and filename in ('DiffMLPs.py', 'PhysMARD.py'):
            key = 'A' if filename == 'DiffMLPs.py' else 'B'
            hits[key] += 1
            return torch.full_like(out, t)
        return out
    torch.randint = randint
    try:
        yield hits
    finally:
        torch.randint = original


def stats(grads, groups):
    result = {}
    for group, ids in groups.items():
        norms = {}
        for term, gs in grads.items():
            squares = [gs[i].detach().double().square().sum().item() for i in ids if gs[i] is not None]
            norms[term] = math.sqrt(sum(squares))
        cosines = {}
        for a,b in combinations(grads, 2):
            dot = sum((grads[a][i].detach().double()*grads[b][i].detach().double()).sum().item()
                      for i in ids if grads[a][i] is not None and grads[b][i] is not None)
            denom = norms[a]*norms[b]
            cosines[a+':'+b] = dot/denom if denom else None
        result[group] = {'norms': norms, 'cosines': cosines,
            'connected_parameters': {k:sum(gs[i] is not None for i in ids) for k,gs in grads.items()},
            'ratios': {a+'/'+b:norms[a]/norms[b] if norms[b] else None
                       for a,b in [('B','A'),('B','-C'),('B','D'),('A','-C')]}}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset-dir','base-checkpoint','p0-checkpoint','p3-checkpoint','ae-checkpoint','output','label'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--p3-config',default='configs/physmard_p3_scheme2_adaptation.json')
    p.add_argument('--checkpoint',help='Optional J3 raw checkpoint; omit for common initialization')
    p.add_argument('--device',default='cuda:0'); p.add_argument('--seed',type=int,default=2026121601)
    p.add_argument('--batch-size',type=int,default=4); p.add_argument('--batches',type=int,default=4)
    p.add_argument('--timesteps',type=int,nargs='+',default=[0,4,9,19,29,39,49])
    args=p.parse_args(); device=torch.device(args.device); seed_all(args.seed)
    data=Path(args.dataset_dir)/'HumanML3D'
    mean_np=np.load(data/'Mean.npy').astype(np.float32); std_np=np.load(data/'Std.npy').astype(np.float32)
    mean=torch.tensor(mean_np,device=device); std=torch.tensor(std_np,device=device)
    ds=Text2MotionDataset(mean_np,std_np,str(data/'train.txt'),'t2m',str(data/'new_joint_vecs'),str(data/'texts'),4,196,20,evaluation=False)
    ae=AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(args.ae_checkpoint,map_location='cpu',weights_only=False)['ae'],strict=True)
    ae.to(device).eval().requires_grad_(False)
    model=physmard_manuscript(ae_dim=ae.output_emb_width,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local').to(device)
    p0=load_generator(model,args.base_checkpoint,args.p0_checkpoint)
    conditioner=P3PosteriorConditioner(args.p3_checkpoint,args.p3_config,device)
    posterior=conditioner.posterior
    metadata = p0.get('metadata', {})
    if 'trainable_names' not in metadata:
        # The 06-physmard loader returns the base checkpoint; read P0 metadata
        # from its already-specified checkpoint for the frozen/trainable mask.
        p0_metadata = torch.load(args.p0_checkpoint, map_location='cpu', weights_only=False)
        metadata = p0_metadata.get('metadata', {})
        del p0_metadata
    names=metadata['trainable_names']
    if args.checkpoint:
        ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        delta=ck.get('model_trainable',ck.get('raw_contact'))
        if delta is None or set(delta)!=set(names):
            raise RuntimeError('Unexpected checkpoint delta keys; inspect checkpoint loader')
        model.load_state_dict(delta,strict=False)
        posterior.load_state_dict(ck['posterior'],strict=True)
        del ck,delta
    set_joint_trainability(model,posterior,'J3',names)
    # Keep training-mode behavior as in the training entry point.
    grouped={'generator':[v for v in model.parameters() if v.requires_grad],**joint_parameter_groups(posterior)}
    params=[]; index={}; groups={}
    for group, ps in grouped.items():
        groups[group]=[]
        for param in ps:
            if not param.requires_grad: continue
            if id(param) not in index:
                index[id(param)]=len(params); params.append(param)
            groups[group].append(index[id(param)])
    T=model.DiffMLPs.train_diffusion.num_timesteps
    assert all(0<=t<T for t in args.timesteps)
    # Reset RNG after model loading so both branches select the same data.
    seed_all(args.seed)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,drop_last=True,num_workers=0,
                      generator=torch.Generator().manual_seed(args.seed))
    batches=[]
    for batch in loader:
        batches.append(batch)
        if len(batches)==args.batches: break
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for bi,(captions,motion,lengths) in enumerate(batches):
            motion=motion.to(device).float(); lengths=lengths.to(device).long()
            with torch.no_grad():
                latent=ae.encode(motion); text=model.encode_text(captions)
            ankle,toe=motion_feet(motion,lengths,mean,std)
            for t in args.timesteps:
                seed_all(args.seed+1000+bi)
                geom,states,neglogz,kl,_=joint_posterior_terms(posterior,ankle,toe,lengths,text)
                with fixed_timesteps(t,T) as hits:
                    _,_,a,b=model.forward_loss(latent,captions,lengths//4,decoder=ae.decode,
                        mean=mean,std=std,geometry=geom,contact_states=states,
                        contact_calibration=posterior.scales(),return_terms=True)
                if not hits['A'] or not hits['B']:
                    raise RuntimeError(f'Timestep hook missed a call: {hits}')
                terms={'A':a,'B':b,'-C':neglogz,'D':kl}
                grads={}
                for k,v in terms.items():
                    grads[k]=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True) if v.requires_grad else (None,)*len(params)
                record={'label':args.label,'batch':bi,'t':t,'lengths':lengths.tolist(),
                        'captions':list(captions),'timestep_hits':hits,
                        'losses':{k:float(v.detach()) for k,v in terms.items()},'groups':stats(grads,groups)}
                f.write(json.dumps(record,allow_nan=False)+'\n'); f.flush()
                print(args.label,bi,t,record['groups']['geometry_posterior']['norms'],flush=True)
                del grads,terms,a,b,neglogz,kl,geom,states

if __name__=='__main__': main()
