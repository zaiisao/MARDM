"""Corrected rho=1 signed-likelihood replay on the frozen matched batches."""
import argparse, copy, csv, json, math, sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"research/human-rewrite-gradient-conflict"))
import run as training
import run_replay as rr
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from utils.motion_process import recover_from_ric

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replicate',type=int,required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--root',type=Path,default=Path('/disk2/janine/mardm_frozen_velocity_counterbalance/replay'));a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    if rr.sha(rr.CKPT)!=rr.EXPECTED: raise RuntimeError('checkpoint SHA mismatch')
    ck=torch.load(str(rr.CKPT),map_location='cpu',weights_only=False,mmap=True)
    src=json.loads((a.root/f'sources_{a.replicate}.json').read_text());split=src['split'];ids=np.asarray(src['source_indices'],dtype=np.int64)
    mean_np=np.load(training.NORMALIZER/'Mean.npy').astype('float32');std_np=np.load(training.NORMALIZER/'Std.npy').astype('float32');mean=torch.tensor(mean_np,device=dev);std=torch.tensor(std_np,device=dev)
    ds=training.dataset(split,mean_np,std_np);captions,motion,lengths,bhash=training.batch_at(ds,ids,rr.SEED_BASE+a.replicate,dev)
    if bhash!=src['batch_sha256'] or list(captions)!=src['captions']:raise RuntimeError('source batch identity mismatch')
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(training.AE,map_location='cpu',weights_only=False)['ae'],strict=True);ae.to(dev).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(training.POST,map_location='cpu',weights_only=True)['state_dict'],strict=True);post.to(dev).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',temporal_stride=ae.temporal_stride,contact_model=post).to(dev)
    missing,unexpected=model.load_state_dict(ck['mardm'],strict=False)
    if unexpected or any(not k.startswith('clip_model.') for k in missing):raise RuntimeError('raw checkpoint model mismatch')
    model.train();model.clip_model.eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,betas=(.9,.99),weight_decay=0.)
    opt_snapshot=copy.deepcopy(ck['opt_mardm']);optimizer.load_state_dict(opt_snapshot)
    all_params=list(model.parameters());train_params=[p for p in all_params if p.requires_grad];raw_before=[p.detach().cpu().clone() for p in all_params]
    model_before=rr.digest_params(model);opt_before=copy.deepcopy(optimizer.state_dict())
    b,frames=motion.shape[:2]
    with torch.no_grad():
        latent=ae.encode(motion);text=model.encode_text(captions);joints=recover_from_ric(motion*std+mean,22);side=torch.arange(2,device=dev).repeat(b)
        torch.manual_seed(rr.SEED_BASE+1000+a.replicate);torch.cuda.manual_seed_all(rr.SEED_BASE+1000+a.replicate)
        geom,states=post.sample_posterior(joints[:,:,[7,8]].transpose(1,2).reshape(2*b,frames,3),joints[:,:,[10,11]].transpose(1,2).reshape(2*b,frames,3),lengths.repeat_interleave(2),side,text.repeat_interleave(2,0))
        geom=geom.reshape(b,12);states=states.reshape(b,2,frames)
    refworld=rr.build_world_motion(motion,lengths,mean,std);stick_sd=float(post.observation_likelihood.scales()['stick_speed_sd'].detach().cpu());diff=model.DiffMLPs.train_diffusion
    postvars=torch.exp(torch.as_tensor(diff.posterior_log_variance_clipped,device=dev,dtype=torch.float32));r=model.diffmlps_batch_mul;denom=float(r*b)
    rows=[]
    for ti in rr.TIMES:
        seed=rr.SEED_BASE+5000+a.replicate
        if ti<0:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);times=torch.randint(diff.num_timesteps,(r,b),device=dev);label='mixed'
        else:times=torch.full((r,b),ti,device=dev,dtype=torch.long);label=f't{ti:02d}'
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        recon,pred=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
        decoded=ae.decode(pred.reshape(r*b,pred.shape[2],pred.shape[3]).transpose(1,2)).float()
        rep_states=states.repeat(r,1,1);rep_geom=geom.repeat(r,1);rep_lengths=lengths.repeat(r);variance=postvars[times.reshape(-1)]
        parts=training.physical_nll(decoded,rep_lengths,mean,std,rep_geom,rep_states,post.observation_likelihood,variance,rr.CPIDM,include_air_height=True)
        B=recon+sum(parts.values())
        pts,_,_=rr.support_velocities(decoded,rep_lengths,mean,std,rep_geom);x=rr.selected_velocity(pts,rep_states)
        refpts=rr.support_points_from_world(refworld,lengths,geom);y0=rr.selected_velocity(refpts,states);y=y0.unsqueeze(0).expand(r,-1,-1,-1,-1)
        blocks=rr.candidate_blocks(x.reshape(r*b,2,frames-1,2),y.reshape(r*b,2,frames-1,2),rep_states.reshape(r*b,2,frames),rep_lengths)
        taus=stick_sd*torch.sqrt(variance/rr.CPIDM); terms=[];bylen={n:[] for n in range(1,9)}
        for q in blocks:
            if q[2] in (0,2,4,6):bylen[len(q[3])].append(q)
        block_counts={str(n):len(v) for n,v in bylen.items() if v}
        for n,items in bylen.items():
            if not items:continue
            bx=torch.stack([q[4] for q in items]);by=torch.stack([q[5] for q in items]);btau=torch.stack([taus[q[0]] for q in items])
            e=bx-by;em=e.mean(1);quad=n*em.square().sum(-1)+(e-em[:,None,:]).square().sum((1,2))
            terms.append(quad/(2*btau.square())+n*torch.log(2*math.pi*btau.square()))
        add=torch.cat(terms).sum()/denom if terms else recon.new_zeros(())
        C=B+add
        gb=rr.grad_tuple(B,train_params,True);gr=rr.grad_tuple(recon,train_params,True);gs=rr.grad_tuple(parts['velocity'],train_params,True);gc=rr.grad_tuple(C,train_params,False);fb=rr.flatten_grads(gb,train_params);fc=rr.flatten_grads(gc,train_params);fr=rr.flatten_grads(gr,train_params);fs=rr.flatten_grads(gs,train_params);extra=tuple(None if c is None and z is None else (torch.zeros_like(c if c is not None else z) if c is None else c)-(torch.zeros_like(z if z is not None else c) if z is None else z) for c,z in zip(gc,gb))
        fe=rr.flatten_grads(extra,train_params);nblocks=sum(block_counts.values())
        # Native B and corrected rho=1 AdamW displacements, each from identical raw/moment state.
        base_update=None;before_metrics=rr.motion_metrics(rr.build_world_motion(decoded,rep_lengths,mean,std),rep_states,rep_lengths,rep_geom)
        for candidate in ('B','C1_rho1'):
            for ratio in (1.,2.,4.,8.):
                with torch.no_grad():
                    for p,w in zip(all_params,raw_before):p.copy_(w.to(device=p.device,dtype=p.dtype))
                optimizer.load_state_dict(copy.deepcopy(opt_snapshot));optimizer.zero_grad(set_to_none=True)
                scale=1/(ratio*ratio)
                chosen=gb if candidate=='B' else tuple(None if z is None and e is None else (torch.zeros_like(z if z is not None else e) if z is None else z)+(torch.zeros_like(e if e is not None else z) if e is None else e)*scale for z,e in zip(gb,extra))
                for p,g in zip(train_params,chosen):p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype).clone()
                pre=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.).detach());clip=min(1.,1/pre) if pre>0 else 1.;optimizer.step()
                delta=torch.cat([(p.detach().cpu()-raw_before[i]).reshape(-1) for i,p in enumerate(all_params) if p.requires_grad])
                if candidate=='B' and ratio==1.:base_update=delta.clone()
                diffnorm=float((delta-base_update).norm()/base_update.norm()) if base_update is not None and float(base_update.norm())>0 else None
                cos=rr.cosine(delta,base_update) if base_update is not None else None
                row={'replicate':a.replicate,'split':split,'condition':label,'candidate':candidate,'sd_ratio':ratio,'rho':1.,'n_blocks':nblocks,'block_counts_by_length':json.dumps(block_counts,sort_keys=True),'reconstruction':float(recon.detach()),'physical_B':float(B.detach()),'added_rho1':float(add.detach()),'total':float(C.detach()) if candidate=='C1_rho1' else float(B.detach()),'gradient_norm':float((fc if candidate=='C1_rho1' else fb).norm()),'relative_gradient_norm_vs_B':float(fc.norm()/fb.norm()) if candidate=='C1_rho1' and float(fb.norm())>0 else 1.,'cosine_gradient_vs_B':rr.cosine(fc,fb) if candidate=='C1_rho1' else 1.,'cosine_gradient_reconstruction':rr.cosine(fc,fr) if candidate=='C1_rho1' else rr.cosine(fb,fr),'cosine_gradient_STICK':rr.cosine(fc,fs) if candidate=='C1_rho1' else rr.cosine(fb,fs),'parameter_groups':json.dumps(rr.group_rows(model,train_params,gc if candidate=='C1_rho1' else gb,gb),sort_keys=True),'gradient_norm_preclip':pre,'gradient_clip_scale':clip,'adamw_displacement_norm':float(delta.norm()),'relative_displacement_change_vs_B':float((delta.norm()-base_update.norm())/base_update.norm()) if candidate=='C1_rho1' and base_update is not None and float(base_update.norm())>0 else 0.,'relative_update_vector_difference_vs_B':diffnorm,'cosine_displacement_vs_B':cos}
                if ratio==1.:
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                    with torch.no_grad():_,after_pred=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                    after_dec=ae.decode(after_pred.reshape(r*b,after_pred.shape[2],after_pred.shape[3]).transpose(1,2)).float();after_metrics=rr.motion_metrics(rr.build_world_motion(after_dec,rep_lengths,mean,std),rep_states,rep_lengths,rep_geom)
                    row['motion_metrics_before']=json.dumps(before_metrics,sort_keys=True);row['motion_metrics_after']=json.dumps(after_metrics,sort_keys=True);row['motion_metrics_delta']=json.dumps({k:(None if before_metrics.get(k) is None or after_metrics.get(k) is None else after_metrics[k]-before_metrics[k]) for k in before_metrics},sort_keys=True)
                    row['first_order_reconstruction']=float(torch.dot(fr.double(),delta.double()))
                    row['first_order_STICK']=float(torch.dot(fs.double(),delta.double()))
                rows.append(row)
                with torch.no_grad():
                    for p,w in zip(all_params,raw_before):p.copy_(w.to(device=p.device,dtype=p.dtype))
                optimizer.load_state_dict(copy.deepcopy(opt_snapshot));optimizer.zero_grad(set_to_none=True)
        print(json.dumps({'replicate':a.replicate,'condition':label,'blocks':nblocks,'device':torch.cuda.get_device_name(dev)}),flush=True)
    if rr.digest_params(model)!=model_before:raise RuntimeError('raw model restoration mismatch')
    live_opt=optimizer.state_dict()
    if live_opt['param_groups']!=opt_before['param_groups'] or live_opt['state'].keys()!=opt_before['state'].keys():raise RuntimeError('optimizer structure differs after restore')
    for pid,saved in opt_before['state'].items():
        live=live_opt['state'][pid]
        if set(live)!=set(saved):raise RuntimeError('optimizer state fields differ after restore')
        for key,value in saved.items():
            current=live[key]
            if torch.is_tensor(value):
                if not torch.equal(current.detach().cpu(),value.detach().cpu()):raise RuntimeError('optimizer tensor state changed after restore')
            elif current!=value:raise RuntimeError('optimizer scalar state changed after restore')
    out=a.root/f'rho1_corrected_{a.replicate}.csv'
    with out.open('w',newline='') as fh:w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    done={'replicate':a.replicate,'split':split,'device':torch.cuda.get_device_name(dev),'checkpoint_sha256':rr.EXPECTED,'model_digest_unchanged':rr.digest_params(model)==model_before,'optimizer_state_unchanged':True,'batch_sha256':bhash,'out':str(out)}
    (a.root/f'rho1_complete_{a.replicate}.json').write_text(json.dumps(done,indent=2)+'\n')
    print(json.dumps(done),flush=True)

if __name__=='__main__':main()
