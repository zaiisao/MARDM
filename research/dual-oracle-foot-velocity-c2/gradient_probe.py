"""Small matched C2-gradient and saved-AdamW shadow probe; no state is persisted."""
import csv,gzip,json,sys,copy
from pathlib import Path
import numpy as np
import torch
from dual_probe import ROOT,CKPT,DUAL,C,training,replay,load_model
from models.AE import AE_models
from models.foot_contact import ContactModel

def dot_tuple(a,b):
    total=0.
    for x,y in zip(a,b):
        if x is not None and y is not None:total+=float(torch.sum(x.double()*y.double()))
    return total

def optimizer_for(model,ck):
    vw=model.DiffMLPs.net.velocity_embed.weight; mp=list(model.contact_adapter.parameters())
    added={id(vw),*(id(p) for p in mp)}
    # Match the continuation trainer's exact shared ordering, including frozen posterior parameters.
    shared=[p for p in model.parameters() if id(p) not in added]
    opt=torch.optim.AdamW(shared,lr=2e-5,betas=(.9,.99),weight_decay=0.)
    saved=ck['opt_mardm']; groups=len(saved['param_groups'])
    if groups==3:
        opt.add_param_group(dict(params=[vw],lr=2e-4,betas=(.9,.99),weight_decay=0.))
        opt.add_param_group(dict(params=mp,lr=1e-3,betas=(.9,.999),weight_decay=0.))
    opt.load_state_dict(saved)
    if groups==1:
        opt.add_param_group(dict(params=[vw],lr=2e-4,betas=(.9,.99),weight_decay=0.))
        opt.add_param_group(dict(params=mp,lr=1e-3,betas=(.9,.999),weight_decay=0.))
    live_sizes=[len(g['params']) for g in opt.param_groups]; saved_sizes=[len(g['params']) for g in saved['param_groups']]
    if live_sizes[:len(saved_sizes)] != saved_sizes:
        raise RuntimeError(f"shadow optimizer group-size mismatch: live={[len(g['params']) for g in opt.param_groups]}, saved={[len(g['params']) for g in saved['param_groups']]}")
    return opt

def shadow_delta(model,params,grads,ck):
    before=[p.detach().cpu().clone() for p in params]
    opt=optimizer_for(model,ck);opt.zero_grad(set_to_none=True)
    for p,g in zip(params,grads):p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype).clone()
    pre=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));clip=min(1.,1./pre) if pre>0 else 1.
    opt.step();delta=tuple(None if p.grad is None else (p.detach().cpu()-b) for p,b in zip(params,before))
    with torch.no_grad():
        for p,b in zip(params,before):p.copy_(b.to(device=p.device,dtype=p.dtype))
    opt.zero_grad(set_to_none=True)
    return delta,pre,clip

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU attribution')
    device=torch.device('cuda:0');torch.cuda.set_device(device);torch.set_num_threads(2)
    mean_np=np.load(training.NORMALIZER/'Mean.npy').astype('float32');std_np=np.load(training.NORMALIZER/'Std.npy').astype('float32')
    mean=torch.tensor(mean_np,device=device);std=torch.tensor(std_np,device=device)
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(training.AE,map_location='cpu',weights_only=False)['ae'],strict=True)
    ae.to(device).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(training.POST,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    post.to(device).eval().requires_grad_(False)
    val=training.dataset('val',mean_np,std_np);ix=np.random.default_rng(7319).choice(len(val),64,replace=False)[:16]
    batch=training.batch_at(val,ix,301002,device);seed=310002
    blocks=list(csv.DictReader(gzip.open(ROOT/'research/dual-oracle-foot-velocity-c2/results/compact_validation_blocks.csv.gz','rt')))
    targets=[];used=set()
    for family,category in [('AIR','overpredicted'),('AIR','underpredicted'),('SLIDE','overpredicted'),('SLIDE','underpredicted')]:
        cand=[x for x in blocks if x['arm']=='B' and x['variant']=='zero' and x['family']==family and
              x['category_fixed_from_preupdate']==category and int(x['diffusion_replica'])==0 and int(x['source_id']) not in used]
        if not cand:raise RuntimeError(f'no held-out target for {family}/{category}')
        x=cand[0];used.add(int(x['source_id']))
        targets.append(dict(source_id=int(x['source_id']),source_batch_item=int(x['source_batch_item']),
            family=family,category=category,frame_start=int(x['frame_start']),foot=int(x['foot'])))
    results=[]
    for step in (2000,2010):
      for arm in 'ABC':
        path=CKPT if step==2000 else DUAL/arm/'step_2010.pt'
        model,ck=load_model(ae,post,path,True,device);model.train();model.clip_model.eval()
        params=[p for p in model.parameters() if p.requires_grad]
        recon,terms,times,trace,pred,states,geom=training.objective(model,ae,post,batch,mean,std,C,seed,
            include_air_height=True,include_c2=True,return_details=True,
            mar_velocity_arm=arm,mlp_velocity_arm=arm,mar_velocity_scale=1.,mlp_velocity_scale=1.)
        base_loss=recon+sum(v for k,v in terms.items() if k!='C2');total_loss=base_loss+terms['C2']
        gbase=tuple(None if g is None else g.detach().cpu() for g in torch.autograd.grad(base_loss,params,retain_graph=True,allow_unused=True))
        gtotal=tuple(None if g is None else g.detach().cpu() for g in torch.autograd.grad(total_loss,params,retain_graph=True,allow_unused=True))
        gc2=tuple(None if g is None else g.detach().cpu() for g in torch.autograd.grad(terms['C2'],params,retain_graph=True,allow_unused=True))
        # Reconstruct the committed C2 blocks on the same graph to isolate one block at a time.
        r,b,frames=times.shape[0],batch[1].shape[0],batch[1].shape[1]
        decoded=ae.decode(pred.reshape(r*b,pred.shape[2],pred.shape[3]).transpose(1,2))
        lens=batch[2];rep_lens=lens.repeat(r);rep_geom=geom.repeat(r,1);rep_states=states.repeat(r,1,1)
        pred_world=replay.build_world_motion(decoded,rep_lens,mean,std)
        x=replay.selected_velocity(replay.support_points_from_world(pred_world,rep_lens,rep_geom),rep_states)
        ref_world=training.recover_from_ric(batch[1].float()*std+mean,22)
        y=replay.selected_velocity(replay.support_points_from_world(ref_world,lens,geom),states)
        blocks_graph=replay.candidate_blocks(x.reshape(r*b,2,frames-1,2),y.unsqueeze(0).expand(r,-1,-1,-1,-1).reshape(r*b,2,frames-1,2),
            rep_states.reshape(r*b,2,frames),rep_lens)
        variance=torch.exp(torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_log_variance_clipped,device=device,dtype=torch.float32))
        tau=float(post.observation_likelihood.scales()['stick_speed_sd'].detach())
        tau_flat=tau*torch.sqrt(variance[times.reshape(-1)]/C);denom=float(r*b)
        c2_reconstructed=(replay.amplitude_component(blocks_graph,tau_flat,denom,1.,lambda st:st==0)+
                          replay.amplitude_component(blocks_graph,tau_flat,denom,1.,lambda st:st in (2,4,6)))
        c2_abs_error=abs(float(c2_reconstructed.detach())-float(terms['C2'].detach()))
        if c2_abs_error>2e-4:raise RuntimeError(f'C2 reconstruction mismatch {c2_abs_error}')
        block_losses=[]
        for t in targets:
            expected_state=(lambda st:st==0) if t['family']=='AIR' else (lambda st:st in (2,4,6))
            chosen=[q for q in blocks_graph if q[0]==t['source_batch_item'] and q[1]==t['foot'] and
                    expected_state(q[2]) and int(q[3][0])==t['frame_start']]
            if len(chosen)!=1:raise RuntimeError(f"target block map mismatch: {t} matched {len(chosen)}")
            block_losses.append(replay.amplitude_component(chosen,tau_flat,denom,1.,expected_state))
        individual=[]
        for t,loss_i in zip(targets,block_losses):
            gi=tuple(None if g is None else g.detach().cpu() for g in torch.autograd.grad(loss_i,params,retain_graph=True,allow_unused=True))
            individual.append((t,loss_i,gi,dot_tuple(gi,gc2),dot_tuple(gi,gtotal)))
        # Keep exact optimizer semantics for disposable total and no-C2 steps.
        # Run them only after all graph-based target gradients have been extracted.
        dt,pre,clip=shadow_delta(model,params,gtotal,ck)
        db,pre0,clip0=shadow_delta(model,params,gbase,ck)
        delta_increment=tuple(None if x is None and y is None else
            (torch.zeros_like(x) if x is None else x)-(torch.zeros_like(y) if y is None else y) for x,y in zip(dt,db))
        for t,loss_i,gi,d_c2,d_total in individual:
            d_adam=dot_tuple(gi,dt);d_inc=dot_tuple(gi,delta_increment)
            results.append(dict(step=step,arm=arm,**t,individual_c2=float(loss_i.detach()),
                individual_grad_norm=float(sum(g.square().sum() for g in gi if g is not None).sqrt()),
                dot_individual_with_batch_c2_gradient=d_c2,dot_individual_with_full_objective_gradient=d_total,
                predicted_change_after_actual_adamw=d_adam,incremental_change_from_adding_c2=d_inc,
                batch_clip_multiplier=clip,base_clip_multiplier=clip0,preclip_total_norm=pre,
                full_gradient_increases_target_c2=bool(d_adam>0),raw_full_gradient_conflicts=bool(d_total<0),
                c2_reconstruction_abs_error=c2_abs_error))
        del model,ck;torch.cuda.empty_cache()
    out=ROOT/'research/dual-oracle-foot-velocity-c2/results/gradient_probe.json'
    payload={'device':torch.cuda.get_device_name(device),'steps':[2000,2010],'batch_source_indices':list(map(int,ix)),
        'batch_seed':301002,'forward_seed':seed,'targets':targets,'results':results,
        'interpretation':'dot(grad(target C2 block), delta) > 0 predicts target deterioration; updates are disposable and independently restored from each saved optimizer state.'}
    out.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({'device':payload['device'],'targets':len(targets),'rows':len(results)},indent=2))
if __name__=='__main__':main()
