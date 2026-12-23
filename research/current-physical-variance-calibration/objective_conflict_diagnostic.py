"""Matched MSE-vs-VLB gradient audit at current PhysMARD update 100."""
import csv, json, random, sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT))
from collect_residuals import DATA, AE_CKPT, POST_CKPT, SNAP, DEVICE, SEED
from gradient_audit import load_batch
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.physical_likelihood import physical_nll

OUT=HERE/'results';OUT.mkdir(parents=True,exist_ok=True)
EARLY=SNAP/'update_0100.pt'
MATURE=Path('/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2/init_z0_48k_ema.tar')
C_PIDM=0.0003890523122530724
BATCH_SIZE=8
OBJECTIVES=('native_z0_mse','current_vlb')

def tensor_maxdiff(a,b):
    if a.shape!=b.shape:return float('inf')
    return float((a.detach()-b.detach()).abs().max()) if a.numel() else 0.0

def group_metrics(gr, gp):
    dot=0.; nr=0.; np_=0.; nc=0.
    for a,b in zip(gr,gp):
        if a is None and b is None:continue
        if a is None:a=torch.zeros_like(b)
        if b is None:b=torch.zeros_like(a)
        ad=a.detach().double();bd=b.detach().double()
        dot+=float((ad*bd).sum());nr+=float((ad*ad).sum());np_+=float((bd*bd).sum())
        c=ad+bd;nc+=float((c*c).sum())
    rn=nr**.5;pn=np_**.5
    return {'reconstruction_grad_norm':rn,'physical_grad_norm':pn,
            'physical_to_reconstruction_ratio':pn/(rn+1e-30),
            'cosine_similarity':dot/(rn*pn+1e-30),'combined_grad_norm':nc**.5}

def accum_add(dst, grads):
    for i,g in enumerate(grads):
        if g is not None:
            if dst[i] is None:dst[i]=g.detach().to(device='cpu',dtype=torch.float32).clone()
            else:dst[i].add_(g.detach().to(device='cpu',dtype=torch.float32))

def average_metrics(a,b):
    # Cosine of the two vector-averaged gradient vectors, not the mean per-timestep cosine.
    dot=nr=np_=nc=0.
    for x,y in zip(a,b):
        if x is None and y is None:continue
        if x is None:x=torch.zeros_like(y)
        if y is None:y=torch.zeros_like(x)
        x=x.double();y=y.double();dot+=float((x*y).sum());nr+=float((x*x).sum());np_+=float((y*y).sum());z=x+y;nc+=float((z*z).sum())
    rn=nr**.5;pn=np_**.5
    return {'vector_mean_reconstruction_grad_norm':rn,'vector_mean_physical_grad_norm':pn,
            'vector_mean_ratio':pn/(rn+1e-30),'vector_mean_cosine':dot/(rn*pn+1e-30),
            'vector_mean_combined_grad_norm':nc**.5}

def checkpoint_report(model):
    old=torch.load(MATURE,map_location='cpu',weights_only=False)
    old_state=old['mardm']
    current=torch.load(EARLY,map_location='cpu',weights_only=True)
    missing=sorted(set(current)-set(old_state));extra=sorted(set(old_state)-set(current))
    shape=[]
    for key in set(current)&set(old_state):
        if tuple(current[key].shape)!=tuple(old_state[key].shape):
            shape.append({'key':key,'update100':list(current[key].shape),'mature48k':list(old_state[key].shape)})
    return {'path':str(MATURE),'step':old.get('step'),'source':old.get('source'),'prediction':old.get('prediction'),
            'checkpoint_state_keys':len(old_state),'current_update100_keys':len(current),
            'missing_from_mature':missing,'extra_in_mature':extra,'shape_mismatches':shape,
            'strictly_compatible':not missing and not extra and not shape,
            'conditioning_difference':'Mature 48k has no DiffMLPs.net.physical_embed.weight; current PhysMARD directly embeds geometry/contact conditioning. No missing tensor was initialized.'}

def run_objective(model,ae,batch,posterior,cond_vector,times,objective,seed,captured):
    captions,motion,lens,lat,geom,states,mean,std=batch
    diffusion=model.DiffMLPs.train_diffusion
    original_forward=model.DiffMLPs.forward
    original_training_losses=diffusion.training_losses
    call={'objective':objective}
    def capture_hook(module,inputs,output):
        output.retain_grad();captured.append(output)
    hook=model.DiffMLPs.net.register_forward_hook(capture_hook)
    if objective=='native_z0_mse':
        def mse_forward(self,target,z,physical_condition,t=None):
            if t is None:t=torch.randint(0,self.train_diffusion.num_timesteps,(target.shape[0],),device=target.device)
            noise=torch.randn_like(target)
            x_t=self.train_diffusion.q_sample(target,t,noise=noise)
            kwargs={'c':z,'physical_condition':physical_condition}
            pred=self.net(x_t,t,**kwargs)
            call.update(target=target.detach().clone(),t=t.detach().clone(),noise=noise.detach().clone(),
                        x_t=x_t.detach().clone(),mar_context=z.detach().clone(),
                        physical_condition=physical_condition.detach().clone())
            return (pred-target).square().mean(dim=-1),pred
        model.DiffMLPs.forward=mse_forward.__get__(model.DiffMLPs,type(model.DiffMLPs))
    else:
        def fixed_training_losses(net,x_start,t,model_kwargs=None,noise=None):
            if noise is None:noise=torch.randn_like(x_start)
            x_t=diffusion.q_sample(x_start,t,noise=noise)
            call.update(target=x_start.detach().clone(),t=t.detach().clone(),noise=noise.detach().clone(),
                        x_t=x_t.detach().clone(),mar_context=model_kwargs['c'].detach().clone(),
                        physical_condition=model_kwargs['physical_condition'].detach().clone())
            return original_training_losses(net,x_start,t,model_kwargs=model_kwargs,noise=noise)
        diffusion.training_losses=fixed_training_losses
        model.DiffMLPs.forward=original_forward
    try:
        captured.clear()
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        recon,pred_seq=model.forward_loss(lat,captions,lens//ae.temporal_stride,
            geom.reshape(len(lens),-1),states,times,cond_vector=cond_vector)
        if len(captured)!=1:raise RuntimeError(f'expected one denoiser call, observed {len(captured)}')
        clean_pred=captured[0]
        call['prediction']=clean_pred.detach().clone()
        decoded=ae.decode(pred_seq.reshape(-1,pred_seq.shape[2],pred_seq.shape[3]).transpose(1,2))
        flat_t=times.reshape(-1)
        phys=physical_nll(decoded,lens.repeat(model.diffmlps_batch_mul),mean,std,
            geom.repeat(model.diffmlps_batch_mul,1,1).reshape(-1,12),
            states.repeat(model.diffmlps_batch_mul,1,1),
            posterior.observation_likelihood,
            torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped,device=DEVICE,dtype=torch.float32))[flat_t],
            C_PIDM)
        physics=sum(phys.values())
        parameters=[clean_pred]+[p for p in model.DiffMLPs.parameters() if p.requires_grad]+[
            p for n,p in model.named_parameters() if n.startswith('MARTransformer.') and p.requires_grad]
        diff_n=sum(p.requires_grad for p in model.DiffMLPs.parameters())
        mar_n=sum(p.requires_grad for n,p in model.named_parameters() if n.startswith('MARTransformer.'))
        gr=torch.autograd.grad(recon,parameters,retain_graph=True,allow_unused=True)
        gp=torch.autograd.grad(physics,parameters,retain_graph=False,allow_unused=True)
        slices={'predicted_latents':(0,1),'diffusion_mlp':(1,1+diff_n),'mar_transformer':(1+diff_n,1+diff_n+mar_n)}
        metrics={name:group_metrics(gr[a:b],gp[a:b]) for name,(a,b) in slices.items()}
        gradients={name:(gr[a:b],gp[a:b]) for name,(a,b) in slices.items()}
        call.update(recon_loss=float(recon.detach()),physics_loss=float(physics.detach()),
                    physical_components={k:float(v.detach()) for k,v in phys.items()},
                    sequence_prediction=pred_seq.detach().clone())
        return call,metrics,gradients
    finally:
        hook.remove();model.DiffMLPs.forward=original_forward;diffusion.training_losses=original_training_losses

def compare_pair(mse,vlb,mse_metrics,vlb_metrics,mse_grad,vlb_grad,mode,t,rows,checks):
    fields=('target','t','noise','x_t','mar_context','physical_condition','prediction','sequence_prediction')
    diffs={k:tensor_maxdiff(mse[k],vlb[k]) for k in fields}
    checks.append({'mode':mode,'timestep':t,'input_and_prediction_max_abs_diff':diffs,
                   'physics_loss_abs_diff':abs(mse['physics_loss']-vlb['physics_loss']),
                   'reconstruction_losses':{'native_z0_mse':mse['recon_loss'],'current_vlb':vlb['recon_loss']}})
    if max(diffs.values())!=0.0 or checks[-1]['physics_loss_abs_diff']!=0.0:
        raise AssertionError(f'objective pair changed matched inputs, prediction, or physics: {checks[-1]}')
    for group in mse_metrics:
        mr,mp=mse_grad[group];vr,vp=vlb_grad[group]
        maxdiff=0.;diffsq=0.;psq=0.
        for a,b in zip(mp,vp):
            if a is None and b is None:continue
            if a is None:a=torch.zeros_like(b)
            if b is None:b=torch.zeros_like(a)
            delta=(a.detach().cpu()-b.detach().cpu()).float()
            maxdiff=max(maxdiff,float(delta.abs().max()) if delta.numel() else 0.)
            diffsq+=float((delta.double()*delta.double()).sum());psq+=float((a.detach().double()*a.detach().double()).sum())
        if maxdiff!=0.0:raise AssertionError(f'physical gradient changed across objectives: {mode} {group} {maxdiff}')
        for obj,met in (('native_z0_mse',mse_metrics[group]),('current_vlb',vlb_metrics[group])):
            rows.append({'mode':mode,'timestep':t,'objective':obj,'parameter_group':group,
                         **met,'physical_grad_max_abs_diff_across_objectives':maxdiff,
                         'physical_grad_relative_l2_diff_across_objectives':(diffsq**.5)/(psq**.5+1e-30)})

def main():
    torch.backends.cuda.matmul.allow_tf32=True
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    compatibility=checkpoint_report(None)
    (OUT/'mature_checkpoint_compatibility.json').write_text(json.dumps(compatibility,indent=2)+'\n')
    ae=AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_CKPT,map_location='cpu',weights_only=False)['ae'],strict=True)
    ae.to(DEVICE).eval().requires_grad_(False)
    posterior=ContactModel();posterior.load_state_dict(torch.load(POST_CKPT,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    posterior.to(DEVICE).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',
        temporal_stride=ae.temporal_stride,contact_model=posterior).to(DEVICE)
    checkpoint=torch.load(EARLY,map_location='cpu',weights_only=True)
    missing,unexpected=model.load_state_dict(checkpoint,strict=False)
    if unexpected or any(not k.startswith('clip_model.') for k in missing):
        raise RuntimeError(f'update-100 checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    model.train();model.clip_model.eval()
    batch=load_batch(ae,model,posterior)
    captions,motion,lens,lat,geom,states,mean,std=batch
    text=model.encode_text(captions)
    model.eval()  # the native MSE/VLB comparison uses deterministic shared MAR activations
    from diffusions.diffusion.gaussian_diffusion import ModelMeanType
    if model.DiffMLPs.train_diffusion.model_mean_type != ModelMeanType.START_X:
        raise RuntimeError('comparison requires direct z_0 prediction')
    # Supply the same encoded text vector to both forward_loss calls.
    R=model.diffmlps_batch_mul;B=len(lens)
    timestep_rows=[];checks=[];avg_acc={}
    diff_params=[p for p in model.DiffMLPs.parameters() if p.requires_grad]
    mar_params=[p for n,p in model.named_parameters() if n.startswith('MARTransformer.') and p.requires_grad]
    params={'predicted_latents':1,'diffusion_mlp':len(diff_params),'mar_transformer':len(mar_params)}
    for objective in OBJECTIVES:
        avg_acc[objective]={group:{'recon':None,'physics':None} for group in params}
    captured=[]
    def hook_fn(module,inputs,output):output.retain_grad();captured.append(output)
    # Each timestep is uniform across sequences; mixed case uses one pre-sampled timestep per sequence/replica.
    all_modes=[]
    for t in range(50):all_modes.append((f'timestep_{t}',torch.full((R,B),t,device=DEVICE,dtype=torch.long)))
    gen=torch.Generator(device=DEVICE).manual_seed(SEED+97531)
    mixed=torch.randint(model.DiffMLPs.train_diffusion.num_timesteps,(R,B),device=DEVICE,generator=gen)
    all_modes.append(('mixed',mixed))
    for mode,times in all_modes:
        pair={}
        # Hold MAR mask/dropout and the DDPM noise draw fixed across all 50 steps and both objectives.
        seed=SEED+300000
        for objective in OBJECTIVES:
            # `cond_vector` is fixed and the only RNG before denoising is reset to this seed.
            batch_call=(captions,motion,lens,lat,geom,states,mean,std)
            call,metrics,gradients=run_objective(model,ae,batch_call,posterior,text,times,objective,seed,captured)
            if mode!='mixed':
                for group,(gr,gp) in gradients.items():
                    for term,gs in (('recon',gr),('physics',gp)):
                        old=avg_acc[objective][group][term]
                        if old is None:
                            old=[None for _ in gs];avg_acc[objective][group][term]=old
                        accum_add(old,gs)
            pair[objective]=(call,metrics,gradients)
        compare_pair(pair['native_z0_mse'][0],pair['current_vlb'][0],pair['native_z0_mse'][1],pair['current_vlb'][1],
                     pair['native_z0_mse'][2],pair['current_vlb'][2],mode,
                     (int(times[0,0]) if mode.startswith('timestep_') else 'mixed'),timestep_rows,checks)
        print(f'completed {mode}',flush=True)
    avg_rows=[]
    for objective in OBJECTIVES:
        for group in params:
            for term in ('recon','physics'):
                if avg_acc[objective][group][term] is not None:
                    for g in avg_acc[objective][group][term]:
                        if g is not None:g.div_(50.0)
            values=average_metrics(avg_acc[objective][group]['recon'],avg_acc[objective][group]['physics'])
            avg_rows.append({'objective':objective,'parameter_group':group,'averaged_over':'50 fixed timesteps',**values})
    with (OUT/'objective_gradient_timesteps.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(timestep_rows[0]));w.writeheader();w.writerows(timestep_rows)
    with (OUT/'objective_gradient_vector_average.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(avg_rows[0]));w.writeheader();w.writerows(avg_rows)
    mixed_rows=[r for r in timestep_rows if r['mode']=='mixed']
    with (OUT/'objective_gradient_mixed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(mixed_rows[0]));w.writeheader();w.writerows(mixed_rows)
    control={'tested_checkpoint':str(EARLY),'base_commit':'db1abc0c5a30bc85df424c1a149663730f7357cd',
       'device':torch.cuda.get_device_name(DEVICE),'batch_size':B,'replicas':R,'diffusion_timesteps':50,
       'prediction_parameterization':'direct z_0 / START_X',
       'c_pidm':C_PIDM,'ae_frozen':not any(p.requires_grad for p in ae.parameters()),
       'contact_posterior_frozen':not any(p.requires_grad for p in posterior.parameters()),
       'mature_checkpoint_compatibility':compatibility,'objective_pair_controls':checks,
       'physical_gradient_objective_invariance_max_abs':max(x['physical_grad_max_abs_diff_across_objectives'] for x in timestep_rows),
       'physical_loss_objective_invariance_max_abs':max(x['physics_loss_abs_diff'] for x in checks)}
    (OUT/'objective_gradient_controls.json').write_text(json.dumps(control,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,2,figsize=(13,12),sharex=True)
    for col,group in enumerate(('predicted_latents','diffusion_mlp','mar_transformer')):
        ax=axs[col,0];ax2=axs[col,1]
        for obj in OBJECTIVES:
            rs=[r for r in timestep_rows if r['mode']!='mixed' and r['objective']==obj and r['parameter_group']==group]
            rs.sort(key=lambda x:x['timestep'])
            ax.plot([r['timestep'] for r in rs],[r['physical_to_reconstruction_ratio'] for r in rs],label=obj)
            ax2.plot([r['timestep'] for r in rs],[r['cosine_similarity'] for r in rs],label=obj)
        ax.set_ylabel(group+' grad ratio');ax.set_yscale('log');ax.grid(alpha=.25)
        ax2.set_ylabel(group+' cosine');ax2.axhline(0,color='black',lw=.7);ax2.grid(alpha=.25)
        if col==0:ax.legend();ax2.legend()
        if col==2:ax.set_xlabel('diffusion timestep');ax2.set_xlabel('diffusion timestep')
    fig.tight_layout();fig.savefig(OUT/'objective_gradient_conflict.png',dpi=160);plt.close(fig)
    print('saved objective-only gradient results',flush=True)

if __name__=='__main__':main()
