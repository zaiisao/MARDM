#!/usr/bin/env python3
"""Frozen MAR contact intervention trace on the existing matched 32-motion panel."""
import argparse, csv, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research/mature-human-rewrite-continuation'))
import controlled_contact_generation as cc
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import foot_measurements, support_indices
from utils.motion_process import recover_from_ric

PANEL = Path('/disk2/janine/mardm_mature_human_rewrite_20261225_recovery_from_2000/contact_panels')
RUN = Path('/disk2/janine/mardm_historical_optimizer_recovery_2k')
ARRAY = RUN / 'controlled_localized_2000_32.npz'
SEEDS = (2026121501, 2026121502)
MEAN = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D/Mean.npy')
STD = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D/Std.npy')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<22),b''): h.update(b)
    return h.hexdigest()

def load_panel():
    with np.load(ARRAY,allow_pickle=False) as q: saved={k:q[k].copy() for k in q.files}
    with np.load(PANEL/'panel_A2_2000.npz',allow_pickle=False) as q: panel={k:q[k].copy() for k in q.files}
    with np.load(PANEL/'posterior_plans_2000.npz',allow_pickle=False) as q: st,geom=q['states'],q['geometry']
    idx=saved['indices'].astype(int); lengths=saved['lengths'].astype(int)
    assert np.array_equal(saved['captions'],panel['captions'][idx])
    assert np.array_equal(lengths,panel['lengths'][idx])
    assert np.array_equal(saved['original_states'],st[idx]) and np.array_equal(saved['geometry'],geom[idx])
    episodes=json.loads(str(saved['episode_metadata'].item()))
    return saved,idx,lengths,episodes

def norm_world(z,ae,mean,std):
    with torch.no_grad(): ric=ae.decode(z.transpose(1,2))*std+mean
    return recover_from_ric(ric.float(),22).detach().cpu().numpy()

def run(a):
    os.chdir(ROOT); torch.set_num_threads(2); torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    dev=torch.device(a.device); torch.cuda.set_device(dev); torch.cuda.reset_peak_memory_stats(dev); started=time.perf_counter()
    saved,idx,lengths,episodes=load_panel()
    state0=torch.as_tensor(saved['original_states'],device=dev,dtype=torch.long)
    state1=torch.as_tensor(saved['localized_states'],device=dev,dtype=torch.long)
    geom=torch.as_tensor(saved['geometry'],device=dev,dtype=torch.float32)
    captions=saved['captions'].tolist(); m_lens=torch.as_tensor(lengths//4,device=dev,dtype=torch.long)
    mean=torch.as_tensor(np.load(MEAN).astype('float32'),device=dev)
    std=torch.as_tensor(np.load(STD).astype('float32'),device=dev)
    ae=AE_models['AE_Model'](input_width=67).to(dev).eval()
    ack=torch.load(AE_PATH,map_location='cpu',weights_only=False); ae.load_state_dict(ack['ae'],strict=True); del ack
    ae.requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',temporal_stride=ae.temporal_stride,contact_model=ContactModel()).to(dev).eval()
    ckpath=RUN/('A_reconstruction' if a.arm=='A' else 'B_physics')/'step_2000.pt'
    manifest_hash={'A':'edcceb9acfe651519e6861017987a36260c0b2689b7f359372b5b2648e235787','B':'0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1'}[a.arm]
    ckhash=sha(ckpath); assert ckhash==manifest_hash,(ckhash,manifest_hash)
    ck=torch.load(str(ckpath),map_location='cpu',weights_only=False,mmap=True)
    key='mardm' if a.weight=='raw' else 'ema_mardm'
    missing,unexpected=model.load_state_dict(ck[key],strict=False)
    assert not unexpected and all(k.startswith('clip_model.') for k in missing),(missing,unexpected)
    del ck; model.eval(); model.requires_grad_(False)
    net=model.DiffMLPs.net
    # The only production call is model.generate(). These wrappers only retain observations.
    result={'baseline':[],'edited':[]}; captured={}
    outdir=ROOT/'research/first-principles-mar-recovery/results'; outdir.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        pair={}
        for label,states in [('baseline',state0),('edited',state1)]:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            outer=[]; netrows=[]; pmrows=[]; mar_features=[]; current={'outer':-1,'maskpos':None}
            original_forward=model.forward
            def capture_forward(*args,**kwargs):
                y=original_forward(*args,**kwargs); mar_features.append(y.detach().cpu().numpy()); return y
            model.forward=capture_forward
            original_fw=model.forward_with_CFG
            def fw(*args,**kwargs):
                mask=kwargs.get('mask',None)
                if mask is None and len(args)>6: mask=args[6]
                current['outer']=len(outer)
                current['maskpos']=mask.detach().nonzero().cpu().numpy()
                y=original_fw(*args,**kwargs)
                outer.append({'mask':mask.detach().cpu().numpy().astype(bool),'latents':y.detach().cpu().numpy(),
                              'input':args[0].detach().cpu().numpy(),'mar':mar_features[-1]})
                return y
            model.forward_with_CFG=fw
            diff=model.DiffMLPs.gen_diffusion; original_pm=diff.p_mean_variance
            def pm(*args,**kwargs):
                out=original_pm(*args,**kwargs); pos=current['maskpos']
                if pos is not None:
                    e=torch.as_tensor([bool(changed_map[b,tok]) for b,tok in pos],device=out['mean'].device)
                    take=e.nonzero().flatten()
                    if len(take): pmrows.append({'outer':current['outer'],'t':args[2][take].detach().cpu().numpy(),
                        'pos':pos[take.cpu().numpy()],'mean':out['mean'][take].detach().cpu().numpy()})
                return out
            diff.p_mean_variance=pm
            original_net_forward=net.forward
            def capture_net_forward(*inputs,**kwargs):
                output=original_net_forward(*inputs,**kwargs)
                x,t=inputs[:2]
                c=inputs[2] if len(inputs)>2 else kwargs['c']
                pc=inputs[3] if len(inputs)>3 else kwargs['physical_condition']
                # First call in each MAR round gives exact direct sensitivity: same x/context, changed condition.
                pos=current['maskpos']
                if pos is None:return output
                ids=pos[:,0]*x.shape[0] # overwritten below with the batch/token map
                # mask positions are row-major; x rows follow that same boolean selection order.
                e=torch.as_tensor(changed_flat,device=x.device,dtype=torch.bool)
                if len(e)!=len(x):
                    # physical conditions include only the currently masked positions.
                    e=torch.as_tensor([bool(changed_map[b,tok]) for b,tok in pos],device=x.device)
                take=e.nonzero().flatten()
                if not len(take):return output
                p=net.physical_embed(pc[take]); ct=net.cond_embed(c[take])+net.time_embed(t[take])
                netrows.append({'outer':current['outer'],'t':t[take].detach().cpu().numpy(),
                    'pos':pos[take.cpu().numpy()], 'x':x[take].detach().cpu().numpy(),
                    'x0':output[take].detach().cpu().numpy(), 'pc':pc[take].detach().cpu().numpy(),
                    'p_proj':p.detach().cpu().numpy(),'ctx_time':ct.detach().cpu().numpy()})
                return output
            changed=(model.contact_condition(geom,state0,49)!=model.contact_condition(geom,state1,49)).any(-1).detach().cpu().numpy()
            changed_map=changed
            changed_flat=changed.reshape(-1)
            net.forward=capture_net_forward
            with torch.no_grad(): z=model.generate(captions,m_lens,18,1.0,geom,states,temperature=1.0)
            net.forward=original_net_forward;model.forward_with_CFG=original_fw;model.forward=original_forward;diff.p_mean_variance=original_pm
            pair[label]={'z':z.permute(0,2,1).detach().cpu().numpy(),'outer':outer,'net':netrows,'pm':pmrows}
            result[label].append(norm_world(z.permute(0,2,1),ae,mean,std))
        captured[seed]=pair
        print('completed',a.arm,a.weight,seed,flush=True)

    # Compare regenerated worlds against the exact archived output. Hooks must be observational only.
    parity=[]
    for si,seed in enumerate(SEEDS):
        for cond in ('baseline','edited'):
            k=f'{a.arm}_{a.weight}_{seed}_'+('original' if cond=='baseline' else 'localized')
            diff=np.abs(result[cond][si]-saved[k])
            parity.append({'seed':seed,'condition':cond,'max_abs_world_m':float(diff.max()),'mean_abs_world_m':float(diff.mean())})
    # Direct/indirect token hybrids and compact stage traces.
    localrows=[]; tokenrows=[]; trancerows=[]; projrows=[]; decomp=[]
    raw_states=saved['original_states']; edit_states=saved['localized_states']
    pairmetric={}
    for seed in SEEDS:
        b=captured[seed]['baseline']; e=captured[seed]['edited']
        zb,ze=b['z'],e['z']; changed=(model.contact_condition(geom,state0,49)!=model.contact_condition(geom,state1,49)).any(-1).cpu().numpy()
        hybrids=[zb,zb.copy(),ze.copy(),ze]
        hybrids[1][changed]=ze[changed]; hybrids[2][changed]=zb[changed]
        decoded=[norm_world(torch.as_tensor(x,device=dev),ae,mean,std) for x in hybrids]
        worlds={'original':decoded[0],'direct_only':decoded[1],'indirect_only':decoded[2],'complete':decoded[3]}
        for name,w in worlds.items():
            mrows=cc.localized_motion_metrics(w,raw_states,saved['geometry'],lengths,episodes,'target_interior')
            orows=cc.localized_motion_metrics(w,raw_states,saved['geometry'],lengths,episodes,'opposite_interior')
            rrows=cc.localized_motion_metrics(w,raw_states,saved['geometry'],lengths,episodes,'root_interior')
            for i,ep in enumerate(episodes):
                localrows.append({'seed':seed,'arm':a.arm,'weight':a.weight,'panel_index':int(idx[i]),'direction':ep['direction'],'target_foot':('left','right')[ep['side']], 'phase':name,
                    'target_support_speed_m_s':mrows[i]['support_horizontal_speed_m_s'],'target_ankle_speed_m_s':mrows[i]['ankle_speed_m_s'],'target_toe_speed_m_s':mrows[i]['toe_speed_m_s'],'target_support_height_m':mrows[i]['support_height_m'],
                    'target_net_displacement_m':mrows[i]['net_support_displacement_m'],'opposite_support_speed_m_s':orows[i]['support_horizontal_speed_m_s'],'root_speed_m_s':rrows[i]['root_speed_m_s'],'root_travel_m':rrows[i]['root_travel_m']})
        # Contact support and root/relative world velocity decomposition for the requested edge interval.
        for i,ep in enumerate(episodes):
            side=ep['side'];st=torch.as_tensor(raw_states[i:i+1],device=dev,dtype=torch.long)
            ws=[]
            for name in ('original','complete'):
                q=torch.as_tensor(worlds[name][i:i+1],device=dev)
                ankle=q[:,:,[7,8]].transpose(1,2).reshape(2,196,3);toe=q[:,:,[10,11]].transpose(1,2).reshape(2,196,3)
                points,_,_=foot_measurements(ankle,toe,torch.as_tensor(saved['geometry'][i].reshape(2,6),device=dev))
                support=points.reshape(1,2,196,3,3).gather(3,support_indices(st)[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)[0,side]
                root=q[0,:,0]; ws.append((support,root))
            aS,aR=ws[0];dS,dR=ws[1];s=ep['start_frame'];ee=ep['end_frame_exclusive']-1
            vS=(aS[s+1:ee+1]-aS[s:ee])*20;vR=(aR[s+1:ee+1]-aR[s:ee])*20
            vSr=(dS[s+1:ee+1]-dS[s:ee])*20;vRr=(dR[s+1:ee+1]-dR[s:ee])*20
            # Root-relative world support point includes heading through world-space subtraction.
            vRel=vS-vR;vRelr=vSr-vRr;dsv=vSr-vS;drv=vRr-vR;drel=vRelr-vRel
            ref=vS[:,[0,2]];dv=dsv[:,[0,2]];dr=drv[:,[0,2]];drl=drel[:,[0,2]]
            direction=ref/(ref.norm(dim=-1,keepdim=True)+1e-12)
            decomp.append({'seed':seed,'arm':a.arm,'weight':a.weight,'panel_index':int(idx[i]),'direction':ep['direction'],'interior_edges':len(ref),
              'support_delta_speed_vector_m_s':float(dv.mean(0).norm()),'root_delta_speed_vector_m_s':float(dr.mean(0).norm()),'relative_delta_speed_vector_m_s':float(drl.mean(0).norm()),
              'signed_support_projection_m_s':float((dv*direction).sum(-1).mean()),'signed_root_projection_m_s':float((dr*direction).sum(-1).mean()),'signed_relative_projection_m_s':float((drl*direction).sum(-1).mean()),
              'support_speed_change_m_s':float(vSr[:,[0,2]].norm(dim=-1).mean()-ref.norm(dim=-1).mean()),
              'decomposition_max_abs_m_s':float((dsv-drv-drel).abs().max())})

        # MAR context and committed-latent propagation, grouped by exact generation round.
        for r,(rb,re) in enumerate(zip(b['outer'],e['outer'])):
            assert np.array_equal(rb['mask'],re['mask'])
            mask=rb['mask']; dif=(re['latents']-rb['latents']); dnorm=np.linalg.norm(dif,axis=-1)
            input_delta=np.linalg.norm(re['input']-rb['input'],axis=-1)
            hidden_delta=np.linalg.norm(re['mar']-rb['mar'],axis=-1)
            for i in range(len(idx)):
                aff=changed[i]; m=mask[i]
                # Final commitment round for token j is the last round at which it is masked.
                commit=(m if r==17 else (m & ~e['outer'][r+1]['mask'][i]))
                trancerows.append({'seed':seed,'arm':a.arm,'weight':a.weight,'panel_index':int(idx[i]),'round':r,
                    'masked_tokens':int(m.sum()),'direct_tokens_masked':int((m&aff).sum()),'newly_committed_tokens':int(commit.sum()),
                    'committed_direct_tokens':int((commit&aff).sum()),'input_context_delta_mean':float(input_delta[i].mean()),
                    'mar_hidden_all_delta_mean':float(hidden_delta[i].mean()),
                    'mar_hidden_affected_delta_mean':float(hidden_delta[i,aff].mean()) if aff.any() else None,
                    'mar_hidden_unaffected_delta_mean':float(hidden_delta[i,~aff].mean()) if (~aff).any() else None,
                    'diffmlp_output_affected_delta_mean':float(dnorm[i,aff&m].mean()) if (aff&m).any() else None,
                    'diffmlp_output_unaffected_delta_mean':float(dnorm[i,m&~aff].mean()) if (m&~aff).any() else None,
                    'new_commit_delta_mean':float(dnorm[i,commit].mean()) if commit.any() else None})
            # token-level final latent difference; directly edited condition tokens vs rest.
        dz=np.linalg.norm(ze-zb,axis=-1)
        for i in range(len(idx)):
            for tok in range(49):tokenrows.append({'seed':seed,'arm':a.arm,'weight':a.weight,'panel_index':int(idx[i]),'token':tok,'direct_condition_token':bool(changed[i,tok]),'final_latent_delta_norm':float(dz[i,tok])})
        # Paired inner traces: summarize x_k and predicted x0 differences by round and t.
        bi={(x['outer'],int(x['t'][0]),tuple(map(tuple,x['pos']))):x for x in b['net']}
        ei={(x['outer'],int(x['t'][0]),tuple(map(tuple,x['pos']))):x for x in e['net']}
        bp={(x['outer'],int(x['t'][0]),tuple(map(tuple,x['pos']))):x for x in b['pm']}
        ep={(x['outer'],int(x['t'][0]),tuple(map(tuple,x['pos']))):x for x in e['pm']}
        for key in bi.keys() & ei.keys():
            x,y=bi[key],ei[key]
            if x['x'].shape!=y['x'].shape:continue
            dx=y['x']-x['x'];dy=y['x0']-x['x0'];pos=np.asarray(key[2]);
            dpc=y['pc']-x['pc'];dproj=y['p_proj']-x['p_proj']
            mean_diff=np.linalg.norm(ep[key]['mean']-bp[key]['mean'],axis=-1) if key in bp and key in ep else None
            for i in range(len(idx)):
                take=pos[:,0]==i
                if not take.any(): continue
                xx=dx[take];yy=dy[take];cos=np.sum(xx*yy,axis=-1)/(np.linalg.norm(xx,axis=-1)*np.linalg.norm(yy,axis=-1)+1e-12)
                trancerows.append({'seed':seed,'arm':a.arm,'weight':a.weight,'panel_index':int(idx[i]),'round':key[0],'inner_t':key[1],
                    'masked_tokens':int(take.sum()),'direct_tokens_masked':int(take.sum()),'newly_committed_tokens':None,'committed_direct_tokens':None,
                    'input_context_delta_mean':float(np.linalg.norm(xx,axis=-1).mean()),
                    'mar_hidden_all_delta_mean':None,'mar_hidden_affected_delta_mean':None,'mar_hidden_unaffected_delta_mean':None,
                    'diffmlp_output_affected_delta_mean':float(np.linalg.norm(yy,axis=-1).mean()),'diffmlp_output_unaffected_delta_mean':None,
                    'new_commit_delta_mean':None,'inner_x_delta_norm_mean':float(np.linalg.norm(xx,axis=-1).mean()),
                    'inner_x0_delta_norm_mean':float(np.linalg.norm(yy,axis=-1).mean()),'reverse_mean_delta_norm_mean':float(mean_diff[take].mean()) if mean_diff is not None else None,
                    'inner_x_to_x0_delta_cosine_mean':float(np.nanmean(cos)),
                    'inner_x0_to_final_token_delta_cosine_mean':float(np.nanmean(np.sum(yy*(ze-zb)[pos[take,0],pos[take,1]],axis=-1)/(np.linalg.norm(yy,axis=-1)*np.linalg.norm((ze-zb)[pos[take,0],pos[take,1]],axis=-1)+1e-12))),
                    'physical_condition_delta_norm_mean':float(np.linalg.norm(dpc[take],axis=-1).mean()),
                    'projected_condition_delta_norm_mean':float(np.linalg.norm(dproj[take],axis=-1).mean()),
                    'projected_condition_norm_mean':float(np.linalg.norm(x['p_proj'][take],axis=-1).mean()),
                    'context_time_condition_norm_mean':float(np.linalg.norm(x['ctx_time'][take],axis=-1).mean())})
        # Projection differences are exact at a shared physical condition; weight columns are recorded explicitly.
        w=net.physical_embed.weight.detach().cpu().numpy()
        for i in range(len(idx)):
            dpc=(model.contact_condition(geom,state1,49)[i]-model.contact_condition(geom,state0,49)[i]).detach().cpu().numpy()
            for tok in np.flatnonzero(changed[i]):
                projrows.append({'seed':seed,'arm':a.arm,'weight':a.weight,'panel_index':int(idx[i]),'token':int(tok),'condition_delta_norm':float(np.linalg.norm(dpc[tok])),
                    'projected_delta_norm':float(np.linalg.norm(w@dpc[tok]))})
    stateproj=[]
    for foot in range(2):
        for region,stick,slide in (('flat',1,2),('forefoot',3,4),('toe_tip',5,6)):
            for offset in range(4):
                astate=torch.zeros((1,2,4),device=dev,dtype=torch.long); bstate=astate.clone()
                astate[:,foot,offset]=stick; bstate[:,foot,offset]=slide
                da=(model.contact_condition(geom[:1],bstate,1)-model.contact_condition(geom[:1],astate,1))[0,0]
                stateproj.append({'arm':a.arm,'weight':a.weight,'foot':('left','right')[foot],'region':region,'offset':offset,
                    'condition_delta_norm':float(da.norm().cpu()),'projected_delta_norm':float((net.physical_embed.weight@da).norm().detach().cpu())})
    prefix=f'stage6_{a.arm}_{a.weight}'
    def write(name,rows):
        if not rows:return
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (outdir/f'{prefix}_{name}.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)
    write('parity',parity);write('hybrid_per_motion',localrows);write('outer_trace',trancerows);write('final_token_delta',tokenrows);write('projection',projrows);write('state_projection',stateproj);write('root_relative',decomp)
    meta={'arm':a.arm,'weight':a.weight,'checkpoint':str(ckpath),'checkpoint_sha256':ckhash,'array_sha256':sha(ARRAY),'parity':parity,'device':torch.cuda.get_device_name(dev),'seconds':time.perf_counter()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(dev),'peak_reserved_bytes':torch.cuda.max_memory_reserved(dev),'physical_embed_norm':float(net.physical_embed.weight.detach().norm().cpu())}
    (outdir/f'{prefix}_run.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True);p.add_argument('--weight',choices=['raw','ema'],required=True);p.add_argument('--device',default='cuda:0');run(p.parse_args())
