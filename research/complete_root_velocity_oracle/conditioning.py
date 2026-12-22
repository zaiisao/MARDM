"""Fixed-panel checks for learned velocity response, before physics training."""
import json
import numpy as np
import torch
from models.MARDM import MARDM
from research.complete_root_velocity_oracle.common import panel_batches,variant_velocity,root_velocity
from research.oracle_root_velocity.probe import components

@torch.no_grad()
def teacher_check(s,val):
    was=s.m.training;s.m.eval();rows=[]
    with torch.random.fork_rng(devices=[s.d.index]):
        for start,batch,_,raw,ref,lens,st,v,txt,g in panel_batches(s,val,[0,20,40]):
            l=lens//4
            z=s.ae.encode((raw-s.mu)/s.sd)
            torch.manual_seed(92000+start);torch.cuda.manual_seed_all(92000+start)
            _,pred,mask,valid,vlb=MARDM.forward_loss(s.m,z,txt,l,geometry=g,
                contact_states=st[...,:int(l.max())*4],root_velocity=v,
                return_prediction=True,return_vlb=True)
            mse=((pred-z[None]).square()*valid[None,:,None,:]).sum()/(valid.sum()*z.shape[1]*pred.shape[0])
            rows.append(dict(start=start,reconstruction=float(vlb),native_mse=float(mse)))
    s.m.train(was);s.m.clip_model.eval()
    return rows

@torch.no_grad()
def verify_generation(s,val):
    was=s.m.training;s.m.eval();rows=[]
    with torch.random.fork_rng(devices=[s.d.index]):
        for start,batch,_,raw,ref,lens,st,v,txt,g in panel_batches(s,val,[0,20,40]):
            l=lens//4;T=int(l.max())*4;st=st[...,:T];v=v[:,:T]
            gt=components(ref[:,:T],g,st,lens)
            outputs={}
            for kind in ('correct','zero','half','increased','shifted'):
                cond=variant_velocity(v,lens,kind)
                torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
                pri=torch.rand(len(batch),int(l.max()),device=s.d)
                z=s.m.generate(txt,l,18,1.,geometry=g,contact_states=st,
                               initial_priorities=pri,root_velocity=cond)
                world=__import__('utils.motion_process',fromlist=['recover_from_ric']).recover_from_ric(
                    s.ae.decode_for_valid_lengths(z,l)*s.sd+s.mu,22)
                p=components(world,g,st,lens)
                outputs[kind]=p
            for j,r in enumerate(batch):
                mask=gt['stick'][j]
                if not mask.any():continue
                target=gt['vf'][j][mask]
                vr=gt['vr'][j][mask]
                correct=outputs['correct']['vf'][j][mask]
                zero=outputs['zero']['vf'][j][mask]
                delta=correct-zero
                def rms(x):return float(x.square().sum(-1).mean().sqrt()*100)
                denom=float(vr.square().sum())
                row=dict(source=r['source'],caption=r['caption'],
                    correct_minus_zero_relative_change_cm_s=rms(delta),
                    response_projection=float((delta*(-vr)).sum())/denom if denom>1e-8 else None,
                    variants={})
                for kind,p in outputs.items():
                    vf=p['vf'][j][mask]
                    row['variants'][kind]=dict(relative_error_cm_s=rms(vf-target),
                        change_from_correct_cm_s=rms(vf-correct),
                        oracle_stick_cm_s=rms(vr+vf))
                rows.append(row)
    s.m.train(was);s.m.clip_model.eval()
    def diff(kind):
        return np.array([r['variants'][kind]['relative_error_cm_s']-
                         r['variants']['correct']['relative_error_cm_s'] for r in rows])
    def ci(x):
        rng=np.random.default_rng(91019)
        ix=rng.integers(len(x),size=(10000,len(x)))
        return dict(mean=float(x.mean()),ci95=np.quantile(x[ix].mean(1),[.025,.975]).tolist())
    comparisons={k:ci(diff(k)) for k in ('zero','half','increased','shifted')}
    projections=[r['response_projection'] for r in rows if r['response_projection'] is not None]
    projection=ci(np.array(projections)) if projections else None
    gate=(comparisons['zero']['ci95'][0]>0 and comparisons['shifted']['mean']>0
          and projection is not None and projection['ci95'][0]>0)
    return dict(rows=rows,relative_error_advantage_cm_s=comparisons,
        response_projection=projection,passed=bool(gate),
        gate='Correct vs zero relative-error improvement CI lower > 0, correct vs shifted mean improvement > 0, '
             'and projection of correct-minus-zero relative velocity onto negative GT root velocity CI lower > 0.',
        scope='12 fixed panel sources at archive batch starts 0,20,40; fixed plans and sampler noise.')
