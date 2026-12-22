"""Supplement final matched generation with the duration-matched other-source condition."""
import argparse
from pathlib import Path
import torch
import gzip,json
from models.root_velocity_oracle import root_velocity,enforce_root_velocity
from utils.motion_process import recover_from_ric
from research.upstream_aligned_continuation.run import Setup,CACHE,load_semantic
from research.complete_root_velocity_oracle.run import load_start
from research.complete_root_velocity_oracle.common import extra_measure
from research.joint_velocity_conditioning.diagnostics import prepare_panel,direction,rms
from research.oracle_root_velocity.probe import components

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    d=torch.device(a.device);s=Setup(d,0.);load_start(s);s.m.eval()
    s.m.DiffMLPs.net.enable_root_velocity()
    ck=torch.load(a.run/'checkpoint.pt',map_location='cpu',weights_only=False)
    assert ck['step']==1000
    s.m.DiffMLPs.net.load_state_dict(ck['network'],strict=False);del ck
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    panel=prepare_panel(s,val);sem=load_semantic(d);rows=[];responses=[]
    sc={k:float(v) for k,v in s.teacher.scales().items()}
    for start,batch,raw,ref,lens,st,v,ov,txt,g,_ in panel:
        l=lens//4;T=int(l.max())*4;st=st[...,:T];ps={};worlds={}
        for name,vel in [('correct',v[:,:T]),('other',ov[:,:T])]:
            torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
            pri=torch.rand(len(batch),int(l.max()),device=d)
            z=s.m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=pri,root_velocity=vel)
            dec=s.ae.decode_for_valid_lengths(z,l);w=recover_from_ric(dec*s.sd+s.mu,22)
            worlds[name]=w;ps[name]=components(w,g,st,lens)
            if name=='correct':continue
            scores=torch.nn.functional.cosine_similarity(sem.encode_motion(dec,lens),
                sem.encode_text([r['caption'] for r in batch])).tolist()
            fixed=enforce_root_velocity(w,vel)
            for j,L in enumerate(lens.tolist()):
                for mode,ww in [('native',w[j,:L]),('enforced',fixed[j,:L])]:
                    row=extra_measure(ww,ref[j,:L],g[j],st[j,:,:L],sc)
                    row.update(source=batch[j]['source'],condition='other',root_mode=mode,
                        text_cosine=scores[j],text_score_basis='native latent',
                        supplied_root_error_cm_s=rms(root_velocity(ww[None])[0,1:]-vel[j,1:L]),
                        enforced_max_error_m_s=float((root_velocity(fixed[j:j+1,:L])[0,1:]-vel[j,1:L]).abs().max()))
                    rows.append(row)
        for j,r in enumerate(batch):
            mask=ps['correct']['stick'][j]
            if not mask.any():continue
            dv=-(v[j,1:T]-ov[j,1:T]);expect=dv[None].expand(2,-1,-1)[mask]
            delta=ps['correct']['vf'][j][mask]-ps['other']['vf'][j][mask]
            dr=ps['correct']['vr'][j][mask]-ps['other']['vr'][j][mask]
            responses.append(dict(source=r['source'],condition='other',relative_change_cm_s=rms(delta),
                direction=direction(delta,expect),native_root_change_cm_s=rms(dr),
                native_root_direction=direction(dr,-expect)))
    with gzip.open(a.run/'generation_other.json.gz','wt') as f:json.dump(dict(rows=rows,responses=responses),f,allow_nan=False)
if __name__=='__main__':main()
