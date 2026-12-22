"""Terminal per-motion latent fit with historical fixed-intent teacher and trust screen."""
import numpy as np
import torch
from models.canonical_objective import generation_regularizers
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK
from utils.motion_process import recover_from_ric,recover_root_rot_pos
from .historical import bone_lengths_torch

def decode(s,z):
    ph=s.ae.decode(z).float()*s.sd+s.mu
    return ph,recover_from_ric(ph,22)

def episodes(world,g,states):
    # Each persistent transition uses the destination landmark at both endpoints.
    a=world[:,[7,8]].transpose(0,1)
    t=world[:,[10,11]].transpose(0,1)
    pts=support_point_positions(a,t,g.reshape(2,6))
    ix=support_indices(states[:,1:])[...,None,None].expand(-1,-1,1,3)
    u=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)[...,[0,2]]*20
    mask=classify_contact_transitions(states[:,:-1],states[:,1:])==STICK
    rows={}
    for foot in range(2):
        m=mask[foot].cpu().numpy().astype(np.int8)
        diff=np.diff(np.pad(m,(1,1)))
        for lo,hi in zip(np.flatnonzero(diff==1),np.flatnonzero(diff==-1)):
            speeds=u[foot,lo:hi].norm(dim=-1)
            # Integral of world support velocity, including the initial point.
            path=torch.cat([u.new_zeros(1,2),(u[foot,lo:hi]*.05).cumsum(0)])
            distance=path.norm(dim=-1)
            sm=torch.nn.functional.avg_pool1d(
                torch.nn.functional.pad(path.T[None],(2,2),mode='replicate'),5,stride=1)[0].T
            rows[f'{foot}:{lo}:{hi}']=dict(speed=float(speeds.mean()),peak=float(distance.max()),
                rms=float(distance.square().mean().sqrt()),endpoint=float(distance[-1]),
                temporary_return=float((distance.max()-distance[-1]).clamp_min(0)),
                pairwise=float(torch.cdist(path,path).max()),
                jitter=float((path-sm).square().sum(-1).mean().sqrt()),duration=(hi-lo)*.05)
    return rows

def movement(w,st):
    root=w[:,0,[0,2]]
    rel=w-w[:,0:1]
    vel=torch.diff(w,dim=0)*20
    rv=torch.diff(rel,dim=0)*20
    swing=(st[:,:-1]==0)&(st[:,1:]==0)
    foot=vel[:,[7,8]].transpose(0,1)
    return dict(root_speed=float(torch.diff(root,dim=0).norm(dim=-1).mean()*20),
        root_travel=float(torch.diff(root,dim=0).norm(dim=-1).sum()),
        swing=float(foot[swing].norm(dim=-1).mean()) if swing.any() else None,
        relative_body=float(rv.norm(dim=-1).mean()),body=float(vel.norm(dim=-1).mean()))

def physics(s,ph,g,st):
    # Reuse the fixed-path Eq. 51 Gaussian NLL, including normalizers.
    from models.PhysMARD import PhysMARD
    world=recover_from_ric(ph.float(),22)
    length=torch.tensor([ph.shape[1]],device=ph.device)
    terms=PhysMARD.contact_sticking_residual(world,g.reshape(1,2,6),st[None],length,
        contact_calibration=s.teacher.scales(),return_terms=True,full_geometry=True)
    # Historical probit clearance likelihood at the terminal (t=0) endpoint.
    penetration=s.m.ground_penetration_nll(world,length,torch.zeros_like(length))
    return dict(height=float(terms['height_nll'].mean()),pitch=float(terms['pitch_nll'].mean()),
        velocity=float(terms['velocity_nll'].mean()),penetration=float(penetration))

def compare_motion(s,ph0,w0,ph,w):
    non=[j for j in range(22) if j not in (4,5,7,8,10,11)]
    q0,_=recover_root_rot_pos(ph0);q,_=recover_root_rot_pos(ph)
    dq=(q-q0).norm(dim=-1)
    root=float((w[:,0]-w0[:,0]).square().mean().sqrt())
    other=float((w[:,non]-w0[:,non]).square().mean().sqrt())
    bone=float((bone_lengths_torch(w)-bone_lengths_torch(w0)).abs().max())
    return dict(root_rmse=root,noncontact_rmse=other,bone_max=bone,
        orientation_quaternion_max=float(dq.max()),
        trajectory_rmse=float((w[:,0,[0,2]]-w0[:,0,[0,2]]).square().mean().sqrt()),
        pose_rmse=float((w-w0).square().mean().sqrt()))

def correct(s,z0,g,st,steps=200):
    """Only the temporary latent is optimized. All network parameters remain frozen."""
    with torch.no_grad():
        ph0,w0=decode(s,z0);w0=w0[0];ph0=ph0[0]
        base_eps=episodes(w0,g,st);base_phys=physics(s,ph0[None],g,st)
        base_move=movement(w0,st)
        reach={}
    if not base_eps:
        return z0,dict(alpha=0.,reason='no_sticking',reach=reach,episodes_before=base_eps,
            episodes_after=base_eps,physics_before=base_phys,physics_after=base_phys,
            movement_before=base_move,movement_after=base_move)
    # Historical F2: stop root feature gradients while keeping full RIC forward.
    sdv=torch.as_tensor(s.teacher.scales()['stick_speed_sd'],device=z0.device)
    mask=classify_contact_transitions(st[:,:-1],st[:,1:])==STICK
    def velocity(w):
        pts=support_point_positions(w[:,[7,8]].transpose(0,1),
            w[:,[10,11]].transpose(0,1),g.reshape(2,6))
        ix=support_indices(st[:,1:])[...,None,None].expand(-1,-1,1,3)
        return (pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)[...,[0,2]]*20
    with torch.no_grad():
        base_rms=velocity(w0)[mask].square().sum(-1).mean().sqrt()
    with torch.enable_grad():
        z=torch.nn.Parameter(z0.detach().clone())
        opt=torch.optim.Adam([z],lr=.01)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            ph,_=decode(s,z)
            features=ph[0]
            detached=torch.cat([features[...,:4].detach(),features[...,4:]],dim=-1)
            w=recover_from_ric(detached,22)
            u=velocity(w)[mask]
            if float(u.detach().square().sum(-1).mean().sqrt()) <= .75*float(base_rms):
                break
            loss=.5*(u/sdv).square().sum()
            loss.backward();opt.step()
        fitted=z.detach()
    def mean_speed(ep):return np.mean([v['speed'] for v in ep.values()])
    candidates=[];best=z0;best_alpha=0.;best_score=sum(base_phys.values())
    best_record=None
    with torch.no_grad():
        for alpha in np.linspace(0,1,9)[1:]:
            zz=z0+float(alpha)*(fitted-z0)
            ph,w=decode(s,zz);w=w[0];ph=ph[0]
            ep=episodes(w,g,st);phys=physics(s,ph[None],g,st)
            move=movement(w,st);dist=compare_motion(s,ph0,w0,ph,w)
            # Preserve historical 5 mm RMS root/noncontact and 10 mm max bone limits.
            # Reject deterioration in any individual sticking episode, including the other foot.
            worse=[k for k in base_eps if ep[k]['speed']>base_eps[k]['speed']+1e-6
                   or ep[k]['peak']>base_eps[k]['peak']+1e-6]
            motion_ok=all(base_move[k] is None or base_move[k]<1e-6 or
                abs(move[k]-base_move[k])<=.1*base_move[k]
                for k in ('root_speed','root_travel','swing','relative_body','body'))
            feasible=(dist['root_rmse']<=.005 and dist['noncontact_rmse']<=.005 and
                dist['bone_max']<=.01 and not worse and motion_ok and
                phys['penetration']<=base_phys['penetration']+1e-6)
            score=sum(phys.values())
            candidates.append(dict(alpha=float(alpha),feasible=bool(feasible),worse_episodes=worse,
                physical=phys,distortion=dist,movement_ok=bool(motion_ok)))
            if feasible and mean_speed(ep)<mean_speed(base_eps) and score<best_score:
                best=zz;best_alpha=float(alpha);best_score=score
        ph,w=decode(s,best);w=w[0];ph=ph[0]
        record=dict(alpha=best_alpha,reason='accepted' if best_alpha else 'no_feasible_improvement',
            reach=reach,episodes_before=base_eps,episodes_after=episodes(w,g,st),
            physics_before=base_phys,physics_after=physics(s,ph[None],g,st),
            movement_before=base_move,movement_after=movement(w,st),
            distortion=compare_motion(s,ph0,w0,ph,w),candidates=candidates)
    return best.detach(),record
