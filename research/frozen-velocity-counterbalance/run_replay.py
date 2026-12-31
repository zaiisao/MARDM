"""Frozen native-path velocity-counterbalance diagnostic; never steps training state."""
import argparse, copy, csv, hashlib, json, math, random, resource, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/human-rewrite-gradient-conflict"))
import run as training
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import foot_measurements, horizontal_support_velocities, support_indices
from utils.motion_process import recover_from_ric
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "constrained-gradient-intervention"))
from projection import project_halfspaces

CKPT = Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")
EXPECTED = "0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1"
CPIDM = 0.0003890523122530724
TIMES = (0, 1, 12, 24, 40, 49, -1)
SEED_BASE = 731904


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_params(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def finite_json(x):
    if isinstance(x, float) and not math.isfinite(x): return None
    if isinstance(x, dict): return {k: finite_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [finite_json(v) for v in x]
    if isinstance(x, np.generic): return finite_json(x.item())
    return x


def motion_family(caption):
    text=str(caption).lower()
    if "slide" in text or "sliding" in text: return "slide"
    if "run" in text or "jog" in text: return "run"
    if "dance" in text: return "dance"
    if "jump" in text or "leap" in text or "hop" in text: return "jump"
    if "walk" in text or "step" in text or "stroll" in text: return "walk"
    if "stand" in text or "still" in text or "idle" in text: return "stand"
    return "other"


def candidate_blocks(x, y, states, lengths, foot_indices=None):
    """Block support velocities by foot and exact persistent AIR/SLIDE state."""
    # x,y: [batch,foot,edge,2], states [batch,foot,frame]
    blocks = []
    bsz, feet, edges, _ = x.shape
    for bi in range(bsz):
        edge_n = max(0, int(lengths[bi]) - 1)
        for fi in range(feet):
            st = states[bi, fi]
            for state in (0, 1, 2, 3, 4, 5, 6):
                valid = (st[:-1] == state) & (st[1:] == state)
                valid = valid[:edge_n].detach().cpu().numpy().astype(bool)
                ids = np.flatnonzero(valid)
                if not len(ids): continue
                # Split exact state into contiguous episodes, then non-overlapping 8-edge blocks.
                cuts = np.flatnonzero(np.diff(ids) != 1) + 1
                for episode in np.split(ids, cuts):
                    for lo in range(0, len(episode), 8):
                        chunk = episode[lo:lo + 8]
                        idx = torch.as_tensor(chunk, device=x.device, dtype=torch.long)
                        blocks.append((bi, fi, state, idx, x[bi, fi].index_select(0, idx),
                                       y[bi, fi].index_select(0, idx)))
    return blocks


FIVE_OBJECTIVE_NAMES = ("STICK_speed", "AIR_over", "AIR_under", "SLIDE_over", "SLIDE_under")


def five_objective_masks(x4, y4, state4, lengths, r, b):
    """Detached edge membership for the five observable speed objectives."""
    states0, states1 = state4[..., :-1], state4[..., 1:]
    edge_n = lengths.reshape(r, b) - 1
    valid = torch.arange(x4.shape[-2], device=x4.device)[None, None, None, :] < edge_n[:, :, None, None]
    persistent = (states0 == states1) & valid
    state = states1
    speed = torch.linalg.vector_norm(x4, dim=-1)
    ref_speed = torch.linalg.vector_norm(y4, dim=-1)
    error = (speed - ref_speed).detach()
    stick = persistent & ((state == 1) | (state == 3) | (state == 5))
    air = persistent & (state == 0)
    slide = persistent & ((state == 2) | (state == 4) | (state == 6))
    masks = (stick, air & (error > .05), air & (error < -.05),
             slide & (error > .05), slide & (error < -.05))
    return tuple(m.detach() for m in masks), speed, ref_speed, error


def five_objective_values(x4, y4, masks):
    speed = torch.linalg.vector_norm(x4, dim=-1)
    ref = torch.linalg.vector_norm(y4, dim=-1)
    vals = []
    for i, mask in enumerate(masks):
        if not bool(mask.any()):
            vals.append(None)
        elif i == 0:
            vals.append(speed[mask].mean())
        else:
            vals.append((speed - ref).abs()[mask].mean())
    return vals


def q_inner(x, y, rho):
    n = x.shape[0]
    xm, ym = x.mean(0), y.mean(0)
    return n * (xm * ym).sum() + rho * ((x - xm) * (y - ym)).sum()


def signed_block(x, y, tau, rho=.25):
    n = x.shape[0]
    e = x - y
    em = e.mean(0)
    quad = n * em.square().sum() + rho * (e - em).square().sum()
    nll = quad / (2 * tau * tau) + n * math.log(2 * math.pi * tau * tau) - (n - 1) * math.log(rho)
    return nll


def amplitude_features(x):
    n = x.shape[0]
    coherent = torch.linalg.vector_norm(x.sum(0) / math.sqrt(n))
    variation = torch.linalg.vector_norm(x - x.mean(0))
    return torch.stack((coherent, variation))


def amplitude_block(x, y, tau):
    fx, fy = amplitude_features(x), amplitude_features(y)
    nll = (fx - fy).square().sum() / (2 * tau * tau) + math.log(2 * math.pi * tau * tau)
    if x.shape[0] == 1: nll = nll - .5 * math.log(2 * math.pi * tau * tau)
    return nll


def amplitude_component(blocks, tau_flat, denominator, precision, state_filter):
    if precision <= 0: return torch.zeros((),device=tau_flat.device,dtype=tau_flat.dtype)
    total=[]; tau_factor=math.sqrt(precision)
    for n in range(1,9):
        items=[block for block in blocks if len(block[3])==n and state_filter(block[2])]
        if not items:continue
        bx=torch.stack([q[4] for q in items]);by=torch.stack([q[5] for q in items])
        btau=torch.stack([tau_flat[q[0]] for q in items])/tau_factor
        fx=torch.stack((torch.linalg.vector_norm(bx.sum(1)/math.sqrt(n),dim=-1),torch.linalg.vector_norm(bx-bx.mean(1,keepdim=True),dim=(1,2))),dim=-1)
        fy=torch.stack((torch.linalg.vector_norm(by.sum(1)/math.sqrt(n),dim=-1),torch.linalg.vector_norm(by-by.mean(1,keepdim=True),dim=(1,2))),dim=-1)
        nll=(fx-fy).square().sum(-1)/(2*btau.square())+torch.log(2*math.pi*btau.square())*(.5 if n==1 else 1.)
        total.append(nll.sum())
    return sum(total,torch.zeros((),device=tau_flat.device,dtype=tau_flat.dtype))/denominator


def block_scalars(x, y, tau, rho):
    # Scale derivatives and optimum scales for movement-direction diagnostics.
    n = len(x); xm = x.mean(0); ym = y.mean(0)
    e = x - y; em = e.mean(0)
    qx = n * (em * xm).sum() + rho * ((e - em) * (x - xm)).sum()
    d1 = qx / (tau * tau)
    den1 = q_inner(x, x, rho)
    a1 = q_inner(x, y, rho) / den1 if float(den1.detach()) > 1e-18 else None
    fx, fy = amplitude_features(x), amplitude_features(y)
    d2 = ((fx - fy) * fx).sum() / (tau * tau)
    den2 = fx.square().sum()
    a2 = (fx * fy).sum() / den2 if float(den2.detach()) > 1e-18 else None
    return float(d1.detach()), float(d2.detach()), (float(a1.detach()) if a1 is not None else None), (float(a2.detach()) if a2 is not None else None)


def block_scalars_np(x, y, tau, rho):
    n=len(x); xm=x.mean(0); ym=y.mean(0); e=x-y; em=e.mean(0)
    qx=n*np.dot(em,xm)+rho*np.sum((e-em)*(x-xm))
    qxx=n*np.dot(xm,xm)+rho*np.sum((x-xm)*(x-xm))
    qxy=n*np.dot(xm,ym)+rho*np.sum((x-xm)*(y-ym))
    d1=qx/(tau*tau); a1=qxy/qxx if qxx>1e-18 else None
    def feat(z): return np.asarray([np.linalg.norm(z.sum(0)/math.sqrt(n)),np.linalg.norm(z-z.mean(0))])
    fx,fy=feat(x),feat(y); q2=np.dot(fx-fy,fx)/(tau*tau); den2=np.dot(fx,fx)
    a2=np.dot(fx,fy)/den2 if den2>1e-18 else None
    return float(d1),float(q2),(None if a1 is None else float(a1)),(None if a2 is None else float(a2))


def best_lag_summary(x, y, states, lengths, state):
    """Speed-profile lag estimate on persistent exact-state episodes (positive = prediction delayed)."""
    b, feet, edges, _ = x.shape
    lags=[]
    for bi in range(b):
        n=max(0,int(lengths[bi])-1)
        for fi in range(feet):
            active=((states[bi,fi,:-1]==state)&(states[bi,fi,1:]==state))[:n].detach().cpu().numpy()
            ids=np.flatnonzero(active)
            if not len(ids): continue
            for ep in np.split(ids,np.flatnonzero(np.diff(ids)!=1)+1):
                if len(ep)<5: continue
                ix=torch.as_tensor(ep,device=x.device,dtype=torch.long)
                a=x[bi,fi].index_select(0,ix).norm(dim=-1); ref=y[bi,fi].index_select(0,ix).norm(dim=-1)
                scores=[]
                for lag in range(-4,5):
                    if lag>=0: aa,rr=a[lag:],ref[:len(ref)-lag] if lag else ref
                    else: aa,rr=a[:len(a)+lag],ref[-lag:]
                    if len(aa)<3: continue
                    score=float((aa-rr).square().mean())
                    scores.append((score,lag))
                if scores: lags.append(min(scores)[1])
    if not lags: return None,0
    return float(np.median(lags)),len(lags)


def verify_math(device, tau):
    # Analytic closed form vs explicit Gaussian, analytical gradient vs autograd/FD.
    x = torch.tensor([[.1, -.2], [.3, .1], [-.1, .2], [.2, -.1]], device=device, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[.2, -.1], [.25, .2], [-.15, .1], [.1, -.2]], device=device, dtype=torch.float64)
    rho, sd = .25, float(tau)
    e = x - y; em = e.mean(0); n = len(x)
    closed = n * em.square().sum() + rho * (e - em).square().sum()
    closed = closed / (2 * sd * sd) + n * math.log(2 * math.pi * sd * sd) - (n - 1) * math.log(rho)
    q = torch.eye(n, device=device, dtype=x.dtype) / rho + (1 - 1 / rho) * torch.ones((n, n), device=device, dtype=x.dtype) / n
    cov = sd * sd * q
    explicit = sum(torch.distributions.MultivariateNormal(x[:, d], covariance_matrix=cov).log_prob(y[:, d]) * -1 for d in range(2))
    rho1_closed = (e.square().sum() / (2 * sd * sd) + n * math.log(2 * math.pi * sd * sd))
    rho1_explicit = (-torch.distributions.Normal(x, sd).log_prob(y)).sum()
    g = torch.autograd.grad(closed, x, retain_graph=True)[0]
    rho1_gradient = torch.autograd.grad(rho1_closed, x)[0]
    analytical = (em[None, :] + rho * (e - em)) / (sd * sd)
    eps = 1e-6
    fd = torch.zeros_like(x)
    with torch.no_grad():
        for i in range(n):
            for d in range(2):
                xp=x.detach().clone(); xm=x.detach().clone(); xp[i,d]+=eps; xm[i,d]-=eps
                fd[i,d]=(signed_block(xp,y,sd,rho)-signed_block(xm,y,sd,rho))/(2*eps)
    xa = x.detach().clone().requires_grad_(True)
    la = amplitude_block(xa,y,sd)
    ga = torch.autograd.grad(la,xa)[0]
    fda = torch.zeros_like(xa)
    with torch.no_grad():
        for i in range(n):
            for d in range(2):
                xp=xa.detach().clone(); xm=xa.detach().clone(); xp[i,d]+=eps; xm[i,d]-=eps
                fda[i,d]=(amplitude_block(xp,y,sd)-amplitude_block(xm,y,sd))/(2*eps)
    zero = torch.zeros((4,2), device=device, requires_grad=True)
    stationary = amplitude_block(zero, torch.zeros_like(zero), sd)
    gz = torch.autograd.grad(stationary, zero)[0]
    reverse_c1 = float(signed_block(-x.detach(), x.detach(), sd, rho))
    reverse_c2 = float(amplitude_block(-x.detach(), x.detach(), sd))
    match1=float(signed_block(y,y,sd,rho));match1_perturbed=float(signed_block(y+.01,y,sd,rho))
    match2=float(amplitude_block(y,y,sd));match2_perturbed=float(amplitude_block(y+.01,y,sd))
    moving_x=torch.full((4,2),.01,device=device,dtype=torch.float64,requires_grad=True)
    moving_y=torch.full((4,2),.03,device=device,dtype=torch.float64)
    moving_c1=signed_block(moving_x,moving_y,sd,rho); moving_c2=amplitude_block(moving_x,moving_y,sd)
    dm1=torch.autograd.grad(moving_c1,moving_x,retain_graph=True)[0]; dm2=torch.autograd.grad(moving_c2,moving_x)[0]
    stationary_x=torch.zeros((4,2),device=device,dtype=torch.float64,requires_grad=True)
    stationary_y=torch.zeros_like(stationary_x)
    ds1=torch.autograd.grad(signed_block(stationary_x,stationary_y,sd,rho),stationary_x,retain_graph=True)[0]
    ds2=torch.autograd.grad(amplitude_block(stationary_x,stationary_y,sd),stationary_x)[0]
    shape_states=torch.tensor([[0,0,1,2,2,4,6]],device=device).reshape(1,1,-1).expand(1,2,-1)
    xx=torch.arange(6*2*2,dtype=torch.float32,device=device).reshape(1,2,6,2)
    yy=torch.zeros_like(xx)
    check_blocks=candidate_blocks(xx,yy,shape_states,torch.tensor([5],device=device))
    state_edge_pairs=sorted((q[1],q[2],q[3].tolist()) for q in check_blocks)
    results = {
        "C1_explicit_gaussian_abs_error": float((closed-explicit).abs()),
        "C1_rho1_independent_gaussian_abs_error": float((rho1_closed-rho1_explicit).abs()),
        "C1_rho1_gradient_max_abs_error": float((rho1_gradient-e/(sd*sd)).abs().max()),
        "C1_analytical_gradient_max_abs_error": float((g-analytical).abs().max()),
        "C1_finite_difference_max_abs_error": float((g-fd).abs().max()),
        "C2_finite_difference_max_abs_error": float((ga-fda).abs().max()),
        "C2_zero_stationary_gradient_norm": float(gz.norm()),
        "C1_reversed_direction_nll": reverse_c1,
        "C2_reversed_direction_nll": reverse_c2,
        "C1_matched_is_residual_minimum": bool(match1<=match1_perturbed),
        "C2_matched_is_residual_minimum": bool(match2<=match2_perturbed),
        "C2_zero_movement_nonzero_reference_gradient_norm": float(torch.autograd.grad(
            amplitude_block(zero, x.detach(), sd), zero)[0].norm()),
        "C1_slow_moving_prediction_scale_derivative": float(block_scalars(moving_x,moving_y,sd,rho)[0]),
        "C2_slow_moving_prediction_scale_derivative": float(block_scalars(moving_x,moving_y,sd,rho)[1]),
        "C1_stationary_reference_gradient_norm": float(ds1.norm()),
        "C2_stationary_reference_gradient_norm": float(ds2.norm()),
        "persistent_block_state_edges_respecting_length": state_edge_pairs,
        "left_right_swap_invariant": bool(torch.allclose(signed_block(x.detach().flip(0),y.flip(0),sd,rho),signed_block(x.detach(),y,sd,rho))),
        "stationary_reference_C1_scale_derivative": block_scalars(zero.detach()+1e-5, torch.zeros_like(zero), sd, rho)[0],
    }
    if results["C1_explicit_gaussian_abs_error"] > 1e-7 or results["C1_rho1_independent_gaussian_abs_error"] > 1e-7 or results["C1_rho1_gradient_max_abs_error"] > 1e-8 or results["C1_analytical_gradient_max_abs_error"] > 1e-8 or results["C1_finite_difference_max_abs_error"] > 2e-6 or results["C2_finite_difference_max_abs_error"] > 2e-6 or results["C1_slow_moving_prediction_scale_derivative"]>=0 or results["C2_slow_moving_prediction_scale_derivative"]>=0 or results["C1_stationary_reference_gradient_norm"]!=0 or results["C2_stationary_reference_gradient_norm"]!=0:
        raise RuntimeError(f"candidate numerical verification failed: {results}")
    return finite_json(results)


def support_velocities(decoded, lengths, mean, std, geometry):
    world = recover_from_ric(decoded.float()*std+mean, 22)
    points = support_points_from_world(world, lengths, geometry)
    return points, horizontal_support_velocities(points), None


def support_points_from_world(world, lengths, geometry):
    b, frames = world.shape[:2]
    valid = torch.arange(frames, device=world.device)[None] < torch.as_tensor(lengths, device=world.device)[:,None]
    valid = valid[:,None].expand(-1,2,-1)
    ankle = world[:,:, [7,8]].transpose(1,2)
    toe = world[:,:, [10,11]].transpose(1,2)
    ankle = torch.where(valid[...,None], ankle, torch.zeros_like(ankle))
    unit = torch.zeros_like(ankle); unit[...,0] = 1
    toe = torch.where(valid[...,None], toe, ankle+unit)
    points,_,_ = foot_measurements(ankle.reshape(b*2,frames,3),toe.reshape(b*2,frames,3),geometry.reshape(b*2,6))
    points = points.reshape(b,2,frames,3,3)
    return points


def selected_velocity(points, states):
    vel = horizontal_support_velocities(points)
    ids = support_indices(states[...,1:])
    return vel.gather(3, ids[...,None,None].expand(-1,-1,-1,1,2)).squeeze(3)


def build_world_motion(decoded, lengths, mean, std):
    world = recover_from_ric(decoded.float()*std+mean, 22)
    return world


def motion_metrics(world, states, lengths, geometry):
    b, frames = world.shape[:2]
    valid = torch.arange(frames,device=world.device)[None] < torch.as_tensor(lengths,device=world.device)[:,None]
    root = world[:,:,0][:,:,[0,2]]
    rootv = (root[:,1:]-root[:,:-1])*20
    jointv = (world[:,1:]-world[:,:-1])*20
    edgevalid = valid[:,:-1]&valid[:,1:]
    rrel = world[:,:,1:]-world[:,:,:1]
    rrelv = (rrel[:,1:]-rrel[:,:-1])*20
    jvalid = edgevalid[:,1:] & edgevalid[:,:-1]
    jitter = (jointv[:,1:]-jointv[:,:-1]).norm(dim=-1).mean(-1)
    per_source_travel=(rootv.norm(dim=-1)/20*edgevalid).sum(-1)
    rrel_rom=[]
    for bi in range(b):
        vals=rrel[bi,:max(1,int(lengths[bi]))]
        rrel_rom.append((torch.quantile(vals,.95,dim=0)-torch.quantile(vals,.05,dim=0)).norm(dim=-1).mean())
    from utils.motion_process import t2m_kinematic_chain
    bone_edges=[(chain[j],chain[j+1]) for chain in t2m_kinematic_chain for j in range(len(chain)-1)]
    bone_lengths=torch.stack([torch.linalg.vector_norm(world[:,:,a]-world[:,:,c],dim=-1) for a,c in bone_edges],dim=-1)
    bone_error=[]
    for bi in range(b):
        vals=bone_lengths[bi,:max(1,int(lengths[bi]))]
        bone_error.append((vals-vals.mean(0,keepdim=True)).abs().mean())
    out = {"root_speed_m_s":float((rootv.norm(dim=-1)*edgevalid).sum()/edgevalid.sum().clamp_min(1)),
           "root_travel_m_per_motion":float(per_source_travel.mean()),
           "root_relative_joint_rom_m":float(torch.stack(rrel_rom).mean()),
           "bone_length_temporal_deviation_m":float(torch.stack(bone_error).mean()),
           "joint_speed_m_s":float((jointv.norm(dim=-1).mean(-1)*edgevalid).sum()/edgevalid.sum().clamp_min(1)),
           "root_relative_joint_speed_m_s":float((rrelv[:,:,1:].norm(dim=-1).mean(-1)*edgevalid).sum()/edgevalid.sum().clamp_min(1)),
           "whole_body_speed_m_s":float((jointv.norm(dim=-1).mean(-1)*edgevalid).sum()/edgevalid.sum().clamp_min(1)),
           "jitter_velocity_difference_m_s2":float((jitter*jvalid).sum()/jvalid.sum().clamp_min(1))}
    if states is not None:
        pv = selected_velocity_from_world(world, lengths, states, geometry)
        points = support_points_from_world(world,lengths,geometry)
        penetration=(-points[...,1].amin(dim=-1)).relu()
        support_ids = support_indices(states[...,1:])
        selected_points = points[:,:,1:].gather(3,support_ids[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)
        previous_points = points[:,:,:-1].gather(3,support_ids[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)
        vertical_speed = (selected_points[...,1]-previous_points[...,1]).abs()*20
        s0,s1=states[...,:-1],states[...,1:]
        pers=(s0==s1)
        validfoot=edgevalid[:,None].expand(-1,2,-1)
        for label,mask in (("STICK",((s1==1)|(s1==3)|(s1==5))&pers&validfoot),("SLIDE",((s1==2)|(s1==4)|(s1==6))&pers&validfoot),("AIR",(s1==0)&pers&validfoot)):
            out[label.lower()+"_horizontal_speed_m_s"]=float(pv.norm(dim=-1)[mask].mean()) if mask.any() else None
            out[label.lower()+"_vertical_speed_m_s"]=float(vertical_speed[mask].mean()) if mask.any() else None
            per_motion=(pv.norm(dim=-1)/20*mask).sum((1,2))
            out[label.lower()+"_support_displacement_m_per_motion"]=float(per_motion.mean())
            out[label.lower()+"_penetration_fraction"]=float((penetration[:, :, :-1][mask]>0).float().mean()) if mask.any() else None
            if label=="AIR":
                clearance=points[:,:,1:].amin(dim=-2)[...,1]
                out["air_minimum_whole_foot_clearance_m"]=float(clearance[mask].mean()) if mask.any() else None
    return finite_json(out)


def c2_reference_metrics(world, reference_world, states, lengths, geometry, baseline_world, base_batch_size):
    """Per-source/foot persistent AIR/SLIDE movement metrics for the C2 replay."""
    pred = selected_velocity_from_world(world, lengths, states, geometry).detach().cpu().numpy()
    ref = selected_velocity_from_world(reference_world, lengths, states, geometry).detach().cpu().numpy()
    base = selected_velocity_from_world(baseline_world, lengths, states, geometry).detach().cpu().numpy()
    points = support_points_from_world(world, lengths, geometry)
    support_ids = support_indices(states[..., 1:])
    gather_ids = support_ids[..., None, None].expand(-1, -1, -1, 1, 3)
    support_end = points[:, :, 1:].gather(3, gather_ids).squeeze(3)
    support_start = points[:, :, :-1].gather(3, gather_ids).squeeze(3)
    support_height = support_end[..., 1].detach().cpu().numpy()
    vertical_speed = ((support_end[..., 1] - support_start[..., 1]).abs() * 20).detach().cpu().numpy()
    states_np=states.detach().cpu().numpy(); lengths_np=lengths.detach().cpu().numpy()
    rows = []
    bsz = pred.shape[0]
    for bi in range(bsz):
        edge_n = max(0, int(lengths_np[bi]) - 1)
        for fi in range(2):
            st = states_np[bi, fi]
            for state in (0, 2, 4, 6, 1, 3, 5):
                mask = (st[:-1] == state) & (st[1:] == state)
                ids = np.flatnonzero(mask[:edge_n])
                if not len(ids):
                    continue
                # Preserve the training likelihood's episode/block boundaries.
                cuts = np.flatnonzero(ids[1:] != ids[:-1] + 1) + 1
                for episode in np.split(ids, cuts):
                    for lo in range(0, len(episode), 8):
                        idx = episode[lo:lo + 8]
                        if not len(idx): continue
                        x = pred[bi, fi, idx]; y = ref[bi, fi, idx]; xb = base[bi, fi, idx]
                        speed = float(np.linalg.norm(x,axis=-1).mean()); ref_speed = float(np.linalg.norm(y,axis=-1).mean())
                        base_speed = float(np.linalg.norm(xb,axis=-1).mean())
                        before_err = abs(base_speed-ref_speed); after_err = abs(speed-ref_speed)
                        family = "AIR" if state == 0 else ("SLIDE" if state in (2,4,6) else "STICK")
                        category = ("near_stationary" if ref_speed < .02 else ("underpredicted" if base_speed < ref_speed else "overpredicted")) if family != "STICK" else "not_applicable"
                        feat_x=(np.linalg.norm(x.sum(0)/math.sqrt(len(x))),np.linalg.norm(x-x.mean(0)))
                        feat_y=(np.linalg.norm(y.sum(0)/math.sqrt(len(y))),np.linalg.norm(y-y.mean(0)))
                        net_x = x.sum(0) / 20; net_y = y.sum(0) / 20
                        path_x = np.linalg.norm(x,axis=-1).sum() / 20; path_y = np.linalg.norm(y,axis=-1).sum() / 20
                        acc = np.linalg.norm(x[1:] - x[:-1],axis=-1).mean() * 20 if len(x) > 1 else 0.0
                        heights=support_height[bi,fi,idx]; ground=abs(heights)<=.020287618041038513
                        rows.append({
                            "source_batch_item": bi % base_batch_size, "diffusion_replica": bi // base_batch_size,
                            "frame_start": int(idx[0]), "frame_end_exclusive": int(idx[-1] + 2),
                            "foot": fi, "state": state, "family": family,
                            "category_fixed_from_preupdate": category, "edges": len(idx),
                            "pred_speed_m_s": speed, "reference_speed_m_s": ref_speed,
                            "absolute_speed_error_m_s": after_err,
                            "moves_toward_reference": after_err < before_err,
                            "overshoots_from_underpredicted": category == "underpredicted" and speed > ref_speed,
                            "corrects_overprediction": category == "overpredicted" and speed < ref_speed,
                            "accelerates_further_when_overpredicted": category == "overpredicted" and speed > base_speed,
                            "baseline_speed_error_m_s": before_err,
                            "net_displacement_error_m": float(np.linalg.norm(net_x-net_y)),
                            "baseline_net_displacement_error_m": float(np.linalg.norm((xb.sum(0)-y.sum(0))/20)),
                            "coherent_amplitude_m_s": float(feat_x[0]), "reference_coherent_amplitude_m_s": float(feat_y[0]),
                            "variation_amplitude_m_s": float(feat_x[1]), "reference_variation_amplitude_m_s": float(feat_y[1]),
                            "path_length_m": float(path_x), "reference_path_length_m": float(path_y),
                            "block_acceleration_m_s2": float(acc),
                            "vertical_speed_m_s": float(vertical_speed[bi,fi,idx].mean()),
                            "selected_support_height_m": float(heights.mean()),
                            "grounded_fraction_at_existing_tolerance": float(ground.mean()),
                            "grounded_speed_m_s": float(np.linalg.norm(x,axis=-1)[ground].mean()) if family=="STICK" and ground.any() else None,
                        })
    return rows


def selected_velocity_from_world(world, lengths, states, geometry):
    return selected_velocity(support_points_from_world(world,lengths,geometry),states)


def grad_tuple(loss, params, retain=True):
    if not loss.requires_grad: return tuple(None for _ in params)
    raw=torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    # Store gradients on host memory so the retained native forward graph fits on one A6000.
    return tuple(None if g is None else g.detach().cpu() for g in raw)


def flatten_grads(gs, params):
    return torch.cat([(torch.zeros(p.numel(),dtype=p.dtype,device="cpu") if g is None else g.reshape(-1)) for p,g in zip(params,gs)])


def gradient_dot_cpu(a,b,params):
    # Concatenate once and use one contiguous BLAS dot instead of thousands of
    # small per-parameter CPU tensor operations.
    return float(torch.dot(flatten_grads(a,params).double(),flatten_grads(b,params).double()))


def scaled_gradient(base, extra, params, scale):
    out=[]
    for p,a,z in zip(params,base,extra):
        if a is None and z is None: out.append(None); continue
        aa=torch.zeros(p.shape,dtype=p.dtype) if a is None else a
        zz=torch.zeros(p.shape,dtype=p.dtype) if z is None else z
        out.append(aa+scale*zz)
    return tuple(out)


def gradient_difference(total, base, params):
    out=[]
    for p,a,z in zip(params,total,base):
        if a is None and z is None: out.append(None); continue
        aa=torch.zeros(p.shape,dtype=p.dtype) if a is None else a
        zz=torch.zeros(p.shape,dtype=p.dtype) if z is None else z
        out.append(aa-zz)
    return tuple(out)


def tuple_dot_grads(grads, displacements):
    """Accurate dot product for CPU gradient/displacement tuples."""
    value = 0.0
    for g, d in zip(grads, displacements):
        if g is not None and d is not None:
            value += float(torch.sum(g.double() * d.double()))
    return value


def tuple_norm_cpu(values):
    return math.sqrt(sum(float(torch.sum(v.double().square())) for v in values if v is not None))


def tuple_scaled(values, scale):
    return tuple(None if v is None else v * float(scale) for v in values)


def selected_flat(values, indices):
    return torch.cat([values[i].reshape(-1) for i in indices if values[i] is not None]).double().numpy()


def replace_selected(values, indices, selected):
    """Return a tuple copy with a flattened selected-parameter slice replaced."""
    out = list(values); offset = 0
    for i in indices:
        old = values[i]
        n = old.numel()
        out[i] = torch.as_tensor(selected[offset:offset+n].copy(), dtype=old.dtype).reshape(old.shape)
        offset += n
    if offset != len(selected): raise RuntimeError("selected displacement length mismatch")
    return tuple(out)


def norm(gs):
    return float(torch.sqrt(sum((g.detach().square().sum() for g in gs if g is not None), torch.zeros((),device=next((g.device for g in gs if g is not None),"cpu")))))


def cosine(a,b):
    a=a.detach().to(dtype=torch.float64); b=b.detach().to(dtype=torch.float64)
    den=a.norm()*b.norm()
    return max(-1.0,min(1.0,float(torch.dot(a,b)/den))) if float(den)>0 else None


def group_rows(model, params, gradients, base_gradient):
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    definitions={"physical_contact_embedding":lambda n:"physical_embed" in n,
                 "diffusion_mlp":lambda n:n.startswith("DiffMLPs") and "physical_embed" not in n,
                 "mar_transformer":lambda n:n.startswith("MARTransformer"),
                 "output_layers":lambda n:any(k in n.lower() for k in ("final_layer","output_layer","out_proj")),
                 "other_shared":lambda n:not ("physical_embed" in n or n.startswith("DiffMLPs") or n.startswith("MARTransformer"))}
    rows={}
    for group,fn in definitions.items():
        ids=[i for i,n in enumerate(names) if fn(n)]
        a=torch.cat([(torch.zeros(params[i].numel(),dtype=params[i].dtype) if gradients[i] is None else gradients[i].reshape(-1)) for i in ids]) if ids else torch.zeros(0)
        b=torch.cat([(torch.zeros(params[i].numel(),dtype=params[i].dtype) if base_gradient[i] is None else base_gradient[i].reshape(-1)) for i in ids]) if ids else torch.zeros(0)
        rows[group]={"grad_norm":float(a.norm()),"relative_norm_vs_B":float(a.norm()/b.norm()) if b.norm()>0 else None,"cosine_with_B":cosine(a,b)}
    return rows


def update_group_rows(model, delta, base_delta):
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    definitions={"physical_contact_embedding":lambda n:"physical_embed" in n,
                 "diffusion_mlp":lambda n:n.startswith("DiffMLPs") and "physical_embed" not in n,
                 "mar_transformer":lambda n:n.startswith("MARTransformer"),
                 "output_layers":lambda n:any(k in n.lower() for k in ("final_layer","output_layer","out_proj")),
                 "other_shared":lambda n:not ("physical_embed" in n or n.startswith("DiffMLPs") or n.startswith("MARTransformer"))}
    out={}; offset=0; chunks={}
    for name,p in zip(names,(p for p in model.parameters() if p.requires_grad)):
        n=p.numel();chunks[name]=(delta[offset:offset+n],base_delta[offset:offset+n]);offset+=n
    for group,fn in definitions.items():
        pairs=[chunks[n] for n in names if fn(n)]
        if not pairs:continue
        x=torch.cat([a for a,_ in pairs]);y=torch.cat([b for _,b in pairs])
        out[group]={"update_norm":float(x.norm()),"update_difference_norm_vs_B":float((x-y).norm()),"relative_update_difference_vs_B":float((x-y).norm()/y.norm()) if float(y.norm()) else None,"cosine_update_vs_B":cosine(x,y)}
    return out


def tuple_dot64(a, b):
    total=0.0
    for x,y in zip(a,b):
        if x is None or y is None: continue
        xf=x.reshape(-1); yf=y.reshape(-1)
        for lo in range(0,xf.numel(),1<<20):
            hi=min(lo+(1<<20),xf.numel())
            total+=float(torch.dot(xf[lo:hi].double(),yf[lo:hi].double()))
    return total


def tuple_norm64(g):
    return math.sqrt(max(0.0,tuple_dot64(g,g)))


def tuple_linear(grads,coeffs):
    out=[]
    for pieces in zip(*grads):
        active=[(float(c),g) for c,g in zip(coeffs,pieces) if c!=0.0 and g is not None]
        if not active:out.append(None);continue
        z=torch.zeros_like(active[0][1])
        for c,g in active:z.add_(g,alpha=c)
        out.append(z)
    return tuple(out)


def pcgrad_coefficients(gram, weights, seed, active=None):
    """Original PCGrad projection, represented only by coefficients over four inputs."""
    n=len(weights); active=list(range(n)) if active is None else list(active)
    rng=random.Random(int(seed)); total=[0.0]*n; rows=[]; projections=[]
    for i in active:
        coeff=[0.0]*n;coeff[i]=float(weights[i]);order=[j for j in active if j!=i];rng.shuffle(order)
        for j in order:
            denom=float(weights[j])**2*float(gram[j][j])
            if denom<=1e-24:continue
            dot=sum(coeff[k]*float(gram[k][j])*float(weights[j]) for k in active)
            if dot<0.0:
                ratio=dot/denom
                coeff[j]-=ratio*float(weights[j])
                projections.append({'task_i':i,'against_j':j,'dot_before':dot,'denominator':denom,'coefficient':ratio})
        rows.append({'task_i':i,'order':order,'coefficients':coeff})
        for k in range(n):total[k]+=coeff[k]
    return total,rows,projections


def c2_group_counts_from_saved(directory, reps):
    counts={(fam,cat):0 for fam in ('AIR','SLIDE') for cat in ('underpredicted','overpredicted','near_stationary')}
    for rep in reps:
        path=Path(directory)/f'adamw_motion_{rep}.csv'
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                if row.get('condition')!='mixed' or row.get('candidate')!='B' or abs(float(row.get('sd_ratio',-1))-1.)>1e-12:continue
                for z in json.loads(row['source_movement_rows']):
                    fam=z['family'];cat=z['category_fixed_from_preupdate']
                    if fam in ('AIR','SLIDE') and cat in ('underpredicted','overpredicted','near_stationary'):
                        counts[(fam,cat)]+=1
    return counts


def r2_group_weights(counts):
    total=sum(counts.values());raw={}
    for fam in ('AIR','SLIDE'):
        nfam=sum(counts[(fam,c)] for c in ('underpredicted','overpredicted','near_stationary'))
        for cat in ('underpredicted','overpredicted'):
            n=counts[(fam,cat)];raw[(fam,cat)]=nfam/(2*n) if n else 0.0
        raw[(fam,'near_stationary')]=1.0
    mass=sum(counts[k]*raw[k] for k in counts)
    common=total/mass if mass else 1.0
    return {k:v*common for k,v in raw.items()},common


def quadratic_norm(coeffs, gram):
    return math.sqrt(max(0.0,sum(coeffs[i]*coeffs[j]*gram[i][j] for i in range(len(coeffs)) for j in range(len(coeffs)))))


def group_gram_cuda(groups, base, params, device, chunk=1<<20):
    """One chunked GPU pass for the small group Gram matrix and base projections."""
    flat_groups=[flatten_grads(g,params) for g in groups]
    flat_base=flatten_grads(base,params)
    gram=torch.zeros((len(groups),len(groups)),device=device,dtype=torch.float64)
    bdot=torch.zeros((len(groups),),device=device,dtype=torch.float64)
    for lo in range(0,flat_base.numel(),chunk):
        hi=min(lo+chunk,flat_base.numel())
        x=torch.stack([g[lo:hi] for g in flat_groups]).to(device=device,dtype=torch.float64)
        b=flat_base[lo:hi].to(device=device,dtype=torch.float64)
        gram.add_(x@x.T); bdot.add_(x@b)
    return gram.cpu().tolist(),bdot.cpu().tolist()


def verify_pcgrad_gram():
    vectors=[torch.tensor([1.,0.,1.],dtype=torch.float64),torch.tensor([-1.,1.,0.],dtype=torch.float64),torch.tensor([0.,-1.,1.],dtype=torch.float64),torch.tensor([1.,1.,0.],dtype=torch.float64)]
    gram=[[float(torch.dot(a,b)) for b in vectors] for a in vectors];weights=[1.,.7,1.2,.9]
    coeff,_,_=pcgrad_coefficients(gram,weights,991)
    projected=torch.zeros_like(vectors[0])
    for i,original in enumerate(vectors):
        p=weights[i]*original
        order=[j for j in range(4) if j!=i]
        rng=random.Random(991)
        # Same per-task seeded random orders as the coefficient implementation.
        for _ in range(i):
            prior=[j for j in range(4) if j!=_]
            rng.shuffle(prior)
        rng.shuffle(order)
        for j in order:
            other=weights[j]*vectors[j];dot=float(torch.dot(p,other))
            if dot<0:p=p-(dot/float(torch.dot(other,other)))*other
        projected+=p
    from_gram=sum((coeff[i]*vectors[i] for i in range(4)),torch.zeros_like(vectors[0]))
    err=float((projected-from_gram).abs().max())
    if err>1e-12:raise RuntimeError(f"Gram PCGrad differs from direct projection: {err}")
    return {'gram_vs_direct_max_abs_error':err,'seed':991,'weights':weights}


def main():
    csv.field_size_limit(sys.maxsize)
    ap=argparse.ArgumentParser(); ap.add_argument("--replicate",type=int,required=True); ap.add_argument("--device",default="cuda:0");ap.add_argument("--out",type=Path,required=True);ap.add_argument("--batch-size",type=int,default=64);ap.add_argument("--split",choices=("train","val"),default="train");ap.add_argument("--conditions",default="0,1,12,24,40,49,mixed");ap.add_argument("--stronger-c2-only",action="store_true");ap.add_argument("--population-attribution",action="store_true");ap.add_argument("--four-arm-c2",action="store_true");ap.add_argument("--constrained-displacement",action="store_true");ap.add_argument("--five-objective-correction",action="store_true");ap.add_argument("--named-target-only",action="store_true");ap.add_argument("--apply-displacement",type=Path);ap.add_argument("--population-results-dir",type=Path,default=Path("/disk2/janine/mardm_frozen_velocity_counterbalance/stronger_c2/final_mixed"));ap.add_argument("--checkpoint",type=Path,default=CKPT);ap.add_argument("--checkpoint-sha256",default=EXPECTED);ap.add_argument("--cpu-threads",type=int,default=None)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if args.population_attribution and (args.conditions.strip().lower()!="mixed" or not args.stronger_c2_only): raise ValueError("population attribution requires --stronger-c2-only --conditions mixed")
    if args.four_arm_c2 and (args.conditions.strip().lower()!="mixed" or not args.stronger_c2_only or args.population_attribution): raise ValueError("four-arm replay requires --stronger-c2-only --conditions mixed and excludes population-attribution mode")
    if args.constrained_displacement and (args.conditions.strip().lower() not in ("mixed","12") or not args.stronger_c2_only or args.population_attribution or args.four_arm_c2): raise ValueError("constrained displacement requires --stronger-c2-only and mixed or named t=12 replay mode")
    if args.named_target_only and (not args.constrained_displacement or args.conditions.strip()!="12" or args.split!="train" or args.replicate!=1): raise ValueError("named target projection requires constrained training replicate 1 at t=12")
    if args.five_objective_correction and (not args.stronger_c2_only or args.conditions.strip().lower()!="mixed" or args.population_attribution or args.four_arm_c2 or args.constrained_displacement): raise ValueError("five-objective correction requires the native mixed-timestep stronger-C2 replay mode")
    if args.apply_displacement and (args.conditions.strip().lower()!="mixed" or not args.stronger_c2_only or args.split!="val" or args.constrained_displacement or args.four_arm_c2): raise ValueError("applying a frozen displacement requires --stronger-c2-only --conditions mixed --split val")
    device=torch.device(args.device)
    if device.type!="cuda" or not torch.cuda.is_available(): raise RuntimeError("CUDA required for this diagnostic")
    torch.cuda.set_device(device);torch.set_num_threads(args.cpu_threads or (1 if args.stronger_c2_only else 2));torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    checkpoint=args.checkpoint.resolve(); checkpoint_hash=sha(checkpoint)
    if checkpoint_hash!=args.checkpoint_sha256: raise RuntimeError(f"checkpoint hash mismatch for {checkpoint}: {checkpoint_hash}")
    ck=torch.load(str(checkpoint),map_location="cpu",weights_only=False,mmap=True)
    checkpoint_update=int(ck["total_it"])
    checkpoint_epoch=int(ck["epoch"]); checkpoint_offset=int(ck["offset"])
    if checkpoint==CKPT.resolve() and (int(ck["total_it"]),int(ck["epoch"]),int(ck["offset"]))!=(2000,6,5440): raise RuntimeError("unexpected original update-2000 checkpoint data position")
    mean_np=np.load(training.NORMALIZER/"Mean.npy").astype("float32"); std_np=np.load(training.NORMALIZER/"Std.npy").astype("float32")
    mean=torch.as_tensor(mean_np,device=device); std=torch.as_tensor(std_np,device=device)
    ae=AE_models["AE_Model"](input_width=67);ae.load_state_dict(torch.load(training.AE,map_location="cpu",weights_only=False)["ae"],strict=True);ae.to(device).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(training.POST,map_location="cpu",weights_only=True)["state_dict"],strict=True);post.to(device).eval().requires_grad_(False)
    model=MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width,cond_mode="text",temporal_stride=ae.temporal_stride,contact_model=post).to(device)
    missing,unexpected=model.load_state_dict(ck["mardm"],strict=False)
    if unexpected or any(not n.startswith("clip_model.") for n in missing): raise RuntimeError(f"raw model restore mismatch: {missing}/{unexpected}")
    model.train();model.clip_model.eval()
    # Match native optimizer groups and moments without ever retaining a parameter update.
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,betas=(.9,.99),weight_decay=0.)
    optimizer_snapshot=copy.deepcopy(ck["opt_mardm"])
    optimizer.load_state_dict(optimizer_snapshot)
    all_params=list(model.parameters())
    original_cpu=[p.detach().cpu().clone() for p in all_params]
    model_digest=digest_params(model)
    saved_optimizer_states=[]
    for saved_group,live_group in zip(optimizer_snapshot["param_groups"],optimizer.param_groups):
        for pid,p in zip(saved_group["params"],live_group["params"]):
            state=optimizer_snapshot["state"].get(pid,{})
            saved_optimizer_states.append({k:(v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k,v in state.items()})
    def restore_frozen_state():
        with torch.no_grad():
            for p,src in zip(all_params,original_cpu): p.copy_(src.to(device=p.device,dtype=p.dtype))
        optimizer.zero_grad(set_to_none=True)
        for p,saved in zip(all_params,saved_optimizer_states):
            if not saved: continue
            live=optimizer.state[p]
            for key,value in saved.items():
                if torch.is_tensor(value):
                    if key in live and torch.is_tensor(live[key]): live[key].copy_(value.to(device=live[key].device,dtype=live[key].dtype))
                    else: live[key]=value.to(device=p.device if value.is_floating_point() else value.device)
                else: live[key]=copy.deepcopy(value)
        optimizer.zero_grad(set_to_none=True)
    def optimizer_matches_snapshot():
        for p,saved in zip(all_params,saved_optimizer_states):
            live=optimizer.state.get(p,{})
            if set(live)!=set(saved): return False
            for key,value in saved.items():
                current=live[key]
                if torch.is_tensor(value):
                    if not torch.equal(current.detach().cpu(),value): return False
                elif current!=value: return False
        return True
    for p in model.parameters(): p.grad=None
    del ck
    dataset=training.dataset(args.split,mean_np,std_np)
    if args.split=="train":
        order=np.random.default_rng(3407+6-1).permutation(len(dataset))
        lo=5440+args.replicate*args.batch_size; ids=order[lo:lo+args.batch_size]
    else:
        ids=np.random.default_rng(902410+args.replicate).choice(len(dataset),args.batch_size,replace=False)
    if len(ids)!=args.batch_size: raise RuntimeError("not enough following training examples")
    split_reps=(0,1,2) if args.split=="train" else (3,)
    split_counts=c2_group_counts_from_saved(args.population_results_dir,split_reps) if args.four_arm_c2 else None
    split_weights,split_weight_common=r2_group_weights(split_counts) if args.four_arm_c2 else ({},1.0)
    batch_counts=c2_group_counts_from_saved(args.population_results_dir,(args.replicate,)) if args.four_arm_c2 else None
    batch_weights,batch_weight_common=r2_group_weights(batch_counts) if args.four_arm_c2 else ({},1.0)
    batch=training.batch_at(dataset,ids,SEED_BASE+args.replicate,device)
    captions,motion,lengths,batch_hash=batch
    # Fixed conditioning draw from the actual recorded source motion.
    with torch.no_grad():
        latent=ae.encode(motion); text=model.encode_text(captions)
        joints=recover_from_ric(motion*std+mean,22);b,frames=motion.shape[:2]
        side=torch.arange(2,device=device).repeat(b)
        torch.manual_seed(SEED_BASE+1000+args.replicate);torch.cuda.manual_seed_all(SEED_BASE+1000+args.replicate)
        geom,states=post.sample_posterior(joints[:,:,[7,8]].transpose(1,2).reshape(2*b,frames,3),joints[:,:,[10,11]].transpose(1,2).reshape(2*b,frames,3),lengths.repeat_interleave(2),side,text.repeat_interleave(2,0))
        geom=geom.reshape(b,12);states=states.reshape(b,2,frames)
        ae_recon=ae.decode(latent).float()
    reference_world=build_world_motion(motion,lengths,mean,std)
    ae_reference_world=build_world_motion(ae_recon,lengths,mean,std)
    obs=post.observation_likelihood; stick_sd=float(obs.scales()["stick_speed_sd"].detach().cpu())
    diffusion=model.DiffMLPs.train_diffusion
    alpha=getattr(diffusion,"alphas_cumprod",None)
    postvars=torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped,device=device,dtype=torch.float32))
    schedule=[]
    for t in (0,1,12,24,40,49):
        acp=float(alpha[t]) if alpha is not None else None
        schedule.append({"training_index":t,"diffusion_timestep":t,"alpha_cumprod":acp,"noise_level_sqrt_one_minus_alpha":(math.sqrt(max(0,1-acp)) if acp is not None else None),"posterior_variance_clipped":float(postvars[t])})
    source_meta={"replicate":args.replicate,"split":args.split,"source_indices":ids.tolist(),"batch_sha256":batch_hash,"lengths":lengths.detach().cpu().tolist(),"captions":captions,"motion_families":[motion_family(c) for c in captions],"sampling_seed":SEED_BASE+args.replicate,"checkpoint":str(checkpoint),"checkpoint_update":checkpoint_update,"checkpoint_epoch":checkpoint_epoch,"checkpoint_offset":checkpoint_offset,"checkpoint_sha256":checkpoint_hash,"device":torch.cuda.get_device_name(device),"batch_size":args.batch_size}
    (args.out/f"sources_{args.replicate}.json").write_text(json.dumps(finite_json(source_meta),indent=2)+"\n")
    sanity=verify_math(device,stick_sd)
    (args.out/f"numerical_{args.replicate}.json").write_text(json.dumps(sanity,indent=2)+"\n")
    params=[p for p in model.parameters() if p.requires_grad]
    r=model.diffmlps_batch_mul
    all_gradient_rows=[]; all_motion_rows=[]; alignment_rows=[]; blockpref_rows=[]; stress_rows=[]; selectivity_rows=[]; population_rows=[]; four_arm_updates=[]; four_arm_motion=[]; four_arm_target_directions=[]; four_arm_gradient_meta=[]; constrained_summary=[]; constrained_targets=[]; constrained_groups=[]; heldout_summary=[]; heldout_targets=[]; five_summary=[]; five_objectives=[]; five_targets=[]; five_finite_difference=[]
    token_stride=ae.temporal_stride
    times_conditions=[-1 if q.strip().lower()=="mixed" else int(q) for q in args.conditions.split(",")]
    if any(q not in TIMES for q in times_conditions): raise ValueError(f"unknown timestep condition: {times_conditions}")
    for ti in times_conditions:
        forward_seed=SEED_BASE+5000+args.replicate
        if ti<0:
            torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
            times=torch.randint(diffusion.num_timesteps,(r,b),device=device)
            label="mixed"
        else:
            times=torch.full((r,b),ti,device=device,dtype=torch.long); label=f"t{ti:02d}"
        torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
        recon,pred=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
        flat_pred=pred.reshape(r*b,pred.shape[2],pred.shape[3]); decoded=ae.decode(flat_pred.transpose(1,2)).float()
        rep_states=states.repeat(r,1,1);rep_geom=geom.repeat(r,1);rep_lengths=lengths.repeat(r)
        var=postvars[times.reshape(-1)]
        parts=training.physical_nll(decoded,rep_lengths,mean,std,rep_geom,rep_states,obs,var,CPIDM,include_air_height=True)
        B=recon+sum(parts.values()); N=recon+parts["height"]+parts["pitch"]+parts["penetration"]+parts["air_height"]
        S=parts["velocity"]
        B_noair=B-parts["air_height"]
        pts,_,_=support_velocities(decoded,rep_lengths,mean,std,rep_geom)
        x=selected_velocity(pts,rep_states)
        # Recorded reference and AE reconstruction are repeated exactly as the native diffusion replicas.
        ref_pts=support_points_from_world(reference_world,lengths,geom)
        y0=selected_velocity(ref_pts,states)
        x4=x.reshape(r,b,2,frames-1,2); y4=y0.unsqueeze(0).expand(r,-1,-1,-1,-1)
        rep_state4=rep_states.reshape(r,b,2,frames)
        blocks=candidate_blocks(x4.reshape(r*b,2,frames-1,2),y4.reshape(r*b,2,frames-1,2),rep_state4.reshape(r*b,2,frames),rep_lengths)
        taus=stick_sd*torch.sqrt(var/CPIDM)
        denom=float(r*b)
        if args.five_objective_correction:
            pnames=[n for n,p in model.named_parameters() if p.requires_grad]
            required_names=("DiffMLPs.net.final_layer.linear.weight","DiffMLPs.net.final_layer.linear.bias")
            selected_indices=[pnames.index(n) for n in required_names if n in pnames]
            if len(selected_indices)!=2: raise RuntimeError(f"five-objective subset names not found exactly: {required_names}")
            trainable_all_indices=[i for i,p in enumerate(all_params) if p.requires_grad]
            masks,speed0,ref_speed,error0=five_objective_masks(x4,y4,rep_state4,rep_lengths,r,b)
            objective_values=five_objective_values(x4,y4,masks)
            counts=[]
            for name,mask in zip(FIVE_OBJECTIVE_NAMES,masks):
                nzidx=torch.nonzero(mask,as_tuple=False)
                sources={int(ids[int(j)].item()) for j in nzidx[:,1].detach().cpu().tolist()} if len(nzidx) else set()
                counts.append({"objective":name,"eligible_edges":int(mask.sum()),"eligible_sources":len(sources)})
            d_adam=None; base_info=None; g_rows=[]; full_dots=[]; full_norms=[]; active_names=[]; fd_rows=[]
            if args.apply_displacement:
                payload=torch.load(args.apply_displacement,map_location="cpu",weights_only=False)
                if payload.get("payload_type")!="five_objective" or payload.get("checkpoint_sha256")!=checkpoint_hash: raise RuntimeError("five-objective displacement payload identity mismatch")
                if payload.get("parameter_names")!=pnames or payload.get("selected_parameter_names")!=list(required_names): raise RuntimeError("five-objective parameter ordering/subset mismatch")
                R=float(payload["selected_adamw_norm"]); d_adam=payload["delta_adamw"]
                arithmetic_unit=payload.get("arithmetic_unit");joint_unit=payload.get("joint_unit")
            else:
                c2_for_adam=amplitude_component(blocks,taus.reshape(-1),denom,1.,lambda st:st in (0,2,4,6))
                g_adam=grad_tuple(B+c2_for_adam,params,False)
                restore_frozen_state()
                for p,g in zip(params,g_adam): p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype).clone()
                preclip=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).detach())
                clip_factor=min(1.,1./preclip) if preclip>0 else 1.
                optimizer.step()
                d_adam=tuple((p.detach().cpu()-original_cpu[i]) for i,p in zip(trainable_all_indices,params))
                base_info={"preclip_gradient_norm":preclip,"clip_factor":clip_factor,"displacement_norm":tuple_norm_cpu(d_adam)}
                del g_adam,c2_for_adam
                restore_frozen_state()
                if digest_params(model)!=model_digest or not optimizer_matches_snapshot(): raise RuntimeError("model/optimizer restoration failed after ordinary AdamW proposal")
                # Rebuild the identical graph after the disposable AdamW proposal.
                torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
                recon,pred=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                decoded=ae.decode(pred.reshape(r*b,pred.shape[2],pred.shape[3]).transpose(1,2)).float()
                parts=training.physical_nll(decoded,rep_lengths,mean,std,rep_geom,rep_states,obs,var,CPIDM,include_air_height=True)
                B=recon+sum(parts.values())
                pts,_,_=support_velocities(decoded,rep_lengths,mean,std,rep_geom)
                x=selected_velocity(pts,rep_states);x4=x.reshape(r,b,2,frames-1,2)
                blocks=candidate_blocks(x4.reshape(r*b,2,frames-1,2),y4.reshape(r*b,2,frames-1,2),rep_state4.reshape(r*b,2,frames),rep_lengths)
                masks,speed0,ref_speed,error0=five_objective_masks(x4,y4,rep_state4,rep_lengths,r,b)
                objective_values=five_objective_values(x4,y4,masks)
                # Save only the selected-layer gradient rows, while using each
                # complete objective gradient once for the full AdamW projection.
                for name,loss,mask in zip(FIVE_OBJECTIVE_NAMES,objective_values,masks):
                    if loss is None: continue
                    gfull=grad_tuple(loss,params,True)
                    row_parts=[]
                    for pi in selected_indices:
                        gi=gfull[pi];row_parts.append(torch.zeros(params[pi].shape,dtype=params[pi].dtype,device="cpu").reshape(-1).double() if gi is None else gi.reshape(-1).double())
                    row=torch.cat(row_parts)
                    g_rows.append(row);active_names.append(name)
                    full_dots.append(tuple_dot_grads(gfull,d_adam));full_norms.append(tuple_norm_cpu(gfull))
                    del gfull,row_parts,row
                if g_rows:
                    G=torch.stack(g_rows)
                    raw_norms=G.norm(dim=1)
                else:
                    G=torch.empty((0,0),device=device,dtype=torch.float64);raw_norms=torch.empty(0,device=device,dtype=torch.float64)
                d_adam_s=torch.as_tensor(selected_flat(d_adam,selected_indices),device="cpu",dtype=torch.float64)
                R=float(d_adam_s.norm().detach())
                arithmetic_unit=None;joint_unit=None; gram=None;solver=None; coeff=None; eigenvalues=None; condition=None; effective_rank=None; selected_first_order=[]
                if len(active_names)==5 and bool((raw_norms>0).all()) and R>0:
                    A=G/raw_norms[:,None]
                    gram=A@A.T
                    eye=torch.eye(5,device="cpu",dtype=torch.float64)
                    rhs=1./raw_norms
                    coeff=torch.linalg.solve(gram+1e-6*eye,rhs)
                    direction=-(A.T@coeff)
                    dnorm=float(direction.norm().detach())
                    if dnorm>0:
                        joint_unit=direction/dnorm
                        arithmetic=-G.mean(0)
                        anorm=float(arithmetic.norm().detach())
                        if anorm>0: arithmetic_unit=arithmetic/anorm
                        eig=torch.linalg.eigvalsh(gram).detach().cpu().numpy()
                        eigenvalues=eig.tolist()
                        positive=eig[eig>max(1e-14,float(eig.max())*1e-12)]
                        condition=float((eig.max()+1e-6)/(max(0.,eig.min())+1e-6))
                        effective_rank=float((eig.sum()**2)/(np.square(eig).sum())) if np.square(eig).sum()>0 else 0.
                        selected_first_order=(G@(R*joint_unit)).detach().cpu().tolist()
                        solver={"regularization":1e-6,"residual_norm":float(((gram+1e-6*eye)@coeff-rhs).norm().detach()),"objective_derivatives_unscaled_direction":(G@direction).detach().cpu().tolist(),"predicted_derivatives_at_R":selected_first_order,"all_predicted_negative":bool((G@(R*joint_unit)<0).all()),"active_eigenvalues_gt_1e-12_relative":int(len(positive))}
                    else: joint_unit=None
                else:
                    solver={"status":"incomplete_or_zero_gradient_objective_set","active_objectives":active_names}
                d_adam_selected_dot=(G@d_adam_s).detach().cpu().numpy().tolist() if len(active_names) else []
                outside_dot=(np.asarray(full_dots)-np.asarray(d_adam_selected_dot)).tolist() if len(active_names) else []
                for i,(name,count_row,value) in enumerate(zip(FIVE_OBJECTIVE_NAMES,counts,objective_values)):
                    ai=active_names.index(name) if name in active_names else None
                    five_objectives.append({"replicate":args.replicate,"split":args.split,"condition":label,"objective":name,"eligible_edges":count_row["eligible_edges"],"eligible_sources":count_row["eligible_sources"],"value_before":None if value is None else float(value.detach()),"gradient_norm_selected":None if ai is None else float(raw_norms[ai]),"gradient_norm_full":None if ai is None else full_norms[ai],"full_gradient_dot_adamw":None if ai is None else full_dots[ai],"selected_gradient_dot_adamw_selected_part":None if ai is None else d_adam_selected_dot[ai],"outside_gradient_dot_adamw":None if ai is None else outside_dot[ai]})
                if joint_unit is not None:
                    # Symmetric finite differences along the selected-layer joint direction.
                    for eps_fd in (.05,.025):
                        fd_pair=[]
                        for sign_fd in (1.,-1.):
                            disp=replace_selected(tuple(torch.zeros_like(z) for z in d_adam),selected_indices,(sign_fd*eps_fd*R*joint_unit).detach().cpu().numpy())
                            restore_frozen_state()
                            with torch.no_grad():
                                for p,z in zip(params,disp): p.add_(z.to(device=p.device,dtype=p.dtype))
                            torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
                            with torch.no_grad(): _,pfd=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                            df=ae.decode(pfd.reshape(r*b,pfd.shape[2],pfd.shape[3]).transpose(1,2)).float()
                            vf=selected_velocity(support_velocities(df,rep_lengths,mean,std,rep_geom)[0],rep_states).reshape(r,b,2,frames-1,2)
                            fd_pair.append([None if z is None else float(z.detach()) for z in five_objective_values(vf,y4,masks)])
                            restore_frozen_state()
                        for oi,name in enumerate(FIVE_OBJECTIVE_NAMES):
                            if fd_pair[0][oi] is None or fd_pair[1][oi] is None: continue
                            fd=(fd_pair[0][oi]-fd_pair[1][oi])/(2*eps_fd)
                            pred=float(selected_first_order[oi])
                            fd_rows.append({"objective":name,"epsilon_fraction_of_R":eps_fd,"predicted_derivative_per_fraction":pred,"symmetric_finite_difference":fd,"absolute_difference":abs(fd-pred),"relative_difference":abs(fd-pred)/max(1e-12,abs(pred))})
                if digest_params(model)!=model_digest or not optimizer_matches_snapshot(): raise RuntimeError("model/optimizer restoration failed after finite-difference check")
            # Build matched full-parameter displacements from the exact AdamW
            # proposal and selected-layer unit vectors; no second AdamW call.
            zero_full=tuple(torch.zeros_like(z) for z in d_adam)
            selected_zero=np.zeros_like(selected_flat(d_adam,selected_indices))
            def compose(outside, selected): return replace_selected(outside,selected_indices,np.asarray(selected,dtype=np.float64))
            arm_specs=[]
            arm_specs.append(("0_frozen",zero_full,"zero",None))
            arm_specs.append(("A_adamw",d_adam,"ordinary",None))
            arm_specs.append(("B_no_selected_layer",compose(d_adam,selected_zero),"base_outside",selected_zero))
            if joint_unit is not None and R>0:
                u_np=(R*arithmetic_unit).detach().cpu().numpy();d_np=(R*joint_unit).detach().cpu().numpy()
                if arithmetic_unit is not None:
                    arm_specs.append(("C_arithmetic",compose(d_adam,u_np),"outside_adamw",u_np))
                arm_specs.extend([
                    ("D_joint",compose(d_adam,d_np),"outside_adamw",d_np),
                    ("E_isolated_joint",compose(zero_full,d_np),"isolated",d_np),
                    ("D_joint_0.25R",compose(d_adam,.25*d_np),"outside_adamw",.25*d_np),
                    ("D_joint_2R",compose(d_adam,2.*d_np),"outside_adamw",2.*d_np),
                    ("E_isolated_joint_0.25R",compose(zero_full,.25*d_np),"isolated",.25*d_np),
                    ("E_isolated_joint_2R",compose(zero_full,2.*d_np),"isolated",2.*d_np),
                ])
            state0,state1=rep_state4[...,:-1],rep_state4[...,1:]
            valid_edges=torch.arange(frames-1,device=device)[None,None,None,:]<(rep_lengths.reshape(r,b)[:,:,None,None]-1)
            persistent=(state0==state1)&valid_edges
            edge_union=persistent&(((state1==0)|((state1==1)|(state1==3)|(state1==5))|((state1==2)|(state1==4)|(state1==6))))
            init_speed=speed0.detach();init_ref=ref_speed.detach();init_err=error0.detach()
            initial_metrics=motion_metrics(build_world_motion(decoded,rep_lengths,mean,std),rep_states,rep_lengths,rep_geom)
            baseline_obj=float((B+amplitude_component(blocks,taus.reshape(-1),denom,1.,lambda st:st in (0,2,4,6))).detach())
            for arm,disp,kind,selected_vec in arm_specs:
                restore_frozen_state()
                with torch.no_grad():
                    for p,z in zip(params,disp): p.add_(z.to(device=p.device,dtype=p.dtype))
                torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
                with torch.no_grad(): recon_after,pred_after=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                dec_after=ae.decode(pred_after.reshape(r*b,pred_after.shape[2],pred_after.shape[3]).transpose(1,2)).float()
                after_parts=training.physical_nll(dec_after,rep_lengths,mean,std,rep_geom,rep_states,obs,var,CPIDM,include_air_height=True)
                after_pts,_,_=support_velocities(dec_after,rep_lengths,mean,std,rep_geom)
                after_x=selected_velocity(after_pts,rep_states).reshape(r,b,2,frames-1,2)
                after_blocks=candidate_blocks(after_x.reshape(r*b,2,frames-1,2),y4.reshape(r*b,2,frames-1,2),rep_state4.reshape(r*b,2,frames),rep_lengths)
                after_c2=amplitude_component(after_blocks,taus.reshape(-1),denom,1.,lambda st:st in (0,2,4,6))
                after_b=recon_after+sum(after_parts.values());after_total=after_b+after_c2
                after_values=five_objective_values(after_x,y4,masks)
                after_metrics=motion_metrics(build_world_motion(dec_after,rep_lengths,mean,std),rep_states,rep_lengths,rep_geom)
                dsel=selected_flat(disp,selected_indices)
                disp_norm=tuple_norm_cpu(disp); dsel_norm=float(np.linalg.norm(dsel)); dadam_norm=tuple_norm_cpu(d_adam)
                dot_adam=sum(float(torch.sum(a.double()*z.double())) for a,z in zip(disp,d_adam))
                cosine_adam=dot_adam/max(1e-30,disp_norm*dadam_norm)
                diff_norm=tuple_norm_cpu(tuple(a-z for a,z in zip(disp,d_adam)))
                predicted=[]
                if active_names:
                    selected_proj=G@torch.as_tensor(dsel,device="cpu",dtype=torch.float64)
                    if kind=="zero": predicted=np.zeros(len(active_names)).tolist()
                    elif kind=="ordinary": predicted=list(map(float,full_dots))
                    elif kind=="isolated": predicted=selected_proj.detach().cpu().tolist()
                    else: predicted=(np.asarray(outside_dot)+selected_proj.detach().cpu().numpy()).tolist()
                actual_losses={name:(None if v is None else float(v.detach())) for name,v in zip(FIVE_OBJECTIVE_NAMES,after_values)}
                physical={k:float(v.detach()) for k,v in after_parts.items()}
                finite=bool(torch.isfinite(recon_after) and torch.isfinite(pred_after).all() and all(v is None or math.isfinite(float(v)) for v in after_metrics.values()))
                if not finite: raise RuntimeError(f"nonfinite five-objective update {arm}")
                five_summary.append({"replicate":args.replicate,"split":args.split,"condition":label,"arm":arm,"device":torch.cuda.get_device_name(device),"selected_parameter_names":list(required_names),"selected_parameter_count":int(sum(params[i].numel() for i in selected_indices)),"selected_displacement_norm":dsel_norm,"full_displacement_norm":disp_norm,"cosine_vs_adamw":cosine_adam,"difference_norm_vs_adamw":diff_norm,"predicted_full_objective_changes":{name:predicted[active_names.index(name)] if name in active_names else None for name in FIVE_OBJECTIVE_NAMES},"objective_before":{name:(None if v is None else float(v.detach())) for name,v in zip(FIVE_OBJECTIVE_NAMES,objective_values)},"objective_after":actual_losses,"objective_changes":{name:(None if actual_losses[name] is None or objective_values[i] is None else actual_losses[name]-float(objective_values[i].detach())) for i,name in enumerate(FIVE_OBJECTIVE_NAMES)},"reconstruction_change":float(recon_after-recon),"physical_components_after":physical,"total_B_plus_C2_before":baseline_obj,"total_B_plus_C2_after":float(after_total.detach()),"total_B_plus_C2_change":float(after_total-baseline_obj),"motion_metrics_before":initial_metrics,"motion_metrics_after":after_metrics,"motion_metrics_delta":{k:(None if initial_metrics.get(k) is None or after_metrics.get(k) is None else after_metrics[k]-initial_metrics[k]) for k in initial_metrics},"finite":finite})
                mcat=(init_err<-.0) if False else None
                p0=init_speed;pf=torch.linalg.vector_norm(after_x,dim=-1);rf=init_ref
                for ri,bi,fi,ei in torch.nonzero(edge_union,as_tuple=False).detach().cpu().tolist():
                    state_id=int(rep_state4[ri,bi,fi,ei+1]);err=float(init_err[ri,bi,fi,ei]);category="overpredicted" if err>0 else ("underpredicted" if err<0 else "equal")
                    group=("STICK_speed" if state_id in (1,3,5) else (("AIR_over" if err>.05 else "AIR_under" if err<-.05 else "AIR_within_0.05") if state_id==0 else ("SLIDE_over" if err>.05 else "SLIDE_under" if err<-.05 else "SLIDE_within_0.05")))
                    before=float(p0[ri,bi,fi,ei]);refv=float(rf[ri,bi,fi,ei]);afterv=float(pf[ri,bi,fi,ei]);delta_speed=afterv-before
                    desired=(-1 if err>0 else 1 if err<0 else 0)
                    five_targets.append({"replicate":args.replicate,"split":args.split,"arm":arm,"source_id":int(ids[bi]),"source_item":bi,"replica":ri,"foot":fi,"foot_side":"left" if fi==0 else "right","state":state_id,"edge_index":ei,"objective_group":group,"preupdate_category":category,"initial_error_threshold_category":"over_0.05" if err>.05 else "under_0.05" if err<-.05 else "within_0.05","reference_speed_m_s":refv,"predicted_speed_before_m_s":before,"predicted_speed_after_m_s":afterv,"speed_change_m_s":delta_speed,"absolute_error_before_m_s":abs(err),"absolute_error_after_m_s":abs(afterv-refv),"desired_direction":desired,"moved_in_desired_direction":(delta_speed*desired>0 if desired else None),"absolute_error_improved":abs(afterv-refv)<abs(err)})
                restore_frozen_state()
                if digest_params(model)!=model_digest or not optimizer_matches_snapshot(): raise RuntimeError("five-objective candidate did not exactly restore model/optimizer")
            if not args.apply_displacement:
                payload={"payload_type":"five_objective","checkpoint_sha256":checkpoint_hash,"replicate":args.replicate,"parameter_names":pnames,"selected_parameter_names":list(required_names),"selected_indices":selected_indices,"selected_adamw_norm":R,"delta_adamw":d_adam,"arithmetic_unit":None if arithmetic_unit is None else arithmetic_unit.detach().cpu(),"joint_unit":None if joint_unit is None else joint_unit.detach().cpu(),"objective_names":FIVE_OBJECTIVE_NAMES}
                displacement_path=args.out/f"five_displacements_{args.replicate}.pt";torch.save(payload,displacement_path)
                five_summary.append({"replicate":args.replicate,"split":args.split,"condition":label,"arm":"metadata","device":torch.cuda.get_device_name(device),"checkpoint_sha256":checkpoint_hash,"batch_sha256":batch_hash,"source_indices":ids.tolist(),"selected_parameter_names":list(required_names),"objective_counts":counts,"objective_gradient_norms_selected":{name:float(raw_norms[i]) for i,name in enumerate(active_names)},"objective_gradient_norms_full":{name:full_norms[i] for i,name in enumerate(active_names)},"cosine_matrix":None if gram is None else (A@A.T).detach().cpu().tolist(),"normalized_gram_eigenvalues":eigenvalues,"condition_number_regularized":condition,"effective_rank":effective_rank,"combination_coefficients":None if coeff is None else coeff.detach().cpu().tolist(),"joint_solver":solver,"adamw_proposal":base_info,"selected_adamw_norm_R":R,"actual_selected_ordinary_projection":d_adam_selected_dot,"outside_selected_objective_projection":outside_dot,"finite_difference":fd_rows,"displacement_artifact":str(displacement_path),"displacement_artifact_sha256":sha(displacement_path),"model_restored":digest_params(model)==model_digest,"optimizer_restored":optimizer_matches_snapshot()})
                five_finite_difference.extend(fd_rows)
            else:
                five_summary.append({"replicate":args.replicate,"split":args.split,"condition":label,"arm":"heldout_metadata","device":torch.cuda.get_device_name(device),"training_replicate":payload["replicate"],"checkpoint_sha256":checkpoint_hash,"source_indices":ids.tolist(),"batch_sha256":batch_hash,"selected_parameter_names":list(required_names),"model_restored":digest_params(model)==model_digest,"optimizer_restored":optimizer_matches_snapshot()})
            restore_frozen_state()
            print(json.dumps({"replicate":args.replicate,"condition":label,"five_objective":True,"arms":len(arm_specs),"R":R,"device":torch.cuda.get_device_name(device)}),flush=True)
            del recon,pred,decoded,pts,parts,blocks,x,x4
            torch.cuda.empty_cache()
            continue
        c1_terms=[];c1rho1_terms=[];c2_terms=[];c2_air_terms=[];c2_slide_terms=[];air_terms=[];slide_terms=[]; c1_80_terms=[];c2_80_terms=[];c2_block_records=[]
        # Eight small vectorized groups avoid thousands of per-block GPU launches.
        by_length={n:[] for n in range(1,9)}
        for block in blocks: by_length[len(block[3])].append(block)
        cpu_blocks=[]
        for n,items in by_length.items():
            if not items: continue
            bx=torch.stack([q[4] for q in items]); by=torch.stack([q[5] for q in items])
            btau=torch.stack([taus[q[0]] for q in items]); bn=bx.new_full((len(items),),float(n))
            e=bx-by; em=e.mean(1)
            quad=n*em.square().sum(-1)+.25*(e-em[:,None,:]).square().sum((1,2))
            c1n=quad/(2*btau.square())+n*torch.log(2*math.pi*btau.square())-(n-1)*math.log(.25)
            quad_rho1=n*em.square().sum(-1)+(e-em[:,None,:]).square().sum((1,2))
            c1r=quad_rho1/(2*btau.square())+n*torch.log(2*math.pi*btau.square())
            fx=torch.stack((torch.linalg.vector_norm(bx.sum(1)/math.sqrt(n),dim=-1),torch.linalg.vector_norm(bx-bx.mean(1,keepdim=True),dim=(1,2))),dim=-1)
            fy=torch.stack((torch.linalg.vector_norm(by.sum(1)/math.sqrt(n),dim=-1),torch.linalg.vector_norm(by-by.mean(1,keepdim=True),dim=(1,2))),dim=-1)
            logterm=torch.log(2*math.pi*btau.square())
            c2n=(fx-fy).square().sum(-1)/(2*btau.square())+logterm*(.5 if n==1 else 1.)
            eligible=torch.as_tensor([q[2] in (0,2,4,6) for q in items],device=device,dtype=torch.bool)
            airmask=torch.as_tensor([q[2]==0 for q in items],device=device,dtype=torch.bool)
            slidemask=eligible&~airmask
            if eligible.any():
                c2_terms.append(c2n[eligible])
                c2_block_records.extend((q,c2n[j]) for j,q in enumerate(items) if q[2] in (0,2,4,6))
                if not args.stronger_c2_only: c1_terms.append(c1n[eligible]);c1rho1_terms.append(c1r[eligible])
            if airmask.any():
                if not args.stronger_c2_only: air_terms.append(c1n[airmask])
                else: c2_air_terms.append(c2n[airmask])
            if slidemask.any():
                if not args.stronger_c2_only: slide_terms.append(c1n[slidemask])
                else: c2_slide_terms.append(c2n[slidemask])
            bx80=.8*bx; e80=bx80-by; em80=e80.mean(1)
            q80=n*em80.square().sum(-1)+.25*(e80-em80[:,None,:]).square().sum((1,2))
            c1_80n=q80/(2*btau.square())+n*torch.log(2*math.pi*btau.square())-(n-1)*math.log(.25)
            fx80=torch.stack((torch.linalg.vector_norm(bx80.sum(1)/math.sqrt(n),dim=-1),torch.linalg.vector_norm(bx80-bx80.mean(1,keepdim=True),dim=(1,2))),dim=-1)
            c2_80n=(fx80-fy).square().sum(-1)/(2*btau.square())+logterm*(.5 if n==1 else 1.)
            if eligible.any() and not args.stronger_c2_only: c1_80_terms.append(c1_80n[eligible]);c2_80_terms.append(c2_80n[eligible])
            # Block-level directional and stress diagnostics are transferred once to CPU.
            if not args.stronger_c2_only:
                xcpu=bx.detach().cpu().numpy(); ycpu=by.detach().cpu().numpy(); tcpu=btau.detach().cpu().numpy()
                for j,(bi,fi,state,idx,_,_) in enumerate(items): cpu_blocks.append((bi,fi,state,n,xcpu[j],ycpu[j],float(tcpu[j])))
        c1=(torch.cat(c1_terms).sum()/denom) if c1_terms else recon.new_zeros(())
        c1rho1=(torch.cat(c1rho1_terms).sum()/denom) if c1rho1_terms else recon.new_zeros(())
        c2=(torch.cat(c2_terms).sum()/denom) if c2_terms else recon.new_zeros(())
        c2air=(torch.cat(c2_air_terms).sum()/denom) if c2_air_terms else recon.new_zeros(())
        c2slide=(torch.cat(c2_slide_terms).sum()/denom) if c2_slide_terms else recon.new_zeros(())
        airp=(torch.cat(air_terms).sum()/denom) if air_terms else recon.new_zeros(())
        slidep=(torch.cat(slide_terms).sum()/denom) if slide_terms else recon.new_zeros(())
        counterpart_map={}
        for bi,fi,state,n,xx,yy,tau in cpu_blocks: counterpart_map.setdefault((bi,fi,state,n),[]).append(yy)
        ordinal_map={}
        for bi,fi,state,n,xx,yy,tau in cpu_blocks:
            key=(bi,fi,state,n); ordinal=ordinal_map.get(key,0); ordinal_map[key]=ordinal+1
            other=counterpart_map.get((bi,1-fi,state,n),[])
            exchange=other[min(ordinal,len(other)-1)] if other else yy
            exchange_available=bool(other)
            variants={"aligned":(xx,yy),"reversed_direction":(xx,-yy),"zero_motion_reference":(xx,np.zeros_like(yy)),"left_right_reference_exchange":(xx,exchange)}
            for offset in (1,2,4):
                shifted=np.zeros_like(yy)
                if offset<n: shifted[offset:]=yy[:-offset]
                variants[f"reference_shift_{offset}_no_wrap"]=(xx,shifted)
            amp=float(np.linalg.norm(yy,axis=-1).mean())*.5
            alt=np.zeros_like(xx); alt[::2,0]=amp; alt[1::2,0]=-amp
            variants["alternating_jitter_added_to_prediction"]=(xx+alt,yy)
            d1,d2,a1,a2=block_scalars_np(xx,yy,tau,.25)
            under=float(np.linalg.norm(xx,axis=-1).mean())<float(np.linalg.norm(yy,axis=-1).mean())
            for rho in (.25,1.0):
                dr,_,ar,_=block_scalars_np(xx,yy,tau,rho)
                blockpref_rows.append({"condition":label,"replicate":args.replicate,"batch_item_replica":bi,"foot":fi,"state":state,"edges":n,"rho":rho,"scale_derivative":dr,"preferred_scale":ar,"C2_scale_derivative":d2,"C2_preferred_scale":a2,"reference_speed_mean":float(np.linalg.norm(yy,axis=-1).mean()),"predicted_speed_mean":float(np.linalg.norm(xx,axis=-1).mean()),"amplitude_underprediction":bool(under),"C1_acceleration_incentive":bool(dr<0),"C2_acceleration_incentive":bool(d2<0),"incorrect_C1_slowing_pressure":bool(under and dr>0),"incorrect_C2_slowing_pressure":bool(under and d2>0)})
            for stress_name,(sx,sy) in variants.items():
                sd1,sd2,sa1,sa2=block_scalars_np(sx,sy,tau,.25)
                slow=float(np.linalg.norm(sx,axis=-1).mean())<float(np.linalg.norm(sy,axis=-1).mean())
                stress_rows.append({"condition":label,"replicate":args.replicate,"batch_item_replica":bi,"foot":fi,"state":state,"block_edges":n,"stress":stress_name,"left_right_exchange_available":exchange_available if stress_name=="left_right_reference_exchange" else None,"reference_speed_m_s":float(np.linalg.norm(sy,axis=-1).mean()),"predicted_speed_m_s":float(np.linalg.norm(sx,axis=-1).mean()),"C1_scale_derivative":sd1,"C2_scale_derivative":sd2,"C1_preferred_scale":sa1,"C2_preferred_scale":sa2,"underpredicted_amplitude":bool(slow),"C1_acceleration_when_slow":bool(slow and sd1<0),"C2_acceleration_when_slow":bool(slow and sd2<0),"C1_incorrect_slowing_when_slow":bool(slow and sd1>0),"C2_incorrect_slowing_when_slow":bool(slow and sd2>0)})
        denom=float(r*b)
        c1=(torch.cat(c1_terms).sum()/denom) if c1_terms else recon.new_zeros(())
        c1rho1=(torch.cat(c1rho1_terms).sum()/denom) if c1rho1_terms else recon.new_zeros(())
        c2=(torch.cat(c2_terms).sum()/denom) if c2_terms else recon.new_zeros(())
        airp=(torch.cat(air_terms).sum()/denom) if air_terms else recon.new_zeros(())
        slidep=(torch.cat(slide_terms).sum()/denom) if slide_terms else recon.new_zeros(())
        preserve=c1
        C1=B+c1; C2=B+c2; C1rho1=B+c1rho1
        # Gradient decomposition through exact native model prediction and frozen AE.
        if args.four_arm_c2:
            losses={"R":recon,"S":S,"B":B,"C2":C2}
        elif args.stronger_c2_only:
            losses={"R":recon,"S":S,"B":B,"C2":C2,"C2_AIR":c2air,"C2_SLIDE":c2slide}
        else:
            losses={"R":recon,"N":N,"S":S,"remaining_physics":N-recon,"AIR_preservation":airp,"SLIDE_preservation":slidep,"preservation_combined":preserve,"B":B,"C1":C1,"C1_rho1":C1rho1,"C2":C2,"B_no_AIR":B_noair}
        gs={k:grad_tuple(v,params,True) for k,v in losses.items()}
        flat={k:flatten_grads(g,params) for k,g in gs.items()}
        base=flat["B"]
        if args.four_arm_c2:
            # Split the already-built native C2 block losses into four directional
            # groups plus separate stationary AIR/SLIDE groups. Keep denom fixed.
            gnames=[("AIR","underpredicted"),("AIR","overpredicted"),("SLIDE","underpredicted"),("SLIDE","overpredicted"),("AIR","near_stationary"),("SLIDE","near_stationary")]
            grouped={k:[] for k in gnames}; group_block_rows=[]
            for q,block_loss in c2_block_records:
                fam="AIR" if q[2]==0 else "SLIDE"
                ps=float(q[4].norm(dim=-1).mean().detach()); rs=float(q[5].norm(dim=-1).mean().detach())
                cat="near_stationary" if rs<.02 else ("underpredicted" if ps<rs else "overpredicted")
                grouped[(fam,cat)].append(block_loss)
                group_block_rows.append({"batch_replica_index":q[0],"replica":q[0]//b,"source_item":q[0]%b,"source_id":int(ids[q[0]%b]),"foot":q[1],"state":q[2],"family":fam,"category":cat,"edges":len(q[3]),"pred_speed_m_s":ps,"reference_speed_m_s":rs,"loss":float(block_loss.detach())/denom})
            gloss={k:(torch.stack(v).sum()/denom if v else recon.new_zeros(())) for k,v in grouped.items()}
            gtuple={k:grad_tuple(v,params,True) for k,v in gloss.items()}
            # Use the direct auxiliary gradient for the identity check; subtracting
            # the large base gradient from (base + C2) can lose float32 precision.
            native_extra=grad_tuple(c2,params,True)
            summed_extra=tuple_linear([gtuple[k] for k in gnames],[1.]*len(gnames))
            sum_flat=flatten_grads(summed_extra,params).double(); native_flat=flatten_grads(native_extra,params).double()
            iderr=float((sum_flat-native_flat).norm()); native_norm=max(1e-30,float(native_flat.norm()))
            if iderr/native_norm>1e-3: raise RuntimeError(f"C2 group gradient sum mismatch {iderr/native_norm}")
            G=[gtuple[k] for k in gnames]
            gram,bdot=group_gram_cuda(G,gs["B"],params,device)
            batch_weight_map=batch_weights; split_weight_map=split_weights
            def weights_for(mapping): return [mapping[(fam,cat)] for fam,cat in gnames]
            wb=weights_for(batch_weight_map); ws=weights_for(split_weight_map)
            pc_seed=414000+args.replicate
            pc_native,pc_rows,pc_logs=pcgrad_coefficients([row[:4] for row in gram[:4]], [1.]*4, pc_seed)
            pc_bal,pc_rows_bal,pc_logs_bal=pcgrad_coefficients([row[:4] for row in gram[:4]], ws[:4], pc_seed)
            aux_coeff={"A_native":[1.]*6,"B_balanced_R2":ws,"C_PCGrad_native":pc_native+[1.,1.],"D_balanced_PCGrad":pc_bal+ws[4:]}
            aux_tuples={k:tuple_linear(G,v) for k,v in aux_coeff.items()}
            base_tuple=gs["B"]
            grad_meta={"replicate":args.replicate,"split":args.split,"condition":label,"device":torch.cuda.get_device_name(device),"group_names":[f"{a}_{c}" for a,c in gnames],"group_counts":{f"{a}_{c}":len(grouped[(a,c)]) for a,c in gnames},"group_edges":{f"{a}_{c}":sum(z["edges"] for z in group_block_rows if z["family"]==a and z["category"]==c) for a,c in gnames},"split_weights_R2":{f"{a}_{c}":split_weight_map[(a,c)] for a,c in gnames},"batch_weights_R2":{f"{a}_{c}":batch_weight_map[(a,c)] for a,c in gnames},"split_weight_common":split_weight_common,"batch_weight_common":batch_weight_common,"group_gradient_sum_relative_error":iderr/native_norm,"group_gradient_norms":[math.sqrt(max(0.,gram[i][i])) for i in range(6)],"group_gram":gram,"base_group_dots":bdot,"pcgrad_seed":pc_seed,"pcgrad_native_coefficients":pc_native,"pcgrad_balanced_coefficients":pc_bal,"pcgrad_native_projection_log":pc_logs,"pcgrad_balanced_projection_log":pc_logs_bal,"pcgrad_gram_verification":verify_pcgrad_gram()}
            four_arm_gradient_meta.append(grad_meta)
            # All group projections below are from saved per-target scalar projections.
            # These preserve source-foot target identity and avoid another Jacobian pass.
            poppath=Path(__file__).resolve().parent/"results"/"population_reversal_trace"/"attribution"/f"population_attribution_{args.replicate}.csv"
            poprows=[]
            if poppath.exists():
                with poppath.open(newline="") as f: poprows=list(csv.DictReader(f))
            if poprows:
                for pr in poprows:
                    dvals=[float(pr.get(f"D_group_{a}_{c}",0) or 0) for a,c in gnames]
                    sign=float(pr.get("correct_direction_sign",0) or 0)
                    prbase=float(pr.get("D_B",0) or 0)
                    for arm,co in aux_coeff.items():
                        da=sum(x*y for x,y in zip(co,dvals))
                        for precision in (1,4,16,64):
                            four_arm_target_directions.append({"split":args.split,"replicate":args.replicate,"source_id":int(pr["source_id"]),"family":pr["family"],"foot":int(pr["foot"]),"fixed_category":pr["fixed_category"],"arm":arm,"precision":precision,"D_aux":da,"Q_aux":sign*da,"D_full":prbase+precision*da,"Q_full":sign*(prbase+precision*da),"correct_direction":sign*(prbase+precision*da)>0})
            # One independent frozen AdamW replay for base and each arm/precision.
            original_digest=model_digest; base_delta=None; arm_native_delta={}
            baseline_world=build_world_motion(decoded,rep_lengths,mean,std)
            base_metrics=motion_metrics(baseline_world,rep_states,rep_lengths,rep_geom)
            candidates=[("base_only",0,())]+[(arm,k,()) for arm in aux_coeff for k in (1,4,16,64)]
            for arm,k,_ in candidates:
                restore_frozen_state()
                use=base_tuple if arm=="base_only" else tuple_linear([base_tuple,aux_tuples[arm]],[1.,float(k)])
                optimizer.zero_grad(set_to_none=True)
                for p,g in zip(params,use): p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype).clone()
                pre=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).detach()); clip=min(1.,1/pre) if pre>0 else 1.
                optimizer.step()
                delta=torch.cat([(p.detach().cpu()-original_cpu[i]).reshape(-1) for i,p in enumerate(all_params) if p.requires_grad])
                if arm=="base_only": base_delta=delta.clone()
                elif k==1: arm_native_delta[arm]=delta.clone()
                scale=0 if arm=="base_only" else k
                torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
                with torch.no_grad(): recon_after,pred_after=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                dec_after=ae.decode(pred_after.reshape(r*b,pred_after.shape[2],pred_after.shape[3]).transpose(1,2)).float()
                world_after=build_world_motion(dec_after,rep_lengths,mean,std); after_metrics=motion_metrics(world_after,rep_states,rep_lengths,rep_geom)
                parts_after=training.physical_nll(dec_after,rep_lengths,mean,std,rep_geom,rep_states,obs,var,CPIDM,include_air_height=True)
                speed_after=selected_velocity(support_velocities(dec_after,rep_lengths,mean,std,rep_geom)[0],rep_states)
                blocks_after=candidate_blocks(speed_after,y4.reshape(r*b,2,frames-1,2),rep_state4.reshape(r*b,2,frames),rep_lengths)
                # The scalar C2 objective remains unmodified for all four candidate updates.
                tau_flat=taus.reshape(-1); c2air_after=amplitude_component(blocks_after,tau_flat,denom,1.,lambda st:st==0); c2slide_after=amplitude_component(blocks_after,tau_flat,denom,1.,lambda st:st in (2,4,6))
                base_after=recon_after+sum(parts_after.values())
                update_row={"replicate":args.replicate,"split":args.split,"condition":label,"arm":arm,"precision":k,"gradient_norm_preclip":pre,"clip_factor":clip,"adamw_displacement_norm":float(delta.norm()),"update_cosine_vs_base":cosine(delta,base_delta) if base_delta is not None else None,"relative_update_difference_vs_base":float((delta-base_delta).norm()/base_delta.norm()) if base_delta is not None and float(base_delta.norm()) else None,"actual_reconstruction_change":float(recon_after-recon),"actual_STICK_loss_change":float(parts_after["velocity"]-parts["velocity"]),"actual_base_objective_change":float(base_after-B),"actual_C2_AIR_change":float(c2air_after-c2air),"actual_C2_SLIDE_change":float(c2slide_after-c2slide),"first_order_reconstruction_change":float(torch.dot(flat["R"].double(),delta.double())),"first_order_STICK_change":float(torch.dot(flat["S"].double(),delta.double())),"motion_metrics_delta":{m:(None if base_metrics.get(m) is None or after_metrics.get(m) is None else after_metrics[m]-base_metrics[m]) for m in base_metrics},"group_gradient_sum_relative_error":iderr/native_norm}
                four_arm_updates.append(update_row)
                mr=c2_reference_metrics(world_after,reference_world.repeat(r,1,1,1),rep_states,rep_lengths,rep_geom,baseline_world,b)
                for z in mr:
                    z.update({"split":args.split,"replicate":args.replicate,"source_id":int(ids[z["source_batch_item"]]),"arm":arm,"precision":k,"condition":label})
                four_arm_motion.extend(mr)
                restore_frozen_state()
                if digest_params(model)!=original_digest or not optimizer_matches_snapshot(): raise RuntimeError("four-arm disposable update did not exactly restore model/optimizer")
            # save exact per-block category roster for reproducibility and matching
            four_arm_gradient_meta[-1]["block_records"]=group_block_rows
        if args.constrained_displacement:
            # Build independent saved-state AdamW proposals. Candidate displacement
            # projection changes only the declared subset; each target's gradient
            # contribution from all other parameters is held fixed in the QP.
            original_digest=model_digest
            torch.cuda.reset_peak_memory_stats(device)
            constrained_start=time.perf_counter()
            def one_adamw_delta(loss_gradient):
                restore_frozen_state()
                for p,g in zip(params,loss_gradient): p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype).clone()
                pre=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).detach())
                clip_factor=min(1.0,1.0/pre) if pre>0 else 1.0
                optimizer.step()
                delta=tuple((p.detach().cpu()-original_cpu[i]) if p.requires_grad else None for i,p in enumerate(all_params))
                delta=tuple(delta[i] for i,p in enumerate(all_params) if p.requires_grad)
                info={"preclip_norm":pre,"clip_factor":clip_factor}
                restore_frozen_state()
                if digest_params(model)!=original_digest or not optimizer_matches_snapshot(): raise RuntimeError("state restoration failed after proposal AdamW step")
                return delta,info

            d_base,base_step=one_adamw_delta(gs["B"])
            d_full,full_step=one_adamw_delta(gs["C2"])
            d_c2=tuple(a-z for a,z in zip(d_full,d_base))
            decoded_before_refresh=decoded.detach().cpu()
            # The disposable optimizer steps advance parameter version counters.
            # Rebuild the exact same forward graph after restoring the state
            # before taking grouped target gradients.
            losses={k:v.detach().cpu() for k,v in losses.items()}
            recon=pred=decoded=parts=B=N=S=B_noair=C1=C2=C1rho1=preserve=airp=slidep=None
            blocks=c2_block_records=pts=x=x4=None
            c1_terms=c1rho1_terms=c2_terms=c2_air_terms=c2_slide_terms=air_terms=slide_terms=None
            c1_80_terms=c2_80_terms=None
            fx=fy=bx=by=btau=e=em=quad=c1n=c1r=quad_rho1=c2n=logterm=bx80=e80=em80=q80=c1_80n=c2_80n=None
            torch.cuda.empty_cache()
            torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
            recon,pred=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
            decoded=ae.decode(pred.reshape(r*b,pred.shape[2],pred.shape[3]).transpose(1,2)).float()
            parts=training.physical_nll(decoded,rep_lengths,mean,std,rep_geom,rep_states,obs,var,CPIDM,include_air_height=True)
            B=recon+sum(parts.values())
            pts,_,_=support_velocities(decoded,rep_lengths,mean,std,rep_geom)
            x=selected_velocity(pts,rep_states); x4=x.reshape(r,b,2,frames-1,2)
            refreshed_blocks=candidate_blocks(x4.reshape(r*b,2,frames-1,2),y4.reshape(r*b,2,frames-1,2),rep_state4.reshape(r*b,2,frames),rep_lengths)
            c2_block_records=[(q,amplitude_block(q[4],q[5],float(taus[q[0]]))) for q in refreshed_blocks if q[2] in (0,2,4,6)]
            blocks=refreshed_blocks
            c2=amplitude_component(blocks,taus.reshape(-1),float(r*b),1.,lambda st:st in (0,2,4,6))
            C2=c2  # Keep the common end-of-replay summary logger valid in constrained mode.
            refreshed_decoded_max_abs=float((decoded.detach().cpu()-decoded_before_refresh).abs().max())
            del decoded_before_refresh
            dbase_norm=tuple_norm_cpu(d_base); dfull_norm=tuple_norm_cpu(d_full); dc2_norm=tuple_norm_cpu(d_c2)
            scale_base=(dbase_norm/dfull_norm) if dfull_norm>0 else 0.0
            pnames=[n for n,p in model.named_parameters() if p.requires_grad]
            subset_indices=[i for i,n in enumerate(pnames) if n.startswith("DiffMLPs.net.final_layer.")]
            if not subset_indices: raise RuntimeError("declared projection subset did not match model parameters")
            d_full_s=selected_flat(d_full,subset_indices); d_c2_s=selected_flat(d_c2,subset_indices)

            # A block is grouped only with blocks from its own source, foot,
            # AIR/SLIDE family, and frozen pre-update error category. This is the
            # finest practical population grouping in this implementation; it is
            # not claimed to enforce every individual block constraint.
            grouped_blocks={}
            named_target_key=None
            for q,block_loss in c2_block_records:
                src=q[0]%b; source_id=int(ids[src]); fam="AIR" if q[2]==0 else "SLIDE"
                pred_speed=float(q[4].norm(dim=-1).mean().detach()); ref_speed=float(q[5].norm(dim=-1).mean().detach())
                category="near_stationary" if ref_speed<.02 else ("underpredicted" if pred_speed<ref_speed else "overpredicted")
                is_named=(args.replicate==1 and q[0]//b==1 and source_id==9581 and q[1]==1 and q[2]==0 and int(times.reshape(-1)[q[0]])==12 and len(q[3])==1)
                if args.named_target_only and not is_named: continue
                if is_named: category="target_9581_t12"
                key=(src,source_id,q[1],fam,category)
                if is_named: named_target_key=key
                grouped_blocks.setdefault(key,[]).append((q,block_loss,pred_speed,ref_speed))
            if named_target_key is not None and len(grouped_blocks[named_target_key])!=1:
                raise RuntimeError("motion 9581/t12 named constraint is not a single C2 block")
            if args.named_target_only and named_target_key is None: raise RuntimeError("named motion 9581/t12 singleton block was not present in the replay")
            gradient_start=time.perf_counter()
            constraint_rows=[]; fixed_full=[]; fixed_c2=[]; group_meta=[]; base_dots=[]; baseline_group_error={}
            denom=float(r*b)
            for key,items in grouped_blocks.items():
                group_loss=torch.stack([z[1] for z in items]).sum()/denom
                gtuple_i=grad_tuple(group_loss,params,True)
                row_parts=[]
                for pi in subset_indices:
                    gi=gtuple_i[pi]
                    row_parts.append(torch.zeros_like(params[pi],device="cpu").reshape(-1) if gi is None else gi.reshape(-1))
                row=torch.cat(row_parts).double().numpy()
                full_dot=tuple_dot_grads(gtuple_i,d_full)
                c2_dot=tuple_dot_grads(gtuple_i,d_c2)
                base_dots.append(tuple_dot_grads(gtuple_i,d_base))
                dot_full_s=float(np.dot(row,d_full_s)); dot_c2_s=float(np.dot(row,d_c2_s))
                fixed_full.append(full_dot-dot_full_s); fixed_c2.append(c2_dot-dot_c2_s)
                constraint_rows.append(row)
                first=items[0]
                baseline_group_error[key]=sum(.5*float((amplitude_features(z[0][4])-amplitude_features(z[0][5])).square().sum().detach())/(float(taus[z[0][0]])**2*denom) for z in items)
                group_meta.append({"source_item":key[0],"source_id":key[1],"foot":key[2],"family":key[3],"category":key[4],"constraint_kind":"individual_single_edge_9581_t12" if key==named_target_key else "source_foot_family_error_category_group","blocks":len(items),"edges":sum(len(z[0][3]) for z in items),"replicas":len(set(z[0][0]//b for z in items)),"loss":float(group_loss.detach()),"own_group_gradient_norm":tuple_norm_cpu(gtuple_i)})
                del gtuple_i,group_loss
            G=np.stack(constraint_rows) if constraint_rows else np.zeros((0,len(d_full_s)))
            constraint_rows.clear()
            if not len(G): raise RuntimeError("no eligible C2 block constraints in mixed replay")
            selected_row_norms=np.linalg.norm(G,axis=1)
            for ix,meta in enumerate(group_meta):
                meta["selected_gradient_row_norm_before_normalization"]=float(selected_row_norms[ix])
            nz=selected_row_norms>np.finfo(np.float64).tiny
            G[nz]/=selected_row_norms[nz,None]
            fixed_full=np.asarray(fixed_full,dtype=np.float64); fixed_full[nz]/=selected_row_norms[nz]
            fixed_c2=np.asarray(fixed_c2,dtype=np.float64); fixed_c2[nz]/=selected_row_norms[nz]
            constraint_gradient_seconds=time.perf_counter()-gradient_start
            solver_start=time.perf_counter()
            proj_full_s,dual_full,info_full=project_halfspaces(G,d_full_s,fixed_full)
            proj_c2_s,dual_c2,info_c2=project_halfspaces(G,d_c2_s,fixed_c2)
            solver_seconds=time.perf_counter()-solver_start
            for ix,meta in enumerate(group_meta):
                meta.update({"full_dual_multiplier":float(dual_full[ix]),"increment_dual_multiplier":float(dual_c2[ix]),"ordinary_constraint_projection":float(np.dot(G[ix],d_full_s)+fixed_full[ix]),"increment_constraint_projection":float(np.dot(G[ix],d_c2_s)+fixed_c2[ix]),"projected_full_constraint_projection":float(np.dot(G[ix],proj_full_s)+fixed_full[ix]),"projected_increment_constraint_projection":float(np.dot(G[ix],proj_c2_s)+fixed_c2[ix])})
            d_projected=replace_selected(d_full,subset_indices,proj_full_s)
            projected_increment=replace_selected(d_c2,subset_indices,proj_c2_s)
            d_incremental=tuple(a+u for a,u in zip(d_base,projected_increment))
            d_matched=tuple_scaled(d_full,scale_base)
            candidates=(("ordinary",d_full),("constrained_full",d_projected),("magnitude_matched_ordinary",d_matched),("constrained_C2_increment",d_incremental),("base_only",d_base))
            candidate_rows={}
            original_digest=model_digest
            baseline_world=build_world_motion(decoded,rep_lengths,mean,std)
            baseline_blocks={ (q[0],q[1],q[2],tuple(q[3].detach().cpu().tolist())):q for q in blocks }
            baseline_metrics=motion_metrics(baseline_world,rep_states,rep_lengths,rep_geom)
            target_original={}
            for q,block_loss in c2_block_records:
                key=(q[0],q[1],q[2],tuple(q[3].detach().cpu().tolist()))
                target_original[key]=(q,block_loss)
            for arm,disp in candidates:
                restore_frozen_state()
                with torch.no_grad():
                    for p,d in zip(params,disp): p.add_(d.to(device=p.device,dtype=p.dtype))
                torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
                with torch.no_grad(): recon_after,pred_after=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                dec_after=ae.decode(pred_after.reshape(r*b,pred_after.shape[2],pred_after.shape[3]).transpose(1,2)).float()
                x_after=selected_velocity(support_velocities(dec_after,rep_lengths,mean,std,rep_geom)[0],rep_states)
                blocks_after=candidate_blocks(x_after,y4.reshape(r*b,2,frames-1,2),rep_state4.reshape(r*b,2,frames),rep_lengths)
                after_by_key={(q[0],q[1],q[2],tuple(q[3].detach().cpu().tolist())):q for q in blocks_after}
                group_actual={key:0.0 for key in grouped_blocks}
                for key,(q,before_loss) in target_original.items():
                    qa=after_by_key[key]; n=len(q[3]); tau=float(taus[q[0]])
                    fa=amplitude_features(qa[4]); fy=amplitude_features(qa[5]); err=.5*float((fa-fy).square().sum().detach())/(tau*tau*denom)
                    src=q[0]%b; fam="AIR" if q[2]==0 else "SLIDE"; catg="near_stationary" if float(q[5].norm(dim=-1).mean())<.02 else ("underpredicted" if float(q[4].norm(dim=-1).mean())<float(q[5].norm(dim=-1).mean()) else "overpredicted")
                    if args.replicate==1 and int(ids[src])==9581 and q[1]==1 and q[2]==0 and int(times.reshape(-1)[q[0]])==12 and len(q[3])==1: catg="target_9581_t12"
                    keyg=(src,int(ids[src]),q[1],fam,catg)
                    group_actual[keyg]=group_actual.get(keyg,0.0)+err
                    pred_speed=float(q[4].norm(dim=-1).mean().detach()); after_speed=float(qa[4].norm(dim=-1).mean().detach()); ref_speed=float(q[5].norm(dim=-1).mean().detach())
                    srcid=int(ids[src]); timestep=int(times.reshape(-1)[q[0]])
                    support_id=int(support_indices(q[2])); support_name={1:"pad",2:"toe_tip"}[support_id]
                    constrained_targets.append({"replicate":args.replicate,"split":args.split,"arm":arm,"source_id":srcid,"source_item":src,"replica":q[0]//b,"timestep":timestep,"foot":q[1],"foot_side":"left" if q[1]==0 else "right","state":q[2],"support_point_id":support_id,"support_point":support_name,"edges":n,"edge_indices":";".join(map(str,q[3].detach().cpu().tolist())),"category_preupdate":"near_stationary" if ref_speed<.02 else ("underpredicted" if pred_speed<ref_speed else "overpredicted"),"reference_speed_m_s":ref_speed,"predicted_speed_before_m_s":pred_speed,"predicted_speed_after_m_s":after_speed,"speed_error_before_m_s":abs(pred_speed-ref_speed),"speed_error_after_m_s":abs(after_speed-ref_speed),"amplitude_error_before":float(.5*(amplitude_features(q[4])-amplitude_features(q[5])).square().sum().detach()),"amplitude_error_after":float(.5*(fa-fy).square().sum().detach()),"actual_speed_error_change_m_s":abs(after_speed-ref_speed)-abs(pred_speed-ref_speed)})
                for ix,(key,meta) in enumerate(zip(grouped_blocks,group_meta)):
                    gdot_full=float(np.dot(G[ix],d_full_s)+fixed_full[ix]); gdot_proj=float(np.dot(G[ix],proj_full_s)+fixed_full[ix])
                    gdot_inc=float(np.dot(G[ix],proj_c2_s)+fixed_c2[ix]); gdot_total_d=gdot_inc+base_dots[ix]
                    meta_row={**meta,"replicate":args.replicate,"split":args.split,"ordinary_first_order":gdot_full,"constrained_full_first_order":gdot_proj,"incremental_C2_first_order":gdot_inc,"constrained_increment_full_first_order":gdot_total_d}
                    meta_row.update({"arm":arm,"actual_group_amplitude_error_change":group_actual.get(key,0.0)-baseline_group_error.get(key,0.0)})
                    constrained_groups.append(meta_row)
                parts_after=training.physical_nll(dec_after,rep_lengths,mean,std,rep_geom,rep_states,obs,var,CPIDM,include_air_height=True)
                tau_flat=taus.reshape(-1)
                c2_after=amplitude_component(blocks_after,tau_flat,denom,1.,lambda st:st==0)+amplitude_component(blocks_after,tau_flat,denom,1.,lambda st:st in (2,4,6))
                metrics_after=motion_metrics(build_world_motion(dec_after,rep_lengths,mean,std),rep_states,rep_lengths,rep_geom)
                finite=bool(torch.isfinite(recon_after) and torch.isfinite(pred_after).all() and torch.isfinite(c2_after) and all(v is None or math.isfinite(float(v)) for v in metrics_after.values()))
                if not finite: raise RuntimeError(f"nonfinite finite-displacement prediction for {arm}")
                candidate_rows[arm]={"displacement_norm":tuple_norm_cpu(disp),"cosine_vs_ordinary":sum(float(torch.sum(a.double()*z.double())) for a,z in zip(disp,d_full))/max(1e-30,tuple_norm_cpu(disp)*dfull_norm),"reconstruction_change":float(recon_after-recon),"STICK_change":float(parts_after["velocity"]-parts["velocity"]),"base_objective_change":float(recon_after+sum(parts_after.values())-B),"C2_change":float(c2_after-c2),"finite":finite,"motion_metrics_delta":{k:(None if metrics_after.get(k) is None or baseline_metrics.get(k) is None else metrics_after[k]-baseline_metrics[k]) for k in baseline_metrics}}
                restore_frozen_state()
                if digest_params(model)!=original_digest or not optimizer_matches_snapshot(): raise RuntimeError("constrained finite replay failed exact restoration")
            displacement_path=args.out/f"displacements_{args.replicate}.pt"
            torch.save({"checkpoint_sha256":checkpoint_hash,"replicate":args.replicate,"split":args.split,"parameter_names":pnames,"arms":{name:disp for name,disp in candidates},"projection_subset_indices":subset_indices},displacement_path)
            # Grouped first-order constraints use the native denominator and fixed
            # outside-subspace terms; record solver residuals and motion endpoints.
            constrained_summary.append({"replicate":args.replicate,"split":args.split,"condition":label,"device":torch.cuda.get_device_name(device),"checkpoint_sha256":checkpoint_hash,"constraint_definition":"source x foot x AIR/SLIDE family x frozen error category; sum of existing C2 block losses / (replicas*batch)","projection_subset":"DiffMLPs.net.final_layer only; all outside-subset dot products held fixed","subset_parameter_count":int(sum(params[i].numel() for i in subset_indices)),"trainable_parameter_count":int(sum(p.numel() for p in params)),"constraint_count":len(G),"zero_subset_gradient_constraints":int((~nz).sum()),"block_count":len(c2_block_records),"named_motion_9581_t12_single_block_found":named_target_key is not None,"refreshed_decode_max_abs_difference":refreshed_decoded_max_abs,"d_base_norm":dbase_norm,"d_full_norm":dfull_norm,"d_C2_increment_norm":dc2_norm,"magnitude_match_scale":scale_base,"base_adamw":base_step,"full_adamw":full_step,"full_projection_solver":info_full,"increment_projection_solver":info_c2,"constraint_gradient_seconds":constraint_gradient_seconds,"dual_solver_seconds":solver_seconds,"total_intervention_seconds":time.perf_counter()-constrained_start,"peak_cuda_allocated_gib":torch.cuda.max_memory_allocated(device)/(1024**3),"process_peak_rss_gib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2),"candidate_updates":candidate_rows,"displacement_artifact":str(displacement_path),"displacement_artifact_sha256":sha(displacement_path),"exact_model_restored":digest_params(model)==original_digest,"optimizer_restored":optimizer_matches_snapshot()})
        for k in (tuple(losses) if args.stronger_c2_only else ("R","N","S","remaining_physics","AIR_preservation","SLIDE_preservation","preservation_combined","B_no_AIR","B","C1","C1_rho1","C2")):
            all_gradient_rows.append({"condition":label,"replicate":args.replicate,"objective":k,"objective_value":float(losses[k].detach()),"gradient_norm":float(flat[k].norm()),"relative_norm_vs_B":float(flat[k].norm()/base.norm()) if base.norm()>0 else None,"cosine_reconstruction":cosine(flat[k],flat["R"]),"cosine_STICK":cosine(flat[k],flat["S"]),"cosine_B":cosine(flat[k],base),"rho":.25,"stick_speed_sd_m_s":stick_sd,"parameter_groups":group_rows(model,params,gs[k],gs["B"]),"physical_terms":{z:float(v.detach()) for z,v in parts.items()}})
        if args.population_attribution:
            # Source-level observables and own-source losses preserve all native replicas and the common denominator.
            c2_by_source={i:[] for i in range(b)}
            c2_by_category={}
            for q,block_loss in c2_block_records:
                src=q[0]%b; state=q[2]; xq,yq=q[4],q[5]
                fam="AIR" if state==0 else "SLIDE"
                ps=float(xq.norm(dim=-1).mean().detach()); rs=float(yq.norm(dim=-1).mean().detach())
                cat="near_stationary" if rs<.02 else ("underpredicted" if ps<rs else "overpredicted")
                c2_by_source[src].append(block_loss)
                c2_by_category.setdefault((fam,cat),[]).append(block_loss)
            g_c2=grad_tuple(c2,params,True)
            g_c2_flat=flatten_grads(g_c2,params).double()
            g_b_flat=flat["B"].double()
            g_categories={k:grad_tuple(torch.stack(v).sum()/denom,params,True) for k,v in c2_by_category.items()}
            g_categories_flat={k:flatten_grads(v,params).double() for k,v in g_categories.items()}
            named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
            def group_dots(gs0,gs1):
                bins={"MAR_transformer":([],[]),"contact_projection":([],[]),"DiffMLP_other":([],[]),"remaining":([],[])}
                for (name,_),a0,a1 in zip(named,gs0,gs1):
                    key="MAR_transformer" if name.startswith("MARTransformer.") else ("contact_projection" if name.startswith("DiffMLPs.") and any(z in name.lower() for z in ("physical","contact","condition")) else ("DiffMLP_other" if name.startswith("DiffMLPs.") else "remaining"))
                    if a0 is not None and a1 is not None: bins[key][0].append(a0.reshape(-1));bins[key][1].append(a1.reshape(-1))
                acc={k:(float(torch.dot(torch.cat(v0).double(),torch.cat(v1).double())) if v0 else 0.) for k,(v0,v1) in bins.items()}
                return acc
            # Cache source C2 gradients one source at a time. Target speed gradients are category-fixed source means.
            for src in range(b):
                own_records=c2_by_source[src]
                if not own_records: continue
                g_own=grad_tuple(torch.stack(own_records).sum()/denom,params,True)
                g_own_flat=flatten_grads(g_own,params).double()
                source_blocks=[q for q,_ in c2_block_records if q[0]%b==src]
                for family,allowed in (("AIR",{0}),("SLIDE",{2,4,6})):
                  for foot in (0,1):
                    fam_blocks=[q for q in source_blocks if q[2] in allowed and q[1]==foot]
                    if not fam_blocks: continue
                    pred_edges=torch.cat([q[4].norm(dim=-1) for q in fam_blocks]); ref_edges=torch.cat([q[5].norm(dim=-1) for q in fam_blocks])
                    speed=pred_edges.mean(); ref_speed=ref_edges.mean(); g_speed=grad_tuple(speed,params,True); g_speed_flat=flatten_grads(g_speed,params).double()
                    d_own=-float(torch.dot(g_speed_flat,g_own_flat)); d_full=-float(torch.dot(g_speed_flat,g_c2_flat)); d_other=d_full-d_own; d_b=-float(torch.dot(g_speed_flat,g_b_flat))
                    sign=1. if float(ref_speed.detach())>float(speed.detach()) else (-1. if float(ref_speed.detach())<float(speed.detach()) else 0.)
                    overall_category="near_stationary" if float(ref_speed.detach())<.02 else ("underpredicted" if float(speed.detach())<float(ref_speed.detach()) else "overpredicted")
                    row={"split":args.split,"replicate":args.replicate,"source_item":src,"source_id":int(ids[src]),"family":family,"foot":foot,"fixed_category":overall_category,"blocks":len(fam_blocks),"edges":int(sum(len(q[3]) for q in fam_blocks)),"target_speed_m_s":float(speed.detach()),"reference_speed_m_s":float(ref_speed.detach()),"correct_direction_sign":sign,"D_B":d_b,"D_C2_own_source":d_own,"D_C2_other_sources":d_other,"D_C2_full":d_full,"Q_C2_own_source":sign*d_own,"Q_C2_other_sources":sign*d_other,"Q_C2_full":sign*d_full,"Q_B":sign*d_b,"Q_B_plus_C2_1x":sign*(d_b+d_full),"Q_B_plus_C2_4x":sign*(d_b+4*d_full),"Q_B_plus_C2_16x":sign*(d_b+16*d_full),"Q_B_plus_C2_64x":sign*(d_b+64*d_full),"parameter_group_D_full":group_dots(g_speed,g_c2)}
                    for (cfam,ccat),gc_flat in g_categories_flat.items(): row[f"D_group_{cfam}_{ccat}"]=-float(torch.dot(g_speed_flat,gc_flat))
                    population_rows.append(row)
            # The saved stronger-C2 replay already contains the finite B/C2 movement outcomes.
            # Population mode performs directional attribution only; do not repeat optimizer replays.
            continue
        if not args.stronger_c2_only:
            # Alignment on all valid persistent edges with recorded clean and AE-reconstruction reference.
            for ref_name,refworld in (("recorded",reference_world),("AE_reconstruction",ae_reference_world)):
                refpoints=support_points_from_world(refworld,lengths,geom); yr=selected_velocity(refpoints,states)
                # first diffusion replica is representative for alignment; every replica retained for optimizer losses.
                xx=x4[0]; ss=states
                for st in (0,2,4,6,1,3,5):
                    mask=(ss[...,:-1]==st)&(ss[...,1:]==st)
                    valid=(torch.arange(frames-1,device=device)[None,None,:] < (lengths-1)[:,None,None])
                    mask=mask&valid
                    if not mask.any(): continue
                    xp=xx[mask]; yp=yr[mask]; sp=xp.norm(dim=-1); sr=yp.norm(dim=-1)
                    nondeg=(sp>1e-4)&(sr>1e-4)
                    cosine_dir=((xp[nondeg]*yp[nondeg]).sum(-1)/(sp[nondeg]*sr[nondeg])).mean() if nondeg.any() else None
                    token_i=torch.arange(frames-1,device=device)//token_stride
                    masked_tok=(pred[0].detach()-latent.permute(0,2,1)).abs().amax(-1)>0
                    pred_edge=masked_tok[:,token_i] | masked_tok[:,(torch.arange(frames-1,device=device)+1)//token_stride]
                    edge_masked=pred_edge[:,None,:].expand(-1,2,-1)[mask]
                    pred_start=masked_tok[:,token_i][:,None,:].expand(-1,2,-1)[mask]
                    pred_end=masked_tok[:,(torch.arange(frames-1,device=device)+1)//token_stride][:,None,:].expand(-1,2,-1)[mask]
                    both=pred_start&pred_end; mixedmask=pred_start^pred_end; visible=~(pred_start|pred_end)
                    lag,nlag=best_lag_summary(xx,yr,ss,lengths,st)
                    status={"any_predicted_token_edge_fraction":float(edge_masked.float().mean()) if edge_masked.numel() else None,"both_endpoints_predicted_fraction":float(both.float().mean()) if both.numel() else None,"mixed_predicted_visible_fraction":float(mixedmask.float().mean()) if mixedmask.numel() else None,"fully_visible_context_edge_fraction":float(visible.float().mean()) if visible.numel() else None,"median_best_speed_lag_frames":lag,"timing_episodes":nlag}
                    alignment_rows.append({"condition":label,"reference":ref_name,"replicate":args.replicate,"state":st,"eligible_sources":int(mask.any(dim=(1,2)).sum()),"eligible_edges":int(mask.sum()),"reference_speed_m_s":float(sr.mean()),"predicted_speed_m_s":float(sp.mean()),"velocity_vector_error_m_s":float((xp-yp).norm(dim=-1).mean()),"magnitude_error_m_s":float((sp-sr).abs().mean()),"direction_cosine":(float(cosine_dir) if cosine_dir is not None else None),"nearzero_reference_fraction":float((sr<.01).float().mean()),"nearzero_predicted_fraction":float((sp<.01).float().mean()),**status})
            # The preferred-scale classification is per block and remains separated by slow/fast reference-relative strata.
            for row in blockpref_rows:
                if row["condition"]==label and row["replicate"]==args.replicate:
                    ds=float(row["scale_derivative"]);ds2=float(row["C2_scale_derivative"]);slow=bool(row["amplitude_underprediction"])
                    row.update({"C1_acceleration_incentive":bool(ds<0),"C2_acceleration_incentive":bool(ds2<0),"incorrect_C1_slowing_pressure":bool(slow and ds>0),"incorrect_C2_slowing_pressure":bool(slow and ds2>0)})
            # Controlled 20% reduction: selectively lower STICK vs lower all horizontal velocities.
            stickmask=((rep_states[...,:-1]==rep_states[...,1:])&((rep_states[...,1:]==1)|(rep_states[...,1:]==3)|(rep_states[...,1:]==5)))
            sticktau=taus[:,None,None]
            stickquad=((x.square().sum(-1)/(2*sticktau.square()))*stickmask).sum()/denom
            stick_delta=(.8**2-1)*stickquad
            c1_80_loss=(torch.cat(c1_80_terms).sum()/denom) if c1_80_terms else recon.new_zeros(())
            c2_80_loss=(torch.cat(c2_80_terms).sum()/denom) if c2_80_terms else recon.new_zeros(())
            for cand,current,all80 in (("C1",c1,c1_80_loss),("C2",c2,c2_80_loss)):
                selective_score=B+stick_delta+current; all_score=B+stick_delta+all80
                selectivity_rows.append({"condition":label,"replicate":args.replicate,"candidate":cand,"stick_reference_relative_change":-20.0,"all_velocity_reference_relative_change":-20.0,"selective_score":float(selective_score.detach()),"all_velocity_score":float(all_score.detach()),"prefers_selective_stick_correction":bool(selective_score<all_score),"selective_minus_all":float((selective_score-all_score).detach())})
        if args.apply_displacement:
            payload=torch.load(args.apply_displacement,map_location="cpu",weights_only=False)
            if payload.get("checkpoint_sha256")!=checkpoint_hash: raise RuntimeError("held-out displacement checkpoint identity mismatch")
            if payload.get("parameter_names")!=[n for n,p in model.named_parameters() if p.requires_grad]: raise RuntimeError("held-out displacement parameter ordering mismatch")
            original_digest=model_digest
            before_world=build_world_motion(decoded,rep_lengths,mean,std)
            before_metrics=motion_metrics(before_world,rep_states,rep_lengths,rep_geom)
            target_original={ (q[0],q[1],q[2],tuple(q[3].detach().cpu().tolist())):(q,loss) for q,loss in c2_block_records }
            ref_rep=reference_world.repeat(r,1,1,1)
            for arm,disp in payload["arms"].items():
                restore_frozen_state()
                with torch.no_grad():
                    for p,d in zip(params,disp): p.add_(d.to(device=p.device,dtype=p.dtype))
                torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
                with torch.no_grad(): recon_after,pred_after=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                dec_after=ae.decode(pred_after.reshape(r*b,pred_after.shape[2],pred_after.shape[3]).transpose(1,2)).float()
                x_after=selected_velocity(support_velocities(dec_after,rep_lengths,mean,std,rep_geom)[0],rep_states)
                blocks_after=candidate_blocks(x_after,y4.reshape(r*b,2,frames-1,2),rep_state4.reshape(r*b,2,frames),rep_lengths)
                after_by_key={(q[0],q[1],q[2],tuple(q[3].detach().cpu().tolist())):q for q in blocks_after}
                for key,(q,_) in target_original.items():
                    qa=after_by_key[key]; pred_before=float(q[4].norm(dim=-1).mean());pred_after_speed=float(qa[4].norm(dim=-1).mean());ref_speed=float(q[5].norm(dim=-1).mean())
                    support_id=int(support_indices(q[2])); heldout_targets.append({"training_replicate":int(payload["replicate"]),"validation_replicate":args.replicate,"source_id":int(ids[q[0]%b]),"replica":q[0]//b,"timestep":int(times.reshape(-1)[q[0]]),"foot":q[1],"foot_side":"left" if q[1]==0 else "right","state":q[2],"support_point_id":support_id,"support_point":{1:"pad",2:"toe_tip"}[support_id],"edges":len(q[3]),"category_preupdate":"near_stationary" if ref_speed<.02 else ("underpredicted" if pred_before<ref_speed else "overpredicted"),"reference_speed_m_s":ref_speed,"predicted_speed_before_m_s":pred_before,"predicted_speed_after_m_s":pred_after_speed,"speed_error_before_m_s":abs(pred_before-ref_speed),"speed_error_after_m_s":abs(pred_after_speed-ref_speed),"speed_error_change_m_s":abs(pred_after_speed-ref_speed)-abs(pred_before-ref_speed),"arm":arm})
                parts_after=training.physical_nll(dec_after,rep_lengths,mean,std,rep_geom,rep_states,obs,var,CPIDM,include_air_height=True)
                c2_after=amplitude_component(blocks_after,taus.reshape(-1),float(r*b),1.,lambda st:st==0)+amplitude_component(blocks_after,taus.reshape(-1),float(r*b),1.,lambda st:st in (2,4,6))
                metrics_after=motion_metrics(build_world_motion(dec_after,rep_lengths,mean,std),rep_states,rep_lengths,rep_geom)
                heldout_summary.append({"training_replicate":int(payload["replicate"]),"validation_replicate":args.replicate,"arm":arm,"sources":len(ids),"blocks":len(target_original),"reconstruction_change":float(recon_after-recon),"STICK_change":float(parts_after["velocity"]-parts["velocity"]),"base_objective_change":float(recon_after+sum(parts_after.values())-B),"C2_change":float(c2_after-c2),"motion_metrics_delta":{k:(None if metrics_after.get(k) is None or before_metrics.get(k) is None else metrics_after[k]-before_metrics[k]) for k in before_metrics}})
                restore_frozen_state()
                if digest_params(model)!=original_digest or not optimizer_matches_snapshot(): raise RuntimeError("held-out displacement replay failed exact restoration")
        if args.stronger_c2_only and not args.four_arm_c2 and not args.constrained_displacement and not args.apply_displacement:
            original_digest=model_digest
            target_rows=[]
            baseline_world=build_world_motion(decoded,rep_lengths,mean,std)
            baseline_metrics=motion_metrics(baseline_world,rep_states,rep_lengths,rep_geom)
            reference_rep=reference_world.repeat(r,1,1,1)
            c2_extra=gradient_difference(gs["C2"],gs["B"],params)
            control_delta=None
            candidates=[("B",1.0,gs["B"])]
            for ratio in (1.0,0.5,0.25,0.125):
                candidates.append(("C2",ratio,scaled_gradient(gs["B"],c2_extra,params,1/(ratio*ratio))))
            for obj,ratio,use in candidates:
                optimizer.zero_grad(set_to_none=True)
                for p,g in zip(params,use): p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype).clone()
                pre=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).detach())
                clip_scale=min(1.,1/pre) if pre>0 else 1.
                postnorm=min(pre,1.)
                optimizer.step()
                delta_flat=torch.cat([(p.detach().cpu()-original_cpu[i]).reshape(-1) for i,p in enumerate(all_params) if p.requires_grad])
                if obj=="B": control_delta=delta_flat.clone()
                upd_cos=cosine(delta_flat,control_delta) if control_delta is not None else None
                vector_diff=float((delta_flat-control_delta).norm()/control_delta.norm()) if control_delta is not None and float(control_delta.norm())>0 else 0.0
                # Verify the requested exact B + precision * (C2-B) construction before clipping.
                scale=1/(ratio*ratio) if obj=="C2" else 0.0
                max_scale_error=0.0
                if obj=="C2":
                    for bg,eg,ug in zip(gs["B"],c2_extra,use):
                        if ug is None: continue
                        expect=(torch.zeros_like(ug) if bg is None else bg)+scale*(torch.zeros_like(ug) if eg is None else eg)
                        max_scale_error=max(max_scale_error,float((ug-expect).abs().max()))
                row={"condition":label,"replicate":args.replicate,"candidate":obj,"sd_ratio":ratio,"precision_multiplier":(1/(ratio*ratio) if obj=="C2" else 0.0),
                     "gradient_norm_preclip":pre,"gradient_clip_scale":clip_scale,"gradient_norm_postclip":postnorm,
                     "adamw_displacement_norm":float(delta_flat.norm()),"relative_displacement_change_vs_B":(float(delta_flat.norm()/control_delta.norm()-1) if control_delta is not None and float(control_delta.norm())>0 else 0.0),
                     "relative_update_vector_difference_vs_B":vector_diff,"cosine_displacement_vs_B":upd_cos,
                     "gradient_group_summary":group_rows(model,params,use,gs["B"]),"adamw_group_update_summary":update_group_rows(model,delta_flat,control_delta),
                     "scaled_gradient_max_abs_identity_error":max_scale_error,
                     "reconstruction_loss_first_order_change":float(torch.dot(flat["R"].double(),delta_flat.double())),
                     "STICK_loss_first_order_change":float(torch.dot(flat["S"].double(),delta_flat.double())),
                     "AIR_preservation_first_order_change":scale*float(torch.dot(flat["C2_AIR"].double(),delta_flat.double())),
                     "SLIDE_preservation_first_order_change":scale*float(torch.dot(flat["C2_SLIDE"].double(),delta_flat.double()))}
                torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
                with torch.no_grad(): recon_after,pred_after=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                dec_after=ae.decode(pred_after.reshape(r*b,pred_after.shape[2],pred_after.shape[3]).transpose(1,2)).float()
                world_after=build_world_motion(dec_after,rep_lengths,mean,std)
                after_metrics=motion_metrics(world_after,rep_states,rep_lengths,rep_geom)
                parts_after=training.physical_nll(dec_after,rep_lengths,mean,std,rep_geom,rep_states,obs,var,CPIDM,include_air_height=True)
                x_after=selected_velocity(support_velocities(dec_after,rep_lengths,mean,std,rep_geom)[0],rep_states)
                blocks_after=candidate_blocks(x_after,y4.reshape(r*b,2,frames-1,2),rep_state4.reshape(r*b,2,frames),rep_lengths)
                tau_flat=taus.reshape(-1)
                c2air_before_scaled=amplitude_component(blocks,tau_flat,denom,scale,lambda st:st==0)
                c2slide_before_scaled=amplitude_component(blocks,tau_flat,denom,scale,lambda st:st in (2,4,6))
                c2air_after=amplitude_component(blocks_after,tau_flat,denom,scale,lambda st:st==0)
                c2slide_after=amplitude_component(blocks_after,tau_flat,denom,scale,lambda st:st in (2,4,6))
                c2_after=c2air_after+c2slide_after
                base_after=recon_after+sum(parts_after.values())
                row["motion_metrics_before"]=baseline_metrics;row["motion_metrics_after"]=after_metrics
                row["motion_metrics_delta"]={k:(None if baseline_metrics.get(k) is None or after_metrics.get(k) is None else after_metrics[k]-baseline_metrics[k]) for k in baseline_metrics}
                row["source_movement_rows"]=c2_reference_metrics(world_after,reference_rep,rep_states,rep_lengths,rep_geom,baseline_world,b)
                row["actual_reconstruction_change"]=float(recon_after-recon)
                row["actual_STICK_loss_change"]=float(parts_after["velocity"]-parts["velocity"])
                row["actual_B_objective_change"]=float(base_after-B)
                row["actual_C2_AIR_change"]=float(c2air_after-c2air_before_scaled)
                row["actual_C2_SLIDE_change"]=float(c2slide_after-c2slide_before_scaled)
                row["actual_combined_objective_change"]=float(base_after+c2_after-(B+c2air_before_scaled+c2slide_before_scaled)) if obj=="C2" else float(base_after-B)
                row["finite_forward"] = all(v is None or math.isfinite(float(v)) for v in after_metrics.values()) and math.isfinite(float(recon_after)) and math.isfinite(float(parts_after["velocity"])) and math.isfinite(float(c2_after))
                target_rows.append(row)
                restore_frozen_state()
                if any(not torch.equal(p.detach().cpu(),old) for p,old in zip(all_params,original_cpu)): raise RuntimeError("raw model restore mismatch after stronger C2 replay")
                if not optimizer_matches_snapshot(): raise RuntimeError("AdamW moment restore mismatch after stronger C2 replay")
            all_motion_rows.extend(target_rows)
        elif not args.four_arm_c2 and not args.constrained_displacement and not args.apply_displacement:
            # Apply B/C1/C2 hypothetical AdamW displacements, restoring exact raw weights/moments each time.
            original_digest=model_digest
            target_rows=[]
            baseline_deltas={}
            base_metrics=motion_metrics(build_world_motion(decoded,rep_lengths,mean,std),rep_states,rep_lengths,rep_geom)
            for obj in ("B","C1","C1_rho1","C2"):
                gvec=gs[obj]
                # Convert physical-only candidate gradient to update parameter ordering (clip params stay None).
                for ratio in (1.,2.,4.,8.):
                    scale=1/(ratio*ratio)
                    if obj=="B": use=gs["B"]
                    elif obj in ("C1","C1_rho1"):
                        extra=gs["preservation_combined"] if obj=="C1" else gradient_difference(gs["C1_rho1"],gs["B"],params)
                        use=scaled_gradient(gs["B"],extra,params,scale)
                    else:
                        # C2's amplitude gradient computed on the same reference/features at tau=stick_sd; rescale exactly.
                        use=scaled_gradient(gs["B"],gradient_difference(gs["C2"],gs["B"],params),params,scale)
                    # Map gradient tuple to model param order; model params requiring grad are the exact optimizer params in this checkpoint.
                    optimizer.zero_grad(set_to_none=True)
                    for p,g in zip(params,use): p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype).clone()
                    pre=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).detach())
                    postnorm=min(pre,1.)
                    if pre>0: clip_scale=min(1.,1/pre)
                    else: clip_scale=1.
                    optimizer.step()
                    delta_flat=torch.cat([(p.detach().cpu()-original_cpu[i]).reshape(-1) for i,p in enumerate(all_params) if p.requires_grad])
                    if obj=="B": baseline_deltas[ratio]=delta_flat.clone()
                    base_delta=baseline_deltas.get(ratio)
                    upd_cos=cosine(delta_flat,base_delta) if base_delta is not None else None
                    vector_diff=float((delta_flat-base_delta).norm()/base_delta.norm()) if base_delta is not None and float(base_delta.norm())>0 else None
                    row={"condition":label,"replicate":args.replicate,"candidate":obj,"sd_ratio":ratio,"gradient_norm_preclip":pre,"gradient_clip_scale":clip_scale,"gradient_norm_postclip":postnorm,"adamw_displacement_norm":float(delta_flat.norm()),"relative_displacement_change_vs_B":None,"relative_update_vector_difference_vs_B":vector_diff,"cosine_displacement_vs_B":upd_cos}
                    # Evaluate actual predicted-clean motion at r=1 only; ratio sweeps reuse the exact loss gradients.
                    if ratio==1.:
                        torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
                        with torch.no_grad(): recon_after,pred_after=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
                        dec_after=ae.decode(pred_after.reshape(r*b,pred.shape[2],pred.shape[3]).transpose(1,2)).float()
                        after_metrics=motion_metrics(build_world_motion(dec_after,rep_lengths,mean,std),rep_states,rep_lengths,rep_geom)
                        row["motion_metrics_before"]=base_metrics;row["motion_metrics_after"]=after_metrics
                        row["motion_metrics_delta"]={k:(None if base_metrics.get(k) is None or after_metrics.get(k) is None else after_metrics[k]-base_metrics[k]) for k in base_metrics}
                        row["reconstruction_loss_first_order_change"]=float(torch.dot(flat["R"].double(),delta_flat.double()))
                        row["STICK_loss_first_order_change"]=float(torch.dot(flat["S"].double(),delta_flat.double()))
                        row["AIR_preservation_first_order_change"]=float(torch.dot(flat["AIR_preservation"].double(),delta_flat.double()))
                        row["SLIDE_preservation_first_order_change"]=float(torch.dot(flat["SLIDE_preservation"].double(),delta_flat.double()))
                    target_rows.append(row)
                    # Restore the exact raw weights and AdamW moments before each independent replay.
                    restore_frozen_state()
                    if any(not torch.equal(p.detach().cpu(),old) for p,old in zip(all_params,original_cpu)): raise RuntimeError("raw model restore mismatch after disposable AdamW replay")
                    if not optimizer_matches_snapshot(): raise RuntimeError("AdamW moment restore mismatch after disposable replay")
                # record B comparator for relative differences after all candidate updates are available
            bnorm=next(q["adamw_displacement_norm"] for q in target_rows if q["candidate"]=="B" and q["sd_ratio"]==1.)
            for q in target_rows:
                q["relative_displacement_change_vs_B"]=q["adamw_displacement_norm"]/bnorm-1 if bnorm else None
                all_motion_rows.append(q)
        # Restore before next time point and validate no gradient/optimizer residue.
        restore_frozen_state()
        if digest_params(model)!=model_digest: raise RuntimeError("original model weights changed across frozen diagnostic")
        logrow={"replicate":args.replicate,"condition":label,"device":torch.cuda.get_device_name(device),"blocks":len(blocks),"B":float(B.detach()),"C2":float(C2.detach())}
        if not args.stronger_c2_only: logrow["C1"]=float(C1.detach())
        print(json.dumps(logrow),flush=True)
        del recon,pred,decoded,pts,parts,gs,flat,blocks
        torch.cuda.empty_cache()
    # Write per-worker compact CSVs; nested JSON kept as compact strings.
    output_rows=[(f"gradients_{args.replicate}.csv",all_gradient_rows),(f"adamw_motion_{args.replicate}.csv",all_motion_rows),(f"alignment_{args.replicate}.csv",alignment_rows),(f"block_preferences_{args.replicate}.csv",blockpref_rows),(f"stress_{args.replicate}.csv",stress_rows),(f"selectivity_{args.replicate}.csv",selectivity_rows)]
    if args.four_arm_c2:
        output_rows.extend([(f"four_arm_updates_{args.replicate}.csv",four_arm_updates),(f"four_arm_motion_blocks_{args.replicate}.csv",four_arm_motion),(f"four_arm_target_directions_{args.replicate}.csv",four_arm_target_directions)])
        (args.out/f"four_arm_gradients_{args.replicate}.json").write_text(json.dumps(finite_json(four_arm_gradient_meta),indent=2)+"\n")
    if args.constrained_displacement:
        output_rows.extend([(f"constrained_summary_{args.replicate}.csv",constrained_summary),(f"constrained_targets_{args.replicate}.csv",constrained_targets),(f"constrained_groups_{args.replicate}.csv",constrained_groups)])
    if args.apply_displacement:
        output_rows.extend([(f"heldout_summary_{args.replicate}.csv",heldout_summary),(f"heldout_targets_{args.replicate}.csv",heldout_targets)])
    if args.five_objective_correction:
        output_rows.extend([(f"five_objective_summary_{args.replicate}.csv",five_summary),(f"five_objective_rows_{args.replicate}.csv",five_objectives),(f"five_target_edges_{args.replicate}.csv",five_targets),(f"five_finite_difference_{args.replicate}.csv",five_finite_difference)])
    if args.population_attribution: output_rows.append((f"population_attribution_{args.replicate}.csv",population_rows))
    for filename,rows in output_rows:
        with (args.out/filename).open("w",newline="") as f:
            if not rows: continue
            fields=list(dict.fromkeys(k for row in rows for k in row)); w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for row in rows: w.writerow({k:(json.dumps(finite_json(v),separators=(",",":")) if isinstance(v,(dict,list,tuple)) else v) for k,v in row.items()})
    schedule_meta={"timesteps":schedule,"num_timesteps":int(diffusion.num_timesteps),"posterior_variance_clipped":postvars.detach().cpu().tolist(),"stick_speed_sd_m_s":stick_sd,"air_height_mean_m":float(obs.scales()["air_height_mean"].detach()),"air_height_sd_m":float(obs.scales()["air_height_sd"].detach()),"c_pidm":CPIDM,"model_digest_initial":model_digest,"model_digest_final":digest_params(model),"optimizer_group_config":[{k:v for k,v in g.items() if k!="params"} for g in optimizer.param_groups]}
    (args.out/f"schedule_{args.replicate}.json").write_text(json.dumps(finite_json(schedule_meta),indent=2,default=str)+"\n")
    (args.out/f"complete_{args.replicate}.json").write_text(json.dumps({"replicate":args.replicate,"device":torch.cuda.get_device_name(device),"model_digest_unchanged":model_digest==digest_params(model),"optimizer_state_unchanged":optimizer_matches_snapshot(),"checkpoint":str(checkpoint),"checkpoint_update":checkpoint_update,"checkpoint_epoch":int(source_meta["checkpoint_epoch"]),"checkpoint_offset":int(source_meta["checkpoint_offset"]),"checkpoint_sha256":checkpoint_hash},indent=2)+"\n")


if __name__=="__main__": main()
