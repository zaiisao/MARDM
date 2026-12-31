"""Matched 100-update continuation for the frozen five-objective correction."""
import argparse, copy, csv, hashlib, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/human-rewrite-gradient-conflict"))
import run as training
sys.path.insert(0, str(ROOT / "research/frozen-velocity-counterbalance"))
import run_replay as replay
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.physical_likelihood import physical_nll
from utils.motion_process import recover_from_ric
from utils.train_utils import update_ema

CKPT = Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")
CKPT_SHA = "0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1"
CPIDM = 0.0003890523122530724
SELECTED = ("DiffMLPs.net.final_layer.linear.weight", "DiffMLPs.net.final_layer.linear.bias")
MILESTONES = (1, 5, 10, 25, 50, 100)
NAMES = replay.FIVE_OBJECTIVE_NAMES
OUT_ROOT = Path("/disk2/janine/mardm_five_objective_continuation")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha(*values):
    h = hashlib.sha256()
    for value in values:
        if torch.is_tensor(value):
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(json.dumps(value, sort_keys=True, default=str).encode())
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def finite(x):
    if isinstance(x, float) and not math.isfinite(x): return None
    if isinstance(x, np.generic): return finite(x.item())
    if isinstance(x, dict): return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [finite(v) for v in x]
    return x


def rng_state(device):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state().clone(),
            torch.cuda.get_rng_state(device).clone())


def set_rng(state, device):
    py, nps, ts, cs = state
    random.setstate(py); np.random.set_state(nps); torch.set_rng_state(ts)
    torch.cuda.set_rng_state(cs, device)


def rng_hash(device):
    return tensor_sha(torch.get_rng_state(), torch.cuda.get_rng_state(device))


def compact_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("clip_model.")}


def load_components(device):
    if sha(CKPT) != CKPT_SHA: raise RuntimeError("update-2000 checkpoint SHA mismatch")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    if (int(ck["total_it"]), int(ck["epoch"]), int(ck["offset"])) != (2000, 6, 5440):
        raise RuntimeError("checkpoint position differs from update 2000 / epoch 6 / offset 5440")
    mean_np = np.load(training.NORMALIZER / "Mean.npy").astype("float32")
    std_np = np.load(training.NORMALIZER / "Std.npy").astype("float32")
    mean = torch.as_tensor(mean_np, device=device); std = torch.as_tensor(std_np, device=device)
    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(training.AE, map_location="cpu", weights_only=False)["ae"], strict=True)
    ae.to(device).eval().requires_grad_(False)
    post = ContactModel()
    post.load_state_dict(torch.load(training.POST, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    post.to(device).eval().requires_grad_(False)
    model = MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width, cond_mode="text",
        temporal_stride=ae.temporal_stride, contact_model=post).to(device)
    missing, unexpected = model.load_state_dict(ck["mardm"], strict=False)
    if unexpected or any(not k.startswith("clip_model.") for k in missing):
        raise RuntimeError(f"raw model restore mismatch: {missing}/{unexpected}")
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    missing, unexpected = ema.load_state_dict(ck["ema_mardm"], strict=False)
    if unexpected or any(not k.startswith("clip_model.") for k in missing):
        raise RuntimeError(f"EMA restore mismatch: {missing}/{unexpected}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(.9, .99), weight_decay=0.)
    opt.load_state_dict(ck["opt_mardm"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[50000], gamma=.1)
    sched.load_state_dict(ck["scheduler"])
    if "rng_python" in ck:
        random.setstate(ck["rng_python"]); np.random.set_state(ck["rng_numpy"])
        torch.set_rng_state(ck["rng_torch"])
        saved_cuda = ck["rng_cuda"]
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        physical = int(visible.split(",")[0]) if visible else 0
        if len(saved_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved_cuda)
        else:
            if physical >= len(saved_cuda): raise RuntimeError("checkpoint has no RNG state for assigned physical GPU")
            torch.cuda.set_rng_state(saved_cuda[physical], device=device)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    params = [p for p in model.parameters() if p.requires_grad]
    name_to_index = {n: i for i, n in enumerate(n for n, p in model.named_parameters() if p.requires_grad)}
    if any(n not in name_to_index for n in SELECTED): raise RuntimeError("selected final-linear parameter missing")
    selected_indices = [name_to_index[n] for n in SELECTED]
    selected = [params[i] for i in selected_indices]
    if sum(p.numel() for p in selected) != 918016: raise RuntimeError("selected parameter count mismatch")
    init_digest = replay.digest_params(model)
    return ck, ae, post, model, ema, opt, sched, mean, std, mean_np, std_np, params, selected, selected_indices, init_digest


def train_order(ds_size):
    return np.random.default_rng(3407 + 6 - 1).permutation(ds_size)


def make_train_draw(model, ae, post, batch, mean, std, step, device):
    captions, motion, lengths, _ = batch
    r, b = model.diffmlps_batch_mul, motion.shape[0]
    if step == 1:
        with torch.no_grad():
            latent = ae.encode(motion)
            joints = recover_from_ric(motion * std + mean, 22)
            text = model.encode_text(captions)
            torch.manual_seed(732904); torch.cuda.manual_seed_all(732904)
            side = torch.arange(2, device=device).repeat(b)
            geom, states = post.sample_posterior(
                joints[:, :, [7, 8]].transpose(1, 2).reshape(2*b, motion.shape[1], 3),
                joints[:, :, [10, 11]].transpose(1, 2).reshape(2*b, motion.shape[1], 3),
                lengths.repeat_interleave(2), side, text.repeat_interleave(2, 0))
            geom = geom.reshape(b, 12); states = states.reshape(b, 2, motion.shape[1])
        torch.manual_seed(736904); torch.cuda.manual_seed_all(736904)
        times = torch.randint(model.DiffMLPs.train_diffusion.num_timesteps, (r, b), device=device)
        torch.manual_seed(736904); torch.cuda.manual_seed_all(736904)
        return latent, text, geom, states, times, lengths
    torch.manual_seed(200000 + step); torch.cuda.manual_seed_all(200000 + step)
    times = torch.randint(model.DiffMLPs.train_diffusion.num_timesteps, (r, b), device=device)
    with torch.no_grad():
        latent = ae.encode(motion)
        joints = recover_from_ric(motion * std + mean, 22)
        text = model.encode_text(captions)
        side = torch.arange(2, device=device).repeat(b)
        geom, states = post.sample_posterior(
            joints[:, :, [7, 8]].transpose(1, 2).reshape(2*b, motion.shape[1], 3),
            joints[:, :, [10, 11]].transpose(1, 2).reshape(2*b, motion.shape[1], 3),
            lengths.repeat_interleave(2), side, text.repeat_interleave(2, 0))
        geom = geom.reshape(b, 12); states = states.reshape(b, 2, motion.shape[1])
    return latent, text, geom, states, times, lengths


def forward_objectives(model, ae, post, batch, context, mean, std, include_graph):
    latent, text, geom, states, times, lengths = context
    r, b = model.diffmlps_batch_mul, batch[1].shape[0]
    pred_seed_before = rng_hash(batch[1].device)
    recon, pred = model.forward_loss(latent, batch[0], lengths // ae.temporal_stride,
                                     geom, states, times, cond_vector=text)
    pred_rng_after = rng_hash(batch[1].device)
    frames = batch[1].shape[1]
    decoded = ae.decode(pred.reshape(r*b, pred.shape[2], pred.shape[3]).transpose(1, 2)).float()
    rep_lengths = lengths.repeat(r); rep_states = states.repeat(r, 1, 1); rep_geom = geom.repeat(r, 1)
    diffusion = model.DiffMLPs.train_diffusion
    variance = torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped, device=batch[1].device, dtype=torch.float32))
    terms = physical_nll(decoded, rep_lengths, mean, std, rep_geom, rep_states,
        post.observation_likelihood, variance[times.reshape(-1)], CPIDM, include_air_height=True)
    points, _, _ = replay.support_velocities(decoded, rep_lengths, mean, std, rep_geom)
    x = replay.selected_velocity(points, rep_states)
    reference_world = replay.build_world_motion(batch[1], lengths, mean, std)
    ref_points = replay.support_points_from_world(reference_world, lengths, geom)
    y = replay.selected_velocity(ref_points, states)
    x4 = x.reshape(r, b, 2, frames-1, 2)
    y4 = y.unsqueeze(0).expand(r, -1, -1, -1, -1)
    state4 = states.reshape(1, b, 2, frames).expand(r, -1, -1, -1)
    rep_state4 = rep_states.reshape(r, b, 2, frames)
    masks, speeds, ref_speeds, errors = replay.five_objective_masks(
        x4, y4, rep_state4, rep_lengths, r, b)
    values = replay.five_objective_values(x4, y4, masks)
    obs = post.observation_likelihood
    stick_sd = float(obs.scales()["stick_speed_sd"].detach().cpu())
    taus = stick_sd * torch.sqrt(variance[times.reshape(-1)] / CPIDM)
    blocks = replay.candidate_blocks(x4.reshape(r*b, 2, frames-1, 2),
        y4.reshape(r*b, 2, frames-1, 2), rep_state4.reshape(r*b, 2, frames), rep_lengths)
    c2 = replay.amplitude_component(blocks, taus, float(r*b), 1., lambda st: st in (0, 2, 4, 6))
    base = recon + sum(terms.values())
    total = base + c2
    aux = (decoded, x4, y4, rep_state4, masks, values, recon, terms, c2, total,
           times, pred_seed_before, pred_rng_after)
    return aux


def apply_selected_target(selected, direction, radius, selected_before):
    with torch.no_grad():
        flat = torch.cat([p.detach().reshape(-1) for p in selected])
        # Replace the native selected-layer proposal with the normalized
        # correction from S_before; do not add a second displacement.
        target = selected_before.to(device=flat.device, dtype=flat.dtype) + (direction.to(device=flat.device, dtype=flat.dtype) * float(radius))
        offset = 0
        for p in selected:
            n = p.numel(); p.copy_(target[offset:offset+n].reshape_as(p)); offset += n


def five_direction(values, selected, arm):
    valid = [(name, value) for name, value in zip(NAMES, values) if value is not None]
    if len(valid) != 5: return None, {"fallback": "empty_objective", "empty": [n for n,v in zip(NAMES,values) if v is None]}
    rows = []
    for _, value in valid:
        gs = torch.autograd.grad(value, selected, retain_graph=True, allow_unused=True)
        if any(g is None for g in gs): return None, {"fallback": "unused_selected_gradient"}
        rows.append(torch.cat([g.reshape(-1) for g in gs]).detach().double())
    G = torch.stack(rows); norms = G.norm(dim=1)
    if not bool(torch.isfinite(G).all()) or bool((norms <= 0).any()):
        return None, {"fallback": "zero_or_nonfinite_gradient", "norms": norms.cpu().tolist()}
    if arm == "C":
        v = -G.mean(0); direction = v / v.norm()
        gram = G @ G.T; coefficients = None; A = None; K = None
    else:
        A = G / norms[:, None]; K = A @ A.T
        coefficients = torch.linalg.solve(K + 1e-6 * torch.eye(5, device=G.device, dtype=torch.float64), 1. / norms)
        v = -(A.T @ coefficients); direction = v / v.norm(); gram = K
    if not bool(torch.isfinite(direction).all()): return None, {"fallback": "nonfinite_direction"}
    eig = torch.linalg.eigvalsh((G / norms[:,None]) @ (G / norms[:,None]).T)
    positive = eig[eig > max(1e-14, float(eig.max()) * 1e-12)]
    meta = {"fallback": None, "names": list(NAMES), "gradient_norms": norms.cpu().tolist(),
        "cosine_matrix": ((G @ G.T) / (norms[:,None] * norms[None,:])).cpu().tolist(),
        "normalized_gram": ((G / norms[:,None]) @ (G / norms[:,None]).T).cpu().tolist(),
        "gram_eigenvalues": eig.cpu().tolist(), "condition_number_regularized": float((eig.max()+1e-6)/(max(0.,float(eig.min()))+1e-6)),
        "effective_rank": float(eig.sum().square() / eig.square().sum()),
        "coefficients": None if coefficients is None else coefficients.cpu().tolist(),
        "first_order_unit_direction": (G @ direction).cpu().tolist(),
        "first_order_unscaled_direction": (G @ v).cpu().tolist(),
        "solver_residual": None if coefficients is None else float(((K+1e-6*torch.eye(5,device=G.device,dtype=torch.float64))@coefficients-1./norms).norm())}
    return direction, meta


def edge_rows(x4, y4, state4, lengths, source_indices, fixed_categories=None):
    x = x4.detach().cpu().numpy(); y = y4.detach().cpu().numpy()
    st = state4.detach().cpu().numpy(); lens = lengths.detach().cpu().numpy()
    rr, bb = x.shape[:2]; rows = []
    for ri in range(rr):
      for bi in range(bb):
       n = int(lens[bi])-1
       for fi in range(2):
        for ei in range(n):
         if st[ri,bi,fi,ei] != st[ri,bi,fi,ei+1]: continue
         state = int(st[ri,bi,fi,ei+1]); fam = "AIR" if state == 0 else ("SLIDE" if state in (2,4,6) else ("STICK" if state in (1,3,5) else "OTHER"))
         if fam == "OTHER": continue
         ps = float(np.linalg.norm(x[ri,bi,fi,ei])); rs = float(np.linalg.norm(y[ri,bi,fi,ei])); err = ps-rs
         if fam == "STICK": cat = "STICK"
         elif rs < .02: cat = "near_stationary"
         elif err > .05: cat = "overpredicted"
         elif err < -.05: cat = "underpredicted"
         else: cat = "within_tolerance"
         basecat = None; base_speed = None
         if fixed_categories is not None:
            baseline = fixed_categories.get((int(source_indices[bi]),ri,fi,state,ei),None)
            if isinstance(baseline,dict): basecat=baseline.get("category",cat); base_speed=baseline.get("speed")
            elif baseline is not None: basecat=baseline
         if basecat is None: basecat=cat
         rows.append({"source_id":int(source_indices[bi]),"replica":ri,"foot":"left" if fi==0 else "right",
          "foot_index":fi,"state":state,"family":fam,"edge":ei,"reference_speed_m_s":rs,
          "predicted_speed_m_s":ps,"signed_error_m_s":err,"absolute_error_m_s":abs(err),
          "dynamic_category":cat,"fixed_baseline_category":basecat,
          "fixed_baseline_predicted_speed_m_s":base_speed})
    return rows


def summarize_edges(rows, cohort_key="fixed_baseline_category"):
    out = {}
    groups = sorted({(r["family"], r[cohort_key]) for r in rows if r["family"] in ("AIR","SLIDE")})
    for fam, cat in groups:
        rr = [r for r in rows if r["family"]==fam and r[cohort_key]==cat]
        if not rr: continue
        bysrc = {}
        for q in rr: bysrc.setdefault(q["source_id"], []).append(q)
        source_values=[]
        for source, qs in bysrc.items():
            source_values.append({"pred":float(np.mean([z["predicted_speed_m_s"] for z in qs])),
              "ref":float(np.mean([z["reference_speed_m_s"] for z in qs])),
              "err":float(np.mean([z["absolute_error_m_s"] for z in qs]))})
        desired = []
        for q in rr:
            # Direction from baseline category and paired change are joined later by report utility.
            desired.append(q["absolute_error_m_s"])
        out[f"{fam}_{cat}"] = {"edges":len(rr),"sources":len(bysrc),
          "edge_mean_pred_cm_s":100*float(np.mean([q["predicted_speed_m_s"] for q in rr])),
          "edge_mean_reference_cm_s":100*float(np.mean([q["reference_speed_m_s"] for q in rr])),
          "edge_mean_absolute_error_cm_s":100*float(np.mean(desired)),
          "source_mean_pred_cm_s":100*float(np.mean([q["pred"] for q in source_values])),
          "source_mean_reference_cm_s":100*float(np.mean([q["ref"] for q in source_values])),
          "source_mean_absolute_error_cm_s":100*float(np.mean([q["err"] for q in source_values]))}
    return out


def eval_panel(model, ae, post, batch, context, mean, std, source_ids, baseline_categories=None, forward_seed=None):
    saved = rng_state(batch[1].device); was_training = model.training
    try:
        # A saved panel includes its intended forward seed.  Restoring the
        # caller's RNG afterwards is not enough: without this reset, separate
        # checkpoint processes can evaluate different dropout/noise draws.
        if forward_seed is not None:
            torch.manual_seed(int(forward_seed))
            torch.cuda.manual_seed_all(int(forward_seed))
        model.train(); model.clip_model.eval()
        with torch.no_grad():
            decoded,x4,y4,state4,masks,values,recon,terms,c2,total,times,rb,ra = forward_objectives(model,ae,post,batch,context,mean,std,False)
            metrics = replay.motion_metrics(replay.build_world_motion(decoded,batch[2].repeat(model.diffmlps_batch_mul),mean,std),
                context[3].repeat(model.diffmlps_batch_mul,1,1),batch[2].repeat(model.diffmlps_batch_mul),context[2].repeat(model.diffmlps_batch_mul,1))
            rows = edge_rows(x4,y4,state4,context[5],source_ids,baseline_categories)
            return {"objective_values":{n:None if v is None else float(v) for n,v in zip(NAMES,values)},
             "reconstruction":float(recon),"physical":{k:float(v) for k,v in terms.items()},"c2":float(c2),"total":float(total),
             "motion_metrics":metrics,"times_sha256":tensor_sha(times),"edge_summary_fixed":summarize_edges(rows),
             "edge_summary_dynamic":summarize_edges(rows,"dynamic_category"),"edge_rows":rows,
             "objective_masks":masks,"prediction_x4":x4.detach().cpu()}
    finally:
        model.train(was_training); set_rng(saved,batch[1].device)


def build_panel(ds, split, ids, seed_batch, seed_contact, seed_forward, model, ae, post, device, mean, std):
    batch = training.batch_at(ds, ids, seed_batch, device)
    context = make_train_draw(model,ae,post,batch,mean,std,1 if seed_forward==736904 else 2,device) if False else None
    captions,motion,lengths,_=batch; b=motion.shape[0]; r=model.diffmlps_batch_mul
    with torch.no_grad():
        latent=ae.encode(motion); joints=recover_from_ric(motion*std+mean,22); text=model.encode_text(captions)
        torch.manual_seed(seed_contact);torch.cuda.manual_seed_all(seed_contact)
        side=torch.arange(2,device=device).repeat(b)
        geom,states=post.sample_posterior(joints[:,:,[7,8]].transpose(1,2).reshape(2*b,motion.shape[1],3),
            joints[:,:,[10,11]].transpose(1,2).reshape(2*b,motion.shape[1],3),lengths.repeat_interleave(2),side,text.repeat_interleave(2,0))
        geom=geom.reshape(b,12);states=states.reshape(b,2,motion.shape[1])
    torch.manual_seed(seed_forward);torch.cuda.manual_seed_all(seed_forward)
    times=torch.randint(model.DiffMLPs.train_diffusion.num_timesteps,(r,b),device=device)
    torch.manual_seed(seed_forward);torch.cuda.manual_seed_all(seed_forward)
    return batch,(latent,text,geom,states,times,lengths)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--arm",choices=("A","C","D"),required=True)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--panel-file",type=Path,default=Path("/disk2/janine/mardm_five_objective_continuation/panels.pt"))
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    if device.type!="cuda" or not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    torch.cuda.set_device(device); torch.set_num_threads(2); torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    (ck,ae,post,model,ema,opt,sched,mean,std,mean_np,std_np,params,selected,selected_indices,initial_digest)=load_components(device)
    model.train(); model.clip_model.eval()
    train=training.dataset("train",mean_np,std_np)
    order=train_order(len(train)); epoch=6; offset=5440
    panel_payload=torch.load(args.panel_file,map_location="cpu",weights_only=False)
    if panel_payload.get("checkpoint_sha256")!=CKPT_SHA: raise RuntimeError("validation panel checkpoint provenance mismatch")
    def panel(name):
        p=panel_payload["panels"][name]
        batch=(p["captions"],p["motion"].to(device),p["lengths"].to(device),p["batch_sha256"])
        context=(p["latent"].to(device),p["text"].to(device),p["geometry"].to(device),p["states"].to(device),p["times"].to(device),p["lengths"].to(device))
        return batch,context,np.asarray(p["source_indices"],dtype=np.int64)
    valbatch,valctx,val_ids=panel("fixed")
    unseenbatch,unseectx,unseen_ids=panel("unseen")
    manifest=panel_payload["manifest"]
    if valbatch[3]!=manifest["fixed_expected_batch_sha256"]: raise RuntimeError("frozen validation batch hash mismatch")
    write_json(args.out/"initialization.json",{"arm":args.arm,"checkpoint":str(CKPT),"checkpoint_sha256":sha(CKPT),
        "update":2000,"epoch":6,"offset":5440,"raw_model_sha256":initial_digest,"selected_parameter_names":list(SELECTED),
        "selected_parameter_count":sum(p.numel() for p in selected),"device":torch.cuda.get_device_name(device),
        "optimizer_groups":opt.state_dict()["param_groups"],"learning_rates":[g["lr"] for g in opt.param_groups],
        "scheduler":sched.state_dict(),"c_pidm":CPIDM,"data_order_seed":3412,
        "validation_ids":val_ids.tolist(),"validation_ids_sha256":tensor_sha(val_ids.tolist()),
        "validation_batch_sha256":valbatch[3],"validation_states_sha256":tensor_sha(valctx[3]),
        "validation_geometry_sha256":tensor_sha(valctx[2]),"validation_timesteps_sha256":tensor_sha(valctx[4]),
        "unseen_validation_ids":unseen_ids.tolist(),"unseen_panel_seed":20261231,"unseen_ids_sha256":tensor_sha(unseen_ids.tolist()),
        "unseen_batch_sha256":unseenbatch[3],"panel_file_sha256":sha(args.panel_file)})
    fixed_forward_seed=int(panel_payload["panels"]["fixed"]["forward_seed"])
    unseen_forward_seed=int(panel_payload["panels"]["unseen"]["forward_seed"])
    baseline=eval_panel(model,ae,post,valbatch,valctx,mean,std,val_ids,forward_seed=fixed_forward_seed)
    baseline_categories={(r["source_id"],r["replica"],r["foot_index"],r["state"],r["edge"]):
        {"category":r["dynamic_category"],"speed":r["predicted_speed_m_s"]} for r in baseline["edge_rows"]}
    save_eval(args.out,"validation_2000",baseline)
    unseenbaseline=eval_panel(model,ae,post,unseenbatch,unseectx,mean,std,unseen_ids,forward_seed=unseen_forward_seed)
    unseen_categories={(r["source_id"],r["replica"],r["foot_index"],r["state"],r["edge"]):
        {"category":r["dynamic_category"],"speed":r["predicted_speed_m_s"]} for r in unseenbaseline["edge_rows"]}
    save_eval(args.out,"validation_unseen_2000",unseenbaseline)
    t0=time.time(); fallback_count=0
    with (args.out/"training.jsonl").open("w",buffering=1) as log:
      for step in range(1,101):
        if offset+64>len(train): epoch+=1; order=np.random.default_rng(3407+epoch-1).permutation(len(train)); offset=0
        offset0=offset; ids=order[offset:offset+64]; offset+=64
        bseed=731904 if step==1 else 100000+step
        batch=training.batch_at(train,ids,bseed,device)
        context=make_train_draw(model,ae,post,batch,mean,std,step,device)
        pre_model_digest=replay.digest_params(model)
        before_selected=torch.cat([p.detach().reshape(-1).clone() for p in selected])
        # Hold the forward RNG point so diagnostics can reproduce the exact draw after update.
        forward_rng=rng_state(device)
        out=forward_objectives(model,ae,post,batch,context,mean,std,True)
        decoded,x4,y4,state4,masks,values,recon,terms,c2,total,times,rb,ra=out
        direction=None; direction_meta={"fallback":"ordinary_arm"}
        if args.arm in ("C","D") or step in MILESTONES:
            if args.arm in ("C","D"):
                direction,direction_meta=five_direction(values,selected,args.arm)
            elif step in MILESTONES:
                _,direction_meta=five_direction(values,selected,"D")
        opt.zero_grad(set_to_none=True)
        total.backward()
        preclip=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True))
        clip_factor=min(1.,1./preclip) if preclip>0 else 1.
        opt.step()
        after_adam=torch.cat([p.detach().reshape(-1) for p in selected])
        radius=float((after_adam-before_selected).double().norm())
        used_fallback=bool(args.arm in ("C","D") and (direction is None or radius<=0))
        if args.arm in ("C","D") and direction is not None and radius>0:
            apply_selected_target(selected,direction,radius,before_selected)
        elif args.arm in ("C","D"):
            fallback_count+=1
        if used_fallback: direction_meta["fallback_applied"]="ordinary_adamw"
        sched.step(); update_ema(model,ema,.999)
        selected_after=torch.cat([p.detach().reshape(-1) for p in selected])
        selected_actual=(selected_after-before_selected).double()
        actual_R=float(selected_actual.norm())
        if args.arm in ("C","D") and direction is not None and not used_fallback:
            relative_norm_error=abs(actual_R-radius)/max(radius,1e-30)
            if relative_norm_error>2e-6: raise RuntimeError(f"selected-layer replacement norm mismatch at update {step}: {relative_norm_error}")
        logrow={"arm":args.arm,"continuation_update":step,"global_update":2000+step,"epoch":epoch,
            "offset_before":offset0,"offset_after":offset,"source_indices":ids.tolist(),
            "source_indices_sha256":tensor_sha(ids.tolist()),"batch_sha256":batch[3],
            "batch_seed":bseed,"forward_rng_before":rb,"forward_rng_after":ra,
            "states_sha256":tensor_sha(context[3]),"geometry_sha256":tensor_sha(context[2]),
            "timesteps_sha256":tensor_sha(times),"native_objective":float(total.detach()),
            "reconstruction":float(recon.detach()),"physical":{k:float(v.detach()) for k,v in terms.items()},
            "c2":float(c2.detach()),"preclip_gradient_norm":preclip,"clip_factor":clip_factor,
            "selected_native_adamw_norm":radius,"selected_applied_norm":actual_R,
            "selected_norm_relative_error":abs(actual_R-radius)/max(radius,1e-30),
            "fallback":used_fallback,"fallback_reason":direction_meta.get("fallback"),
            "direction_diagnostics":direction_meta if step in MILESTONES else None,
            "seconds_elapsed":time.time()-t0}
        log.write(json.dumps(finite(logrow),allow_nan=False)+"\n")
        if step==1 and batch[3] != json.loads((ROOT/"research/five-objective-gradient-correction/results/train_r0/sources_0.json").read_text())["batch_sha256"]:
            raise RuntimeError("update-1 source batch does not match frozen replicate 0")
        if step in MILESTONES:
            # Exact same draw, fixed pre-update training objective masks.
            after_rng=rng_state(device)
            set_rng(forward_rng,device)
            model.train(); model.clip_model.eval()
            with torch.no_grad():
                aft=forward_objectives(model,ae,post,batch,context,mean,std,False)
                _,ax4,ay4,astate4,_,avals,arecon,aterms,ac2,atotal,atimes,_,_=aft
                finite_metrics=replay.motion_metrics(replay.build_world_motion(aft[0],batch[2].repeat(model.diffmlps_batch_mul),mean,std),
                    context[3].repeat(model.diffmlps_batch_mul,1,1),batch[2].repeat(model.diffmlps_batch_mul),context[2].repeat(model.diffmlps_batch_mul,1))
            set_rng(after_rng,device)
            before_values={n:None if v is None else float(v.detach()) for n,v in zip(NAMES,values)}
            after_values={n:None if v is None else float(v) for n,v in zip(NAMES,avals)}
            fixed_values=replay.five_objective_values(ax4,ay4,masks)
            fixed_after_values={n:None if v is None else float(v) for n,v in zip(NAMES,fixed_values)}
            train_diag={"arm":args.arm,"continuation_update":step,"global_update":2000+step,
                "source_indices":ids.tolist(),"batch_sha256":batch[3],"timesteps_sha256":tensor_sha(times),
                "objective_before":before_values,"objective_after_dynamic_postupdate_cohort":after_values,
                "objective_after_preupdate_masks":fixed_after_values,
                "objective_change":{n:(None if before_values[n] is None or fixed_after_values[n] is None else fixed_after_values[n]-before_values[n]) for n in NAMES},
                "native_total_before":float(total.detach()),"native_total_after":float(atotal),
                "native_total_change":float(atotal)-float(total.detach()),"reconstruction_after":float(arecon),
                "physical_after":{k:float(v) for k,v in aterms.items()},"c2_after":float(ac2),
                "motion_metrics_after":finite_metrics,"selected_native_R":radius,"selected_applied_norm":actual_R,
                "direction_diagnostics":direction_meta,"finite_forward_rng_restored":True}
            write_json(args.out/f"train_diagnostic_{step:03d}.json",finite(train_diag))
            if step==1: verify_update1(args.arm,train_diag)
            # Validation replay is isolated and restores all stochastic state.
            v=eval_panel(model,ae,post,valbatch,valctx,mean,std,val_ids,baseline_categories,fixed_forward_seed)
            save_eval(args.out,f"validation_{2000+step}",v)
            if step==100:
                u=eval_panel(model,ae,post,unseenbatch,unseectx,mean,std,unseen_ids,unseen_categories,unseen_forward_seed)
                save_eval(args.out,"validation_unseen_2100",u)
            torch.save({"mardm":compact_state(model),"ema_mardm":compact_state(ema),
                "opt_mardm":opt.state_dict(),"scheduler":sched.state_dict(),"total_it":2000+step,
                "epoch":epoch,"offset":offset,"rng_python":random.getstate(),"rng_numpy":np.random.get_state(),
                "rng_torch":torch.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state_all(),
                "arm":args.arm,"continuation_update":step,"initial_checkpoint_sha256":CKPT_SHA},
                args.out/f"step_{2000+step:04d}.pt")
            print(f"{args.arm} completed +{step}/100 ({time.time()-t0:.1f}s), radius={radius:.6g}, fallback={fallback_count}",flush=True)
    write_json(args.out/"complete.json",{"arm":args.arm,"updates":100,"global_update":2100,
        "initial_checkpoint_sha256":CKPT_SHA,"initial_model_digest":initial_digest,
        "final_model_digest":replay.digest_params(model),"fallback_count":fallback_count,
        "elapsed_seconds":time.time()-t0,"optimizer_initialization_source_sha256":CKPT_SHA})


def save_eval(out, name, result):
    rows=result.pop("edge_rows"); result.pop("objective_masks",None); result.pop("prediction_x4",None)
    write_json(Path(out)/(name+".json"),finite(result))
    path=Path(out)/(name+"_edges.csv")
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def verify_update1(arm, diag):
    base=ROOT/"research/five-objective-gradient-correction/results/train_r0/five_objective_summary_0.csv"
    desired={"A":"A_adamw","C":"C_arithmetic","D":"D_joint"}[arm]
    rows=list(csv.DictReader(base.open()))
    match=next(r for r in rows if r["arm"]==desired and r["condition"]=="mixed")
    old_before=json.loads(match["objective_before"]);old_after=json.loads(match["objective_after"])
    old_motion=json.loads(match["motion_metrics_after"])
    before_err=max(abs(diag["objective_before"][n]-old_before[n]) for n in NAMES)
    # The published frozen replay keeps the pre-update masks fixed for its
    # finite objective comparison; dynamic post-update cohorts are logged too.
    after_err=max(abs(diag["objective_after_preupdate_masks"][n]-old_after[n]) for n in NAMES)
    old_r=float(match["selected_displacement_norm"]);new_r=float(diag["selected_native_R"])
    motion_keys=("root_speed_m_s","stick_horizontal_speed_m_s","air_horizontal_speed_m_s",
                 "slide_horizontal_speed_m_s","whole_body_speed_m_s")
    motion_diff={k:abs(float(diag["motion_metrics_after"][k])-float(old_motion[k]))
                 for k in motion_keys if diag["motion_metrics_after"].get(k) is not None and old_motion.get(k) is not None}
    record={"arm":arm,"published_arm":desired,"max_objective_before_abs_diff":before_err,
        "max_objective_after_abs_diff":after_err,"selected_adamw_norm_published":old_r,
        "selected_adamw_norm_current":new_r,"selected_norm_abs_diff":abs(old_r-new_r),
        "selected_applied_norm":float(diag["selected_applied_norm"]),
        "selected_applied_norm_abs_diff":abs(float(diag["selected_applied_norm"])-old_r),
        "motion_metric_abs_differences":motion_diff,"tolerance":0.0002,
        "matched":max([before_err,after_err,abs(old_r-new_r),abs(float(diag["selected_applied_norm"])-old_r),*motion_diff.values()])<0.0002}
    check_dir=Path(__file__).resolve().parent/"results"/"continuation";check_dir.mkdir(parents=True,exist_ok=True)
    write_json(check_dir/f"update1_check_{arm}.json",record)
    if not record["matched"]: raise RuntimeError(f"update 1 differs from frozen replay: {record}")


if __name__ == "__main__": main()
