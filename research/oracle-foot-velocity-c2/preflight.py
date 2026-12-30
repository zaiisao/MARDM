"""Short parity, velocity alignment, and optimizer-state preflight."""
import hashlib
import json
import sys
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

CKPT = Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")
SHA = "0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1"
C = 0.0003890523122530724


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing CPU preflight")
    device = torch.device("cuda:0"); torch.cuda.set_device(device); torch.set_num_threads(2)
    if training.sha256_file(CKPT) != SHA:
        raise RuntimeError("starting checkpoint hash mismatch")
    saved = torch.load(str(CKPT), map_location="cpu", weights_only=False, mmap=True)
    if (saved["total_it"], saved["epoch"], saved["offset"]) != (2000, 6, 5440):
        raise RuntimeError("starting checkpoint position mismatch")
    mean_np=np.load(training.NORMALIZER/"Mean.npy").astype("float32")
    std_np=np.load(training.NORMALIZER/"Std.npy").astype("float32")
    mean=torch.as_tensor(mean_np,device=device); std=torch.as_tensor(std_np,device=device)
    train=training.dataset("train",mean_np,std_np)
    ix=np.random.default_rng(3412).permutation(len(train))[5440:5504]
    batch=training.batch_at(train,ix,100001,device)
    ae=AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(training.AE,map_location="cpu",weights_only=False)["ae"],strict=True)
    ae.to(device).eval().requires_grad_(False)
    post=ContactModel(); post.load_state_dict(torch.load(training.POST,map_location="cpu",weights_only=True)["state_dict"],strict=True)
    post.to(device).eval().requires_grad_(False)

    def model(velocity):
        m=MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width,cond_mode="text",
            temporal_stride=ae.temporal_stride,contact_model=post,velocity_conditioning=velocity).to(device)
        missing,unexpected=m.load_state_dict(saved["mardm"],strict=False)
        expected={"clip_model."}
        allowed=lambda k:(k.startswith("clip_model.") or
                          (velocity and k=="DiffMLPs.net.velocity_embed.weight"))
        if unexpected or not all(allowed(k) for k in missing):
            raise RuntimeError(f"checkpoint restore mismatch: {missing}/{unexpected}")
        if velocity and torch.count_nonzero(m.DiffMLPs.net.velocity_embed.weight):
            raise RuntimeError("oracle projection is not zero initialized")
        m.train();m.clip_model.eval()
        return m

    # Existing architecture is evaluated first, then released before the matched oracle model.
    baseline=model(False)
    r0,t0,times0,tr0,pred0=training.objective(baseline,ae,post,batch,mean,std,C,202001,
        include_air_height=True,diagnose_air_height=True,include_c2=True,return_prediction=True)
    baseline_values={"reconstruction":float(r0.detach()),
        "components":{k:float(v.detach()) for k,v in t0.items()},
        "prediction_sha256":hashlib.sha256(pred0.detach().cpu().contiguous().numpy().tobytes()).hexdigest()}
    baseline_times=times0.detach().clone()
    del baseline,r0,t0,times0,tr0,pred0
    torch.cuda.empty_cache()

    m=model(True); projection=m.DiffMLPs.net.velocity_embed.weight
    shared_optimizer=[p for p in m.parameters() if p is not projection]
    shared_trainable=[p for p in shared_optimizer if p.requires_grad]
    optimizer=torch.optim.AdamW(shared_optimizer,lr=2e-5,betas=(.9,.99),weight_decay=0.)
    optimizer.load_state_dict(saved["opt_mardm"])
    saved_states=len(optimizer.state); shared_params=sum(len(g["params"]) for g in optimizer.param_groups)
    optimizer.add_param_group(dict(params=[projection],lr=2e-4,betas=(.9,.99),weight_decay=0.,oracle_velocity=True))
    if shared_params!=sum(len(g["params"]) for g in saved["opt_mardm"]["param_groups"]):
        raise RuntimeError("saved optimizer parameter count did not map exactly")
    if projection in optimizer.state:
        raise RuntimeError("new velocity projection must start with fresh AdamW state")

    arms={}; common=[]; grad_stats={}
    for arm in "ABC":
        recon,terms,times,trace,pred=training.objective(m,ae,post,batch,mean,std,C,202001,
            include_air_height=True,diagnose_air_height=True,include_c2=True,
            return_prediction=True,oracle_arm=arm)
        values={"reconstruction":float(recon.detach()),
            "components":{k:float(v.detach()) for k,v in terms.items()},
            "prediction_sha256":hashlib.sha256(pred.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
            "states_sha256":trace["states_sha256"],"geometry_sha256":trace["geometry_sha256"],
            "velocity_condition_sha256":trace["velocity_condition_sha256"]}
        common.append((torch.equal(times,baseline_times),
                       values["states_sha256"],values["geometry_sha256"]))
        loss=recon+sum(terms.values())
        grad=torch.autograd.grad(loss,projection,retain_graph=True,allow_unused=True)[0]
        if grad is None: raise RuntimeError("velocity projection gradient is None")
        grad_stats[arm]={"finite":bool(torch.isfinite(grad).all()),"norm":float(grad.norm()),
                         "max_abs":float(grad.abs().max())}
        if arm=="B":
            phys=sum(v for k,v in terms.items() if k!="C2")
            pg=torch.autograd.grad(phys,shared_trainable,allow_unused=True)
            grad_stats[arm]["physical_generator_gradient_norm"]=float(torch.stack([
                g.detach().square().sum() for g in pg if g is not None]).sum().sqrt())
        arms[arm]=values
        del recon,terms,times,trace,pred,loss,grad

    # Invert the token packing and compare every valid edge to the existing C2 reference extraction.
    _,motion,lens,_=batch
    with torch.no_grad():
        lat=ae.encode(motion); captions=batch[0]; text=m.encode_text(captions)
        joints=training.recover_from_ric(motion*std+mean,22); b,frames=motion.shape[:2]
        sides=torch.arange(2,device=device).repeat(b)
        training.seed(202001)
        geom,states=post.sample_posterior(joints[:,:,[7,8]].transpose(1,2).reshape(2*b,frames,3),
            joints[:,:,[10,11]].transpose(1,2).reshape(2*b,frames,3),lens.repeat_interleave(2),
            sides,text.repeat_interleave(2,0))
        geom=geom.reshape(b,12);states=states.reshape(b,2,frames)
        condition=training.oracle_foot_velocity(motion,lens,geom,states,lat.shape[-1],
            ae.temporal_stride,"B",202001,mean,std)
        packed=condition.reshape(b,lat.shape[-1],ae.temporal_stride,4).reshape(b,-1,4)
        world=replay.build_world_motion(motion,lens,mean,std)
        expected=replay.selected_velocity(replay.support_points_from_world(world,lens,geom),states)
        recovered=packed[:,1:frames].reshape(b,frames-1,2,2).permute(0,2,1,3)
        valid=torch.arange(1,frames,device=device)[None] < lens[:,None]
        alignment_error=float(((recovered-expected)*valid[:,None,:,None]).abs().max())
        padding_zero=bool((packed[torch.arange(frames,device=device)[None]>=lens[:,None]]==0).all())
        first_zero=bool((packed[:,0]==0).all())
    if alignment_error>1e-7 or not padding_zero or not first_zero:
        raise RuntimeError(f"velocity edge/token alignment failed: {alignment_error}")
    if any(not a[0] or a[1:]!=common[0][1:] for a in common):
        raise RuntimeError("posterior or geometry draw changed between oracle arms")
    for arm in "ABC":
        if arms[arm]["prediction_sha256"]!=baseline_values["prediction_sha256"]:
            raise RuntimeError("zero-initialized oracle model changed initial prediction")
        if arms[arm]["components"]!=arms["A"]["components"] or arms[arm]["reconstruction"]!=arms["A"]["reconstruction"]:
            raise RuntimeError("initial objective values differ across oracle arms")
    if grad_stats["A"]["norm"]!=0 or not grad_stats["B"]["finite"] or grad_stats["B"]["norm"]==0 or \
       not grad_stats["C"]["finite"] or grad_stats["C"]["norm"]==0 or \
       grad_stats["B"]["physical_generator_gradient_norm"]==0:
        raise RuntimeError(f"oracle or physics gradient preflight failed: {grad_stats}")
    output={"checkpoint":{"path":str(CKPT),"sha256":SHA,"total_it":2000,"epoch":6,"offset":5440},
        "device":torch.cuda.get_device_name(device),"batch_sha256":batch[3],"batch_size":len(ix),
        "temporal_stride":ae.temporal_stride,"velocity_dim":ae.temporal_stride*4,"velocity_scale_m_s":1.0,
        "edge_to_frame":"C2 edge (t-1,t) is stored at destination frame t; frame 0 and padding are zero; destination-state support point is used on transitions.",
        "support_alignment_max_abs_error_m_s":alignment_error,"padding_zero":padding_zero,"first_frame_zero":first_zero,
        "base_prediction_sha256":baseline_values["prediction_sha256"],"arms":arms,
        "gradient_checks":grad_stats,"optimizer_shared_parameter_count":shared_params,
        "restored_optimizer_state_tensors":saved_states,"new_projection_state":"fresh/empty",
        "passed":True}
    out=ROOT/"research/oracle-foot-velocity-c2/results";out.mkdir(parents=True,exist_ok=True)
    (out/"preflight.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"passed":True,"device":output["device"],"alignment_error":alignment_error,
        "gradient_checks":grad_stats},indent=2))


if __name__=="__main__":main()
