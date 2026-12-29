"""Matched no-gradient alignment pass, split by foot and caption family."""
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"research/human-rewrite-gradient-conflict"))
import run as training
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import foot_measurements,horizontal_support_velocities,support_indices
from utils.motion_process import recover_from_ric
from run_replay import CKPT,EXPECTED,SEED_BASE,motion_family

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--replicate",type=int,required=True);ap.add_argument("--device",default="cuda:0");ap.add_argument("--root",type=Path,default=Path("/disk2/janine/mardm_frozen_velocity_counterbalance/replay"));ap.add_argument("--conditions",default="0,1,12,24,40,49,mixed");a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    src=json.loads((a.root/f"sources_{a.replicate}.json").read_text());split=src["split"]
    mean_np=np.load(training.NORMALIZER/"Mean.npy").astype("float32");std_np=np.load(training.NORMALIZER/"Std.npy").astype("float32");mean=torch.tensor(mean_np,device=dev);std=torch.tensor(std_np,device=dev)
    ds=training.dataset(split,mean_np,std_np);batch=training.batch_at(ds,np.asarray(src["source_indices"],dtype=np.int64),SEED_BASE+a.replicate,dev);captions,motion,lengths,batch_hash=batch
    if batch_hash!=src["batch_sha256"] or list(captions)!=src["captions"]: raise RuntimeError("deterministic source batch reconstruction mismatch")
    crop_rows=[]
    for bi,di in enumerate(src["source_indices"]):
        name=ds.name_list[ds.pointer+int(di)];raw=ds.data_dict[name]["motion"]
        norm=ds.transform(raw[:,:mean_np.shape[0]]); target=motion[bi,:int(lengths[bi])].detach().cpu().numpy()
        first=np.flatnonzero(np.max(np.abs(norm[:len(norm)-len(target)+1]-target[0]),axis=1)<1e-5)
        best=None
        for start in first:
            if start+len(target)>len(norm): continue
            err=float(np.max(np.abs(norm[start:start+len(target)]-target)))
            if best is None or err<best[1]:best=(int(start),err)
        crop_rows.append({"replicate":a.replicate,"split":split,"source_index":int(di),"dataset_name":name,"caption":captions[bi],"length":int(lengths[bi]),"crop_start_frame":best[0] if best else None,"crop_end_frame_exclusive":(best[0]+int(lengths[bi])) if best else None,"crop_match_max_abs_error":best[1] if best else None})
    crop_out=a.root/f"batch_crop_provenance_{a.replicate}.csv"
    with crop_out.open("w",newline="") as cf:
        cw=csv.DictWriter(cf,fieldnames=list(crop_rows[0]));cw.writeheader();cw.writerows(crop_rows)
    ae=AE_models["AE_Model"](input_width=67);ae.load_state_dict(torch.load(training.AE,map_location="cpu",weights_only=False)["ae"],strict=True);ae.to(dev).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(training.POST,map_location="cpu",weights_only=True)["state_dict"],strict=True);post.to(dev).eval().requires_grad_(False)
    model=MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width,cond_mode="text",temporal_stride=ae.temporal_stride,contact_model=post).to(dev)
    ck=torch.load(str(CKPT),map_location="cpu",weights_only=False,mmap=True)
    digest=hashlib.sha256()
    with CKPT.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""): digest.update(chunk)
    if digest.hexdigest()!=EXPECTED: raise RuntimeError("checkpoint SHA-256 mismatch")
    missing,unexpected=model.load_state_dict(ck["mardm"],strict=False);del ck
    if unexpected or any(not n.startswith("clip_model.") for n in missing): raise RuntimeError("raw model mismatch")
    model.train();model.clip_model.eval()
    with torch.no_grad():
        latent=ae.encode(motion);text=model.encode_text(captions);world_ref=recover_from_ric(motion*std+mean,22)
        b,f=motion.shape[:2];side=torch.arange(2,device=dev).repeat(b)
        joints=world_ref
        torch.manual_seed(SEED_BASE+1000+a.replicate);torch.cuda.manual_seed_all(SEED_BASE+1000+a.replicate)
        geom,states=post.sample_posterior(joints[:,:,[7,8]].transpose(1,2).reshape(2*b,f,3),joints[:,:,[10,11]].transpose(1,2).reshape(2*b,f,3),lengths.repeat_interleave(2),side,text.repeat_interleave(2,0))
        geom=geom.reshape(b,12);states=states.reshape(b,2,f);ae_rec=ae.decode(latent).float()
    def points(world):
        valid=torch.arange(f,device=dev)[None]<lengths[:,None];valid=valid[:,None].expand(-1,2,-1)
        ankle=world[:,:,[7,8]].transpose(1,2);toe=world[:,:,[10,11]].transpose(1,2)
        ankle=torch.where(valid[...,None],ankle,torch.zeros_like(ankle));unit=torch.zeros_like(ankle);unit[...,0]=1;toe=torch.where(valid[...,None],toe,ankle+unit)
        return foot_measurements(ankle.reshape(b*2,f,3),toe.reshape(b*2,f,3),geom.reshape(b*2,6))[0].reshape(b,2,f,3,3)
    ref_worlds={"recorded":world_ref,"AE_reconstruction":recover_from_ric(ae_rec*std+mean,22)}
    families=[motion_family(c) for c in captions];r=model.diffmlps_batch_mul;diff=model.DiffMLPs.train_diffusion
    rows=[];token_stride=ae.temporal_stride
    condition_values=[-1 if q.strip().lower()=="mixed" else int(q) for q in a.conditions.split(",")]
    for t in condition_values:
        seed=SEED_BASE+5000+a.replicate
        if t<0:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);times=torch.randint(diff.num_timesteps,(r,b),device=dev);label="mixed"
        else: times=torch.full((r,b),t,device=dev,dtype=torch.long);label=f"t{t:02d}"
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            _,pred=model.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
            dec=ae.decode(pred.reshape(r*b,pred.shape[2],pred.shape[3]).transpose(1,2)).float()
            world=recover_from_ric(dec*std+mean,22).reshape(r,b,f,22,3)
            pp=points(world[0]);vpred=horizontal_support_velocities(pp).gather(3,support_indices(states[...,1:])[...,None,None].expand(-1,-1,-1,1,2)).squeeze(3)
            masked=(pred[0].detach()-latent.permute(0,2,1)).abs().amax(-1)>0
            tok=torch.arange(f-1,device=dev)//token_stride;dst=(torch.arange(f-1,device=dev)+1)//token_stride
            edgepred=masked[:,tok]|masked[:,dst]
        for ref_name,refworld in ref_worlds.items():
            pref=points(refworld);sid=support_indices(states[...,1:]);vref=horizontal_support_velocities(pref).gather(3,sid[...,None,None].expand(-1,-1,-1,1,2)).squeeze(3)
            for foot in (0,1):
                for bi in range(b):
                    family=families[bi]
                    for state in (0,1,2,3,4,5,6):
                        active=((states[bi,foot,:-1]==state)&(states[bi,foot,1:]==state)&(torch.arange(f-1,device=dev)<lengths[bi]-1))
                        if not active.any(): continue
                        xp=vpred[bi,foot][active];yp=vref[bi,foot][active];sp=xp.norm(dim=-1);sy=yp.norm(dim=-1);nd=(sp>1e-4)&(sy>1e-4)
                        pr=edgepred[bi][active]
                        cos=((xp[nd]*yp[nd]).sum(-1)/(sp[nd]*sy[nd])).mean() if nd.any() else None
                        lag,nlag=__import__("run_replay").best_lag_summary(vpred[bi:bi+1,foot:foot+1],vref[bi:bi+1,foot:foot+1],states[bi:bi+1,foot:foot+1],lengths[bi:bi+1],state)
                        rows.append({"condition":label,"reference":ref_name,"replicate":a.replicate,"split":split,"source_id":int(src["source_indices"][bi]),"caption":captions[bi],"motion_family":family,"state":state,"foot":foot,"source_count":1,"edge_count":int(active.sum()),"reference_speed_m_s":float(sy.mean()),"predicted_speed_m_s":float(sp.mean()),"vector_error_m_s":float((xp-yp).norm(dim=-1).mean()),"magnitude_error_m_s":float((sp-sy).abs().mean()),"direction_cosine":float(cos) if cos is not None else None,"nearzero_reference_fraction":float((sy<.01).float().mean()),"nearzero_prediction_fraction":float((sp<.01).float().mean()),"edge_any_predicted_token_fraction":float(pr.float().mean()),"edge_fully_visible_context_fraction":float((~pr).float().mean()),"median_best_speed_lag_frames":lag,"timing_episodes":nlag})
        print(json.dumps({"replicate":a.replicate,"condition":label,"rows":len(rows),"device":torch.cuda.get_device_name(dev)}),flush=True)
    out=a.root/f"alignment_by_foot_family_{a.replicate}.csv"
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f"saved {out}")

if __name__=="__main__":main()
