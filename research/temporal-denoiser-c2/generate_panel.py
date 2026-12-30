"""Run the established prescribed-contact panel with a continuation checkpoint."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"research/human-rewrite-gradient-conflict"))
sys.path.insert(0,str(ROOT/"research/prescribed-contact-execution"))
sys.path.insert(0,str(ROOT/"research/temporal-denoiser-c2"))
import run as training
import run_prescribed_contact as panel
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from temporal_adapter import make_adapter

BASE=Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")
OUT=Path("/disk2/janine/mardm_temporal_denoiser_c2/generation")

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""): h.update(chunk)
    return h.hexdigest()

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--step",type=int,choices=(2000,2010,2025,2050,2100),required=True)
    ap.add_argument("--arm",choices=("BASE","A","B","C"),required=True)
    ap.add_argument("--weights",choices=("raw","ema"),default="raw")
    ap.add_argument("--device",default="cuda:1")
    ap.add_argument("--plan",choices=tuple(panel.PLANS)); ap.add_argument("--seed",type=int,choices=panel.SEEDS)
    ap.add_argument("--disable-temporal",action="store_true",help="disable only cross-token mixing in a trained B/C adapter")
    a=ap.parse_args();device=torch.device(a.device)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA generation required")
    torch.cuda.set_device(device);torch.set_num_threads(2)
    if a.arm=="BASE": path=BASE
    else: path=Path(f"/disk2/janine/mardm_temporal_denoiser_c2/{a.arm}/step_{a.step:04d}.pt")
    if not path.exists(): raise FileNotFoundError(path)
    ck=torch.load(str(path),map_location="cpu",weights_only=False,mmap=True)
    if int(ck["total_it"])!=a.step: raise RuntimeError(f"checkpoint update mismatch: {path}")
    ae=AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(training.AE,map_location="cpu",weights_only=False)["ae"],strict=True)
    ae.to(device).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(training.POST,map_location="cpu",weights_only=True)["state_dict"],strict=True)
    post.to(device).eval().requires_grad_(False)
    model=MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width,cond_mode="text",
        temporal_stride=ae.temporal_stride,contact_model=post).to(device)
    if a.arm!="BASE":
        model.DiffMLPs.net.temporal_adapter=make_adapter(a.arm,model.DiffMLPs.net.model_channels).to(device)
        if a.disable_temporal:
            if a.arm=="A":raise ValueError("A has no temporal mechanism to disable")
            model.DiffMLPs.net.temporal_adapter.disable_temporal=True
    key="mardm" if a.weights=="raw" else "ema_mardm"
    missing,unexpected=model.load_state_dict(ck[key],strict=False)
    if unexpected or any(not n.startswith("clip_model.") for n in missing):
        raise RuntimeError(f"checkpoint/model mismatch: missing={missing}, unexpected={unexpected}")
    model.eval().requires_grad_(False)
    mean=np.load(training.NORMALIZER/"Mean.npy");std=np.load(training.NORMALIZER/"Std.npy")
    names=[a.plan] if a.plan else list(panel.PLANS);seeds=[a.seed] if a.seed else list(panel.SEEDS)
    digest=sha256(path)
    for name in names:
        for seed in seeds:
            dest=(OUT/"temporal_disabled" if a.disable_temporal else OUT)/f"step_{a.step:04d}"/f"arm_{a.arm}"/a.weights/name/f"seed_{seed}.npz"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                with np.load(dest,allow_pickle=False) as prior:
                    if str(prior["checkpoint_sha256"].item())==digest and int(prior["step"].item())==a.step: continue
                raise RuntimeError(f"existing output has different provenance: {dest}")
            result=panel.generate_one(model,ae,post,name,seed,device,(mean,std))
            result.update({"checkpoint_sha256":np.asarray(digest),"checkpoint_path":np.asarray(str(path)),
                "arm":np.asarray(a.arm),"weights":np.asarray(a.weights),"step":np.asarray(a.step),
                "temporal_mixing":np.asarray("disabled" if a.disable_temporal else "enabled"),
                "caption":np.asarray(panel.PLANS[name][0]),"seed":np.asarray(seed)})
            tmp=dest.with_suffix(".tmp.npz");np.savez_compressed(tmp,**result);tmp.replace(dest)
            print(json.dumps({"arm":a.arm,"weights":a.weights,"step":a.step,"plan":name,
                "seed":seed,"path":str(dest),"checkpoint_sha256":digest,"device":torch.cuda.get_device_name(device)}),flush=True)

if __name__=="__main__": main()
