"""Direct noisy-token Jacobian probes with MAR and contact context held fixed."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"research/human-rewrite-gradient-conflict"));sys.path.insert(0,str(ROOT/"research/temporal-denoiser-c2"))
import run as training
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from temporal_adapter import make_adapter

BASE=Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")
ROOT_OUT=Path("/disk2/janine/mardm_temporal_denoiser_c2")
TIMES=(0,4,9,12,24,40,49)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--step",type=int,required=True);ap.add_argument("--arm",choices=("A","B","C"),required=True);ap.add_argument("--device",default="cuda:0");ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();device=torch.device(a.device);torch.cuda.set_device(device);torch.set_num_threads(2)
    path=BASE if a.step==2000 else ROOT_OUT/a.arm/f"step_{a.step:04d}.pt"
    ck=torch.load(str(path),map_location="cpu",weights_only=False,mmap=True)
    ae=AE_models["AE_Model"](input_width=67);ae.load_state_dict(torch.load(training.AE,map_location="cpu",weights_only=False)["ae"],strict=True);ae.to(device).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(training.POST,map_location="cpu",weights_only=True)["state_dict"],strict=True);post.to(device).eval().requires_grad_(False)
    model=MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width,cond_mode="text",temporal_stride=ae.temporal_stride,contact_model=post).to(device)
    model.DiffMLPs.net.temporal_adapter=make_adapter(a.arm,model.DiffMLPs.net.model_channels).to(device)
    key="mardm";missing,unexpected=model.load_state_dict(ck[key],strict=False)
    allowed=("clip_model.",)+( ("DiffMLPs.net.temporal_adapter.",) if a.step==2000 else () )
    if unexpected or any(not n.startswith(allowed) for n in missing):raise RuntimeError(f"checkpoint mismatch {missing}/{unexpected}")
    model.eval();mean_np=np.load(training.NORMALIZER/"Mean.npy").astype("float32");std_np=np.load(training.NORMALIZER/"Std.npy").astype("float32")
    ds=training.dataset("val",mean_np,std_np);ids=np.random.default_rng(8500).choice(len(ds),8,replace=False);batch=training.batch_at(ds,ids,9000,device)
    captured={}
    def grab(module,args,kwargs):
        if captured:return
        captured.update(x=args[0].detach(),t=args[1].detach(),c=kwargs["c"].detach(),
            physical=kwargs["physical_condition"].detach(),coords=kwargs["temporal_coords"].detach(),length=kwargs["temporal_length"])
    hook=model.DiffMLPs.net.register_forward_pre_hook(grab,with_kwargs=True)
    mean=torch.as_tensor(mean_np,device=device);std=torch.as_tensor(std_np,device=device)
    training.objective(model,ae,post,batch,mean,std,0.0003890523122530724,19000,include_air_height=True)
    hook.remove()
    if not captured:raise RuntimeError("did not capture a native DDPM denoiser call")
    coords=captured["coords"];x=captured["x"];c=captured["c"];physical=captured["physical"];length=captured["length"]
    pairs={(int(g),int(p)):i for i,(g,p) in enumerate(coords.cpu().tolist())}
    candidates=[]
    for (g,p),q in pairs.items():
        js={d:pairs.get((g,p+d)) for d in (-3,-2,-1,0,1,2,3)}
        score=sum(js[d] is not None for d in (-3,-2,-1,0,1,2,3))
        candidates.append((score,g,p,q,js))
    if not candidates:raise RuntimeError(f"no queried temporal neighborhood available among {len(pairs)} selected tokens")
    # The first fixed candidate is identical across arms because the capture draw is seeded.
    torch.manual_seed(37191); direction=torch.randn(x.shape[-1],device=device); direction=direction/direction.norm()
    rows=[]
    best_by_group={}
    for item in candidates:
        if item[1] not in best_by_group or item[0]>best_by_group[item[1]][0]:best_by_group[item[1]]=item
    probes=[best_by_group[group] for group in sorted(best_by_group)[:8]]
    for probe_index,(_,g,p,q,js) in enumerate(probes):
        for tval in TIMES:
            xt=x.detach().clone().requires_grad_(True);tv=torch.full_like(captured["t"],tval)
            out=model.DiffMLPs.net(xt,tv,c,physical,coords,length)
            scalar=(out[q]*direction[:out.shape[-1]]).sum()
            grad=torch.autograd.grad(scalar,xt)[0]
            norms={str(d):float(grad[j].norm()) if j is not None else None for d,j in js.items()}
            base=norms["0"] or 0.0
            for offset,value in norms.items():
                rows.append({"arm":a.arm,"step":a.step,"timestep":tval,"probe_index":probe_index,
                    "query_group":g,"query_position":p,"offset":int(offset),
                    "jacobian_directional_response":value,
                    "neighbor_to_self_ratio":value/base if value is not None and base>0 else None,
                    "probe_count":len(probes),"candidate_query_count":len(candidates),
                    "selected_token_count":len(pairs)})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f"queries={len(candidates)} selected={len(pairs)} output={a.out}")

if __name__=="__main__":main()
