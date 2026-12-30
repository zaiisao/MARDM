"""Disposable check of historical AdamW mapping and fresh adapter moments."""
import copy, hashlib, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/temporal-denoiser-c2"))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from temporal_adapter import make_adapter

CKPT = Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")
EXPECTED = "0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1"

def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:3"); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); device = torch.device(a.device)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.cuda.set_device(device); torch.set_num_threads(2)
    digest = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError("checkpoint changed")
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False, mmap=True)
    ae = AE_models["AE_Model"](input_width=67)
    post = ContactModel()
    model = MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width, cond_mode="text",
        temporal_stride=ae.temporal_stride, contact_model=post).to(device)
    model.load_state_dict(ck["mardm"], strict=False)
    adapter = make_adapter("A", model.DiffMLPs.net.model_channels).to(device)
    model.DiffMLPs.net.temporal_adapter = adapter
    adapter_ids = {id(p) for p in adapter.parameters()}
    params = [p for p in model.parameters() if id(p) not in adapter_ids] + list(adapter.parameters())
    opt = torch.optim.AdamW(params, lr=2e-5, betas=(.9,.99), weight_decay=0.)
    state = copy.deepcopy(ck["opt_mardm"])
    ids = state["param_groups"][0]["params"]
    if len(params) < len(ids): raise RuntimeError("parameter count shrank")
    cursor = len(ids); next_id = max(ids) + 1
    for g in state["param_groups"]:
        n = len(params) - len(g["params"]); g["params"].extend(range(next_id,next_id+n)); next_id += n
    opt.load_state_dict(state)
    mapped = True
    for old_id, p in zip(ids, params[:cursor]):
        expected = ck["opt_mardm"]["state"].get(old_id)
        got = opt.state.get(p)
        if expected is None:
            mapped &= got is None
        else:
            mapped &= got is not None and all(torch.equal(got[k].cpu(), v.cpu()) if torch.is_tensor(v) else got[k] == v for k,v in expected.items())
    fresh = all(p not in opt.state for p in adapter.parameters())
    if not mapped or not fresh: raise RuntimeError(f"optimizer mapping failed: mapped={mapped}, fresh={fresh}")
    # Only two parameters receive gradients: None-grad parameters must be skipped.
    old_param = next(p for p in params[:cursor] if p.requires_grad)
    skip_param = next(p for p in params[:cursor] if p is not old_param and p in opt.state)
    old_before = old_param.detach().clone(); adapter_before = adapter.up.bias.detach().clone()
    skip_before = skip_param.detach().clone()
    old_param.grad = torch.ones_like(old_param)
    adapter.up.bias.grad = torch.ones_like(adapter.up.bias)
    preclip = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    if not torch.isfinite(preclip): raise RuntimeError("nonfinite clip norm")
    opt.step()
    finite = all(torch.isfinite(p).all() for p in (old_param, adapter.up.bias))
    changed = bool(not torch.equal(old_param, old_before) and not torch.equal(adapter.up.bias, adapter_before))
    skipped = torch.equal(skip_param, skip_before)
    result = {"checkpoint_sha256": digest, "device": torch.cuda.get_device_name(device),
        "saved_parameter_count": cursor, "optimizer_parameter_count": len(params),
        "saved_moment_state_count": len(ck["opt_mardm"]["state"]), "old_state_exactly_mapped": mapped,
        "adapter_moments_fresh": fresh, "one_clip_then_shadow_step_finite": bool(finite),
        "old_and_new_parameters_changed": changed, "preclip_norm": float(preclip),
        "none_gradient_semantics": skipped}
    if not finite or not changed or not skipped: raise RuntimeError(str(result))
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2))

if __name__ == "__main__": main()
