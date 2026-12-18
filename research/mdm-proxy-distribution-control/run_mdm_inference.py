"""Run frozen MDM inference (Conditions B, C, D + trajectory) on matched 32-motion panel."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

MDM_ROOT = Path("/home/sogang/jaehoon/motion-diffusion-model")
sys.path.insert(0, str(MDM_ROOT))

from data_loaders.tensors import collate
from utils.fixseed import fixseed
from utils.model_util import create_model_and_diffusion, load_saved_model

DIAG_DIR = Path(__file__).resolve().parent
EXT_DIR = Path("/disk4/jaehoon/mdm_proxy_control_20261219")
CKPT_DIR = MDM_ROOT / "save/humanml_enc_512_50steps"
CKPT_PATH = CKPT_DIR / "model000750000.pt"
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]
SEED = 20261219


class _DummyDataset:
    num_actions = 1


class _DummyData:
    dataset = _DummyDataset()


def main():
    fixseed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    panel_meta = json.loads((DIAG_DIR / "panel_32.json").read_text())["motions"]
    panel_npz = np.load(EXT_DIR / "matched_panel_32.npz", allow_pickle=False)
    motion_263 = panel_npz["motion_263"]  # [32, 196, 263] physical
    lengths = panel_npz["lengths"]        # [32]
    captions = [r["caption"] for r in panel_meta]

    mdm_mean = np.load(MDM_ROOT / "dataset/HumanML3D/Mean.npy").astype(np.float32)
    mdm_std = np.load(MDM_ROOT / "dataset/HumanML3D/Std.npy").astype(np.float32)
    x0_norm = (motion_263 - mdm_mean[None, None, :]) / mdm_std[None, None, :]
    # MDM expects [B, 263, 1, 196]
    x0_t = torch.tensor(x0_norm.transpose(0, 2, 1)[:, :, None, :], device=device, dtype=torch.float32)

    args = SimpleNamespace(**json.loads((CKPT_DIR / "args.json").read_text()))
    args.data_dir = str(MDM_ROOT / "dataset/HumanML3D")
    model, diffusion = create_model_and_diffusion(args, _DummyData())
    sd = torch.load(str(CKPT_PATH), map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
    bad_missing = [
        k for k in missing
        if not (k.startswith("clip_model.") or "sequence_pos_encoder" in k or k.startswith("refiner."))
    ]
    assert len(bad_missing) == 0, f"Missing MDM keys: {bad_missing}"
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    collate_args = [
        {"inp": torch.zeros(int(n)), "tokens": None, "lengths": int(n), "text": txt}
        for n, txt in zip(lengths, captions)
    ]
    _, model_kwargs = collate(collate_args)
    model_kwargs["y"] = {
        k: (v.to(device) if torch.is_tensor(v) else v) for k, v in model_kwargs["y"].items()
    }
    with torch.no_grad():
        model_kwargs["y"]["text_embed"] = model.encode_text(model_kwargs["y"]["text"])

    def to_phys67(x_tensor):
        # x_tensor: [B, 263, 1, 196] -> [B, 196, 67] physical
        arr = x_tensor[:, :67, 0, :].permute(0, 2, 1).cpu().numpy()
        return arr * mdm_std[None, None, :67] + mdm_mean[None, None, :67]

    b = len(lengths)
    direct_x0 = np.zeros((len(TIMESTEPS), b, 196, 67), dtype=np.float32)
    twocall_x0 = np.zeros((len(TIMESTEPS), b, 196, 67), dtype=np.float32)
    traj_x0 = np.zeros((len(TIMESTEPS), b, 196, 67), dtype=np.float32)

    # Shared forward noise for B and C
    gen = torch.Generator(device=device).manual_seed(SEED + 41017)
    noise = torch.randn(x0_t.shape, generator=gen, device=device)

    alphas_cumprod = torch.tensor(diffusion.alphas_cumprod, device=device, dtype=torch.float32)

    with torch.no_grad():
        for ti, t in enumerate(TIMESTEPS):
            t_vec = torch.full((b,), t, device=device, dtype=torch.long)
            x_t = diffusion.q_sample(x0_t, t_vec, noise=noise)

            # Condition B: Direct clean-motion estimate from forward-noised x_t
            pred_b = model(x_t, t_vec, **model_kwargs)
            direct_x0[ti] = to_phys67(pred_b)

            # Condition C: Two-call deterministic DDIM estimate (x_t -> x_1 -> x_0, eta=0)
            if t == 0:
                pred_c = pred_b
            else:
                ab_t = alphas_cumprod[t]
                eps_1 = (x_t - torch.sqrt(ab_t) * pred_b) / torch.sqrt(1.0 - ab_t)
                t_mid = 1 if t > 1 else 0
                ab_mid = alphas_cumprod[t_mid]
                x_mid = torch.sqrt(ab_mid) * pred_b + torch.sqrt(1.0 - ab_mid) * eps_1
                t_mid_vec = torch.full((b,), t_mid, device=device, dtype=torch.long)
                pred_c = model(x_mid, t_mid_vec, **model_kwargs)
            twocall_x0[ti] = to_phys67(pred_c)
            print(f"Completed B & C for t={t}", flush=True)

        # Condition D: Complete native MDM generation (p_sample_loop_progressive, CFG=1)
        fixseed(SEED)
        t_to_idx = {t: i for i, t in enumerate(TIMESTEPS)}
        step_t = diffusion.num_timesteps - 1
        final_sample = None
        for out in diffusion.p_sample_loop_progressive(
            model,
            x0_t.shape,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=False,
        ):
            if step_t in t_to_idx:
                traj_x0[t_to_idx[step_t]] = to_phys67(out["pred_xstart"])
            final_sample = out["sample"]
            step_t -= 1
        full_gen = to_phys67(final_sample)
        print("Completed D (native MDM generation + trajectory)", flush=True)

    np.savez_compressed(
        EXT_DIR / "mdm_outputs_32.npz",
        timesteps=np.array(TIMESTEPS, dtype=np.int32),
        direct_x0=direct_x0,
        twocall_ddim_x0=twocall_x0,
        traj_x0=traj_x0,
        full_gen=full_gen,
    )
    print(f"Saved {EXT_DIR / 'mdm_outputs_32.npz'}")


if __name__ == "__main__":
    main()
