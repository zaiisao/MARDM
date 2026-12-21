"""Inference-only reproduction of archived D, using its saved plans and seeds."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from physmard_direct_profile import load_profile, sha256, verify_dependencies
from archived_metrics import metrics, plans, direction, slide_direction
from utils.motion_process import recover_from_ric

CACHE = Path("/disk3/jaehoon/full_dataset_contact_20261221")
DATA = Path("/disk4/jaehoon/HumanML3D")
ARCHIVE = Path("/disk1/jaehoon/direct_only_contact_training_20261222/generation")
HERE = Path(__file__).parent
# Fixed before execution. World-coordinate tolerance in meters.
MAX_ABS_M = 1e-4
RMS_M = 1e-5


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    d = torch.device(args.device)
    torch.set_num_threads(2)
    verify_dependencies([DATA/"Mean.npy", DATA/"Std.npy", CACHE/"caption_embs.pt"])
    model, ae, teacher, deployment = load_profile(device=d)
    model.encode_text = lambda x: x
    embeddings = torch.load(CACHE / "caption_embs.pt", map_location="cpu", weights_only=False)["text_embs_fp16"]
    mu = torch.tensor(np.load(DATA / "Mean.npy")[:67], dtype=torch.float32, device=d)
    sd = torch.tensor(np.load(DATA / "Std.npy")[:67], dtype=torch.float32, device=d)
    panel = json.loads((HERE / "panel_manifest.json").read_text())["rows"]
    scales = {k: float(v) for k, v in teacher.scales().items()}
    from utils.evaluators import MotionCLIP
    sempath = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar")
    if sha256(sempath) != "c3568681166d7d50510700167fb6fa926081a3789047a3bca34ce4fdb2136a87":
        raise RuntimeError("semantic evaluator hash mismatch")
    semantic = MotionCLIP(67).to(d).eval().requires_grad_(False)
    semantic.load_state_dict(torch.load(sempath,map_location="cpu",weights_only=False)["contrast_model"])
    cases = []
    inputs = []
    for start in range(0, len(panel), 4):
        file = ARCHIVE / f"step_02000_{start:03d}.npz"
        archive = np.load(file)
        inputs.append(dict(path=str(file), sha256=sha256(file)))
        rows = panel[start:start+4]
        lens = torch.as_tensor(archive["lengths"], device=d).long()
        lengths = lens // 4
        states = torch.as_tensor(archive["states"], device=d).long()
        geom = teacher.smpl_mean.reshape(1, 12).expand(len(rows), -1)
        text = embeddings[[r["entry"][1] for r in rows]].to(d, dtype=torch.float32)
        nt = int(lengths.max())
        torch.manual_seed(81000 + start)
        torch.cuda.manual_seed_all(81000 + start)
        priorities = torch.rand(len(rows), nt, device=d)
        lat = model.generate(text, lengths, 18, 1., geometry=geom,
                             contact_states=states, initial_priorities=priorities)
        motion = ae.decode_for_valid_lengths(lat, lengths)
        world = recover_from_ric(motion * sd + mu, 22)
        old = torch.as_tensor(archive["world"], device=d)
        text_scores = torch.nn.functional.cosine_similarity(
            semantic.encode_motion(motion,lens), semantic.encode_text([r["caption"] for r in rows])).tolist()
        variants = plans(states,lens)
        changed_worlds = {}
        for variant in ("shifted","side_swapped","slide_swapped"):
            torch.manual_seed(81000 + start)
            torch.cuda.manual_seed_all(81000 + start)
            pri = torch.rand(len(rows), nt, device=d)
            alt = model.generate(text,lengths,18,1.,geometry=geom,
                                 contact_states=variants[variant],initial_priorities=pri)
            decoded = ae.decode_for_valid_lengths(alt,lengths)
            changed_worlds[variant] = recover_from_ric(decoded * sd + mu,22)
        for j, length in enumerate(lens.tolist()):
            delta = world[j, :length] - old[j, :length]
            max_abs = float(delta.abs().max())
            rms = float(delta.square().mean().sqrt())
            new = metrics(world[j, :length], geom[j], states[j, :, :length], scales)
            ref = metrics(old[j, :length], geom[j], states[j, :, :length], scales)
            new["text_cosine"] = text_scores[j]
            responses = {}
            for variant, changed in changed_worlds.items():
                fn = slide_direction if variant == "slide_swapped" else direction
                responses[variant] = fn(world[j,:length],changed[j,:length],geom[j],
                                       states[j,:,:length],variants[variant][j,:,:length])
            cases.append(dict(source=rows[j]["source"], responses=responses, max_abs_m=max_abs, rms_m=rms,
                              parity=max_abs <= MAX_ABS_M and rms <= RMS_M,
                              metrics=new, archived_metrics=ref))
        print(f"completed {start + len(rows)}/{len(panel)}", flush=True)
    result = dict(device=str(d), gpu=torch.cuda.get_device_name(d), torch=torch.__version__,
                  criteria=dict(max_abs_m=MAX_ABS_M, rms_m=RMS_M), cases=cases,
                  archive_inputs=inputs, normalization={
                      str(p):sha256(p) for p in (DATA/"Mean.npy", DATA/"Std.npy",
                                               ROOT/"models/foot_contact/support_geometry.json",
                                               CACHE/"caption_embs.pt")},
                  passed=all(r["parity"] for r in cases))
    (HERE / "checkpoint_parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print("parity", result["passed"], "max", max(c["max_abs_m"] for c in cases))


if __name__ == "__main__":
    main()
