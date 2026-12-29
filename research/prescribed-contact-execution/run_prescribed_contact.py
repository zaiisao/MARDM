"""Generate the fixed external-contact panel; never samples the deployment prior."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
from models.foot_contact.chain import chain_marginals, exact_edge_marginals
from models.foot_contact.prior import contact_prior_for_lengths
from utils.motion_process import recover_from_ric

SEEDS = tuple(range(2026122901, 2026122909))
OUT = Path("/disk2/janine/mardm_prescribed_contact_execution")
PLANS = {
    "01_stand": ("A person stands still with both feet flat on the ground.", 80, [[0,80,1,1]]),
    "02_lift_left_early": ("A person lifts one foot off the ground, holds it briefly, and puts it back down.", 80, [[0,12,1,1],[12,16,3,1],[16,36,0,1],[36,40,3,1],[40,80,1,1]]),
    "03_lift_right_early": ("A person lifts one foot off the ground, holds it briefly, and puts it back down.", 80, [[0,12,1,1],[12,16,1,3],[16,36,1,0],[36,40,1,3],[40,80,1,1]]),
    "04_lift_left_late": ("A person lifts one foot off the ground, holds it briefly, and puts it back down.", 80, [[0,40,1,1],[40,44,3,1],[44,64,0,1],[64,68,3,1],[68,80,1,1]]),
    "05_lift_right_late": ("A person lifts one foot off the ground, holds it briefly, and puts it back down.", 80, [[0,40,1,1],[40,44,1,3],[44,64,1,0],[64,68,1,3],[68,80,1,1]]),
    "06_alternate_left_first": ("A person alternately lifts one foot and then the other while standing in place.", 96, [[0,12,1,1],[12,16,3,1],[16,32,0,1],[32,36,3,1],[36,52,1,1],[52,56,1,3],[56,72,1,0],[72,76,1,3],[76,96,1,1]]),
    "07_alternate_right_first": ("A person alternately lifts one foot and then the other while standing in place.", 96, [[0,12,1,1],[12,16,1,3],[16,32,1,0],[32,36,1,3],[36,52,1,1],[52,56,3,1],[56,72,0,1],[72,76,3,1],[76,96,1,1]]),
    "08_slide_left": ("A person slowly slides one foot sideways along the floor while keeping the other foot planted.", 80, [[0,20,1,1],[20,48,2,1],[48,80,1,1]]),
    "09_slide_right": ("A person slowly slides one foot sideways along the floor while keeping the other foot planted.", 80, [[0,20,1,1],[20,48,1,2],[48,80,1,1]]),
    "10_slide_left_delayed": ("A person slowly slides one foot sideways along the floor while keeping the other foot planted.", 80, [[0,36,1,1],[36,64,2,1],[64,80,1,1]]),
    "11_rise_onto_forefeet": ("A person slowly raises both heels, balances on the balls of their feet, and lowers their heels.", 80, [[0,20,1,1],[20,56,3,3],[56,80,1,1]]),
    "12_left_toe_support": ("A person raises one heel, points the foot down onto the toes, and returns to a flat stance.", 80, [[0,16,1,1],[16,24,3,1],[24,44,5,1],[44,52,3,1],[52,80,1,1]]),
    "13_right_toe_support": ("A person raises one heel, points the foot down onto the toes, and returns to a flat stance.", 80, [[0,16,1,1],[16,24,1,3],[24,44,1,5],[44,52,1,3],[52,80,1,1]]),
    "14_jump": ("A person jumps vertically once with both feet and lands in the same place.", 80, [[0,28,1,1],[28,32,3,3],[32,40,0,0],[40,44,3,3],[44,80,1,1]]),
    "15_walk_left_first": ("A person takes four steps forward and comes to a stop.", 96, [[0,12,1,1],[12,14,3,1],[14,22,0,1],[22,24,1,1],[24,26,1,3],[26,34,1,0],[34,36,1,1],[36,38,3,1],[38,46,0,1],[46,48,1,1],[48,50,1,3],[50,58,1,0],[58,96,1,1]]),
    "16_walk_right_first": ("A person takes four steps forward and comes to a stop.", 96, [[0,12,1,1],[12,14,1,3],[14,22,1,0],[22,24,1,1],[24,26,3,1],[26,34,0,1],[34,36,1,1],[36,38,1,3],[38,46,1,0],[46,48,1,1],[48,50,3,1],[50,58,0,1],[58,96,1,1]]),
}
GROUPS = {"LIFT": ["02_lift_left_early","03_lift_right_early","04_lift_left_late","05_lift_right_late"], "ALTERNATE": ["06_alternate_left_first","07_alternate_right_first"], "SLIDE": ["08_slide_left","09_slide_right","10_slide_left_delayed"], "TOE": ["12_left_toe_support","13_right_toe_support"], "WALK": ["15_walk_left_first","16_walk_right_first"]}


def expand(name):
    text, frames, segments = PLANS[name]
    states = np.full((2, frames), -1, dtype=np.int64)
    for start, end, left, right in segments:
        if not (0 <= start < end <= frames and 0 <= left <= 6 and 0 <= right <= 6):
            raise ValueError(f"invalid segment in {name}: {start,end,left,right}")
        if np.any(states[:, start:end] != -1):
            raise ValueError(f"overlap in {name}: {start}:{end}")
        states[:, start:end] = np.array([[left], [right]])
    if np.any(states < 0) or frames % 4:
        raise ValueError(f"uncovered frame or invalid AE stride in {name}")
    if np.any((states[0] == 0) & (states[1] == 0)) and name != "14_jump":
        raise ValueError(f"unintended bilateral flight in {name}")
    return text, states


def posterior_readouts(posterior, model, world, caption, geometry):
    # Contact inference is performed after generation and never receives the plan.
    ankle = torch.stack((world[0, :, 7], world[0, :, 8]))
    toe = torch.stack((world[0, :, 10], world[0, :, 11]))
    frames = ankle.shape[1]
    sides = torch.arange(2, device=world.device)
    lengths = torch.full((2,), frames, dtype=torch.long, device=world.device)
    text = model.encode_text([caption]).repeat_interleave(2, dim=0)
    obs_frame, obs_edge = posterior.observation_likelihood.compatibility(ankle, toe, geometry, lengths)
    init, prior_edge = contact_prior_for_lengths(
        posterior.contact_prior, text, geometry, sides, frames, lengths
    )
    # The calibrated edge scores can be very sharp. Compute normalized
    # marginals in float64 to avoid exp/log cancellation in the edge posterior.
    init64, frame64 = init.double(), obs_frame.double()
    learned, learned_edge = exact_edge_marginals(
        init64, frame64, (prior_edge + obs_edge).double(), lengths
    )
    uniform_init = torch.full_like(init, -np.log(7.0))
    uniform_edge = torch.full_like(prior_edge, -np.log(7.0))
    uniform, uniform_edge_marg = exact_edge_marginals(
        uniform_init.double(), frame64, (uniform_edge + obs_edge).double(), lengths
    )
    # Node marginals are returned with edge marginals so all state probabilities are retained.
    return learned, learned_edge, uniform, uniform_edge_marg


def load_arm(arm, step, device):
    sys.path.insert(0, str(ROOT / "research/four-arm-contact-conditioning"))
    import run as four_arm
    model, ae, posterior, _ = four_arm.load_runtime(arm, device)
    checkpoint = four_arm.OUTPUT / f"arm_{arm}" / f"checkpoint_{step:04d}.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(saved["step"]) != step or saved["config"]["arm"] != arm:
        raise RuntimeError(f"checkpoint identity mismatch: {checkpoint}")
    expected = {name for name, value in model.named_parameters()
                if value.requires_grad and (name == "DiffMLPs.net.physical_embed.weight"
                                            or name.startswith("contact_adapter."))}
    if set(saved["trainable"]) != expected:
        raise RuntimeError(f"unexpected trained tensors for {arm}: {set(saved['trainable']) ^ expected}")
    model.load_state_dict(saved["trainable"], strict=False)
    model.eval().requires_grad_(False)
    return model, ae, posterior, checkpoint, saved


def generate_one(model, ae, posterior, name, seed, device, normalization_stats=None):
    caption, states_np = expand(name)
    states = torch.as_tensor(states_np[None], device=device, dtype=torch.long)
    frames = states.shape[-1]
    geometry = posterior.smpl_mean[None].reshape(1, 12)
    random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        z = model.generate([caption], torch.tensor([frames // 4], device=device),
                           timesteps=18, cond_scale=1.0, geometry=geometry,
                           contact_states=states, temperature=1.0)
        # AE.decode already returns [batch, frames, 67].
        decoded_n = ae.decode(z)
        if normalization_stats is None:
            sys.path.insert(0, str(ROOT / "research/four-arm-contact-conditioning"))
            import run as four_arm
            mean_np = np.load(four_arm.DATA / "Mean.npy")
            std_np = np.load(four_arm.DATA / "Std.npy")
        else:
            mean_np, std_np = normalization_stats
        mean = torch.as_tensor(mean_np, device=device, dtype=torch.float32)
        std = torch.as_tensor(std_np, device=device, dtype=torch.float32)
        decoded = decoded_n * std + mean
        world = recover_from_ric(decoded, 22)
        learned, learned_edge, uniform, uniform_edge = posterior_readouts(
            posterior, model, world, caption, posterior.smpl_mean
        )
    return {
        "native": decoded[0].cpu().numpy().astype(np.float32),
        "world": world[0].cpu().numpy().astype(np.float32),
        "states": states_np,
        "geometry": posterior.smpl_mean.cpu().numpy().astype(np.float32),
        "posterior_learned": learned.cpu().numpy().astype(np.float32),
        "posterior_learned_edge": learned_edge.cpu().numpy().astype(np.float32),
        "posterior_uniform": uniform.cpu().numpy().astype(np.float32),
        "posterior_uniform_edge": uniform_edge.cpu().numpy().astype(np.float32),
    }


def validate():
    expanded = {name: expand(name)[1] for name in PLANS}
    for name, states in expanded.items():
        assert states.shape[1] in (80, 96) and states.shape[1] % 4 == 0
        assert set(np.unique(states)) <= set(range(7))
    return expanded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("validate", "generate", "reannotate"))
    parser.add_argument("--step", type=int, choices=(0,1000,2000))
    parser.add_argument("--arm", choices=("A","B","C","D"))
    parser.add_argument("--plan", choices=tuple(PLANS), help="omit to run the complete panel")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="omit to run all matched seeds")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    plans = validate()
    if args.mode == "validate":
        (ROOT / "research/prescribed-contact-execution").mkdir(exist_ok=True)
        manifest = {"plans": {name: {"text": PLANS[name][0], "frames": PLANS[name][1], "states": states.tolist()} for name, states in plans.items()}, "groups": GROUPS, "seeds": list(SEEDS), "states": ["AIRBORNE", "FLAT_STICKING", "FLAT_SLIDING", "FOREFOOT_STICKING", "FOREFOOT_SLIDING", "TOE_TIP_STICKING", "TOE_TIP_SLIDING"]}
        (ROOT / "research/prescribed-contact-execution/plan_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"validated {len(plans)} plans; 8 seeds; 4-frame stride; no unintended bilateral flight")
        return
    if args.step is None or args.arm is None:
        parser.error("generation/reannotation requires --step and --arm")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this execution environment; refusing CPU generation")
    device = torch.device(args.device)
    model, ae, posterior, checkpoint, saved = load_arm(args.arm, args.step, device)
    if args.mode == "reannotate":
        names = [args.plan] if args.plan else list(PLANS)
        seeds = [args.seed] if args.seed else list(SEEDS)
        for name in names:
            caption, prescribed = expand(name)
            for seed in seeds:
                path = OUT / f"step_{args.step:04d}" / f"arm_{args.arm}" / name / f"seed_{seed}.npz"
                if not path.exists():
                    raise FileNotFoundError(path)
                with np.load(path, allow_pickle=False) as z:
                    arrays = {k: z[k] for k in z.files}
                world = torch.as_tensor(arrays["world"][None], device=device, dtype=torch.float32)
                marginals = posterior_readouts(posterior, model, world, caption, posterior.smpl_mean)
                arrays.update({
                    "posterior_learned": marginals[0].cpu().numpy().astype(np.float32),
                    "posterior_learned_edge": marginals[1].cpu().numpy().astype(np.float32),
                    "posterior_uniform": marginals[2].cpu().numpy().astype(np.float32),
                    "posterior_uniform_edge": marginals[3].cpu().numpy().astype(np.float32),
                })
                sums = arrays["posterior_uniform_edge"].sum(axis=(-1,-2))
                if not np.isfinite(sums).all() or np.max(np.abs(sums - 1)) > 5e-4:
                    raise RuntimeError(f"invalid edge marginal normalization for {path}")
                tmp = path.with_suffix(".repair.npz")
                np.savez_compressed(tmp, **arrays)
                tmp.replace(path)
                print(json.dumps({"reannotated": str(path), "max_edge_sum_error": float(np.abs(sums-1).max())}), flush=True)
        return
    names = [args.plan] if args.plan else list(PLANS)
    seeds = [args.seed] if args.seed else list(SEEDS)
    for name in names:
        for seed in seeds:
            result = generate_one(model, ae, posterior, name, seed, device)
            destination = OUT / f"step_{args.step:04d}" / f"arm_{args.arm}" / name
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / f"seed_{seed}.npz"
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **result)
            tmp.replace(path)
            print(json.dumps({"arm": args.arm, "step": args.step, "plan": name, "seed": seed,
                              "checkpoint": str(checkpoint), "checkpoint_sha256": four_arm.sha256(checkpoint),
                              "device": torch.cuda.get_device_name(device), "output": str(path)}), flush=True)


if __name__ == "__main__":
    main()
