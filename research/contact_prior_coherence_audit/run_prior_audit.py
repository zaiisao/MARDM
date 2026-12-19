"""Frozen Contact Prior Coherence Audit (P3 eq129_p3_adaptation_v2 geometry_contact_prior_best.pt).

Samples 32 left/right contact sequences per prompt directly from ContactMarkovPrior
(without recorded motion observations) at 5s (100 frames) and 10s (196 frames, model max_frames).
Evaluates state occupancy, STICK/SLIDE/FREE transitions, durations, switching frequency,
bilateral coordination, seed diversity, and text-conditioning sensitivity (correct vs empty vs contrasting).
"""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import clip
from models.foot_contact.prior import ContactMarkovPrior
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions

PRIOR_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/eq129_p3_adaptation_v2/geometry_contact_prior_best.pt")
OUT_DIR = ROOT / "research" / "contact_prior_coherence_audit" / "results"
FPS = 20.0
N_SEEDS = 32

PROMPTS = [
    "A person stands still.",
    "A person walks forward.",
    "A person walks backward.",
    "A person runs forward.",
    "A person jumps repeatedly.",
    "A person jumps once and lands.",
    "A person slides across the floor.",
    "A person stands on their left leg.",
    "A person stands on their right leg.",
    "A person walks forward and then stops.",
    "A person climbs stairs.",
    "A person dances.",
]

CONTRAST_PAIRS = [
    ("A person stands still.", "A person walks forward."),
    ("A person walks forward.", "A person runs forward."),
    ("A person stands still.", "A person slides across the floor."),
    ("A person stands on their left leg.", "A person stands on their right leg."),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_markov(init_log_p, edge_log_p, n_seeds=N_SEEDS, seed=3407):
    """Sample [n_seeds, 2, T] states from init_log_p [2, 7] and edge_log_p [2, T-1, 7, 7]."""
    T = edge_log_p.shape[1] + 1
    out = np.zeros((n_seeds, 2, T), dtype=np.int8)
    gen = torch.Generator(device=init_log_p.device)
    gen.manual_seed(seed)
    p0 = init_log_p.exp()  # [2, 7]
    pe = edge_log_p.exp()  # [2, T-1, 7, 7]
    for s in range(n_seeds):
        for side in range(2):
            cur = int(torch.multinomial(p0[side], 1, generator=gen).item())
            out[s, side, 0] = cur
            for t in range(T - 1):
                cur = int(torch.multinomial(pe[side, t, cur], 1, generator=gen).item())
                out[s, side, t + 1] = cur
    return out


def marginal_probs(init_log_p, edge_log_p):
    """Compute exact marginal state probabilities [2, T, 7] by forward recursion."""
    T = edge_log_p.shape[1] + 1
    p = torch.zeros(2, T, 7, device=init_log_p.device)
    p[:, 0] = init_log_p.exp()
    pe = edge_log_p.exp()
    for t in range(T - 1):
        p[:, t + 1] = torch.einsum("si,sij->sj", p[:, t], pe[:, t])
    return p.cpu().numpy()


def compute_metrics(states, trans_mat):
    """Compute coherence metrics on [N, 2, T] states."""
    N, _, T = states.shape
    occ = np.bincount(states.reshape(-1), minlength=7).astype(np.float64)
    occ /= max(occ.sum(), 1.0)

    tc = trans_mat[states[:, :, :-1], states[:, :, 1:]]
    n_e = float(tc.size)
    regimes = {
        "STICK": float((tc == STICK).sum() / max(n_e, 1.0)),
        "SLIDE": float((tc == SLIDE).sum() / max(n_e, 1.0)),
        "FREE": float((tc == FREE).sum() / max(n_e, 1.0)),
    }

    # Switching frequency (switches/s) and mean run duration (frames)
    switches = (states[:, :, 1:] != states[:, :, :-1]).sum(axis=-1)  # [N, 2]
    sw_per_s = float(switches.mean() / (T / FPS))
    durations = []
    for n in range(N):
        for side in range(2):
            seq = states[n, side]
            cur_len = 1
            for t in range(1, T):
                if seq[t] == seq[t - 1]:
                    cur_len += 1
                else:
                    durations.append(cur_len)
                    cur_len = 1
            durations.append(cur_len)

    # Bilateral coordination (state 0 = airborne, 1..6 = ground contact)
    l_air = states[:, 0] == 0
    r_air = states[:, 1] == 0
    both_air = float((l_air & r_air).mean())
    both_gnd = float((~l_air & ~r_air).mean())
    alt = float((l_air != r_air).mean())

    # Seed diversity (mean pairwise Hamming distance)
    flat = states.reshape(N, -1)
    dists = []
    for i in range(min(N, 16)):
        for j in range(i + 1, min(N, 16)):
            dists.append(float((flat[i] != flat[j]).mean()))

    return {
        "state_occupancy_7": [float(x) for x in occ],
        "transition_regimes": regimes,
        "switches_per_sec": sw_per_s,
        "mean_state_duration_frames": float(np.mean(durations)),
        "mean_state_duration_s": float(np.mean(durations) / FPS),
        "bilateral": {"both_air": both_air, "both_ground": both_gnd, "alternating": alt},
        "seed_hamming_diversity": float(np.mean(dists)) if dists else 0.0,
    }


def tv_distance(p, q):
    return float(0.5 * np.abs(p - q).sum(axis=-1).mean())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load trained ContactMarkovPrior
    blob = torch.load(PRIOR_CKPT, map_location="cpu", weights_only=False)
    sd = blob["prior"]
    class SavedMLPPrior(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(524, 256), torch.nn.GELU(),
                torch.nn.Linear(256, 256), torch.nn.GELU(),
            )
            self.initial = torch.nn.Linear(256, 14)
            self.transition = torch.nn.Linear(256, 98)

        def forward(self, text_b, geom_b, sides_unused, frames):
            # text_b: [2, 512], geom_b: [2, 6]
            inp = torch.cat([text_b[:1], geom_b.reshape(1, 12)], dim=-1)
            h = self.trunk(inp)
            init_lp = torch.log_softmax(self.initial(h).view(2, 7), dim=-1)
            edge_1 = torch.log_softmax(self.transition(h).view(2, 1, 7, 7), dim=-1)
            return init_lp, edge_1.expand(2, frames - 1, 7, 7)

    prior = SavedMLPPrior().to(device).eval()
    load_res = prior.load_state_dict(sd, strict=True)
    print(f"Loaded ContactMarkovPrior: missing={len(load_res.missing_keys)}, unexpected={len(load_res.unexpected_keys)}", flush=True)
    if len(load_res.missing_keys) > 0:
        print("  missing sample:", load_res.missing_keys[:10], flush=True)

    # Encode prompts with CLIP ViT-B/32 (exact MARDM text encoder)
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    all_texts = PROMPTS + [""]
    with torch.no_grad():
        tokens = clip.tokenize(all_texts, truncate=True).to(device)
        text_embs = clip_model.encode_text(tokens).float()
    text_map = {t: text_embs[i] for i, t in enumerate(all_texts)}

    prev_st = torch.arange(7)[:, None]
    cur_st = torch.arange(7)[None, :]
    trans_mat = classify_contact_transitions(prev_st, cur_st).numpy()
    geom = torch.zeros(2, 6, device=device)
    geom[:, 0] = 0.05; geom[:, 1] = 0.05; geom[:, 2] = 0.12
    sides = torch.tensor([0, 1], device=device, dtype=torch.long)

    results = {"prompts": {}, "text_sensitivity": {}, "load_status": {"missing": len(load_res.missing_keys), "unexpected": len(load_res.unexpected_keys)}}
    probs_cache = {}
    all_states_5s = {}
    all_probs_5s = {}

    for T_label, T_frames in (("5s_100f", 100), ("10s_196f", 196)):
        results["prompts"][T_label] = {}
        for prompt in all_texts:
            key = prompt if prompt else "<EMPTY>"
            emb = text_map[prompt].unsqueeze(0).expand(2, -1)
            with torch.no_grad():
                init_lp, edge_lp = prior(emb, geom, sides, T_frames)
            states = sample_markov(init_lp, edge_lp, n_seeds=N_SEEDS, seed=3407)
            mp = marginal_probs(init_lp, edge_lp)
            probs_cache[(T_label, key)] = mp
            m = compute_metrics(states, trans_mat)
            results["prompts"][T_label][key] = m
            if T_label == "5s_100f":
                all_states_5s[key] = states
                all_probs_5s[key] = mp
            if T_label == "5s_100f":
                print(f"  [5s] {key:40s} | STICK={m['transition_regimes']['STICK']*100:4.1f}% "
                      f"FREE={m['transition_regimes']['FREE']*100:4.1f}% | sw/s={m['switches_per_sec']:.2f} | "
                      f"air={m['bilateral']['both_air']*100:4.1f}% gnd={m['bilateral']['both_ground']*100:4.1f}% | "
                      f"div={m['seed_hamming_diversity']:.3f}", flush=True)

    # Text sensitivity: TV distance on marginal probabilities (5s)
    empty_p = probs_cache[("5s_100f", "<EMPTY>")]
    results["text_sensitivity"]["vs_empty_tv_5s"] = {
        p: tv_distance(probs_cache[("5s_100f", p)], empty_p) for p in PROMPTS
    }
    results["text_sensitivity"]["contrast_pairs_tv_5s"] = {
        f"{a} || {b}": tv_distance(probs_cache[("5s_100f", a)], probs_cache[("5s_100f", b)])
        for a, b in CONTRAST_PAIRS
    }

    np.savez_compressed(OUT_DIR / "sampled_states_5s.npz", **{k.replace(" ", "_").replace(".", ""): v for k, v in all_states_5s.items()})
    np.savez_compressed(OUT_DIR / "prior_probs_5s.npz", **{k.replace(" ", "_").replace(".", ""): v for k, v in all_probs_5s.items()})

    provenance = {
        "prior_checkpoint": str(PRIOR_CKPT),
        "prior_sha256": sha256_file(PRIOR_CKPT),
        "top_keys": list(blob.keys()),
        "missing_keys": len(load_res.missing_keys),
        "unexpected_keys": len(load_res.unexpected_keys),
        "n_seeds": N_SEEDS,
        "frames_tested": [100, 196],
    }
    (OUT_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (OUT_DIR / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== TEXT SENSITIVITY (TV DISTANCE ON 5s MARGINALS) ===", flush=True)
    for k, v in results["text_sensitivity"]["contrast_pairs_tv_5s"].items():
        print(f"  {k}: TV={v:.4f}", flush=True)
    print("\n=== CONTACT PRIOR COHERENCE AUDIT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
