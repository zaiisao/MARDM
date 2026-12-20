"""Controlled full-dataset training (Arm C) with all 9 physical likelihood parameters frozen bitwise
at the exact values from Arm A's seed-3407 Stage I checkpoint.

Identical initialization, dataset, caption cycling, length-bucketed batch ordering, optimizers,
learning rates, gradient clipping, and validation/early-stopping protocol as Arm B
(research/full_dataset_contact_training/train_full.py).
"""

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.chain import chain_log_partition
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from models.foot_contact.prior import marginal_distillation_loss
from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import seed_all
from research.region_balanced_contact_training.chain_fast import marginals
from research.region_balanced_contact_training.prior import initialize_heads
from research.full_dataset_contact_training.train_full import (
    STORE as DATA_STORE,
    make_entries, build_length_buckets, collate_batch, eval_stage1, eval_stage2, get_scales_dict,
)

BASE_STORE = Path("/disk3/jaehoon/region_balanced_contact_20261221")
OUT_STORE = Path("/disk3/jaehoon/full_dataset_frozen_20261221")
OUT_DIR = ROOT / "research" / "full_dataset_frozen_likelihood"

LIK_PARAM_NAMES = tuple(dict(PhysicalObservationLikelihood().named_parameters()).keys())
assert len(LIK_PARAM_NAMES) == 9


def load_frozen_likelihood_from_a(model, seed: int, device):
    """Copy exact 9 raw likelihood parameters from Arm A Stage I checkpoint."""
    ck_path = BASE_STORE / f"A_stage1_{seed}.pt"
    sd_a = torch.load(ck_path, map_location="cpu", weights_only=True)
    own_params = dict(model.named_parameters())
    frozen_snapshot = {}
    with torch.no_grad():
        for name in LIK_PARAM_NAMES:
            assert name in sd_a, f"Missing {name} in {ck_path}"
            assert name in own_params, f"Missing {name} in model"
            own_params[name].copy_(sd_a[name].to(device))
            own_params[name].requires_grad_(False)
            frozen_snapshot[name] = own_params[name].detach().clone()
    return frozen_snapshot, str(ck_path)


def verify_bitwise_frozen(model, frozen_snapshot):
    own_params = dict(model.named_parameters())
    for name, ref in frozen_snapshot.items():
        if not torch.equal(own_params[name].detach(), ref):
            raise RuntimeError(f"Frozen likelihood parameter {name} changed!")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--stage1_max_epochs", type=int, default=20)
    p.add_argument("--stage1_min_epochs", type=int, default=5)
    p.add_argument("--stage1_patience", type=int, default=4)
    p.add_argument("--stage2_max_epochs", type=int, default=15)
    p.add_argument("--stage2_min_epochs", type=int, default=4)
    p.add_argument("--stage2_patience", type=int, default=3)
    p.add_argument("--lr1", type=float, default=1e-3)
    p.add_argument("--lr2", type=float, default=5e-4)
    args = p.parse_args()

    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT_STORE.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading cached full HumanML3D dataset from {DATA_STORE}...", flush=True)
    t0 = time.time()
    train_data = torch.load(DATA_STORE / "train_data.pt", map_location="cpu", weights_only=False)
    val_data = torch.load(DATA_STORE / "val_data.pt", map_location="cpu", weights_only=False)
    text_embs = torch.load(DATA_STORE / "caption_embs.pt", map_location="cpu", weights_only=False)["text_embs_fp16"]
    print(f"Loaded in {time.time() - t0:.1f}s", flush=True)

    mean, cov, _, _ = load_smpl_buffers()
    seed = args.seed
    # Identical initialization to Arm B
    seed_all(seed)
    model = ContactModelABC("C_det_smpl_mean", torch.zeros(15), torch.ones(15), mean, cov).to(device)
    initialize_heads(model.contact_prior, "A")

    # Overwrite & freeze ONLY the 9 physical likelihood parameters from Arm A Stage I
    frozen_snapshot, src_a_path = load_frozen_likelihood_from_a(model, seed, device)
    frozen_scales = get_scales_dict(model)
    print(f"Loaded & froze 9 raw likelihood params from {src_a_path}:", flush=True)
    for k, v in frozen_scales.items():
        print(f"  {k:20s}: {v:.6f}", flush=True)

    # Confirm optimizer excludes ALL 9 likelihood parameters
    prior_params = [p_i for n_i, p_i in model.named_parameters() if p_i.requires_grad]
    n_trainable = sum(p_i.numel() for p_i in prior_params)
    n_frozen = sum(p_i.numel() for n_i, p_i in model.named_parameters() if not p_i.requires_grad)
    assert n_frozen == 9, f"Expected 9 frozen scalar params, got {n_frozen}"
    print(f"Trainable params={n_trainable:,} | Frozen likelihood scalar params={n_frozen}", flush=True)

    val_entries = make_entries(val_data, val_mode=True)
    val_batches = build_length_buckets(val_entries, args.batch_size, seed=0)

    log_path = OUT_DIR / f"train_log_seed{seed}.json"
    run_log = {
        "config": vars(args),
        "frozen_source_ckpt": src_a_path,
        "frozen_raw_params_init": {k: float(v.cpu().item()) for k, v in frozen_snapshot.items()},
        "frozen_effective_scales": frozen_scales,
        "bitwise_frozen_verified_stage1": True,
        "bitwise_frozen_verified_stage2": True,
        "stage1": [],
        "stage2": [],
        "best_stage1": None,
        "best_stage2": None,
    }

    # ========================= STAGE I (prior only, frozen likelihood) =========================
    s1_best_path = OUT_STORE / f"C_frozen_stage1_best_{seed}.pt"
    s1_last_path = OUT_STORE / f"C_frozen_stage1_last_{seed}.pt"
    opt1 = torch.optim.AdamW(prior_params, lr=args.lr1, weight_decay=0.0)
    best_val1 = float("inf")
    bad_ep1 = 0
    global_step1 = 0

    for epoch in range(args.stage1_max_epochs):
        ep_t0 = time.time()
        model.train()
        entries = make_entries(train_data, epoch_seed=epoch, val_mode=False)
        batches = build_length_buckets(entries, args.batch_size, seed=seed + epoch * 97)
        tr_sum = 0.0
        tr_cnt = 0
        for bidx in batches:
            ank, toe, lens, sides, txt = collate_batch(train_data["motions"], text_embs, entries, bidx, device)
            g = model.smpl_mean[sides]
            f, e = model.compatibility(ank, toe, g, lens)
            ini, edge = model.contact_prior(txt, g, sides, ank.shape[1])
            loss = -chain_log_partition(ini, f, edge + e, lens).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Stage I loss at epoch {epoch} step {global_step1}")
            opt1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior_params, 5.0)
            opt1.step()
            tr_sum += float(loss.detach().item()) * len(bidx)
            tr_cnt += len(bidx)
            global_step1 += 1

        verify_bitwise_frozen(model, frozen_snapshot)
        val_seq, val_fr = eval_stage1(model, val_data, val_entries, val_batches, text_embs, device)
        dt = time.time() - ep_t0
        tr_seq = tr_sum / max(tr_cnt, 1)
        improved = val_seq < best_val1 - 1e-3
        if improved:
            best_val1 = val_seq
            bad_ep1 = 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "step": global_step1,
                        "val_seq": val_seq, "val_frame": val_fr}, s1_best_path)
            run_log["best_stage1"] = {"epoch": epoch + 1, "step": global_step1, "val_seq": val_seq, "val_frame": val_fr}
        else:
            bad_ep1 += 1

        # Matched-budget snapshot at Arm B's best epoch (15) and stop epoch (19)
        if (epoch + 1) in (15, 19):
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "step": global_step1,
                        "val_seq": val_seq, "val_frame": val_fr},
                       OUT_STORE / f"C_frozen_stage1_ep{epoch+1}_{seed}.pt")

        torch.save({
            "state_dict": model.state_dict(), "optimizer": opt1.state_dict(),
            "epoch": epoch, "global_step": global_step1, "best_val": best_val1, "bad_epochs": bad_ep1,
        }, s1_last_path)

        rec = {
            "epoch": epoch + 1, "step": global_step1, "train_seq": tr_seq,
            "val_seq": val_seq, "val_frame": val_fr, "sec": dt,
            "samples_per_sec": tr_cnt / max(dt, 1e-3), "improved": improved,
            "scales": get_scales_dict(model),
        }
        run_log["stage1"].append(rec)
        log_path.write_text(json.dumps(run_log, indent=2) + "\n")
        print(f"[C-S1 s={seed} ep={epoch+1:02d} step={global_step1:5d}] tr={tr_seq:7.2f} val={val_seq:7.2f} "
              f"({val_fr:+.4f}/f) | {dt:.1f}s ({rec['samples_per_sec']:.0f}/s) {'*' if improved else ''}", flush=True)

        if (epoch + 1) >= args.stage1_min_epochs and bad_ep1 >= args.stage1_patience:
            print(f"Stage I early stopped at epoch {epoch+1} (best val_seq={best_val1:.4f})", flush=True)
            break

    # ========================= STAGE II (frozen-teacher distillation) =========================
    ck1 = torch.load(s1_best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck1["state_dict"])
    verify_bitwise_frozen(model, frozen_snapshot)
    teacher = copy.deepcopy(model).eval()
    for p_t in teacher.parameters():
        p_t.requires_grad_(False)

    s2_best_path = OUT_STORE / f"C_frozen_stage2_best_{seed}.pt"
    s2_last_path = OUT_STORE / f"C_frozen_stage2_last_{seed}.pt"
    for p_m in model.parameters():
        p_m.requires_grad_(False)
    for p_c in model.contact_prior.parameters():
        p_c.requires_grad_(True)
    opt2 = torch.optim.Adam(model.contact_prior.parameters(), lr=args.lr2)
    best_val2 = float("inf")
    bad_ep2 = 0
    global_step2 = 0

    for epoch in range(args.stage2_max_epochs):
        ep_t0 = time.time()
        model.train()
        entries = make_entries(train_data, epoch_seed=100 + epoch, val_mode=False)
        batches = build_length_buckets(entries, args.batch_size, seed=seed + 20000 + epoch * 131)
        tr_sum = 0.0
        tr_cnt = 0
        for bidx in batches:
            ank, toe, lens, sides, txt = collate_batch(train_data["motions"], text_embs, entries, bidx, device)
            g = model.smpl_mean[sides]
            with torch.no_grad():
                f, e = teacher.compatibility(ank, toe, g, lens)
                ini, edge = teacher.contact_prior(txt, g, sides, ank.shape[1])
                gamma, xi = marginals(ini, f, edge + e, lens)
            si, se = model.contact_prior(txt, g, sides, ank.shape[1])
            loss = marginal_distillation_loss(gamma, xi, si, se, lens)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Stage II loss at epoch {epoch} step {global_step2}")
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.contact_prior.parameters(), 1.0)
            opt2.step()
            tr_sum += float(loss.detach().item()) * len(bidx)
            tr_cnt += len(bidx)
            global_step2 += 1

        verify_bitwise_frozen(model, frozen_snapshot)
        val_seq, val_fr = eval_stage2(model, teacher, val_data, val_entries, val_batches, text_embs, device)
        dt = time.time() - ep_t0
        tr_seq = tr_sum / max(tr_cnt, 1)
        improved = val_seq < best_val2 - 1e-3
        if improved:
            best_val2 = val_seq
            bad_ep2 = 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "step": global_step2,
                        "val_seq": val_seq, "val_frame": val_fr}, s2_best_path)
            run_log["best_stage2"] = {"epoch": epoch + 1, "step": global_step2, "val_seq": val_seq, "val_frame": val_fr}
        else:
            bad_ep2 += 1

        if (epoch + 1) in (3, 6):
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "step": global_step2,
                        "val_seq": val_seq, "val_frame": val_fr},
                       OUT_STORE / f"C_frozen_stage2_ep{epoch+1}_{seed}.pt")

        torch.save({
            "state_dict": model.state_dict(), "optimizer": opt2.state_dict(),
            "epoch": epoch, "global_step": global_step2, "best_val": best_val2, "bad_epochs": bad_ep2,
        }, s2_last_path)

        rec = {
            "epoch": epoch + 1, "step": global_step2, "train_seq": tr_seq,
            "val_seq": val_seq, "val_frame": val_fr, "sec": dt,
            "samples_per_sec": tr_cnt / max(dt, 1e-3), "improved": improved,
        }
        run_log["stage2"].append(rec)
        log_path.write_text(json.dumps(run_log, indent=2) + "\n")
        print(f"[C-S2 s={seed} ep={epoch+1:02d} step={global_step2:5d}] tr={tr_seq:6.2f} val={val_seq:6.2f} "
              f"({val_fr:.4f}/f) | {dt:.1f}s ({rec['samples_per_sec']:.0f}/s) {'*' if improved else ''}", flush=True)

        if (epoch + 1) >= args.stage2_min_epochs and bad_ep2 >= args.stage2_patience:
            print(f"Stage II early stopped at epoch {epoch+1} (best val_seq={best_val2:.4f})", flush=True)
            break

    # Record checkpoint hashes
    cfg_out = {
        "config": vars(args),
        "frozen_source_ckpt": src_a_path,
        "frozen_effective_scales": frozen_scales,
        "checkpoints": {
            p_i.name: {"path": str(p_i), "sha256": sha256_file(p_i), "size_mb": round(p_i.stat().st_size / 1e6, 2)}
            for p_i in sorted(OUT_STORE.glob(f"C_frozen_*_{seed}.pt")) if "last" not in p_i.name
        },
    }
    (OUT_DIR / "TRAINING_CONFIG.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
    print(f"\n=== ARM C (FROZEN LIKELIHOOD, seed={seed}) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
