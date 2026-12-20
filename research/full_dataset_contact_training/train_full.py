"""Full-dataset Stage I (joint fitting) + Stage II (exact-marginal distillation) training
for PhysMARD standalone contact model Config A (original categorical prior + deterministic SMPL mean geometry).

Preserves exact model architecture, 9 physical likelihood parameters, optimizer/LR settings,
and exact chain objectives from research/region_balanced_contact_training/train.py.
Uses length-bucketed batching, caption cycling with exact segment slicing, full held-out
validation every epoch, early stopping, and resumable checkpoints.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.chain import chain_log_partition
from models.foot_contact.prior import marginal_distillation_loss
from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import seed_all
from research.region_balanced_contact_training.chain_fast import marginals
from research.region_balanced_contact_training.prior import initialize_heads

STORE = Path("/disk3/jaehoon/full_dataset_contact_20261221")
OUT_DIR = ROOT / "research" / "full_dataset_contact_training"


def make_entries(data_dict, epoch_seed: int | None = None, val_mode: bool = False):
    """Build list of (motion_idx, side, cap_id, start_f, end_f, length) for one epoch.

    When val_mode=True: deterministically uses caption index 0 for every motion (L+R).
    When val_mode=False: cycles captions uniformly so every caption receives exposure across epochs.
    """
    motions = data_dict["motions"]
    pairs = data_dict["pairs"]
    entries = []
    for mi, (m, mp) in enumerate(zip(motions, pairs)):
        if val_mode:
            cid, s0, s1, _, _ = mp[0]
        else:
            # Deterministic cycling using epoch_seed so every epoch covers all captions evenly
            cid, s0, s1, _, _ = mp[(epoch_seed + mi) % len(mp)]
        L = s1 - s0
        if L < 2:
            continue
        entries.append((mi, 0, cid, s0, s1, L))
        entries.append((mi, 1, cid, s0, s1, L))
    return entries


def build_length_buckets(entries, batch_size: int, seed: int):
    """Group similar-length entries into batches, then shuffle batch order."""
    rng = np.random.default_rng(seed)
    # Add tiny random jitter to lengths so bucket composition varies across epochs
    order = np.argsort([e[5] + rng.uniform(-3.0, 3.0) for e in entries])
    batches = [order[i:i + batch_size].tolist() for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches


def collate_batch(motions, text_embs_fp16, entries, idxs, device):
    sel = [entries[i] for i in idxs]
    B = len(sel)
    max_t = max(e[5] for e in sel)
    ank = torch.zeros(B, max_t, 3, dtype=torch.float32)
    toe = torch.zeros(B, max_t, 3, dtype=torch.float32)
    lens = torch.zeros(B, dtype=torch.long)
    sides = torch.zeros(B, dtype=torch.long)
    cids = torch.zeros(B, dtype=torch.long)
    for bi, (mi, side, cid, s0, s1, L) in enumerate(sel):
        m = motions[mi]
        if side == 0:
            ank[bi, :L] = m["la"][s0:s1]
            toe[bi, :L] = m["lt"][s0:s1]
        else:
            ank[bi, :L] = m["ra"][s0:s1]
            toe[bi, :L] = m["rt"][s0:s1]
        lens[bi] = L
        sides[bi] = side
        cids[bi] = cid
    txt = text_embs_fp16[cids].to(device=device, dtype=torch.float32)
    return ank.to(device), toe.to(device), lens.to(device), sides.to(device), txt


def get_scales_dict(model):
    return {k: float(v.detach().cpu().item()) for k, v in model.compatibility.scales().items()}


@torch.no_grad()
def eval_stage1(model, val_data, val_entries, val_batches, text_embs, device):
    model.eval()
    tot_loss = 0.0
    tot_seq = 0
    tot_frames = 0
    for bidx in val_batches:
        ank, toe, lens, sides, txt = collate_batch(val_data["motions"], text_embs, val_entries, bidx, device)
        g = model.smpl_mean[sides]
        f, e = model.compatibility(ank, toe, g, lens)
        ini, edge = model.contact_prior(txt, g, sides, ank.shape[1])
        nll = -chain_log_partition(ini, f, edge + e, lens)
        tot_loss += float(nll.sum().item())
        tot_seq += len(bidx)
        tot_frames += int(lens.sum().item())
    return tot_loss / max(tot_seq, 1), tot_loss / max(tot_frames, 1)


@torch.no_grad()
def eval_stage2(model, teacher, val_data, val_entries, val_batches, text_embs, device):
    model.eval()
    tot_loss = 0.0
    tot_seq = 0
    tot_frames = 0
    for bidx in val_batches:
        ank, toe, lens, sides, txt = collate_batch(val_data["motions"], text_embs, val_entries, bidx, device)
        g = model.smpl_mean[sides]
        f, e = teacher.compatibility(ank, toe, g, lens)
        ini, edge = teacher.contact_prior(txt, g, sides, ank.shape[1])
        gamma, xi = marginals(ini, f, edge + e, lens)
        si, se = model.contact_prior(txt, g, sides, ank.shape[1])
        loss_seq = marginal_distillation_loss(gamma, xi, si, se, lens)
        tot_loss += float(loss_seq.item()) * len(bidx)
        tot_seq += len(bidx)
        tot_frames += int(lens.sum().item())
    return tot_loss / max(tot_seq, 1), tot_loss / max(tot_frames, 1)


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
    STORE.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading full HumanML3D cache from {STORE}...", flush=True)
    t0 = time.time()
    train_data = torch.load(STORE / "train_data.pt", map_location="cpu", weights_only=False)
    val_data = torch.load(STORE / "val_data.pt", map_location="cpu", weights_only=False)
    text_embs = torch.load(STORE / "caption_embs.pt", map_location="cpu", weights_only=False)["text_embs_fp16"]
    print(f"Loaded in {time.time() - t0:.1f}s (train_motions={len(train_data['motions'])}, "
          f"val_motions={len(val_data['motions'])}, caps={text_embs.shape[0]})", flush=True)

    mean, cov, _, _ = load_smpl_buffers()
    # Dummy 15D stats (unused by Config A deterministic SMPL mean geometry)
    feat0, sd0 = torch.zeros(15), torch.ones(15)

    seed = args.seed
    seed_all(seed)
    model = ContactModelABC("C_det_smpl_mean", feat0, sd0, mean, cov).to(device)
    initialize_heads(model.contact_prior, "A")

    val_entries = make_entries(val_data, val_mode=True)
    val_batches = build_length_buckets(val_entries, args.batch_size, seed=0)

    log_path = OUT_DIR / f"train_log_seed{seed}.json"
    run_log = {
        "config": vars(args),
        "stage1": [],
        "stage2": [],
        "best_stage1": None,
        "best_stage2": None,
    }

    # ========================= STAGE I =========================
    s1_best_path = STORE / f"A_full_stage1_best_{seed}.pt"
    s1_last_path = STORE / f"A_full_stage1_last_{seed}.pt"
    opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr1, weight_decay=0.0)
    start_ep1 = 0
    best_val1 = float("inf")
    bad_ep1 = 0
    global_step1 = 0

    if s1_last_path.exists():
        ck = torch.load(s1_last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt1.load_state_dict(ck["optimizer"])
        start_ep1 = ck["epoch"] + 1
        best_val1 = ck["best_val"]
        bad_ep1 = ck["bad_epochs"]
        global_step1 = ck["global_step"]
        print(f"Resumed Stage I from epoch {start_ep1} (best_val={best_val1:.4f})", flush=True)

    if s1_best_path.exists() and start_ep1 >= args.stage1_max_epochs:
        print("Stage I already complete.", flush=True)
    else:
        for epoch in range(start_ep1, args.stage1_max_epochs):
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt1.step()
                tr_sum += float(loss.detach().item()) * len(bidx)
                tr_cnt += len(bidx)
                global_step1 += 1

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

            torch.save({
                "state_dict": model.state_dict(), "optimizer": opt1.state_dict(),
                "epoch": epoch, "global_step": global_step1, "best_val": best_val1, "bad_epochs": bad_ep1,
            }, s1_last_path)

            rec = {
                "epoch": epoch + 1, "step": global_step1, "train_seq": tr_seq,
                "val_seq": val_seq, "val_frame": val_fr, "sec": dt,
                "samples_per_sec": tr_cnt / max(dt, 1e-3),
                "scales": get_scales_dict(model), "improved": improved,
            }
            run_log["stage1"].append(rec)
            log_path.write_text(json.dumps(run_log, indent=2) + "\n")
            sc = rec["scales"]
            print(f"[S1 s={seed} ep={epoch+1:02d} step={global_step1:5d}] tr={tr_seq:7.2f} val={val_seq:7.2f} "
                  f"({val_fr:+.4f}/f) | {dt:.1f}s ({rec['samples_per_sec']:.0f}/s) | "
                  f"h_sd={sc['contact_height_sd']*1000:.1f}mm air={sc['air_height_mean']*1000:.1f}mm "
                  f"stk={sc['stick_speed_sd']*100:.2f}cm/s {'*' if improved else ''}", flush=True)

            if (epoch + 1) >= args.stage1_min_epochs and bad_ep1 >= args.stage1_patience:
                print(f"Stage I early stopped at epoch {epoch+1} (best val_seq={best_val1:.4f})", flush=True)
                break

    # Load best Stage I checkpoint as frozen teacher for Stage II
    ck1 = torch.load(s1_best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck1["state_dict"])
    teacher = copy.deepcopy(model).eval()
    for p_t in teacher.parameters():
        p_t.requires_grad_(False)

    # ========================= STAGE II =========================
    s2_best_path = STORE / f"A_full_stage2_best_{seed}.pt"
    s2_last_path = STORE / f"A_full_stage2_last_{seed}.pt"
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
        print(f"[S2 s={seed} ep={epoch+1:02d} step={global_step2:5d}] tr={tr_seq:6.2f} val={val_seq:6.2f} "
              f"({val_fr:.4f}/f) | {dt:.1f}s ({rec['samples_per_sec']:.0f}/s) {'*' if improved else ''}", flush=True)

        if (epoch + 1) >= args.stage2_min_epochs and bad_ep2 >= args.stage2_patience:
            print(f"Stage II early stopped at epoch {epoch+1} (best val_seq={best_val2:.4f})", flush=True)
            break

    print(f"\n=== FULL-DATASET CONFIG A (seed={seed}) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
