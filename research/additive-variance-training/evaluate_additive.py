"""Evaluate Additive-J3 checkpoints (100, 300, 1000) vs P0, Constant J3, PIDM J3 at CFG=1."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "transfer", ROOT / "research/physical-likelihood-transfer/run_transfer_diagnostic.py"
)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.semantics import FREE
from train_physmard import load_generator
from utils.evaluators import build_evaluators
from utils.glove import GloVe, POS_enumerator


def resid_summary(vals, target_mean, target_sd):
    x = np.asarray(vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    z = (x - target_mean) / target_sd
    nll = 0.5 * (z * z) + math.log(target_sd) + 0.5 * math.log(2.0 * math.pi)
    return {
        "n": int(len(x)),
        "target_mean": float(target_mean),
        "target_sd": float(target_sd),
        "emp_mean": float(x.mean()),
        "emp_sd": float(x.std(ddof=0)),
        "z_mean": float(z.mean()),
        "z_sd": float(z.std(ddof=0)),
        "z_quantiles": dict(
            zip(("p01", "p05", "p50", "p95", "p99"), map(float, np.quantile(z, [0.01, 0.05, 0.50, 0.95, 0.99])))
        ),
        "nll_mean": float(nll.mean()),
        "tail_abs_z_gt_2": float(np.mean(np.abs(z) > 2.0)),
        "tail_abs_z_gt_3": float(np.mean(np.abs(z) > 3.0)),
        "ks_stat": float(stats.kstest(z, "norm").statistic),
    }


def eval_single_checkpoint(
    tag, ckpt_path, rows, panel, ref, conds, ae, te, me, move, clip, glove,
    em, es, tm, ts, cal, gm, device, out_dir, save_visuals=False
):
    m = physmard_manuscript(
        ae_dim=512, cond_mode="text", prediction="xstart", use_kl=False,
        contact_conditioning=True, contact_attention_mode="aligned_local",
    ).to(device)
    load_generator(m, T.BASE, Path(gm["generator_checkpoint"]), "ema")
    if ckpt_path is not None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["ema_trainable"], strict=False)
        del ck
    m.eval().requires_grad_(False)

    groups = {}
    for r in rows:
        groups.setdefault(int(r["panel_index"]) // 8, []).append(r)

    embeddings = {}
    def semantic(rs, pred, cond_tag, slot):
        caps = [r["caption"] for r in rs]
        lens = np.array([int(r["frames"]) for r in rs])
        x = torch.as_tensor(pred, device=device, dtype=torch.float32).clone()
        for j, n in enumerate(lens):
            x[j, int(n):] = 0
        ml = torch.tensor(lens, dtype=torch.long)
        order = np.argsort(lens)[::-1].copy()
        inv = np.argsort(order)
        mv = move(x[order]).detach()
        motion_emb = me(mv, ml[order] // 4)[inv].cpu().numpy()
        cm = clip.encode_motion(x, ml)
        ct = clip.encode_text(caps)
        cosine = torch.nn.functional.cosine_similarity(cm, ct, dim=-1).cpu().numpy()
        toks = [["sos/OTHER"] + r["tokens"][:20] + ["eos/OTHER"] for r in rs]
        caplens = np.array([len(t) for t in toks])
        order = np.argsort(caplens)[::-1].copy()
        inv = np.argsort(order)
        words, pos = [], []
        for tokens in toks:
            vectors = [glove[t] for t in tokens + ["unk/OTHER"] * (22 - len(tokens))]
            words.append(np.stack([v[0] for v in vectors]))
            pos.append(np.stack([v[1] for v in vectors]))
        teout = te(
            torch.tensor(np.stack(words)[order], device=device, dtype=torch.float32),
            torch.tensor(np.stack(pos)[order], device=device, dtype=torch.float32),
            torch.tensor(caplens[order], dtype=torch.long),
        )[inv].cpu().numpy()
        d = embeddings.setdefault(cond_tag, [])
        for j, r in enumerate(rs):
            d.append((int(r["panel_index"]), slot, motion_emb[j], teout[j], float(cosine[j])))

    per_motion_rows = []
    pools = {}
    with torch.no_grad():
        for gi, rs0 in sorted(groups.items()):
            rs = sorted(rs0, key=lambda r: len(r["tokens"]) + 2, reverse=True)
            for slot in range(2):
                semantic(rs, ref[[int(r["panel_index"]) for r in rs]], "recorded", slot)
        for gi, rs0 in sorted(groups.items()):
            rs = sorted(rs0, key=lambda r: len(r["tokens"]) + 2, reverse=True)
            ids = [int(r["panel_index"]) for r in rs]
            mf = max(int(r["frames"]) for r in rs)
            ml = mf // 4
            for slot in range(2):
                seed = int(panel[gi * 8]["paired_generation_seed"]) + slot * T.SEED_STRIDE
                gp = torch.Generator(device=device).manual_seed(seed + 88013)
                priority = torch.rand((len(rs), ml), generator=gp, device=device)
                for cond in ("teacher", "text"):
                    pred = T.gen_batch(m, rs, conds, cond, 1.0, seed, priority, device, ae, tm, ts, em, es)
                    semantic(rs, pred, f"{tag}|{cond}|1.0", slot)
                    ge, st = T.stack_condition(ids, conds, cond)
                    evaluated = T.evaluate_batch(
                        m, pred[:, :mf], [int(r["frames"]) for r in rs],
                        ge.cpu().numpy(), st.cpu().numpy(), cal, em, es, tm, ts, device
                    )
                    for r, (metric, fr) in zip(rs, evaluated):
                        row = dict(
                            panel_index=int(r["panel_index"]), motion_id=r["motion_id"], category=r["category"],
                            seed_slot=slot, condition_mode="teacher_conditioned" if cond == "teacher" else "text_prior",
                            model=tag, CFG=1.0, **metric
                        )
                        per_motion_rows.append(row)
                        dest = pools.setdefault(cond, {})
                        cs = fr["contact_state"]
                        tc = fr["transition_class"]
                        vf = fr["valid_frame"]
                        vv = fr["valid_velocity"] & vf
                        air = vf & (cs == 0)
                        con = vf & (cs > 0)
                        flt = vf & ((cs == 1) | (cs == 2))
                        oth = vf & ~((cs == 1) | (cs == 2))
                        for k, arr in {
                            "air_height_m": fr["height_m"][air],
                            "contact_height_m": fr["height_m"][con],
                            "flat_pitch_rad": fr["pitch_residual_rad"][flt],
                            "other_pitch_rad": fr["pitch_residual_rad"][oth],
                            "stick_vx_m_s": fr["velocity_xz_m_s"][..., 0][vv & (tc == T.STICK)],
                            "stick_vz_m_s": fr["velocity_xz_m_s"][..., 1][vv & (tc == T.STICK)],
                            "stick_speed_cm_s": fr["velocity_speed_cm_s"][vv & (tc == T.STICK)],
                            "slide_vx_m_s": fr["velocity_xz_m_s"][..., 0][vv & (tc == T.SLIDE)],
                            "slide_vz_m_s": fr["velocity_xz_m_s"][..., 1][vv & (tc == T.SLIDE)],
                            "free_vx_m_s": fr["velocity_xz_m_s"][..., 0][vv & (tc == FREE)],
                            "free_vz_m_s": fr["velocity_xz_m_s"][..., 1][vv & (tc == FREE)],
                        }.items():
                            dest.setdefault(k, []).append(arr.reshape(-1))
                    if save_visuals and cond == "teacher" and slot == 0:
                        vd = out_dir / f"visual_arrays_{tag}"
                        vd.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(
                            vd / f"group_{gi:02d}.npz", pred=pred, geometry=ge.cpu().numpy(),
                            states=st.cpu().numpy(), indices=ids, lengths=[int(r["frames"]) for r in rs]
                        )

    # Semantic metrics
    sem_res = {}
    for ctag, vals in embeddings.items():
        vals.sort(key=lambda x: (x[1], x[0]))
        sem_res[ctag] = {}
        for slot in range(2):
            v = [x for x in vals if x[1] == slot]
            mm = np.stack([x[2] for x in v])
            tt = np.stack([x[3] for x in v])
            dist = np.linalg.norm(tt[:, None, :] - mm[None, :, :], axis=-1)
            ranks = np.argsort(dist, axis=1)
            x = mm.astype(float)
            y = np.stack([w[2] for w in sorted(embeddings["recorded"], key=lambda w: w[0]) if w[1] == slot]).astype(float)
            xc, yc = x - x.mean(0), y - y.mean(0)
            fid = np.square(x.mean(0) - y.mean(0)).sum() + (np.square(xc).sum() + np.square(yc).sum()) / (len(x) - 1) - 2 * np.linalg.svd(xc @ yc.T, compute_uv=False).sum() / (len(x) - 1)
            sem_res[ctag][str(slot)] = {
                "matching_distance": float(np.diag(dist).mean()),
                "r_precision_top1": float(np.mean(ranks[:, 0] == np.arange(len(v)))),
                "clip_cosine": float(np.mean([x[4] for x in v])),
                "fid_to_recorded": float(max(0.0, fid)),
            }

    # Pool residual summaries against UNCHANGED target Gaussian (cal)
    pooled_stats = {}
    for cond, d in pools.items():
        arrays = {k: np.concatenate(v) for k, v in d.items()}
        if save_visuals:
            np.savez_compressed(out_dir / f"pooled_{tag}_{cond}.npz", **arrays)
        pooled_stats[cond] = {
            "air_height": resid_summary(arrays["air_height_m"], cal["air_height_mean"], cal["air_height_sd"]),
            "contact_height": resid_summary(arrays["contact_height_m"], 0.0, cal["contact_height_sd"]),
            "flat_pitch": resid_summary(arrays["flat_pitch_rad"], 0.0, cal["flat_pitch_sd"]),
            "other_pitch": resid_summary(arrays["other_pitch_rad"], 0.0, cal["other_pitch_sd"]),
            "stick_vx": resid_summary(arrays["stick_vx_m_s"], 0.0, cal["stick_speed_sd"]),
            "stick_vz": resid_summary(arrays["stick_vz_m_s"], 0.0, cal["stick_speed_sd"]),
            "slide_vx": resid_summary(arrays["slide_vx_m_s"], 0.0, cal["slide_speed_sd"]),
            "slide_vz": resid_summary(arrays["slide_vz_m_s"], 0.0, cal["slide_speed_sd"]),
            "free_vx": resid_summary(arrays["free_vx_m_s"], 0.0, cal["free_speed_sd"]),
            "free_vz": resid_summary(arrays["free_vz_m_s"], 0.0, cal["free_speed_sd"]),
            "stick_speed_cm_s": {
                "mean": float(arrays["stick_speed_cm_s"].mean()),
                "sd": float(arrays["stick_speed_cm_s"].std()),
                "exceed_2": float(np.mean(arrays["stick_speed_cm_s"] > 2.0)),
                "exceed_5": float(np.mean(arrays["stick_speed_cm_s"] > 5.0)),
                "exceed_10": float(np.mean(arrays["stick_speed_cm_s"] > 10.0)),
                "exceed_20": float(np.mean(arrays["stick_speed_cm_s"] > 20.0)),
                "rayleigh_ks": float(stats.kstest(arrays["stick_speed_cm_s"] / 100.0, "rayleigh", args=(0.0, cal["stick_speed_sd"])).statistic),
            },
        }

    # Motion-level averages & category breakdown
    motion_summary = {}
    for cond_mode in ("teacher_conditioned", "text_prior"):
        sub = [r for r in per_motion_rows if r["condition_mode"] == cond_mode]
        def avg_metric(getter):
            vals = [getter(r) for r in sub if getter(r) is not None]
            return float(np.mean(vals)) if vals else None
        motion_summary[cond_mode] = {
            "stick_speed_cm_s": avg_metric(lambda r: r["sticking_speed_cm_s"]["mean"]),
            "episode_disp_cm": avg_metric(lambda r: r["sticking_episode_net_displacement_cm"]["mean"]),
            "drift_cm_s": avg_metric(lambda r: r["low_frequency_foot_drift_cm_s"]),
            "jitter_cm": avg_metric(lambda r: r["high_frequency_foot_jitter_cm"]),
            "root_speed_m_s": avg_metric(lambda r: r["root_mean_speed_m_s"]),
            "root_travel_m": avg_metric(lambda r: r["root_path_length_m"]),
            "wb_vel_rms_m_s": avg_metric(lambda r: r["root_relative_joint_velocity_rms_m_s"]),
            "cancellation": avg_metric(lambda r: r["root_foot_cancellation"]),
            "physical_nll": avg_metric(lambda r: r["nll_per_valid_observation_nats"]["total"]),
            "by_category": {
                cat: {
                    "stick_speed_cm_s": float(np.mean([r["sticking_speed_cm_s"]["mean"] for r in sub if r["category"] == cat and r["sticking_speed_cm_s"]["mean"] is not None])),
                    "root_speed_m_s": float(np.mean([r["root_mean_speed_m_s"] for r in sub if r["category"] == cat])),
                    "physical_nll": float(np.mean([r["nll_per_valid_observation_nats"]["total"] for r in sub if r["category"] == cat])),
                }
                for cat in sorted({r["category"] for r in sub})
            },
        }

    return {
        "tag": tag,
        "checkpoint": str(ckpt_path) if ckpt_path else "P0",
        "semantic_metrics": sem_res,
        "pooled_residual_stats": pooled_stats,
        "motion_summary": motion_summary,
        "per_motion_rows": per_motion_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default="/disk4/jaehoon/additive_variance_training_20261218/J3")
    ap.add_argument("--out-dir", default="/disk4/jaehoon/additive_variance_training_20261218/eval")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = json.loads(T.PANEL.read_text())["items"]
    rows = T.select_panel(panel)
    ref = np.load(T.REF, allow_pickle=False)["normalized_motions"].astype(np.float32)
    em = torch.as_tensor(np.load(T.EM).astype(np.float32), device=device)
    es = torch.as_tensor(np.load(T.ES).astype(np.float32), device=device)
    tm = torch.as_tensor(np.load(T.DATA / "Mean.npy").astype(np.float32), device=device)
    ts = torch.as_tensor(np.load(T.DATA / "Std.npy").astype(np.float32), device=device)
    gm = json.loads(T.GMAN.read_text())

    posterior, _, _ = T.load_posterior(Path(gm["j3_checkpoint"]), Path(gm["corrected_p3_checkpoint"]), device)
    cal = T.scales(posterior)

    ae = AE_models["AE_Model"](input_width=67).to(device).eval().requires_grad_(False)
    ae.load_state_dict(torch.load(gm["autoencoder"], map_location="cpu", weights_only=False)["ae"])
    te, me, move, clip = build_evaluators(67, "t2m", 512, 512, 300, len(POS_enumerator), 512, 512, 1024, "/disk1/jaehoon/MARDM/checkpoints", device)
    for net in (te, me, move, clip):
        net.to(device).eval().requires_grad_(False)
    glove = GloVe("/home/sogang/jaehoon/MARDM/glove", "our_vab")

    # Dummy model for sample_conditions (only uses encode_text)
    m_tmp = physmard_manuscript(ae_dim=512, cond_mode="text", prediction="xstart", use_kl=False, contact_conditioning=True, contact_attention_mode="aligned_local").to(device)
    load_generator(m_tmp, T.BASE, Path(gm["generator_checkpoint"]), "ema")
    conds = T.sample_conditions(rows, ref, posterior, m_tmp, em, es, device)
    del m_tmp

    models_to_eval = [
        ("P0", None, True),
        ("Constant_J3", Path(gm["j3_checkpoint"]), True),
        ("PIDM_J3", Path("/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/checkpoint_001000.pt"), True),
        ("Additive_J3_step100", Path(args.train_dir) / "checkpoint_000100.pt", False),
        ("Additive_J3_step300", Path(args.train_dir) / "checkpoint_000300.pt", False),
        ("Additive_J3_step1000", Path(args.train_dir) / "checkpoint_001000.pt", True),
    ]

    all_summaries = {}
    for tag, ckpt, save_vis in models_to_eval:
        print(f"=== Evaluating {tag} ===", flush=True)
        res = eval_single_checkpoint(
            tag, ckpt, rows, panel, ref, conds, ae, te, me, move, clip, glove,
            em, es, tm, ts, cal, gm, device, out_dir, save_visuals=save_vis
        )
        per_m = res.pop("per_motion_rows")
        (out_dir / f"per_motion_{tag}.jsonl").write_text("\n".join(json.dumps(r) for r in per_m) + "\n")
        all_summaries[tag] = res

    (out_dir / "evaluation_summary.json").write_text(json.dumps(all_summaries, indent=2) + "\n")
    print(f"Saved {out_dir / 'evaluation_summary.json'}")


if __name__ == "__main__":
    main()
