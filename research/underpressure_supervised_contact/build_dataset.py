"""Build synchronized 20 Hz subject-disjoint UnderPressure dataset cache from raw S1-S10 .pth files.

Coordinate conversion: UnderPressure Xsens MVNX is Z-up (meters).
HumanML3D / PhysMARD is Y-up right-handed. Proper rotation (det=+1): (x, y, z) -> (x, z, -y).

Saves compact cache to /disk3/jaehoon/underpressure_supervised_20261220/dataset_20hz.pt
and split/audit summary to research/underpressure_supervised_contact/split_manifest.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.geometry import foot_frame, flat_ankle_to_toe_angle, support_point_positions
from research.fixed_geometry_contact.models_abc import load_smpl_buffers

sys.path.append("/disk4/jaehoon/physmard_sensor_research/UnderPressure")
import anim
from data import TOPOLOGY, Subject

OUT_CKPT_DIR = Path("/disk3/jaehoon/underpressure_supervised_20261220")
EXP_DIR = ROOT / "research" / "underpressure_supervised_contact"

TRAIN_SUBJ = ("S1", "S2", "S3", "S4", "S5")
DEV_SUBJ = ("S6", "S7")
TEST_SUBJ = ("S8", "S9", "S10")
STRIDE = 5          # 100 Hz -> 20 Hz exact
WIN_LEN = 120       # 6.0 s windows at 20 Hz

L_ANK, L_TOE = TOPOLOGY.index("left_ankle"), TOPOLOGY.index("left_foot")
R_ANK, R_TOE = TOPOLOGY.index("right_ankle"), TOPOLOGY.index("right_foot")


def zup_to_yup(pos):
    """Proper rotation (det=+1): (x, y, z) -> (x, z, -y)."""
    return torch.stack([pos[..., 0], pos[..., 2], -pos[..., 1]], dim=-1)


def build_compat_mask(front, back, total_bw):
    """Build [T, 7] Boolean partial-supervision compatibility mask from measured sensor data.

    Categories:
      - Flat (front & back):         {1, 2}
      - Anterior-only (front & ~back): {3, 4, 5, 6}
      - Heel-only (~front & back):   {1, 2, 3, 4, 5, 6}  (no dedicated HEEL_ONLY state in PhysMARD)
      - Confident unloaded (bw<0.01): {0}
      - Ambiguous (~F & ~B & bw>=0.01): {0..6} (all 7 states)
    """
    T = front.shape[0]
    mask = torch.zeros(T, 7, dtype=torch.bool)
    cat = torch.zeros(T, dtype=torch.long)  # 0=unloaded, 1=flat, 2=anterior, 3=heel_only, 4=ambiguous
    flat = front & back
    ant = front & (~back)
    heel = (~front) & back
    unl = (~front) & (~back) & (total_bw < 0.01)
    amb = (~front) & (~back) & (total_bw >= 0.01)

    mask[flat, 1:3] = True; cat[flat] = 1
    mask[ant, 3:7] = True; cat[ant] = 2
    mask[heel, 1:7] = True; cat[heel] = 3
    mask[unl, 0] = True; cat[unl] = 0
    mask[amb, :] = True; cat[amb] = 4
    return mask, cat


def main():
    OUT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    smpl_mean, _, _, _ = load_smpl_buffers()

    splits = {"train": [], "dev": [], "test": []}
    manifest = {"splits": {"train": list(TRAIN_SUBJ), "dev": list(DEV_SUBJ), "test": list(TEST_SUBJ)},
                "framerate_hz": 20, "stride_from_100hz": STRIDE, "window_len": WIN_LEN,
                "subjects": {}}
    # Audit accumulators across all valid level-ground frames
    audit_h = {k: [] for k in range(5)}
    audit_p = {k: [] for k in range(5)}
    cat_counts = np.zeros(5, dtype=np.int64)
    cat_counts_level = np.zeros(5, dtype=np.int64)

    for subj_id in TRAIN_SUBJ + DEV_SUBJ + TEST_SUBJ:
        split = "train" if subj_id in TRAIN_SUBJ else ("dev" if subj_id in DEV_SUBJ else "test")
        subj = Subject.parse(subj_id)
        files = sorted(subj.preprocessed_files())
        n_win = 0
        s_cat = np.zeros(5, dtype=np.int64)
        for fp in files:
            seq_name = fp.stem
            is_stairs = "stairs" in seq_name.lower()
            d = torch.load(fp, map_location="cpu", weights_only=False)
            pos_z = anim.FK(d["angles"], d["skeleton"], d["trajectory"], TOPOLOGY)  # [F, 23, 3]
            pos = zup_to_yup(pos_z)[::STRIDE]  # [T, 23, 3] at 20 Hz
            contacts = d["contacts"][::STRIDE].bool()  # [T, 2(FB), 2(LR)]
            forces_lr = d["forces"][::STRIDE].sum(dim=-1)  # [T, 2(LR)] body-weight units
            T_full = len(pos)

            for start in range(0, T_full - WIN_LEN + 1, WIN_LEN):
                end = start + WIN_LEN
                for side_i, (ai, ti) in enumerate(((L_ANK, L_TOE), (R_ANK, R_TOE))):
                    ank = pos[start:end, ai].float()
                    toe = pos[start:end, ti].float()
                    if not torch.isfinite(ank).all() or not torch.isfinite(toe).all():
                        continue
                    diff = toe - ank
                    ln = diff.norm(dim=-1)
                    if (ln < 1e-4).any() or (diff[:, 1].abs() / ln.clamp_min(1e-6) > 0.99).any():
                        continue
                    front = contacts[start:end, 0, side_i]
                    back = contacts[start:end, 1, side_i]
                    bw = forces_lr[start:end, side_i].float()
                    mask, cat = build_compat_mask(front, back, bw)
                    splits[split].append({
                        "subject": subj_id,
                        "sequence": seq_name,
                        "is_stairs": is_stairs,
                        "side": side_i,
                        "ankle": ank,
                        "toe": toe,
                        "front": front,
                        "back": back,
                        "bw": bw,
                        "mask": mask,
                        "cat": cat,
                        "len": WIN_LEN,
                    })
                    n_win += 1
                    for k in range(5):
                        cnt = int((cat == k).sum().item())
                        s_cat[k] += cnt
                        cat_counts[k] += cnt
                        if not is_stairs:
                            cat_counts_level[k] += cnt
                    if (not is_stairs) and (len(audit_h[1]) < 40000):
                        with torch.no_grad():
                            g = smpl_mean[side_i:side_i + 1]
                            pts = support_point_positions(ank.unsqueeze(0), toe.unsqueeze(0), g)[0]  # [T, 3, 3]
                            _, _, _, pitch = foot_frame(ank.unsqueeze(0), toe.unsqueeze(0))
                            pit = (pitch[0, :, 0] - flat_ankle_to_toe_angle(g)[0]).numpy()
                            h_pad = pts[:, 1, 1].numpy()
                            cn = cat.numpy()
                            for k in range(5):
                                m_k = cn == k
                                if m_k.any():
                                    audit_h[k].append(h_pad[m_k])
                                    audit_p[k].append(pit[m_k])
        manifest["subjects"][subj_id] = {
            "split": split, "n_foot_windows": n_win, "cat_counts": s_cat.tolist(),
        }
        print(f"[{subj_id} / {split:5s}] windows={n_win:4d} | "
              f"unl={s_cat[0]/max(s_cat.sum(),1)*100:.1f}% flat={s_cat[1]/max(s_cat.sum(),1)*100:.1f}% "
              f"ant={s_cat[2]/max(s_cat.sum(),1)*100:.1f}% heel={s_cat[3]/max(s_cat.sum(),1)*100:.1f}% "
              f"amb={s_cat[4]/max(s_cat.sum(),1)*100:.1f}%", flush=True)

    cat_names = ["unloaded_conf", "flat", "anterior_only", "heel_only", "ambiguous"]
    audit_stats = {}
    for k, cname in enumerate(cat_names):
        hs = np.concatenate(audit_h[k]) if audit_h[k] else np.zeros(1)
        ps = np.concatenate(audit_p[k]) if audit_p[k] else np.zeros(1)
        audit_stats[cname] = {
            "count_all": int(cat_counts[k]),
            "frac_all": float(cat_counts[k] / max(cat_counts.sum(), 1)),
            "count_level": int(cat_counts_level[k]),
            "frac_level": float(cat_counts_level[k] / max(cat_counts_level.sum(), 1)),
            "pad_height_mean_m": float(hs.mean()),
            "pad_height_sd_m": float(hs.std()),
            "rel_pitch_mean_rad": float(ps.mean()),
            "rel_pitch_sd_rad": float(ps.std()),
        }
    manifest["annotation_audit"] = audit_stats
    manifest["n_windows"] = {k: len(v) for k, v in splits.items()}

    torch.save(splits, OUT_CKPT_DIR / "dataset_20hz.pt")
    (EXP_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\n=== LEVEL-GROUND ANNOTATION AUDIT ===")
    for cname, st in audit_stats.items():
        print(f"  {cname:15s}: {st['frac_level']*100:5.1f}% | h={st['pad_height_mean_m']*1000:+6.1f}±{st['pad_height_sd_m']*1000:5.1f} mm | "
              f"pitch={st['rel_pitch_mean_rad']:+.3f}±{st['rel_pitch_sd_rad']:.3f} rad")
    print(f"Saved {sum(len(v) for v in splits.values())} foot windows to {OUT_CKPT_DIR / 'dataset_20hz.pt'}")


if __name__ == "__main__":
    main()
