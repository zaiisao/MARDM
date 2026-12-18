"""Build matched 32-motion stratified panel with 263-dim recorded motions and external labels."""
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "transfer", ROOT / "research/physical-likelihood-transfer/run_transfer_diagnostic.py"
)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

from models.PhysMARD import physmard_manuscript
from train_physmard import load_generator

OUT_DIR = Path(__file__).resolve().parent
EXT_DIR = Path("/disk4/jaehoon/mdm_proxy_control_20261219")
MDM_VECS = Path("/disk1/jaehoon/motion-diffusion-model-dataset/HumanML3D/new_joint_vecs")


def main():
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    panel_all = json.loads(T.PANEL.read_text())["items"]
    rows_64 = T.select_panel(panel_all)

    # Stratified 32-motion selection across all 7 categories (4-5 per category)
    by_cat = {}
    for r in rows_64:
        by_cat.setdefault(r["category"], []).append(r)
    selected = []
    cats = sorted(by_cat.keys())
    # Take up to 5 from stationary (10 items -> 5), 5 from first 3 others, 4 from last 3 -> 32 total
    counts = {c: (5 if i < 4 else 4) for i, c in enumerate(cats)}
    for c in cats:
        items = sorted(by_cat[c], key=lambda x: int(x["panel_index"]))
        selected.extend(items[: counts[c]])
    selected.sort(key=lambda x: int(x["panel_index"]))
    assert len(selected) == 32

    rz = np.load(T.REF, allow_pickle=False)["normalized_motions"].astype(np.float32)
    em = np.load(T.EM).astype(np.float32)
    es = np.load(T.ES).astype(np.float32)
    tm = torch.as_tensor(np.load(T.DATA / "Mean.npy").astype(np.float32), device=device)
    ts = torch.as_tensor(np.load(T.DATA / "Std.npy").astype(np.float32), device=device)
    em_t = torch.as_tensor(em, device=device)
    es_t = torch.as_tensor(es, device=device)

    gm = json.loads(T.GMAN.read_text())
    posterior, _, _ = T.load_posterior(Path(gm["j3_checkpoint"]), Path(gm["corrected_p3_checkpoint"]), device)
    cal = T.scales(posterior)
    m_tmp = physmard_manuscript(
        ae_dim=512, cond_mode="text", prediction="xstart", use_kl=False,
        contact_conditioning=True, contact_attention_mode="aligned_local",
    ).to(device)
    load_generator(m_tmp, T.BASE, Path(gm["generator_checkpoint"]), "ema")
    conds = T.sample_conditions(selected, rz, posterior, m_tmp, em_t, es_t, device)
    del m_tmp

    motion_263 = np.zeros((32, 196, 263), dtype=np.float32)
    motion_eval67 = np.zeros((32, 196, 67), dtype=np.float32)
    teacher_geom = np.zeros((32, 12), dtype=np.float32)
    teacher_states = np.zeros((32, 2, 196), dtype=np.int64)
    lengths = np.zeros(32, dtype=np.int64)
    panel_indices = np.zeros(32, dtype=np.int64)
    seeds = np.zeros(32, dtype=np.int64)

    max_crop_err = 0.0
    panel_meta = []
    for i, r in enumerate(selected):
        pidx = int(r["panel_index"])
        n = int(r["frames"])
        arr263 = np.load(MDM_VECS / f"{r['motion_id']}.npy").astype(np.float32)
        phys_ref = rz[pidx, :n] * es + em
        best_s, best_err = 0, float("inf")
        for s in range(max(1, arr263.shape[0] - n + 1)):
            err = float(np.max(np.abs(arr263[s : s + n, :67] - phys_ref)))
            if err < best_err:
                best_err = err
                best_s = s
        assert best_err < 1e-4, f"Crop mismatch for {r['motion_id']}: {best_err}"
        max_crop_err = max(max_crop_err, best_err)

        motion_263[i, :n] = arr263[best_s : best_s + n]
        motion_eval67[i, :n] = rz[pidx, :n]
        teacher_geom[i] = conds[pidx]["teacher_geometry"].cpu().numpy()[0]
        teacher_states[i, :, :n] = conds[pidx]["teacher_states"].cpu().numpy()[0, :, :n]
        if n < 196:
            teacher_states[i, :, n:] = teacher_states[i, :, n - 1 : n]
        lengths[i] = n
        panel_indices[i] = pidx
        seeds[i] = int(r["paired_generation_seed"])
        panel_meta.append({
            "idx_32": i,
            "panel_index": pidx,
            "motion_id": r["motion_id"],
            "category": r["category"],
            "frames": n,
            "caption": r["caption"],
            "paired_generation_seed": int(r["paired_generation_seed"]),
            "crop_start": best_s,
            "crop_max_err": best_err,
        })

    print(f"Built 32-motion matched panel: max_crop_err={max_crop_err:.3e}")
    (OUT_DIR / "panel_32.json").write_text(json.dumps({"cal_J3_common": cal, "motions": panel_meta}, indent=2) + "\n")
    np.savez_compressed(
        EXT_DIR / "matched_panel_32.npz",
        motion_263=motion_263,
        motion_eval67=motion_eval67,
        teacher_geom=teacher_geom,
        teacher_states=teacher_states,
        lengths=lengths,
        panel_indices=panel_indices,
        seeds=seeds,
    )
    print(f"Saved {EXT_DIR / 'matched_panel_32.npz'}")


if __name__ == "__main__":
    main()
