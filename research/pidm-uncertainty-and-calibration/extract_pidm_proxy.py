"""Extract frame-level training_two_call_DDIM observations for PIDM-weighted J3."""
import argparse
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

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from train_physmard import load_generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        default="/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/checkpoint_001000.pt",
    )
    ap.add_argument(
        "--out",
        default="/disk4/jaehoon/pidm_timestep_recovery_20261218/pidm_proxy_frame_level.npz",
    )
    ap.add_argument(
        "--reference-jsonl",
        default="/disk4/jaehoon/pidm_timestep_recovery_20261218/evaluation/per_motion_results.jsonl",
    )
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(device)

    panel = json.loads(T.PANEL.read_text())["items"]
    rows = T.select_panel(panel)
    rz = np.load(T.REF, allow_pickle=False)
    ref = rz["normalized_motions"].astype(np.float32)

    em = torch.as_tensor(np.load(T.EM).astype(np.float32), device=device)
    es = torch.as_tensor(np.load(T.ES).astype(np.float32), device=device)
    tm = torch.as_tensor(np.load(T.DATA / "Mean.npy").astype(np.float32), device=device)
    ts = torch.as_tensor(np.load(T.DATA / "Std.npy").astype(np.float32), device=device)

    gm = json.loads(T.GMAN.read_text())
    p0 = Path(gm["generator_checkpoint"])
    old = Path(gm["j3_checkpoint"])
    p3 = Path(gm["corrected_p3_checkpoint"])
    aep = Path(gm["autoencoder"])

    posterior, _, _ = T.load_posterior(old, p3, device)
    cal = T.scales(posterior)

    m = physmard_manuscript(
        ae_dim=512,
        cond_mode="text",
        prediction="xstart",
        use_kl=False,
        contact_conditioning=True,
        contact_attention_mode="aligned_local",
    ).to(device)
    load_generator(m, T.BASE, p0, "ema")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["ema_trainable"], strict=False)
    del ck
    m.eval().requires_grad_(False)

    ae = AE_models["AE_Model"](input_width=67).to(device).eval().requires_grad_(False)
    ae.load_state_dict(torch.load(aep, map_location="cpu", weights_only=False)["ae"])

    conds = T.sample_conditions(rows, ref, posterior, m, em, es, device)
    groups = {}
    for r in rows:
        groups.setdefault(int(r["panel_index"]) // 8, []).append(r)

    # Load reference per_motion_results.jsonl for exact verification
    ref_lookup = {}
    if Path(args.reference_jsonl).exists():
        for line in Path(args.reference_jsonl).read_text().splitlines():
            d = json.loads(line)
            if d["source"] == "training_two_call_DDIM":
                ref_lookup[(d["panel_index"], d["seed_slot"], d["timestep"])] = d

    n_rec = len(rows) * 2 * len(T.TS)  # 64 * 2 * 7 = 896
    height_m = np.full((n_rec, 2, 196), np.nan, dtype=np.float32)
    pitch_rad = np.full((n_rec, 2, 196), np.nan, dtype=np.float32)
    pitch_residual_rad = np.full((n_rec, 2, 196), np.nan, dtype=np.float32)
    velocity_xz_m_s = np.full((n_rec, 2, 196, 2), np.nan, dtype=np.float32)
    velocity_speed_cm_s = np.full((n_rec, 2, 196), np.nan, dtype=np.float32)
    contact_state = np.full((n_rec, 2, 196), -1, dtype=np.int8)
    transition_class = np.full((n_rec, 2, 196), -1, dtype=np.int8)
    valid_frame = np.zeros((n_rec, 2, 196), dtype=bool)
    valid_velocity = np.zeros((n_rec, 2, 196), dtype=bool)

    panel_index_arr = np.zeros(n_rec, dtype=np.int32)
    seed_slot_arr = np.zeros(n_rec, dtype=np.int32)
    timestep_arr = np.zeros(n_rec, dtype=np.int32)
    n_frames_arr = np.zeros(n_rec, dtype=np.int32)
    motion_id_arr = []

    idx = 0
    max_stick_diff = 0.0
    with torch.no_grad():
        for gi, rs0 in sorted(groups.items()):
            rs = sorted(rs0, key=lambda r: len(r["tokens"]) + 2, reverse=True)
            ids = [int(r["panel_index"]) for r in rs]
            mf = max(int(r["frames"]) for r in rs)
            ge, st = T.stack_condition(ids, conds, "teacher")
            for slot in range(2):
                seed = int(panel[gi * 8]["paired_generation_seed"]) + slot * T.SEED_STRIDE
                gen = torch.Generator(device=device).manual_seed(seed + 41017)
                noise = torch.randn((len(rs), 49, 512), generator=gen, device=device)
                for t in T.TS:
                    pred = T.run_proxy(
                        m, ae, rs, conds, ref, t, noise, seed + 53001, em, es, tm, ts, device, cal
                    )
                    evaluated = T.evaluate_batch(
                        m,
                        pred[:, :mf],
                        [int(r["frames"]) for r in rs],
                        ge.cpu().numpy(),
                        st.cpu().numpy(),
                        cal,
                        em,
                        es,
                        tm,
                        ts,
                        device,
                    )
                    for r, (metric, fr) in zip(rs, evaluated):
                        n = int(r["frames"])
                        pidx = int(r["panel_index"])
                        height_m[idx, :, :n] = fr["height_m"]
                        pitch_rad[idx, :, :n] = fr["pitch_rad"]
                        pitch_residual_rad[idx, :, :n] = fr["pitch_residual_rad"]
                        velocity_xz_m_s[idx, :, :n] = fr["velocity_xz_m_s"]
                        velocity_speed_cm_s[idx, :, :n] = fr["velocity_speed_cm_s"]
                        contact_state[idx, :, :n] = fr["contact_state"]
                        transition_class[idx, :, :n] = fr["transition_class"]
                        valid_frame[idx, :, :n] = fr["valid_frame"]
                        valid_velocity[idx, :, :n] = fr["valid_velocity"]
                        panel_index_arr[idx] = pidx
                        seed_slot_arr[idx] = slot
                        timestep_arr[idx] = t
                        n_frames_arr[idx] = n
                        motion_id_arr.append(r["motion_id"])

                        if (pidx, slot, t) in ref_lookup:
                            ref_sp = ref_lookup[(pidx, slot, t)]["sticking_speed_cm_s"]["mean"]
                            cur_sp = metric["sticking_speed_cm_s"]["mean"]
                            if ref_sp is not None and cur_sp is not None:
                                max_stick_diff = max(max_stick_diff, abs(ref_sp - cur_sp))
                        idx += 1
            print(f"completed group {gi}", flush=True)

    assert idx == n_rec
    print(f"Max sticking speed diff vs reference jsonl: {max_stick_diff:.8e} cm/s")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        panel_index=panel_index_arr,
        seed_slot=seed_slot_arr,
        timestep=timestep_arr,
        n_frames=n_frames_arr,
        motion_id=np.array(motion_id_arr),
        height_m=height_m,
        pitch_rad=pitch_rad,
        pitch_residual_rad=pitch_residual_rad,
        velocity_xz_m_s=velocity_xz_m_s,
        velocity_speed_cm_s=velocity_speed_cm_s,
        contact_state=contact_state,
        transition_class=transition_class,
        valid_frame=valid_frame,
        valid_velocity=valid_velocity,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
