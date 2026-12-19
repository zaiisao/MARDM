"""Regression tests for stationary-contact recorded reference retrieval and artifact consistency."""

import json
import zipfile
from pathlib import Path
import numpy as np
import pytest
import torch

from utils.motion_process import recover_from_ric

ROOT = Path(__file__).resolve().parents[1]
DIAG_DIR = ROOT / "research" / "stationary-contact-diagnostic"
DATA_DIR = Path("/disk4/jaehoon/HumanML3D")
VAL_REF = Path("/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz")


def _import_diag():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_stationary", DIAG_DIR / "run_stationary_contact_diagnostic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_recorded_reference_provenance_and_guard():
    if not DATA_DIR.exists():
        pytest.skip("HumanML3D directory not available")
    mod = _import_diag()
    panel = json.loads((ROOT / "research/historical-physical-evaluation/dev_panel_256.json").read_text())["items"]
    em = np.load(ROOT / "utils/eval_mean_std/t2m/eval_mean.npy").astype(np.float32)[:67]
    es = np.load(ROOT / "utils/eval_mean_std/t2m/eval_std.npy").astype(np.float32)[:67]

    for panel_i, motion_id, _ in mod.TARGETS:
        target = panel[panel_i]
        assert target["motion_id"] == motion_id
        ref = mod.load_recorded_reference_motion(DATA_DIR, target, em, es)
        assert ref.shape == (int(target["frames"]), 67)
        if VAL_REF.exists():
            val_arr = np.load(VAL_REF, allow_pickle=False)["normalized_motions"][panel_i, : int(target["frames"])]
            assert np.max(np.abs(ref - val_arr)) < 1e-5

        # Guard must reject accidental reuse of generated array
        with pytest.raises(AssertionError):
            mod.load_recorded_reference_motion(DATA_DIR, target, em, es, generated_a=ref.copy())


def test_stationary_archive_consistency_and_no_duplicate_reference():
    npz_path = DIAG_DIR / "stationary_counterfactual_motions.npz"
    summary_path = DIAG_DIR / "sampling_and_motion_summary.json"
    if not npz_path.exists() or not summary_path.exists():
        pytest.skip("Stationary diagnostic outputs not present")

    arr = np.load(npz_path, allow_pickle=False)
    summary = json.loads(summary_path.read_text())["cases"]
    em = np.load(ROOT / "utils/eval_mean_std/t2m/eval_mean.npy").astype(np.float32)[:67]
    es = np.load(ROOT / "utils/eval_mean_std/t2m/eval_std.npy").astype(np.float32)[:67]

    assert list(arr["arms"])[-1] == "recorded_reference"
    assert len(summary) == len(arr["lengths"]) == 2

    for ci, (L, mid, case) in enumerate(zip(arr["lengths"], arr["motion_ids"], summary)):
        L = int(L)
        assert str(mid) == case["motion_id"]
        gen_a = arr["normalized_eval_motions"][ci, 0, :L]
        rec_ref = arr["normalized_eval_motions"][ci, 3, :L]
        # Recorded reference must NOT be identical to A_original_prior
        assert not np.allclose(gen_a, rec_ref, atol=1e-4, rtol=1e-4)

        # World joints must match recover_from_ric(unnormalized_eval_motion)
        phys_ref = torch.from_numpy(rec_ref * es[None] + em[None])
        w_expected = recover_from_ric(phys_ref, 22).numpy()
        w_saved = arr["world_joints"][ci, 3, :L]
        assert np.max(np.abs(w_expected - w_saved)) < 1e-4

        # Posterior contact probabilities should be valid distributions
        assert np.allclose(arr["fitted_j3_state_probabilities"][ci, 3, :, :L].sum(axis=-1), 1.0, atol=1e-4)

    vid_zip = DIAG_DIR / "stationary_contact_videos.zip"
    if vid_zip.exists():
        with zipfile.ZipFile(vid_zip) as zf:
            names = zf.namelist()
            assert len(names) >= 2
            assert all(zf.getinfo(n).file_size > 1024 for n in names)
