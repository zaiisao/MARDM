# Canonical Reference Configurations

| Config Name | Role | Generator Checkpoint | AE Checkpoint | Posterior / Likelihood | Representation |
|---|---|---|---|---|---|
| **Native MARDM (`S2-B`)** | Historical negative control | `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar` | `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar` | `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/posterior_update_64.pt` | Native 67D RIC |
| **Corrected P0** | Verified conditioning recovery | `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt` (`aligned_local`) | `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar` | `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/posterior_update_64.pt` | Native 67D RIC |
| **Corrected J3** | Verified joint-training reference | `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/J3/checkpoint_001000.pt` (`aligned_local` + `ema_contact`) | `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar` | Embedded `saved['posterior']` | Native 67D RIC |
| **CAWD AE / MARDM (Optional)** | Experimental representation | `/disk4/jaehoon/cawd_mardm_baseline_20261219/cawd_mardm_step003000.pt` | `/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt` | Optional via `utils/cawd_adapter.py` | CAWD 67D ($\lambda=0.10$) |

## Notes
- **Disk safety:** `/disk4` is at 100% capacity (`0` bytes free). Write new checkpoints/artifacts to `/disk3` (`66 GB` free) or `/disk1` (`62 GB` free).
- **TE-07 policy:** Do not duplicate production likelihood, masking, or contact-inference code in ad-hoc scripts. Always import canonical helpers from `models/`, `utils/`, and `physmard_contract.py`.
