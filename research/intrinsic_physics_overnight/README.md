# Intrinsic Motion67 physics training

Run `run.py` from the worktree root with the CUDA PyTorch 2.7.1 environment and `PYTHONPATH=/disk3/anaconda3/envs/yoon_sd/lib/python3.10/site-packages:$PYTHONPATH` so the existing OpenAI CLIP package is visible to `/disk1/jaehoon/sa3env/bin/python`. The intrinsic AE checkpoint is resolved from `INTRINSIC_AE_CHECKPOINT`; the 10k file is verified against `research/motion67_ae/results/intrinsic/artifact_sha256.txt` before launch. Per-example terminal statistics are applied at each true valid length before code padding.

`preflight.py` checks the frozen AE hash, representation round trip, fixed skeleton, root/foot separation, exact component parity between the native-RIC and constrained-world physical likelihoods, and a nonzero gradient through the frozen decoder. Its observed single-clip representation path is about 47 ms before diffusion.

`run.py` preserves the historical direct-z0 DDPM training and objective setup while replacing native AE latents with the intrinsic AE latents. The physical likelihood sees constrained world joints from `candidate.world`; it never consumes intrinsic codes as RIC. Separate `--c 0`, `.0001`, `.001`, and `.01` processes are initialized from seed 3407 and use per-step matched RNG.
