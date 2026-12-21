"""Build a weights-only bundle from verified inputs. Never restores optimizer state."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from physmard_direct_profile import ARTIFACTS, PROFILE, load_profile, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_suffix(".partial").exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        model, ae, teacher, deployment = load_profile(device="cpu")
    bundle = dict(identity="physics_ready_direct_armc", generator=model.state_dict(),
                  autoencoder=ae.state_dict(), teacher=teacher.state_dict(),
                  deployment=deployment.state_dict())
    tmp = output.with_suffix(".partial")
    with open(tmp, "xb") as f:
        torch.save(bundle, f)
    os.rename(tmp, output)
    manifest = dict(path=str(output), bytes=output.stat().st_size, sha256=sha256(output),
                    profile_sha256=sha256(PROFILE), sources={
                        k:dict(path=p, key=key, sha256=h) for k,(p,key,h) in ARTIFACTS.items()},
                    contents=list(bundle), optimizer=False,
                    active_generator_parameters="all non-CLIP except bypassed MAR contact attention and state adapter; geometry attention retained",
                    inactive_parameters="clip_model and MAR contact attention/state adapter; AE and Arm C frozen")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
