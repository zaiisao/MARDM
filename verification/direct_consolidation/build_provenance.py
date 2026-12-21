"""Inventory local Git history without GitHub compare truncation."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("/disk1/jaehoon/physmard_physics_ready_direct_20261221/history")
META = Path(__file__).parent
BASE = "1ec24606a8c73ee26668e3579d4abd62dc4bea07"
PIN = {
    "research/direct-only-contact-conditioning-training":"ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6",
    "research/component-repair-loop":"d7d6740646c238e3e110ef56144b8ce6ff4238a8",
    "research/full-dataset-frozen-likelihood":"712f9bb8c053a7edd73d79a1468f4cd1a0601f47",
    "research/contact-prior-corrected-diagnostics":"41cd76acbae92840346530ec8a98b5ac6915388f",
    "research/direct-denoiser-contact-conditioning":"726b9e148f8be51acba89628be86b6f7aed54f95",
    "research/full-dataset-contact-diffusion-recovery":"b8e4a102faadbfbad01c03f8965f073d996738ef",
    "research/physical-likelihood-continuation":"1194c311e11fac3a9eb388c1e2129ef3c267956d",
    "research/component-validation-pipeline":"39bb717f3a46f1802bde1fcc32426ed625b3b557",
    "research/velocity-gated-physics-training":"4fecf570a973b4dfa7ce1cd1a459ef7fe29fa4a5",
}
DECISIONS = {
    "research/fixed-geometry-contact":("port","Fixed side-specific SMPL mean geometry","strict Arm C load"),
    "research/region-balanced-contact-training":("archive","Region-factorized prior is retained for frozen Arm C; broader balancing not promoted","frozen checkpoint parity"),
    "research/full-dataset-contact-training":("superseded","Unfrozen likelihood fitting superseded by frozen Arm C","historical reports"),
    "research/underpressure-supervised-contact":("archive","Independent binary-loading evidence; no supervised model promotion","historical reports"),
    "research/contact-posterior-acceptance":("archive","Conditional posterior validation retained with limitations","historical reports"),
    "research/contact-prior-corrected-diagnostics":("archive","Corrected prior diagnostics retained without replacing the prior","historical reports"),
    "research/contact-prior-targeted-validation":("archive","Prior validation evidence retained","historical reports"),
    "research/final-armc-posterior-validation":("archive","Scoped posterior validation retained","historical reports"),
    "research/likelihood-calibration-validation":("reject","Alternative calibration did not satisfy promotion criteria","historical reports"),
    "research/physical-likelihood-repair":("reject","Alternative observation factors not promoted","historical reports"),
    "research/direct-only-contact-conditioning-training":("port","Direct projection and bypass policy; fixed missing s in VLB/proxy","direct contract, parity"),
    "research/direct-denoiser-contact-conditioning":("archive","Dual pathway retained as legacy; user selected direct-only","legacy regression"),
    "research/direct-only-contact-conditioning":("superseded","Zero-shot bypass replaced by trained direct projection","archived report"),
    "research/full-dataset-frozen-likelihood":("port","Frozen Arm C scales and fixed geometry","strict checkpoint, parity"),
    "research/full-dataset-contact-diffusion-recovery":("port","EMA generator and native MSE initialization","strict checkpoint, parity"),
    "research/component-repair-loop":("optional","Scoped fixes and diagnostics only; rejected candidates excluded","legacy regression"),
    "research/component-validation-pipeline":("archive","Validation evidence retained; no new model promotion","historical reports"),
    "research/velocity-gated-physics-training":("reject","Gating not established as general solution","historical report"),
    "research/physical-likelihood-continuation":("reject","Motion suppression and incomplete transfer","historical report"),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    OUT.mkdir(exist_ok=True)
    refs = git("for-each-ref", "--format=%(refname:short) %(objectname) %(committerdate:short)",
               "refs/remotes/origin/research").decode().splitlines()
    tips = {}
    for row in refs:
        ref, sha, date = row.split()
        name = ref[len("origin/"):]
        if date >= "2026-12-20" and name != "research/physmard-consolidated":
            tips[name] = sha
    observed = dict(tips)
    tips.update(PIN)
    inventory, commits = [], {}
    for name, tip in sorted(tips.items()):
        merge = git("merge-base", BASE, tip).decode().strip()
        decision, reason, tests = DECISIONS.get(name, ("archive", "Historical experiment; canonical behavior retained", "historical reports and frozen regression"))
        stem = name.replace("/", "__")
        for label, a, b in (("base", BASE, tip), ("merge_base", merge, tip)):
            with gzip.open(OUT / (stem + "." + label + ".diff.gz"), "wb", compresslevel=6) as f:
                f.write(git("diff", "--no-ext-diff", "--no-renames", a, b))
        log = git("log", "--format=%H%x09%P%x09%s", merge + ".." + tip).decode()
        full = git("log", "--format=fuller", "--name-status", "--no-renames", merge + ".." + tip)
        with gzip.open(OUT / (stem + ".log.gz"), "wb", compresslevel=6) as f:
            f.write(full)
        for line in log.splitlines():
            sha, parents, subject = line.split("\t", 2)
            files = sorted(set(git("diff-tree", "-m", "--root", "--no-commit-id", "--name-only", "-r", sha).decode().splitlines()))
            entry = commits.setdefault(sha, dict(sha=sha, parents=parents.split(), subject=subject,
                                                 files=files, branches=[]))
            entry["branches"].append(dict(branch=name, disposition=decision, reason=reason, verification=tests))
        inventory.append(dict(branch=name, pinned=tip, observed_ref=observed.get(name), ref_moved=observed.get(name) != tip, merge_base=merge,
                              disposition=decision, reason=reason, verification=tests, history_prefix=stem))
    (META / "branches.json").write_text(json.dumps(inventory, indent=2) + "\n")
    with gzip.open(META / "commits.jsonl.gz", "wt") as f:
        for key in sorted(commits):
            f.write(json.dumps(commits[key]) + "\n")
    files = []
    for p in sorted(OUT.iterdir()):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files.append(dict(path=str(p), bytes=p.stat().st_size, sha256=h.hexdigest()))
    (META / "history_artifacts.json").write_text(json.dumps(files, indent=2) + "\n")


if __name__ == "__main__":
    main()
