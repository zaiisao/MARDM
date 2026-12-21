"""Fingerprint the shared native/paired example index schedule."""
import hashlib
import numpy as np
from research.direct_only_contact_conditioning_training.train import CONFIG,SOURCE_HERE,HERE,dump
from research.direct_denoiser_contact_conditioning.train import CONFIG as ORIGINAL
import json

def main():
    assert CONFIG==ORIGINAL
    m=json.loads((SOURCE_HERE/'training_manifest.json').read_text())
    n=m['native_pool_pairs'];p=m['paired_pool'];rng=np.random.default_rng(CONFIG['seed'])
    h=hashlib.sha256()
    def draw(size,high):h.update(rng.integers(high,size=size).astype('<i8').tobytes())
    for _ in range(8):draw(CONFIG['native_batch'],n);draw(CONFIG['pair_batch'],p)
    for _ in range(CONFIG['updates']):draw(CONFIG['native_batch'],n);draw(CONFIG['pair_batch'],p)
    dump(HERE/'sampling_order.json',dict(sha256=h.hexdigest(),native_pool=n,paired_pool=p,
         seed=CONFIG['seed'],encoding='little-endian int64 indices, native then paired per draw',
         includes='8 calibration batches followed by 2000 update batches',configuration_matches_original=True))
if __name__=='__main__':main()
