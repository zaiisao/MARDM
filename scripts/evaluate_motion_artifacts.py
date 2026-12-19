"""Evaluate aligned motion artifacts without generating new motions or training."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from utils.motion_process import recover_from_ric
from utils.physmard_metrics import evaluate_basic_motion
from utils.historical_motion_metrics import cancellation_and_geometry
from utils.calibration_metrics import eval_expected_nll_and_calib
from utils.eval_utils import (calculate_activation_statistics, calculate_frechet_distance,
                              calculate_R_precision, calculate_matching_score, calculate_diversity)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motions', required=True, help='NPZ with raw RIC motions [B,F,67] and lengths')
    p.add_argument('--out', required=True)
    p.add_argument('--reference-embeddings', help='NPZ with text and motion embeddings on the same ordered panel')
    p.add_argument('--generated-embeddings', help='NPZ with text and motion embeddings')
    p.add_argument('--calibration', help='NPZ with residual, predicted_residual, covariance, observation_covariance, noise_draws')
    a = p.parse_args()
    z = np.load(a.motions, allow_pickle=False)
    raw, lengths = z['raw_ric'], z['lengths']
    if raw.ndim != 3 or raw.shape[-1] != 67 or len(lengths) != len(raw):
        raise ValueError('invalid motion panel')
    joints = recover_from_ric(torch.from_numpy(raw).float(), 22)
    basic = evaluate_basic_motion(joints, lengths)
    geometry = cancellation_and_geometry(raw, [{'frames': int(v)} for v in lengths])
    def convert(x):
        if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, dict): return {str(k): convert(v) for k,v in x.items()}
        if isinstance(x, list): return [convert(v) for v in x]
        return x
    result = {'physical': convert(basic), 'geometry_per_sequence': geometry}
    if bool(a.reference_embeddings) != bool(a.generated_embeddings):
        raise ValueError('both embedding panels are required')
    if a.reference_embeddings:
        ref = np.load(a.reference_embeddings, allow_pickle=False)
        gen = np.load(a.generated_embeddings, allow_pickle=False)
        if len(ref['motion']) != len(raw) or len(gen['motion']) != len(raw):
            raise ValueError('embedding panel size mismatch')
        if 'ids' not in z or 'ids' not in ref or 'ids' not in gen or not (
                np.array_equal(z['ids'], ref['ids']) and np.array_equal(z['ids'], gen['ids'])):
            raise ValueError('semantic panels require identical ordered ids')
        mu1, cov1 = calculate_activation_statistics(ref['motion'])
        mu2, cov2 = calculate_activation_statistics(gen['motion'])
        result['semantic'] = {'fid': float(calculate_frechet_distance(mu1, cov1, mu2, cov2)),
            'matching': float(calculate_matching_score(gen['text'], gen['motion'], sum_all=True) / len(raw)),
            'r_precision_counts': convert(calculate_R_precision(gen['text'], gen['motion'], top_k=3, sum_all=True))}
        if len(raw) > 1:
            state = np.random.get_state()
            try:
                np.random.seed(3407)
                result['semantic']['diversity'] = float(calculate_diversity(gen['motion'], min(300, len(raw)-1)))
            finally:
                np.random.set_state(state)
        if 'clip_text' in gen and 'clip_motion' in gen:
            result['semantic']['clip_alignment'] = float(np.sum(gen['clip_text'] * gen['clip_motion'], axis=-1).mean())
    if a.calibration:
        c = np.load(a.calibration, allow_pickle=False)
        d = c['residual'].shape[-1]
        if d not in (1, 2):
            raise ValueError('historical coverage thresholds support dimensions 1 and 2')
        out = eval_expected_nll_and_calib(c['residual'], c['predicted_residual'],
            lambda x: x, c['covariance'], c['observation_covariance'], d, c['noise_draws'])
        result['calibration'] = convert({k: np.nanmean(v) if np.isfinite(v).any() else None for k,v in out.items()})
    Path(a.out).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
