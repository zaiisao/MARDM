"""Canonical 256-motion HumanML3D quality evaluation for an arm checkpoint."""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from run import DATA, OUTPUT, PRIOR, load_runtime
from models.foot_contact import ContactModel
from utils.datasets import Text2MotionDataset, collate_fn
from utils.evaluators import Evaluators
from utils.eval_utils import evaluation_mardm
from utils.motion_process import recover_from_ric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('A', 'B', 'C', 'D'), required=True)
    ap.add_argument('--step', type=int, choices=(0, 2000), required=True)
    ap.add_argument('--capture-only', action='store_true', help='recreate the quality generation panel without recomputing metrics')
    args = ap.parse_args()
    seed = 58021
    os.chdir('/home/sogang/jaehoon/MARDM')  # repository GloVe assets are resolved relative to cwd
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    device = torch.device('cuda:0')

    model, ae, _, _ = load_runtime(args.arm, device)
    checkpoint = torch.load(OUTPUT / f'arm_{args.arm}' / f'checkpoint_{args.step:04d}.pt',
                            map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['trainable'], strict=False)
    model.eval()

    prior = ContactModel()
    prior.load_state_dict(torch.load(PRIOR, map_location='cpu', weights_only=True)['state_dict'], strict=True)
    prior.to(device).eval()
    mean = np.load(DATA / 'Mean.npy').astype(np.float32)
    std = np.load(DATA / 'Std.npy').astype(np.float32)
    eval_mean = np.load(Path(__file__).resolve().parents[2] / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(Path(__file__).resolve().parents[2] / 'utils/eval_mean_std/t2m/eval_std.npy')
    random.seed(seed)
    ds = Text2MotionDataset(eval_mean, eval_std, DATA / 'test.txt', 't2m', DATA / 'new_joint_vecs',
                            DATA / 'texts', 4, 196, 20, evaluation=True)
    indices = np.linspace(0, len(ds) - 1, 256, dtype=int).tolist()
    loader = DataLoader(ds, batch_size=32, sampler=indices, num_workers=0, drop_last=True,
                        collate_fn=collate_fn)
    evaluator = Evaluators('t2m', device=device)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    captured = []
    def pad_frames(array, axis, target=196):
        current = array.shape[axis]
        if current >= target:
            sl = [slice(None)] * array.ndim; sl[axis] = slice(0, target)
            return array[tuple(sl)]
        pads = [(0, 0)] * array.ndim; pads[axis] = (0, target - current)
        return np.pad(array, pads, mode='edge')
    def capture(native, geometry, states, lengths, text_features, gt_pose, captions):
        gt_native = gt_pose.detach().cpu().numpy() * eval_std + eval_mean
        captured.append({
            'world': pad_frames(recover_from_ric(torch.as_tensor(native, dtype=torch.float32), 22).numpy(), 1),
            'gt_world': pad_frames(recover_from_ric(torch.as_tensor(gt_native, dtype=torch.float32), 22).numpy(), 1),
            'states': pad_frames(states.detach().cpu().numpy(), 2), 'geometry': geometry.detach().cpu().numpy(),
            'lengths': lengths.detach().cpu().numpy(), 'text_features': text_features.detach().cpu().numpy(),
            'captions': np.asarray(captions, dtype='U'),
        })
    dest = OUTPUT / 'results' / 'quality' / f'arm_{args.arm}_step_{args.step:04d}.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if args.capture_only:
            for batch in loader:
                _, _, captions, _, pose, lengths, _ = batch
                lengths = lengths.to(device)
                text_features = model.encode_text(captions)
                geometry, states = prior.sample_prior(text_features, lengths, pose.shape[1])
                latent = model.generate(captions, lengths // 4, 18, 1.0, geometry=geometry,
                                        contact_states=states, temperature=1.0)
                decoded = ae.decode(latent)
                native = loader.dataset.inv_transform(decoded.detach().cpu().numpy(), mean, std)
                capture(native, geometry, states, lengths, text_features, pose, captions)
        else:
            result = evaluation_mardm(
                'four_arm_quality', loader, model, ae, None, args.step,
                best_fid=1000, best_div=0, best_top1=0, best_top2=0, best_top3=0,
                best_matching=100, eval_wrapper=evaluator, device=device, clip_score_old=-1,
                time_steps=18, cond_scale=1.0, temperature=1.0, cal_mm=False,
                train_mean=mean, train_std=std, draw=False, deployment_prior=prior,
                generated_motion_callback=capture,
            )
    if not args.capture_only:
        names = ('fid', 'diversity', 'r_precision_top1', 'r_precision_top2', 'r_precision_top3',
                 'matching_score', 'multimodality', 'clip_score')
        out = {'arm': args.arm, 'step': args.step, 'seed': seed, 'panel': '256 length-stratified test motions',
               'cfg': 1.0, 'mar_iterations': 18, 'ddpm_steps': 50,
               'values': dict(zip(names, map(float, result[:8])))}
        dest.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    panel = {key: np.concatenate([batch[key] for batch in captured], axis=0)
             for key in captured[0]}
    if len(panel['world']) != 256:
        raise RuntimeError(f'expected 256 panel motions, captured {len(panel["world"])}')
    np.savez_compressed(dest.with_suffix('.npz'), **panel)
    print(json.dumps(out if not args.capture_only else {'arm': args.arm, 'step': args.step,
                     'captured_motions': len(panel['world']), 'motion_panel': str(dest.with_suffix('.npz'))}, indent=2))


if __name__ == '__main__':
    main()
