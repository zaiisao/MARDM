"""Evaluate one continuation EMA with the repository's canonical MARDM evaluator."""
import argparse, json, os, random, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

# Reuse the evaluator-only packages without shadowing PhysMARD's CUDA-enabled torch.
sys.path.append('/disk3/anaconda3/envs/yoon_sd/lib/python3.10/site-packages')

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from utils.datasets import Text2MotionDataset, collate_fn
from utils.evaluators import Evaluators
from utils.eval_utils import evaluation_mardm
from utils.motion_process import recover_from_ric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--motion-out', type=Path)
    ap.add_argument('--contact-plan-states', type=Path,
                    help='optional saved [256,2,196] schedules; prior sampling still runs to preserve its RNG consumption')
    ap.add_argument('--weights', choices=('ema', 'raw'), default='ema',
                    help='select the saved EMA generator (default) or raw generator weights')
    ap.add_argument('--temporal-arm', choices=('A','B','C'),
                    help='attach the matched temporal adapter for a temporal continuation checkpoint')
    ap.add_argument('--seed', type=int, default=58021)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # The repository evaluator resolves GloVe and evaluator checkpoints from cwd.
    os.chdir('/home/sogang/jaehoon/MARDM')
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = torch.device(a.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)

    data = Path('/disk4/jaehoon/HumanML3D')
    normalizer = data
    mean = np.load(normalizer / 'Mean.npy').astype('float32')
    std = np.load(normalizer / 'Std.npy').astype('float32')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy').astype('float32')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy').astype('float32')
    ds = Text2MotionDataset(eval_mean, eval_std, str(data / 'test.txt'), 't2m',
                            str(data / 'new_joint_vecs'), str(data / 'texts'), 4, 196, 20,
                            evaluation=True)
    # Stratify over the length-sorted test set; 256 rows gives eight full evaluator batches.
    indices = np.linspace(0, len(ds) - 1, 256, dtype=int).tolist()
    # Keep the concrete dataset visible: evaluation_mardm calls its transform methods.
    loader = DataLoader(ds, batch_size=32, sampler=indices,
                        num_workers=0, drop_last=True, collate_fn=collate_fn)

    ae = AE_models['AE_Model'](input_width=67)
    ae_ck = torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',
                       map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True)
    ae.to(device).eval()
    prior = ContactModel()
    prior.load_state_dict(torch.load('/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt',
                                     map_location='cpu', weights_only=True)['state_dict'], strict=True)
    prior.to(device).eval()
    if a.contact_plan_states:
        with np.load(a.contact_plan_states, allow_pickle=False) as plans_file:
            contact_plan_states = np.asarray(plans_file['states'], dtype=np.int64)
        if contact_plan_states.shape != (256, 2, 196):
            raise ValueError(f'expected [256,2,196] contact states, got {contact_plan_states.shape}')
        original_sample_prior = prior.sample_prior
        batch_offset = [0]
        def sample_prior_with_saved_states(text, lengths, frames):
            geometry, _ = original_sample_prior(text, lengths, frames)
            start, stop = batch_offset[0], batch_offset[0] + len(lengths)
            states = contact_plan_states[start:stop, :, :frames]
            if len(states) != len(lengths):
                raise RuntimeError('contact-plan panel exhausted before evaluation completed')
            batch_offset[0] = stop
            return geometry, torch.as_tensor(states, device=text.device, dtype=torch.long)
        prior.sample_prior = sample_prior_with_saved_states
    model = MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width, cond_mode='text',
                                          temporal_stride=ae.temporal_stride, contact_model=ContactModel())
    if a.temporal_arm:
        sys.path.insert(0, str(ROOT / 'research/temporal-denoiser-c2'))
        from temporal_adapter import make_adapter
        model.DiffMLPs.net.temporal_adapter = make_adapter(
            a.temporal_arm, model.DiffMLPs.net.model_channels)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    weights_key = 'ema_mardm' if a.weights == 'ema' else 'mardm'
    missing, unexpected = model.load_state_dict(ck[weights_key], strict=False)
    allowed = ('clip_model.',) + (('DiffMLPs.net.temporal_adapter.',) if int(ck['total_it']) == 2000 else ())
    assert not unexpected and all(k.startswith(allowed) for k in missing), (missing, unexpected)
    model.to(device).eval()
    evaluator = Evaluators('t2m', device=device)
    motion_batches = []
    def pad_frames(x, axis, target=196):
        current = x.shape[axis]
        if current >= target:
            slices = [slice(None)] * x.ndim; slices[axis] = slice(0, target)
            return x[tuple(slices)]
        pads = [(0, 0)] * x.ndim; pads[axis] = (0, target - current)
        return np.pad(x, pads, mode='edge')
    def capture_motion(native_ric, geometry, contact_states, lengths, text_features, gt_pose, captions):
        pred_world = recover_from_ric(torch.as_tensor(native_ric, dtype=torch.float32), 22).numpy()
        gt_native = gt_pose.detach().cpu().numpy() * eval_std + eval_mean
        gt_world = recover_from_ric(torch.as_tensor(gt_native, dtype=torch.float32), 22).numpy()
        pred_world = pad_frames(pred_world, 1)
        gt_world = pad_frames(gt_world, 1)
        state_array = contact_states.detach().cpu().numpy()
        state_array = pad_frames(state_array, 2)
        motion_batches.append(dict(world=pred_world, gt_world=gt_world,
            states=state_array, geometry=geometry.detach().cpu().numpy(),
            lengths=lengths.detach().cpu().numpy(), text_features=text_features.detach().cpu().numpy(),
            captions=np.asarray(captions, dtype='U')))
    with torch.no_grad():
        result = evaluation_mardm(str(a.checkpoint), loader, model, ae, None, ck['total_it'],
                                  best_fid=1000, best_div=0, best_top1=0, best_top2=0,
                                  best_top3=0, best_matching=100, eval_wrapper=evaluator,
                                  device=device, clip_score_old=-1, time_steps=18, cond_scale=1.0,
                                  temperature=1.0, cal_mm=False, train_mean=mean, train_std=std,
                                  draw=False, deployment_prior=prior,
                                  generated_motion_callback=capture_motion if a.motion_out else None)
    names = ['fid', 'diversity', 'r_precision_top1', 'r_precision_top2', 'r_precision_top3',
             'matching_score', 'multimodality', 'clip_score']
    out = dict(step=int(ck['total_it']), weights=a.weights, seed=a.seed, panel='256 length-stratified test motions',
               cfg=1.0, mar_iterations=18, ddpm_steps=50, values=dict(zip(names, map(float, result[:8]))))
    if a.motion_out:
        a.motion_out.parent.mkdir(parents=True, exist_ok=True)
        panel = {key: np.concatenate([batch[key] for batch in motion_batches], axis=0)
                 for key in motion_batches[0]}
        if len(panel['world']) != 256:
            raise RuntimeError(f'expected the fixed 256-motion panel, captured {len(panel["world"])}')
        np.savez_compressed(a.motion_out, **panel)
        out['motion_panel'] = str(a.motion_out)
    if a.contact_plan_states and batch_offset[0] != 256:
        raise RuntimeError(f'contact-plan panel consumed {batch_offset[0]} of 256 rows')
    a.out.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
