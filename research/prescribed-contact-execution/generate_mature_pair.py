"""Inference-only prescribed-panel generation for the historical R/P pair."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research/prescribed-contact-execution'))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
import run_prescribed_contact as panel
CHECKPOINT_ROOT = Path('/disk2/janine/mardm_historical_optimizer_recovery_2k')
NORMALIZER = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
POSTERIOR_PATH = Path('/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt')
PRIOR_PATH = Path('/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt')
OUTPUT_ROOT = Path('/disk2/janine/mardm_prescribed_contact_physics_comparison')
EXPECTED_HASH = {
    'R': 'edcceb9acfe651519e6861017987a36260c0b2689b7f359372b5b2648e235787',
    'P': '0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1',
}
NORMALIZER_SHA256 = {
    'Mean.npy': 'b90becd7146f8e4fbc1ff31b5f42fef01de3242556886bb9a704a7ae922b006c',
    'Std.npy': '3a56040b9310af9fc575f6229c8b90be97013216d49ef6491fc3b481e6429704',
}
PLAN_MANIFEST_SHA256 = '6b2f626332bcf7fae32d0c6c56426c63e193fb1cbdd7160604c688166d88bf99'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checkpoint_path(arm):
    subdir = 'A_reconstruction' if arm == 'R' else 'B_physics'
    return CHECKPOINT_ROOT / subdir / 'step_2000.pt'


def load_historical_runtime(arm, weights, device):
    """Use the model definition and state-key contract from controlled_contact_generation.py."""
    ae = AE_models['AE_Model'](input_width=67)
    ae_ck = torch.load(str(AE_PATH), map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True)
    ae.eval().requires_grad_(False).to(device)

    posterior = ContactModel()
    posterior_ck = torch.load(str(POSTERIOR_PATH), map_location='cpu', weights_only=True)
    posterior.load_state_dict(posterior_ck['state_dict'], strict=True)
    posterior.eval().requires_grad_(False).to(device)

    # Historical single-conditioning MARDM definition. Do not use the later dual adapter.
    model = MARDM_models['MARDM-DDPM-XL'](
        ae_dim=ae.output_emb_width, cond_mode='text',
        temporal_stride=ae.temporal_stride, contact_model=posterior,
    ).to(device).eval()
    checkpoint = checkpoint_path(arm)
    actual_hash = sha256(checkpoint)
    if actual_hash != EXPECTED_HASH[arm]:
        raise RuntimeError(f'{arm} checkpoint hash mismatch: {actual_hash}')
    ck = torch.load(str(checkpoint), map_location='cpu', weights_only=False, mmap=True)
    if int(ck['total_it']) != 2000:
        raise RuntimeError(f'{arm} checkpoint is at update {ck["total_it"]}, expected 2000')
    state_key = {'raw': 'mardm', 'ema': 'ema_mardm'}[weights]
    missing, unexpected = model.load_state_dict(ck[state_key], strict=False)
    if unexpected or any(not name.startswith('clip_model.') for name in missing):
        raise RuntimeError(f'{arm}/{weights} checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    model.eval().requires_grad_(False)
    mean = np.load(NORMALIZER / 'Mean.npy').astype(np.float32)
    std = np.load(NORMALIZER / 'Std.npy').astype(np.float32)
    return model, ae, posterior, (mean, std), checkpoint, actual_hash


def generate(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing to substitute CPU inference')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    model, ae, posterior, stats, checkpoint, checkpoint_hash = load_historical_runtime(
        args.arm, args.weights, device
    )
    names = [args.plan] if args.plan else list(panel.PLANS)
    seeds = [args.seed] if args.seed else list(panel.SEEDS)
    seen_contact = {'count': 0}
    expected_states = {}

    def verify_condition(module, positional, keyword):
        states = keyword.get('contact_states')
        if states is None:
            raise RuntimeError('prescribed contact tensor did not reach MARDM.contact_condition')
        target = expected_states.get('value')
        if target is None or not torch.equal(states, target):
            raise RuntimeError('MARDM.contact_condition received a tensor different from the prescribed plan')
        seen_contact['count'] += 1

    # The historical sampler calls forward_with_CFG, which invokes this
    # conditioning method directly rather than model.forward. Intercept here
    # to verify the tensor actually used to build physical conditioning.
    original_contact_condition = model.contact_condition
    def checked_contact_condition(geometry, states, token_count):
        verify_condition(model, (), {'contact_states': states})
        return original_contact_condition(geometry, states, token_count)
    model.contact_condition = checked_contact_condition
    try:
        for name in names:
            caption, states = panel.expand(name)
            for seed in seeds:
                expected_states['value'] = torch.as_tensor(states[None], device=device, dtype=torch.long)
                destination = OUTPUT_ROOT / args.weights / 'step_2000' / f'arm_{args.arm}' / name
                destination.mkdir(parents=True, exist_ok=True)
                path = destination / f'seed_{seed}.npz'
                if path.exists():
                    with np.load(path, allow_pickle=False) as saved:
                        stored_plan = str(saved['plan'].item()) if 'plan' in saved.files else name
                        valid = (str(saved['checkpoint_sha256'].item()) == checkpoint_hash
                                 and str(saved['arm'].item()) == args.arm
                                 and str(saved['weights'].item()) == args.weights
                                 and int(saved['seed'].item()) == seed
                                 and stored_plan == name
                                 and np.array_equal(saved['states'], states))
                    if not valid:
                        raise RuntimeError(f'Existing output does not match this checkpoint/plan: {path}')
                    print(json.dumps({'arm':args.arm,'weights':args.weights,'plan':name,'seed':seed,
                                      'reused':str(path),'checkpoint_sha256':checkpoint_hash}),flush=True)
                    continue
                before = seen_contact['count']
                result = panel.generate_one(model, ae, posterior, name, seed, device, stats)
                if seen_contact['count'] == before:
                    raise RuntimeError(f'no model forward observed prescribed states for {name}/{seed}')
                result.update({
                    'caption': np.asarray(caption, dtype='U'),
                    'seed': np.asarray(seed, dtype=np.int64),
                    'arm': np.asarray(args.arm, dtype='U'),
                    'weights': np.asarray(args.weights, dtype='U'),
                    'plan': np.asarray(name, dtype='U'),
                    'length': np.asarray(len(states[0]), dtype=np.int64),
                    'fps': np.asarray(20, dtype=np.int64),
                    'checkpoint_sha256': np.asarray(checkpoint_hash, dtype='U'),
                    'normalizer_mean_sha256': np.asarray(NORMALIZER_SHA256['Mean.npy'], dtype='U'),
                    'normalizer_std_sha256': np.asarray(NORMALIZER_SHA256['Std.npy'], dtype='U'),
                    'plan_manifest_sha256': np.asarray(PLAN_MANIFEST_SHA256, dtype='U'),
                })
                temporary = path.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, **result)
                temporary.replace(path)
                print(json.dumps({
                    'arm': args.arm, 'weights': args.weights, 'plan': name, 'seed': seed,
                    'checkpoint_sha256': checkpoint_hash, 'output': str(path),
                    'contact_forward_calls': seen_contact['count'] - before,
                    'device': torch.cuda.get_device_name(device),
                }), flush=True)
    finally:
        model.contact_condition = original_contact_condition


def write_manifest():
    manifest = {
        'labels': {
            'R': 'A_reconstruction / reconstruction-only',
            'P': 'B_physics / reconstruction plus physical likelihood',
        },
        'checkpoint_root': str(CHECKPOINT_ROOT),
        'checkpoints': {
            arm: {'path': str(checkpoint_path(arm)), 'sha256': EXPECTED_HASH[arm],
                  'total_it': 2000, 'weight_keys': ['mardm', 'ema_mardm']}
            for arm in ('R', 'P')
        },
        'training_config_paths': {
            'R': str(CHECKPOINT_ROOT / 'A_reconstruction/config.json'),
            'P': str(CHECKPOINT_ROOT / 'B_physics/config.json'),
        },
        'training_config_sha256': {
            'R': 'b0ade43479dbcff6d9fe5ca3016cdb54b29a200c0d4c19a7be3cb2b666e28557',
            'P': 'df71f4f041c2626a0e349aefde39d721be0fa4f739a17c2e19c25564a1165241',
        },
        'source_revisions': {
            'mature_continuation': 'b78a137',
            'prescribed_contact_evaluator': '0390662',
            'physical_likelihood_definition': 'models/physical_likelihood.py at the mature continuation source revision',
        },
        'training_config_differences': ['c_pidm (0 vs 0.0003890523122530724)', 'device assignment'],
        'shared_initialization_sha256': '8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec',
        'conditioning': 'single direct physical conditioning; contact_conditioning=False; no dual adapter',
        'prediction': 'xstart',
        'physical_likelihood_active_in_P': ['grounded contact height', 'flat contact pitch',
                                             'STICK horizontal support velocity', 'penetration'],
        'physical_likelihood_inactive_in_P': ['AIR height', 'non-flat pitch', 'STICK vertical velocity',
                                               'SLIDE horizontal velocity', 'SLIDE vertical velocity'],
        'physical_scale': {
            'c_pidm_R': 0.0, 'c_pidm_P': 0.0003890523122530724,
            'variance': 'clipped posterior variance at sampled training diffusion timestep; variance_scale=sqrt(posterior_variance/c_pidm)',
            'learned_observation_scales': {
                'contact_height_sd_m': 0.020287618041038513,
                'flat_pitch_sd_rad': 0.0940244123339653,
                'stick_horizontal_speed_sd_m_s': 0.032643504440784454,
                'air_height_sd_m_in_contact_posterior_only': 0.07805517315864563,
            },
        },
        'assets': {
            'AE': {'path': str(AE_PATH), 'sha256': 'a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79'},
            'Mean.npy': {'path': str(NORMALIZER / 'Mean.npy'), 'sha256': 'b90becd7146f8e4fbc1ff31b5f42fef01de3242556886bb9a704a7ae922b006c'},
            'Std.npy': {'path': str(NORMALIZER / 'Std.npy'), 'sha256': '3a56040b9310af9fc575f6229c8b90be97013216d49ef6491fc3b481e6429704'},
            'posterior': {'path': str(POSTERIOR_PATH), 'sha256': 'd3ad55d42fc491ee0ae9a4147f49edbbece3b62d2ac681bb2c0266b59350b434'},
            'prior': {'path': str(PRIOR_PATH), 'sha256': '6d82e98facc74707e1afa6879b0c85d12c36aa124c64451f2d48f70e979c7918'},
        },
        'normalization': 'AE.decode output is canonical normalized RIC; apply Mean/Std once before recover_from_ric',
        'inference': {'cfg': 1.0, 'mar_iterations': 18, 'ddpm_steps': 50,
                      'temperature': 1.0, 'temporal_stride': 4},
        'plan_manifest': str(ROOT / 'research/prescribed-contact-execution/plan_manifest.json'),
        'plan_manifest_sha256': '6b2f626332bcf7fae32d0c6c56426c63e193fb1cbdd7160604c688166d88bf99',
        'seeds': list(panel.SEEDS),
    }
    out = ROOT / 'research/prescribed-contact-physics-comparison/checkpoint_manifest.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + '\n')
    print(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('manifest', 'generate'))
    p.add_argument('--arm', choices=('R', 'P'))
    p.add_argument('--weights', choices=('raw', 'ema'))
    p.add_argument('--plan', choices=tuple(panel.PLANS))
    p.add_argument('--seed', type=int, choices=panel.SEEDS)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.mode == 'manifest':
        write_manifest()
    else:
        if args.arm is None or args.weights is None:
            p.error('generate requires --arm and --weights')
        generate(args)


if __name__ == '__main__':
    main()
