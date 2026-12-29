"""Matched four-arm projection-only contact-conditioning experiment."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric


ROOT = Path(__file__).resolve().parents[2]
INIT = Path('/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt')
AE_CKPT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
POSTERIOR = Path('/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt')
PRIOR = Path('/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt')
DATA = Path('/disk4/jaehoon/HumanML3D')
PAIRS = Path('/disk1/jaehoon/direct_denoiser_contact_20261221/paired_current.npz')
OUTPUT = Path('/disk2/janine/mardm_four_arm_contact_conditioning')
SEED = 2026122102
PAIR_COEFFICIENT = ROOT / 'research/four-arm-contact-conditioning/calibration.json'
MILESTONES = (0, 100, 500, 1000, 2000)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dataset_and_normalization():
    mean = np.load(DATA / 'Mean.npy').astype(np.float32)
    std = np.load(DATA / 'Std.npy').astype(np.float32)
    dataset = Text2MotionDataset(
        mean, std, DATA / 'train.txt', 't2m', DATA / 'new_joint_vecs', DATA / 'texts',
        unit_length=4, max_motion_length=196, max_text_length=20, evaluation=False,
    )
    return dataset, mean, std


class TrainingStream:
    """Saved permutation and cursor for exact native-example replay."""
    def __init__(self, size, seed, state=None):
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(size)
        self.cursor = 0
        if state is not None:
            self.rng.bit_generator.state = state['rng']
            self.order = np.asarray(state['order'], dtype=np.int64)
            self.cursor = int(state['cursor'])

    def take(self, count, size):
        out = []
        while len(out) < count:
            available = min(count - len(out), size - self.cursor)
            out.extend(self.order[self.cursor:self.cursor + available].tolist())
            self.cursor += available
            if self.cursor == size:
                self.order = self.rng.permutation(size)
                self.cursor = 0
        return out

    def state_dict(self):
        return {'rng': self.rng.bit_generator.state, 'order': self.order.tolist(), 'cursor': self.cursor}


def load_runtime(arm, device):
    seed_all(SEED)
    ae = AE_models['AE_Model'](input_width=67)
    ae_state = torch.load(AE_CKPT, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_state['ae'], strict=True)
    del ae_state
    ae.eval().requires_grad_(False).to(device)

    posterior = ContactModel()
    posterior.load_state_dict(
        torch.load(POSTERIOR, map_location='cpu', weights_only=True)['state_dict'], strict=True
    )
    posterior.eval().requires_grad_(False).to(device)

    dual = arm in ('B', 'D')
    model = MARDM_models['MARDM-DDPM-XL'](
        ae_dim=ae.output_emb_width, cond_mode='text', temporal_stride=ae.temporal_stride,
        contact_model=posterior, contact_conditioning=dual,
    )
    checkpoint = torch.load(INIT, map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(checkpoint['mardm'], strict=False)
    allowed_missing = all(k.startswith('clip_model.') or (dual and k.startswith('contact_adapter.')) for k in missing)
    if unexpected or not allowed_missing:
        raise RuntimeError(f'initial checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    direct = model.DiffMLPs.net.physical_embed.weight
    if float(direct.detach().abs().max()) != 0.0:
        raise RuntimeError('update-zero direct physical projection is not zero')
    if int(checkpoint['total_it']) != 0:
        raise RuntimeError('initial checkpoint is not update zero')
    del checkpoint
    model.eval().to(device)
    model.requires_grad_(False)
    trainable = [direct]
    if dual:
        model.contact_adapter.requires_grad_(True)
        trainable += list(model.contact_adapter.parameters())
    direct.requires_grad_(True)
    return model, ae, posterior, trainable


def batch_from(dataset, indices, device, mean, std):
    items = [dataset[int(i)] for i in indices]
    captions, motion, lengths = default_collate(items)
    return list(captions), motion.to(device=device, dtype=torch.float32), lengths.to(device=device, dtype=torch.long)


def native_loss(model, ae, posterior, batch, mean, std, seed):
    captions, motion, lengths = batch
    device = motion.device
    seed_all(seed)
    batch_size, frames = motion.shape[:2]
    with torch.no_grad():
        latents = ae.encode(motion)
        joints = recover_from_ric(motion * std + mean, 22)
        sides = torch.arange(2, device=device).repeat(batch_size)
        ankle = joints[:, :, [7, 8]].transpose(1, 2).reshape(batch_size * 2, frames, 3)
        toe = joints[:, :, [10, 11]].transpose(1, 2).reshape(batch_size * 2, frames, 3)
        text = model.encode_text(captions)
        geometry, states = posterior.sample_posterior(
            ankle, toe, lengths.repeat_interleave(2), sides, text.repeat_interleave(2, dim=0)
        )
        geometry = geometry.reshape(batch_size, -1)
        states = states.reshape(batch_size, 2, frames)
        diffusion = model.DiffMLPs.train_diffusion
        timesteps = torch.randint(
            diffusion.num_timesteps, (model.diffmlps_batch_mul, batch_size), device=device
        )
    token_lengths = lengths // ae.temporal_stride
    loss, _ = model.forward_loss(
        latents, captions, token_lengths, geometry, states,
        diffusion_timesteps=timesteps, cond_vector=text,
    )
    return loss


def pair_loss(model, cache, indices, device, generator):
    lengths = torch.as_tensor(cache['lengths'][indices], device=device, dtype=torch.long)
    tokens = int((lengths // 4).max())
    batch = len(indices)
    context = torch.as_tensor(cache['context'][indices], device=device)[:, :tokens]
    mask = torch.as_tensor(cache['mask'][indices], device=device)[:, :tokens]
    valid = torch.arange(tokens, device=device)[None] < (lengths // 4)[:, None]
    if not mask.any() or torch.any(mask & ~valid):
        raise RuntimeError('paired cache contains empty or padded supervised regions')
    mask = mask & valid
    targets = torch.as_tensor(cache['targets'][indices], device=device)[:, :, :tokens]
    geometry = torch.as_tensor(cache['geometry'][indices], device=device)
    states = torch.as_tensor(cache['states'][indices], device=device)[:, :, :, :4 * tokens]
    text = torch.as_tensor(cache['texts'][indices], device=device)

    paired_states = states.reshape(batch * 2, 2, 4 * tokens)
    paired_valid = valid.repeat_interleave(2, dim=0)
    paired_mask = mask.repeat_interleave(2, dim=0)
    inputs = torch.where(mask[..., None], model.mask_latent.expand_as(context), context)
    inputs = inputs.repeat_interleave(2, dim=0)
    hidden = model.forward(
        inputs, text.repeat_interleave(2, dim=0), ~paired_valid,
        contact_states=paired_states,
    )[paired_mask]
    physical = model.contact_condition(
        geometry.repeat_interleave(2, dim=0), paired_states, tokens
    )[paired_mask]
    target = targets.reshape(batch * 2, tokens, -1)[paired_mask]
    counts = mask.sum(dim=1).tolist()

    base_t = torch.randint(
        model.DiffMLPs.train_diffusion.num_timesteps, (sum(counts),),
        device=device, generator=generator,
    )
    base_noise = torch.randn((sum(counts), target.shape[-1]), device=device, generator=generator)
    paired_t, paired_noise = [], []
    offset = 0
    for count in counts:
        paired_t.extend((base_t[offset:offset + count], base_t[offset:offset + count]))
        paired_noise.extend((base_noise[offset:offset + count], base_noise[offset:offset + count]))
        offset += count
    timesteps = torch.cat(paired_t)
    noise = torch.cat(paired_noise)
    noisy = model.DiffMLPs.train_diffusion.q_sample(target, timesteps, noise=noise)
    prediction = model.DiffMLPs.net(noisy, timesteps, c=hidden, physical_condition=physical)
    split_sizes = [n for count in counts for n in (count, count)]
    prediction = prediction.split(split_sizes)
    target = target.split(split_sizes)
    predicted_delta = torch.cat([prediction[i + 1] - prediction[i] for i in range(0, batch * 2, 2)])
    target_delta = torch.cat([target[i + 1] - target[i] for i in range(0, batch * 2, 2)])
    return (predicted_delta - target_delta).square().mean()


def pair_cache():
    z = np.load(PAIRS, allow_pickle=False)
    required = {'context', 'targets', 'mask', 'geometry', 'states', 'lengths', 'texts', 'indices'}
    if set(z.files) != required:
        raise RuntimeError(f'paired cache fields differ: {z.files}')
    if len(z['indices']) != 117:
        raise RuntimeError(f'expected 117 screened paired sources, found {len(z["indices"])}')
    return {name: z[name] for name in z.files}


def initialize_stream(seed):
    dataset, mean, std = dataset_and_normalization()
    return dataset, mean, std, TrainingStream(len(dataset), seed)


def calibrate():
    if PAIR_COEFFICIENT.exists():
        raise RuntimeError(f'calibration already exists: {PAIR_COEFFICIENT}')
    device = torch.device('cuda:0')
    dataset, mean_np, std_np, stream = initialize_stream(SEED + 100)
    mean = torch.as_tensor(mean_np, device=device)
    std = torch.as_tensor(std_np, device=device)
    model, ae, posterior, _ = load_runtime('C', device)
    cache = pair_cache()
    pair_rng = np.random.default_rng(SEED + 101)
    rows = []
    direct = model.DiffMLPs.net.physical_embed.weight
    for index in range(8):
        step_seed = SEED + 2000 + index
        batch = batch_from(dataset, stream.take(16, len(dataset)), device, mean, std)
        native = native_loss(model, ae, posterior, batch, mean, std, step_seed)
        native_grad = torch.autograd.grad(native, direct, retain_graph=False)[0]
        ids = pair_rng.integers(len(cache['indices']), size=4)
        generator = torch.Generator(device=device).manual_seed(step_seed + 9000)
        paired = pair_loss(model, cache, ids, device, generator)
        paired_grad = torch.autograd.grad(paired, direct, retain_graph=False)[0]
        native_norm = float(native_grad.norm())
        paired_norm = float(paired_grad.norm())
        if not np.isfinite(native_norm + paired_norm) or paired_norm == 0:
            raise RuntimeError(f'degenerate VLB calibration draw {index}: {native_norm}, {paired_norm}')
        rows.append({
            'draw': index, 'native_vlb': float(native.detach()), 'paired_difference': float(paired.detach()),
            'native_grad_norm': native_norm, 'paired_grad_norm': paired_norm,
            'native_to_paired_grad_ratio': native_norm / paired_norm,
        })
    coefficient = float(np.median([row['native_to_paired_grad_ratio'] for row in rows]))
    result = {
        'coefficient': coefficient,
        'historical_mse_coefficient': 0.17222657054662704,
        'method': 'median of eight training-only VLB-to-paired gradient-norm ratios on DiffMLPs.net.physical_embed.weight',
        'rows': rows,
        'initialization_sha256': sha256(INIT),
        'paired_cache': str(PAIRS), 'paired_cache_sha256': sha256(PAIRS),
        'paired_sources': len(cache['indices']), 'seed': SEED + 100,
    }
    PAIR_COEFFICIENT.parent.mkdir(parents=True, exist_ok=True)
    PAIR_COEFFICIENT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


def save_checkpoint(path, model, optimizer, trainable, step, stream, pair_rng, config):
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()
             if name == 'DiffMLPs.net.physical_embed.weight' or name.startswith('contact_adapter.')}
    torch.save({
        'step': step, 'trainable': state, 'optimizer': optimizer.state_dict(),
        'stream': stream.state_dict(), 'pair_rng': pair_rng.bit_generator.state,
        'seed': SEED, 'config': config,
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
        'trainable_names': [name for name, p in model.named_parameters() if p.requires_grad],
    }, path)


def preflight():
    device = torch.device('cuda:0')
    model, _, _, _ = load_runtime('B', device)
    batch, tokens = 2, 8
    latents = torch.randn(batch, tokens, model.ae_dim, device=device)
    text = torch.randn(batch, model.clip_dim, device=device)
    padding = torch.tensor([[False] * 8, [False] * 6 + [True] * 2], device=device)
    states = torch.randint(model.num_states, (batch, 2, tokens * model.temporal_stride), device=device)
    geometry = torch.randn(batch, model.num_feet * model.geometry_dim, device=device)
    hidden_input = torch.randn(batch * tokens, model.ae_dim, device=device)
    diffusion_times = torch.randint(model.DiffMLPs.train_diffusion.num_timesteps, (batch * tokens,), device=device)
    physical = model.contact_condition(geometry, states, tokens).reshape(batch * tokens, -1)
    adapter = model.contact_adapter
    with torch.no_grad():
        model.contact_adapter = None
        base_hidden = model.forward(latents, text, padding)
        base_prediction = model.DiffMLPs.net(hidden_input, diffusion_times, base_hidden.reshape(batch * tokens, -1), physical)
        model.contact_adapter = adapter
        dual_hidden = model.forward(latents, text, padding, contact_states=states)
        dual_prediction = model.DiffMLPs.net(hidden_input, diffusion_times, dual_hidden.reshape(batch * tokens, -1), physical)
    hidden_error = float((base_hidden - dual_hidden).abs().max())
    prediction_error = float((base_prediction - dual_prediction).abs().max())
    if hidden_error != 0 or prediction_error != 0:
        raise RuntimeError(f'zero-residual parity failed: hidden={hidden_error}, prediction={prediction_error}')
    padded_changed = states.clone()
    padded_changed[1, :, 6 * model.temporal_stride:] = (padded_changed[1, :, 6 * model.temporal_stride:] + 1) % model.num_states
    with torch.no_grad():
        changed = model.forward(latents, text, padding, contact_states=padded_changed)
    padding_error = float((dual_hidden[1, :6] - changed[1, :6]).abs().max())
    if padding_error != 0:
        raise RuntimeError(f'padded contact states affected valid tokens: {padding_error}')
    captions = ['a person walks forward', 'a person steps to the side']
    lengths = torch.tensor([6, 8], device=device)
    model.contact_adapter = None
    seed_all(SEED + 1200)
    native_base = model.generate(
        captions, lengths, timesteps=18, cond_scale=1, geometry=geometry,
        contact_states=states, temperature=1,
    )
    model.contact_adapter = adapter
    seed_all(SEED + 1200)
    native_dual = model.generate(
        captions, lengths, timesteps=18, cond_scale=1, geometry=geometry,
        contact_states=states, temperature=1,
    )
    native_error = float((native_base - native_dual).abs().max())
    if native_error != 0:
        raise RuntimeError(f'native generation parity failed: {native_error}')

    # Check trainable gradient paths on a fixed small VLB draw.
    direct = model.DiffMLPs.net.physical_embed.weight
    target = torch.randn(batch * tokens, model.ae_dim, device=device)
    grad_hidden = model.forward(latents, text, padding, contact_states=states)
    flat_hidden = grad_hidden.reshape(batch * tokens, -1)
    times = torch.randint(model.DiffMLPs.train_diffusion.num_timesteps, (batch * tokens,), device=device)
    loss, _ = model.DiffMLPs(target, flat_hidden, physical, times)
    loss = loss.mean()
    direct_grad = torch.autograd.grad(loss, direct, retain_graph=True)[0]
    output_grad = torch.autograd.grad(loss, adapter.output.weight, retain_graph=True)[0]
    direct_norm, output_norm = float(direct_grad.norm()), float(output_grad.norm())
    if not np.isfinite(direct_norm + output_norm) or min(direct_norm, output_norm) <= 0:
        raise RuntimeError(f'initial conditioning gradients invalid: direct={direct_norm}, MAR={output_norm}')
    old_weight = adapter.output.weight.detach().clone()
    old_bias = adapter.output.bias.detach().clone()
    with torch.no_grad():
        adapter.output.weight.fill_(1e-3)
        adapter.output.bias.zero_()
    warm_hidden = model.forward(latents, text, padding, contact_states=states)
    warm_loss, _ = model.DiffMLPs(
        target, warm_hidden.reshape(batch * tokens, -1), physical, times
    )
    warm_loss = warm_loss.mean()
    internal_grad = torch.autograd.grad(warm_loss, adapter.state_embedding.weight)[0]
    internal_norm = float(internal_grad.norm())
    with torch.no_grad():
        adapter.output.weight.copy_(old_weight)
        adapter.output.bias.copy_(old_bias)
    if not np.isfinite(internal_norm) or internal_norm <= 0:
        raise RuntimeError(f'MAR internal gradient did not become reachable after output warm-up: {internal_norm}')

    pairs = pair_cache()
    pair_generator = torch.Generator(device=device).manual_seed(SEED + 1300)
    paired = pair_loss(model, pairs, np.asarray([0, 1]), device, pair_generator)
    paired_grad = torch.autograd.grad(paired, direct)[0]
    pair_norm = float(paired_grad.norm())
    if not np.isfinite(float(paired.detach())) or not np.isfinite(pair_norm) or pair_norm <= 0:
        raise RuntimeError(f'paired objective gradient invalid: loss={float(paired)}, norm={pair_norm}')

    result = {
        'device': torch.cuda.get_device_name(device), 'hidden_parity_max_abs': hidden_error,
        'prediction_parity_max_abs': prediction_error, 'valid_padding_invariance_max_abs': padding_error,
        'native_generation_parity_max_abs': native_error,
        'direct_projection_grad_norm': direct_norm, 'MAR_output_grad_norm': output_norm,
        'MAR_internal_grad_norm_after_temporary_warmup': internal_norm,
        'paired_loss_example': float(paired.detach()), 'paired_direct_grad_norm': pair_norm,
        'direct_projection_initial_max_abs': float(direct.detach().abs().max()),
        'trainable': {
            name: int(param.numel()) for name, param in model.named_parameters()
            if name == 'DiffMLPs.net.physical_embed.weight' or name.startswith('contact_adapter.')
        },
        'note': 'temporary warm-up was restored; model was not saved',
    }
    path = ROOT / 'research/four-arm-contact-conditioning/preflight.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


def diagnose(arm, step):
    device = torch.device('cuda:0')
    model, ae, posterior, _ = load_runtime(arm, device)
    checkpoint_path = OUTPUT / f'arm_{arm}' / f'checkpoint_{step:04d}.pt'
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['trainable'], strict=False)
    dataset, mean_np, std_np = dataset_and_normalization()
    mean = torch.as_tensor(mean_np, device=device)
    std = torch.as_tensor(std_np, device=device)
    stream = TrainingStream(len(dataset), SEED + 400)
    seed_all(SEED + 850000)
    batch = batch_from(dataset, stream.take(16, len(dataset)), device, mean, std)
    native = native_loss(model, ae, posterior, batch, mean, std, SEED + 850001)
    cache = pair_cache()
    pair_generator = torch.Generator(device=device).manual_seed(SEED + 850002)
    paired = pair_loss(model, cache, np.arange(4), device, pair_generator)
    direct = model.DiffMLPs.net.physical_embed.weight
    params = [direct]
    if arm in ('B', 'D'):
        params += list(model.contact_adapter.parameters())
    native_grads = torch.autograd.grad(native, params, retain_graph=False, allow_unused=True)
    paired_grads = torch.autograd.grad(paired, params, retain_graph=False, allow_unused=True)

    def norm(grads):
        return float(torch.sqrt(sum((g.detach().square().sum() for g in grads if g is not None),
                                    torch.zeros((), device=device))))

    native_direct, paired_direct = native_grads[0], paired_grads[0]
    native_norm = float(native_direct.norm())
    paired_norm = float(paired_direct.norm())
    cosine = float(torch.nn.functional.cosine_similarity(
        native_direct.reshape(1, -1), paired_direct.reshape(1, -1), dim=1
    )[0])
    result = {
        'arm': arm, 'step': step, 'device': torch.cuda.get_device_name(device),
        'native_vlb': float(native.detach()), 'paired_loss': float(paired.detach()),
        'direct_native_grad_norm': native_norm, 'direct_paired_grad_norm': paired_norm,
        'direct_grad_norm_ratio_native_over_paired': native_norm / paired_norm if paired_norm else None,
        'direct_gradient_cosine': cosine,
        'all_trainable_native_grad_norm': norm(native_grads),
        'all_trainable_paired_grad_norm': norm(paired_grads),
        'mar_native_grad_norm': norm(native_grads[1:]) if arm in ('B', 'D') else 0.0,
        'mar_paired_grad_norm': norm(paired_grads[1:]) if arm in ('B', 'D') else 0.0,
        'paired_coefficient': json.loads(PAIR_COEFFICIENT.read_text())['coefficient'],
        'fixed_native_draw_seed': SEED + 850001, 'fixed_pair_indices': [0, 1, 2, 3],
    }
    path = OUTPUT / 'results' / 'gradient_diagnostics' / f'step_{step:04d}' / f'arm_{arm}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


def train(arm, stop_at, resume=None):
    device = torch.device('cuda:0')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    torch.set_num_threads(2)
    model, ae, posterior, trainable = load_runtime(arm, device)
    dataset, mean_np, std_np = dataset_and_normalization()
    mean = torch.as_tensor(mean_np, device=device)
    std = torch.as_tensor(std_np, device=device)
    cache = pair_cache() if arm in ('C', 'D') else None
    coefficient = 0.0
    if arm in ('C', 'D'):
        coefficient = json.loads(PAIR_COEFFICIENT.read_text())['coefficient']
    config = {
        'arm': arm, 'seed': SEED, 'updates': 2000, 'native_batch': 16, 'paired_batch': 4,
        'optimizer': 'AdamW', 'lr': 0.001, 'betas': [0.9, 0.999], 'weight_decay': 0.0,
        'gradient_clip_norm': 1.0, 'paired_coefficient': coefficient,
        'objective': 'current reconstruction VLB; optional supervised paired clean-latent difference',
        'initialization': str(INIT), 'initialization_sha256': sha256(INIT),
        'ae': str(AE_CKPT), 'ae_sha256': sha256(AE_CKPT),
        'posterior': str(POSTERIOR), 'posterior_sha256': sha256(POSTERIOR),
        'prior': str(PRIOR), 'prior_sha256': sha256(PRIOR),
        'data': str(DATA), 'mean_sha256': sha256(DATA / 'Mean.npy'), 'std_sha256': sha256(DATA / 'Std.npy'),
        'train_split_sha256': sha256(DATA / 'train.txt'), 'retained_dataset_entries': len(dataset),
        'retained_dataset_names_sha256': hashlib.sha256(
            '\n'.join(str(name) for name in dataset.name_list).encode()
        ).hexdigest(),
        'paired_cache': str(PAIRS) if cache is not None else None,
        'paired_cache_sha256': sha256(PAIRS) if cache is not None else None,
        'device': torch.cuda.get_device_name(device),
    }
    optimizer = torch.optim.AdamW(trainable, lr=0.001, betas=(0.9, 0.999), weight_decay=0.0)
    pair_rng = np.random.default_rng(SEED + 500)
    start = 0
    stream = TrainingStream(len(dataset), SEED + 400)
    if resume:
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['trainable'], strict=False)
        optimizer.load_state_dict(saved['optimizer'])
        stream = TrainingStream(len(dataset), SEED + 400, saved['stream'])
        pair_rng.bit_generator.state = saved['pair_rng']
        start = int(saved['step'])
        if saved['config']['arm'] != arm:
            raise RuntimeError('resume checkpoint belongs to another arm')

    arm_dir = OUTPUT / f'arm_{arm}'
    log_dir = OUTPUT / 'logs'
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'arm_{arm}.jsonl'
    if start == 0:
        save_checkpoint(arm_dir / 'checkpoint_0000.pt', model, optimizer, trainable, 0, stream, pair_rng, config)
        (arm_dir / 'config.json').write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')
    began = time.time()
    log_mode = 'a' if start else 'w'
    with log_path.open(log_mode) as log:
        for step in range(start + 1, stop_at + 1):
            step_seed = SEED + 100000 + step
            seed_all(step_seed)
            batch = batch_from(dataset, stream.take(16, len(dataset)), device, mean, std)
            native = native_loss(model, ae, posterior, batch, mean, std, step_seed)
            paired = native.new_zeros(())
            if cache is not None:
                pair_ids = pair_rng.integers(len(cache['indices']), size=4)
                pair_generator = torch.Generator(device=device).manual_seed(step_seed + 700000)
                paired = pair_loss(model, cache, pair_ids, device, pair_generator)
            total = native + coefficient * paired
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            direct_grad_norm = float(model.DiffMLPs.net.physical_embed.weight.grad.norm())
            mar_grad_norm = float(torch.sqrt(sum(
                (p.grad.detach().square().sum() for p in model.contact_adapter.parameters() if p.grad is not None),
                torch.zeros((), device=device),
            ))) if arm in ('B', 'D') else 0.0
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            if not np.isfinite(grad_norm):
                raise RuntimeError(f'nonfinite trainable gradient at update {step}')
            optimizer.step()
            row = {
                'step': step, 'native_vlb': float(native.detach()), 'paired_loss': float(paired.detach()),
                'total': float(total.detach()), 'grad_norm': grad_norm,
                'direct_grad_norm': direct_grad_norm, 'mar_grad_norm': mar_grad_norm,
                'gradient_clipped': grad_norm > 1.0,
                'direct_projection_norm': float(model.DiffMLPs.net.physical_embed.weight.detach().norm()),
                'adapter_output_norm': float(model.contact_adapter.output.weight.detach().norm()) if arm in ('B', 'D') else 0.0,
                'seconds': time.time() - began,
            }
            log.write(json.dumps(row, allow_nan=False) + '\n')
            if step % 100 == 0:
                log.flush()
                print(json.dumps(row), flush=True)
            if step in MILESTONES:
                save_checkpoint(arm_dir / f'checkpoint_{step:04d}.pt', model, optimizer,
                                trainable, step, stream, pair_rng, config)
    manifest = {
        'config': config, 'updates': stop_at, 'elapsed_seconds': time.time() - began,
        'checkpoint_paths': [str(arm_dir / f'checkpoint_{s:04d}.pt') for s in MILESTONES if s <= stop_at],
        'checkpoint_sha256': {str(s): sha256(arm_dir / f'checkpoint_{s:04d}.pt')
                              for s in MILESTONES if s <= stop_at},
        'trainable_parameters': {name: int(p.numel()) for name, p in model.named_parameters() if p.requires_grad},
        'source_commit': '11bee9ad11cdbdb888b784155c38d6db8f442a53',
    }
    (arm_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('preflight', 'calibrate', 'diagnose', 'train'))
    parser.add_argument('--arm', choices=('A', 'B', 'C', 'D'))
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--step', type=int, default=0)
    parser.add_argument('--resume')
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.mode == 'preflight':
        preflight()
    elif args.mode == 'calibrate':
        calibrate()
    elif args.mode == 'diagnose':
        if args.arm is None or args.step not in MILESTONES:
            parser.error('--arm and a milestone --step are required for diagnostics')
        diagnose(args.arm, args.step)
    else:
        if args.arm is None:
            parser.error('--arm is required for training')
        train(args.arm, args.steps, args.resume)


if __name__ == '__main__':
    main()
