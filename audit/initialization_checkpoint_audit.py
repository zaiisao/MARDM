"""Trace contact conditioning initialization and checkpoint coverage without training."""
import json
from pathlib import Path

import torch
from torch import nn

from models.contact_conditioning import ContactConditioning
from models.DiffMLPs import DiffMLPs_models
from models.MARDM import MARDM

BASE = Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
P0 = Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
J3 = Path('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/J3/checkpoint_001000.pt')


def norm(t): return float(t.detach().float().norm())


def main():
    result = {}
    standalone = ContactConditioning(1024)
    result['standalone_contact_conditioning'] = {
        'ordered_weight_norm': norm(standalone.ordered_state_projection.weight),
        'ordered_bias_norm': norm(standalone.ordered_state_projection.bias),
    }
    old_factory = DiffMLPs_models.get('AUDIT-DUMMY')
    DiffMLPs_models['AUDIT-DUMMY'] = lambda **kwargs: nn.Identity()
    MARDM.load_and_freeze_clip = lambda self, version: nn.Identity()

    def make(seed):
        torch.manual_seed(seed)
        return MARDM(ae_dim=512, cond_mode='text', latent_dim=1024, ff_size=4096,
            num_layers=1, num_heads=16, dropout=0., clip_dim=512,
            diffmlps_batch_mul=1, diffmlps_model='AUDIT-DUMMY', cond_drop_prob=.1,
            contact_conditioning=True, contact_attention_heads=8,
            contact_attention_mode='aligned_local')

    first = make(111)
    result['after_complete_mardm_construction'] = {
        'ordered_weight_norm': norm(first.contact_adapter.ordered_state_projection.weight),
        'ordered_bias_norm': norm(first.contact_adapter.ordered_state_projection.bias),
        'geometry_attention_output_norm': norm(first.MARTransformer[0].geometry_cross_attn.output.weight),
    }
    base = torch.load(BASE, map_location='cpu', weights_only=False)
    p0 = torch.load(P0, map_location='cpu', weights_only=False)
    j3 = torch.load(J3, map_location='cpu', weights_only=False)
    base_state = base['ema_mardm']
    p0raw, p0ema = p0['raw_contact'], p0['ema_contact']
    j3raw, j3ema = j3['raw_contact'], j3['ema_contact']

    def inspect(label, state):
        key = 'contact_adapter.ordered_state_projection.weight'
        bias = key[:-6] + 'bias'
        result[label] = {
            'ordered_weight_present': key in state,
            'ordered_bias_present': bias in state,
            'ordered_weight_norm': norm(state[key]) if key in state else None,
            'ordered_bias_norm': norm(state[bias]) if bias in state else None,
        }
    inspect('reference_base_ema', base_state)
    inspect('p0_raw_delta', p0raw); inspect('p0_ema_delta', p0ema)
    inspect('j3_raw_delta', j3raw); inspect('j3_ema_delta', j3ema)

    model_keys = set(first.state_dict())
    condition_keys = {k for k in model_keys if k.startswith('contact_adapter.') or
                      '.geometry_cross_attn.' in k or '.contact_cross_attn.' in k}
    p0_names = set(p0.get('metadata', {}).get('trainable_names', []))
    covered = set(base_state) | set(p0raw)
    omitted = sorted(condition_keys - covered)
    result['conditioning_coverage'] = {
        'conditioning_key_count': len(condition_keys),
        'base_key_count': len(condition_keys & set(base_state)),
        'p0_delta_key_count': len(condition_keys & set(p0raw)),
        'random_conditioning_keys_not_in_base_or_p0_delta': omitted,
        'p0_delta_metadata_matches_raw_keys': p0_names == set(p0raw),
        'p0_trainable_count': len(p0_names),
        'p0_frozen_conditioning_keys': sorted(condition_keys - p0_names),
    }

    base_only = make(333)
    current = base_only.state_dict()
    base_subset = {k:v for k,v in base_state.items() if k in current and current[k].shape == v.shape}
    missing_base = base_only.load_state_dict(base_subset, strict=False).missing_keys
    result['after_loading_reference_base_checkpoint'] = {
        'ordered_weight_key_in_checkpoint': 'contact_adapter.ordered_state_projection.weight' in base_state,
        'ordered_weight_norm_left_from_model_initialization': norm(base_only.contact_adapter.ordered_state_projection.weight),
        'ordered_bias_key_in_checkpoint': 'contact_adapter.ordered_state_projection.bias' in base_state,
        'ordered_bias_norm_left_from_model_initialization': norm(base_only.contact_adapter.ordered_state_projection.bias),
        'ordered_projection_missing_keys': [k for k in missing_base if 'ordered_state_projection' in k],
        'geometry_attention_output_norm_from_base': norm(base_only.MARTransformer[0].geometry_cross_attn.output.weight),
    }

    def load_mardm_parts(model, delta):
        current = model.state_dict()
        subset = {k: v for k, v in base_state.items() if k in current and current[k].shape == v.shape}
        subset.update({k: v for k, v in delta.items() if k in current and current[k].shape == v.shape})
        model.load_state_dict(subset, strict=False)
        return sorted(condition_keys - set(subset))

    second = make(222)
    missing_a = load_mardm_parts(first, p0ema)
    missing_b = load_mardm_parts(second, p0ema)
    first.eval(); second.eval()
    b, length = 2, 5
    x = torch.randn(b, length, 512)
    cond = torch.randn(b, 512)
    padding = torch.zeros(b, length, dtype=torch.bool)
    geometry = torch.randn(b, 12)
    states = torch.randint(0, 7, (b, 2, 4 * length))
    contact = first.contact_tokens(geometry, states, padding)
    contact2 = second.contact_tokens(geometry, states, padding)
    y1 = first(x, cond, padding, contact=contact)
    y2 = second(x, cond, padding, contact=contact2)
    result['reconstruction_output_difference_after_same_base_and_p0_ema'] = {
        'max_abs': float((y1-y2).abs().max()), 'mean_abs': float((y1-y2).abs().mean()),
        'uncovered_condition_keys_model_a': missing_a, 'uncovered_condition_keys_model_b': missing_b,
    }
    def output_diff(label):
        y1 = first(x, cond, padding, contact=first.contact_tokens(geometry, states, padding))
        y2 = second(x, cond, padding, contact=second.contact_tokens(geometry, states, padding))
        result[label] = {'max_abs': float((y1-y2).abs().max()), 'mean_abs': float((y1-y2).abs().mean())}
    for label, delta in (('p0_raw',p0raw),('j3_raw',j3raw),('j3_ema',j3ema)):
        for model in (first, second):
            current = model.state_dict()
            subset = {k:v for k,v in delta.items() if k in current and current[k].shape == v.shape}
            model.load_state_dict(subset, strict=False)
        output_diff(f'reconstruction_output_difference_after_same_base_{label}')
    result['j3_delta_key_counts']={'raw':len(j3raw),'ema':len(j3ema)}
    if old_factory is None: DiffMLPs_models.pop('AUDIT-DUMMY', None)
    else: DiffMLPs_models['AUDIT-DUMMY'] = old_factory
    Path('audit/results').mkdir(parents=True, exist_ok=True)
    Path('audit/results/initialization_checkpoint.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
