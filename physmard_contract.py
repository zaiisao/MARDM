"""Frozen independent-test ABI backed by the repository's production kernels."""
from types import SimpleNamespace
import types
import json
from pathlib import Path

import numpy as np
import torch

from diffusions.diffusion import gaussian_diffusion as gd
from diffusions.diffusion.gaussian_diffusion import get_named_beta_schedule
from models.DiffMLPs import pidm_diffusion_parameters, DiffMLPs_DDPM
from models.joint_objective import compose_joint_objective
from models.nelbo import continuous_token_vlb, reduce_sequence_vlb
from models.pidm_ddim import ddim_sample_x0
from models.foot_contact.chain import (
    chain_log_partition,
    chain_log_partition_forward,
    chain_marginals as _chain_marginals,
    exact_edge_marginals,
    ffbs_sample,
    path_log_prob,
)
from models.foot_contact.geometry import foot_frame as _foot_frame, flat_ankle_to_toe_angle, support_point_positions
from models.foot_contact.geometry_distributions import (
    TextGeometryPopulation, full_covariance_kl, geometry_draw as _geometry_draw,
    geometry_features as _geometry_features,
)
from models.foot_contact.inference import feet_from_world_joints, recover_world_joints
from models.foot_contact.inference import sample_text_geometry_and_states
from models.foot_contact.likelihood import PhysicalObservationLikelihoodMixin
from models.foot_contact.posterior import ManuscriptContactPosterior, weak_contact_states
from models.foot_contact.prior import ContactMarkovPrior, marginal_distillation_loss, weak_path_log_counts
from models.foot_contact.semantics import (
    FREE, SLIDE, STICK, classify_contact_transitions, support_indices as _support_indices,
)
from models.PhysMARD import PhysMARD
from models.MARDM import (MARDM, InputProcess, PositionalEncoding, MARTransBlock,
                          sample_training_mask, reorder_transformer_inputs)
from models.contact_conditioning import (ContactConditioning, ContactCrossAttention,
                                         load_contact_conditioning_checkpoint)
from models.foot_contact.geometry import load_support_geometry
from models.joint_objective import (joint_posterior_terms, joint_parameter_groups,
                                    joint_optimizer_parameter_groups)
from utils.datasets import collate_motion_clip_rows
from utils.cal_mean_std import statistics_from_valid_rows
from utils.physmard_metrics import evaluate_basic_motion, paired_metric_deltas
from utils.train_utils import get_mask_subset_prob, update_ema_named


def recover_world(motion, lengths, mean, sd):
    return recover_world_joints(motion, lengths, mean, sd)


def split_feet(joints):
    return feet_from_world_joints(joints)


def support_indices(states):
    return _support_indices(states)


def velocity_regimes(previous, current):
    regime = classify_contact_transitions(previous, current)
    if not torch.is_tensor(regime):
        return 0 if regime == FREE else 1 if regime == STICK else 2
    return torch.where(regime == FREE, 0, torch.where(regime == STICK, 1, 2))


def velocity_regime_scalar(previous, current):
    return int(velocity_regimes(previous, current))


def foot_frame_contract(ankle, toe):
    direction, normal, length, pitch = _foot_frame(ankle, toe)
    return direction, normal, length.squeeze(-1), pitch.squeeze(-1)


def foot_frame(ankle, toe):
    return foot_frame_contract(ankle, toe)


def support_points(ankle, toe, geometry):
    return support_point_positions(ankle, toe, geometry)


def flat_pitch(geometry):
    return flat_ankle_to_toe_angle(geometry)


def _likelihood(scales):
    module = __import__("models.foot_contact.likelihood", fromlist=["PhysicalObservationLikelihood"]).PhysicalObservationLikelihood()
    # The explicit scale override is a test seam; default model calls still use learnable scales().
    return module, scales


def observation_scores(ankle, toe, geometry, lengths, scales, ground=0):
    module, scales = _likelihood(scales)
    return module.compatibility(ankle, toe, geometry, lengths, scales, ground)


def scale_transform(raw):
    names = {
        "air_height_mean": "raw_air_mean", "air_height_sd": "raw_air_sd",
        "contact_height_sd": "raw_contact_sd", "flat_pitch_sd": "raw_flat_pitch_sd",
        "other_pitch_mean": "other_pitch_mean", "other_pitch_sd": "raw_other_pitch_sd",
        "stick_speed_sd": "raw_stick_sd", "slide_increment": "raw_slide_increment",
        "free_increment": "raw_free_increment",
    }
    return PhysicalObservationLikelihoodMixin.scales(
        SimpleNamespace(**{names[key]: value for key, value in raw.items()})
    )


def gaussian_kl(q_mu, q_chol, p_mu, p_chol):
    return full_covariance_kl(q_mu, q_chol, p_mu, p_chol)


def geometry_draw(mu, chol, epsilon):
    return _geometry_draw(mu, chol, epsilon)


def geometry_features(ankle, toe, lengths, feature_mean, feature_sd):
    return _geometry_features(ankle, toe, lengths, feature_mean, feature_sd)


def weak_states(ankle, toe, lengths, geometry, h_threshold=.025, v_threshold=.12):
    return weak_contact_states(ankle, toe, lengths, geometry, h_threshold, v_threshold)


def fit_weak_counts(paths, lengths, K=7):
    return weak_path_log_counts(paths, lengths, K)


def log_partition(log_init, log_node, log_edges, lengths, method="forward"):
    if method == "forward":
        return chain_log_partition_forward(log_init, log_node, log_edges, lengths)
    if method == "scan":
        return chain_log_partition(log_init, log_node, log_edges, lengths)
    raise ValueError(f"unknown chain method {method!r}")


def chain_marginals_api(log_init, log_node, log_edges, lengths):
    gamma, _ = _chain_marginals(log_init, log_node, log_edges, lengths)
    _, xi = exact_edge_marginals(log_init, log_node, log_edges, lengths)
    z = chain_log_partition_forward(log_init, log_node, log_edges, lengths)
    return gamma, xi, z


def chain_marginals(log_init, log_node, log_edges, lengths):
    return chain_marginals_api(log_init, log_node, log_edges, lengths)


def path_score(log_init, log_node, log_transition, log_edge_obs, path, lengths):
    return path_log_prob(log_init, log_transition, log_node, log_edge_obs, path, lengths)


def sample_paths(log_init, log_node, log_edges, lengths, draws, rng=None):
    return ffbs_sample(log_init, log_node, log_edges, lengths, draws, generator=rng)


def distill_loss(teacher_node, teacher_edge, student_log_init, student_log_edges, lengths):
    return marginal_distillation_loss(
        teacher_node, teacher_edge, student_log_init, student_log_edges, lengths
    )


def cosine_betas(steps=50):
    return get_named_beta_schedule("cosine", steps)


def _diffusion(betas):
    return gd.GaussianDiffusion(
        betas=np.asarray(betas, dtype=np.float64),
        model_mean_type=gd.ModelMeanType.START_X,
        model_var_type=gd.ModelVarType.FIXED_SMALL,
        loss_type=gd.LossType.MSE,
    )


def q_sample(z0, t, eps, betas):
    return _diffusion(betas).q_sample(z0, t, noise=eps)


def posterior_parameters(z0, zt, t, betas):
    return _diffusion(betas).q_posterior_mean_variance(z0, zt, t)


def token_vlb(z0, zt, pred, t, betas):
    return continuous_token_vlb(z0, zt, pred, t, _diffusion(betas))


def reduce_vlb(token_terms, sequence_ids, num_sequences, replicas, num_steps):
    return reduce_sequence_vlb(token_terms, sequence_ids, num_sequences, replicas, num_steps)


def compose(arm, A, B, C, D):
    return compose_joint_objective(arm, A, B, -C, D)


def physics_from_joints(joints, geometry, states, lengths, scales, ground=0):
    parts = PhysMARD.contact_sticking_residual(
        joints, geometry, states, lengths, contact_calibration=scales,
        ground_height=ground, return_terms=True,
    )
    return {
        "height_ss": parts["height"], "pitch_ss": parts["pitch"],
        "velocity_ss": parts["velocity"], "height_nll": parts["height_nll"],
        "pitch_nll": parts["pitch_nll"], "velocity_nll": parts["velocity_nll"],
    }


def ddim_two_call(zt, t, condition, model, betas):
    diffusion = _diffusion(betas)
    params = pidm_diffusion_parameters(diffusion, zt.device, zt.dtype)
    shape = zt.shape
    sample = zt.unsqueeze(0) if zt.ndim == 1 else zt
    result = ddim_sample_x0(
        sample, t, lambda z, step: model(z, step, condition), sample.shape,
        0, 0.0, params, model_pred_mode="x0",
    )
    return result.reshape(shape)


def condition_tokens(geometry, states, valid_token_mask, token_count, weights=None):
    """Call the production contact conditioner with optional semantic parameter values."""
    if weights is None:
        module = ContactConditioning(32, max_motion_tokens=token_count)
    else:
        state_dim = weights['state_embedding'].shape[-1]
        geometry_side_dim = weights['geometry_side'].shape[-1]
        position_dim = weights['state_position_side'].shape[-1]
        hidden = weights['state_projection'].shape[0]
        module = ContactConditioning(hidden, state_dim=state_dim,
                                     max_motion_tokens=token_count,
                                     geometry_side_dim=geometry_side_dim,
                                     position_dim=position_dim)
        with torch.no_grad():
            module.state_embedding.weight.copy_(weights['state_embedding'])
            module.geometry_side.weight.copy_(weights['geometry_side'])
            module.geometry_projection.weight.copy_(weights['geometry_projection'])
            module.geometry_projection.bias.copy_(weights['geometry_projection_bias'])
            module.state_position_side.weight.copy_(weights['state_position_side'])
            module.state_projection.weight.copy_(weights['state_projection'])
            module.state_projection.bias.copy_(weights['state_projection_bias'])
            if 'ordered_state_projection' in weights:
                module.ordered_state_projection.weight.copy_(weights['ordered_state_projection'])
                module.ordered_state_projection.bias.copy_(weights['ordered_state_projection_bias'])
    module = module.to(device=geometry.device, dtype=geometry.dtype)
    return module(geometry.reshape(geometry.shape[0], 12), states, token_count, valid_token_mask)


def cross_attention(query, keys, key_padding_mask, mode='global', weights=None,
                    query_padding_mask=None):
    module = ContactCrossAttention(query.shape[-1],
                                   (weights or {}).get('heads', 8),
                                   aligned_local=(mode == 'aligned_local')).to(query.device, query.dtype)
    if weights is not None:
        with torch.no_grad():
            module.attention.in_proj_weight.copy_(torch.cat((weights['q'], weights['k'], weights['v']), 0))
            module.attention.in_proj_bias.zero_()
            module.attention.out_proj.weight.copy_(torch.eye(query.shape[-1], device=query.device,
                                                             dtype=query.dtype))
            module.attention.out_proj.bias.zero_()
            module.output.weight.copy_(weights['out'])
            module.output.bias.copy_(weights.get('out_bias', torch.zeros_like(module.output.bias)))
            module.norm.weight.copy_(weights.get('norm_gamma', torch.ones_like(module.norm.weight)))
            module.norm.bias.copy_(weights.get('norm_beta', torch.zeros_like(module.norm.bias)))
    return module(query, keys, key_padding_mask)


def run_transformer_block(block, hidden, text_condition, padding_mask, geometry_tokens,
                          contact_tokens, contact_key_padding_mask,
                          hard_pseudo_reorder=False):
    """Run a real MARTransBlock with the production ordering helper and return its trace."""
    model = block
    mar_block = model.MARTransformer[0] if isinstance(model, MARDM) else model
    b, length = hidden.shape[:2]
    mask = (torch.arange(length, device=hidden.device)[None].expand(b, -1) % 2 == 0
            if hard_pseudo_reorder else None)
    (query, query_pad, contact, contact_pad, permutation, inverse,
     key_permutation) = reorder_transformer_inputs(
        hidden, padding_mask, contact_tokens, contact_key_padding_mask, mask,
        aligned_local=bool(mar_block.contact_cross_attn is not None
                           and mar_block.contact_cross_attn.aligned_local),
    )
    output = mar_block(query, text_condition, query_pad, geometry_tokens, contact, contact_pad)
    if inverse is not None:
        output = torch.gather(output, 1, inverse[..., None].expand_as(output))
    return output, {
        'query_permutation': permutation,
        'query_inverse_permutation': inverse,
        'contact_key_permutation': key_permutation,
        'contact_key_padding_mask': contact_pad,
        'contact_tokens': contact,
    }


def training_mask(lengths, token_count, uniforms, priorities,
                  random_replace_uniforms=None, mask_replace_uniforms=None):
    valid, selected = sample_training_mask(
        lengths, token_count, rand_time=uniforms, priorities=priorities
    )
    if random_replace_uniforms is None:
        random_replace = get_mask_subset_prob(selected, .1)
    else:
        random_replace = (random_replace_uniforms < .1) & selected
    remaining = selected & ~random_replace
    if mask_replace_uniforms is None:
        mask_replace = get_mask_subset_prob(remaining, .88)
    else:
        mask_replace = (mask_replace_uniforms < .88) & remaining
    return selected, random_replace, mask_replace


def cfg_predict(model, sampler, latents, text, padding_mask, selected_mask,
                geometry_tokens, contact_tokens, cfg, force_mask=False,
                temperature=1, event_log=None):
    """Exercise MARDM.forward_with_CFG while allowing fake predictor and sampler calls."""
    runner = MARDM.__new__(MARDM)
    torch.nn.Module.__init__(runner)
    runner.ae_dim = latents.shape[-1]
    runner.contact_attention_mode = 'global'
    events = [] if event_log is None else event_log
    def forward(self, x, cond, pad, force_mask=False, mask=None, contact=None,
                trace_callback=None):
        used_text = torch.zeros_like(text) if force_mask else text
        return model(x, used_text, geometry_tokens, contact_tokens)
    runner.forward = types.MethodType(forward, runner)
    class SamplerAdapter:
        def sample(self, z, temperature=1., cfg=1.):
            events.append({'prediction': z, 'mask': selected_mask, 'temperature': temperature,
                           'cfg': cfg})
            return sampler.sample(z, selected_mask, temperature, cfg)
    runner.DiffMLPs = SamplerAdapter()
    output = MARDM.forward_with_CFG(
        runner, latents, text, padding_mask, cfg=cfg, mask=selected_mask,
        force_mask=force_mask, temperature=temperature,
        contact=(geometry_tokens, contact_tokens, None),
    )
    return output


class _TinyDecoder(torch.nn.Module):
    """Test decoder module; only the frozen decoder computation is mocked."""
    def __init__(self, latent_dim):
        super().__init__()
        self.projection = torch.nn.Linear(latent_dim, 67)
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.bias.zero_()
            self.projection.bias[4 + (10 - 1) * 3] = .2
            self.projection.bias[4 + (11 - 1) * 3] = .2
        self.requires_grad_(False)

    def forward(self, latents):
        motion = self.projection(latents.transpose(1, 2))
        return motion.repeat_interleave(4, dim=1)


def make_tiny_stack(config, seed=0):
    """Construct real production modules at small dimensions with no external model loads."""
    torch.manual_seed(seed)
    hidden = int(config['hidden'])
    ae_dim = int(config['latent'])
    heads = int(config['heads'])
    frames = int(config['frames'])
    tokens = int(config['tokens'])
    text_dim = int(config.get('text_dim', 5))
    model = PhysMARD.__new__(PhysMARD)
    torch.nn.Module.__init__(model)
    model.ae_dim, model.latent_dim, model.clip_dim = ae_dim, hidden, hidden
    model.dropout = 0.0
    model.contact_conditioning = True
    model.contact_attention_mode = config.get('contact_mode', 'global')
    model.cond_mode, model.cond_drop_prob = 'text', 0.0
    model.input_process = InputProcess(ae_dim, hidden)
    model.position_enc = PositionalEncoding(hidden, dropout=0.0, max_len=max(tokens, 16))
    block = MARTransBlock(hidden, heads, mlp_size=hidden * 2, drop_out=0.0,
                          contact_conditioning=True, contact_attention_heads=heads,
                          contact_attention_mode=model.contact_attention_mode)
    torch.nn.init.zeros_(block.adaLN_modulation[-1].weight)
    torch.nn.init.zeros_(block.adaLN_modulation[-1].bias)
    model.MARTransformer = torch.nn.ModuleList([block])
    model.cond_emb = torch.nn.Identity()
    model.mask_latent = torch.nn.Parameter(torch.zeros(1, 1, ae_dim))
    model.contact_adapter = ContactConditioning(hidden, state_dim=min(hidden, 8),
                                                max_motion_tokens=max(tokens, 16))
    model.DiffMLPs = DiffMLPs_DDPM(
        target_channels=ae_dim, z_channels=hidden, depth=1, width=max(16, hidden * 2),
        num_sampling_steps=str(int(config.get('diffusion_steps', 4))), learn_sigma=False,
        use_kl=False, prediction='xstart',
    )
    model.diffmlps_batch_mul = 1
    model.physics_ddim_steps = 0
    model.encode_text = types.MethodType(lambda self, value: value, model)
    model.eval()

    anatomy = load_support_geometry()
    anatomy_mean = torch.tensor([anatomy[side]['mean'] for side in ('left', 'right')])
    anatomy_cov = torch.tensor([anatomy[side]['covariance'] for side in ('left', 'right')])
    posterior = ManuscriptContactPosterior(
        torch.zeros(15), torch.ones(15), anatomy_mean, anatomy_cov, text_dim=text_dim,
        encoder_kwargs={'hidden': hidden, 'heads': heads, 'layers': 1,
                        'max_frames': max(frames, 16)},
        population_kwargs={'hidden': hidden},
        prior_kwargs={'hidden': hidden, 'heads': heads, 'layers': 1,
                      'max_frames': max(frames, 16)},
    ).eval()
    names = tuple(name for name, _ in model.named_parameters())
    policy = joint_optimizer_parameter_groups(model, posterior, 'J3', names)
    decoder = _TinyDecoder(ae_dim)
    modules = [model, model.contact_adapter, model.MARTransformer[0], posterior,
               posterior.geometry_encoder, posterior.geometry_population,
               posterior.contact_prior, decoder]
    return {
        'generator': model, 'sampler': model.DiffMLPs,
        'conditioner': model.contact_adapter, 'posterior': posterior,
        'population': posterior.geometry_population, 'contact_prior': posterior.contact_prior,
        'decoder': decoder, 'groups': policy,
        'trace': {'module_types': [type(module).__name__ for module in modules]},
        'calibration': posterior.scales(),
    }


def mar_edit(model, sampler, text, initial_latents, lengths, editable_mask, padding_mask,
             geometry, states, priorities, sampler_randomness, outer_steps, cfg,
             temperature=1):
    if model is None:
        model = make_tiny_stack({'hidden': 8, 'heads': 2, 'latent': initial_latents.shape[1],
                                 'frames': initial_latents.shape[-1] * 4,
                                 'tokens': initial_latents.shape[-1], 'diffusion_steps': 2})['generator']
    model.encode_text = types.MethodType(lambda self, value: (
        torch.zeros(len(lengths), self.latent_dim, device=initial_latents.device)
        if text is None else torch.as_tensor(text, device=initial_latents.device)
    ), model)
    if sampler is not None:
        def sample(_self, z, temperature=1., cfg=1., s=None):
            chosen = torch.ones(z.shape[0], dtype=torch.bool, device=z.device)
            return sampler.sample(z, chosen, temperature, cfg, **({"s": s} if s is not None else {}))
        model.DiffMLPs.sample = types.MethodType(sample, model.DiffMLPs)
    return model.edit(
        text, initial_latents, lengths, outer_steps, cfg, temperature=temperature,
        edit_mask=editable_mask, padding_mask=padding_mask, geometry=geometry,
        contact_states=states, priorities=priorities,
    )


def mar_generate(model, sampler, text, lengths, geometry, states, initial_priorities,
                 sampler_randomness, outer_steps, cfg, temperature=1):
    if model is None:
        tokens = int(initial_priorities.shape[-1])
        model = make_tiny_stack({'hidden': 8, 'heads': 2, 'latent': 4, 'frames': tokens * 4,
                                 'tokens': tokens, 'diffusion_steps': 2})['generator']
    from unittest.mock import patch
    from contextlib import ExitStack
    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "encode_text", types.MethodType(
            lambda self, value: torch.as_tensor(text, device=next(self.parameters()).device), model)))
        if sampler is not None:
            def sample(_self, z, temperature=1., cfg=1., s=None):
                chosen = torch.ones(z.shape[0], dtype=torch.bool, device=z.device)
                return sampler.sample(z, chosen, temperature, cfg, **({"s": s} if s is not None else {}))
            stack.enter_context(patch.object(model.DiffMLPs, "sample", types.MethodType(sample, model.DiffMLPs)))
        if sampler_randomness is not None:
            device = next(model.parameters()).device
            devices = [device.index or 0] if device.type == "cuda" else []
            stack.enter_context(torch.random.fork_rng(devices=devices))
            torch.manual_seed(int(sampler_randomness))
        return model.generate(text, lengths, outer_steps, cfg, temperature=temperature,
                              geometry=geometry, contact_states=states,
                              initial_priorities=initial_priorities)


def posterior_fit_terms(posterior, ankle, toe, lengths, sides, text, weak_paths,
                        geometry_noise, omega_weak):
    noise = torch.as_tensor(geometry_noise, device=ankle.device, dtype=ankle.dtype)
    terms_noise = noise
    if terms_noise.ndim == 2:
        terms_noise = terms_noise.unsqueeze(0)
    loss, terms = posterior.posterior_terms(
        ankle, toe, lengths, sides, text, weak_paths, geometry_draws=terms_noise.shape[0],
        omega_weak=omega_weak, geometry_noise=terms_noise,
    )
    return {'loss': loss, 'geometry': terms['geometry'][0],
            'neg_logz': terms['neg_logz'], 'kl': terms['geometry_kl'],
            'weak_nll': terms['weak_nll'], 'all_geometry_draws': terms['geometry']}


def sample_deployment_conditions(population, contact_prior, text, lengths, frame_count,
                                 geometry_noise, path_rng):
    if population is None or contact_prior is None:
        anatomy = load_support_geometry()
        mean = torch.tensor([anatomy[side]['mean'] for side in ('left', 'right')],
                            device=text.device, dtype=text.dtype)
        cov = torch.tensor([anatomy[side]['covariance'] for side in ('left', 'right')],
                           device=text.device, dtype=text.dtype)
        population = TextGeometryPopulation(mean, cov, text_dim=text.shape[-1], hidden=8).to(text.device)
        contact_prior = ContactMarkovPrior(text_dim=text.shape[-1], hidden=8, heads=2,
                                           layers=1, max_frames=frame_count).to(text.device)
    b = text.shape[0]
    sides = torch.arange(2, device=text.device).repeat(b)
    foot_text = text.repeat_interleave(2, dim=0)
    mean, chol = population(foot_text, sides)
    noise = torch.as_tensor(geometry_noise, device=text.device, dtype=mean.dtype).reshape_as(mean)
    geometry = _geometry_draw(mean, chol, noise)
    init, transition = contact_prior(foot_text, geometry, sides, frame_count)
    flat_lengths = torch.as_tensor(lengths, device=text.device, dtype=torch.long)[:, None].expand(-1, 2).reshape(-1)
    frame = text.new_zeros((b * 2, frame_count, 7))
    paths = ffbs_sample(init, frame, transition, flat_lengths, 1, generator=path_rng)[0]
    return {'geometry': geometry.reshape(b, 2, 6), 'states': paths.reshape(b, 2, frame_count)}


def joint_terms(posterior, ankle, toe, lengths, text, geometry_noise, path_rng, kl_floor=.1):
    b, _, frames, _ = ankle.shape
    flat_ankle, flat_toe = ankle.reshape(b * 2, frames, 3), toe.reshape(b * 2, frames, 3)
    noise = torch.as_tensor(geometry_noise, device=ankle.device, dtype=ankle.dtype).reshape(b * 2, 6)
    geometry, paths, neg_logz, kl, diagnostics = joint_posterior_terms(
        posterior, flat_ankle, flat_toe, lengths, text, path_generator=path_rng,
        kl_floor_nats=kl_floor, geometry_noise=noise,
    )
    return {'geometry': geometry.reshape(b, 2, 6), 'paths': paths,
            'C': -neg_logz, 'D': kl, 'diagnostics': diagnostics}


def physics_proxy(model, latents, text_condition, lengths, geometry, states, timesteps,
                  noise, decoder, mean, std, calibration):
    if not hasattr(model, 'differentiable_physics_proxy'):
        raise TypeError("physics proxy requires the production PhysMARD implementation")
    from unittest.mock import patch
    with patch.object(model, "encode_text", types.MethodType(lambda self, value: text_condition, model)):
        motion, loss, metrics, used_t = model.differentiable_physics_proxy(
            latents, text_condition, torch.as_tensor(lengths, device=latents.device) // 4,
            decoder=decoder, mean=mean, std=std, geometry=geometry, contact_states=states,
            contact_calibration=calibration, sequence_t=timesteps, noise=noise,
        )
    return {'motion': motion, 'B': loss, 'components': metrics, 'timesteps': used_t}


def diffusion_vlb(diffusion_model, target, condition, sequence_ids, num_sequences,
                  *, timesteps, noise, batch_mul=1, s=None):
    """Call the production continuous Gaussian VLB with explicit timestep/noise draws."""
    return diffusion_model.nelbo_loss(
        target, condition, sequence_ids, num_sequences, batch_mul,
        timesteps=timesteps, noise=noise, s=s,
    )


def parameter_groups(generator, posterior, arm, selected_generator_names):
    return joint_optimizer_parameter_groups(generator, posterior, arm, selected_generator_names)


def ema_update(old_state, new_state, names, decay):
    class _Params(torch.nn.Module):
        def __init__(self, values):
            super().__init__()
            self._original = tuple(values)
            for i, value in enumerate(values.values()):
                self.register_parameter(f'p{i}', torch.nn.Parameter(value.clone()))
        def named_parameters(self, prefix='', recurse=True, remove_duplicate=True):
            for name, parameter in zip(self._original, self._parameters.values()):
                yield name, parameter
    ema_model, model = _Params(old_state), _Params(new_state)
    update_ema_named(model, ema_model, names, decay)
    return {name: parameter.detach().clone() for name, parameter in ema_model.named_parameters()}


def checkpoint_load(model, checkpoint, kind='base', variant='raw', expected_metadata=None):
    if kind == 'p0':
        result = load_contact_conditioning_checkpoint(model, checkpoint, variant)
        return {'loaded': result['loaded_keys'], 'missing': result['missing_keys'], 'unexpected': ()}
    state = checkpoint.get('state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    incompatible = model.load_state_dict(state, strict=True)
    return {'loaded': tuple(sorted(state)), 'missing': incompatible.missing_keys,
            'unexpected': incompatible.unexpected_keys}


def collate_clips(rows, requested_ids, text_embeddings, stride=4):
    return collate_motion_clip_rows(rows, requested_ids, text_embeddings, stride)


def feature_statistics(rows, lengths, train_ids):
    width = np.asarray(rows[0]).shape[-1]
    mean, std = statistics_from_valid_rows(rows, lengths, train_ids,
                                           joints_num=22 if width >= 67 else 0)
    return {'mean': torch.as_tensor(mean), 'std': torch.as_tensor(std)}


def evaluator_basic(joints, lengths, fps=20, floor_y=0, fixed_states=None):
    return evaluate_basic_motion(joints, lengths, fps, floor_y, fixed_states)


def paired_metrics(rows_a, rows_b, identity_fields):
    return paired_metric_deltas(rows_a, rows_b, identity_fields)
