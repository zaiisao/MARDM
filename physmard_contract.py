"""Frozen independent-test ABI backed by the repository's production kernels."""
from types import SimpleNamespace

import numpy as np
import torch

from diffusions.diffusion import gaussian_diffusion as gd
from diffusions.diffusion.gaussian_diffusion import get_named_beta_schedule
from models.DiffMLPs import pidm_diffusion_parameters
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
    full_covariance_kl, geometry_draw as _geometry_draw,
    geometry_features as _geometry_features,
)
from models.foot_contact.inference import feet_from_world_joints, recover_world_joints
from models.foot_contact.likelihood import PhysicalObservationLikelihoodMixin
from models.foot_contact.posterior import weak_contact_states
from models.foot_contact.prior import marginal_distillation_loss, weak_path_log_counts
from models.foot_contact.semantics import (
    FREE, SLIDE, STICK, classify_contact_transitions, support_indices as _support_indices,
)
from models.PhysMARD import PhysMARD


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
