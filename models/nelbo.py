"""Continuous diffusion-VLB kernels shared by training and verification seams."""
import math

import torch


def continuous_token_vlb(target, noisy, prediction, timesteps, diffusion):
    """Per-token continuous decoder NLL / reverse-process KL, summed over features."""
    true_mean, _, true_log_variance = diffusion.q_posterior_mean_variance(
        x_start=target, x_t=noisy, t=timesteps
    )
    predicted_mean, _, predicted_log_variance = diffusion.q_posterior_mean_variance(
        x_start=prediction, x_t=noisy, t=timesteps
    )
    variance = predicted_log_variance.exp()
    kl = 0.5 * (
        predicted_log_variance - true_log_variance
        + (true_log_variance.exp() + (true_mean - predicted_mean).square()) / variance
        - 1.0
    )
    kl = kl.sum(dim=-1)
    decoder_nll = 0.5 * (
        math.log(2.0 * math.pi) + predicted_log_variance
        + (target - predicted_mean).square() / variance
    ).sum(dim=-1)
    return torch.where(timesteps == 0, decoder_nll, kl)


def reduce_sequence_vlb(token_terms, sequence_ids, num_sequences, replicas=1,
                        num_steps=1, timestep_weights=None):
    """Apply uniform-timestep correction, average replicas, sum tokens, mean sequences."""
    per_sequence = token_terms.new_zeros((num_sequences,))
    per_sequence.scatter_add_(0, sequence_ids, token_terms * (float(num_steps) if timestep_weights is None else timestep_weights))
    per_sequence = per_sequence / float(replicas)
    return per_sequence.mean(), per_sequence
