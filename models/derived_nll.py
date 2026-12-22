"""Opt-in conditional DDPM VLB + virtual-observation point-estimate NLL.

Not an exact joint MAR likelihood or an exact marginal physics bound.
All parameter-independent constants in the physical NLL are omitted.
"""
import torch
from models.MARDM import MARDM
from models.canonical_objective import generation_regularizers


def derived_nll(model, latents, captions, lengths, geometry, states, *,
                decoder, mean, std, scales, root_velocity=None):
    native, predictions, mask, valid, diffusion = MARDM.forward_loss(
        model, latents, captions, lengths, geometry=geometry, contact_states=states,
        return_prediction=True, return_vlb=True,
        **({"root_velocity": root_velocity} if root_velocity is not None else {}))
    # State/geometry/scales are fixed evidence; no second prediction or resampling.
    rows = [generation_regularizers(model.decoder_time_major(decoder(p)),
                lengths=lengths * 4, mean=mean, std=std, geometry=geometry.detach(),
                states=states, scales=scales, sequence_sums=True, root_velocity=root_velocity)
            for p in predictions.unbind(0)]
    # Independent scalar Gaussian virtual observations at zero: half the
    # squared standardized residual, summed over each clip. Horizontal
    # sticking has two scalar coordinates; no speed cost on other transitions.
    terms = {k: 0.5 * torch.stack([r[k] for r in rows]).mean() for k in rows[0]}
    physical = sum(terms.values())
    return diffusion + physical, dict(reconstruction=diffusion, native_mse=native,
        physical=physical, predicted_replicas=predictions, mask=mask, valid=valid, **terms)
