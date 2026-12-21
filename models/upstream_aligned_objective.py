"""PhysMARD extension of the actual MARDM training prediction.

The existing DDPM-xstart checkpoint contract is preserved. All native
masked-token predictions contribute to the original scalar loss. Physics is
computed on those same predictions, not on a second denoiser evaluation.
"""
import math

import torch

from models.MARDM import MARDM
from models.canonical_objective import generation_regularizers


def native_prediction_regularized(model, latents, captions, lengths, geometry, states, *,
                                  decoder, mean, std, scales, coefficient):
    """Retain native DDPM loss, with explicitly weighted physical constraints.

    Decoder receives a batch of coherent (reference visible + predicted masked)
    motions per replica, not an average over different noise draws. The physical
    penalties and their denominators are unchanged from the prior accepted
    state-gated regularizer. No sampler step is used during training.
    """
    if coefficient is None or not math.isfinite(float(coefficient)) or coefficient < 0:
        raise ValueError("explicit finite nonnegative physical coefficient required")
    if coefficient == 0:
        # Exactly the ordinary loss and no decoder/physical graph.
        recon = MARDM.forward_loss(model, latents, captions, lengths, geometry=geometry,
                                  contact_states=states)
        return recon, {"reconstruction": recon, "physical": recon.new_zeros(())}

    recon, predictions, mask, valid = MARDM.forward_loss(
        model, latents, captions, lengths, geometry=geometry, contact_states=states,
        return_prediction=True,
    )
    # No detach on selected predictions. Fixed geometry/states/calibration are
    # inputs, not trainable targets for the generator.
    components = []
    for predicted in predictions.unbind(0):
        decoded = model.decoder_time_major(decoder(predicted))
        terms = generation_regularizers(
            decoded, lengths=lengths * 4, mean=mean, std=std,
            geometry=geometry.detach(), states=states, scales=scales,
        )
        components.append(terms)
    penalties = {k: torch.stack([row[k] for row in components]).mean()
                 for k in components[0]}
    physics = sum(penalties.values())
    return recon + coefficient * physics, {
        "reconstruction": recon, "physical": physics, "predicted_replicas": predictions,
        "mask": mask, "valid": valid, **penalties,
    }
