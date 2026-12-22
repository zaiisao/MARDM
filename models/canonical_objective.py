"""Shared clean prediction and generation regularizers (not a likelihood/ELBO)."""
import torch
from models.foot_contact.geometry import foot_frame, support_point_positions, flat_ankle_to_toe_angle
from models.foot_contact.semantics import support_indices, classify_contact_transitions, STICK
from utils.motion_process import recover_from_ric


def sequence_mean(values, valid):
    """Mean of per-sequence sums divided by valid support, including zero residuals."""
    valid = valid.expand_as(values)
    axes = tuple(range(1, values.ndim))
    return ((values * valid).sum(axes) / valid.sum(axes).clamp_min(1)).mean()


def generation_regularizers(decoded, *, lengths, mean, std, geometry, states, scales, sequence_sums=False, root_velocity=None):
    """Fixed-ground RIC measurements. No inference likelihood parameters are fitted."""
    def reduce(values, valid):
        if not sequence_sums:
            return sequence_mean(values, valid)
        return (values * valid.expand_as(values)).sum(tuple(range(1, values.ndim))).mean()

    b, frames, _ = decoded.shape
    device = decoded.device
    lengths = torch.as_tensor(lengths, device=device)
    states = states[..., :frames]
    valid = torch.arange(frames, device=device)[None, None] < lengths[:, None, None]
    valid = valid.expand(b, 2, frames)
    joints = recover_from_ric(decoded.float() * std + mean, 22)
    if root_velocity is not None:
        from models.root_velocity_oracle import enforce_root_velocity
        joints = enforce_root_velocity(joints, root_velocity[:, :frames])
    ankle = joints[:, :, [7, 8]].transpose(1, 2)
    toe = joints[:, :, [10, 11]].transpose(1, 2)
    ankle = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
    unit = torch.zeros_like(ankle)
    unit[..., 0] = 1
    toe = torch.where(valid[..., None], toe, ankle + unit)
    geom = geometry.reshape(b*2, 6)
    points = support_point_positions(ankle.reshape(b*2, frames, 3),
                                     toe.reshape(b*2, frames, 3), geom).reshape(b, 2, frames, 3, 3)
    index = support_indices(states)[..., None, None].expand(-1, -1, -1, 1, 3)
    selected = points.gather(3, index).squeeze(3)
    grounded = states != 0
    # Scales provide units only, with no Gaussian normalizers or nonzero target means.
    hs = torch.as_tensor(scales['contact_height_sd'], device=device).detach()
    ps = torch.as_tensor(scales['flat_pitch_sd'], device=device).detach()
    vs = torch.as_tensor(scales['stick_speed_sd'], device=device).detach()
    height = reduce((selected[..., 1] / hs).square() * grounded, valid)
    pitch = foot_frame(ankle.reshape(b*2, frames, 3), toe.reshape(b*2, frames, 3))[-1].reshape(b, 2, frames)
    flat = (states == 1) | (states == 2)
    target = flat_ankle_to_toe_angle(geom).reshape(b, 2, 1)
    pitch_loss = reduce(((pitch-target)/ps).square() * flat, valid)
    # Minimum support height is a unilateral ground constraint for every state.
    penetration = reduce((torch.relu(-points[..., 1].amin(-1))/hs).square(), valid)
    if frames > 1:
        dest = support_indices(states[..., 1:])[..., None, None].expand(-1, -1, -1, 1, 3)
        velocity = (points[:, :, 1:].gather(3, dest) - points[:, :, :-1].gather(3, dest)).squeeze(3)[..., [0, 2]] / .05
        stick = classify_contact_transitions(states[..., :-1], states[..., 1:]) == STICK
        step_valid = valid[..., 1:] & valid[..., :-1]
        # Divide by all valid foot transitions, including non-sticking ones.
        velocity_loss = reduce((velocity / vs).square().sum(-1) * stick, step_valid)
    else:
        velocity_loss = decoded.sum() * 0
    return dict(height=height, pitch=pitch_loss, velocity=velocity_loss, penetration=penetration)


def shared_prediction(model, latents, captions, lengths, geometry, states, *, sequence_t=None,
                      noise=None, mask=None):
    """One coherent DDIM estimate, with reference context at visible tokens.

    latents [B,C,L], mask [B,L] True for predicted tokens. No independent
    reconstruction draw is made. Explicit inputs support paired diagnostics.
    """
    from models.MARDM import sample_training_mask
    from utils.train_utils import lengths_to_mask, get_mask_subset_prob
    clean = latents.transpose(1, 2)
    b, l, c = clean.shape
    valid = lengths_to_mask(lengths, l)
    native_corruption = mask is None
    if native_corruption:
        _, mask = sample_training_mask(lengths, l, non_pad_mask=valid)
    if mask.shape != valid.shape or (mask & ~valid).any():
        raise ValueError('mask must select valid tokens')
    if sequence_t is None:
        sequence_t = torch.randint(model.DiffMLPs.train_diffusion.num_timesteps, (b,), device=clean.device)
    sequence_t = torch.as_tensor(sequence_t, device=clean.device, dtype=torch.long)
    if sequence_t.shape != (b,):
        raise ValueError('sequence_t must have shape [B]')
    with torch.no_grad():
        text = model.encode_text(captions)
    context = torch.where(valid[..., None], clean, torch.zeros_like(clean))
    if native_corruption:
        # Match native MAR context corruption. The DDIM prediction below is
        # shared by both losses regardless of the corruption selected here.
        random_tokens = get_mask_subset_prob(mask, 0.1)
        context = torch.where(random_tokens[..., None], torch.randn_like(context), context)
        masked_tokens = get_mask_subset_prob(mask & ~random_tokens, 0.88)
    else:
        # Explicit masks are controlled diagnostic interventions.
        masked_tokens = mask
    context = torch.where(masked_tokens[..., None], model.mask_latent.expand(b, l, c), context)
    cond = model.contact_tokens(geometry, states, ~valid)
    hidden = model.forward(context, text, ~valid, contact=cond)
    ix = mask.reshape(-1).nonzero(as_tuple=True)[0]
    if not len(ix):
        raise ValueError('at least one masked token is required')
    t = sequence_t[:, None].expand(b, l).reshape(-1)[ix]
    if noise is None:
        noise = torch.randn_like(clean)
    elif noise.shape == latents.shape:
        noise = noise.transpose(1, 2)
    if noise.shape != clean.shape:
        raise ValueError('noise shape mismatch')
    x = model.DiffMLPs.train_diffusion.q_sample(clean.reshape(-1, c)[ix], t,
                                                noise=noise.reshape(-1, c)[ix])
    direct = model.direct_contact(states, ~valid)
    if direct is not None:
        direct = direct.reshape(b*l, -1)[ix]
    estimate = model.DiffMLPs.ddim_x0(x, t, hidden.reshape(b*l, -1)[ix],
                                      reduced_steps=model.physics_ddim_steps, s=direct)
    predicted = context.reshape(b*l, c).index_copy(0, ix, estimate).reshape(b, l, c)
    # Restore visible reference tokens, and zero padding.
    predicted = torch.where(mask[..., None], predicted, torch.where(valid[..., None], clean, torch.zeros_like(clean)))
    return predicted.transpose(1, 2), mask, valid


def shared_objective(model, latents, captions, lengths, geometry, states, *, decoder,
                     mean, std, scales, coefficient, sequence_t=None, noise=None, mask=None):
    predicted, mask, valid = shared_prediction(model, latents, captions, lengths, geometry, states,
                                                sequence_t=sequence_t, noise=noise, mask=mask)
    # The same tensor object is decoded and compared to the reconstruction target.
    squared = (predicted - latents.detach()).square().mean(1)
    recon = ((squared * mask).sum(-1) / valid.sum(-1).clamp_min(1)).mean()
    decoded = model.decoder_time_major(decoder(predicted))
    terms = generation_regularizers(decoded, lengths=lengths*4, mean=mean, std=std,
                                    geometry=geometry, states=states, scales=scales)
    physical = sum(terms.values())
    return recon + coefficient*physical, dict(reconstruction=recon, physical=physical,
                                                predicted=predicted, decoded=decoded, **terms)
