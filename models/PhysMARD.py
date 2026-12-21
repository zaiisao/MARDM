"""Generated-motion physical likelihood for the NELBO-inspired Scheme 1 model."""
import math
import torch

from models.MARDM import MARDM
from models.foot_contact.geometry import (
    GEOMETRY_DIM,
    flat_ankle_to_toe_angle,
    foot_frame,
    support_point_positions,
)
from utils.motion_process import recover_from_ric
from utils.train_utils import lengths_to_mask
from models.foot_contact.semantics import (
    STICK, SLIDE, classify_contact_transitions, support_indices,
)

PENETRATION_HEIGHT_BIAS_M = -0.001482228
PENETRATION_HEIGHT_SIGMA_M = 0.0017036806

FOOT_JOINTS = {"left": (7, 10), "right": (8, 11)}


class PhysMARD(MARDM):
    """MARDM with the reference Eq. (51) generated-motion likelihood."""

    physical_variance = "constant"
    geometry_gradient = "detached"
    penetration = False

    def __init__(self, *args, physics_ddim_steps=0, physical_variance="constant",
                 c_pidm=None, additive_schedule=None, geometry_gradient="detached",
                 penetration=False, diffusion_objective="nelbo",
                 conditioning_demanding_probability=0.0, joint_objective="separate_prediction_nll",
                 physics_coefficient=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.contact_conditioning or self.DiffMLPs.prediction != "xstart":
            raise ValueError("PhysMARD requires contact conditioning and direct xstart DDPM")
        if joint_objective not in ("separate_prediction_nll", "shared_prediction_regularized", "native_prediction_regularized"):
            raise ValueError("unknown joint objective")
        if joint_objective in ("shared_prediction_regularized", "native_prediction_regularized") and (
            physics_coefficient is None or not math.isfinite(float(physics_coefficient)) or physics_coefficient < 0
        ):
            raise ValueError("shared objective requires an explicit calibrated coefficient")
        self.joint_objective = joint_objective
        self.physics_coefficient = physics_coefficient
        self.physics_ddim_steps = int(physics_ddim_steps)
        if physical_variance not in ("constant", "pidm", "additive"):
            raise ValueError("unknown physical variance")
        if geometry_gradient not in ("detached", "full"):
            raise ValueError("unknown geometry gradient")
        if diffusion_objective not in ("native", "nelbo"):
            raise ValueError("unknown diffusion objective")
        if not 0 <= conditioning_demanding_probability <= 1:
            raise ValueError("invalid demanding probability")
        if physical_variance == "pidm" and (c_pidm is None or not math.isfinite(float(c_pidm)) or c_pidm <= 0):
            raise ValueError("PIDM requires a positive calibrated c_pidm")
        if physical_variance == "additive":
            if additive_schedule is None:
                raise ValueError("additive variance requires a calibrated schedule")
            import json
            from pathlib import Path
            if isinstance(additive_schedule, (str, Path)):
                additive_schedule = json.loads(Path(additive_schedule).read_text())
            additive_schedule = additive_schedule.get("v_cent_schedule", additive_schedule)
            keys = ("air_height", "contact_height", "flat_pitch", "other_pitch",
                    "stick_speed", "slide_speed", "free_speed")
            n = self.DiffMLPs.train_diffusion.num_timesteps
            for key in keys:
                v = torch.as_tensor(additive_schedule[key])
                if v.shape != (n,) or not torch.isfinite(v).all() or (v < 0).any():
                    raise ValueError("invalid additive schedule: " + key)
            self.additive_schedule = {key: additive_schedule[key] for key in keys}
        else:
            self.additive_schedule = None
        self.physical_variance = physical_variance
        self.c_pidm = c_pidm
        self.geometry_gradient = geometry_gradient
        self.penetration = bool(penetration)
        self.diffusion_objective = diffusion_objective
        self.conditioning_demanding_probability = conditioning_demanding_probability

    def forward_loss(self, latents, y, m_lens, *, decoder=None, mean=None, std=None,
                     geometry=None, contact_states=None, contact_calibration=None,
                     return_terms=False):
        if getattr(self, "joint_objective", "separate_prediction_nll") == "native_prediction_regularized":
            from models.upstream_aligned_objective import native_prediction_regularized
            if self.diffusion_objective != "native" or self.conditioning_demanding_probability:
                raise ValueError("native prediction regularization requires ordinary native DDPM loss")
            coefficient = self.physics_coefficient
            if decoder is None and coefficient != 0:
                raise ValueError("nonzero physical coefficient requires a frozen differentiable decoder")
            if coefficient != 0 and any(x is None for x in (
                    mean, std, geometry, contact_states, contact_calibration)):
                raise ValueError("physics requires fixed geometry, states and measured scales")
            total, terms = native_prediction_regularized(
                self, latents, y, m_lens, geometry, contact_states, decoder=decoder,
                mean=mean, std=std, scales=contact_calibration, coefficient=coefficient)
            metrics = {key: value.detach() for key, value in terms.items()
                       if key in ("reconstruction", "physical", "height", "pitch", "velocity", "penetration")}
            if return_terms:
                return total, metrics, terms["reconstruction"], terms["physical"]
            return total, metrics
        if getattr(self, "joint_objective", "separate_prediction_nll") == "shared_prediction_regularized" and decoder is not None:
            if any(x is None for x in (mean, std, geometry, contact_states, contact_calibration)):
                raise ValueError("shared objective requires fixed geometry, states and scales")
            total, terms = self.canonical_shared_loss(
                latents, y, m_lens, geometry, contact_states, decoder=decoder,
                mean=mean, std=std, scales=contact_calibration, coefficient=self.physics_coefficient,
            )
            metrics = {key: terms[key].detach() for key in
                       ("reconstruction", "height", "pitch", "velocity", "penetration", "physical")}
            if return_terms:
                return total, metrics, terms["reconstruction"], terms["physical"]
            return total, metrics
        data_loss, reconstruction_mse = super().forward_loss(
            latents, y, m_lens, geometry=geometry, contact_states=contact_states,
            diffusion_objective=self.diffusion_objective,
            conditioning_demanding_probability=self.conditioning_demanding_probability, return_diagnostics=True,
        )
        if decoder is None:
            if return_terms:
                return data_loss, {}, data_loss, data_loss.new_zeros(())
            return data_loss, {"data_loss": data_loss.detach(),
                               "native_reconstruction_mse": reconstruction_mse.detach()}
        if mean is None or std is None or geometry is None or contact_states is None:
            raise ValueError("physics likelihood requires mean, std, geometry and contact states")
        if contact_calibration is None:
            raise ValueError("physics likelihood requires fixed physical calibration scales")

        predicted_motion, physics_nll, metrics, sequence_t = self.differentiable_physics_proxy(
            latents, y, m_lens, decoder=decoder, mean=mean, std=std, geometry=geometry,
            contact_states=contact_states, contact_calibration=contact_calibration,
        )
        total = data_loss + physics_nll
        metrics.update(data_loss=data_loss.detach(), native_reconstruction_mse=reconstruction_mse.detach(),
                       physics_nll=physics_nll.detach(),
                       physics_timestep_mean=sequence_t.float().mean().detach(),
                       physics_timesteps=sequence_t.detach())
        if return_terms:
            return total, metrics, data_loss, physics_nll
        return total, metrics

    def canonical_shared_loss(self, latents, captions, token_lengths, geometry, contact_states, *,
                              decoder, mean, std, scales, coefficient, **sampling):
        """Explicit opt-in shared regularized objective; legacy forward_loss is unchanged."""
        from models.canonical_objective import shared_objective
        if coefficient is None or not math.isfinite(float(coefficient)) or coefficient < 0:
            raise ValueError("a finite nonnegative calibrated coefficient is required")
        return shared_objective(self, latents, captions, token_lengths, geometry, contact_states,
            decoder=decoder, mean=mean, std=std, scales=scales, coefficient=coefficient, **sampling)

    @staticmethod
    def decoder_time_major(decoded):
        if decoded.ndim != 3:
            raise ValueError("the frozen AE decoder must return a rank-3 tensor")
        if decoded.shape[-1] == 67:
            return decoded
        if decoded.shape[1] == 67:
            return decoded.transpose(1, 2)
        raise ValueError(f"expected decoder output with 67 motion channels, got {tuple(decoded.shape)}")

    def full_mask_probe(self, clean_sequence, captions, token_lengths, sequence_t,
                        geometry, contact_states, noise=None):
        """Sample independent physics timesteps/noise with all valid latents masked."""
        batch, tokens, channels = clean_sequence.shape
        padding_mask = ~lengths_to_mask(token_lengths, tokens)
        with torch.no_grad():
            cond_vector = self.encode_text(captions)
        masked = torch.where(
            padding_mask.unsqueeze(-1), torch.zeros_like(clean_sequence),
            self.mask_latent.repeat(batch, tokens, 1),
        )
        contact = self.contact_tokens(geometry, contact_states, padding_mask)
        hidden = self.forward(masked, cond_vector, padding_mask, contact=contact)
        indices = (~padding_mask).reshape(-1).nonzero(as_tuple=True)[0]
        token_t = sequence_t[:, None].expand(batch, tokens).reshape(-1)[indices]
        token_noise = None if noise is None else noise.reshape(batch * tokens, channels)[indices]
        noisy = self.DiffMLPs.train_diffusion.q_sample(
            clean_sequence.reshape(batch * tokens, channels)[indices], token_t, noise=token_noise
        )
        return indices, noisy, token_t, hidden.reshape(batch * tokens, -1)[indices]

    def differentiable_physics_proxy(self, latents, captions, token_lengths, *, decoder, mean, std,
                                     geometry, contact_states, contact_calibration,
                                     sequence_t=None, noise=None):
        """Run the production full-mask, two-call DDIM and frozen-decoder estimator.

        Explicit sequence timesteps and full latent noise are a deterministic test seam;
        omitting either preserves the native stochastic path.
        """
        clean_sequence = latents.permute(0, 2, 1)
        batch, tokens, channels = clean_sequence.shape
        if sequence_t is None:
            sequence_t = torch.randint(
                self.DiffMLPs.train_diffusion.num_timesteps, (batch,), device=clean_sequence.device
            )
        else:
            sequence_t = torch.as_tensor(sequence_t, device=clean_sequence.device, dtype=torch.long)
            if sequence_t.shape != (batch,):
                raise ValueError("sequence_t must have shape [B]")
        if noise is not None:
            noise = torch.as_tensor(noise, device=clean_sequence.device, dtype=clean_sequence.dtype)
            if noise.shape == latents.shape:
                noise = noise.permute(0, 2, 1)
            if noise.shape != clean_sequence.shape:
                raise ValueError("proxy noise must match latent shape [B, C, L] or [B, L, C]")
        condition_geometry = geometry
        if geometry.ndim == 3 and geometry.shape[1:] == (2, 6):
            condition_geometry = geometry.reshape(batch, 12)
        indices, noisy, token_t, token_cond = self.full_mask_probe(
            clean_sequence, captions, token_lengths, sequence_t, condition_geometry,
            contact_states, noise=noise
        )
        padding = ~lengths_to_mask(token_lengths, tokens)
        direct = self.direct_contact(contact_states, padding)
        if direct is not None:
            direct = direct.reshape(batch * tokens, 56)[indices]
        estimated_tokens = self.DiffMLPs.ddim_x0(
            noisy, token_t, token_cond, reduced_steps=self.physics_ddim_steps, s=direct
        )
        predicted_sequence = clean_sequence.reshape(batch * tokens, channels).index_copy(
            0, indices, estimated_tokens
        ).reshape(batch, tokens, channels)
        predicted_latents = predicted_sequence.permute(0, 2, 1)
        predicted_motion = self.decoder_time_major(decoder(predicted_latents))
        physics_nll, metrics = self.physics_nll(
            predicted_motion, frame_lengths=token_lengths * 4, mean=mean, std=std,
            sequence_t=sequence_t, geometry=geometry, contact_states=contact_states,
            contact_calibration=contact_calibration,
        )
        return predicted_motion, physics_nll, metrics, sequence_t

    @staticmethod
    def contact_sticking_residual(joints, geometry, states, lengths, *,
                                  contact_calibration, ground_height=0.0,
                                  return_terms=False, variance_scale=None, additive_variance=None, full_geometry=False):
        """Reference Eq. (51): standardized support height, pitch and velocity residuals."""
        batch, frames = joints.shape[:2]
        device, dtype = joints.device, joints.dtype
        # Stop the direct measurement-residual path; geometry-conditioned generation
        # still carries its separate gradient to the geometry posterior.
        if variance_scale is None:
            variance_scale = torch.ones(batch, device=device, dtype=dtype)
        else:
            variance_scale = torch.as_tensor(variance_scale, device=device, dtype=dtype)
            if variance_scale.shape != (batch,) or not torch.isfinite(variance_scale).all() or not (variance_scale > 0).all():
                raise ValueError("variance_scale must be positive finite [B]")
        scale_frame = variance_scale[:, None, None]
        log_scale_frame = scale_frame.log()
        if not full_geometry:
            geometry = geometry.detach()
        def fixed_scale(name):
            return torch.as_tensor(contact_calibration[name], device=device, dtype=dtype).detach()

        valid = torch.arange(frames, device=device)[None, None] < lengths[:, None, None]
        ankle_ids = (FOOT_JOINTS["left"][0], FOOT_JOINTS["right"][0])
        toe_ids = (FOOT_JOINTS["left"][1], FOOT_JOINTS["right"][1])
        ankle = torch.stack((joints[:, :, ankle_ids[0]], joints[:, :, ankle_ids[1]]), dim=1)
        toe = torch.stack((joints[:, :, toe_ids[0]], joints[:, :, toe_ids[1]]), dim=1)
        ankle = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
        unit_x = torch.zeros_like(ankle)
        unit_x[..., 0] = 1.0
        toe = torch.where(valid[..., None], toe, ankle + unit_x)
        points = support_point_positions(
            ankle.reshape(batch * 2, frames, 3), toe.reshape(batch * 2, frames, 3),
            geometry.reshape(batch * 2, GEOMETRY_DIM),
        ).reshape(batch, 2, frames, 3, 3)

        point_index = support_indices(states)
        selected = points.gather(
            3, point_index[..., None, None].expand(-1, -1, -1, 1, 3)
        ).squeeze(3)
        height = selected[..., 1] - float(ground_height)
        air = states == 0
        height_mean = torch.where(air, fixed_scale("air_height_mean"), torch.zeros_like(height))
        height_sd = torch.where(air, fixed_scale("air_height_sd"), fixed_scale("contact_height_sd"))
        height_z2 = ((height - height_mean) / height_sd).square()
        height_term = (height_z2 * valid.to(dtype)).sum((1, 2))
        if additive_variance is not None:
            h_add = torch.where(
                air,
                additive_variance["air_height"][:, None, None],
                additive_variance["contact_height"][:, None, None],
            )
            height_var = height_sd.square() + h_add
            height_nll = ((0.5 * (height - height_mean).square() / height_var + 0.5 * height_var.log()
                           + 0.5 * math.log(2.0 * math.pi)) * valid.to(dtype)).sum((1, 2))
        else:
            height_nll = ((0.5 * height_z2 / scale_frame + height_sd.log() + 0.5 * log_scale_frame + 0.5 * math.log(2.0 * math.pi))
                          * valid.to(dtype)).sum((1, 2))

        _, _, _, pitch = foot_frame(
            ankle.reshape(batch * 2, frames, 3), toe.reshape(batch * 2, frames, 3)
        )
        pitch = pitch.reshape(batch, 2, frames)
        flat_angle = flat_ankle_to_toe_angle(geometry.reshape(batch * 2, GEOMETRY_DIM)).reshape(batch, 2)
        if not torch.isfinite(flat_angle).all():
            raise ValueError("flat-pitch target is undefined for this geometry sample")
        flat = (states == 1) | (states == 2)
        pitch_mean = torch.where(
            flat, flat_angle[..., None], fixed_scale("other_pitch_mean")
        )
        pitch_sd = torch.where(
            flat, fixed_scale("flat_pitch_sd"), fixed_scale("other_pitch_sd")
        )
        pitch_z2 = ((pitch - pitch_mean) / pitch_sd).square()
        pitch_term = (pitch_z2 * valid.to(dtype)).sum((1, 2))
        if additive_variance is not None:
            p_add = torch.where(
                flat,
                additive_variance["flat_pitch"][:, None, None],
                additive_variance["other_pitch"][:, None, None],
            )
            pitch_var = pitch_sd.square() + p_add
            pitch_nll = ((0.5 * (pitch - pitch_mean).square() / pitch_var + 0.5 * pitch_var.log()
                          + 0.5 * math.log(2.0 * math.pi)) * valid.to(dtype)).sum((1, 2))
        else:
            pitch_nll = ((0.5 * pitch_z2 / scale_frame + pitch_sd.log() + 0.5 * log_scale_frame + 0.5 * math.log(2.0 * math.pi))
                         * valid.to(dtype)).sum((1, 2))

        velocity_term = torch.zeros_like(height_term)
        velocity_nll = torch.zeros_like(height_term)
        if frames > 1:
            previous, current = states[:, :, :-1], states[:, :, 1:]
            destination = support_indices(current)
            current_xyz = points[:, :, 1:].gather(
                3, destination[..., None, None].expand(-1, -1, -1, 1, 3)
            ).squeeze(3)
            previous_xyz = points[:, :, :-1].gather(
                3, destination[..., None, None].expand(-1, -1, -1, 1, 3)
            ).squeeze(3)
            velocity = (current_xyz[..., (0, 2)] - previous_xyz[..., (0, 2)]) / 0.05
            transition_class = classify_contact_transitions(previous, current)
            sticking = transition_class == STICK
            sliding = transition_class == SLIDE
            scale = torch.where(
                sticking, fixed_scale("stick_speed_sd"),
                torch.where(sliding, fixed_scale("slide_speed_sd"), fixed_scale("free_speed_sd")),
            )
            valid_step = (valid[:, :, 1:] & valid[:, :, :-1]).to(dtype)
            velocity_z2 = (velocity / scale[..., None]).square()
            velocity_term = (velocity_z2.sum(-1) * valid_step).sum((1, 2))
            if additive_variance is not None:
                v_add = torch.where(
                    sticking, additive_variance["stick_speed"][:, None, None],
                    torch.where(sliding, additive_variance["slide_speed"][:, None, None],
                                additive_variance["free_speed"][:, None, None]),
                )
                vel_var = scale.square() + v_add
                velocity_nll = ((0.5 * velocity.square() / vel_var[..., None] + 0.5 * vel_var[..., None].log()
                                 + 0.5 * math.log(2.0 * math.pi)).sum(-1) * valid_step).sum((1, 2))
            else:
                velocity_nll = ((0.5 * velocity_z2 / scale_frame[..., None] + scale[..., None].log() + 0.5 * log_scale_frame[..., None]
                                 + 0.5 * math.log(2.0 * math.pi)).sum(-1)
                                * valid_step).sum((1, 2))
        if return_terms:
            return {"height": height_term, "pitch": pitch_term, "velocity": velocity_term,
                    "height_nll": height_nll, "pitch_nll": pitch_nll,
                    "velocity_nll": velocity_nll}
        return height_term + pitch_term + velocity_term

    def ground_penetration_nll(self, joints, lengths, sequence_t, *, return_per_sequence=False):
        """Historical PIDM probit virtual-observation likelihood for ground clearance."""
        batch, frames = joints.shape[:2]
        device = joints.device
        lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
        sequence_t = torch.as_tensor(sequence_t, device=device, dtype=torch.long)
        valid = torch.arange(frames, device=device)[None] < lengths[:, None]
        # Four ankle/toe joint-center proxies; this term is independent of inferred contact state.
        foot_y = joints[..., [7, 10, 8, 11], 1]
        bias = torch.as_tensor(PENETRATION_HEIGHT_BIAS_M, device=device, dtype=foot_y.dtype)
        sigma = torch.as_tensor(PENETRATION_HEIGHT_SIGMA_M, device=device, dtype=foot_y.dtype)
        alpha_bar = torch.as_tensor(
            self.DiffMLPs.train_diffusion.alphas_cumprod, device=device, dtype=foot_y.dtype
        )
        sigma_t = sigma / alpha_bar[sequence_t].sqrt()
        safe_y = torch.where(valid[..., None], foot_y, bias)
        point_nll = -torch.special.log_ndtr((safe_y - bias) / sigma_t[:, None, None])
        point_nll = point_nll * valid[..., None].to(point_nll.dtype)
        per_sequence = point_nll.sum(dim=(1, 2))
        result = per_sequence.mean()
        return (result, per_sequence) if return_per_sequence else result

    def physics_variance(self, sequence_t, device, dtype):
        import numpy as np
        diffusion = self.DiffMLPs.train_diffusion
        schedule = torch.as_tensor(np.exp(diffusion.posterior_log_variance_clipped), device=device, dtype=dtype)
        t = torch.as_tensor(sequence_t, device=device, dtype=torch.long)
        if t.ndim != 1 or not ((t >= 0) & (t < len(schedule))).all():
            raise ValueError("invalid diffusion timestep")
        return schedule[t]

    def physics_nll(self, predicted_motion, *, frame_lengths, mean, std,
                    sequence_t, geometry, contact_states, contact_calibration):
        if predicted_motion.ndim != 3 or predicted_motion.shape[-1] != 67:
            raise ValueError("expected HumanML3D motion with shape [B, F, 67]")
        batch, frames, _ = predicted_motion.shape
        device = predicted_motion.device
        motion = predicted_motion.float()
        mean = torch.as_tensor(mean, device=device, dtype=motion.dtype)
        std = torch.as_tensor(std, device=device, dtype=motion.dtype)
        lengths = torch.as_tensor(frame_lengths, device=device, dtype=torch.long)
        if lengths.shape != (batch,) or not ((lengths > 0) & (lengths <= frames)).all():
            raise ValueError("frame lengths must lie in [1, F]")
        physical_motion = motion * std[None, None, :] + mean[None, None, :]
        joints = recover_from_ric(physical_motion, 22)
        variance_scale = None
        additive = None
        if self.physical_variance == "pidm":
            variance_scale = self.physics_variance(sequence_t, device, motion.dtype) / self.c_pidm
        elif self.physical_variance == "additive":
            t = torch.as_tensor(sequence_t, device=device, dtype=torch.long)
            additive = {k: torch.as_tensor(v, device=device, dtype=motion.dtype)[t]
                        for k, v in self.additive_schedule.items()}
        contact_terms = self.contact_sticking_residual(
            joints, geometry.reshape(batch, 2, -1), contact_states[..., :frames], lengths,
            contact_calibration=contact_calibration, return_terms=True,
            variance_scale=variance_scale, additive_variance=additive,
            full_geometry=self.geometry_gradient == "full",
        )
        physics_per_sequence = (contact_terms["height_nll"] + contact_terms["pitch_nll"]
                                + contact_terms["velocity_nll"])
        if self.penetration:
            _, penetration_per_sequence = self.ground_penetration_nll(
                joints, lengths, sequence_t, return_per_sequence=True)
            physics_per_sequence = physics_per_sequence + penetration_per_sequence
        physics_nll = physics_per_sequence.mean().float()
        valid_frames = torch.arange(frames, device=device)[None] < lengths[:, None]
        foot_y = joints.detach()[..., [7, 10, 8, 11], 1]
        valid_heights = foot_y[valid_frames[..., None].expand_as(foot_y)]
        penetration = torch.relu(-valid_heights)
        metrics = {
            "contact_nll": physics_nll.detach(),
            "contact_height_nll_graph": contact_terms["height_nll"].mean(),
            "contact_pitch_nll_graph": contact_terms["pitch_nll"].mean(),
            "contact_velocity_nll_graph": contact_terms["velocity_nll"].mean(),
            "contact_height_nll_per_sequence_graph": contact_terms["height_nll"],
            "contact_pitch_nll_per_sequence_graph": contact_terms["pitch_nll"],
            "contact_velocity_nll_per_sequence_graph": contact_terms["velocity_nll"],
            "contact_height_residual": contact_terms["height"].mean().detach(),
            "contact_pitch_residual": contact_terms["pitch"].mean().detach(),
            "contact_velocity_residual": contact_terms["velocity"].mean().detach(),
            "foot_pen_mean": penetration.mean(),
            "foot_pen_max": penetration.max(),
            "foot_pen_rate": (valid_heights < -0.001).float().mean(),
        }
        return physics_nll, metrics


def physmard_ddpm_xl(**kwargs):
    return PhysMARD(latent_dim=1024, ff_size=4096, num_layers=1, num_heads=16,
                    dropout=0.2, clip_dim=512, diffmlps_model="DDPM-XL",
                    diffmlps_batch_mul=4, cond_drop_prob=0.1, **kwargs)


def physmard_manuscript(**kwargs):
    return physmard_ddpm_xl(contact_attention_heads=8, **kwargs)
