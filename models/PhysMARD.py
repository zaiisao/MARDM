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

FOOT_JOINTS = {"left": (7, 10), "right": (8, 11)}
PENETRATION_HEIGHT_BIAS_M = -0.001482228
PENETRATION_HEIGHT_SIGMA_M = 0.0017036806


class PhysMARD(MARDM):
    """MARDM with the reference Eq. (51) generated-motion likelihood."""

    def __init__(self, *args, physics_ddim_steps=0, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.contact_conditioning or self.DiffMLPs.prediction != "xstart":
            raise ValueError("PhysMARD requires contact conditioning and direct xstart DDPM")
        self.physics_ddim_steps = int(physics_ddim_steps)

    def forward_loss(self, latents, y, m_lens, *, decoder=None, mean=None, std=None,
                     geometry=None, contact_states=None, contact_calibration=None,
                     return_terms=False, return_penetration_terms=False):
        data_loss, reconstruction_mse = super().forward_loss(
            latents, y, m_lens, geometry=geometry, contact_states=contact_states,
            diffusion_objective="nelbo", return_diagnostics=True,
        )
        if decoder is None:
            if return_terms:
                zero = data_loss.new_zeros(())
                return data_loss, {}, data_loss, zero
            return data_loss, {"data_loss": data_loss.detach(),
                               "native_reconstruction_mse": reconstruction_mse.detach()}
        if mean is None or std is None or geometry is None or contact_states is None:
            raise ValueError("physics likelihood requires mean, std, geometry and contact states")
        if contact_calibration is None:
            raise ValueError("physics likelihood requires fixed physical calibration scales")

        clean_sequence = latents.permute(0, 2, 1)
        batch, tokens, channels = clean_sequence.shape
        sequence_t = torch.randint(
            self.DiffMLPs.train_diffusion.num_timesteps, (batch,), device=clean_sequence.device
        )
        indices, noisy, token_t, token_cond = self.full_mask_probe(
            clean_sequence, y, m_lens, sequence_t, geometry, contact_states
        )
        estimated_tokens = self.DiffMLPs.ddim_x0(
            noisy, token_t, token_cond, reduced_steps=self.physics_ddim_steps
        )
        predicted_sequence = clean_sequence.reshape(batch * tokens, channels).index_copy(
            0, indices, estimated_tokens
        ).reshape(batch, tokens, channels)
        predicted_latents = predicted_sequence.permute(0, 2, 1)
        predicted_motion = self.decoder_time_major(decoder(predicted_latents))
        contact_nll, penetration_nll, metrics = self.physics_nll(
            predicted_motion, frame_lengths=m_lens * 4, mean=mean, std=std,
            sequence_t=sequence_t, geometry=geometry, contact_states=contact_states,
            contact_calibration=contact_calibration,
        )
        total = data_loss + contact_nll + penetration_nll
        metrics.update(data_loss=data_loss.detach(), native_reconstruction_mse=reconstruction_mse.detach(),
                       physics_nll=(contact_nll + penetration_nll).detach(),
                       physics_timestep_mean=sequence_t.float().mean().detach())
        if return_terms and return_penetration_terms:
            return total, metrics, data_loss, contact_nll, penetration_nll
        if return_terms:
            return total, metrics, data_loss, contact_nll + penetration_nll
        return total, metrics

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
                        geometry, contact_states):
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
        noisy = self.DiffMLPs.train_diffusion.q_sample(
            clean_sequence.reshape(batch * tokens, channels)[indices], token_t
        )
        return indices, noisy, token_t, hidden.reshape(batch * tokens, -1)[indices]

    @staticmethod
    def contact_sticking_residual(joints, geometry, states, lengths, *,
                                  contact_calibration, ground_height=0.0,
                                  return_terms=False):
        """Reference Eq. (51): standardized support height, pitch and velocity residuals."""
        batch, frames = joints.shape[:2]
        device, dtype = joints.device, joints.dtype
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

        point_index = torch.where(states >= 5, 2, 1)
        selected = points.gather(
            3, point_index[..., None, None].expand(-1, -1, -1, 1, 3)
        ).squeeze(3)
        height = selected[..., 1] - float(ground_height)
        air = states == 0
        height_mean = torch.where(air, fixed_scale("air_height_mean"), torch.zeros_like(height))
        height_sd = torch.where(air, fixed_scale("air_height_sd"), fixed_scale("contact_height_sd"))
        height_z2 = ((height - height_mean) / height_sd).square()
        height_term = (height_z2 * valid.to(dtype)).sum((1, 2))
        height_nll = ((0.5 * height_z2 + height_sd.log() + 0.5 * math.log(2.0 * math.pi))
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
        pitch_nll = ((0.5 * pitch_z2 + pitch_sd.log() + 0.5 * math.log(2.0 * math.pi))
                     * valid.to(dtype)).sum((1, 2))

        velocity_term = torch.zeros_like(height_term)
        velocity_nll = torch.zeros_like(height_term)
        if frames > 1:
            previous, current = states[:, :, :-1], states[:, :, 1:]
            destination = torch.where(current >= 5, 2, 1)
            current_xyz = points[:, :, 1:].gather(
                3, destination[..., None, None].expand(-1, -1, -1, 1, 3)
            ).squeeze(3)
            previous_xyz = points[:, :, :-1].gather(
                3, destination[..., None, None].expand(-1, -1, -1, 1, 3)
            ).squeeze(3)
            velocity = (current_xyz[..., (0, 2)] - previous_xyz[..., (0, 2)]) / 0.05
            same_region = (
                (((previous >= 1) & (previous <= 2)) & ((current >= 1) & (current <= 2)))
                | (((previous >= 3) & (previous <= 4)) & ((current >= 3) & (current <= 4)))
                | ((previous >= 5) & (current >= 5))
            )
            sticking = (previous == current) & (
                (current == 1) | (current == 3) | (current == 5)
            )
            sliding = same_region & ~sticking
            scale = torch.where(
                sticking, fixed_scale("stick_speed_sd"),
                torch.where(sliding, fixed_scale("slide_speed_sd"), fixed_scale("free_speed_sd")),
            )
            valid_step = (valid[:, :, 1:] & valid[:, :, :-1]).to(dtype)
            velocity_z2 = (velocity / scale[..., None]).square()
            velocity_term = (velocity_z2.sum(-1) * valid_step).sum((1, 2))
            velocity_nll = ((0.5 * velocity_z2 + scale[..., None].log()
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
        contact_terms = self.contact_sticking_residual(
            joints, geometry.reshape(batch, 2, -1), contact_states[..., :frames], lengths,
            contact_calibration=contact_calibration, return_terms=True,
        )
        physics_per_sequence = (contact_terms["height_nll"] + contact_terms["pitch_nll"]
                                + contact_terms["velocity_nll"])
        contact_nll = physics_per_sequence.mean().float()
        penetration_nll, penetration_per_sequence = self.ground_penetration_nll(
            joints, lengths, sequence_t, return_per_sequence=True
        )
        penetration_nll = penetration_nll.float()
        valid_frames = torch.arange(frames, device=device)[None] < lengths[:, None]
        foot_y = joints.detach()[..., [7, 10, 8, 11], 1]
        valid_heights = foot_y[valid_frames[..., None].expand_as(foot_y)]
        penetration = torch.relu(-valid_heights)
        metrics = {
            "contact_nll": contact_nll.detach(),
            "penetration_nll": penetration_nll.detach(),
            "penetration_nll_per_sequence": penetration_per_sequence.detach(),
            "contact_height_residual": contact_terms["height"].mean().detach(),
            "contact_pitch_residual": contact_terms["pitch"].mean().detach(),
            "contact_velocity_residual": contact_terms["velocity"].mean().detach(),
            "foot_pen_mean": penetration.mean(),
            "foot_pen_max": penetration.max(),
            "foot_pen_rate": (valid_heights < -0.001).float().mean(),
        }
        return contact_nll, penetration_nll, metrics


def physmard_ddpm_xl(**kwargs):
    return PhysMARD(latent_dim=1024, ff_size=4096, num_layers=1, num_heads=16,
                    dropout=0.2, clip_dim=512, diffmlps_model="DDPM-XL",
                    diffmlps_batch_mul=4, cond_drop_prob=0.1, **kwargs)


def physmard_manuscript(**kwargs):
    return physmard_ddpm_xl(contact_attention_heads=8, **kwargs)
