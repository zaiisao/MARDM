import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import math
import numpy as np
from diffusions.diffusion import create_diffusion
from diffusions.transport import create_transport, Sampler
from models.pidm_ddim import ddim_sample_x0
from models.nelbo import continuous_token_vlb, reduce_sequence_vlb


def pidm_diffusion_parameters(diffusion, device, dtype=torch.float32):
    """Prepare the arrays consumed by the repository's differentiable PIDM DDIM."""
    to_tensor = lambda values: torch.as_tensor(values, device=device, dtype=dtype)
    alphas = 1.0 - diffusion.betas
    return {
        'alphas': to_tensor(alphas),
        'alphas_prod': to_tensor(diffusion.alphas_cumprod),
        'sqrt_recip_alphas_cumprod': to_tensor(diffusion.sqrt_recip_alphas_cumprod),
        'sqrt_recipm1_alphas_cumprod': to_tensor(diffusion.sqrt_recipm1_alphas_cumprod),
        'posterior_mean_coef1': to_tensor(diffusion.posterior_mean_coef1),
        'posterior_mean_coef2': to_tensor(diffusion.posterior_mean_coef2),
        'sqrt_recip_alphas': to_tensor(np.sqrt(1.0 / alphas)),
        'noise_mean_coeff': to_tensor(
            np.sqrt(1.0 / alphas) * (1.0 - alphas)
            / np.sqrt(1.0 - diffusion.alphas_cumprod)
        ),
    }

#################################################################################
#                                     DiffMLPs                                  #
#################################################################################
class DiffMLPs_DDPM(nn.Module):
    def __init__(self, target_channels, z_channels, depth, width, num_sampling_steps,
                 learn_sigma=False, use_kl=False, prediction='epsilon'):
        super(DiffMLPs_DDPM, self).__init__()
        if prediction not in ('epsilon', 'xstart'):
            raise ValueError("prediction must be 'epsilon' or 'xstart'")
        self.prediction = prediction
        self.in_channels = target_channels
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=target_channels * 2 if learn_sigma else target_channels,
            z_channels=z_channels,
            num_res_blocks=depth,
        )

        predict_xstart = prediction == 'xstart'
        self.train_diffusion = create_diffusion(
            timestep_respacing="", noise_schedule="cosine", use_kl=use_kl,
            predict_xstart=predict_xstart,
        )
        self.gen_diffusion = create_diffusion(
            timestep_respacing=num_sampling_steps, noise_schedule="cosine",
            use_kl=use_kl, predict_xstart=predict_xstart,
        )

    def forward(self, target, z, mask=None, t=None, s=None, *, return_prediction=False, return_vlb=False):
        """Native diffusion loss; optionally expose its actual xstart prediction.

        Capture only the tensor returned by the existing model call, with no
        change to random draws, timesteps, denoiser or reduction.
        """
        if return_prediction and (self.prediction != "xstart"
                or self.train_diffusion.loss_type.name != "MSE"
                or self.train_diffusion.model_var_type.name not in ("FIXED_SMALL", "FIXED_LARGE")):
            raise ValueError("shared prediction requires fixed-variance native xstart MSE")
        if return_vlb and (not return_prediction
                or self.train_diffusion.model_var_type.name != "FIXED_SMALL"
                or self.train_diffusion.model_mean_type.name != "START_X"):
            raise ValueError("VLB capture requires fixed-small xstart prediction capture")
        if t is None:
            t = torch.randint(0, self.train_diffusion.num_timesteps,
                              (target.shape[0],), device=target.device)
        model_kwargs = dict(c=z)
        if s is not None:
            model_kwargs["s"] = s
        predictions = []
        noisy_inputs = []

        def capture_prediction(*args, **kwargs):
            output = self.net(*args, **kwargs)
            predictions.append(output)
            if return_vlb:
                noisy_inputs.append(args[0])
            return output

        denoiser = capture_prediction if return_prediction else self.net
        loss_dict = self.train_diffusion.training_losses(denoiser, target, t, model_kwargs)
        loss = loss_dict["loss"]
        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()
        loss = loss.mean()
        if return_prediction:
            if len(predictions) != 1 or predictions[0].shape != target.shape:
                raise RuntimeError("native loss did not produce exactly one xstart tensor")
            if return_vlb:
                token_vlb = continuous_token_vlb(target, noisy_inputs[0], predictions[0],
                                                 t, self.train_diffusion)
                return loss, predictions[0], token_vlb
            return loss, predictions[0]
        return loss

    def nelbo_loss(self, target, z, sequence_ids, num_sequences, batch_mul=1,
                   timesteps=None, noise=None, timestep_weights=None, s=None):
        """Monte Carlo estimate of the continuous Gaussian diffusion NELBO terms.

        Timestep sampling is uniform, so each sampled term is weighted by T.
        Repeated token samples are averaged per token before valid tokens are
        summed per sequence. The parameter-independent terminal prior is omitted.
        """
        diffusion = self.train_diffusion
        count = target.shape[0]
        if timesteps is None:
            timesteps = torch.randint(diffusion.num_timesteps, (count,), device=target.device)
        else:
            timesteps = torch.as_tensor(timesteps, device=target.device, dtype=torch.long)
            if timesteps.shape != (count,):
                raise ValueError("timesteps must have shape [number of token samples]")
        if noise is None:
            noise = torch.randn_like(target)
        elif noise.shape != target.shape:
            raise ValueError("noise must match target shape")
        noisy = diffusion.q_sample(target, timesteps, noise=noise)
        model_kwargs = dict(c=z)
        if s is not None:
            model_kwargs["s"] = s
        prediction = self.net(noisy, timesteps, **model_kwargs)
        token_terms = continuous_token_vlb(target, noisy, prediction, timesteps, diffusion)
        loss, per_sequence = reduce_sequence_vlb(
            token_terms, sequence_ids, num_sequences, batch_mul,
            diffusion.num_timesteps, timestep_weights=timestep_weights,
        )
        reconstruction_mse = (prediction - target).square().mean()
        return loss, reconstruction_mse

    def ddim_x0(self, x_t, t, z, reduced_steps=0, s=None):
        """Differentiable PIDM DDIM estimate of clean motion latents."""
        diffusion = self.train_diffusion
        net = diffusion._wrap_model(self.net)
        diff_dict = pidm_diffusion_parameters(diffusion, x_t.device)
        return ddim_sample_x0(
            x_t, t, lambda x, step: net(x, step, c=z, **({"s": s} if s is not None else {})), x_t.shape,
            reduced_steps, 0.0, diff_dict,
            model_pred_mode='x0' if self.prediction == 'xstart' else 'eps',
        )

    def sample(self, z, temperature=1.0, cfg=1.0, s=None):
        device = z.device
        if not cfg == 1.0:
            noise = torch.randn(z.shape[0] // 2, self.in_channels).to(device)
            noise = torch.cat([noise, noise], dim=0)
            model_kwargs = dict(c=z, cfg_scale=cfg)
            sample_fn = self.net.forward_with_cfg
        else:
            noise = torch.randn(z.shape[0], self.in_channels).to(device)
            model_kwargs = dict(c=z)
            sample_fn = self.net.forward

        if s is not None:
            model_kwargs["s"] = s

        sampled_token_latent = self.gen_diffusion.p_sample_loop(
            sample_fn, noise.shape, noise, clip_denoised=False, model_kwargs=model_kwargs, progress=False,
            temperature=temperature
        )

        return sampled_token_latent

class DiffMLPs_SiT(nn.Module):
    def __init__(self, target_channels, z_channels, depth, width):
        super(DiffMLPs_SiT, self).__init__()
        self.in_channels = target_channels
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=target_channels,
            z_channels=z_channels,
            num_res_blocks=depth,
        )

        self.train_diffusion = create_transport() # default to linear, velocity prediction
        self.gen_diffusion = Sampler(self.train_diffusion)

    def forward(self, target, z, mask=None):
        model_kwargs = dict(c=z)
        loss_dict = self.train_diffusion.training_losses(self.net, target, model_kwargs)
        loss = loss_dict["loss"]
        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()
        return loss.mean()

    def sample(self, z, temperature=1.0, cfg=1.0):
        device = z.device
        if not cfg == 1.0:
            noise = torch.randn(z.shape[0] // 2, self.in_channels).to(device)
            noise = torch.cat([noise, noise], dim=0)
            model_kwargs = dict(c=z, cfg_scale=cfg)
            model_fn = self.net.forward_with_cfg
        else:
            noise = torch.randn(z.shape[0], self.in_channels).to(device)
            model_kwargs = dict(c=z)
            model_fn = self.net.forward
        sample_fn = self.gen_diffusion.sample_ode()  # default to ode sampling
        sampled_token_latent = sample_fn(noise, model_fn, **model_kwargs)[-1]
        return sampled_token_latent

#################################################################################
#                                  DiffMLPs Zoos                                #
#################################################################################
def diffmlps_ddpm_xl(**kwargs):
    return DiffMLPs_DDPM(depth=16, width=1792, num_sampling_steps="50", learn_sigma=False, **kwargs)
def diffmlps_sit_xl(**kwargs):
    return DiffMLPs_SiT(depth=16, width=1792, **kwargs)

DiffMLPs_models = {
    'DDPM-XL': diffmlps_ddpm_xl, 'SiT-XL': diffmlps_sit_xl,
}

#################################################################################
#                                Inner Architectures                            #
#################################################################################
def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(
        self,
        channels
    ):
        super().__init__()
        self.channels = channels

        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True)
        )

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SimpleMLPAdaLN(nn.Module):
    """
    The MLP for Diffusion Loss.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param z_channels: channels in the condition.
    :param num_res_blocks: number of residual blocks per downsample.
    """

    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        z_channels,
        num_res_blocks,
        grad_checkpointing=False
    ):
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.grad_checkpointing = grad_checkpointing

        self.time_embed = TimestepEmbedder(model_channels)
        self.cond_embed = nn.Linear(z_channels, model_channels)
        self.contact_embed = None
        self.velocity_embed = None

        self.input_proj = nn.Linear(in_channels, model_channels)

        res_blocks = []
        for i in range(num_res_blocks):
            res_blocks.append(ResBlock(
                model_channels,
            ))

        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayer(model_channels, out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.res_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def enable_direct_contact(self):
        if self.contact_embed is not None:
            raise RuntimeError("direct contact already enabled")
        self.contact_embed = nn.Linear(56, self.model_channels, bias=False).to(self.cond_embed.weight)
        nn.init.zeros_(self.contact_embed.weight)
        return self.contact_embed

    def enable_root_velocity(self):
        if self.velocity_embed is not None:
            raise RuntimeError("root velocity projection already enabled")
        self.velocity_embed = nn.Linear(8, self.model_channels, bias=False).to(self.cond_embed.weight)
        nn.init.zeros_(self.velocity_embed.weight)
        return self.velocity_embed

    def forward(self, x, t, c, s=None):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param t: a 1-D batch of timesteps.
        :param c: conditioning from AR transformer.
        :return: an [N x C x ...] Tensor of outputs.
        """
        x = self.input_proj(x)
        t = self.time_embed(t)
        c = self.cond_embed(c)

        y = t + c
        if s is not None:
            if self.contact_embed is None:
                raise ValueError("direct contact projection is not enabled")
            if s.shape[-1] == 64:
                if self.velocity_embed is None:
                    raise ValueError("root velocity projection is not enabled")
                y = y + self.contact_embed(s[..., :56]) + self.velocity_embed(s[..., 56:])
            else:
                y = y + self.contact_embed(s)

        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.res_blocks:
                x = checkpoint(block, x, y)
        else:
            for block in self.res_blocks:
                x = block(x, y)

        return self.final_layer(x, y)

    def forward_with_cfg(self, x, t, c, cfg_scale, s=None):
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, c, s=s)
        eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
