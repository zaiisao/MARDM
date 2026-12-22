import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import clip
import math
from functools import partial
from timm.models.vision_transformer import Mlp
from models.DiffMLPs import DiffMLPs_DDPM, DiffMLPs_models
from utils.eval_utils import eval_decorator
from utils.train_utils import lengths_to_mask, uniform, get_mask_subset_prob, cosine_schedule
from models.contact_conditioning import ContactConditioning, ContactCrossAttention, ordered_contact_features


def sample_training_mask(m_lens, token_count, *, rand_time=None, priorities=None,
                        non_pad_mask=None):
    """Select MAR targets from each sample's valid motion tokens.

    Optional random tensors expose the existing selection arithmetic for deterministic
    regression tests. With neither supplied, draw order and operations match training.
    """
    b = m_lens.shape[0]
    device = m_lens.device
    if non_pad_mask is None:
        non_pad_mask = lengths_to_mask(m_lens, token_count)
    if rand_time is None:
        rand_time = uniform((b,), device=device)
    if rand_time.shape != (b,):
        raise ValueError("rand_time must have shape [B]")
    rand_mask_probs = cosine_schedule(rand_time)
    num_masked = (m_lens * rand_mask_probs).round().clamp(min=1)
    num_masked = torch.minimum(num_masked, m_lens)
    if priorities is None:
        priorities = torch.rand((b, token_count), device=device)
    if priorities.shape != (b, token_count):
        raise ValueError("priorities must have shape [B, L]")
    priorities = priorities.masked_fill(~non_pad_mask, float('inf'))
    ranks = priorities.argsort(dim=-1).argsort(dim=-1)
    return non_pad_mask, ranks < num_masked.unsqueeze(-1)


def reorder_transformer_inputs(hidden, padding_mask, contact_context, contact_padding_mask,
                               mask, *, aligned_local=False):
    """Apply the existing mask-derived permutation and expose its actual condition inputs."""
    if mask is None:
        return hidden, padding_mask, contact_context, contact_padding_mask, None, None, None
    permutation = torch.argsort(mask.to(torch.float), dim=1)
    inverse = torch.argsort(permutation, dim=1)
    hidden = torch.gather(hidden, 1, permutation.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
    padding_mask = torch.gather(padding_mask, 1, permutation)
    key_permutation = None
    if contact_context is not None and aligned_local:
        if contact_context.shape[1] != 2 * hidden.shape[1]:
            raise ValueError("aligned contact context must contain two keys per motion token")
        key_permutation = permutation.repeat_interleave(2, dim=1)
        contact_context = torch.gather(
            contact_context, 1,
            key_permutation.unsqueeze(-1).expand(-1, -1, contact_context.shape[-1]),
        )
        if contact_padding_mask is not None:
            contact_padding_mask = torch.gather(contact_padding_mask, 1, key_permutation)
    return (hidden, padding_mask, contact_context, contact_padding_mask,
            permutation, inverse, key_permutation)

#################################################################################
#                                      MARDM                                    #
#################################################################################
class MARDM(nn.Module):
    def __init__(self, ae_dim, cond_mode, latent_dim=256, ff_size=1024, num_layers=8,
                 num_heads=4, dropout=0.2, clip_dim=512,
                 diffmlps_batch_mul=4, diffmlps_model='SiT-XL', cond_drop_prob=0.1,
                 clip_version='ViT-B/32', contact_conditioning=False,
                 contact_attention_heads=8, contact_attention_mode='global',
                 use_kl=False, prediction='epsilon', **kargs):
        super(MARDM, self).__init__()

        self.ae_dim = ae_dim
        self.latent_dim = latent_dim
        self.clip_dim = clip_dim
        self.dropout = dropout
        self.contact_conditioning = contact_conditioning
        if contact_attention_mode not in ('global', 'aligned_local'):
            raise ValueError("contact_attention_mode must be 'global' or 'aligned_local'")
        self.contact_attention_mode = contact_attention_mode

        self.cond_mode = cond_mode
        self.cond_drop_prob = cond_drop_prob

        if self.cond_mode == 'action':
            assert 'num_actions' in kargs
            self.num_actions = kargs.get('num_actions', 1)
            self.encode_action = partial(F.one_hot, num_classes=self.num_actions)
        # --------------------------------------------------------------------------
        # MAR Tranformer
        print('Loading MARTransformer...')
        self.input_process = InputProcess(self.ae_dim, self.latent_dim)
        self.position_enc = PositionalEncoding(self.latent_dim, self.dropout)

        self.MARTransformer = nn.ModuleList([
            MARTransBlock(self.latent_dim, num_heads, mlp_size=ff_size, drop_out=self.dropout,
                          contact_conditioning=contact_conditioning,
                          contact_attention_heads=contact_attention_heads,
                          contact_attention_mode=contact_attention_mode)
            for _ in range(num_layers)
        ])

        if self.cond_mode == 'text':
            self.cond_emb = nn.Linear(self.clip_dim, self.latent_dim)
        elif self.cond_mode == 'action':
            self.cond_emb = nn.Linear(self.num_actions, self.latent_dim)
        elif self.cond_mode == 'uncond':
            self.cond_emb = nn.Identity()
        else:
            raise KeyError("Unsupported condition mode!!!")

        self.mask_latent = nn.Parameter(torch.zeros(1, 1, self.ae_dim))
        self.contact_adapter = ContactConditioning(self.latent_dim) if contact_conditioning else None

        self.apply(self.__init_weights)
        for block in self.MARTransformer:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            if contact_conditioning:
                for attention in (block.geometry_cross_attn, block.contact_cross_attn):
                    nn.init.zeros_(attention.output.weight)
                    nn.init.zeros_(attention.output.bias)

        if self.cond_mode == 'text':
            print('Loading CLIP...')
            self.clip_version = clip_version
            self.clip_model = self.load_and_freeze_clip(clip_version)

        # --------------------------------------------------------------------------
        # DiffMLPs
        print('Loading DiffMLPs...')
        diffmlps_kwargs = dict(target_channels=self.ae_dim, z_channels=self.latent_dim)
        if diffmlps_model == 'DDPM-XL':
            diffmlps_kwargs.update(use_kl=use_kl, prediction=prediction)
        elif use_kl or prediction != 'epsilon':
            raise ValueError('use_kl and xstart prediction are supported only for DDPM.')
        self.DiffMLPs = DiffMLPs_models[diffmlps_model](**diffmlps_kwargs)
        self.diffmlps_batch_mul = diffmlps_batch_mul

    def __init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            if module.weight is not None:
                nn.init.ones_(module.weight)

    def load_and_freeze_clip(self, clip_version):
        clip_model, clip_preprocess = clip.load(clip_version, device='cpu', jit=False)
        assert torch.cuda.is_available()
        clip.model.convert_weights(clip_model)

        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False
        return clip_model

    def encode_text(self, raw_text):
        device = next(self.parameters()).device
        text = clip.tokenize(raw_text, truncate=True).to(device)
        feat_clip_text = self.clip_model.encode_text(text).float()
        return feat_clip_text

    def mask_cond(self, cond, force_mask=False):
        bs, d =  cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_drop_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_drop_prob).view(bs, 1)
            return cond * (1. - mask)
        else:
            return cond

    def enable_direct_only_contact(self):
        if self.contact_adapter is None or getattr(self.DiffMLPs.net, 'contact_embed', None) is None:
            raise ValueError('direct-only conditioning requires geometry and an enabled diffusion projection')
        self.direct_only_contact = True

    def direct_contact(self, states, padding_mask, root_velocity=None):
        if states is None or getattr(self.DiffMLPs.net, 'contact_embed', None) is None:
            if root_velocity is not None:
                raise ValueError('root velocity requires direct contact conditioning')
            return None
        contact = ordered_contact_features(states, ~padding_mask)
        if root_velocity is None:
            return contact
        from models.root_velocity_oracle import ordered_velocity
        if self.DiffMLPs.net.velocity_embed is None:
            raise ValueError('root velocity projection is not enabled')
        return torch.cat((contact, ordered_velocity(root_velocity, ~padding_mask)), dim=-1)

    def contact_tokens(self, geometry, contact_states, padding_mask):
        if geometry is None and contact_states is None:
            return None
        if geometry is None or contact_states is None or self.contact_adapter is None:
            raise ValueError('geometry and contact_states require contact_conditioning=True, together')
        if getattr(self, "direct_only_contact", False):
            return self.contact_adapter.geometry_tokens(geometry), None, None
        return self.contact_adapter(geometry, contact_states, padding_mask.shape[1], ~padding_mask)

    def forward(self, latents, cond, padding_mask, force_mask=False, mask=None, contact=None,
                trace_callback=None):
        cond = self.mask_cond(cond, force_mask=force_mask)
        x = self.input_process(latents)
        cond = self.cond_emb(cond)
        x = self.position_enc(x)
        geometry_context = contact_context = contact_padding_mask = None
        if contact is not None:
            geometry_context, contact_context, contact_padding_mask = contact
        x = x.permute(1, 0, 2)
        (x, padding_mask, contact_context, contact_padding_mask,
         sort_indices, inverse_indices, contact_key_permutation) = reorder_transformer_inputs(
            x, padding_mask, contact_context, contact_padding_mask, mask,
            aligned_local=self.contact_attention_mode == 'aligned_local',
        )

        if trace_callback is not None:
            trace_callback({
                'query_permutation': sort_indices,
                'query_inverse_permutation': inverse_indices,
                'geometry_context': geometry_context,
                'contact_context': contact_context,
                'contact_padding_mask': contact_padding_mask,
                'contact_key_permutation': contact_key_permutation,
            })

        for block in self.MARTransformer:
            x = block(x, cond, padding_mask, geometry_context,
                      contact_context, contact_padding_mask)
        if mask is not None:
            x = torch.gather(x, dim=1, index=inverse_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return x

    def forward_loss(self, latents, y, m_lens, *, geometry=None, contact_states=None,
                     conditioning_demanding_probability=0.0,
                     diffusion_objective='native', return_diagnostics=False,
                     return_prediction=False, return_vlb=False, root_velocity=None):
        if return_vlb and not return_prediction:
            raise ValueError("VLB requires prediction capture")
        if return_prediction and (diffusion_objective != 'native'
                or conditioning_demanding_probability or return_diagnostics
                or not isinstance(self.DiffMLPs, DiffMLPs_DDPM)):
            raise ValueError('prediction capture is available only for ordinary native DDPM loss')
        latents = latents.permute(0, 2, 1)
        b, l, d = latents.shape
        device = latents.device

        non_pad_mask = lengths_to_mask(m_lens, l)
        latents = torch.where(non_pad_mask.unsqueeze(-1), latents, torch.zeros_like(latents))

        target = latents.clone().detach()
        input = latents.clone()

        force_mask = False
        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(y)
        elif self.cond_mode == 'action':
            cond_vector = self.encode_action(y).to(device=device, dtype=torch.float32)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(b, self.latent_dim).float().to(device)
            force_mask = True
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        _, mask = sample_training_mask(m_lens, l, non_pad_mask=non_pad_mask)
        demanding = None
        if conditioning_demanding_probability:
            if not 0.0 <= conditioning_demanding_probability <= 1.0:
                raise ValueError('conditioning_demanding_probability must be in [0, 1]')
            demanding = torch.rand((b,), device=device) < conditioning_demanding_probability
            mask = torch.where(demanding[:, None], non_pad_mask, mask)
        mask_rlatents = get_mask_subset_prob(mask, 0.1)
        if demanding is not None:
            mask_rlatents &= ~demanding[:, None]
        rand_latents = torch.randn_like(input)
        input = torch.where(mask_rlatents.unsqueeze(-1), rand_latents, input)
        mask_mlatents = get_mask_subset_prob(mask & ~mask_rlatents, 0.88)
        if demanding is not None:
            mask_mlatents |= demanding[:, None] & non_pad_mask
        input = torch.where(mask_mlatents.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), input)

        contact = self.contact_tokens(geometry, contact_states, ~non_pad_mask)
        z = self.forward(input, cond_vector, ~non_pad_mask, force_mask, contact=contact)
        sequence_mask = mask
        target = target.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        z = z.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        mask = mask.reshape(b * l).repeat(self.diffmlps_batch_mul)
        sequence_ids = torch.arange(b, device=device)[:, None].expand(b, l).reshape(-1)
        sequence_ids = sequence_ids.repeat(self.diffmlps_batch_mul)[mask]
        target = target[mask]
        z = z[mask]
        direct = self.direct_contact(contact_states, ~non_pad_mask, root_velocity)
        if direct is not None:
            direct = direct.reshape(b*l, direct.shape[-1]).repeat(self.diffmlps_batch_mul, 1)[mask]
        if diffusion_objective == 'nelbo':
            if not isinstance(self.DiffMLPs, DiffMLPs_DDPM):
                raise ValueError('NELBO requires DDPM')
            if demanding is None:
                result = self.DiffMLPs.nelbo_loss(
                    target, z, sequence_ids, b, self.diffmlps_batch_mul, s=direct)
            else:
                # A 50:50 mixture of uniform and upper-half draws retains full
                # support. Weight each term by the inverse marginal probability.
                n = self.DiffMLPs.train_diffusion.num_timesteps
                count = target.shape[0]
                demanding_tokens = demanding[sequence_ids]
                high = torch.rand(count, device=device) < 0.5
                uniform = torch.randint(n, (count,), device=device)
                upper = torch.randint(n // 2, n, (count,), device=device)
                token_t = torch.where(demanding_tokens & high, upper, uniform)
                probability = torch.full((count,), 1.0 / n, device=device)
                probability = torch.where(demanding_tokens,
                    0.5 / n + (token_t >= n // 2).float() * (0.5 / (n - n // 2)),
                    probability)
                result = self.DiffMLPs.nelbo_loss(target, z, sequence_ids, b,
                    self.diffmlps_batch_mul, timesteps=token_t, timestep_weights=1.0 / probability, s=direct)
            return result if return_diagnostics else result[0]
        if diffusion_objective != 'native':
            raise ValueError(f'unknown diffusion objective {diffusion_objective!r}')
        if demanding is None:
            kwargs = {"s": direct} if direct is not None else {}
            if return_prediction:
                if return_vlb:
                    loss, selected, token_vlb = self.DiffMLPs(
                        z=z, target=target, return_prediction=True, return_vlb=True, **kwargs)
                    from models.nelbo import reduce_sequence_vlb
                    vlb, _ = reduce_sequence_vlb(token_vlb, sequence_ids, b,
                        self.diffmlps_batch_mul, self.DiffMLPs.train_diffusion.num_timesteps)
                else:
                    loss, selected = self.DiffMLPs(z=z, target=target, return_prediction=True, **kwargs)
                # Native repeat order is [replica, batch, motion token].
                full = latents.detach().reshape(b*l, d).repeat(self.diffmlps_batch_mul, 1)
                full = full.index_copy(0, mask.nonzero(as_tuple=True)[0], selected)
                full = full.reshape(self.diffmlps_batch_mul, b, l, d).transpose(-1, -2)
                if return_vlb:
                    return loss, full, sequence_mask, non_pad_mask, vlb
                return loss, full, sequence_mask, non_pad_mask
            loss = self.DiffMLPs(z=z, target=target, **kwargs)
        else:
            if not hasattr(self.DiffMLPs, 'train_diffusion'):
                raise ValueError('conditioning-demanding contexts require DDPM')
            n_steps = self.DiffMLPs.train_diffusion.num_timesteps
            ordinary_t = torch.randint(n_steps, (b, l), device=device)
            demanding_t = torch.randint(n_steps // 2, n_steps, (b, l), device=device)
            token_t = torch.where(demanding[:, None], demanding_t, ordinary_t)[sequence_mask]
            token_t = token_t.repeat(self.diffmlps_batch_mul)
            loss = self.DiffMLPs(z=z, target=target, t=token_t, **({"s": direct} if direct is not None else {}))

        return (loss, loss.detach()) if return_diagnostics else loss

    def forward_with_CFG(self, latents, cond_vector, padding_mask, cfg=3, mask=None, force_mask=False, hard_pseudo_reorder=False, temperature=1, contact=None, direct_s=None):
        if hard_pseudo_reorder:
            reorder_mask = mask.clone()
        else:
            reorder_mask = None
        logits = self.forward(latents, cond_vector, padding_mask, force_mask=force_mask, mask=reorder_mask, contact=contact)
        if cfg != 1 and not force_mask:
            aux_logits = self.forward(latents, cond_vector, padding_mask, force_mask=True, mask=reorder_mask, contact=contact)
            mixed_logits = torch.cat([logits, aux_logits], dim=0)
        else:
            mixed_logits = logits
        b, l, d = mixed_logits.size()
        do_cfg = cfg != 1 and not force_mask
        if mask is not None:
            mask2 = torch.cat([mask, mask], dim=0) if do_cfg else mask
            mixed_logits = mixed_logits.reshape(b * l, d)[mask2.reshape(-1)]
        else:
            mixed_logits = mixed_logits.reshape(b * l, d)
        if direct_s is not None:
            if do_cfg:
                direct_s = torch.cat([direct_s, direct_s], dim=0)
            direct_s = direct_s.reshape(b*l, direct_s.shape[-1])
            if mask is not None:
                direct_s = direct_s[mask2.reshape(-1)]
        output = self.DiffMLPs.sample(mixed_logits, temperature=temperature, cfg=cfg if do_cfg else 1,
                                      **({"s": direct_s} if direct_s is not None else {}))
        if do_cfg:
            scaled_logits, _ = output.chunk(2, dim=0)
        else:
            scaled_logits = output
        if mask is not None:
            latents = latents.reshape(-1, self.ae_dim).clone()
            latents[mask.reshape(-1)] = scaled_logits
            scaled_logits = latents.reshape(latents.shape[0] // l, l, self.ae_dim)

        return scaled_logits

    @torch.no_grad()
    @eval_decorator
    def generate(self,
                 conds,
                 m_lens,
                 timesteps: int,
                 cond_scale: int,
                 temperature=1,
                 force_mask=False,
                 hard_pseudo_reorder=False,
                 geometry=None,
                 contact_states=None,
                 contact_sampler=None,
                 initial_priorities=None,
                 root_velocity=None,
                 ):
        device = next(self.parameters()).device
        l = max(m_lens)
        b = len(m_lens)

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.encode_action(conds).to(device=device, dtype=torch.float32)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(b, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        padding_mask = ~lengths_to_mask(m_lens, l)
        if geometry is None and contact_states is None and contact_sampler is not None:
            geometry, contact_states = contact_sampler(
                cond_vector, m_lens, 4 * l
            )
        contact = self.contact_tokens(geometry, contact_states, padding_mask)
        direct_s = self.direct_contact(contact_states, padding_mask, root_velocity)

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(b, l, self.ae_dim).to(device),
                          self.mask_latent.repeat(b, l, 1))
        if initial_priorities is None:
            initial_priorities = torch.rand_like(padding_mask, dtype=torch.float)
        elif initial_priorities.shape != padding_mask.shape:
            raise ValueError("initial_priorities must have shape [B, L]")
        masked_rand_schedule = torch.where(
            padding_mask, 1e5, initial_priorities.to(device=device, dtype=torch.float)
        )

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            rand_mask_prob = cosine_schedule(timestep)
            num_masked = torch.round(rand_mask_prob * m_lens).clamp(min=1)
            sorted_indices = masked_rand_schedule.argsort(dim=1)
            ranks = sorted_indices.argsort(dim=1)
            is_mask = (ranks < num_masked.unsqueeze(-1))

            latents = torch.where(is_mask.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), latents)
            logits = self.forward_with_CFG(latents, cond_vector=cond_vector, padding_mask=padding_mask,
                                                  cfg=cond_scale, mask=is_mask, force_mask=force_mask,
                                                  hard_pseudo_reorder=hard_pseudo_reorder,
                                                  temperature=temperature, contact=contact, direct_s=direct_s)
            latents = torch.where(is_mask.unsqueeze(-1), logits, latents)

            masked_rand_schedule = masked_rand_schedule.masked_fill(~is_mask, 1e5)

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(latents), latents)
        return latents.permute(0,2,1)

    @torch.no_grad()
    @eval_decorator
    def edit(self,
             conds,
             latents,
             m_lens,
             timesteps: int,
             cond_scale: int,
             temperature=1,
             force_mask=False,
             edit_mask=None,
             padding_mask=None,
             hard_pseudo_reorder=False,
             geometry=None,
             contact_states=None,
             contact_sampler=None,
             priorities=None,
             ):

        device = next(self.parameters()).device
        l = latents.shape[-1]

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.encode_action(conds).to(device=device, dtype=torch.float32)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(1, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        if padding_mask == None:
            padding_mask = ~lengths_to_mask(m_lens, l)
        if geometry is None and contact_states is None and contact_sampler is not None:
            geometry, contact_states = contact_sampler(
                cond_vector, m_lens, 4 * l
            )
        contact = self.contact_tokens(geometry, contact_states, padding_mask)
        direct_s = self.direct_contact(contact_states, padding_mask)

        if edit_mask == None:
            mask_free = True
            latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(latents.shape[0], l, self.ae_dim).to(device),
                                  latents.permute(0, 2, 1))
            edit_mask = torch.ones_like(padding_mask)
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            if priorities is None:
                priorities = torch.rand_like(edit_mask, dtype=torch.float)
            elif priorities.shape != edit_mask.shape:
                raise ValueError("priorities must have shape [B, L]")
            masked_rand_schedule = torch.where(
                edit_mask, priorities.to(device=device, dtype=torch.float), 1e5
            )
        else:
            mask_free = False
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(latents.shape[0], l, self.ae_dim).to(device),
                              latents.permute(0, 2, 1))
            latents = torch.where(edit_mask.unsqueeze(-1),
                              self.mask_latent.repeat(latents.shape[0], l, 1), latents)
            if priorities is None:
                priorities = torch.rand_like(edit_mask, dtype=torch.float)
            elif priorities.shape != edit_mask.shape:
                raise ValueError("priorities must have shape [B, L]")
            masked_rand_schedule = torch.where(
                edit_mask, priorities.to(device=device, dtype=torch.float), 1e5
            )

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            rand_mask_prob = 0.16 if mask_free else cosine_schedule(timestep)
            num_masked = torch.round(rand_mask_prob * edit_len).clamp(min=1)
            num_masked = torch.minimum(num_masked, edit_len)
            sorted_indices = masked_rand_schedule.argsort(
                dim=1)
            ranks = sorted_indices.argsort(dim=1)
            is_mask = (ranks < num_masked.unsqueeze(-1))

            if not is_mask.any():
                continue
            latents = torch.where(is_mask.unsqueeze(-1), self.mask_latent.repeat(latents.shape[0], latents.shape[1], 1), latents)
            logits = self.forward_with_CFG(latents, cond_vector=cond_vector, padding_mask=padding_mask,
                                                  cfg=cond_scale, mask=is_mask, force_mask=force_mask,
                                                  hard_pseudo_reorder=hard_pseudo_reorder,
                                                  temperature=temperature, contact=contact, direct_s=direct_s)
            latents = torch.where(is_mask.unsqueeze(-1), logits, latents)

            masked_rand_schedule = masked_rand_schedule.masked_fill(~is_mask, 1e5)

        latents = torch.where(edit_mask.unsqueeze(-1), latents, latents)
        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(latents), latents)
        return latents.permute(0,2,1)

#################################################################################
#                                     MARDM Zoos                                #
#################################################################################
def mardm_ddpm_xl(**kwargs):
    return MARDM(latent_dim=1024, ff_size=4096, num_layers=1, num_heads=16, dropout=0.2, clip_dim=512,
                 diffmlps_model="DDPM-XL", diffmlps_batch_mul=4, cond_drop_prob=0.1, **kwargs)
def mardm_sit_xl(**kwargs):
    return MARDM(latent_dim=1024, ff_size=4096, num_layers=1, num_heads=16, dropout=0.2, clip_dim=512,
                 diffmlps_model="SiT-XL", diffmlps_batch_mul=4, cond_drop_prob=0.1, **kwargs)

MARDM_models = {
    'MARDM-DDPM-XL': mardm_ddpm_xl, 'MARDM-SiT-XL': mardm_sit_xl,
}

#################################################################################
#                                 Inner Architectures                           #
#################################################################################
def modulate_here(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class InputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        x = x.permute((1, 0, 2))
        x = self.poseEmbedding(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1) #[max_len, 1, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


class Attention(nn.Module):
    def __init__(self, embed_dim=512, n_head=8, drop_out_rate=0.2):
        super().__init__()
        assert embed_dim % n_head == 0
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.attn_drop = nn.Dropout(drop_out_rate)
        self.resid_drop = nn.Dropout(drop_out_rate)

        self.proj = nn.Linear(embed_dim, embed_dim)
        self.n_head = n_head

    def forward(self, x, mask):
        B, T, C = x.size()

        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if mask is not None:
            mask = mask[:, None, None, :]
            att = att.masked_fill(mask != 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_drop(self.proj(y))
        return y


class MARTransBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_size=1024, drop_out=0.2,
                 contact_conditioning=False, contact_attention_heads=8,
                 contact_attention_mode='global'):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads, drop_out_rate=drop_out)
        self.geometry_cross_attn = self.contact_cross_attn = None
        if contact_conditioning:
            self.geometry_cross_attn = ContactCrossAttention(hidden_size, contact_attention_heads)
            self.contact_cross_attn = ContactCrossAttention(
                hidden_size, contact_attention_heads,
                aligned_local=(contact_attention_mode == 'aligned_local'),
            )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = mlp_size
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, padding_mask=None, geometry_context=None,
                contact_context=None, contact_padding_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate_here(self.norm1(x), shift_msa, scale_msa), mask=padding_mask)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate_here(self.norm2(x), shift_mlp, scale_mlp))
        if geometry_context is not None and self.geometry_cross_attn is not None:
            x = self.geometry_cross_attn(x, geometry_context)
        if contact_context is not None and self.contact_cross_attn is not None:
            x = self.contact_cross_attn(x, contact_context, contact_padding_mask)
        return x
