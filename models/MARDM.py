import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import clip
import math
from functools import partial
from timm.models.vision_transformer import Mlp
from models.DiffMLPs import DiffMLPs_models
from models.foot_contact.geometry import FootState
from utils.eval_utils import eval_decorator
from utils.train_utils import lengths_to_mask, uniform, get_mask_subset_prob, cosine_schedule

#################################################################################
#                                      MARDM                                    #
#################################################################################
class ContactStateAdapter(nn.Module):
    """Four-arm local cross-attention over ordered per-foot physical keys."""
    def __init__(self, hidden_size, num_states, temporal_stride, max_tokens=49, state_dim=64, num_heads=4):
        super().__init__()
        self.temporal_stride=temporal_stride
        self.state_embedding=nn.Embedding(num_states,state_dim)
        self.state_projection=nn.Linear(state_dim,hidden_size)
        self.ordered_state_projection=nn.Linear(temporal_stride*state_dim,hidden_size)
        self.velocity_projection=nn.Linear(temporal_stride*2,hidden_size,bias=False)
        self.state_position_side=nn.Embedding(2*max_tokens,hidden_size)
        self.norm=nn.LayerNorm(hidden_size)
        self.attention=nn.MultiheadAttention(hidden_size,num_heads,dropout=0.,batch_first=True)
        self.output=nn.Linear(hidden_size,hidden_size)
        self.num_heads=num_heads

    def encode(self, contact_states, token_count, velocity_condition=None):
        batch=contact_states.shape[0];frame_count=token_count*self.temporal_stride
        if contact_states.ndim!=3 or contact_states.shape[1]!=2 or contact_states.shape[2]<frame_count:
            raise ValueError('contact states must be [batch, 2, token_count * temporal_stride]')
        states=contact_states[:,:,:frame_count].long()
        embedded=self.state_embedding(states).reshape(batch,2,token_count,self.temporal_stride,-1)
        embedded=embedded.permute(0,2,1,3,4)
        pooled=embedded.mean(3).reshape(batch,2*token_count,-1)
        ordered=embedded.reshape(batch,2*token_count,self.temporal_stride*embedded.shape[-1])
        positions=torch.arange(2*token_count,device=states.device)
        keys=self.state_projection(pooled)+self.ordered_state_projection(ordered)+self.state_position_side(positions)[None]
        if velocity_condition is not None:
            expected=(batch,token_count,self.temporal_stride*4)
            if velocity_condition.shape!=expected:raise ValueError(f'MAR velocity condition must have shape {expected}')
            by_foot=velocity_condition.reshape(batch,token_count,self.temporal_stride,2,2)
            by_foot=by_foot.permute(0,3,1,2,4).reshape(batch,2*token_count,self.temporal_stride*2)
            keys=keys+self.velocity_projection(by_foot)
        return keys

    def forward(self, query, keys, padding_mask):
        batch,token_count=query.shape[:2]
        key_positions=torch.arange(2*token_count,device=query.device)//2
        query_positions=torch.arange(token_count,device=query.device)
        attention_mask=(query_positions[:,None]-key_positions[None,:]).abs()>1
        attention_mask=attention_mask[None].expand(batch,-1,-1).clone()
        valid_lengths=(~padding_mask).sum(dim=1)
        for index,valid_length in enumerate(valid_lengths.tolist()):attention_mask[index,valid_length:,:2]=False
        attended=self.attention(self.norm(query),keys,keys,
            key_padding_mask=padding_mask.repeat_interleave(2,dim=1),
            attn_mask=attention_mask.repeat_interleave(self.num_heads,dim=0),need_weights=False)[0]
        return query+self.output(attended)


class MARDM(nn.Module):
    def __init__(self, ae_dim, cond_mode, temporal_stride, contact_model,
                 latent_dim=256, ff_size=1024, num_layers=8,
                 num_heads=4, dropout=0.2, clip_dim=512,
                 diffmlps_batch_mul=4, cond_drop_prob=0.1,
                 clip_version='ViT-B/32', velocity_conditioning=False,
                 contact_conditioning=False, **kargs):
        super(MARDM, self).__init__()

        self.ae_dim = ae_dim
        self.temporal_stride = temporal_stride
        self.num_feet, self.geometry_dim = map(int, contact_model.smpl_mean.shape)
        self.num_states = len(FootState)
        self.physical_dim = self.num_feet * (self.temporal_stride * self.num_states + self.geometry_dim)
        self.latent_dim = latent_dim
        self.clip_dim = clip_dim
        self.dropout = dropout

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
            MARTransBlock(self.latent_dim, num_heads, mlp_size=ff_size, drop_out=self.dropout) for _ in range(num_layers)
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
        self.contact_adapter=(ContactStateAdapter(self.latent_dim,self.num_states,self.temporal_stride)
                              if contact_conditioning else None)

        self.apply(self.__init_weights)
        for block in self.MARTransformer:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        if self.contact_adapter is not None:
            nn.init.zeros_(self.contact_adapter.output.weight)
            nn.init.zeros_(self.contact_adapter.output.bias)

        if self.cond_mode == 'text':
            print('Loading CLIP...')
            self.clip_version = clip_version
            self.clip_model = self.load_and_freeze_clip(clip_version)

        # --------------------------------------------------------------------------
        # DiffMLPs
        print('Loading DiffMLPs...')
        self.DiffMLPs = DiffMLPs_models['DDPM-XL'](
            target_channels=self.ae_dim, z_channels=self.latent_dim, physical_dim=self.physical_dim,
            velocity_dim=self.temporal_stride * 4 if velocity_conditioning else None
        )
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

    def forward(self, latents, cond, padding_mask, force_mask=False, mask=None,
                contact_states=None, mar_velocity_condition=None, use_mar_conditioning=True):
        cond = self.mask_cond(cond, force_mask=force_mask)
        x = self.input_process(latents)
        cond = self.cond_emb(cond)
        x = self.position_enc(x)
        x = x.permute(1, 0, 2)
        contact_keys=None
        if self.contact_adapter is not None and use_mar_conditioning:
            if contact_states is None:raise ValueError('MAR contact conditioning requires contact states')
            contact_keys=self.contact_adapter.encode(contact_states,x.shape[1],mar_velocity_condition)
        if mask is not None: # hard pseudo reorder, in practice, after pe, for transformer encoder architecture should be near same without hard because of bidirectional attention.
            sort_indices = torch.argsort(mask.to(torch.float), dim=1)
            x = torch.gather(x, dim=1, index=sort_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            inverse_indices = torch.argsort(sort_indices, dim=1)
            padding_mask = torch.gather(padding_mask, dim=1, index=sort_indices)
            if contact_keys is not None:
                batch,tokens,_,width=contact_keys.reshape(contact_keys.shape[0],-1,2,contact_keys.shape[-1]).shape
                contact_keys=torch.gather(contact_keys.reshape(batch,tokens,2,width),1,
                    sort_indices[:,:,None,None].expand(-1,-1,2,width)).reshape(batch,tokens*2,width)

        for block in self.MARTransformer:
            x = block(x, cond, padding_mask)
            if contact_keys is not None:x=self.contact_adapter(x,contact_keys,padding_mask)
        if mask is not None:
            x = torch.gather(x, dim=1, index=inverse_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return x

    def forward_loss(self, latents, y, m_lens, geometry, contact_states, diffusion_timesteps,
                     cond_vector=None, velocity_condition=None,mar_contact_states=None,
                     mar_velocity_condition=None,use_mar_conditioning=True):
        latents = latents.permute(0, 2, 1)
        b, l, d = latents.shape
        device = latents.device
        m_lens = torch.as_tensor(m_lens, device=device, dtype=torch.long)
        if m_lens.shape != (b,) or (m_lens < 1).any() or (m_lens > l).any():
            raise ValueError("latent lengths must be in [1, padded token count]")

        non_pad_mask = lengths_to_mask(m_lens, l)
        latents = torch.where(non_pad_mask.unsqueeze(-1), latents, torch.zeros_like(latents))

        target = latents.clone().detach()
        input = latents.clone()

        force_mask = False
        if self.cond_mode == 'text':
            if cond_vector is None:
                with torch.no_grad():
                    cond_vector = self.encode_text(y)
        elif self.cond_mode == 'action':
            cond_vector = self.encode_action(y).to(device=device, dtype=torch.float32)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(b, self.latent_dim).float().to(device)
            force_mask = True
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        rand_time = uniform((b,), device=device)
        rand_mask_probs = cosine_schedule(rand_time)
        num_masked = (m_lens * rand_mask_probs).round().clamp(min=1)
        num_masked = torch.minimum(num_masked, m_lens)
        priorities = torch.rand((b, l), device=device)
        priorities = priorities.masked_fill(~non_pad_mask, float('inf'))
        ranks = priorities.argsort(dim=-1).argsort(dim=-1)
        mask = ranks < num_masked.unsqueeze(-1)
        mask_rlatents = get_mask_subset_prob(mask, 0.1)
        rand_latents = torch.randn_like(input)
        input = torch.where(mask_rlatents.unsqueeze(-1), rand_latents, input)
        mask_mlatents = get_mask_subset_prob(mask & ~mask_rlatents, 0.88)
        input = torch.where(mask_mlatents.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), input)

        if mar_contact_states is None:mar_contact_states=contact_states
        if mar_velocity_condition is not None:
            if mar_velocity_condition.shape!=(b,l,self.temporal_stride*4):
                raise ValueError('MAR velocity condition has the wrong shape')
            mar_velocity_condition=torch.where(non_pad_mask.unsqueeze(-1),mar_velocity_condition,
                                                torch.zeros_like(mar_velocity_condition)).detach()
        z = self.forward(input, cond_vector, ~non_pad_mask, force_mask,
            contact_states=mar_contact_states,mar_velocity_condition=mar_velocity_condition,
            use_mar_conditioning=use_mar_conditioning)
        physical_condition = self.contact_condition(geometry, contact_states, l)
        if velocity_condition is not None:
            expected = self.DiffMLPs.net.velocity_embed.in_features
            if velocity_condition.shape != (b, l, expected):
                raise ValueError(f"velocity condition must have shape {(b, l, expected)}")
            velocity_condition = torch.where(non_pad_mask.unsqueeze(-1), velocity_condition,
                                             torch.zeros_like(velocity_condition)).detach()
        diffusion_timesteps = diffusion_timesteps.unsqueeze(-1).expand(-1, -1, l).reshape(-1)
        if not mask.any():
            raise ValueError("each training batch must contain a valid masked token")
        target = target.reshape(b * l, d).repeat(self.diffmlps_batch_mul, 1)
        z = z.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        physical_condition = physical_condition.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        if velocity_condition is not None:
            velocity_condition = velocity_condition.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        mask = mask.reshape(b * l).repeat(self.diffmlps_batch_mul)
        diffusion_timesteps = diffusion_timesteps[mask]
        target = target[mask]
        z = z[mask]
        physical_condition = physical_condition[mask]
        if velocity_condition is not None:
            velocity_condition = velocity_condition[mask]
        token_loss, predictions = self.DiffMLPs(target, z, physical_condition, diffusion_timesteps,
                                                velocity_condition=velocity_condition)
        recon_loss = token_loss.sum() / (b * self.diffmlps_batch_mul)

        prediction = latents.reshape(b * l, d).repeat(self.diffmlps_batch_mul, 1)
        prediction[mask] = predictions
        prediction = prediction.reshape(self.diffmlps_batch_mul, b, l, d)
        return recon_loss, prediction

    def contact_condition(self, geometry, contact_states, token_count):
        batch = contact_states.shape[0]
        states = contact_states[:, :, :token_count * self.temporal_stride]
        states = states.reshape(batch, self.num_feet, token_count, self.temporal_stride).permute(0, 2, 1, 3)
        states = F.one_hot(states.long(), num_classes=self.num_states).reshape(batch, token_count, -1).float()
        return torch.cat((states, geometry[:, None, :].expand(-1, token_count, -1)), dim=-1)

    def forward_with_CFG(self, latents, cond_vector, padding_mask, geometry, contact_states, cfg=3, mask=None, force_mask=False, hard_pseudo_reorder=False, temperature=1):
        if hard_pseudo_reorder:
            reorder_mask = mask.clone()
        else:
            reorder_mask = None
        logits = self.forward(latents, cond_vector, padding_mask, force_mask=force_mask, mask=reorder_mask)
        if cfg != 1 and not force_mask:
            aux_logits = self.forward(latents, cond_vector, padding_mask, force_mask=True, mask=reorder_mask)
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
        physical_condition = self.contact_condition(geometry, contact_states, l)
        physical_condition = physical_condition.reshape(latents.shape[0] * l, -1)
        if mask is not None:
            physical_condition = physical_condition[mask.reshape(-1)]
        if do_cfg:
            physical_condition = torch.cat((physical_condition, physical_condition), dim=0)
        output = self.DiffMLPs.sample(
            mixed_logits, physical_condition=physical_condition, temperature=temperature, cfg=cfg if do_cfg else 1
        )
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
                 geometry,
                 contact_states,
                 temperature=1,
                 force_mask=False,
                 hard_pseudo_reorder=False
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

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(b, l, self.ae_dim).to(device),
                          self.mask_latent.repeat(b, l, 1))
        masked_rand_schedule = torch.where(padding_mask, 1e5, torch.rand_like(padding_mask, dtype=torch.float))

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            rand_mask_prob = cosine_schedule(timestep)
            num_masked = torch.round(rand_mask_prob * m_lens).clamp(min=1)
            sorted_indices = masked_rand_schedule.argsort(dim=1)
            ranks = sorted_indices.argsort(dim=1)
            is_mask = (ranks < num_masked.unsqueeze(-1))

            latents = torch.where(is_mask.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), latents)
            logits = self.forward_with_CFG(latents, cond_vector=cond_vector, padding_mask=padding_mask,
                                                  geometry=geometry, contact_states=contact_states,
                                                  cfg=cond_scale, mask=is_mask, force_mask=force_mask, hard_pseudo_reorder=hard_pseudo_reorder, temperature=temperature)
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
             geometry,
             contact_states,
             temperature=1,
             force_mask=False,
             edit_mask=None,
             padding_mask=None,
             hard_pseudo_reorder=False,
             ):

        device = next(self.parameters()).device
        l = latents.shape[-1]

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.encode_action(conds).to(device=device, dtype=torch.float32)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(len(m_lens), self.latent_dim, device=device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        if padding_mask is None:
            padding_mask = ~lengths_to_mask(m_lens, l)

        if edit_mask is None:
            mask_free = True
            latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(latents.shape[0], l, self.ae_dim).to(device),
                                  latents.permute(0, 2, 1))
            edit_mask = torch.ones_like(padding_mask)
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            masked_rand_schedule = torch.where(edit_mask, torch.rand_like(edit_mask, dtype=torch.float), 1e5)
        else:
            mask_free = False
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(latents.shape[0], l, self.ae_dim).to(device),
                              latents.permute(0, 2, 1))
            latents = torch.where(edit_mask.unsqueeze(-1),
                              self.mask_latent.repeat(latents.shape[0], l, 1), latents)
            masked_rand_schedule = torch.where(edit_mask, torch.rand_like(edit_mask, dtype=torch.float), 1e5)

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
                                                  geometry=geometry, contact_states=contact_states,
                                                  cfg=cond_scale, mask=is_mask, force_mask=force_mask, hard_pseudo_reorder=hard_pseudo_reorder, temperature=temperature)
            latents = torch.where(is_mask.unsqueeze(-1), logits, latents)

            masked_rand_schedule = masked_rand_schedule.masked_fill(~is_mask, 1e5)

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(latents), latents)
        return latents.permute(0,2,1)

#################################################################################
#                                     MARDM Zoos                                #
#################################################################################
def mardm_ddpm_xl(**kwargs):
    return MARDM(latent_dim=1024, ff_size=4096, num_layers=1, num_heads=16, dropout=0.2, clip_dim=512,
                 diffmlps_batch_mul=4, cond_drop_prob=0.1, **kwargs)
MARDM_models = {
    'MARDM-DDPM-XL': mardm_ddpm_xl,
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
    def __init__(self, hidden_size, num_heads, mlp_size=1024, drop_out=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads, drop_out_rate=drop_out)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = mlp_size
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, padding_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate_here(self.norm1(x), shift_msa, scale_msa), mask=padding_mask)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate_here(self.norm2(x), shift_mlp, scale_mlp))
        return x
