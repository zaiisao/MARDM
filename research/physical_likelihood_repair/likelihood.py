"""Opt-in physical observation compatibility potentials. The production baseline is untouched."""
import torch
from torch.nn import functional as F
from models.foot_contact.geometry import FPS, foot_frame, flat_ankle_to_toe_angle, support_point_positions
from models.foot_contact.semantics import STICK, SLIDE, classify_contact_transitions

VARIANTS = ('baseline', 'active', 'clearance', 'nonpenetration', 'height',
            'height_velocity', 'height_velocity_no_pitch')


def compatibility(lik, ankle, toe, geom, lengths, variant='baseline'):
    """Return frame/edge log potentials. Nonbaseline factors are composite, not densities.

    Each active observation is averaged within a state, avoiding duplicate evidence.
    Inequality penalties use a squared hinge, with the existing contact height scale.
    """
    if variant not in VARIANTS:
        raise ValueError(variant)
    base_f, base_e = lik.compatibility(ankle, toe, geom, lengths)
    if variant == 'baseline':
        return base_f, base_e
    b, t = ankle.shape[:2]
    valid = torch.arange(t, device=ankle.device)[None] < lengths[:, None]
    a = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
    unit = torch.zeros_like(a); unit[..., 0] = 1
    z = torch.where(valid[..., None], toe, a + unit)
    points = support_point_positions(a, z, geom)
    h = points[..., 1]  # [B,T,heel/pad/tip]
    sc = lik.scales()
    # Air retains the original selected-pad Gaussian. Other states use active support sets.
    active = ((1,), (0, 1), (0, 1), (1,), (1,), (2,), (2,))
    inactive = ((), (2,), (2,), (0,), (0,), (0, 1), (0, 1))
    selected = (1, 1, 1, 1, 1, 2, 2)
    sd = sc['contact_height_sd']
    selected_h = h[..., list(selected)]
    original_h = torch.where(torch.arange(7, device=a.device)[None, None] == 0,
        torch.distributions.Normal(sc['air_height_mean'], sc['air_height_sd']).log_prob(selected_h),
        torch.distributions.Normal(0., sd).log_prob(selected_h))
    hs = []
    for s in range(7):
        term = original_h[..., s]
        if s and variant != 'clearance' and variant != 'nonpenetration':
            term = torch.distributions.Normal(0., sd).log_prob(h[..., list(active[s])]).mean(-1)
        if variant in ('clearance', 'height', 'height_velocity', 'height_velocity_no_pitch') and inactive[s]:
            reference = h[..., list(active[s])].mean(-1, keepdim=True)
            term = term - .5 * (F.relu(reference - h[..., list(inactive[s])]) / sd).square().mean(-1)
        if variant in ('nonpenetration', 'height', 'height_velocity', 'height_velocity_no_pitch'):
            term = term - .5 * (F.relu(-h) / sd).square().mean(-1)
        hs.append(term)
    # Retain the original pitch term except in the explicit ablation.
    _, _, _, pitch = foot_frame(a, z)
    flat = torch.distributions.Normal(flat_ankle_to_toe_angle(geom)[:, None, None],
                                      sc['flat_pitch_sd']).log_prob(pitch)
    other = torch.distributions.Normal(sc['other_pitch_mean'], sc['other_pitch_sd']).log_prob(pitch)
    pitch_ll = torch.cat([other, flat.expand(-1, -1, 2), other.expand(-1, -1, 4)], -1)
    frame = torch.stack(hs, -1)
    if variant != 'height_velocity_no_pitch':
        frame = frame + pitch_ll
    frame = frame * valid[..., None]
    edge = base_e
    if variant in ('height_velocity', 'height_velocity_no_pitch') and t > 1:
        v = (points[:, 1:] - points[:, :-1])[..., [0, 2]] * FPS
        prev = torch.arange(7, device=a.device)[:, None]
        cur = torch.arange(7, device=a.device)[None, :]
        cls = classify_contact_transitions(prev, cur)
        # Replace only within-region edges. Region changes retain the original selected-point score.
        out = []
        for s in range(7):
            cols = []
            for q in range(7):
                c = int(cls[s, q])
                if c in (STICK, SLIDE) and q:
                    scale = sc['stick_speed_sd'] if c == STICK else sc['slide_speed_sd']
                    ll = torch.distributions.Normal(0., scale).log_prob(v[..., list(active[q]), :]).sum(-1).mean(-1)
                else:
                    ll = edge[..., s, q]
                cols.append(ll)
            out.append(torch.stack(cols, -1))
        edge = torch.stack(out, -2)
        edge = edge * (torch.arange(1, t, device=a.device)[None, :, None, None] < lengths[:, None, None, None])
    return frame, edge
