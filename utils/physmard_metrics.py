"""Small deterministic physical-evaluation and paired-result utilities."""
import math

import torch


PENETRATION_THRESHOLDS_M = (0.001, 0.005, 0.010, 0.020)
FOOT_JOINT_IDS = (7, 10, 8, 11)


def evaluate_basic_motion(joints, lengths, fps=20, floor_y=0.0, fixed_states=None):
    """Evaluate root speed and joint-center penetration with valid-sample denominators."""
    if joints.ndim != 4 or joints.shape[-2:] != (22, 3):
        raise ValueError("joints must have shape [B,F,22,3]")
    batch, frames = joints.shape[:2]
    lengths = torch.as_tensor(lengths, device=joints.device, dtype=torch.long)
    if lengths.shape != (batch,) or (lengths < 1).any() or (lengths > frames).any():
        raise ValueError("lengths must lie in [1,F]")
    if fps <= 0:
        raise ValueError("fps must be positive")
    valid = torch.arange(frames, device=joints.device)[None] < lengths[:, None]
    speed = torch.linalg.vector_norm(
        (joints[:, 1:, 0, (0, 2)] - joints[:, :-1, 0, (0, 2)]) * fps, dim=-1
    )
    valid_edge = valid[:, 1:] & valid[:, :-1]
    per_sequence_speed = torch.stack([
        speed[i, valid_edge[i]].mean() if valid_edge[i].any() else speed.new_zeros(())
        for i in range(batch)
    ])
    pooled_speed = speed[valid_edge].mean() if valid_edge.any() else speed.new_zeros(())
    heights = joints[:, :, FOOT_JOINT_IDS, 1] - float(floor_y)
    valid_foot = valid[..., None].expand_as(heights)
    valid_heights = heights[valid_foot]
    penetration = torch.relu(-valid_heights)
    counts = {threshold: int((valid_heights < -threshold).sum().item())
              for threshold in PENETRATION_THRESHOLDS_M}
    denominator = int(valid_heights.numel())
    rates = {threshold: count / denominator if denominator else 0.0
             for threshold, count in counts.items()}
    per_sequence = []
    for i in range(batch):
        h = heights[i, valid[i]].reshape(-1)
        per_sequence.append({
            'root_speed_mps': per_sequence_speed[i],
            'penetration_count_by_threshold': {
                threshold: int((h < -threshold).sum().item())
                for threshold in PENETRATION_THRESHOLDS_M
            },
            'penetration_rate_by_threshold': {
                threshold: float((h < -threshold).float().mean().item()) if h.numel() else 0.0
                for threshold in PENETRATION_THRESHOLDS_M
            },
            'penetration_depth_m': torch.relu(-h).mean() if h.numel() else h.new_zeros(()),
        })
    result = {
        'root_speed_mps': per_sequence_speed,
        'pooled_root_speed_mps': pooled_speed,
        'penetration_count_by_threshold': counts,
        'penetration_rate_by_threshold': rates,
        'penetration_depth_m': penetration.mean() if penetration.numel() else joints.new_zeros(()),
        'valid_foot_samples': denominator,
        'valid_root_intervals': int(valid_edge.sum().item()),
        'per_sequence': per_sequence,
    }
    if fixed_states is not None:
        fixed_states = torch.as_tensor(fixed_states, device=joints.device)
        if fixed_states.shape != (batch, 2, frames):
            raise ValueError("fixed_states must have shape [B,2,F]")
        valid_states = valid[:, None, :].expand_as(fixed_states)
        result['contact_coverage'] = float(((fixed_states != 0) & valid_states).sum().item()
                                           / max(int(valid_states.sum().item()), 1))
        # B6 support speed needs the inferred support geometry. It is deliberately not
        # conflated with joint-center speed in this geometry-free evaluator interface.
        result['b6_support_speed_mps'] = None
    return result


def paired_metric_deltas(rows_a, rows_b, identity_fields):
    """Join rows exactly by stable identity and report B-minus-A deltas."""
    def index(rows):
        indexed = {}
        for row in rows:
            key = tuple(row[field] for field in identity_fields)
            if key in indexed:
                raise ValueError(f"duplicate metric identity {key!r}")
            indexed[key] = row
        return indexed
    a, b = index(rows_a), index(rows_b)
    if a.keys() != b.keys():
        raise ValueError("paired metric identity sets differ")
    per_motion, values = {}, {}
    for key in sorted(a):
        names = (a[key].keys() & b[key].keys()) - set(identity_fields)
        delta = {f'delta_{name}': float(b[key][name]) - float(a[key][name])
                 for name in names}
        per_motion[key] = delta
        for name, value in delta.items():
            values.setdefault(name, []).append(value)
    aggregate = {f'mean_{name}': math.fsum(items) / len(items)
                 for name, items in values.items()}
    return {'per_motion': per_motion, 'aggregate': aggregate}
