"""Show position mismatch induced by hard pseudo-reordering with aligned local attention."""
import json
from pathlib import Path

import torch

from models.contact_conditioning import ContactCrossAttention


def main():
    torch.manual_seed(43)
    module = ContactCrossAttention(8, 2, aligned_local=True).eval()
    # Remove the module's reference zero-residual initialization so this test
    # measures the attention correspondence effect once the branch is active.
    with torch.no_grad():
        module.output.weight.copy_(torch.eye(8))
        module.output.bias.zero_()
    # Token i has a distinct feature and two matching left/right contact keys.
    query = torch.eye(8)[:4][None]
    key = torch.repeat_interleave(query, 2, dim=1)
    permutation = torch.tensor([2, 0, 3, 1])  # stable sort of a plausible mask priority vector
    original = module(query, key)
    reordered = module(query[:, permutation], key)
    inverse = torch.argsort(permutation)
    restored = reordered[:, inverse]
    allowed_key_token = torch.arange(8) // 2
    correspondence = []
    for position, original_token in enumerate(permutation.tolist()):
        locally_allowed = allowed_key_token[(allowed_key_token - position).abs() <= 1].unique().tolist()
        correspondence.append({'reordered_position': position, 'query_original_token': original_token,
                               'attended_contact_token_window': locally_allowed,
                               'original_token_in_window': original_token in locally_allowed})
    result = {
        'permutation_new_position_to_old_token': permutation.tolist(),
        'unreordered_vs_reordered_then_restored_max_abs_output': float((original - restored).abs().max()),
        'unreordered_vs_reordered_then_restored_mean_abs_output': float((original - restored).abs().mean()),
        'aligned_correspondence': correspondence,
        'interpretation': 'attention locality is computed in current query-index coordinates; contact keys remain in original token order',
    }
    Path('audit/results').mkdir(parents=True, exist_ok=True)
    Path('audit/results/hard_pseudo_reorder.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
