"""Shared seven-state contact-transition semantics for C and B."""
import torch

STICK = 0
SLIDE = 1
FREE = 2


def support_indices(states):
    """Return ball/pad (1) or toe-tip (2) support indices for contact states."""
    if torch.is_tensor(states):
        return torch.where(states >= 5, 2, 1)
    return 2 if int(states) >= 5 else 1


def classify_contact_transitions(previous, current):
    """Classify state-pair transitions as sticking, sliding, or free.

    State regions are 1/2 (flat), 3/4 (forefoot), and 5/6 (toe tip); 0 is
    airborne. The function accepts Python scalars or broadcastable tensors.
    """
    if not torch.is_tensor(previous) and not torch.is_tensor(current):
        previous, current = int(previous), int(current)
        if previous == current and current in (1, 3, 5):
            return STICK
        same_region = (
            (1 <= previous <= 2 and 1 <= current <= 2)
            or (3 <= previous <= 4 and 3 <= current <= 4)
            or (5 <= previous <= 6 and 5 <= current <= 6)
        )
        return SLIDE if same_region else FREE

    reference = previous if torch.is_tensor(previous) else current
    previous = torch.as_tensor(previous, device=reference.device, dtype=torch.long)
    current = torch.as_tensor(current, device=reference.device, dtype=torch.long)
    previous, current = torch.broadcast_tensors(previous, current)
    sticking = (previous == current) & (
        (current == 1) | (current == 3) | (current == 5)
    )
    same_region = (
        ((previous >= 1) & (previous <= 2) & (current >= 1) & (current <= 2))
        | ((previous >= 3) & (previous <= 4) & (current >= 3) & (current <= 4))
        | ((previous >= 5) & (previous <= 6) & (current >= 5) & (current <= 6))
    )
    sliding = same_region & ~sticking
    return torch.where(sticking, STICK, torch.where(sliding, SLIDE, FREE))


def classify_contact_transition_scalar(previous: int, current: int) -> int:
    """Scalar reference wrapper used to verify the broadcast implementation."""
    return classify_contact_transitions(previous, current)
