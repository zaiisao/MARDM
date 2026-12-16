import torch

from models.foot_contact.semantics import (
    FREE,
    SLIDE,
    STICK,
    classify_contact_transition_scalar,
    classify_contact_transitions,
)


def test_all_49_transition_pairs_match_scalar_reference():
    previous = torch.arange(7)[:, None]
    current = torch.arange(7)[None, :]
    vectorized = classify_contact_transitions(previous, current)
    scalar = torch.tensor([
        [classify_contact_transition_scalar(i, j) for j in range(7)]
        for i in range(7)
    ])
    torch.testing.assert_close(vectorized, scalar)


def test_contact_transition_classes():
    assert classify_contact_transition_scalar(1, 1) == STICK
    assert classify_contact_transition_scalar(3, 3) == STICK
    assert classify_contact_transition_scalar(5, 5) == STICK
    for state in (2, 4, 6):
        assert classify_contact_transition_scalar(state, state) == SLIDE
    for previous, current in ((1, 2), (2, 1), (3, 4), (4, 3), (5, 6), (6, 5)):
        assert classify_contact_transition_scalar(previous, current) == SLIDE
    for previous, current in ((0, 0), (0, 1), (2, 3), (4, 5), (6, 1)):
        assert classify_contact_transition_scalar(previous, current) == FREE
