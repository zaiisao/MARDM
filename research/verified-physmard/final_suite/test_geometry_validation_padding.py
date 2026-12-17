import pytest
import torch

from models.foot_contact.geometry import foot_frame, flat_ankle_to_toe_angle
from models.foot_contact.geometry_distributions import geometry_features
from models.foot_contact.likelihood import PhysicalObservationLikelihood


def _inputs():
    ankle = torch.zeros(2, 4, 3)
    ankle[..., 1] = 0.1
    ankle[0, :, 0] = torch.tensor([0.0, 0.01, 0.02, 0.03])
    ankle[1, :, 2] = torch.tensor([0.0, 0.02, 0.04, 0.06])
    toe = ankle + torch.tensor([0.2, 0.0, 0.0])
    geometry = torch.tensor([[-0.2, -0.05, 0.8, -0.05, 1.0, -0.04]]).repeat(2, 1)
    return ankle, toe, geometry, torch.tensor([3, 2])


def test_degenerate_valid_foot_frames_and_flat_targets_fail_explicitly():
    ankle = torch.zeros(1, 1, 3)
    with pytest.raises(ValueError, match="zero-length"):
        foot_frame(ankle, ankle)
    vertical_toe = torch.tensor([[[0.0, 0.2, 0.0]]])
    with pytest.raises(ValueError, match="vertical"):
        foot_frame(ankle, vertical_toe)
    bad_geometry = torch.tensor([[-0.2, -0.05, -0.2, 0.1, 1.0, -0.04]])
    with pytest.raises(ValueError, match="coincide"):
        flat_ankle_to_toe_angle(bad_geometry)


def test_nonfinite_padding_is_ignored_by_geometry_features_and_observation_scores():
    ankle, toe, geometry, lengths = _inputs()
    finite_features, valid = geometry_features(
        ankle, toe, lengths, torch.zeros(15), torch.ones(15)
    )
    ankle_nan = ankle.clone(); toe_nan = toe.clone()
    ankle_nan[0, 3] = float('nan'); toe_nan[0, 3] = float('nan')
    ankle_nan[1, 2:] = float('nan'); toe_nan[1, 2:] = float('nan')
    ankle_nan.requires_grad_(); toe_nan.requires_grad_()
    nan_features, nan_valid = geometry_features(
        ankle_nan, toe_nan, lengths, torch.zeros(15), torch.ones(15)
    )
    assert torch.equal(valid, nan_valid)
    assert torch.isfinite(nan_features).all()
    assert torch.allclose(nan_features[valid], finite_features[valid])

    likelihood = PhysicalObservationLikelihood()
    finite_node, finite_edge = likelihood.compatibility(ankle, toe, geometry, lengths)
    nan_node, nan_edge = likelihood.compatibility(ankle_nan, toe_nan, geometry, lengths)
    assert torch.isfinite(nan_node).all() and torch.isfinite(nan_edge).all()
    assert torch.allclose(nan_node, finite_node)
    assert torch.allclose(nan_edge, finite_edge)
    (nan_node.sum() + nan_edge.sum()).backward()
    assert torch.equal(ankle_nan.grad[0, 3], torch.zeros(3))
    assert torch.equal(toe_nan.grad[0, 3], torch.zeros(3))
    assert torch.equal(ankle_nan.grad[1, 2:], torch.zeros(2, 3))
    assert torch.equal(toe_nan.grad[1, 2:], torch.zeros(2, 3))


def test_single_frame_likelihood_has_no_velocity_edges():
    ankle = torch.tensor([[[0.0, 0.1, 0.0]]])
    toe = torch.tensor([[[0.2, 0.1, 0.0]]])
    geometry = torch.tensor([[-0.2, -0.05, 0.8, -0.05, 1.0, -0.04]])
    node, edge = PhysicalObservationLikelihood().compatibility(
        ankle, toe, geometry, torch.tensor([1])
    )
    assert node.shape == (1, 1, 7) and torch.isfinite(node).all()
    assert edge.shape == (1, 0, 7, 7)
