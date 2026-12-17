"""Regression for the historical first-interval velocity feature convention."""
import numpy as np
import torch

from models.foot_contact.geometry_distributions import geometry_features
from models.foot_contact.training.dataset import feature_statistics


def _row():
    ankle = np.array([[0.00, 0.1, 0.0], [0.05, 0.1, 0.0],
                      [0.15, 0.1, 0.0], [0.30, 0.1, 0.0]], dtype=np.float32)
    toe = ankle + np.array([0.2, 0.0, 0.0], dtype=np.float32)
    return {"ankle": ankle, "toe": toe}


def test_feature_statistics_repeat_first_valid_interval():
    mean, sd = feature_statistics([_row()])
    # Horizontal finite differences at 20 Hz are [1, 2, 3] m/s. The encoder
    # contract repeats the first interval at frame 0, yielding [1, 1, 2, 3].
    assert torch.allclose(mean[13:], torch.tensor([1.75, 0.0]), atol=1e-6)
    assert torch.isfinite(sd).all() and (sd > 0).all()


def test_encoder_and_training_statistics_share_first_interval_convention():
    row = _row()
    ankle = torch.from_numpy(row["ankle"])[None]
    toe = torch.from_numpy(row["toe"])[None]
    lengths = torch.tensor([4])
    features, valid = geometry_features(
        ankle, toe, lengths, torch.zeros(15), torch.ones(15)
    )
    expected = torch.tensor([1.0, 1.0, 2.0, 3.0])
    assert valid.tolist() == [[True, True, True, True]]
    assert torch.allclose(features[0, :, 13], expected, atol=1e-6)
    mean, _ = feature_statistics([row])
    assert torch.allclose(mean[13], expected.mean(), atol=1e-6)


def test_geometry_encoder_features_reject_one_frame_without_an_interval():
    ankle = torch.tensor([[[0.0, 0.1, 0.0]]])
    toe = ankle + torch.tensor([0.2, 0.0, 0.0])
    try:
        geometry_features(ankle, toe, torch.tensor([1]), torch.zeros(15), torch.ones(15))
    except ValueError as exc:
        assert "[2, F]" in str(exc)
    else:
        raise AssertionError("one-frame geometry feature input has no finite-difference interval")
