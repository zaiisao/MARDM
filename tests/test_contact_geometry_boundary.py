import torch

from models.PhysMARD import PhysMARD
from models.foot_contact.geometry import load_support_geometry


def test_physical_measurement_boundary_detaches_geometry_only():
    joints = torch.randn(2, 5, 22, 3, requires_grad=True)
    anatomical = load_support_geometry()
    geometry = torch.tensor([anatomical['left']['mean'], anatomical['right']['mean']])
    geometry = geometry.repeat(2, 1, 1).requires_grad_()
    states = torch.tensor([[[1, 1, 2, 0, 0], [3, 4, 4, 0, 0]],
                           [[0, 1, 1, 1, 0], [5, 5, 6, 0, 0]]])
    lengths = torch.tensor([5, 4])
    calibration = {
        'air_height_mean': .1, 'air_height_sd': .2, 'contact_height_sd': .03,
        'flat_pitch_sd': .1, 'other_pitch_mean': -.3, 'other_pitch_sd': .2,
        'stick_speed_sd': .02, 'slide_speed_sd': .1, 'free_speed_sd': .5,
    }
    terms = PhysMARD.contact_sticking_residual(
        joints, geometry, states, lengths, contact_calibration=calibration,
        return_terms=True,
    )
    sum(term.sum() for term in terms.values()).backward()
    assert joints.grad is not None and torch.isfinite(joints.grad).all()
    assert geometry.grad is None
