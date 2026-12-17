import torch

from train_physmard import _periodic_gradient_diagnostics


def test_periodic_gradient_groups_cosines_and_timestep_strata():
    x = torch.tensor(1.0, requires_grad=True)
    y = torch.tensor(2.0, requires_grad=True)
    z = torch.tensor(3.0, requires_grad=True)
    w = torch.tensor(4.0, requires_grad=True)
    u = torch.tensor(5.0, requires_grad=True)
    terms = {
        'A': x * y,
        'B': 2 * x,
        'B_height': x,
        'B_pitch': 3 * x,
        'B_velocity': -x,
        '-C': y * w,
        'D': z * u,
    }
    timesteps = torch.tensor([1, 1, 2])
    metrics = {
        'contact_height_nll_per_sequence_graph': torch.stack((x, 2 * x, 3 * x)),
        'contact_pitch_nll_per_sequence_graph': torch.stack((x + 1, x + 2, x + 3)),
        'contact_velocity_nll_per_sequence_graph': torch.stack((x.square(), 2 * x.square(), 3 * x.square())),
    }
    groups = {
        'geometry_posterior': [y],
        'geometry_population': [z],
        'contact_prior': [w],
        'physical_tolerances': [u],
    }
    result = _periodic_gradient_diagnostics(terms, [x], groups, timesteps, metrics)
    grad = result['term_group_gradients']
    assert grad['A']['generator']['norm'] == 2.0
    assert grad['B_height']['generator']['norm'] == 1.0
    assert grad['-C']['contact_prior']['norm'] == 2.0
    assert grad['D']['geometry_population']['norm'] == 5.0
    assert result['generator_gradient_cosines']['A_vs_B_height'] == 1.0
    assert result['generator_gradient_cosines']['A_vs_B_pitch'] == 1.0
    assert result['generator_gradient_cosines']['A_vs_B_velocity'] == -1.0
    by_time = result['physical_gradients_by_timestep']
    assert by_time['1']['sequences'] == 2 and by_time['2']['sequences'] == 1
    assert by_time['1']['height']['mean_nll'] == 1.5
    assert by_time['1']['height']['generator_grad_norm'] == 1.5
    assert all(item['finite'] for term in grad.values() for item in term.values())
