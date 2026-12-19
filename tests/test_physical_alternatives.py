import math
import torch
from models.PhysMARD import PhysMARD
from models.foot_contact.geometry import load_support_geometry
from models.nelbo import reduce_sequence_vlb

CAL = dict(air_height_mean=.1, air_height_sd=.2, contact_height_sd=.03,
           flat_pitch_sd=.1, other_pitch_mean=-.3, other_pitch_sd=.2,
           stick_speed_sd=.02, slide_speed_sd=.1, free_speed_sd=.5)


def test_geometry_gradient_ownership_and_variance_normalizers():
    torch.manual_seed(5)
    joints = torch.randn(2, 5, 22, 3, requires_grad=True)
    anatomy = load_support_geometry()
    geometry = torch.tensor([anatomy['left']['mean'], anatomy['right']['mean']]).repeat(2, 1, 1)
    geometry.requires_grad_()
    states = torch.tensor([[[1, 1, 2, 0, 0], [3, 4, 4, 0, 0]]]).repeat(2, 1, 1)
    lengths = torch.tensor([5, 4])
    kw = dict(contact_calibration=CAL, return_terms=True)
    detached = PhysMARD.contact_sticking_residual(joints, geometry, states, lengths, **kw)
    full = PhysMARD.contact_sticking_residual(joints, geometry, states, lengths,
                                              full_geometry=True, **kw)
    def nll(terms):
        return sum(terms[k] for k in ('height_nll', 'pitch_nll', 'velocity_nll')).sum()
    assert torch.allclose(nll(detached), nll(full))
    assert torch.autograd.grad(nll(detached), geometry, allow_unused=True, retain_graph=True)[0] is None
    assert torch.autograd.grad(nll(full), geometry, retain_graph=True)[0].abs().sum() > 0
    scale = torch.tensor([2., 3.])
    scaled = PhysMARD.contact_sticking_residual(joints, geometry, states, lengths,
                                                variance_scale=scale, **kw)
    # For each scalar Gaussian, NLL(s) = NLL(1) / s plus normalization changes.
    delta = scaled['height_nll'] - detached['height_nll']
    assert torch.isfinite(delta).all() and not torch.allclose(delta, torch.zeros_like(delta))
    additive = {k: torch.zeros(2) for k in
                ('air_height','contact_height','flat_pitch','other_pitch',
                 'stick_speed','slide_speed','free_speed')}
    zero = PhysMARD.contact_sticking_residual(joints, geometry, states, lengths,
                                               additive_variance=additive, **kw)
    assert torch.allclose(nll(zero), nll(detached), atol=1e-3)


def test_importance_weighting_recovers_sum_and_replica_reduction():
    terms = torch.tensor([2., 5., 7., 11.], requires_grad=True)
    ids = torch.tensor([0, 0, 1, 1])
    prob = torch.tensor([.1, .4, .1, .4])
    loss, seq = reduce_sequence_vlb(terms, ids, 2, replicas=2, timestep_weights=1/prob)
    assert torch.allclose(seq, torch.tensor([(20 + 12.5)/2, (70 + 27.5)/2]))
    assert torch.allclose(loss, seq.mean())


def test_penetration_probit_is_one_sided_and_masks_padding():
    model = object.__new__(PhysMARD)
    class Diffusion:
        alphas_cumprod = [1., .25]
    class DiffMLPs:
        train_diffusion = Diffusion()
    object.__setattr__(model, 'DiffMLPs', DiffMLPs())
    joints = torch.zeros(2, 3, 22, 3)
    joints[0, 0, :, 1] = -.01
    joints[0, 2, :, 1] = -100
    joints.requires_grad_()
    value, per = model.ground_penetration_nll(joints, torch.tensor([2, 3]),
                                              torch.tensor([0, 1]), return_per_sequence=True)
    grad = torch.autograd.grad(value, joints)[0]
    assert torch.isfinite(per).all() and grad[0, 0, 7, 1] < 0
    assert grad[0, 2].abs().sum() == 0


def test_native_and_vlb_demanding_use_production_masking():
    from physmard_contract import make_tiny_stack
    stack = make_tiny_stack(dict(hidden=8, heads=2, latent=4, frames=16,
                                 tokens=4, diffusion_steps=4))
    model = stack['generator']
    latents = torch.randn(2, 4, 4, requires_grad=True)
    text = torch.randn(2, 8)
    geometry = torch.zeros(2, 12)
    states = torch.zeros(2, 2, 16, dtype=torch.long)
    for objective in ('native', 'nelbo'):
        model.diffusion_objective = objective
        model.conditioning_demanding_probability = 1.0
        loss, metrics = model.forward_loss(latents, text, torch.tensor([4, 2]),
                                           geometry=geometry, contact_states=states)
        assert torch.isfinite(loss) and torch.isfinite(metrics['native_reconstruction_mse'])
        grads = torch.autograd.grad(loss, list(model.DiffMLPs.parameters()), allow_unused=True)
        assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_production_physics_variants_and_padding():
    from physmard_contract import make_tiny_stack
    model = make_tiny_stack(dict(hidden=8, heads=2, latent=4, frames=16,
                                 tokens=4, diffusion_steps=4))['generator']
    torch.manual_seed(11)
    motion = torch.randn(2, 8, 67, requires_grad=True) * .1
    anatomy = load_support_geometry()
    geometry = torch.tensor([anatomy['left']['mean'], anatomy['right']['mean']]).repeat(2, 1, 1)
    states = torch.ones(2, 2, 8, dtype=torch.long)
    kw = dict(frame_lengths=torch.tensor([8, 4]), mean=torch.zeros(67), std=torch.ones(67),
              sequence_t=torch.tensor([0, 2]), geometry=geometry, contact_states=states,
              contact_calibration=CAL)
    for variant in ('constant', 'pidm', 'additive'):
        model.physical_variance = variant
        model.c_pidm = .0016
        model.additive_schedule = {k: [0.001]*4 for k in
            ('air_height','contact_height','flat_pitch','other_pitch',
             'stick_speed','slide_speed','free_speed')}
        model.penetration = True
        loss, _ = model.physics_nll(motion, **kw)
        grad = torch.autograd.grad(loss, motion, retain_graph=True)[0]
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
        assert grad[1, 4:].abs().sum() == 0
