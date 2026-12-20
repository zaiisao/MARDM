import itertools
import torch
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from models.foot_contact.geometry import support_point_positions, flat_ankle_to_toe_angle
from models.foot_contact.chain import chain_log_partition_forward
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.physical_likelihood_repair.likelihood import compatibility, VARIANTS


def fixture():
    g = load_smpl_buffers()[0].double()
    angle = flat_ankle_to_toe_angle(g)
    # Actual SMPL mean, rotated to the angle that levels heel and pad.
    d = torch.stack([angle.cos(), angle.sin(), torch.zeros_like(angle)], -1)
    a = torch.zeros(2, 5, 3, dtype=torch.double)
    a[..., 1] = .15
    a[..., 0] = torch.arange(5, dtype=torch.double) * .01
    z = a + .25 * d[:, None]
    pts = support_point_positions(a, z, g)
    a[..., 1] -= pts[..., 0, 1]
    z = a + .25 * d[:, None]
    return a, z, g, torch.tensor([5, 3])


def test_flat_and_rotation():
    a, z, g, _ = fixture()
    pts = support_point_positions(a, z, g)
    torch.testing.assert_close(pts[..., 0, 1], pts[..., 1, 1], atol=1e-12, rtol=0)
    # A rotated foot translated to keep its pad fixed should have moving heel.
    z2 = a + (z-a).roll(1, dims=-1) * 0  # construct a tilted direction below
    angle = flat_ankle_to_toe_angle(g)[:, None] - .25
    d = torch.stack([angle.cos(), angle.sin(), torch.zeros_like(angle)], -1)
    z2 = a + .25*d
    p2 = support_point_positions(a, z2, g)
    shift = pts[..., 1, :] - p2[..., 1, :]
    p2 = support_point_positions(a + shift, z2 + shift, g)
    torch.testing.assert_close(pts[..., 1, :], p2[..., 1, :])
    assert (pts[..., 0, :] - p2[..., 0, :]).abs().max() > 1e-4


def test_baseline_and_finite_gradients():
    a, z, g, lengths = fixture()
    a.requires_grad_(); z.requires_grad_()
    lik = PhysicalObservationLikelihood().double()
    expected = lik.compatibility(a, z, g, lengths)
    actual = compatibility(lik, a, z, g, lengths, 'baseline')
    for x,y in zip(expected,actual): torch.testing.assert_close(x,y,atol=0,rtol=0)
    for variant in VARIANTS:
        f,e = compatibility(lik,a,z,g,lengths,variant)
        assert torch.isfinite(f).all() and torch.isfinite(e).all()
        grad = torch.autograd.grad(f.sum()+e.sum(),(a,z),retain_graph=True)
        assert all(torch.isfinite(v).all() for v in grad)
        assert not grad[0][1,3:].any()


def test_partition_enumeration():
    a,z,g,l=fixture()
    lik=PhysicalObservationLikelihood().double()
    f,e=compatibility(lik,a[:1,:3],z[:1,:3],g[:1],torch.tensor([3]),'height_velocity')
    init=torch.full((1,7),-torch.log(torch.tensor(7.)).item(),dtype=torch.double)
    edge=torch.full_like(e,-torch.log(torch.tensor(7.)).item())
    exact=torch.logsumexp(torch.stack([init[0,i]+f[0,0,i]+edge[0,0,i,j]+e[0,0,i,j]+f[0,1,j]
        +edge[0,1,j,k]+e[0,1,j,k]+f[0,2,k] for i,j,k in itertools.product(range(7),repeat=3)]),0)
    torch.testing.assert_close(chain_log_partition_forward(init,f,edge+e,torch.tensor([3]))[0],exact)


def test_horizontal_rigid_invariance():
    a,z,g,l=fixture()
    lik=PhysicalObservationLikelihood().double()
    angle=.72
    rot=torch.tensor([[torch.cos(torch.tensor(angle)),0,torch.sin(torch.tensor(angle))],
                      [0,1,0],[-torch.sin(torch.tensor(angle)),0,torch.cos(torch.tensor(angle))]],dtype=a.dtype)
    offset=torch.tensor([2.,0.,-3.],dtype=a.dtype)
    for variant in VARIANTS:
        x=compatibility(lik,a,z,g,l,variant)
        y=compatibility(lik,a@rot.T+offset,z@rot.T+offset,g,l,variant)
        for p,q in zip(x,y):torch.testing.assert_close(p,q,atol=2e-5,rtol=1e-6)


def test_physical_velocity_contract():
    a,z,g,l=fixture()
    lik=PhysicalObservationLikelihood().double()
    # Translate a planted foot horizontally. A slide state has a broader speed scale.
    _,e0=compatibility(lik,a,z,g,l,'height_velocity')
    shift=torch.zeros_like(a);shift[...,0]=torch.arange(5,dtype=a.dtype)*.08
    _,e1=compatibility(lik,a+shift,z+shift,g,l,'height_velocity')
    # Compare changes from the stationary case, removing Gaussian normalizers.
    assert (e1[:,0,1,1]-e0[:,0,1,1] < e1[:,0,1,2]-e0[:,0,1,2]).all()
    # Airborne uses free scale and is not constrained to zero horizontal movement.
    assert (e1[:,0,0,0]-e0[:,0,0,0] > e1[:,0,1,1]-e0[:,0,1,1]).all()


def test_forefoot_feasible_and_pivot():
    a,z,g,l=fixture()
    # Search orientations using the actual SMPL support geometry, fixing pad on ground.
    angles=flat_ankle_to_toe_angle(g)[:,None]-.35
    direction=torch.stack([angles.cos(),angles.sin(),torch.zeros_like(angles)],-1)
    z2=a+.25*direction
    points=support_point_positions(a,z2,g)
    shift=torch.zeros_like(a);shift[...,1]=-points[...,1,1]
    points=support_point_positions(a+shift,z2+shift,g)
    torch.testing.assert_close(points[...,1,1],torch.zeros_like(points[...,1,1]),atol=1e-12,rtol=0)
    assert (points[...,0,1]>points[...,1,1]).all()
    assert torch.isfinite(compatibility(PhysicalObservationLikelihood().double(),a+shift,z2+shift,g,l,'height_velocity')[0]).all()


def test_forefoot_pivot_does_not_require_inactive_points_stationary():
    a,z,g,l=fixture()
    lik=PhysicalObservationLikelihood().double()
    angle=flat_ankle_to_toe_angle(g)[:,None]-torch.linspace(.15,.45,5,dtype=a.dtype)[None]
    d=torch.stack([angle.cos(),angle.sin(),torch.zeros_like(angle)],-1)
    origin=torch.zeros_like(a)
    z2=origin+.25*d
    p=support_point_positions(origin,z2,g)
    shift=-p[...,1,:]
    a2,z2=origin+shift,z2+shift
    p2=support_point_positions(a2,z2,g)
    torch.testing.assert_close(p2[...,1,:],torch.zeros_like(p2[...,1,:]),atol=1e-12,rtol=0)
    assert (p2[:,1:,0,:]-p2[:,:-1,0,:]).abs().max()>1e-4
    _,edge=compatibility(lik,a2,z2,g,l,'height_velocity')
    expected=torch.distributions.Normal(0.,lik.scales()['stick_speed_sd']).log_prob(
        torch.zeros(2,4,2,dtype=a.dtype)).sum(-1)
    torch.testing.assert_close(edge[:,:,3,3],expected*(torch.arange(4)[None]<l[:,None]-1),
                               atol=1e-10,rtol=1e-10)
