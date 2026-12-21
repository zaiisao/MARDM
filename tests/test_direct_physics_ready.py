"""Production-path contracts for the direct-only profile. No optimizer steps."""
import os
import pytest
import torch
from models.contact_conditioning import ordered_contact_features
from models.foot_contact.geometry import load_support_geometry
from physmard_contract import make_tiny_stack


@pytest.fixture
def stack(monkeypatch):
    torch.set_num_threads(2)
    stack = make_tiny_stack(dict(hidden=8, heads=2, latent=4, frames=16,
                                tokens=4, diffusion_steps=4), seed=101)
    m = stack["generator"]
    m.to("cpu")
    m.diffusion_objective = "native"
    m.conditioning_demanding_probability = 0.
    m.geometry_gradient = "detached"
    m.physical_variance = "constant"
    m.penetration = False
    m.DiffMLPs.net.enable_direct_contact()
    m.enable_direct_only_contact()
    # Tiny fixture initialization only, so gradients traverse every block.
    with torch.no_grad():
        for name, p in m.named_parameters():
            if ("adaLN_modulation" in name or "final_layer.linear" in name
                    or "geometry_cross_attn.output" in name or "contact_cross_attn.output" in name):
                p.normal_(0., .1)
        m.DiffMLPs.net.contact_embed.weight.normal_(0., .1)
        stack["decoder"].projection.weight.normal_(0., .04)
    mutation = os.environ.get("DIRECT_MUTATION")
    if mutation == "phase":
        import models.MARDM as module
        original = module.ordered_contact_features
        monkeypatch.setattr(module, "ordered_contact_features",
                            lambda s, v: original(s.flip(-1), v))
    if mutation == "side":
        import models.MARDM as module
        original = module.ordered_contact_features
        monkeypatch.setattr(module, "ordered_contact_features",
                            lambda s, v: original(s.flip(1), v))
    if mutation == "detach":
        net = m.DiffMLPs.net
        old = net.contact_embed.forward
        monkeypatch.setattr(net.contact_embed, "forward", lambda x: old(x).detach())
    if mutation == "mar":
        monkeypatch.setattr(m, "enable_direct_only_contact", lambda: None)
        m.direct_only_contact = False
    if mutation == "mask":
        old = m.direct_contact
        monkeypatch.setattr(m, "direct_contact", lambda s, p: old(s, torch.zeros_like(p)))
    if mutation in ("native", "vlb", "proxy_first", "proxy_second", "generation"):
        net = m.DiffMLPs.net
        calls = [0]
        def drop(module, args, kwargs):
            calls[0] += 1
            should = mutation in ("native", "vlb", "generation") or (
                mutation == "proxy_first" and calls[0] == 1) or (
                mutation == "proxy_second" and calls[0] == 2)
            if should:
                kwargs = dict(kwargs)
                kwargs.pop("s", None)
            return args, kwargs
        if mutation == "generation":
            old_forward = net.forward
            def without_direct(*args, **kwargs):
                kwargs.pop("s", None)
                return old_forward(*args, **kwargs)
            monkeypatch.setattr(net, "forward", without_direct)
        else:
            net.register_forward_pre_hook(drop, with_kwargs=True)
    return stack


def inputs(stack):
    m = stack["generator"]
    anatomy = load_support_geometry()
    g = torch.tensor([anatomy[s]["mean"] for s in ("left", "right")]).reshape(1, 12).repeat(2, 1)
    s = (torch.arange(64).reshape(2, 2, 16) * 3 + 1) % 7
    l = torch.tensor([4, 2])
    z = torch.randn(2, 4, 4)
    txt = torch.randn(2, 8)
    return m, g, s, l, z, txt


def test_order_and_padding(stack):
    m, g, s, l, z, txt = inputs(stack)
    valid = torch.arange(4)[None] < l[:, None]
    f = m.direct_contact(s, ~valid).reshape(2, 4, 2, 4, 7)
    expected = torch.nn.functional.one_hot(s, 7).reshape(2, 2, 4, 4, 7).permute(0, 2, 1, 3, 4)
    assert torch.equal(f[valid], expected[valid].float())
    assert not f[~valid].count_nonzero()


def test_mar_invariance_geometry_and_direct_response(stack):
    m, g, s, l, z, txt = inputs(stack)
    pad = torch.arange(4)[None] >= l[:, None]
    def hidden(geom, states):
        return m.forward(z.transpose(1, 2), txt, pad, contact=m.contact_tokens(geom, states, pad))
    h = hidden(g, s)
    assert torch.equal(h, hidden(g, s.flip(1)))
    assert not torch.allclose(h, hidden(g + .1, s))
    net = m.DiffMLPs.net
    t = torch.tensor([0, 3])
    x = z[0, :2]
    assert not torch.allclose(net(x, t, h[0, :2], m.direct_contact(s, pad)[0, :2]),
                              net(x, t, h[0, :2], m.direct_contact(s.flip(1), pad)[0, :2]))


@pytest.mark.parametrize("objective,mutation", [("native", "native"), ("nelbo", "vlb")])
def test_loss_direct_selection(stack, objective, mutation):
    if os.environ.get("DIRECT_MUTATION") in ("native", "vlb") and os.environ["DIRECT_MUTATION"] != mutation:
        pytest.skip("other mutation")
    m, g, s, l, z, txt = inputs(stack)
    m.diffusion_objective = objective
    m.diffmlps_batch_mul = 3
    seen = []
    def capture(module, args, kwargs):
        seen.append(kwargs.get("s"))
    m.DiffMLPs.net.register_forward_pre_hook(capture, with_kwargs=True)
    loss, _ = m.forward_loss(z, txt, l, geometry=g, contact_states=s)
    assert torch.isfinite(loss)
    assert seen and seen[0] is not None
    valid = torch.arange(4)[None] < l[:, None]
    expected = ordered_contact_features(s, valid)
    rows = seen[0]
    # Every selected feature row must be one of the valid ordered source tokens.
    assert all(any(torch.equal(r, e) for e in expected[valid]) for r in rows)
    grad = torch.autograd.grad(loss, m.DiffMLPs.net.contact_embed.weight, allow_unused=True)[0]
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_proxy_calls_and_physical_gradients(stack):
    m, g, s, l, z, txt = inputs(stack)
    seen = []
    m.DiffMLPs.net.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs.get("s")), with_kwargs=True)
    cal = stack["calibration"]
    _, loss, metrics, _ = m.differentiable_physics_proxy(
        z, txt, l, decoder=stack["decoder"], mean=torch.zeros(67), std=torch.ones(67),
        geometry=g, contact_states=s, contact_calibration=cal,
        sequence_t=torch.tensor([0, 3]), noise=torch.zeros_like(z))
    assert len(seen) == 2 and all(v is not None for v in seen)
    assert torch.equal(seen[0], seen[1])
    assert len(seen[0]) == int(l.sum())
    params = [m.DiffMLPs.net.contact_embed.weight, m.DiffMLPs.net.final_layer.linear.weight,
              m.contact_adapter.geometry_projection.weight]
    for key in ("contact_height_nll_graph", "contact_pitch_nll_graph", "contact_velocity_nll_graph"):
        grads = torch.autograd.grad(metrics[key], params, retain_graph=True, allow_unused=True)
        assert all(v is not None and torch.isfinite(v).all() and v.abs().sum() > 0 for v in grads)
    assert all(not p.requires_grad and p.grad is None for p in stack["decoder"].parameters())


@pytest.mark.parametrize("cfg", [1., 2.])
@pytest.mark.parametrize("entry", ["generate", "edit"])
def test_generation_direct(stack, cfg, entry):
    m, g, s, l, z, txt = inputs(stack)
    seen = []
    m.DiffMLPs.net.contact_embed.register_forward_pre_hook(
        lambda module, args: seen.append(args[0]))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m.to(device)
    g, s, l, z, txt = (v.to(device) for v in (g, s, l, z, txt))
    kw = dict(geometry=g, contact_states=s, initial_priorities=torch.rand(2, 4, device=device))
    if entry == "generate":
        m.generate(txt, l, 2, cfg, **kw)
    else:
        kw["priorities"] = kw.pop("initial_priorities")
        m.edit(txt, z, l, 2, cfg, **kw)
    assert seen and all(v is not None and v.shape[-1] == 56 for v in seen)
    assert all(not (v.abs().sum(-1) != 8).any() for v in seen)


@pytest.mark.parametrize("objective", ["native", "nelbo"])
def test_exact_repeated_token_selection(stack, monkeypatch, objective):
    import importlib
    module = importlib.import_module("models.MARDM")
    m, g, s, l, z, txt = inputs(stack)
    valid = torch.arange(4)[None] < l[:, None]
    mask = torch.tensor([[False, True, False, True], [True, False, False, False]])
    monkeypatch.setattr(module, "sample_training_mask", lambda *a, **kw: (valid, mask))
    m.diffusion_objective = objective
    m.diffmlps_batch_mul = 3
    seen = []
    m.DiffMLPs.net.register_forward_pre_hook(
        lambda mod, args, kwargs: seen.append(kwargs.get("s")), with_kwargs=True)
    m.forward_loss(z, txt, l, geometry=g, contact_states=s)
    expected = ordered_contact_features(s, valid)[mask].repeat(3, 1)
    assert len(seen) == 1 and torch.equal(seen[0], expected)


def test_multistep_proxy_keeps_direct_features(stack):
    m, g, s, l, z, txt = inputs(stack)
    m.physics_ddim_steps = 2
    seen = []
    m.DiffMLPs.net.register_forward_pre_hook(
        lambda mod, args, kwargs: seen.append(kwargs.get("s")), with_kwargs=True)
    m.differentiable_physics_proxy(z, txt, l, decoder=stack["decoder"],
        mean=torch.zeros(67), std=torch.ones(67), geometry=g, contact_states=s,
        contact_calibration=stack["calibration"], sequence_t=torch.tensor([0, 3]),
        noise=torch.zeros_like(z))
    assert len(seen) == 4 and all(v is not None and torch.equal(v, seen[0]) for v in seen)
