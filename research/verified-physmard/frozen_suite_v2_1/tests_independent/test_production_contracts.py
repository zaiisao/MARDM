"""Frozen integration contracts; the adapter must delegate to actual production paths."""
import torch

import physmard_contract as pc
from oracles import transition_table


def api(name):
    value = getattr(pc, name, None)
    assert callable(value), f"required production-backed ABI function {name} is unavailable"
    return value


def test_all_contact_transition_pairs_and_scalar_vectorized_agreement():
    expected = torch.tensor(transition_table())
    prev = torch.arange(7).repeat_interleave(7)
    cur = torch.arange(7).repeat(7)
    actual = api("velocity_regimes")(prev, cur)
    assert torch.equal(actual.reshape(7, 7).cpu(), expected)
    scalar = api("velocity_regime_scalar")
    assert [scalar(i, j) for i in range(7) for j in range(7)] == expected.flatten().tolist()


def test_conditioner_semantic_side_time_alignment_and_padding():
    fn = api("condition_tokens")
    geom = torch.tensor([[[1., 0., 0., 0., 0., 0.], [2., 0., 0., 0., 0., 0.]]])
    states = torch.tensor([[[0, 1, 2, 3, 4, 5, 6, 0], [6, 5, 4, 3, 2, 1, 0, 6]]])
    valid = torch.tensor([[True, False]])
    weights = {
        "state_embedding": torch.arange(7.).unsqueeze(-1),
        "geometry_side": torch.tensor([[1.], [2.]]),
        "geometry_projection": torch.tensor([[1.] * 7]),
        "geometry_projection_bias": torch.zeros(1),
        "state_position_side": torch.zeros(4, 16),
        "state_projection": torch.cat((torch.ones(1, 1), torch.zeros(1, 16)), dim=1),
        "state_projection_bias": torch.zeros(1),
    }
    geom_out, contact_out, key_pad = fn(geom, states, valid, token_count=2, weights=weights)
    assert geom_out.shape == (1, 2, 1)
    assert torch.equal(geom_out[0, :, 0], torch.tensor([2., 4.]))
    assert contact_out.shape == (1, 4, 1)
    assert torch.allclose(contact_out[0, :, 0], torch.tensor([1.5, 4.5, 3.75, 2.25]))
    assert torch.equal(key_pad, torch.tensor([[False, False, True, True]]))


def test_attention_head_reshape_and_zero_output_identity():
    fn = api("cross_attention")
    q = torch.tensor([[[1., 0., 0., 0.]]])
    keys = torch.tensor([[[1., 0., 0., 0.], [0., 1., 0., 0.]]])
    pad = torch.tensor([[False, True]])
    weights = {"heads": 2, "q": torch.eye(4), "k": torch.eye(4), "v": torch.eye(4),
               "out": torch.zeros(4, 4), "out_bias": torch.zeros(4)}
    result = fn(q, keys, pad, mode="global", weights=weights)
    # Zero output projection makes the residual branch exactly the identity.
    assert torch.equal(result, q)
    try:
        fn(torch.zeros(1, 1, 5), torch.zeros(1, 1, 5), torch.zeros(1, 1, dtype=torch.bool),
           mode="global", weights={**weights, "heads": 2})
    except (ValueError, AssertionError, RuntimeError):
        pass
    else:
        raise AssertionError("head width must divide hidden width")


def test_hard_reordering_keeps_aligned_local_contact_keys_with_queries():
    stack = api("make_tiny_stack")({"hidden": 8, "heads": 2, "latent": 4,
                                    "frames": 16, "tokens": 4, "diffusion_steps": 4,
                                    "contact_mode": "aligned_local"}, seed=23)
    hidden = torch.arange(32.).reshape(1, 4, 8)
    text = torch.zeros(1, 8)
    padding = torch.tensor([[False, False, False, True]])
    geom = torch.zeros(1, 2, 8)
    contact = torch.arange(64.).reshape(1, 8, 8)
    contact_pad = padding.repeat_interleave(2, dim=1)
    out, trace = api("run_transformer_block")(
        stack["generator"], hidden, text, padding, geom, contact, contact_pad,
        hard_pseudo_reorder=True,
    )
    assert out.shape == hidden.shape
    token_perm = trace["query_permutation"]
    expected_key_perm = token_perm.repeat_interleave(2, dim=-1)
    assert torch.equal(trace["contact_key_permutation"], expected_key_perm)
    assert torch.equal(trace["contact_key_padding_mask"],
                       contact_pad.gather(1, expected_key_perm))


def test_training_mask_valid_lengths_and_replacement_disjointness():
    fn = api("training_mask")
    lengths = torch.tensor([4, 2, 1])
    uniforms = torch.tensor([.5, .5, .5])
    priorities = torch.tensor([[.1, .2, .3, .4], [.4, .1, 99., 99.], [0., 1., 2., 3.]])
    rrand = torch.zeros(3, 4)
    rmask = torch.zeros(3, 4)
    selected, random_replace, mask_replace = fn(lengths, 4, uniforms, priorities, rrand, rmask)
    assert selected.shape == random_replace.shape == mask_replace.shape == (3, 4)
    assert selected[2].sum().item() == 1 and not selected[1, 2:].any()
    assert not (random_replace & mask_replace).any()
    assert not ((random_replace | mask_replace) & ~selected).any()


def test_cfg_one_multi_and_unconditional_use_sampler_temperature():
    fn = api("cfg_predict")
    class Model:
        def __init__(self): self.calls = []
        def __call__(self, x, text, geometry, contact):
            self.calls.append((x.shape[0], text.clone()))
            return torch.ones_like(x) * (3. if text.abs().sum() else 1.)
    class Sampler:
        def __init__(self): self.calls = []
        def sample(self, pred, mask, temperature, cfg):
            self.calls.append((pred.clone(), mask.clone(), temperature, cfg))
            return pred
    latent = torch.zeros(2, 3, 4)
    text = torch.ones(2, 5)
    pad = torch.zeros(2, 3, dtype=torch.bool)
    selected = torch.tensor([[True, False, True], [False, True, False]])
    geom, contact = torch.zeros(2, 2, 4), torch.zeros(2, 6, 4)
    for cfg, force, calls in [(1., False, 1), (4., False, 2), (4., True, 1)]:
        model, sampler = Model(), Sampler()
        out = fn(model, sampler, latent, text, pad, selected, geom, contact,
                 cfg, force_mask=force, temperature=.7)
        assert out.shape == latent.shape and len(model.calls) == calls
        assert len(sampler.calls) == 1 and sampler.calls[0][2] == .7
        assert sampler.calls[0][1].shape[0] == latent.shape[0]
        sampled = sampler.calls[0][0]
        if cfg != 1. and not force:
            n = int(selected.sum())
            assert torch.all(sampled[:n] == 3.) and torch.all(sampled[n:] == 1.)
            assert sampler.calls[0][3] == cfg
        else:
            expected = 1. if force else 3.
            assert torch.all(sampled == expected)
            assert sampler.calls[0][3] == 1.


def test_mixed_empty_edit_regions_and_all_empty_sampler_guard():
    fn = api("mar_edit")
    class Sampler:
        def __init__(self): self.calls = 0
        def sample(self, prediction, mask, temperature, cfg):
            self.calls += 1
            return prediction.new_full((prediction.shape[0], 2), 9.)
    initial = torch.arange(12.).reshape(2, 2, 3)
    editable = torch.tensor([[False, False, False], [True, False, True]])
    lengths = torch.tensor([3, 3])
    sampler = Sampler()
    out = fn(None, sampler, None, initial, lengths, editable, ~torch.ones_like(editable),
             None, None, torch.zeros_like(editable, dtype=torch.float), None,
             outer_steps=1, cfg=1.)
    assert torch.equal(out[0], initial[0])
    assert torch.equal(out[1, :, 1], initial[1, :, 1])
    changed = (out[1] != initial[1]).any(dim=0)
    assert not (changed & ~editable[1]).any()
    assert sampler.calls > 0
    empty_sampler = Sampler()
    empty = fn(None, empty_sampler, None, initial[:1], lengths[:1], editable[:1],
               ~torch.ones_like(editable[:1]), None, None,
               torch.zeros_like(editable[:1], dtype=torch.float), None, outer_steps=1, cfg=1.)
    assert torch.equal(empty, initial[:1]) and empty_sampler.calls == 0


def test_generation_outer_loop_preserves_valid_lengths_and_zero_padding():
    class Sampler:
        def __init__(self): self.calls = []
        def sample(self, prediction, mask, temperature, cfg):
            self.calls.append((prediction.shape, mask.clone(), temperature, cfg))
            return prediction.new_zeros((prediction.shape[0], 4))
    sampler = Sampler()
    lengths = torch.tensor([2, 1])
    priorities = torch.tensor([[.1, .2], [.1, 99.]])
    out = api("mar_generate")(
        None, sampler, torch.zeros(2, 8), lengths, None, None,
        priorities, None, outer_steps=1, cfg=1., temperature=.8,
    )
    assert out.shape == (2, 4, 2)
    assert len(sampler.calls) == 1 and sampler.calls[0][2:] == (.8, 1.)
    assert torch.equal(out[1, :, 1], torch.zeros(4))


def test_joint_objective_signs_and_gradients():
    compose = api("compose")
    a, b, c, d = [torch.tensor(v, requires_grad=True) for v in (3., 5., 7., 11.)]
    total = compose("J3", a, b, c, d)
    assert total.item() == 12.
    grads = torch.autograd.grad(total, (a, b, c, d))
    assert [g.item() for g in grads] == [1., 1., -1., 1.]


def test_continuous_diffusion_vlb_has_finite_generator_gradients():
    stack = api("make_tiny_stack")({"hidden": 8, "heads": 2, "latent": 4,
                                    "frames": 8, "tokens": 2, "diffusion_steps": 4}, seed=37)
    diffusion_model = stack["sampler"]
    target = torch.linspace(-1., 1., 16).reshape(4, 4)
    condition = torch.linspace(-.5, .5, 32).reshape(4, 8)
    sequence_ids = torch.tensor([0, 0, 1, 1])
    timesteps = torch.tensor([0, 1, 2, 3])
    noise = torch.zeros_like(target)
    loss, mse = api("diffusion_vlb")(
        diffusion_model, target, condition, sequence_ids, 2,
        timesteps=timesteps, noise=noise, batch_mul=1,
    )
    gradients = torch.autograd.grad(loss, tuple(diffusion_model.net.parameters()),
                                    allow_unused=True)
    assert torch.isfinite(loss) and torch.isfinite(mse)
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
               for g in gradients)


def test_deployment_sampling_uses_text_prior_and_valid_state_domain():
    fn = api("sample_deployment_conditions")
    stack = api("make_tiny_stack")({"hidden": 8, "heads": 2, "latent": 4,
                                    "frames": 8, "tokens": 2, "diffusion_steps": 4,
                                    "text_dim": 3}, seed=29)
    out = fn(population=stack["population"], contact_prior=stack["contact_prior"],
             text=torch.zeros(2, 3),
             lengths=torch.tensor([8, 4]), frame_count=8,
             geometry_noise=torch.zeros(2, 2, 6), path_rng=torch.Generator().manual_seed(31))
    g, s = out["geometry"], out["states"]
    assert g.shape == (2, 2, 6) and s.shape == (2, 2, 8)
    assert s.dtype == torch.long and s.min() >= 0 and s.max() <= 6


def test_generated_motion_proxy_has_frozen_decoder_input_gradient():
    stack = api("make_tiny_stack")({"hidden": 8, "heads": 2, "latent": 4,
                                    "frames": 8, "tokens": 2, "diffusion_steps": 4}, seed=11)
    fn = api("physics_proxy")
    latent = torch.randn(2, 4, 2, requires_grad=True)
    one_foot = torch.tensor([-.25, -.5, .75, -.5, 1., -.5])
    geometry = one_foot.view(1, 1, 6).expand(2, 2, 6).clone().requires_grad_()
    out = fn(model=stack["generator"], latents=latent, text_condition=torch.zeros(2, 8),
             lengths=torch.tensor([8, 4]), geometry=geometry,
             states=torch.ones(2, 2, 8, dtype=torch.long), timesteps=torch.tensor([2, 3]),
             noise=torch.zeros_like(latent), decoder=stack["decoder"], mean=torch.zeros(67),
             std=torch.ones(67), calibration=stack.get("calibration"))
    scale_grads = torch.autograd.grad(out["B"], tuple(stack["calibration"].values()),
                                      retain_graph=True, allow_unused=True)
    assert all(g is None or torch.count_nonzero(g) == 0 for g in scale_grads)
    out["B"].backward()
    assert latent.grad is not None and torch.isfinite(latent.grad).all()


def test_ema_updates_named_parameters_only():
    old = {"a": torch.tensor([2.]), "frozen": torch.tensor([7.])}
    new = {"a": torch.tensor([6.]), "frozen": torch.tensor([99.])}
    result = api("ema_update")(old, new, ["a"], .75)
    assert torch.equal(result["a"], torch.tensor([3.]))
    assert torch.equal(result["frozen"], old["frozen"])


def test_tiny_stack_instantiates_production_modules_and_preserves_batch_independence():
    stack = api("make_tiny_stack")({"hidden": 8, "heads": 2, "latent": 4,
                                    "frames": 8, "tokens": 2, "diffusion_steps": 4}, seed=19)
    assert {"generator", "sampler", "conditioner", "posterior", "population",
            "contact_prior", "decoder", "groups", "trace"} <= set(stack)
    assert stack["trace"]["module_types"]
    # The adapter must return two independently runnable rows; modifying row 1 cannot
    # change row 0's outputs or gradients for deterministic local test inputs.
    fn = api("condition_tokens")
    geom = torch.tensor([[[1., 0, 0, 0, 0, 0], [2., 0, 0, 0, 0, 0]],
                         [[8., 0, 0, 0, 0, 0], [9., 0, 0, 0, 0, 0]]])
    states = torch.zeros(2, 2, 8, dtype=torch.long)
    valid = torch.ones(2, 2, dtype=torch.bool)
    weights = {
        "state_embedding": torch.zeros(7, 4),
        "geometry_side": torch.zeros(2, 16),
        "geometry_projection": torch.zeros(8, 22),
        "geometry_projection_bias": torch.zeros(8),
        "state_position_side": torch.zeros(4, 16),
        "state_projection": torch.zeros(8, 20),
        "state_projection_bias": torch.zeros(8),
    }
    weights["geometry_projection"][:, :6] = torch.eye(6, 8).T
    one = fn(geom, states, valid, 2, weights=weights)
    changed = fn(torch.cat([geom[:1], geom[1:] + 100]), states, valid, 2, weights=weights)
    assert torch.equal(one[0][0], changed[0][0])
    assert torch.equal(one[1][0], changed[1][0])


def test_posterior_fit_integrates_geometry_draws_and_returns_finite_terms():
    stack = api("make_tiny_stack")({"hidden": 8, "heads": 2, "latent": 4,
                                    "frames": 8, "tokens": 2, "diffusion_steps": 4}, seed=3)
    h, f = 2, 8
    ankle = torch.zeros(h, f, 3); ankle[..., 1] = .1
    toe = ankle.clone(); toe[..., 0] += .2
    out = api("posterior_fit_terms")(
        stack["posterior"], ankle, toe, torch.tensor([8, 6]), torch.tensor([0, 1]),
        torch.zeros(h, 5), torch.zeros(h, f, dtype=torch.long),
        torch.zeros(h, 6), omega_weak=.5,
    )
    assert torch.isfinite(out["loss"])
    assert out["geometry"].shape == (h, 6)
    assert torch.isfinite(out["neg_logz"]).all() and torch.isfinite(out["kl"]).all()


def test_joint_c_and_d_have_distinct_documented_gradient_owners():
    stack = api("make_tiny_stack")({"hidden": 8, "heads": 2, "latent": 4,
                                    "frames": 8, "tokens": 2, "diffusion_steps": 4}, seed=5)
    h, f = 2, 8
    ankle = torch.zeros(h, 2, f, 3); ankle[..., 1] = .1
    toe = ankle.clone(); toe[..., 0] += .2
    out = api("joint_terms")(
        stack["posterior"], ankle, toe, torch.tensor([8, 6]), torch.zeros(h, 5),
        torch.zeros(h, 2, 6), torch.Generator().manual_seed(5), kl_floor=.1,
    )
    assert out["geometry"].shape == (h, 2, 6)
    assert out["paths"].shape == (h, 2, f)
    assert torch.isfinite(out["C"]) and torch.isfinite(out["D"])
    groups = api("joint_parameter_groups")(stack["posterior"])
    for group_name in ("geometry_posterior", "contact_prior", "physical_tolerances"):
        grads = torch.autograd.grad(out["C"], tuple(groups[group_name]),
                                    retain_graph=True, allow_unused=True)
        assert any(g is not None and torch.isfinite(g).all() for g in grads), group_name
    for group_name in ("geometry_posterior", "geometry_population"):
        grads = torch.autograd.grad(out["D"], tuple(groups[group_name]),
                                    retain_graph=True, allow_unused=True)
        assert any(g is not None and torch.isfinite(g).all() for g in grads), group_name


def test_checkpoint_loader_accepts_matching_state_and_rejects_shape_mismatch():
    model = torch.nn.Linear(3, 2)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    loader = api("checkpoint_load")
    ok = loader(model, state, kind="base", variant="raw", expected_metadata={})
    assert set(ok["loaded"]) == set(state)
    bad = dict(state); bad["weight"] = torch.zeros(3, 2)
    try:
        loader(model, bad, kind="base", variant="raw", expected_metadata={})
    except (ValueError, RuntimeError, KeyError):
        pass
    else:
        raise AssertionError("shape mismatch must fail closed")


def test_collation_keeps_clip_text_length_and_side_identity():
    rows = [
        {"id": "a", "motion": torch.ones(8, 67), "length": 8, "side_order": ["L", "R"]},
        {"id": "b", "motion": torch.full((4, 67), 2.), "length": 4, "side_order": ["L", "R"]},
    ]
    out = api("collate_clips")(rows, ["b", "a"],
                                 {"a": torch.tensor([10.]), "b": torch.tensor([20.])}, stride=4)
    assert out["clip_ids"] == ["b", "a"]
    assert out["lengths"].tolist() == [4, 8]
    assert out["text"][0, 0].item() == 20. and out["text"][1, 0].item() == 10.
    assert out["side_order"] == ["L", "R"]


def test_train_statistics_exclude_padded_rows():
    rows = [torch.tensor([[1., 2.], [3., 4.], [999., 999.]]),
            torch.tensor([[5., 6.], [-888., -888.]]),
            torch.tensor([[500., 600.], [700., 800.]])]
    stats = api("feature_statistics")(rows, torch.tensor([2, 1, 2]), train_ids=[0, 1])
    mean, sd = stats["mean"], stats["std"]
    assert torch.allclose(mean, torch.tensor([3., 4.]))
    assert torch.isfinite(sd).all() and (sd > 0).all()


def test_paired_metrics_stable_identity_and_duplicate_rejection():
    fn = api("paired_metrics")
    a = [{"id": "x", "v": 1.}, {"id": "y", "v": 3.}]
    b = [{"id": "y", "v": 4.}, {"id": "x", "v": 2.}]
    result = fn(a, b, ["id"])
    assert result["per_motion"][("x",)]["delta_v"] == 1.
    assert result["per_motion"][("y",)]["delta_v"] == 1.
    for bad in ([{"id": "x", "v": 2.}], [{"id": "x", "v": 2.}, {"id": "x", "v": 4.} ]):
        try:
            fn(a, bad, ["id"])
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError("missing/duplicate paired identities must fail")


def test_evaluator_analytic_speed_penetration_and_separate_b6_coverage():
    joints = torch.zeros(1, 3, 22, 3, dtype=torch.float64)
    joints[0, :, 0, 0] = torch.tensor([0., .05, .15], dtype=torch.float64)
    for index, y in zip((7, 10, 8, 11), (-.002, -.006, .011, .025)):
        joints[0, :, index, 1] = y
    states = torch.tensor([[[1, 2, 0], [3, 0, 4]]])
    result = api("evaluator_basic")(joints, torch.tensor([3]), fps=20, floor_y=0,
                                     fixed_states=states)
    assert torch.allclose(result["root_speed_mps"][0], torch.tensor(1.5, dtype=torch.float64))
    assert result["penetration_count_by_threshold"][.001] == 6
    assert result["penetration_count_by_threshold"][.005] == 3
    assert result["contact_coverage"] == 4 / 6
    assert "b6_support_speed_mps" in result
