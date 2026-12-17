"""In-memory mutation probes against the frozen v1 unit assertions."""
import importlib.util
import json
from pathlib import Path

import torch

import physmard_contract as sut
from models.foot_contact.chain import chain_log_partition_forward, exact_edge_marginals


ROOT = Path(__file__).resolve().parents[3]
TEST = ROOT / "research/verified-physmard/frozen_suite_v1/tests_independent/test_unit.py"
spec = importlib.util.spec_from_file_location("frozen_test_unit", TEST)
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)

NAMES = (
    "recover_world", "split_feet", "velocity_regimes", "support_indices",
    "gaussian_kl", "log_partition", "chain_marginals", "sample_paths",
    "token_vlb", "reduce_vlb", "compose", "physics_from_joints",
    "ddim_two_call",
)
original = {name: getattr(sut, name) for name in NAMES}
results = []


def check(label, name, mutant, test):
    setattr(sut, name, mutant)
    try:
        test()
    except Exception as exc:  # expected: the frozen assertion rejects the mutant
        results.append({"mutation": label, "result": "KILLED",
                        "failure": type(exc).__name__})
    else:
        results.append({"mutation": label, "result": "SURVIVED"})
    finally:
        setattr(sut, name, original[name])


def _root_height_mutant(joints):
    result = joints.clone()
    result[..., 1] += result[:, :, :1, 1]
    return result


def _swap_feet(result):
    ankles, toes, sides = result
    return ankles.flip(1), toes.flip(1), sides


def _remove_normalizer(result):
    result = dict(result)
    for key in ("height_nll", "pitch_nll", "velocity_nll"):
        result[key] = result[key] - 1.0
    return result


def _reverse_marginals(result):
    gamma, xi, z = result
    return gamma.flip(1), xi, z


def _independent_paths(init, node, edge, lengths, draws, rng=None):
    gamma, _ = exact_edge_marginals(init, node, edge, lengths)
    return torch.stack([
        torch.multinomial(gamma[:, frame], draws, replacement=True, generator=rng).T
        for frame in range(gamma.shape[1])
    ], dim=-1)


def _endpoint_mutant(values, timesteps):
    return values - (timesteps == 0).to(values.dtype)


def _geometry_gradient_mutant(result, geometry):
    result = dict(result)
    result["height_nll"] = result["height_nll"] + geometry.sum()
    return result


def _detach_first_ddim_call(zt, t, condition, model, betas):
    count = [0]

    def wrapped(z, step, cond):
        value = model(z, step, cond)
        count[0] += 1
        return value.detach() if count[0] == 1 else value

    return original["ddim_two_call"](zt, t, condition, wrapped, betas)


check("yaw sign", "recover_world",
      lambda x, l, m, s: original["recover_world"](
          torch.cat((-x[..., :1], x[..., 1:]), -1), l, m, s), tests.test_kin)
check("root position/frame-transform perturbation", "recover_world",
      lambda x, l, m, s: original["recover_world"](x, l, m, s) + 0.125,
      tests.test_kin)
check("root height added to all joints", "recover_world",
      lambda x, l, m, s: _root_height_mutant(original["recover_world"](x, l, m, s)),
      tests.test_kin)
check("left/right split swapped", "split_feet",
      lambda j: _swap_feet(original["split_feet"](j)), tests.test_kin)
check("velocity regime table", "velocity_regimes",
      lambda p, c: torch.zeros_like(p + c), tests.test_sem)
check("destination support index", "support_indices",
      lambda s: torch.ones_like(s), tests.test_sem)
check("missing physical Gaussian normalizer", "physics_from_joints",
      lambda *a, **kw: _remove_normalizer(original["physics_from_joints"](*a, **kw)),
      tests.test_physics)
check("reverse KL direction", "gaussian_kl",
      lambda q, l, p, m: -original["gaussian_kl"](q, l, p, m), tests.test_kl_draw)
check("chain axis / padded-length handling", "log_partition",
      lambda i, n, e, l, method="forward": chain_log_partition_forward(
          i, n, e.transpose(-1, -2), torch.full_like(l, n.shape[1])),
      lambda: tests.test_chain(7, 4))
check("wrong marginal time axis", "chain_marginals",
      lambda *a: _reverse_marginals(original["chain_marginals"](*a)),
      lambda: tests.test_chain(7, 4))
check("independent-frame FFBS", "sample_paths", _independent_paths, tests.test_ffbs)
check("VLB endpoint", "token_vlb",
      lambda z, zt, p, t, b: _endpoint_mutant(original["token_vlb"](z, zt, p, t, b), t),
      tests.test_diff)
check("coordinate averaging", "token_vlb",
      lambda z, zt, p, t, b: original["token_vlb"](z, zt, p, t, b) / z.shape[-1],
      tests.test_diff)
check("missing timestep factor", "reduce_vlb",
      lambda v, ids, n, r, steps: original["reduce_vlb"](v, ids, n, r, 1),
      tests.test_reduce)
check("objective C sign", "compose",
      lambda arm, a, b, c, d: a + b + c + d,
      lambda: tests.test_compose("J2", 7, [1, 0, -1, 1]))
check("direct geometry measurement gradient", "physics_from_joints",
      lambda *a, **kw: _geometry_gradient_mutant(original["physics_from_joints"](*a, **kw), a[1]),
      tests.test_physics)
check("DDIM first-call gradient detached", "ddim_two_call", _detach_first_ddim_call,
      tests.test_proxy)


if __name__ == "__main__":
    if any(item["result"] != "KILLED" for item in results):
        raise SystemExit(json.dumps(results, indent=2))
    report = json.dumps(results, indent=2) + "\n"
    (Path(__file__).parent / "v1_final_mutation_results.json").write_text(report)
    print(report, end="")
