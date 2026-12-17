"""Ephemeral in-memory mutation checks against the immutable v2.1 suite."""
import json
from pathlib import Path
import torch
import physmard_contract as pc
from models.MARDM import MARDM
from models.PhysMARD import PhysMARD
import test_production_contracts as tests

RESULTS = []

def probe(label, owner, attribute, mutate, test):
    original = getattr(owner, attribute)
    setattr(owner, attribute, mutate(original))
    try:
        test()
    except Exception as exc:
        RESULTS.append({"mutation": label, "result": "KILLED",
                        "failure": type(exc).__name__, "message": str(exc)[:180]})
    else:
        RESULTS.append({"mutation": label, "result": "SURVIVED"})
    finally:
        setattr(owner, attribute, original)

probe(
    "all transitions collapsed to free", pc, "velocity_regimes",
    lambda old: lambda prev, cur: torch.zeros(
        torch.broadcast_shapes(prev.shape, cur.shape), dtype=torch.long),
    tests.test_all_contact_transition_pairs_and_scalar_vectorized_agreement,
)
probe(
    "aligned-local keys left in original order", pc, "reorder_transformer_inputs",
    lambda old: lambda *args, **kwargs: old(*args, **{**kwargs, "aligned_local": False}),
    tests.test_hard_reordering_keeps_aligned_local_contact_keys_with_queries,
)
probe(
    "generation temperature forced to one", MARDM, "forward_with_CFG",
    lambda old: lambda self, *args, **kwargs: old(
        self, *args, **{**kwargs, "temperature": 1.0}),
    tests.test_cfg_one_multi_and_unconditional_use_sampler_temperature,
)

def omit_geometry_flatten(old):
    def mutated(self, clean, captions, lengths, timestep, geometry, states, noise=None):
        geometry = geometry.reshape(geometry.shape[0], 2, 6)
        return old(self, clean, captions, lengths, timestep, geometry, states, noise)
    return mutated

probe(
    "bilateral geometry flatten omitted at conditioning boundary", PhysMARD,
    "full_mask_probe", omit_geometry_flatten,
    tests.test_generated_motion_proxy_has_frozen_decoder_input_gradient,
)

report = json.dumps(RESULTS, indent=2) + "\n"
Path(__file__).with_name("v2_1_final_mutation_results.json").write_text(report)
print(report, end="")
if any(item["result"] != "KILLED" for item in RESULTS):
    raise SystemExit(1)
