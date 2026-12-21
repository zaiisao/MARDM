"""Read-only checks of the calibration contract. No optimizer is constructed."""
import json
from pathlib import Path
import pytest
from research.physics_ready_contract.contract import validate_calibration

ROOT = Path(__file__).resolve().parents[1]


def sample():
    c = json.loads((ROOT / 'research/physics_ready_contract/calibration.json').read_text())
    return c, c['trainable_names'], c['contract_sha256'], c['checkpoint_hashes']


def test_calibration_matches_recorded_ratios():
    c, names, digest, artifacts = sample()
    assert validate_calibration(c, names, digest, artifacts) == c['coefficient']


@pytest.mark.parametrize('field,value', [
    ('coefficient', 0), ('coefficient', float('nan')),
    ('optimizer_steps', 1), ('trainable_names', []),
    ('contract_sha256', 'wrong'), ('checkpoint_hashes', {}),
])
def test_calibration_rejects_mismatch(field, value):
    c, names, digest, artifacts = sample()
    c[field] = value
    with pytest.raises(ValueError):
        validate_calibration(c, names, digest, artifacts)


def test_canonical_contract_loads():
    from research.physics_ready_contract.contract import read_contract
    config = read_contract()
    assert config['penetration'] is False
    assert config['paired_difference']['enabled'] is False
