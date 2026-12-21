"""Validate the pinned, read-only physics continuation contract."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/physics_ready_direct_training.json'


def validate_calibration(calibration, names, expected_digest, artifacts):
    coefficient = calibration['coefficient']
    if not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError('physics coefficient must be finite and positive')
    if calibration['trainable_names'] != list(names):
        raise ValueError('calibration trainable parameter mismatch')
    if calibration['contract_sha256'] != expected_digest:
        raise ValueError('calibration contract mismatch')
    if calibration['checkpoint_hashes'] != artifacts:
        raise ValueError('calibration checkpoint mismatch')
    if len(calibration['rows']) != 8 or calibration['optimizer_steps'] != 0:
        raise ValueError('invalid calibration provenance')
    import statistics
    ratios = [r['native_norm'] / r['physical_norm'] for r in calibration['rows']]
    if not math.isclose(coefficient, statistics.median(ratios), rel_tol=1e-12):
        raise ValueError('coefficient does not match calibration')
    return coefficient


def read_contract():
    from .calibrate import contract_digest
    from physmard_direct_profile import ARTIFACTS
    config = json.loads(CONFIG.read_text())
    calibration = json.loads((ROOT / config['calibration']).read_text())
    names = config['trainable_names']
    coefficient = validate_calibration(calibration, names, contract_digest(names),
                                       {k: v[2] for k, v in ARTIFACTS.items()})
    if coefficient != config['physics_coefficient']:
        raise ValueError('configured coefficient differs from calibration')
    return config
