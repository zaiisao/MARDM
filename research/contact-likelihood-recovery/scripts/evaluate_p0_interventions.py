#!/usr/bin/env python3
"""Run the historical paired P0 contact-plan screen with corrected P3 conditions."""
import argparse
import hashlib
import runpy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SIBLING = Path('/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace')
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(SIBLING))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--condition-archive', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--n-motions', type=int, default=32)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    import physmard_dropout_probe as assets
    assets.PANEL = ROOT / 'research/historical-physical-evaluation/dev_panel_256.json'
    import models.foot_contact.geometry as geometry
    source = types.ModuleType('models.foot_contact.source')
    source.__path__ = []
    source_geometry = types.ModuleType('models.foot_contact.source.geometry')
    source_geometry.support_point_positions = geometry.support_point_positions
    source_model = types.ModuleType('models.foot_contact.source.model')
    source_model.support_point_positions = geometry.support_point_positions
    sys.modules['models.foot_contact.source'] = source
    sys.modules['models.foot_contact.source.geometry'] = source_geometry
    sys.modules['models.foot_contact.source.model'] = source_model
    import models.foot_contact.p3_conditioner as p3_module
    p3_module.sha256_file = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()

    sys.argv = [str(SIBLING/'experiments/contact_conditioning_recovery/evaluate_trained_generation.py'),
        '--arm', 'P0', '--checkpoint', args.checkpoint, '--device', args.device,
        '--output', args.output, '--variant', 'ema', '--n-motions', str(args.n_motions),
        '--mar', '18', '--cfg', '4.5', '--condition-archive', args.condition_archive]
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
