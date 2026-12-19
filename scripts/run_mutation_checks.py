"""Run historical mutation probes without modifying historical result files."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
suite = root / 'research/verified-physmard'
with tempfile.TemporaryDirectory(prefix='physmard-mutations-') as tmp:
    tmp = Path(tmp)
    for version, filename in [('v1', 'mutation_probe.py'), ('v21', 'mutation_probe_v2.py')]:
        source = (suite / filename).read_text()
        source = source.replace('ROOT = Path(__file__).resolve().parents[2]', f'ROOT = Path({str(root)!r})')
        source = source.replace('(Path(__file__).parent / "mutation_results.json")',
                                f'Path({str(tmp / "v1.json")!r})')
        source = source.replace('Path(__file__).with_name("v2_1_mutation_results.json")',
                                f'Path({str(tmp / "v21.json")!r})')
        probe = tmp / (version + '.py')
        probe.write_text(source)
        env = os.environ.copy()
        oracle = suite / ('frozen_suite_v1' if version == 'v1' else 'frozen_suite_v2_1')
        paths = [str(root), str(oracle), str(oracle / 'tests_independent')]
        if env.get('PYTHONPATH'): paths.append(env['PYTHONPATH'])
        env['PYTHONPATH'] = os.pathsep.join(paths)
        subprocess.run([sys.executable, str(probe)], cwd=root, env=env, check=True)
