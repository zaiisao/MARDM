"""Kill direct-path mutations through production-path tests in subprocesses."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TEST = "tests/test_direct_physics_ready.py"
PROBES = {
    "native": "::test_loss_direct_selection[native-native]",
    "vlb": "::test_loss_direct_selection[nelbo-vlb]",
    "proxy_first": "::test_proxy_calls_and_physical_gradients",
    "proxy_second": "::test_proxy_calls_and_physical_gradients",
    "generation": "::test_generation_direct[generate-1.0]",
    "phase": "::test_order_and_padding",
    "side": "::test_order_and_padding",
    "detach": "::test_proxy_calls_and_physical_gradients",
    "mar": "::test_mar_invariance_geometry_and_direct_response",
    "mask": "::test_order_and_padding",
}


def main():
    results = []
    for mutation, test in PROBES.items():
        env = dict(os.environ, DIRECT_MUTATION=mutation, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short",
                            TEST + test], cwd=ROOT, env=env, text=True, capture_output=True)
        # Require a test assertion failure, not an import or collection error.
        killed = p.returncode == 1 and "FAILED " in p.stdout and "ERROR " not in p.stdout
        results.append(dict(mutation=mutation, killed=killed, returncode=p.returncode,
                            output=p.stdout if not killed else p.stdout.split("short test summary")[-1][-700:]))
    path = Path(__file__).with_name("direct_mutations.json")
    path.write_text(json.dumps(results, indent=2) + "\n")
    if not all(r["killed"] for r in results):
        raise SystemExit("surviving mutations: " + str([r["mutation"] for r in results if not r["killed"]]))


if __name__ == "__main__":
    main()
