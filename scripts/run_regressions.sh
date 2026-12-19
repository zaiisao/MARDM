#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
BASE_PYTHONPATH=${PYTHONPATH:-}
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$PWD:$PWD/research/verified-physmard/frozen_suite_v1${BASE_PYTHONPATH:+:$BASE_PYTHONPATH}"
"$PYTHON" -m pytest -q --import-mode=importlib tests \
  research/verified-physmard/frozen_suite_v1/tests_independent \
  research/verified-physmard/final_suite/test_*.py
PYTHONPATH="$PWD:$PWD/research/verified-physmard/frozen_suite_v2_1${BASE_PYTHONPATH:+:$BASE_PYTHONPATH}" \
  "$PYTHON" -m pytest -q --import-mode=importlib \
  research/verified-physmard/frozen_suite_v2_1/tests_independent
