#!/usr/bin/env bash
# Use exactly the same fail-fast source checks locally and in GitHub Actions.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
python="${PYTHON:-python3}"
"$python" -m black --check src baseline ops checks
"$python" -m pyflakes src/apt_agent src/env src/learning src/evaluation src/preprocessing src/main.py src/config.py src/experiments.py src/storage.py src/artifacts.py src/detectors/artifacts.py src/detectors/preparation.py src/detectors/training.py src/detectors/commands.py src/detectors/models/temporal.py src/detectors/models/nodlink.py
"$python" -m compileall -q src baseline ops
"$python" -m unittest discover -s checks -v
for script in scripts/*.sh; do bash -n "$script"; done
"$python" -c 'from main import cli_main; cli_main()' --help
"$python" -c 'from env.commands import control_main; control_main()' --help
"$python" -c 'from learning.trajectory_generation.generate import main; main()' --help
"$python" -c 'from detectors.commands import detectorctl_main; detectorctl_main()' --help
PYTHON="$python" bash scripts/run_agent.sh --help
PYTHON="$python" bash scripts/run_detectors.sh --help
