#!/usr/bin/env bash
# Run once from a Perlmutter login node with Python 3.11 available.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bash "$here/setup.sh"
bash "$here/setup_agents.sh" "$@"
