#!/usr/bin/env bash
# Recreate the whole ToaD experiment (IDATG2208 portfolio, paper 2) from a fresh clone.
#
#   1. setup.sh        builds the authors' LightGBM fork and installs it into .venv
#   2. python/data.py  downloads both datasets into data/raw/
#   3. nbconvert       runs ToaD.ipynb, then book_recipe.ipynb (it reads ToaD.ipynb's results)
#
# Usage:   bash reproduce.sh              # setup + data + both notebooks
#          bash reproduce.sh --skip-setup # reuse an existing .venv
# Needs:   git, uv, cmake, a C++ compiler (see setup.sh)
#
# The notebooks are executed in place, so their saved outputs are replaced.
# Trained models are cached in results/cache/, so an interrupted run resumes.

# Re-run under bash if started as `sh reproduce.sh`.
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOTEBOOKS=(notebooks/ToaD.ipynb notebooks/book_recipe.ipynb)  # order matters

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

cd "$REPO_ROOT"

if [[ "${1:-}" != "--skip-setup" ]]; then
    step "Setting up the environment (setup.sh)"
    bash "$REPO_ROOT/setup.sh"
fi

step "Downloading the datasets"
uv run python python/data.py

for nb in "${NOTEBOOKS[@]}"; do
    step "Running $nb"
    # timeout=-1: no per-cell time limit, training cells can run for a long time
    uv run jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 "$nb"
done

step "Done"
echo "Results are in results/, executed notebooks in notebooks/."
