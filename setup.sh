#!/usr/bin/env bash
# Setup for the ToaD reproduction (IDATG2208 portfolio, paper 2).
#
# Builds the authors' LightGBM fork (external/LightGBM-ToaD, pinned as a git
# submodule) and installs it into this project's uv virtual environment.
#
# Usage:   ./setup.sh
# Needs:   git, uv, cmake, a C++ compiler
#          macOS: Homebrew (for libomp) and Xcode command line tools
#
# Safe to run again: it rebuilds the fork from scratch each time.

# Re-run under bash if started as `sh setup.sh` (dash on Ubuntu lacks arrays/[[ ]]).
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"

set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOAD_DIR="$REPO_ROOT/external/LightGBM-ToaD"
VENV_DIR="$REPO_ROOT/.venv"
JOBS="$( (sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4) )"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

cd "$REPO_ROOT"

# ---------------------------------------------------------------------------
# 1. Check required tools
# ---------------------------------------------------------------------------
step "Checking required tools"
for tool in git uv cmake; do
    command -v "$tool" >/dev/null 2>&1 || fail "'$tool' not found. Install it first."
done
command -v c++ >/dev/null 2>&1 || fail "No C++ compiler found (on macOS: xcode-select --install)."
echo "git, uv, cmake and c++ found."

# ---------------------------------------------------------------------------
# 2. OpenMP (macOS only: Apple clang ships without it)
# ---------------------------------------------------------------------------
# GCC 15+ no longer includes <cstdint> transitively; the fork's json11.cpp relies on it.
CMAKE_ARGS=("-DCMAKE_CXX_FLAGS=-include cstdint")
if [[ "$(uname -s)" == "Darwin" ]]; then
    step "macOS detected: making sure libomp is installed"
    command -v brew >/dev/null 2>&1 || fail "Homebrew not found. Install it from https://brew.sh"
    if ! brew list libomp >/dev/null 2>&1; then
        brew install libomp
    fi
    OMP="$(brew --prefix libomp)"
    [[ -f "$OMP/include/omp.h" ]] || fail "libomp is installed but $OMP/include/omp.h is missing."
    echo "libomp found at $OMP"

    # Point CMake at Homebrew's libomp explicitly; its own detection is unreliable.
    CMAKE_ARGS+=(
        "-DOpenMP_C_FLAGS=-Xpreprocessor -fopenmp -I$OMP/include"
        "-DOpenMP_CXX_FLAGS=-Xpreprocessor -fopenmp -I$OMP/include"
        "-DOpenMP_C_LIB_NAMES=omp"
        "-DOpenMP_CXX_LIB_NAMES=omp"
        "-DOpenMP_omp_LIBRARY=$OMP/lib/libomp.dylib"
    )
fi

# ---------------------------------------------------------------------------
# 3. Submodule: fetch the pinned commit of the authors' fork
# ---------------------------------------------------------------------------
# The paper refers to release v1.0.0, but the repository has no such tag.
# The submodule is pinned to a commit on the 'submission' branch instead.
step "Fetching the LightGBM-ToaD submodule (pinned commit)"
git submodule update --init --recursive
TOAD_COMMIT="$(git -C "$TOAD_DIR" rev-parse HEAD)"
echo "LightGBM-ToaD at commit $TOAD_COMMIT"

# ---------------------------------------------------------------------------
# 4. Python environment with uv
# ---------------------------------------------------------------------------
step "Setting up the Python environment with uv"
if [[ -f "$REPO_ROOT/pyproject.toml" ]]; then
    # --inexact: keep packages not in the lockfile (our ToaD build is one of them)
    uv sync --inexact
else
    [[ -d "$VENV_DIR" ]] || uv venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# build-python.sh calls 'pip' directly, so the venv needs its own pip.
uv pip install pip
# A LightGBM from PyPI would shadow the ToaD build; remove it if present.
uv pip uninstall lightgbm >/dev/null 2>&1 || true

# ---------------------------------------------------------------------------
# 5. Build the C++ library
# ---------------------------------------------------------------------------
step "Building LightGBM-ToaD (C++) with $JOBS jobs"
cd "$TOAD_DIR"
rm -rf build
cmake -B build -S . "${CMAKE_ARGS[@]+"${CMAKE_ARGS[@]}"}"
cmake --build build -j"$JOBS"

# ---------------------------------------------------------------------------
# 6. Install the Python package, reusing the library just built
# ---------------------------------------------------------------------------
step "Installing the lightgbm Python package from the fork"
sh ./build-python.sh install --precompile
cd "$REPO_ROOT"

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
step "Setup complete"
echo "LightGBM-ToaD commit: $TOAD_COMMIT"
echo "Activate the environment with:  source .venv/bin/activate"
