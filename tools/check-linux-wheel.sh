#!/usr/bin/env bash
# Optional host-specific smoke test. Never switch the user's default toolchain.
set -euo pipefail
umask 077
if [[ $# != 1 || $(uname -sm) != 'Linux x86_64' ]]; then
    echo 'Usage on Linux x86-64: bash tools/check-linux-wheel.sh NEW_WHEEL_DIR' >&2
    exit 2
fi
for tool in rustc cargo; do
    if [[ $("$tool" --version) != "$tool 1.100.1 "* ]]; then
        echo "Expected $tool 1.100.1 on PATH" >&2
        exit 2
    fi
done
python3.15 -IB -c 'import numpy, pip, pytest, sys; sys.exit(sys.implementation.name != "cpython")'
mkdir -- "$1"
out=$(cd -- "$1" && pwd -P)
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export CARGO_TARGET_DIR="$work/target" CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYO3_PYTHON="$(command -v python3.15)"
cargo test --locked --offline --jobs 1
maturin build --locked --offline --release --jobs 1 --interpreter "$PYO3_PYTHON" --out "$out"
python3.15 -IB -m venv --without-pip --system-site-packages "$work/venv"
py="$work/venv/bin/python"
"$py" -IB -m pip --disable-pip-version-check install --no-index --no-deps --ignore-installed "$out"/*.whl
"$py" -IB -c 'from pathlib import Path
import particle_filter_rs as pf, sys
if not Path(pf.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    sys.exit("Wrong wheel loaded")
print(pf.__file__)'
"$py" -IB -m pytest -p no:cacheprovider -q tests/test_parity.py
