#!/usr/bin/env bash
# Install the tested environment (Python 3.11, PyTorch 2.1.2 with CUDA 12.1 wheels, ESPnet dependencies, NIST SCTK)
# into a NEW virtual environment.
#
#   bash env/h20/install.sh /path/to/new/venv
#
# The commands mirror the ones that built the environment used for the reported experiments: pinned wheels only
# (--no-deps), the pure-Python source packages listed in sdist-pure-python.txt are built as wheels first, then PyTorch from the
# cu121 index, then SCTK is compiled from third_party/sctk. Needs python3.11 (override with PYTHON=/path/to/python3.11), a C
# compiler and make for SCTK, and network access to pypi.org and download.pytorch.org.
set -euo pipefail
if [[ $# != 1 ]]; then echo 'Usage: install.sh NEW_VENV_DIR' >&2; exit 2; fi
prefix=$(realpath -m "$1")
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)
if [[ -e "$prefix" ]]; then echo 'Prefix already exists; refusing to overwrite.' >&2; exit 2; fi
PYBIN=${PYTHON:-python3.11}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_CONFIG_FILE=/dev/null
wheels=$(mktemp -d)
trap 'rm -rf "$wheels"' EXIT
"$PYBIN" -m venv "$prefix"
P="$prefix/bin/python"
PIPI=("$P" -m pip install --timeout 180 --retries 8 --no-compile --no-deps)
"${PIPI[@]}" --index-url https://pypi.org/simple pip==24.0 setuptools==69.5.1 wheel==0.43.0
SDIST=()
while read -r name; do
  [ -n "$name" ] || continue
  spec=$(grep -iE "^${name}==" "$here/requirements-pypi.lock.txt") || { echo "!! $name not in the lock file" >&2; exit 2; }
  SDIST+=("$spec")
done < "$here/sdist-pure-python.txt"
"$P" -m pip wheel --timeout 180 --retries 8 --no-deps --no-build-isolation --index-url https://pypi.org/simple -w "$wheels" "${SDIST[@]}"
for w in "$wheels"/*.whl; do
  case "$w" in *-py3-none-any.whl|*-py2.py3-none-any.whl) ;; *) echo "!! a source package produced a binary wheel: $w" >&2; exit 2;; esac
done
"${PIPI[@]}" --index-url https://pypi.org/simple --find-links "$wheels" --only-binary=:all: -r "$here/requirements-pypi.lock.txt"
"${PIPI[@]}" --index-url https://download.pytorch.org/whl/cu121 --only-binary=:all: -r "$here/requirements-torch.lock.txt"
bash "$repo/env/build_sctk.sh" --prefix "$prefix"
"$P" "$repo/env/restore_sctk_sources.py" "$prefix/share/probal-sctk" "$repo/third_party/sctk"
PROBAL_ROOT="$repo" "$P" "$repo/env/doctor.py" --allow-no-cuda
echo "Environment ready: source $prefix/bin/activate"
