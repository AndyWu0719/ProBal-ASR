#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || "$1" != --prefix ]]; then echo 'Usage: setup_env.sh --prefix PATH' >&2; exit 2; fi
prefix=$(realpath -m "$2")
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -e "$prefix" ]]; then echo 'Prefix already exists; refusing overwrite.' >&2; exit 2; fi
cache="${PROBAL_INSTALL_CACHE:-$(dirname -- "$prefix")/.probal-install-cache}"
mkdir -p "$cache/conda" "$cache/pip"
export PIP_CONFIG_FILE=/dev/null
export CONDA_PKGS_DIRS="$cache/conda" PIP_CACHE_DIR="$cache/pip" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR
TMPDIR=$(mktemp -d /tmp/pbi-XXXXXX)
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
conda create -y --prefix "$prefix" --file "$repo/env/conda-explicit.txt"
"$prefix/bin/python" -m pip install --timeout 180 --retries 8 --index-url https://pypi.org/simple --no-deps pip==24.0 setuptools==69.5.1 wheel==0.43.0 Cython==0.29.37 numpy==1.23.5
"$prefix/bin/python" -m pip install --timeout 180 --retries 8 --no-build-isolation --index-url https://pypi.org/simple --no-deps ctc_segmentation==1.7.4
"$prefix/bin/python" -m pip install --timeout 180 --retries 8 --index-url https://pypi.org/simple --no-deps Cython==3.3.0
"$prefix/bin/python" -m pip install --timeout 180 --retries 8 --no-build-isolation --index-url https://pypi.org/simple --no-deps -r "$repo/env/pip-requirements-pypi.txt"
"$prefix/bin/python" -m pip install --timeout 180 --retries 8 --no-deps --find-links "$cache/wheels" --index-url https://download.pytorch.org/whl/cu121 -r "$repo/env/pip-requirements-torch.txt"
bash "$repo/env/build_sctk.sh" --prefix "$prefix"
"$prefix/bin/python" "$repo/env/restore_sctk_sources.py" "$prefix/share/probal-sctk" "$repo/third_party/sctk"
PROBAL_ROOT="$repo" "$prefix/bin/python" "$repo/env/doctor.py" --allow-no-cuda
