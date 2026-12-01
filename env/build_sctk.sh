#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || "$1" != --prefix ]]; then echo 'Usage: build_sctk.sh --prefix PATH' >&2; exit 2; fi
prefix=$(realpath -m "$2")
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
dest="$prefix/share/probal-sctk"
if [[ -e "$dest/bin/sclite" ]]; then echo "Existing SCTK at $dest; refusing overwrite" >&2; exit 2; fi
mkdir -p "$dest"
cp -a "$repo/third_party/sctk/." "$dest/"
make -C "$dest" config
make -C "$dest" -j2 all
make -C "$dest" install
printf '%s\n' "SCTK installed: $dest/bin/sclite"
