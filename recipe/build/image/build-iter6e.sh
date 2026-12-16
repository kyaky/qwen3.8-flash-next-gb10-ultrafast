#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the iter6e image (floor iter6d + deterministic QSA top-k stage) in its
# own script, leaving the base build.sh untouched. Preflight pins the five
# vendored kernel-det sources to the sha256 values of the publication copies
# (kernel-det snapshot @e0ef69d4f5575dad00d34e05479eaf4c6547bace; topk_det.cu
# and persistent_topk.cuh carry publication comment edits, executable content
# unchanged).
set -euo pipefail

mode="${1:---print}"
case "$mode" in --print|--run) ;; *) echo 'use --print or --run' >&2; exit 64 ;; esac
[ "$#" -le 1 ] || { echo 'too many arguments' >&2; exit 64; }

here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$here/Dockerfile.iter6e" ] || { echo 'missing Dockerfile.iter6e' >&2; exit 66; }
[ -f "$here/tests/test_iter6e_image.py" ] || { echo 'missing iter6e gate test' >&2; exit 66; }
iter6e='qwen38-flash-dgx:iter6e-20261012'

if ! (cd "$here/src/kernel-det" && sha256sum --check --status <<'SHA256'
138cacfc5eb117f0922d53c88727e4d0dc26dcfb246c3d401fc280cfc726cc71  build_det.py
b103fbeaf7589b9468471142ad0b30012a076f93d20ba11fc5ff6dcb1ecd32a6  bindings_det.cpp
f10e769fa49ee7fc655bffd81e8051be2d77a3d0ba939c80bb7023fc44dd9732  topk_det.cu
16939700ae389750782ff5c0d5b9caef59aa0ff8b869b64ec94fa72c814910ee  torch_utils.h
8c3e2b402341210af0ef4cff350169f3b26dadc1d4967db7c3285ede0f938dcb  persistent_topk.cuh
SHA256
); then
  echo 'kernel-det source sha256 mismatch; refusing build' >&2
  exit 65
fi

build_cmd="docker build --network none --pull=false -f '$here/Dockerfile.iter6e' -t '$iter6e' '$here'"
gate_cmd="docker run --rm --network none --memory 8g \
  -v '$here/tests/test_iter6e_image.py:/tmp/t.py:ro' \
  -v '$here/src:/selftest/src:ro' \
  --entrypoint python3 '$iter6e' /tmp/t.py"

if [ "$mode" = --print ]; then
  printf '%s\n' "$build_cmd" "$gate_cmd"
  exit 0
fi

base='qwen38-flash-dgx:iter6d-20260910'
docker image inspect "$base" >/dev/null 2>&1 || {
  echo "base image $base is missing; build it first: bash recipe/build/image/build.sh --run" >&2
  echo '(or the whole chain at once: bash recipe/build/image/build-chain.sh --run)' >&2
  exit 66
}
eval "$build_cmd"
eval "$gate_cmd"

docker image inspect "$iter6e" --format '{{.Id}}'
