#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the whole measured image chain in dependency order: the pinned base
# pair iter6c and iter6d (build.sh), then the patch-chain images iter6e,
# iter7a, iter7b, iter7c, iter7d, and the verification-gate image iter7g.
# The first two stages carry source-hash preflights and every stage runs
# offline CPU gates; the chain stops at the first failure. --print shows
# every stage's plan without building anything.
set -euo pipefail

mode="${1:---print}"
case "$mode" in --print|--run) ;; *) echo 'use --print or --run' >&2; exit 64 ;; esac
[ "$#" -le 1 ] || { echo 'too many arguments' >&2; exit 64; }

here="$(cd "$(dirname "$0")" && pwd)"
steps=(build.sh build-iter6e.sh build-iter7a.sh build-iter7b.sh build-iter7c.sh build-iter7d.sh build-iter7g.sh)

for step in "${steps[@]}"; do
  [ -f "$here/$step" ] || { echo "missing chain step: $step" >&2; exit 66; }
done

if [ "$mode" = --print ]; then
  for step in "${steps[@]}"; do
    echo "== plan for $step =="
    bash "$here/$step" --print
  done
  exit 0
fi

for step in "${steps[@]}"; do
  echo "== chain: running $step =="
  bash "$here/$step" --run
done
echo 'image chain complete: iter6c, iter6d, iter6e, iter7a, iter7b, iter7c, iter7d, iter7g'
