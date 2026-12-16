<!-- SPDX-License-Identifier: Apache-2.0 -->
# Qwen3.8 Flash · DGX UltraFast, changelog

## Publication fix, 2026-12-15

The image build shipped with eight stale source-hash pins: the manifest values
in `recipe/build/image/build.sh` and `recipe/build/image/build-iter6e.sh`
predate the published bytes of the files they pin, so a clean checkout refused
to build (issue #1). The block-retention gate's base-file manifest also pinned
a campaign-era hash for `v1/core/sched/scheduler.py`, which the publication
sanitization of the iter6 patch inserts had changed; it now tracks the
publication bytes (verified by rerunning the recorded reversal inside the
rebuilt image), and the parent image reference is fully qualified so podman
setups without unqualified-search-registries work. The iter6e loader gate's
heredoc `RUN` became a `python3 -c` line: Buildah 1.33 (podman 4.9.3) rejected
the heredoc attached to the command, and the podman build path is now exercised
end to end (the measured images were originally produced with the Docker
CLI). The T80 self-test also wrote its round-trip artifact to the working
directory, which the recipe mounts read-only; it now uses the container temp
directory, and the T80 container runs with `--userns=keep-id` so rootless
podman maps the build user to the host user instead of the subuid range. The
config env files now expand `$HOME` for the compile-cache mount at source
time (a literal `$HOME` reached the container CLI as an invalid named-volume
name). The rootless launchers also pass `-e HOME=/root`: under
`--userns=keep-id` a host user other than uid 1000 got the image's read-only
working directory as its home, so flashinfer could not create its workspace
and the engine failed at model inspection; `/root` is the user-owned mount
and `/root/.cache` the compile-cache mount, which matches the cache layout of
the measured runs. A new
`recipe/build/image/build-chain.sh` runs the whole image chain in dependency
order, the README quick start calls it, every chain script fails with a clear
message when its `FROM` base image has not been built yet, and CI now runs the
hash preflights on every push. CI also pins Python 3.12, the image's Python:
the runner default moved to 3.14, where the pinned numpy has no wheel and is
built from source, and the int4 quantization tests drift there.

## Licensing change

The whole repository is now licensed under Apache-2.0, matching the upstream recipe. The earlier noncommercial terms on original scripts, docs, data and images no longer apply. Attribution is kept through the root [NOTICE(LICENSE) file.

## v16b, promoted configuration

The v16b recipe combines the T80 dense-MTP drafter head, iteration-6d image, low-latency GEMM, verify-path top-k and retained draft blocks. Its candidate-window decode step measured **52.33 ms**. Three copy-heavy rounds at each stream count on one GB10 measured peak decode throughput of **74.1 / 110.0 / 132.9 / 155.5 / 175.8 / 191.5 / 205.8 / 212.2 tok/s at 1 / 2 / 3 / 4 / 5 / 6 / 7 / 8 streams**. The five-stream point was measured in two sessions: **174.87** and **175.78 tok/s** peak. The two evaluation seeds scored **459/492** and **458/492**.

This release includes the pinned public checkpoint downloads, T80 builder and reference report, complete iter6c-to-iter6d image inputs, source hash preflight and CPU tests.

## v15, recipe progression

Fast PLE gather, 65,536-id draft vocabulary, fp8 drafter experts, 16 GB KV pool and short-convolution H2D backport. Candidate-window step: **55.65 ms**. One evaluation seed: **459/492**.

## v13, recipe progression

Block rejection, probabilistic draft sampling and PLE gather tuning. Interleaved step: **67.167 ms**, alongside the original recipe at **68.276 ms**.
