#!/usr/bin/env bash
# From the project root. Set PYTHON if the active Python does not have torch/numpy.
set -eu
out="${1:-results/仿射归一化}"
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1
for series in 'long/ETTh2_h' 'joint/Weather_s' 'joint/ETTh1_s' 'long/ETTh1_h'; do
  case "$series" in long/*) ids='192_s2023 336_s2023 720_s2023';; *) ids='2023 2024 2025';; esac
  pids=''
  for id in $ids; do
    src="${series}${id}"; dest="$out/${src#*/}"
    mkdir -p "$dest"
    "${PYTHON:-python}" experiments/revin_affine.py "results/改进门控/$src" --out "$dest" >"$dest/run-$(date +%Y%m%d%H%M%S)-$$.log" 2>&1 &
    pids="$pids $!"
  done
  fail=0; for pid in $pids; do wait "$pid" || fail=1; done
  [ "$fail" = 0 ] || { echo "Failed: $series (see $out/*/run-*.log)" >&2; exit 1; }
  echo "Completed $series"
done
