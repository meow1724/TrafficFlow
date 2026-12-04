#!/usr/bin/env bash
# Run from the repo root, after building with CUDA (Colab).
set -euo pipefail
mkdir -p benchmarks/results
OUT=benchmarks/results/sweep_t4.csv
echo "vehicles,steps,cpu_ms,gpu_compute_ms,upload_ms,download_ms,ctx_ms" > "$OUT"
for n in 1000 2000 5000 10000 25000 50000 100000 250000 500000; do
  reps=5
  if [ "$n" -ge 100000 ]; then reps=3; fi
  ./build/simulate_gpu "$n" 2000 "$reps" | tee /dev/stderr | grep '^CSV,' | cut -d, -f2- >> "$OUT"
done
echo "Wrote $OUT"