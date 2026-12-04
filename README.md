# TrafficFlow

GPU-accelerated traffic simulation and congestion-aware route optimization in C++17 / CUDA.

**[Live demo](https://meow1724.github.io/TrafficFlow/)**: static routing vs dynamic rerouting, side by side.

![Benchmark](benchmarks/plots/speedup.png)

*Single-threaded CPU baseline (Colab Xeon @ 2.0 GHz) vs Tesla T4. Both axes on the left are logarithmic. At 100k+ vehicles the run stops at 8,000 steps with the network gridlocked; CPU and GPU simulate identical work.*

## What it does
- Directed road graph in CSR format with Structure-of-Arrays layout, built from an edge list with validation
- Dijkstra and A* sharing one implementation (Dijkstra = A* with a zero heuristic), plus congestion-aware edge costs (BPR function)
- Density-based traffic model: `speed = free_speed × max(0.05, 1 − vehicles/capacity)`
- Dynamic rerouting with staggered rounds and an improvement threshold
- CPU reference and CUDA backend that produce **bit-identical vehicle state** at every tested size

## Results (all measured; raw data in `benchmarks/results/`)

| Experiment | Result |
|---|---|
| A* vs Dijkstra (500 random queries, 100×100 grid) | A* expands **68.7% fewer nodes** (1,565 vs 4,994 avg) and is ~1.9× faster (0.221 vs 0.428 ms); cost difference 0 |
| Congestion slowdown (50k vehicles, individual routes) | Average trip time **1.85×** the free-flow time |
| Dynamic rerouting (50k vehicles, interval 30, stagger 4, threshold 10%) | Avg trip **−12.5%** (998 → 873 s), p95 **−16.2%**, median −2.6%, completion 7,522 → 4,540 steps |
| GPU vs 1-thread CPU | **1.9×** at 1k vehicles, **~50×** at 250k–500k (compute-only 50.4×, end-to-end 49.8× at 250k) |
| CPU/GPU crossover | None in the tested range: GPU faster at every size from 1k to 500k vehicles |
| Road counting: atomics vs warp-aggregated (1M items, microbenchmark) | Uniform load 0.94× (slightly slower), hotspot load **2.31× faster** |

| Vehicles | Steps | GPU speedup (compute) | GPU speedup (end-to-end) |
|---|---|---|---|
| 1,000 | 1,671 | 1.94× | 1.88× |
| 5,000 | 1,675 | 5.71× | 5.42× |
| 10,000 | 1,687 | 5.53× | 5.36× |
| 25,000 | 2,675 | 10.38× | 10.07× |
| 50,000 | 7,464 | 21.23× | 20.87× |
| 100,000 | 8,000 | 33.42× | 32.99× |
| 250,000 | 8,000 | 50.39× | 49.76× |
| 500,000 | 8,000 | 49.96× | 49.57× |

**Hardware:** Tesla T4 (15 GB), Intel Xeon @ 2.0 GHz (Colab VM, 2 vCPUs), CUDA 13.0, compute capability 7.5.
**Methodology:** median of 3–5 runs after a warm-up. End-to-end = upload + compute + download. One-time CUDA context initialization (~120–160 ms) is reported separately and excluded.

## Design decisions
- **Three-phase step** (count vehicles per road → compute road speeds → move vehicles). Each vehicle reads a snapshot, so one GPU thread per vehicle is race-free. Counts are integers, so atomics give exact results.
- **State stays on the GPU.** Static data is uploaded once and only the final state is copied back.
- **`--fmad=false`** makes GPU float rounding match the CPU, so tests use exact equality instead of a tolerance.
- **Routing stays on the CPU.** Dijkstra/A* parallelize poorly, and rerouting runs only every 30 steps.
- **Road counts don't fit in shared memory** (39,600 ints = 158 KB, above the 48 KB per block), so I compared global atomics with warp-aggregated atomics (`__match_any_sync`) instead.
- **Staggered rerouting** (1/4 of vehicles per round) avoids the herding effect where everyone switches to the same road at once.

## Testing
- 23 CPU tests (CSR construction, invalid input, Dijkstra vs known paths, A* == Dijkstra on random queries, determinism, rerouting) and 5 CUDA tests (step-by-step CPU/GPU comparison, block-boundary sizes, zero vehicles, pooled routes, reset)
- CUDA `compute-sanitizer --tool memcheck`: 0 errors

## Limitations
- Synthetic grid and synthetic demand (2,000 pooled origin-destination routes), not real traffic data
- Simplified macroscopic speed model; vehicles don't carry leftover distance onto the next road
- **Rerouting runs on the CPU only; the GPU backend simulates fixed routes.** Rerouting took ~73 s of CPU time for 326k A* searches at 50k vehicles, and memoization saved only ~9%
- Rerouting result is a single deterministic scenario, not averaged over seeds
- CPU baseline is single-threaded on a shared Colab VM; a multi-core or desktop CPU would narrow the gap
- The 100k+ runs stop at 8,000 steps with the network gridlocked (e.g. 301k of 500k vehicles finished at 500k)
- The atomics comparison is an isolated microbenchmark, not measured inside the full simulation
- The demo (20×20 grid) is an illustration; headline numbers come from the 100×100 experiments

## Build and run
```bash
cmake -S . -B build && cmake --build build   # CUDA backend is built automatically if nvcc exists
./build/tests                                # CPU tests
./build/trafficflow                          # Dijkstra vs A* experiment
./build/simulate 50000                       # CPU simulation
./build/reroute_experiment                   # static vs dynamic rerouting
./build/make_snapshots                       # regenerates docs/data.json for the demo
# With a GPU (e.g. Colab T4):
./build/cuda_tests && ./build/simulate_gpu 250000 2000 3
bash scripts/run_benchmarks.sh && python3 scripts/plot_results.py
```

## Project layout
`include/`, `src/`: graph, routing, simulation, rerouting, CUDA backend · `tests/` · `benchmarks/` · `scripts/` · `docs/` (GitHub Pages demo)