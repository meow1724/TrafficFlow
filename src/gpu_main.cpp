#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

#include "gpu_sim.hpp"
#include "graph.hpp"
#include "simulation.hpp"

namespace {
using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}
double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}

int run(int argc, char** argv) {
    const int32_t n = argc > 1 ? std::atoi(argv[1]) : 50000;
    const int32_t pool = argc > 2 ? std::atoi(argv[2]) : 2000;
    const int reps = argc > 3 ? std::max(1, std::atoi(argv[3])) : (n >= 200000 ? 1 : 3);
    const int32_t max_steps = argc > 4 ? std::atoi(argv[4]) : 8000;
    const int32_t rows = 100, cols = 100, window = 600;

    if (!gpu_available()) {
        std::printf("No CUDA GPU found. In Colab: Runtime > Change runtime type > T4 GPU.\n");
        return 2;
    }
    const double ctx_ms = gpu_init_ms();
    std::printf("GPU: %s | CUDA context init %.1f ms (one-time, excluded from timings)\n", gpu_info().c_str(), ctx_ms);

    Graph g = make_grid(rows, cols, 42);
    SimParams p;
    auto t0 = clk::now();
    const Vehicles initial = make_vehicles_pooled(g, cols, n, window, 7, pool);
    std::printf("Graph: %d nodes, %d edges | %d vehicles | route pool %d | built in %.0f ms\n",
                g.num_nodes, g.num_edges(), n, std::min(pool, n), ms_since(t0));

    // ---------------- CPU reference (same input, run `reps` times) ----------------
    std::vector<double> cpu_times;
    Vehicles cpu;
    int32_t steps = 0;
    for (int r = 0; r < reps; ++r) {
        Vehicles v = initial;            // copy is outside the timed region
        SimBuffers b;
        int32_t done = 0, s = 0;
        auto c0 = clk::now();
        for (; s < max_steps && done < n; ++s) done += step_cpu(g, v, b, s, p);
        cpu_times.push_back(ms_since(c0));
        steps = s;
        cpu = std::move(v);
    }
    const Metrics cm = compute_metrics(g, cpu, SimBuffers{});
    std::printf("Simulated %d steps (%s) | finished %d / %d\n", steps,
                cm.done == n ? "all vehicles arrived" : "stopped at max_steps", cm.done, n);

    // ---------------- GPU: exactly the same number of steps ----------------
    GpuSim sim(g, initial, p);
    sim.run(std::min(steps, 20));        // warm-up: first launches pay one-time driver costs
    std::vector<double> gpu_times;
    for (int r = 0; r < reps; ++r) {
        sim.reset();
        gpu_times.push_back(sim.run(steps));
    }
    Vehicles gpu = initial;
    const double download_ms = sim.download(gpu);
    const int32_t gpu_done = sim.done_count();

    // ---------------- Correctness ----------------
    int64_t mism = 0;
    for (int32_t i = 0; i < n; ++i) mism += (cpu.finish_step[i] != gpu.finish_step[i]);
    const bool same = cpu.status == gpu.status && cpu.cur_edge == gpu.cur_edge &&
                      cpu.route_idx == gpu.route_idx && cpu.finish_step == gpu.finish_step &&
                      cpu.pos == gpu.pos && cpu.speed == gpu.speed && gpu_done == cm.done;
    std::printf("\n== Correctness (CPU vs GPU, same run) ==\n");
    std::printf("Full vehicle state identical : %s\n", same ? "YES" : "NO  <-- BUG");
    std::printf("finish_step mismatches       : %lld / %d\n", (long long)mism, n);
    std::printf("Fingerprint CPU / GPU        : %llu / %llu\n",
                (unsigned long long)finish_hash(cpu), (unsigned long long)finish_hash(gpu));

    // ---------------- Timing ----------------
    const double cpu_ms = median(cpu_times), gpu_ms = median(gpu_times);
    const double up_ms = sim.upload_ms();
    const double e2e_ms = up_ms + gpu_ms + download_ms;
    const double work = static_cast<double>(n) * steps;  // vehicle-steps (every vehicle, every step)
    std::printf("\n== Timing (median of %d run%s, %d steps on both sides) ==\n", reps,
                reps > 1 ? "s" : "", steps);
    std::printf("CPU total                : %10.2f ms\n", cpu_ms);
    std::printf("GPU upload (once)        : %10.2f ms\n", up_ms);
    std::printf("GPU compute (all steps)  : %10.2f ms\n", gpu_ms);
    std::printf("GPU download (once)      : %10.2f ms\n", download_ms);
    std::printf("GPU end-to-end           : %10.2f ms\n", e2e_ms);
    std::printf("Speedup, compute only    : %10.2fx   (>1 means GPU faster)\n", cpu_ms / gpu_ms);
    std::printf("Speedup, end-to-end      : %10.2fx\n", cpu_ms / e2e_ms);
    std::printf("Throughput CPU           : %10.0f vehicle-steps/ms\n", work / cpu_ms);
    std::printf("Throughput GPU (compute) : %10.0f vehicle-steps/ms\n", work / gpu_ms);
    std::printf("CSV,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n", n, steps, cpu_ms, gpu_ms, up_ms, download_ms, ctx_ms);
    return same ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}