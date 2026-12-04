#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "graph.hpp"
#include "simulation.hpp"

int main(int argc, char** argv) {
    const int32_t n = argc > 1 ? std::atoi(argv[1]) : 20000;
    const int32_t rows = 100, cols = 100, depart_window = 600, max_steps = 8000;
    using clk = std::chrono::steady_clock;

    Graph g = make_grid(rows, cols, 42);
    SimParams p;

    auto t0 = clk::now();
    Vehicles v = make_vehicles(g, cols, n, depart_window, 7);
    double setup_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    std::printf("Graph: %d nodes, %d edges | %d vehicles | routes built in %.0f ms\n", g.num_nodes, g.num_edges(), n, setup_ms);

    // Lower bound: average travel time if every vehicle had empty roads.
    double free_sum = 0;
    for (int32_t i = 0; i < n; ++i)
        for (int32_t k = 0; k < v.route_len[i]; ++k)
            free_sum += g.free_flow_time[v.route_edges[v.route_start[i] + k]];
    const double free_avg = n ? free_sum / n : 0;

    SimBuffers b;
    int32_t done = 0, step = 0;
    double sim_ms = 0;
    for (; step < max_steps && done < n; ++step) {
        auto s0 = clk::now();
        done += step_cpu(g, v, b, step, p);
        sim_ms += std::chrono::duration<double, std::milli>(clk::now() - s0).count();

        if (step % 500 == 0) {
            Metrics m = compute_metrics(g, v, b);
            std::printf("step %5d | waiting %6d active %6d done %6d | avg speed %5.2f m/s | "
                        "max occupancy %.2f\n",
                        step, m.waiting, m.active, m.done, m.avg_speed, m.max_occupancy);
        }
    }

    Metrics m = compute_metrics(g, v, b);
    std::printf("\n== Result ==\n");
    std::printf("Steps simulated      : %d (%s)\n", step,
                done == n ? "all vehicles arrived" : "stopped at max_steps");
    std::printf("Vehicles finished    : %d / %d\n", m.done, n);
    std::printf("Avg travel time      : %.1f s\n", m.avg_travel_steps * p.dt);
    std::printf("Avg free-flow time   : %.1f s (empty roads)\n", free_avg);
    if (free_avg > 0 && m.done)
        std::printf("Congestion slowdown  : %.2fx\n", m.avg_travel_steps * p.dt / free_avg);
    std::printf("CPU sim time         : %.1f ms (%.1f vehicle-steps/ms)\n", sim_ms,
                sim_ms > 0 ? (double)n * step / sim_ms : 0.0);
    std::printf("Result fingerprint   : %llu\n", (unsigned long long)finish_hash(v));
    return 0;
}