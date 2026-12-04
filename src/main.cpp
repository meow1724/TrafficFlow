#include <chrono>
#include <cstdio>
#include <random>
#include <string>

#include "graph.hpp"
#include "routing.hpp"

int main() {
    Graph g = make_grid(100, 100, 42);
    std::string err;
    if (!validate(g, &err)) {
        std::printf("Invalid graph: %s\n", err.c_str());
        return 1;
    }
    std::printf("Graph: %d nodes, %d edges\n\n", g.num_nodes, g.num_edges());

    const float vmax = max_free_speed(g);
    const auto cost = free_flow_costs(g);

    // ---- Experiment 1: Dijkstra vs A* on random queries ----
    const int Q = 500;
    std::mt19937 rng(123);
    std::uniform_int_distribution<int32_t> pick(0, g.num_nodes - 1);

    int64_t exp_d = 0, exp_a = 0;
    double ms_d = 0, ms_a = 0;
    float worst_gap = 0;
    using clk = std::chrono::steady_clock;

    for (int i = 0; i < Q; ++i) {
        int32_t s = pick(rng), t = pick(rng);
        auto t0 = clk::now();
        Route d = dijkstra(g, cost, s, t);
        auto t1 = clk::now();
        Route a = astar(g, cost, s, t, vmax);
        auto t2 = clk::now();
        ms_d += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ms_a += std::chrono::duration<double, std::milli>(t2 - t1).count();
        exp_d += d.expanded;
        exp_a += a.expanded;
        worst_gap = std::max(worst_gap, std::abs(d.cost - a.cost));
    }
    std::printf("== Dijkstra vs A* (%d random queries, free-flow costs) ==\n", Q);
    std::printf("Dijkstra: avg %.0f nodes expanded, avg %.3f ms\n", (double)exp_d / Q, ms_d / Q);
    std::printf("A*      : avg %.0f nodes expanded, avg %.3f ms\n", (double)exp_a / Q, ms_a / Q);
    std::printf("A* expands %.1f%% fewer nodes; largest cost difference: %.6f s\n\n",
                100.0 * (1.0 - (double)exp_a / exp_d), worst_gap);

    // ---- Experiment 2: congestion-aware rerouting ----
    const int32_t cols = 100;
    int32_t src = 2 * cols + 2, dst = 97 * cols + 97;
    Route base = astar(g, cost, src, dst, vmax);

    // Overload every road on the free-flow route (2x capacity).
    std::vector<float> vehicles(g.num_edges(), 0.0f);
    for (int32_t e : base.edges) vehicles[e] = 2.0f * g.capacity[e];
    auto jam = congestion_costs(g, vehicles);

    Route smart = astar(g, jam, src, dst, vmax);
    std::printf("== Congestion-aware routing (%d -> %d) ==\n", src, dst);
    std::printf("Free-flow route : %zu roads, %.1f s with no traffic\n", base.edges.size(),
                base.cost);
    std::printf("Same route when jammed: %.1f s\n", route_cost(base, jam));
    std::printf("New route when jammed : %.1f s (%zu roads)\n", smart.cost, smart.edges.size());
    std::printf("Rerouting saves %.1f%% of travel time\n",
                100.0 * (1.0 - smart.cost / route_cost(base, jam)));
    return 0;
}