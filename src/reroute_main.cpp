#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "graph.hpp"
#include "rerouting.hpp"
#include "routing.hpp"
#include "simulation.hpp"

namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

struct Result {
    int32_t finished = 0, steps = 0;
    double avg = 0, median = 0, p95 = 0, sim_ms = 0, reroute_ms = 0;
    RerouteStats stats;
};

Result run(const Graph& g, const Vehicles& initial, const SimParams& p, const RerouteParams& rp, bool enable, int32_t max_steps) {
    Vehicles v = initial;
    SimBuffers b;
    Result res;
    const float vmax = max_free_speed(g);
    int32_t done = 0, round = 0, s = 0;
    for (; s < max_steps && done < v.n; ++s) {
        if (enable && s > 0 && s % rp.interval == 0) {
            auto t0 = clk::now();
            reroute_vehicles(g, v, b.counts, p, rp, round++, vmax, res.stats);
            res.reroute_ms += ms_since(t0);
        }
        auto t1 = clk::now();
        done += step_cpu(g, v, b, s, p);
        res.sim_ms += ms_since(t1);
    }
    res.steps = s;
    std::vector<double> t;
    for (int32_t i = 0; i < v.n; ++i)
        if (v.status[i] == DONE) t.push_back((v.finish_step[i] - v.depart_step[i]) * p.dt);
    res.finished = static_cast<int32_t>(t.size());
    if (!t.empty()) {
        std::sort(t.begin(), t.end());
        double sum = 0;
        for (double x : t) sum += x;
        res.avg = sum / t.size();
        res.median = t[t.size() / 2];
        res.p95 = t[static_cast<size_t>(t.size() * 0.95)];
    }
    return res;
}

void print(const char* name, const Result& r, int32_t n) {
    std::printf("%-22s finished %d/%d | steps %5d | avg %7.1f s | median %7.1f s | p95 %7.1f s",
                name, r.finished, n, r.steps, r.avg, r.median, r.p95);
    std::printf(" | sim %.0f ms, reroute %.0f ms\n", r.sim_ms, r.reroute_ms);
}
}  // namespace

// Usage: reroute_experiment [vehicles] [interval] [threshold] [stagger] [pool]
int main(int argc, char** argv) {
    const int32_t n = argc > 1 ? std::atoi(argv[1]) : 50000;
    RerouteParams rp;
    if (argc > 2) rp.interval = std::max(1, std::atoi(argv[2]));
    if (argc > 3) rp.threshold = static_cast<float>(std::atof(argv[3]));
    if (argc > 4) rp.stagger = std::max(1, std::atoi(argv[4]));
    const int32_t pool = argc > 5 ? std::atoi(argv[5]) : 2000;
    const int32_t rows = 100, cols = 100, window = 600, max_steps = 12000;

    Graph g = make_grid(rows, cols, 42);
    SimParams p;
    const Vehicles initial = make_vehicles_pooled(g, cols, n, window, 7, pool);
    std::printf("%d vehicles | route pool %d | interval %d steps | threshold %.0f%% | stagger %d\n\n",
                n, pool, rp.interval, rp.threshold * 100.0f, rp.stagger);

    Result st = run(g, initial, p, rp, false, max_steps);
    Result dy = run(g, initial, p, rp, true, max_steps);
    print("Static routing", st, n);
    print("Congestion-aware", dy, n);

    std::printf("\nRerouting: %lld vehicles checked, %lld A* searches, %lld vehicles switched\n",
                (long long)dy.stats.considered, (long long)dy.stats.searches,
                (long long)dy.stats.rerouted);
    if (st.avg > 0 && dy.avg > 0) {
        std::printf("Average travel time change : %+.1f%%  (negative = rerouting helped)\n",
                    100.0 * (dy.avg / st.avg - 1.0));
        std::printf("95th percentile change     : %+.1f%%\n", 100.0 * (dy.p95 / st.p95 - 1.0));
        std::printf("Total completion time      : %d -> %d steps\n", st.steps, dy.steps);
    }
    std::printf("CSV,%d,%d,%.2f,%d,%.2f,%.2f,%.2f,%lld\n", n, rp.interval, rp.threshold,
                rp.stagger, st.avg, dy.avg, 100.0 * (dy.avg / st.avg - 1.0),
                (long long)dy.stats.rerouted);
    return 0;
}