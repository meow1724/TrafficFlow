#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "graph.hpp"
#include "rerouting.hpp"
#include "routing.hpp"
#include "simulation.hpp"

namespace {

constexpr float kLaneOffset = 10.0f;  // meters: each direction is drawn on its own side

struct Geo {
    std::vector<int32_t> from;
    std::vector<float> ox, oy;       // per-edge lane offset
};

Geo make_geo(const Graph& g) {
    Geo geo;
    const int32_t m = g.num_edges();
    geo.from.assign(m, 0);
    geo.ox.assign(m, 0.0f);
    geo.oy.assign(m, 0.0f);
    for (int32_t u = 0; u < g.num_nodes; ++u)
        for (int32_t e = g.row_offsets[u]; e < g.row_offsets[u + 1]; ++e) {
            const int32_t w = g.col_idx[e];
            const float dx = g.x[w] - g.x[u], dy = g.y[w] - g.y[u];
            const float len = std::sqrt(dx * dx + dy * dy);
            geo.from[e] = u;
            if (len > 0) {
                geo.ox[e] = dy / len * kLaneOffset;
                geo.oy[e] = -dx / len * kLaneOffset;
            }
        }
    return geo;
}

struct Frame {
    int32_t step = 0, active = 0, done = 0;
    double avg_speed = 0;
    std::string levels;              // one char per road: '0' low .. '3' severe
    std::vector<int32_t> xy;         // sampled vehicle positions (meters)
};

struct Run {
    std::string name;
    std::vector<Frame> frames;
    double avg_travel = 0;
    int32_t steps = 0, finished = 0;
};

Frame capture(const Graph& g, const Geo& geo, const Vehicles& v, const SimBuffers& b,
              int32_t step, int32_t stride) {
    Frame f;
    f.step = step;
    f.levels.resize(g.num_edges());
    for (int32_t e = 0; e < g.num_edges(); ++e) {
        const double occ = b.counts[e] / static_cast<double>(g.capacity[e]);
        const int lv = occ < 0.3 ? 0 : occ < 0.6 ? 1 : occ < 0.9 ? 2 : 3;
        f.levels[e] = static_cast<char>('0' + lv);
    }
    double speed_sum = 0;
    for (int32_t i = 0; i < v.n; ++i) {
        if (v.status[i] == ACTIVE) {
            f.active++;
            speed_sum += v.speed[i];
            if (i % stride == 0) {
                const int32_t e = v.cur_edge[i];
                const int32_t u = geo.from[e], w = g.col_idx[e];
                const float t = v.pos[i] / g.length[e];
                f.xy.push_back(static_cast<int32_t>(
                    std::lround(g.x[u] + (g.x[w] - g.x[u]) * t + geo.ox[e])));
                f.xy.push_back(static_cast<int32_t>(
                    std::lround(g.y[u] + (g.y[w] - g.y[u]) * t + geo.oy[e])));
            }
        } else if (v.status[i] == DONE) {
            f.done++;
        }
    }
    if (f.active) f.avg_speed = speed_sum / f.active;
    return f;
}

Run simulate(const char* name, const Graph& g, const Geo& geo, const Vehicles& initial,
             const SimParams& p, const RerouteParams& rp, bool reroute, int32_t frame_every,
             int32_t max_frames, int32_t stride, int32_t max_steps) {
    Run run;
    run.name = name;
    Vehicles v = initial;
    SimBuffers b;
    RerouteStats st;
    const float vmax = max_free_speed(g);
    int32_t done = 0, round = 0, s = 0;
    for (; s < max_steps && done < v.n; ++s) {
        if (reroute && s > 0 && s % rp.interval == 0)
            reroute_vehicles(g, v, b.counts, p, rp, round++, vmax, st);
        done += step_cpu(g, v, b, s, p);
        if (s % frame_every == 0 && static_cast<int32_t>(run.frames.size()) < max_frames)
            run.frames.push_back(capture(g, geo, v, b, s, stride));
    }
    run.steps = s;
    double sum = 0;
    for (int32_t i = 0; i < v.n; ++i)
        if (v.status[i] == DONE) {
            sum += (v.finish_step[i] - v.depart_step[i]) * p.dt;
            run.finished++;
        }
    if (run.finished) run.avg_travel = sum / run.finished;
    std::printf("%-18s steps %5d | finished %d/%d | avg trip %.1f s | frames %zu | switches %lld\n",
                name, s, run.finished, v.n, run.avg_travel, run.frames.size(),
                (long long)st.rerouted);
    return run;
}

void write_run(FILE* f, const Run& r) {
    std::fprintf(f, "{\"name\":\"%s\",\"avg\":%.1f,\"steps\":%d,\"finished\":%d,\"frames\":[",
                 r.name.c_str(), r.avg_travel, r.steps, r.finished);
    for (size_t k = 0; k < r.frames.size(); ++k) {
        const Frame& fr = r.frames[k];
        std::fprintf(f, "%s{\"t\":%d,\"a\":%d,\"d\":%d,\"v\":%.2f,\"lv\":\"%s\",\"xy\":[",
                     k ? "," : "", fr.step, fr.active, fr.done, fr.avg_speed, fr.levels.c_str());
        for (size_t j = 0; j < fr.xy.size(); ++j) std::fprintf(f, "%s%d", j ? "," : "", fr.xy[j]);
        std::fprintf(f, "]}");
    }
    std::fprintf(f, "]}");
}

}  // namespace

// Usage: make_snapshots [vehicles=8000] [pool=200] [window=300] [frame_every=15] [out=docs/data.json]
int main(int argc, char** argv) {
    const int32_t n = argc > 1 ? std::atoi(argv[1]) : 8000;
    const int32_t pool = argc > 2 ? std::atoi(argv[2]) : 200;
    const int32_t window = argc > 3 ? std::atoi(argv[3]) : 300;
    const int32_t frame_every = argc > 4 ? std::max(1, std::atoi(argv[4])) : 15;
    const char* out = argc > 5 ? argv[5] : "docs/data.json";
    const int32_t rows = 20, cols = 20, max_frames = 600, max_steps = 20000;
    const int32_t stride = std::max(1, n / 700);   // draw about 700 vehicles at most

    Graph g = make_grid(rows, cols, 42);
    const Geo geo = make_geo(g);
    SimParams p;
    RerouteParams rp;                                // same defaults as the main experiment
    const Vehicles initial = make_vehicles_pooled(g, cols, n, window, 7, pool);
    std::printf("%dx%d grid, %d vehicles, pool %d\n", rows, cols, n, pool);

    Run a = simulate("Static routing", g, geo, initial, p, rp, false, frame_every, max_frames,
                     stride, max_steps);
    Run b = simulate("Congestion-aware", g, geo, initial, p, rp, true, frame_every, max_frames,
                     stride, max_steps);

    FILE* f = std::fopen(out, "w");
    if (!f) {
        std::fprintf(stderr, "cannot open %s (does the folder exist? try: mkdir -p docs)\n", out);
        return 1;
    }
    std::fprintf(f, "{\"size\":%d,\"edges\":[", (cols - 1) * 100);
    for (int32_t e = 0; e < g.num_edges(); ++e) {
        const int32_t u = geo.from[e], w = g.col_idx[e];
        std::fprintf(f, "%s[%ld,%ld,%ld,%ld]", e ? "," : "",
                     std::lround(g.x[u] + geo.ox[e]), std::lround(g.y[u] + geo.oy[e]),
                     std::lround(g.x[w] + geo.ox[e]), std::lround(g.y[w] + geo.oy[e]));
    }
    std::fprintf(f, "],\"runs\":[");
    write_run(f, a);
    std::fprintf(f, ",");
    write_run(f, b);
    std::fprintf(f, "]}\n");
    std::fclose(f);
    std::printf("Wrote %s\n", out);
    return 0;
}