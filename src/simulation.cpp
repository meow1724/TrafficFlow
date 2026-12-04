#include "simulation.hpp"

#include <algorithm>
#include <random>
#include <stdexcept>

#include "routing.hpp"

void reset_state(Vehicles& v) {
    const size_t n = v.n;
    v.status.assign(n, WAITING);
    v.cur_edge.assign(n, -1);
    v.route_idx.assign(n, 0);
    v.finish_step.assign(n, -1);
    v.pos.assign(n, 0.0f);
    v.speed.assign(n, 0.0f);
}

Vehicles make_vehicles(const Graph& g, int32_t cols, int32_t n, int32_t window, uint32_t seed) {
    if (cols < 3 || g.num_nodes % cols != 0)
        throw std::invalid_argument("cols must be >= 3 and divide num_nodes");
    if (n < 0) throw std::invalid_argument("negative vehicle count");

    const int32_t rows = g.num_nodes / cols;
    const int32_t third = cols / 3;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> row_d(0, rows - 1);
    std::uniform_int_distribution<int32_t> src_col(0, third - 1);
    std::uniform_int_distribution<int32_t> dst_col(cols - third, cols - 1);
    std::uniform_int_distribution<int32_t> dep_d(0, std::max(0, window - 1));

    const auto cost = free_flow_costs(g);
    const float vmax = max_free_speed(g);

    Vehicles v;
    v.n = n;
    v.depart_step.resize(n);
    v.route_start.resize(n);
    v.route_len.resize(n);

    for (int32_t i = 0; i < n; ++i) {
        // Separate statements on purpose: the evaluation order of
        // "a(rng) * cols + b(rng)" is unspecified in C++, which would make
        // results differ between compilers.
        int32_t sr = row_d(rng);
        int32_t sc = src_col(rng);
        int32_t dr = row_d(rng);
        int32_t dc = dst_col(rng);
        int32_t dep = dep_d(rng);
        int32_t src = sr * cols + sc, dst = dr * cols + dc;

        Route r = astar(g, cost, src, dst, vmax);
        if (!r.found) throw std::runtime_error("no route found for a vehicle");

        v.depart_step[i] = dep;
        v.route_start[i] = static_cast<int32_t>(v.route_edges.size());
        v.route_len[i] = static_cast<int32_t>(r.edges.size());
        v.route_edges.insert(v.route_edges.end(), r.edges.begin(), r.edges.end());
    }
    reset_state(v);
    return v;
}

Vehicles make_vehicles_pooled(const Graph& g, int32_t cols, int32_t n, int32_t window, uint32_t seed, int32_t pool_size) {
    if (cols < 3 || g.num_nodes % cols != 0)
        throw std::invalid_argument("cols must be >= 3 and divide num_nodes");
    if (n < 0) throw std::invalid_argument("negative vehicle count");
    if (pool_size < 1) throw std::invalid_argument("pool_size must be >= 1");

    const int32_t rows = g.num_nodes / cols;
    const int32_t third = cols / 3;
    const int32_t pool = std::min(pool_size, n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> row_d(0, rows - 1);
    std::uniform_int_distribution<int32_t> src_col(0, third - 1);
    std::uniform_int_distribution<int32_t> dst_col(cols - third, cols - 1);
    std::uniform_int_distribution<int32_t> dep_d(0, std::max(0, window - 1));
    std::uniform_int_distribution<int32_t> pool_d(0, std::max(0, pool - 1));

    const auto cost = free_flow_costs(g);
    const float vmax = max_free_speed(g);

    Vehicles v;
    v.n = n;
    v.depart_step.resize(n);
    v.route_start.resize(n);
    v.route_len.resize(n);

    // 1) Build the shared routes.
    std::vector<int32_t> pool_start(pool), pool_len(pool);
    for (int32_t k = 0; k < pool; ++k) {
        int32_t sr = row_d(rng);   // separate statements: fixed evaluation order
        int32_t sc = src_col(rng);
        int32_t dr = row_d(rng);
        int32_t dc = dst_col(rng);
        Route r = astar(g, cost, sr * cols + sc, dr * cols + dc, vmax);
        if (!r.found) throw std::runtime_error("no route found for a pool entry");
        pool_start[k] = static_cast<int32_t>(v.route_edges.size());
        pool_len[k] = static_cast<int32_t>(r.edges.size());
        v.route_edges.insert(v.route_edges.end(), r.edges.begin(), r.edges.end());
    }

    // 2) Every vehicle picks a departure time and one pooled route.
    for (int32_t i = 0; i < n; ++i) {
        int32_t dep = dep_d(rng);
        int32_t k = pool_d(rng);
        v.depart_step[i] = dep;
        v.route_start[i] = pool_start[k];
        v.route_len[i] = pool_len[k];
    }
    reset_state(v);
    return v;
}

// ---- Phase 1: how many active vehicles are on each road? ----
void count_vehicles(const Vehicles& v, std::vector<int32_t>& counts) {
    std::fill(counts.begin(), counts.end(), 0);
    for (int32_t i = 0; i < v.n; ++i)
        if (v.status[i] == ACTIVE) counts[v.cur_edge[i]]++;
}

// ---- Phase 2: speed of each road from its occupancy ----
void compute_edge_speeds(const Graph& g, const std::vector<int32_t>& counts, const SimParams& p, std::vector<float>& edge_speed) {
    for (int32_t e = 0; e < g.num_edges(); ++e) {
        float occupancy = static_cast<float>(counts[e]) / g.capacity[e];
        float factor = std::max(p.min_speed_frac, 1.0f - occupancy);
        edge_speed[e] = g.free_speed[e] * factor;
    }
}

// ---- Phase 3: move every vehicle using the snapshot speeds ----
int32_t update_vehicles(const Graph& g, Vehicles& v, const std::vector<float>& edge_speed, int32_t step, const SimParams& p) {
    int32_t finished = 0;
    for (int32_t i = 0; i < v.n; ++i) {
        if (v.status[i] == WAITING) {
            // Enter the network this step. It starts moving next step.
            if (step >= v.depart_step[i]) {
                v.status[i] = ACTIVE;
                v.route_idx[i] = 0;
                v.cur_edge[i] = v.route_edges[v.route_start[i]];
                v.pos[i] = 0.0f;
                v.speed[i] = 0.0f;
            }
        } else if (v.status[i] == ACTIVE) {
            const int32_t e = v.cur_edge[i];
            const float s = edge_speed[e];
            v.speed[i] = s;
            v.pos[i] += s * p.dt;
            if (v.pos[i] >= g.length[e]) {          // reached the next intersection
                v.pos[i] = 0.0f;                    // simplification: no leftover carry-over
                const int32_t next = ++v.route_idx[i];
                if (next >= v.route_len[i]) {       // arrived at destination
                    v.status[i] = DONE;
                    v.finish_step[i] = step + 1;
                    v.cur_edge[i] = -1;
                    v.speed[i] = 0.0f;
                    ++finished;
                } else {
                    v.cur_edge[i] = v.route_edges[v.route_start[i] + next];
                }
            }
        }
    }
    return finished;
}

int32_t step_cpu(const Graph& g, Vehicles& v, SimBuffers& b, int32_t step, const SimParams& p) {
    if (b.counts.size() != static_cast<size_t>(g.num_edges())) {
        b.counts.assign(g.num_edges(), 0);
        b.edge_speed.assign(g.num_edges(), 0.0f);
    }
    count_vehicles(v, b.counts);
    compute_edge_speeds(g, b.counts, p, b.edge_speed);
    return update_vehicles(g, v, b.edge_speed, step, p);
}

static int level_of(double occupancy) {
    if (occupancy < 0.3) return 0;  // low
    if (occupancy < 0.6) return 1;  // moderate
    if (occupancy < 0.9) return 2;  // high
    return 3;                       // severe
}

Metrics compute_metrics(const Graph& g, const Vehicles& v, const SimBuffers& b) {
    Metrics m;
    double speed_sum = 0, travel_sum = 0;
    for (int32_t i = 0; i < v.n; ++i) {
        if (v.status[i] == WAITING) {
            m.waiting++;
        } else if (v.status[i] == ACTIVE) {
            m.active++;
            speed_sum += v.speed[i];
        } else {
            m.done++;
            travel_sum += v.finish_step[i] - v.depart_step[i];
        }
    }
    if (m.active) m.avg_speed = speed_sum / m.active;
    if (m.done) m.avg_travel_steps = travel_sum / m.done;

    if (b.counts.size() == static_cast<size_t>(g.num_edges())) {
        for (int32_t e = 0; e < g.num_edges(); ++e) {
            if (b.counts[e] == 0) continue;
            double occ = b.counts[e] / static_cast<double>(g.capacity[e]);
            m.occupied_edges++;
            m.level[level_of(occ)]++;
            m.max_occupancy = std::max(m.max_occupancy, occ);
        }
    }
    return m;
}

uint64_t finish_hash(const Vehicles& v) {
    uint64_t h = 1469598103934665603ULL;
    for (int32_t x : v.finish_step) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(x));
        h *= 1099511628211ULL;
    }
    return h;
}