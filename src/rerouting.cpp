#include "rerouting.hpp"

#include <algorithm>
#include <unordered_map>

#include "routing.hpp"

std::vector<float> current_travel_costs(const Graph& g, const std::vector<int32_t>& counts, const SimParams& p) {
    std::vector<float> c(g.num_edges());
    for (int32_t e = 0; e < g.num_edges(); ++e) {
        float occupancy = static_cast<float>(counts[e]) / g.capacity[e];
        float factor = std::max(p.min_speed_frac, 1.0f - occupancy);
        c[e] = g.free_flow_time[e] / factor;   // length / (free_speed * factor)
    }
    return c;
}

void reroute_vehicles(const Graph& g, Vehicles& v, const std::vector<int32_t>& counts, const SimParams& p, const RerouteParams& rp, int32_t round, float max_speed, RerouteStats& stats) {
    if (counts.size() != static_cast<size_t>(g.num_edges())) return;  // no step run yet
    const int32_t stagger = std::max(1, rp.stagger);
    const int32_t phase = round % stagger;
    const std::vector<float> cost = current_travel_costs(g, counts, p);
    std::unordered_map<int64_t, Route> memo;   // (from node, destination) -> best route

    for (int32_t i = 0; i < v.n; ++i) {
        if (v.status[i] != ACTIVE || i % stagger != phase) continue;
        const int32_t start = v.route_start[i];
        const int32_t last = v.route_len[i] - 1;
        if (v.route_idx[i] >= last) continue;        // on the final road: nothing to change
        stats.considered++;

        // Remaining cost of the old plan (roads after the current one).
        float old_cost = 0.0f;
        for (int32_t k = v.route_idx[i] + 1; k <= last; ++k)
            old_cost += cost[v.route_edges[start + k]];

        const int32_t cur = v.cur_edge[i];
        const int32_t from = g.col_idx[cur];                        // end of current road
        const int32_t dest = g.col_idx[v.route_edges[start + last]];
        const int64_t key = static_cast<int64_t>(from) * g.num_nodes + dest;

        auto it = memo.find(key);
        if (it == memo.end()) {
            it = memo.emplace(key, astar(g, cost, from, dest, max_speed)).first;
            stats.searches++;
        }
        const Route& r = it->second;
        if (!r.found || !(r.cost < (1.0f - rp.threshold) * old_cost)) continue;

        // New plan = finish the current road, then follow the better route.
        const int32_t new_start = static_cast<int32_t>(v.route_edges.size());
        v.route_edges.push_back(cur);
        v.route_edges.insert(v.route_edges.end(), r.edges.begin(), r.edges.end());
        v.route_start[i] = new_start;
        v.route_len[i] = 1 + static_cast<int32_t>(r.edges.size());
        v.route_idx[i] = 0;
        stats.rerouted++;
        stats.predicted_gain_s += old_cost - r.cost;
    }
}