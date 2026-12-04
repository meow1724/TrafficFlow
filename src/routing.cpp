#include "routing.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

std::vector<float> free_flow_costs(const Graph& g) { return g.free_flow_time; }

std::vector<float> congestion_costs(const Graph& g, const std::vector<float>& vehicles, float alpha, float beta) {
    if (vehicles.size() != g.col_idx.size()) throw std::invalid_argument("vehicles_on_edge must have one entry per edge");
    std::vector<float> c(vehicles.size());
    for (size_t e = 0; e < c.size(); ++e) {
        float ratio = vehicles[e] / g.capacity[e];
        c[e] = g.free_flow_time[e] * (1.0f + alpha * std::pow(ratio, beta));
    }
    return c;
}

float max_free_speed(const Graph& g) {
    float m = 0.0f;
    for (float s : g.free_speed) m = std::max(m, s);
    return m;
}

float route_cost(const Route& r, const std::vector<float>& cost) {
    float total = 0.0f;
    for (int32_t e : r.edges) total += cost[e];
    return total;
}

namespace {

struct Item {
    float f;      // priority = g + h
    float g;      // cost from source when pushed
    int32_t u;
    bool operator>(const Item& o) const { return f > o.f; }
};

// inv_vmax == 0 -> heuristic is always 0 -> plain Dijkstra.
Route search(const Graph& g, const std::vector<float>& cost, int32_t s, int32_t t, float inv_vmax) {
    if (s < 0 || s >= g.num_nodes || t < 0 || t >= g.num_nodes) throw std::invalid_argument("source or destination out of range");
    if (cost.size() != g.col_idx.size()) throw std::invalid_argument("cost vector must have one entry per edge");

    const float INF = std::numeric_limits<float>::infinity();
    const size_t n = g.num_nodes;
    std::vector<float> dist(n, INF);
    std::vector<int32_t> parent(n, -1), parent_edge(n, -1);

    auto h = [&](int32_t u) {
        if (inv_vmax == 0.0f) return 0.0f;
        float dx = g.x[u] - g.x[t], dy = g.y[u] - g.y[t];
        return std::sqrt(dx * dx + dy * dy) * inv_vmax;  // straight-line time at top speed
    };

    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    dist[s] = 0.0f;
    pq.push({h(s), 0.0f, s});

    Route r;
    while (!pq.empty()) {
        Item it = pq.top();
        pq.pop();
        if (it.g > dist[it.u]) continue;  // stale entry (lazy deletion)
        r.expanded++;
        if (it.u == t) break;             // first pop of t is optimal

        for (int32_t e = g.row_offsets[it.u]; e < g.row_offsets[it.u + 1]; ++e) {
            int32_t v = g.col_idx[e];
            float nd = it.g + cost[e];
            if (nd < dist[v]) {
                dist[v] = nd;
                parent[v] = it.u;
                parent_edge[v] = e;
                pq.push({nd + h(v), nd, v});
            }
        }
    }

    if (dist[t] == INF) return r;  // unreachable: found = false

    r.found = true;
    r.cost = dist[t];
    for (int32_t v = t; v != -1; v = parent[v]) {
        r.nodes.push_back(v);
        if (parent_edge[v] != -1) r.edges.push_back(parent_edge[v]);
    }
    std::reverse(r.nodes.begin(), r.nodes.end());
    std::reverse(r.edges.begin(), r.edges.end());
    return r;
}

}  // namespace

Route dijkstra(const Graph& g, const std::vector<float>& cost, int32_t s, int32_t t) {
    return search(g, cost, s, t, 0.0f);
}

Route astar(const Graph& g, const std::vector<float>& cost, int32_t s, int32_t t,
            float max_speed) {
    if (!(max_speed > 0)) throw std::invalid_argument("max_speed must be positive");
    return search(g, cost, s, t, 1.0f / max_speed);
}