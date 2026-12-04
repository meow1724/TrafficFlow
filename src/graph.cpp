#include "graph.hpp"
#include <random>
#include <stdexcept>

Graph build_csr(int32_t n, const std::vector<Edge>& edges, std::vector<float> x, std::vector<float> y){
    if (n < 0) throw std::invalid_argument("negative node count");
    if (static_cast<int32_t>(x.size()) != n || static_cast<int32_t>(y.size()) != n) throw std::invalid_argument("coordinate arrays must have size n");

    Graph g;
    g.num_nodes = n;
    g.x = std::move(x);
    g.y = std::move(y);
    g.row_offsets.assign(n + 1, 0);

    // Pass 1: validate edges and count out-degree of each node.
    for (const Edge& e : edges) {
        if (e.from < 0 || e.from >= n || e.to < 0 || e.to >= n) throw std::invalid_argument("edge endpoint out of range");
        // !(v > 0) also rejects NaN
        if (!(e.length > 0) || !(e.capacity > 0) || !(e.free_speed > 0)) throw std::invalid_argument("edge has non-positive length/capacity/speed");
        g.row_offsets[e.from + 1]++;
    }

    // Prefix sum turns degrees into start offsets.
    for (int32_t i = 0; i < n; ++i) g.row_offsets[i + 1] += g.row_offsets[i];

    const size_t m = edges.size();
    g.col_idx.resize(m);
    g.length.resize(m);
    g.capacity.resize(m);
    g.free_speed.resize(m);
    g.free_flow_time.resize(m);

    // Pass 2: place each edge at its slot (counting sort).
    std::vector<int32_t> cursor(g.row_offsets.begin(), g.row_offsets.end() - 1);
    for (const Edge& e : edges) {
        int32_t pos = cursor[e.from]++;
        g.col_idx[pos] = e.to;
        g.length[pos] = e.length;
        g.capacity[pos] = e.capacity;
        g.free_speed[pos] = e.free_speed;
        g.free_flow_time[pos] = e.length / e.free_speed;
    }
    return g;
}

bool validate(const Graph& g, std::string* err) {
    auto fail = [&](const char* msg) {
        if (err) *err = msg;
        return false;
    };
    const size_t m = g.col_idx.size();
    if (g.num_nodes < 0) return fail("negative node count");
    if (g.row_offsets.size() != static_cast<size_t>(g.num_nodes) + 1)
        return fail("row_offsets size must be num_nodes + 1");
    if (g.row_offsets.front() != 0) return fail("row_offsets[0] must be 0");
    if (static_cast<size_t>(g.row_offsets.back()) != m)
        return fail("row_offsets.back() must equal edge count");
    for (int32_t i = 0; i < g.num_nodes; ++i)
        if (g.row_offsets[i] > g.row_offsets[i + 1]) return fail("row_offsets not monotonic");
    if (g.length.size() != m || g.capacity.size() != m ||
        g.free_speed.size() != m || g.free_flow_time.size() != m)
        return fail("edge attribute arrays have inconsistent sizes");
    for (int32_t v : g.col_idx)
        if (v < 0 || v >= g.num_nodes) return fail("col_idx contains invalid vertex");
    return true;
}

Graph make_grid(int32_t rows, int32_t cols, uint32_t seed) {
    const float spacing = 100.0f;          // meters between intersections
    const float local_speed = 10.0f;       // m/s (~36 km/h)
    const float arterial_speed = 20.0f;    // m/s (~72 km/h)
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> cap_dist(20.0f, 60.0f);

    auto id = [cols](int32_t r, int32_t c) { return r * cols + c; };

    std::vector<float> x(rows * cols), y(rows * cols);
    for (int32_t r = 0; r < rows; ++r)
        for (int32_t c = 0; c < cols; ++c) {
            x[id(r, c)] = c * spacing;
            y[id(r, c)] = r * spacing;
        }

    std::vector<Edge> edges;
    auto add_road = [&](int32_t a, int32_t b, bool arterial) {
        float cap = arterial ? 100.0f : cap_dist(rng);
        float spd = arterial ? arterial_speed : local_speed;
        edges.push_back({a, b, spacing, cap, spd});
        cap = arterial ? 100.0f : cap_dist(rng);
        edges.push_back({b, a, spacing, cap, spd});
    };

    for (int32_t r = 0; r < rows; ++r)
        for (int32_t c = 0; c < cols; ++c) {
            if (c + 1 < cols) add_road(id(r, c), id(r, c + 1), r % 5 == 0);  // horizontal
            if (r + 1 < rows) add_road(id(r, c), id(r + 1, c), c % 5 == 0);  // vertical
        }
    return build_csr(rows * cols, edges, std::move(x), std::move(y));
}