#pragma once
#include <cstdint>
#include <string>
#include <vector>

// One road segment, used only as input when building the graph.
struct Edge {
    int32_t from, to;
    float length;      // in meters
    float capacity;    // max vehicles on the road
    float free_speed;  // meters/second with no traffic
};

// CSR graph, stored as Structure-of-Arrays (SoA).
// Edges of node u live at indices [row_offsets[u], row_offsets[u+1]).
// SoA matters later: GPU threads reading the same array get coalesced access.
struct Graph {
    int32_t num_nodes = 0;
    std::vector<int32_t> row_offsets;     // size = num_nodes + 1
    std::vector<int32_t> col_idx;         // destination node of each edge
    std::vector<float> length;            // per edge
    std::vector<float> capacity;          // per edge
    std::vector<float> free_speed;        // per edge
    std::vector<float> free_flow_time;    // per edge = length / free_speed
    std::vector<float> x, y;              // per node coordinates (meters)

    int32_t num_edges() const { return static_cast<int32_t>(col_idx.size()); }
};

// Builds a CSR graph. Throws std::invalid_argument on bad input
// (vertex out of range, non-positive length/capacity/speed, NaN).
Graph build_csr(int32_t num_nodes, const std::vector<Edge>& edges, std::vector<float> x, std::vector<float> y);

// Checks CSR invariants. Returns true if valid; otherwise fills *err.
bool validate(const Graph& g, std::string* err = nullptr);

// Synthetic city: rows x cols grid, two-way roads, every 5th row/column
// is a fast "arterial" road. Gives routing real alternative paths.
Graph make_grid(int32_t rows, int32_t cols, uint32_t seed);