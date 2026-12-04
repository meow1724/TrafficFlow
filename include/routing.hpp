#pragma once
#include <cstdint>
#include <vector>
#include "graph.hpp"

struct Route {
    bool found = false;
    float cost = 0.0f;               // total travel time (seconds)
    std::vector<int32_t> nodes;      // source ... destination
    std::vector<int32_t> edges;      // CSR edge indices along the path
    int64_t expanded = 0;            // nodes popped and processed (search effort)
};

// Edge cost = free-flow travel time (length / free_speed).
std::vector<float> free_flow_costs(const Graph& g);

// BPR congestion model: t = t0 * (1 + alpha * (vehicles / capacity)^beta)
// Always >= free-flow time, so A*'s heuristic stays admissible.
std::vector<float> congestion_costs(const Graph& g, const std::vector<float>& vehicles_on_edge, float alpha = 0.15f, float beta = 4.0f);

// Fastest free speed in the graph (used by the A* heuristic).
float max_free_speed(const Graph& g);

// Both throw std::invalid_argument on bad vertices or wrong cost size.
Route dijkstra(const Graph& g, const std::vector<float>& cost, int32_t src, int32_t dst);
Route astar(const Graph& g, const std::vector<float>& cost, int32_t src, int32_t dst, float max_speed);

// Re-evaluate an existing route under a different cost vector.
float route_cost(const Route& r, const std::vector<float>& cost);