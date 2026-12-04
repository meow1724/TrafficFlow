#pragma once
#include <cstdint>
#include <vector>

#include "graph.hpp"
#include "simulation.hpp"

struct RerouteParams {
    int32_t interval = 30;     // run a rerouting round every `interval` steps
    int32_t stagger = 4;       // each round only considers 1/stagger of the vehicles
    float threshold = 0.10f;   // switch only if the new route is >10% faster
};

struct RerouteStats {
    int64_t considered = 0;    // vehicles checked
    int64_t searches = 0;      // A* searches actually run (after memoization)
    int64_t rerouted = 0;      // vehicles that switched route
    double predicted_gain_s = 0;  // sum of (old remaining - new) estimated seconds
};

// Travel time of each road at its current load, using the simulation's own speed model.
std::vector<float> current_travel_costs(const Graph& g, const std::vector<int32_t>& counts, const SimParams& p);

// One rerouting round. `counts` = vehicles per road from the latest simulated step.
void reroute_vehicles(const Graph& g, Vehicles& v, const std::vector<int32_t>& counts, const SimParams& p, const RerouteParams& rp, int32_t round, float max_speed, RerouteStats& stats);