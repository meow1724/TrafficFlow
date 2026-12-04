#pragma once
#include <cstdint>
#include <vector>
#include "graph.hpp"

enum VehicleStatus : int32_t { WAITING = 0, ACTIVE = 1, DONE = 2 };

struct SimParams {
    float dt = 1.0f;               // seconds per simulation step
    float min_speed_frac = 0.05f;  // speed floor as a fraction of free speed
};

// Structure of Arrays: vehicle i's data is spread across parallel arrays.
// On the GPU, thread i reads pos[i], speed[i]... so neighbouring threads touch
// neighbouring memory (coalesced access). With an array of structs they would not.
struct Vehicles {
    int32_t n = 0;
    // ---- static (set once) ----
    std::vector<int32_t> depart_step;  // step at which the vehicle enters the network
    std::vector<int32_t> route_start;  // offset of this vehicle's route in route_edges
    std::vector<int32_t> route_len;    // number of roads in its route
    std::vector<int32_t> route_edges;  // all routes concatenated (CSR edge indices)
    // ---- dynamic (changes every step) ----
    std::vector<int32_t> status;       // VehicleStatus
    std::vector<int32_t> cur_edge;     // road the vehicle is on (-1 if not on the network)
    std::vector<int32_t> route_idx;    // position within its route
    std::vector<int32_t> finish_step;  // -1 until done
    std::vector<float> pos;            // meters travelled along the current road
    std::vector<float> speed;          // current speed (m/s)
};

struct SimBuffers {
    std::vector<int32_t> counts;       // active vehicles per road (this step's snapshot)
    std::vector<float> edge_speed;     // speed every vehicle on that road gets this step
};

struct Metrics {
    int32_t waiting = 0, active = 0, done = 0;
    int32_t occupied_edges = 0;
    int32_t level[4] = {0, 0, 0, 0};   // occupied roads by congestion level (low..severe)
    double avg_speed = 0;              // mean speed of active vehicles (m/s)
    double avg_travel_steps = 0;       // mean (finish - depart) over finished vehicles
    double max_occupancy = 0;          // max count / capacity over all roads
};

// Resets every dynamic array to the "not started" state.
void reset_state(Vehicles& v);

// Demand: sources in the left third of the grid, destinations in the right third,
// so traffic must cross the middle. Routes use A* on free-flow costs.
Vehicles make_vehicles(const Graph& g, int32_t cols, int32_t n, int32_t depart_window, uint32_t seed);

// Same demand model, but builds only `pool_size` distinct routes and lets vehicles share
// them. Much faster for large vehicle counts. Demand is concentrated on pool_size
// origin-destination pairs, so document that as a simplification.
Vehicles make_vehicles_pooled(const Graph& g, int32_t cols, int32_t n, int32_t depart_window, uint32_t seed, int32_t pool_size);

// The three phases of one step (CPU reference implementation).
void count_vehicles(const Vehicles& v, std::vector<int32_t>& counts);
void compute_edge_speeds(const Graph& g, const std::vector<int32_t>& counts, const SimParams& p, std::vector<float>& edge_speed);
int32_t update_vehicles(const Graph& g, Vehicles& v, const std::vector<float>& edge_speed, int32_t step, const SimParams& p);  // returns #vehicles finished

// Runs all three phases. Returns the number of vehicles that finished this step.
int32_t step_cpu(const Graph& g, Vehicles& v, SimBuffers& b, int32_t step, const SimParams& p);

Metrics compute_metrics(const Graph& g, const Vehicles& v, const SimBuffers& b);

// FNV-1a hash of finish_step: a cheap fingerprint to compare CPU and GPU runs.
uint64_t finish_hash(const Vehicles& v);