#include <gtest/gtest.h>

#include <numeric>
#include <set>
#include <algorithm>

#include "graph.hpp"
#include "simulation.hpp"

namespace {

// Runs until everyone is done; returns average travel steps.
double run_to_completion(const Graph& g, Vehicles& v, int32_t max_steps) {
    SimParams p;
    SimBuffers b;
    int32_t done = 0;
    for (int32_t s = 0; s < max_steps && done < v.n; ++s) done += step_cpu(g, v, b, s, p);
    EXPECT_EQ(done, v.n);
    double sum = 0;
    for (int32_t i = 0; i < v.n; ++i) sum += v.finish_step[i] - v.depart_step[i];
    return v.n ? sum / v.n : 0.0;
}

}  // namespace

TEST(SpeedModel, FreeCongestedAndOverloadedRoad) {
    Graph g = build_csr(2, {{0, 1, 100, 4, 10}}, {0, 100}, {0, 0});
    SimParams p;
    std::vector<float> speed(1);

    compute_edge_speeds(g, {0}, p, speed);
    EXPECT_FLOAT_EQ(speed[0], 10.0f);   // empty road: free speed
    compute_edge_speeds(g, {2}, p, speed);
    EXPECT_FLOAT_EQ(speed[0], 5.0f);    // half full: half speed
    compute_edge_speeds(g, {4}, p, speed);
    EXPECT_FLOAT_EQ(speed[0], 0.5f);    // full: floor (5% of 10)
    compute_edge_speeds(g, {40}, p, speed);
    EXPECT_FLOAT_EQ(speed[0], 0.5f);    // over capacity: still the floor, never negative
}

TEST(Simulation, SingleVehicleMatchesHandCalculation) {
    // Two roads of 100 m, capacity 4, free speed 10 m/s: 0 -> 1 -> 2.
    Graph g = build_csr(3, {{0, 1, 100, 4, 10}, {1, 2, 100, 4, 10}}, {0, 100, 200}, {0, 0, 0});
    Vehicles v;
    v.n = 1;
    v.depart_step = {0};
    v.route_start = {0};
    v.route_len = {2};
    v.route_edges = {0, 1};
    reset_state(v);

    run_to_completion(g, v, 100);
    // The vehicle counts itself: occupancy 1/4, so speed = 7.5 m/s (exact in binary).
    // Step 0 activates it. 14 moves of 7.5 m cross road 0 (105 >= 100), 14 more cross
    // road 1, which finishes during step 28, so finish_step = 29.
    EXPECT_EQ(v.status[0], DONE);
    EXPECT_EQ(v.finish_step[0], 29);
}

TEST(Simulation, CountsMatchActiveVehiclesEveryStep) {
    Graph g = make_grid(20, 20, 3);
    Vehicles v = make_vehicles(g, 20, 300, 50, 11);
    SimParams p;
    SimBuffers b;
    int32_t done = 0;
    for (int32_t s = 0; s < 20000 && done < v.n; ++s) {
        int32_t active = 0;
        for (int32_t st : v.status) active += (st == ACTIVE);
        done += step_cpu(g, v, b, s, p);
        int32_t total = std::accumulate(b.counts.begin(), b.counts.end(), 0);
        ASSERT_EQ(total, active) << "at step " << s;
    }
    EXPECT_EQ(done, v.n);
}

TEST(Simulation, DeterministicWithSameSeed) {
    Graph g = make_grid(20, 20, 3);
    Vehicles a = make_vehicles(g, 20, 400, 50, 5);
    Vehicles b = make_vehicles(g, 20, 400, 50, 5);
    EXPECT_EQ(a.route_edges, b.route_edges);

    SimParams p;
    SimBuffers ba, bb;
    for (int32_t s = 0; s < 300; ++s) {
        step_cpu(g, a, ba, s, p);
        step_cpu(g, b, bb, s, p);
    }
    EXPECT_EQ(a.status, b.status);
    EXPECT_EQ(a.cur_edge, b.cur_edge);
    EXPECT_EQ(a.finish_step, b.finish_step);
    EXPECT_EQ(a.pos, b.pos);
}

TEST(Simulation, MoreTrafficMeansLongerTrips) {
    Graph g = make_grid(20, 20, 3);
    Vehicles few = make_vehicles(g, 20, 50, 50, 9);
    Vehicles many = make_vehicles(g, 20, 3000, 50, 9);
    double t_few = run_to_completion(g, few, 50000);
    double t_many = run_to_completion(g, many, 50000);
    EXPECT_GT(t_many, 1.2 * t_few);
}

TEST(Simulation, RejectsBadInput) {
    Graph g = make_grid(10, 10, 1);
    EXPECT_THROW(make_vehicles(g, 7, 10, 10, 1), std::invalid_argument);  // 100 % 7 != 0
    EXPECT_THROW(make_vehicles(g, 2, 10, 10, 1), std::invalid_argument);
}

TEST(Simulation, PooledVehiclesShareRoutes) {
    Graph g = make_grid(20, 20, 3);
    Vehicles v = make_vehicles_pooled(g, 20, 500, 50, 5, 10);
    std::set<int32_t> distinct(v.route_start.begin(), v.route_start.end());
    EXPECT_LE(distinct.size(), 10u);
    EXPECT_GE(distinct.size(), 1u);
    run_to_completion(g, v, 50000);
    EXPECT_EQ(std::count(v.status.begin(), v.status.end(), DONE), 500);

    Vehicles w = make_vehicles_pooled(g, 20, 500, 50, 5, 10);
    EXPECT_EQ(v.route_edges, w.route_edges);                    // deterministic
    EXPECT_NO_THROW(make_vehicles_pooled(g, 20, 3, 5, 1, 100)); // pool larger than n is fine
    EXPECT_THROW(make_vehicles_pooled(g, 20, 3, 5, 1, 0), std::invalid_argument);
}