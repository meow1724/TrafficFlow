#include <gtest/gtest.h>

#include "graph.hpp"
#include "rerouting.hpp"
#include "routing.hpp"
#include "simulation.hpp"

namespace {
// 0->1, 1->3 (direct), 1->2, 2->3 (detour). Edge ids follow CSR order: 0,1,2,3.
Graph diamond() {
    return build_csr(4,
                     {{0, 1, 100, 4, 10}, {1, 3, 100, 4, 10}, {1, 2, 100, 4, 10},
                      {2, 3, 100, 4, 10}},
                     {0, 0, 0, 0}, {0, 0, 0, 0});
}

Vehicles one_vehicle_on_edge0() {
    Vehicles v;
    v.n = 1;
    v.depart_step = {0};
    v.route_start = {0};
    v.route_len = {2};
    v.route_edges = {0, 1};          // 0->1 then 1->3
    reset_state(v);
    v.status[0] = ACTIVE;
    v.cur_edge[0] = 0;
    return v;
}
}  // namespace

TEST(Rerouting, TravelCostsFollowSpeedModel) {
    Graph g = diamond();
    SimParams p;
    auto c = current_travel_costs(g, {0, 2, 4, 400}, p);
    EXPECT_FLOAT_EQ(c[0], 10.0f);    // empty: free-flow (100 m / 10 m/s)
    EXPECT_FLOAT_EQ(c[1], 20.0f);    // half full: half speed
    EXPECT_FLOAT_EQ(c[2], 200.0f);   // full: speed floor (5%)
    EXPECT_FLOAT_EQ(c[3], 200.0f);   // far over capacity: still the floor
}

TEST(Rerouting, SwitchesToDetourWhenDirectRoadIsJammed) {
    Graph g = diamond();
    SimParams p;
    RerouteParams rp;
    rp.stagger = 1;
    Vehicles v = one_vehicle_on_edge0();
    RerouteStats st;
    reroute_vehicles(g, v, {0, 40, 0, 0}, p, rp, 0, 10.0f, st);   // road 1->3 is jammed

    EXPECT_EQ(st.rerouted, 1);
    ASSERT_EQ(v.route_len[0], 3);
    EXPECT_EQ(v.route_idx[0], 0);
    EXPECT_EQ(v.route_edges[v.route_start[0] + 0], 0);   // still finishes the current road
    EXPECT_EQ(v.route_edges[v.route_start[0] + 1], 2);   // 1->2
    EXPECT_EQ(v.route_edges[v.route_start[0] + 2], 3);   // 2->3
}

TEST(Rerouting, KeepsRouteWhenNothingIsBetter) {
    Graph g = diamond();
    SimParams p;
    RerouteParams rp;
    rp.stagger = 1;
    Vehicles v = one_vehicle_on_edge0();
    RerouteStats st;
    reroute_vehicles(g, v, {0, 0, 0, 0}, p, rp, 0, 10.0f, st);   // empty roads
    EXPECT_EQ(st.rerouted, 0);
    EXPECT_EQ(v.route_len[0], 2);
    EXPECT_EQ(v.route_start[0], 0);
}

TEST(Rerouting, SimulationCompletesAndIsDeterministic) {
    Graph g = make_grid(20, 20, 3);
    SimParams p;
    RerouteParams rp;
    rp.interval = 20;
    rp.stagger = 2;
    const float vmax = max_free_speed(g);
    auto run = [&]() {
        Vehicles v = make_vehicles_pooled(g, 20, 2000, 40, 5, 30);
        SimBuffers b;
        RerouteStats st;
        int32_t done = 0, round = 0;
        for (int32_t s = 0; s < 50000 && done < v.n; ++s) {
            if (s > 0 && s % rp.interval == 0)
                reroute_vehicles(g, v, b.counts, p, rp, round++, vmax, st);
            done += step_cpu(g, v, b, s, p);
        }
        EXPECT_EQ(done, v.n);
        return v.finish_step;
    };
    EXPECT_EQ(run(), run());
}