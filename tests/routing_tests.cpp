#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "graph.hpp"
#include "routing.hpp"

namespace {
// 0->1 (4s), 0->2 (1s), 2->1 (2s), 1->3 (1s), 2->3 (5s). Node 3 has no outgoing roads.
// Coordinates all zero, so use Dijkstra on it (heuristic would be 0 anyway).
Graph small_graph() {
    std::vector<Edge> e = {{0, 1, 4, 10, 1}, {0, 2, 1, 10, 1}, {2, 1, 2, 10, 1},
                           {1, 3, 1, 10, 1}, {2, 3, 5, 10, 1}};
    return build_csr(4, e, {0, 0, 0, 0}, {0, 0, 0, 0});
}
}  // namespace

TEST(Dijkstra, FindsKnownShortestPath) {
    Graph g = small_graph();
    Route r = dijkstra(g, free_flow_costs(g), 0, 3);
    ASSERT_TRUE(r.found);
    EXPECT_FLOAT_EQ(r.cost, 4.0f);  // 0 -> 2 -> 1 -> 3
    EXPECT_EQ(r.nodes, (std::vector<int32_t>{0, 2, 1, 3}));
    EXPECT_EQ(r.edges.size(), 3u);
}

TEST(Dijkstra, SourceEqualsDestination) {
    Graph g = small_graph();
    Route r = dijkstra(g, free_flow_costs(g), 2, 2);
    ASSERT_TRUE(r.found);
    EXPECT_FLOAT_EQ(r.cost, 0.0f);
    EXPECT_EQ(r.nodes, (std::vector<int32_t>{2}));
}

TEST(Dijkstra, UnreachableDestination) {
    Graph g = small_graph();
    Route r = dijkstra(g, free_flow_costs(g), 3, 0);  // 3 has no outgoing edges
    EXPECT_FALSE(r.found);
    EXPECT_TRUE(r.nodes.empty());
}

TEST(Dijkstra, EqualCostRoutesGiveSameCost) {
    // Two routes of cost 2 from 0 to 3.
    std::vector<Edge> e = {{0, 1, 1, 10, 1}, {0, 2, 1, 10, 1}, {1, 3, 1, 10, 1}, {2, 3, 1, 10, 1}};
    Graph g = build_csr(4, e, {0, 0, 0, 0}, {0, 0, 0, 0});
    Route r = dijkstra(g, free_flow_costs(g), 0, 3);
    ASSERT_TRUE(r.found);
    EXPECT_FLOAT_EQ(r.cost, 2.0f);
    EXPECT_EQ(r.nodes.size(), 3u);
}

TEST(Routing, RejectsBadInput) {
    Graph g = small_graph();
    EXPECT_THROW(dijkstra(g, free_flow_costs(g), 0, 99), std::invalid_argument);
    EXPECT_THROW(dijkstra(g, {1.0f}, 0, 3), std::invalid_argument);
    EXPECT_THROW(astar(g, free_flow_costs(g), 0, 3, 0.0f), std::invalid_argument);
}

TEST(AStar, MatchesDijkstraOnRandomQueries) {
    Graph g = make_grid(30, 30, 5);
    const float vmax = max_free_speed(g);
    std::mt19937 rng(99);
    std::uniform_int_distribution<int32_t> pick(0, g.num_nodes - 1);
    std::uniform_real_distribution<float> load(0.0f, 2.0f);

    std::vector<float> vehicles(g.num_edges());
    for (int32_t e = 0; e < g.num_edges(); ++e) vehicles[e] = load(rng) * g.capacity[e];

    for (const auto& cost : {free_flow_costs(g), congestion_costs(g, vehicles)}) {
        int64_t exp_d = 0, exp_a = 0;
        for (int i = 0; i < 200; ++i) {
            int32_t s = pick(rng), t = pick(rng);
            Route d = dijkstra(g, cost, s, t);
            Route a = astar(g, cost, s, t, vmax);
            ASSERT_TRUE(d.found);
            ASSERT_TRUE(a.found);
            EXPECT_NEAR(d.cost, a.cost, 1e-3f * std::max(1.0f, d.cost));
            exp_d += d.expanded;
            exp_a += a.expanded;
        }
        EXPECT_LE(exp_a, exp_d);  // A* should never do more total work
    }
}

TEST(Congestion, CostsNeverBelowFreeFlowAndRouteChanges) {
    Graph g = make_grid(30, 30, 5);
    const float vmax = max_free_speed(g);
    auto base_cost = free_flow_costs(g);
    Route base = astar(g, base_cost, 2 * 30 + 2, 27 * 30 + 27, vmax);
    ASSERT_TRUE(base.found);

    std::vector<float> vehicles(g.num_edges(), 0.0f);
    for (int32_t e : base.edges) vehicles[e] = 2.0f * g.capacity[e];
    auto jam = congestion_costs(g, vehicles);

    for (int32_t e = 0; e < g.num_edges(); ++e) EXPECT_GE(jam[e], base_cost[e]);

    Route smart = astar(g, jam, 2 * 30 + 2, 27 * 30 + 27, vmax);
    ASSERT_TRUE(smart.found);
    EXPECT_NE(smart.edges, base.edges);                      // avoids the jam
    EXPECT_LE(smart.cost, route_cost(base, jam) + 1e-3f);    // and is no worse
}