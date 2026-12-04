#include <gtest/gtest.h>
#include "graph.hpp"

TEST(Graph, BuildsCorrectCSR) {
    // 0->1, 0->2, 2->1
    std::vector<Edge> edges = {{0, 1, 10, 5, 5}, {2, 1, 10, 5, 5}, {0, 2, 10, 5, 5}};
    Graph g = build_csr(3, edges, {0, 1, 2}, {0, 0, 0});
    EXPECT_EQ(g.row_offsets, (std::vector<int32_t>{0, 2, 2, 3}));
    EXPECT_EQ(g.col_idx[g.row_offsets[2]], 1);
    EXPECT_TRUE(validate(g));
}

TEST(Graph, RejectsInvalidVertex) {
    std::vector<Edge> edges = {{0, 5, 10, 5, 5}};
    EXPECT_THROW(build_csr(3, edges, {0, 1, 2}, {0, 0, 0}), std::invalid_argument);
}

TEST(Graph, RejectsBadWeights) {
    std::vector<Edge> edges = {{0, 1, -1, 5, 5}};
    EXPECT_THROW(build_csr(2, edges, {0, 1}, {0, 0}), std::invalid_argument);
}

TEST(Graph, EmptyGraphIsValid) {
    Graph g = build_csr(0, {}, {}, {});
    EXPECT_TRUE(validate(g));
    EXPECT_EQ(g.num_edges(), 0);
}

TEST(Graph, GridHasExpectedSizeAndIsDeterministic) {
    Graph a = make_grid(10, 10, 7), b = make_grid(10, 10, 7);
    EXPECT_EQ(a.num_nodes, 100);
    EXPECT_EQ(a.num_edges(), 2 * (10 * 9 + 10 * 9));
    EXPECT_TRUE(validate(a));
    EXPECT_EQ(a.capacity, b.capacity);  // same seed -> same graph
}