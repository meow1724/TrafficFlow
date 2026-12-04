#include <cstdio>
#include <string>
#include "graph.hpp"

int main() {
    Graph g = make_grid(100, 100, /*seed=*/42);
    std::string err;
    bool ok = validate(g, &err);

    std::printf("Nodes: %d\nEdges: %d\nValid: %s\n", g.num_nodes, g.num_edges(),
                ok ? "yes" : err.c_str());

    std::printf("Node 0 neighbors:");
    for (int e = g.row_offsets[0]; e < g.row_offsets[1]; ++e)
        std::printf(" %d(%.1fs)", g.col_idx[e], g.free_flow_time[e]);
    std::printf("\n");
    return ok ? 0 : 1;
}