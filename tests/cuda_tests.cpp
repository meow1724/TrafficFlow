#include <gtest/gtest.h>

#include "gpu_sim.hpp"
#include "graph.hpp"
#include "simulation.hpp"

namespace {

#define SKIP_IF_NO_GPU()                                              \
    do {                                                              \
        if (!gpu_available()) GTEST_SKIP() << "no CUDA device found"; \
    } while (0)

bool same_state(const Vehicles& a, const Vehicles& b) {
    return a.status == b.status && a.cur_edge == b.cur_edge && a.route_idx == b.route_idx &&
           a.finish_step == b.finish_step && a.pos == b.pos && a.speed == b.speed;
}

void cpu_steps(const Graph& g, Vehicles& v, SimBuffers& b, int first, int count,
               const SimParams& p) {
    for (int s = first; s < first + count; ++s) step_cpu(g, v, b, s, p);
}

}  // namespace

TEST(GpuSim, MatchesCpuStepByStep) {
    SKIP_IF_NO_GPU();
    Graph g = make_grid(20, 20, 3);
    const Vehicles init = make_vehicles(g, 20, 700, 40, 11);
    SimParams p;
    Vehicles cpu = init, gpu = init;
    SimBuffers b;
    GpuSim sim(g, init, p);
    std::vector<int32_t> gpu_counts;

    for (int s = 0; s < 150; ++s) {       // compare everything after every single step
        step_cpu(g, cpu, b, s, p);
        sim.run(1);
        sim.download(gpu);
        sim.download_counts(gpu_counts);
        ASSERT_TRUE(same_state(cpu, gpu)) << "state differs after step " << s;
        ASSERT_EQ(b.counts, gpu_counts) << "road counts differ at step " << s;
    }
    cpu_steps(g, cpu, b, 150, 1500, p);   // then a long run, compared at the end
    sim.run(1500);
    sim.download(gpu);
    EXPECT_TRUE(same_state(cpu, gpu));
}

TEST(GpuSim, WorksForSizesAroundBlockBoundaries) {
    SKIP_IF_NO_GPU();
    Graph g = make_grid(12, 12, 4);
    SimParams p;
    for (int32_t n : {1, 255, 256, 257, 1000}) {   // 256 = threads per block
        const Vehicles init = make_vehicles(g, 12, n, 30, 5);
        Vehicles cpu = init, gpu = init;
        SimBuffers b;
        GpuSim sim(g, init, p);
        cpu_steps(g, cpu, b, 0, 600, p);
        sim.run(600);
        sim.download(gpu);
        ASSERT_TRUE(same_state(cpu, gpu)) << "n = " << n;
    }
}

TEST(GpuSim, HandlesZeroVehicles) {
    SKIP_IF_NO_GPU();
    Graph g = make_grid(10, 10, 1);
    const Vehicles init = make_vehicles(g, 10, 0, 10, 1);
    SimParams p;
    GpuSim sim(g, init, p);
    EXPECT_NO_THROW(sim.run(10));
    EXPECT_EQ(sim.done_count(), 0);
    Vehicles out = init;
    EXPECT_NO_THROW(sim.download(out));
    EXPECT_TRUE(out.status.empty());
}

TEST(GpuSim, PooledRoutesMatchCpu) {
    SKIP_IF_NO_GPU();
    Graph g = make_grid(20, 20, 3);
    const Vehicles init = make_vehicles_pooled(g, 20, 2000, 60, 3, 50);
    SimParams p;
    Vehicles cpu = init, gpu = init;
    SimBuffers b;
    GpuSim sim(g, init, p);
    cpu_steps(g, cpu, b, 0, 800, p);
    sim.run(800);
    sim.download(gpu);
    EXPECT_TRUE(same_state(cpu, gpu));
}

TEST(GpuSim, ResetRestoresInitialState) {
    SKIP_IF_NO_GPU();
    Graph g = make_grid(20, 20, 3);
    const Vehicles init = make_vehicles(g, 20, 500, 40, 2);
    SimParams p;
    Vehicles cpu = init, gpu = init;
    SimBuffers b;
    GpuSim sim(g, init, p);
    sim.run(100);
    sim.reset();                          // the benchmark relies on this being exact
    sim.run(100);
    cpu_steps(g, cpu, b, 0, 100, p);
    sim.download(gpu);
    EXPECT_TRUE(same_state(cpu, gpu));
}