#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "graph.hpp"
#include "simulation.hpp"

bool gpu_available();       // true if a CUDA device is usable
std::string gpu_info();     // name, memory, compute capability, CUDA runtime version
double gpu_init_ms();       // creates the CUDA context now and returns how long that took

// GPU twin of step_cpu(). Static data is uploaded once in the constructor and all
// dynamic state stays on the GPU between steps.
class GpuSim {
public:
    GpuSim(const Graph& g, const Vehicles& v, const SimParams& p);
    ~GpuSim();
    GpuSim(const GpuSim&) = delete;
    GpuSim& operator=(const GpuSim&) = delete;

    void reset();                     // back to the "nobody has started" state, step counter = 0
    float run(int32_t num_steps);     // runs steps with no host sync; returns GPU time in ms
    int32_t done_count();             // vehicles finished since reset (syncs)
    double download(Vehicles& out);   // copies dynamic arrays back; returns ms
    void download_counts(std::vector<int32_t>& counts);  // per-road counts of the last step
    double upload_ms() const;         // time the constructor spent uploading

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};