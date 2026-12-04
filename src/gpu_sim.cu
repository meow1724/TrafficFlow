#include "gpu_sim.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "cuda_utils.cuh"

static_assert(WAITING == 0, "reset() relies on cudaMemset(0) meaning WAITING");

namespace {

constexpr int kThreads = 256;

// Small RAII wrapper: allocates on construction path, frees automatically.
template <typename T>
struct DBuf {
    T* p = nullptr;
    size_t n = 0;
    DBuf() = default;
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    ~DBuf() { if (p) cudaFree(p); }

    void alloc(size_t count) {
        n = count;
        CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));  // never size 0
    }
    void upload(const std::vector<T>& h) {
        alloc(h.size());
        if (!h.empty())
            CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& h) const {
        h.resize(n);
        if (n) CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

// Plain bundle of device pointers, passed to kernels by value.
struct VehView {
    int32_t n;
    const int32_t* depart_step;
    const int32_t* route_start;
    const int32_t* route_len;
    const int32_t* route_edges;
    int32_t* status;
    int32_t* cur_edge;
    int32_t* route_idx;
    int32_t* finish_step;
    float* pos;
    float* speed;
};

// Phase 1: thread i looks at vehicle i. Integer atomics => exact, order-independent.
__global__ void count_kernel(int32_t n, const int32_t* status, const int32_t* cur_edge,
                             int32_t* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && status[i] == ACTIVE) atomicAdd(&counts[cur_edge[i]], 1);
}

// Phase 2: thread e handles road e. Same formula as compute_edge_speeds on the CPU.
__global__ void edge_speed_kernel(int32_t m, const int32_t* counts, const float* capacity,
                                  const float* free_speed, float min_frac,
                                  float* edge_speed) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < m) {
        float occupancy = static_cast<float>(counts[e]) / capacity[e];
        float factor = fmaxf(min_frac, 1.0f - occupancy);
        edge_speed[e] = free_speed[e] * factor;
    }
}

// Phase 3: thread i moves vehicle i. Writes only vehicle i's own entries and reads the
// read-only snapshot (edge_speed, length), so there are no races.
__global__ void update_kernel(VehView v, const float* edge_speed, const float* length,
                              int32_t step, float dt, int32_t* done_counter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v.n) return;

    const int32_t st = v.status[i];
    if (st == WAITING) {
        if (step >= v.depart_step[i]) {
            v.status[i] = ACTIVE;
            v.route_idx[i] = 0;
            v.cur_edge[i] = v.route_edges[v.route_start[i]];
            v.pos[i] = 0.0f;
            v.speed[i] = 0.0f;
        }
    } else if (st == ACTIVE) {
        const int32_t e = v.cur_edge[i];
        const float s = edge_speed[e];
        v.speed[i] = s;
        float np = v.pos[i] + s * dt;
        if (np >= length[e]) {                       // reached the next intersection
            np = 0.0f;
            const int32_t next = v.route_idx[i] + 1;
            v.route_idx[i] = next;
            if (next >= v.route_len[i]) {            // arrived
                v.status[i] = DONE;
                v.finish_step[i] = step + 1;
                v.cur_edge[i] = -1;
                v.speed[i] = 0.0f;
                atomicAdd(done_counter, 1);
            } else {
                v.cur_edge[i] = v.route_edges[v.route_start[i] + next];
            }
        }
        v.pos[i] = np;
    }
}

}  // namespace

struct GpuSim::Impl {
    int32_t n = 0, m = 0;
    SimParams params;
    DBuf<float> length, capacity, free_speed;                  // graph (static)
    DBuf<int32_t> depart, rstart, rlen, redges;                // vehicles (static)
    DBuf<int32_t> status, cur_edge, route_idx, finish_step;    // vehicles (dynamic)
    DBuf<float> pos, speed;
    DBuf<int32_t> counts, done;                                // per-step buffers
    DBuf<float> edge_speed;
    int32_t next_step = 0;
    double upload_ms = 0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ~Impl() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }
};

bool gpu_available() {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) {
        cudaGetLastError();  // clear the error state
        return false;
    }
    return count > 0;
}

std::string gpu_info() {
    int dev = 0, rt = 0;
    cudaDeviceProp pr;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&pr, dev));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    char buf[256];
    std::snprintf(buf, sizeof buf, "%s | %.1f GB | compute capability %d.%d | CUDA runtime %d.%d",
                  pr.name, pr.totalGlobalMem / 1073741824.0, pr.major, pr.minor, rt / 1000,
                  (rt % 1000) / 10);
    return buf;
}

double gpu_init_ms() {
    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaFree(nullptr));   // forces context creation
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
}

GpuSim::GpuSim(const Graph& g, const Vehicles& v, const SimParams& p) : impl_(new Impl) {
    Impl& d = *impl_;
    const size_t n = static_cast<size_t>(v.n);
    if (v.depart_step.size() != n || v.route_start.size() != n || v.route_len.size() != n)
        throw std::invalid_argument("Vehicles static arrays must have n entries");

    const auto t0 = std::chrono::steady_clock::now();
    d.n = v.n;
    d.m = g.num_edges();
    d.params = p;

    d.length.upload(g.length);
    d.capacity.upload(g.capacity);
    d.free_speed.upload(g.free_speed);
    d.depart.upload(v.depart_step);
    d.rstart.upload(v.route_start);
    d.rlen.upload(v.route_len);
    d.redges.upload(v.route_edges);

    d.status.alloc(n);
    d.cur_edge.alloc(n);
    d.route_idx.alloc(n);
    d.finish_step.alloc(n);
    d.pos.alloc(n);
    d.speed.alloc(n);
    d.counts.alloc(d.m);
    d.edge_speed.alloc(d.m);
    d.done.alloc(1);

    CUDA_CHECK(cudaEventCreate(&d.ev0));
    CUDA_CHECK(cudaEventCreate(&d.ev1));
    reset();
    CUDA_CHECK(cudaDeviceSynchronize());
    d.upload_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

GpuSim::~GpuSim() = default;

double GpuSim::upload_ms() const { return impl_->upload_ms; }

void GpuSim::reset() {
    Impl& d = *impl_;
    const size_t n = d.n;
    if (n > 0) {
        CUDA_CHECK(cudaMemset(d.status.p, 0, n * sizeof(int32_t)));          // WAITING
        CUDA_CHECK(cudaMemset(d.cur_edge.p, 0xFF, n * sizeof(int32_t)));     // -1
        CUDA_CHECK(cudaMemset(d.route_idx.p, 0, n * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d.finish_step.p, 0xFF, n * sizeof(int32_t)));  // -1
        CUDA_CHECK(cudaMemset(d.pos.p, 0, n * sizeof(float)));               // 0.0f
        CUDA_CHECK(cudaMemset(d.speed.p, 0, n * sizeof(float)));
    }
    CUDA_CHECK(cudaMemset(d.counts.p, 0, std::max<size_t>(d.m, 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d.done.p, 0, sizeof(int32_t)));
    d.next_step = 0;
}

float GpuSim::run(int32_t num_steps) {
    Impl& d = *impl_;
    const int vblocks = (d.n + kThreads - 1) / kThreads;
    const int eblocks = (d.m + kThreads - 1) / kThreads;
    const VehView view{d.n,           d.depart.p,      d.rstart.p,     d.rlen.p,
                       d.redges.p,    d.status.p,      d.cur_edge.p,   d.route_idx.p,
                       d.finish_step.p, d.pos.p,       d.speed.p};

    CUDA_CHECK(cudaEventRecord(d.ev0));
    for (int32_t k = 0; k < num_steps; ++k) {
        const int32_t step = d.next_step++;
        // All launches go to the default stream, so each runs after the previous finishes.
        CUDA_CHECK(cudaMemsetAsync(d.counts.p, 0, std::max<size_t>(d.m, 1) * sizeof(int32_t)));
        if (d.n > 0)
            count_kernel<<<vblocks, kThreads>>>(d.n, d.status.p, d.cur_edge.p, d.counts.p);
        if (d.m > 0)
            edge_speed_kernel<<<eblocks, kThreads>>>(d.m, d.counts.p, d.capacity.p,
                                                     d.free_speed.p, d.params.min_speed_frac,
                                                     d.edge_speed.p);
        if (d.n > 0)
            update_kernel<<<vblocks, kThreads>>>(view, d.edge_speed.p, d.length.p, step,
                                                 d.params.dt, d.done.p);
    }
    CUDA_CHECK(cudaGetLastError());          // launch errors
    CUDA_CHECK(cudaEventRecord(d.ev1));
    CUDA_CHECK(cudaEventSynchronize(d.ev1)); // execution errors surface here
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, d.ev0, d.ev1));
    return ms;
}

int32_t GpuSim::done_count() {
    int32_t h = 0;
    CUDA_CHECK(cudaMemcpy(&h, impl_->done.p, sizeof(int32_t), cudaMemcpyDeviceToHost));
    return h;
}

double GpuSim::download(Vehicles& out) {
    Impl& d = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    d.status.download(out.status);
    d.cur_edge.download(out.cur_edge);
    d.route_idx.download(out.route_idx);
    d.finish_step.download(out.finish_step);
    d.pos.download(out.pos);
    d.speed.download(out.speed);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
}

void GpuSim::download_counts(std::vector<int32_t>& counts) {
    impl_->counts.download(counts);
}