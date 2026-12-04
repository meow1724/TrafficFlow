#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#include "cuda_utils.cuh"

__global__ void count_atomic(const int* edge_of, int n, int* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int e = edge_of[i];
        if (e >= 0) atomicAdd(&counts[e], 1);
    }
}

// No early return: every lane of the warp must reach the warp intrinsic.
__global__ void count_warp_agg(const int* edge_of, int n, int* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int e = (i < n) ? edge_of[i] : -1;
    unsigned peers = __match_any_sync(0xffffffffu, e);   // lanes holding the same road id
    if (e >= 0 && (threadIdx.x & 31) == __ffs(peers) - 1)  // lowest lane = leader
        atomicAdd(&counts[e], __popc(peers));              // one add for the whole group
}

using Kernel = void (*)(const int*, int, int*);

static float time_kernel(Kernel k, const int* d_edge, int n, int* d_counts, int m,
                         std::vector<int>& out) {
    const int threads = 256, blocks = (n + threads - 1) / threads;
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaMemset(d_counts, 0, m * sizeof(int)));
    k<<<blocks, threads>>>(d_edge, n, d_counts);   // warm-up
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> t;
    for (int it = 0; it < 31; ++it) {
        CUDA_CHECK(cudaMemset(d_counts, 0, m * sizeof(int)));
        CUDA_CHECK(cudaEventRecord(s));
        k<<<blocks, threads>>>(d_edge, n, d_counts);
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
        t.push_back(ms);
    }
    CUDA_CHECK(cudaGetLastError());
    out.resize(m);
    CUDA_CHECK(cudaMemcpy(out.data(), d_counts, m * sizeof(int), cudaMemcpyDeviceToHost));
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static void run(const char* name, const std::vector<int>& edge_of, int m) {
    const int n = (int)edge_of.size();
    std::vector<int> ref(m, 0);
    for (int x : edge_of) if (x >= 0) ref[x]++;

    int *d_edge, *d_counts;
    CUDA_CHECK(cudaMalloc(&d_edge, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts, m * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_edge, edge_of.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    std::vector<int> got;
    float a = time_kernel(count_atomic, d_edge, n, d_counts, m, got);
    bool ok_a = (got == ref);
    float w = time_kernel(count_warp_agg, d_edge, n, d_counts, m, got);
    bool ok_w = (got == ref);
    std::printf("[%s] n=%d\n  global atomics     : %.4f ms  (correct: %s)\n"
                "  warp-aggregated    : %.4f ms  (correct: %s)\n  ratio atomics/warp : %.2fx\n",
                name, n, a, ok_a ? "yes" : "NO", w, ok_w ? "yes" : "NO", a / w);
    cudaFree(d_edge);
    cudaFree(d_counts);
}

int main() {
    const int m = 39600, n = 1000000;
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> any_edge(0, m - 1), hot_edge(0, 9), pct(0, 99);
    std::vector<int> uniform(n), hotspot(n);
    for (int i = 0; i < n; ++i) {
        bool active = pct(rng) < 90;
        int u = any_edge(rng);
        int h = hot_edge(rng);
        bool hot = pct(rng) < 50;
        uniform[i] = active ? u : -1;
        hotspot[i] = active ? (hot ? h : u) : -1;
    }
    run("uniform", uniform, m);
    run("hotspot", hotspot, m);
    return 0;
}