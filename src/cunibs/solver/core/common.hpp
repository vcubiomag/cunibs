#pragma once
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>

// What every translation unit in this directory needs. Safe to include from .cpp as well as .cu;
// device code belongs in device_math.cuh instead.

// Results are bit-reproducible from run to run, so every floating-point sum is taken in one order:
// by a thread, over a warp's shuffles or in a cub::BlockReduce. Atomics and CUB's device-wide
// calls, which promise no order, serve integers and minima over a total order.

// mu0 / 4 pi in T m / A.
constexpr double kMu0Over4Pi = 1e-7;

constexpr int kBlock = 256;
constexpr int kWarp = 32;

// Every lane of a warp. No shuffle or vote in this directory is reached by a divergent subset of
// one, so this is the mask all of them carry.
constexpr unsigned kFullWarp = 0xffffffffu;

static_assert(kBlock % kWarp == 0, "a block must be a whole number of warps");

// n rounded up to whole quads, which is what a vector load reads.
constexpr int whole_quads(int n) { return (n + 3) / 4 * 4; }

// Widest block of the per-placement stages: the shared mesh arrays are read once per block of up
// to this many placements. Per-placement arrays stay separate contiguous buffers, passed as a pack
// of pointers, so a placement's result layout does not depend on its block.
constexpr int kMaxStageBlock = 8;

template <typename T>
struct Pack {
    T* column[kMaxStageBlock] = {};
    __host__ __device__ T* operator[](int c) const { return column[c]; }
};

// Compiled widths of the k-RHS CG and V-cycle kernels, increasing. The bindings export it, so the
// Python layer derives its BLOCK_SIZES from it.
inline constexpr std::array kBlockWidths = {1, 2, 4, 8};
// Widths of the per-placement stages, which feed a solve block in chunks of up to kMaxStageBlock.
inline constexpr std::array kStageWidths = {1, 2, 3, 4, 5, 6, 7, 8};

// The adjoint directions of a target: one component of its field, or all three for the magnitude.
inline constexpr std::array kTargetDirections = {1, 3};

static_assert(kBlockWidths.back() <= kMaxStageBlock,
              "a solve width wider than a staging chunk could never be fed");
static_assert(kStageWidths.size() == kMaxStageBlock && kStageWidths.back() == kMaxStageBlock);

// An allocation the device could not satisfy. Kept distinct so Python sees cuda.core's
// CUDAOutOfMemoryError, a MemoryError, which a caller can recover from by asking for less.
class CudaOutOfMemory : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The call to name in an error. The helpers below pass their caller's on, since their own says
// nothing.
using Where = std::source_location;

inline void check_cuda(cudaError_t err, Where at = Where::current()) {
    if (err == cudaSuccess) return;
    // A failed call also leaves the error as the thread's last one, which the next launch check
    // would otherwise report as its own once the caller has recovered from this one.
    (void)cudaGetLastError();
    const std::string message = std::string("CUDA error in ") + at.function_name() + ", line " +
                                std::to_string(at.line()) + ": " + cudaGetErrorString(err);
    if (err == cudaErrorMemoryAllocation) throw CudaOutOfMemory(message);
    throw std::runtime_error(message);
}

// Rows times threads-per-row overflows int before gridDim.x runs out, so size the grid in
// 64 bits. An empty launch is a grid of zero blocks, which is a launch error, so callers
// test the result and skip.
inline unsigned grid_for(std::int64_t total, int per = kBlock) {
    if (total <= 0) return 0;
    return static_cast<unsigned>((total + per - 1) / per);
}

// A runtime width to the compile-time one it equals in `Choices`, which `f` receives as its
// template argument: `dispatch<kBlockWidths>(k, [&]<int K>() { ... })`.
template <const auto& Choices, typename F>
void dispatch(int width, F&& f) {
    const bool matched = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return ((width == Choices[I] && (f.template operator()<Choices[I]>(), true)) || ...);
    }(std::make_index_sequence<std::size(Choices)>{});
    if (matched) return;
    std::string message = "no kernel for a width of " + std::to_string(width) + ", only for";
    for (const int choice : Choices) message += " " + std::to_string(choice);
    throw std::invalid_argument(message);
}

// Owners for the memory this directory allocates, so that a failure part way through a setup leaks
// nothing. They release without checking: a free during interpreter teardown, after the context is
// gone, reports an error there is nothing useful to do with.
namespace detail {
template <auto Release>
struct Releaser {
    template <typename P>
    void operator()(P p) const noexcept {
        (void)Release(p);
    }
};
struct FreeAsync {
    cudaStream_t stream = nullptr;
    void operator()(void* p) const noexcept { cudaFreeAsync(p, stream); }
};
}  // namespace detail

template <typename T>
using DeviceBuffer = std::unique_ptr<T, detail::Releaser<cudaFree>>;
template <typename T>
using PinnedBuffer = std::unique_ptr<T, detail::Releaser<cudaFreeHost>>;
// Scratch for one launcher's work, allocated and freed in order on its stream: neither waits for
// the device, and the launcher need not synchronise before it goes out of scope.
template <typename T>
using ScratchBuffer = std::unique_ptr<T, detail::FreeAsync>;

// Unified addressing lets the runtime tell host from device memory, so copies name no direction.
template <typename T>
void copy_async(T* dst, const T* src, std::size_t count, cudaStream_t stream,
                Where at = Where::current()) {
    check_cuda(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDefault, stream), at);
}

template <typename T>
void zero_async(T* dst, std::size_t count, cudaStream_t stream, Where at = Where::current()) {
    check_cuda(cudaMemsetAsync(dst, 0, count * sizeof(T), stream), at);
}

// A failed launch reports itself only through the thread's last error, so it is read wherever the
// host waits for the device: whatever the host reads back after this came from launches that ran.
// Launches the host never waits on are covered by the native call's check on return.
inline void sync_stream(cudaStream_t stream, Where at = Where::current()) {
    check_cuda(cudaGetLastError(), at);
    check_cuda(cudaStreamSynchronize(stream), at);
}

// One value the host needs before it can go on, such as a count to size an allocation by.
template <typename T>
T read_back(const T* src, cudaStream_t stream, Where at = Where::current()) {
    T host{};
    copy_async(&host, src, 1, stream, at);
    sync_stream(stream, at);
    return host;
}

template <typename T>
DeviceBuffer<T> device_alloc(std::size_t count, Where at = Where::current()) {
    T* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, count * sizeof(T)), at);
    return DeviceBuffer<T>(ptr);
}

// Ordered on `stream`; the caller synchronises it before releasing src.
template <typename T>
DeviceBuffer<T> device_clone(const T* src, std::size_t count, cudaStream_t stream,
                             Where at = Where::current()) {
    DeviceBuffer<T> buf = device_alloc<T>(count, at);
    copy_async(buf.get(), src, count, stream, at);
    return buf;
}

template <typename T>
ScratchBuffer<T> scratch_alloc(std::size_t count, cudaStream_t stream,
                               Where at = Where::current()) {
    T* ptr = nullptr;
    check_cuda(cudaMallocAsync(&ptr, count * sizeof(T), stream), at);
    return ScratchBuffer<T>(ptr, detail::FreeAsync{stream});
}

template <typename T>
PinnedBuffer<T> pinned_alloc(std::size_t count, Where at = Where::current()) {
    T* ptr = nullptr;
    check_cuda(cudaMallocHost(&ptr, count * sizeof(T)), at);
    return PinnedBuffer<T>(ptr);
}
