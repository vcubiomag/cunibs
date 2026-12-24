#pragma once
#include "core/common.hpp"

#include <cstdint>
#include <utility>

// `kernel` over `threads` threads in blocks of `Block`. An empty range launches nothing, since a
// zero grid is a launch error. A launch that fails surfaces at the next sync_stream or when the
// native call returns.
template <int Block = kBlock, typename... Params, typename... Args>
void launch_threads(std::int64_t threads, void (*kernel)(Params...), cudaStream_t stream,
                    Args&&... args) {
    if (const unsigned blocks = grid_for(threads, Block)) {
        kernel<<<blocks, Block, 0, stream>>>(std::forward<Args>(args)...);
    }
}
