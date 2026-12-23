// include/guild/metal/device.hpp - the Apple GPU behind the Metal engine: memory, pipelines and command encoding.
//
// Plain C++ on purpose: src/metal/device.mm is the only Objective-C++ file, and the engine and its tests are written
// against this header.
//
// Memory is shared between the CPU and the GPU (Apple silicon has one pool), so a Slice is both a kernel argument and
// a CPU pointer, and there are no upload or download calls.  What replaces them is ordering: the CPU may touch memory
// a command buffer uses only before commit() or after wait() returns.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>

namespace guild::metal {

struct DeviceInfo {
    std::string name;
    int apple_family = 0;           ///< Metal's Apple GPU family: 7 is M1, 8 M2, 9 M3 and M4, higher ones newer
    bool metal4 = false;            ///< supports the Metal 4 family (tensor operations in shaders)
    uint64_t working_set_bytes = 0; ///< what Metal recommends keeping resident at most
    uint64_t max_buffer_bytes = 0;  ///< the largest single buffer
};

/// Fills `out` for this machine's GPU.  False, with the reason in a sentence, when the engine cannot run on it.
bool describe_device(DeviceInfo& out, std::string& reason);

/// Bytes the CPU and the GPU share; what a kernel argument binds.  Owned by the Device that made it.
struct Slice {
    void* buffer = nullptr; ///< id<MTLBuffer>, not retained
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint8_t* cpu = nullptr;

    explicit operator bool() const {
        return buffer != nullptr;
    }
    template <class T> T* as() const {
        return reinterpret_cast<T*>(cpu);
    }
    /// The bytes from `at` on (`n` of them, or all that are left).
    Slice from(uint64_t at, uint64_t n = 0) const {
        return Slice{buffer, offset + at, n != 0 ? n : bytes - at, cpu + at};
    }
};

struct Pipeline {
    void* state = nullptr;    ///< id<MTLComputePipelineState>, owned by the Device
    uint32_t max_threads = 0; ///< of a threadgroup at most; an older GPU may give a large kernel fewer
    explicit operator bool() const {
        return state != nullptr;
    }
};

/// Threadgroup memory of a kernel, bound like an argument.
struct Scratch {
    uint32_t bytes = 0;
};

class Device;

/// One command buffer.  Dispatches may run at the same time as each other unless a barrier() lies between them: a
/// dispatch that reads what an earlier one wrote needs one.
class Commands {
public:
    explicit Commands(Device& device);
    ~Commands();
    Commands(const Commands&) = delete;
    Commands& operator=(const Commands&) = delete;

    /// `x` by `y` threadgroups of `threads` threads.  Arguments take buffer indices 0, 1, ... in order (a Scratch
    /// takes threadgroup indices): Slices are bound, structs are copied into the command.
    template <class... Args>
    void groups(const Pipeline& p, uint32_t x, uint32_t y, uint32_t threads, const Args&... args) {
        bind_all(p, args...);
        dispatch_groups(x, y, threads);
    }
    /// The same with the threadgroup counts (three uint32_t) read from memory an earlier dispatch wrote.
    template <class... Args>
    void groups_from(const Pipeline& p, const Slice& counts, uint32_t threads, const Args&... args) {
        bind_all(p, args...);
        dispatch_groups_from(counts, threads);
    }
    /// `x` by `y` single threads, for kernels that work element by element.
    template <class... Args> void threads(const Pipeline& p, uint32_t x, uint32_t y, const Args&... args) {
        bind_all(p, args...);
        dispatch_threads(x, y);
    }
    /// Everything after this sees the writes of everything before it.
    void barrier();
    /// Sends the work to the GPU.
    void commit();
    /// Blocks until the GPU is done; false with the reason when it failed.  Commits first when needed.
    bool wait(std::string& err);
    /// The GPU's own time for the work, once wait() has returned.
    double gpu_ms() const;

private:
    template <class... Args> void bind_all(const Pipeline& p, const Args&... args) {
        set_pipeline(p);
        buffer_index_ = scratch_index_ = 0;
        (bind(args), ...);
    }
    void bind(const Slice& s);
    void bind(const Scratch& s);
    template <class T> void bind(const T& value) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>, "a kernel argument block");
        bind_bytes(&value, sizeof(T));
    }
    void set_pipeline(const Pipeline& p);
    void bind_bytes(const void* p, size_t n);
    void dispatch_groups(uint32_t x, uint32_t y, uint32_t threads);
    void dispatch_groups_from(const Slice& counts, uint32_t threads);
    void dispatch_threads(uint32_t x, uint32_t y);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    uint32_t buffer_index_ = 0, scratch_index_ = 0;
};

class Device {
public:
    /// The default GPU with the engine's shaders compiled; nullptr with the reason in `err`.
    static std::unique_ptr<Device> open(std::string& err);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    const DeviceInfo& info() const;
    /// Whether the GPU has neural accelerators the mul_mm kernels (kernels/matmul.metal) can use.
    bool has_fast_matmul() const;

    /// Zeroed memory that lives as long as the Device.  An empty Slice with `err` set when there is none.
    Slice allocate(uint64_t bytes, const char* label, std::string& err);
    /// Memory the caller owns and keeps valid until the Device is gone, without a copy (a mapped model file).  `p`
    /// must lie on a page boundary and `bytes` be whole pages.
    Slice wrap(const void* p, uint64_t bytes, const char* label, std::string& err);
    /// Makes everything allocated and wrapped so far resident, and keeps it so while the Device is in use and for
    /// `seconds` after its last command, so that no command waits for the memory to be wired.  A thread of the Device's
    /// own also calls hold(true) again and again in that time, and hold(false) once it is over.  That does a small part
    /// of its work, whatever else keeps the memory in place, and returns whether there is more to do.
    void keep_resident(double seconds, std::function<bool(bool in_use)> hold);

    /// The pipeline of a shader function (cached).  `expert_ids`: the variant that reads an expert id per row.
    Pipeline pipeline(const std::string& function, std::string& err, bool expert_ids = false);

    uint64_t allocated_bytes() const;
    uint64_t wrapped_bytes() const;

private:
    friend class Commands;
    Device();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace guild::metal
