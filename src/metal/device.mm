// src/metal/device.mm - Metal behind include/guild/metal/device.hpp.  Compiled with ARC.
#include "guild/metal/device.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#if __MAC_OS_X_VERSION_MIN_REQUIRED < 150000
#error "the Metal engine needs macOS 15 or newer: build on it, or set CMAKE_OSX_DEPLOYMENT_TARGET to 15.0 or later"
#endif

namespace guild::metal {

/// The engine's shaders as source text (cmake/MetalSources.cmake), and the batched products of kernels/matmul.metal.
extern const char* const kShaderSource;
extern const char* const kMatmulSource;

namespace {

// Metal's Apple family 7 (M1) is the first with everything the kernels use: SIMD-group reductions, bfloat and
// non-uniform threadgroups.
constexpr int kFirstFamily = 7, kLastFamilyAsked = 20;
// The first with a neural accelerator in each core.  Tensor operations run on older GPUs too, on the ordinary cores.
constexpr int kFirstAcceleratedFamily = 10;

// How often the memory in use is asked for again (Device::Impl::keep_wired).
using Clock = std::chrono::steady_clock;
constexpr std::chrono::milliseconds kAskEvery{500};

std::string text(NSError* e) {
    return e != nil ? std::string(e.localizedDescription.UTF8String) : std::string("unknown error");
}

bool describe(id<MTLDevice> d, DeviceInfo& out, std::string& reason) {
    if (d == nil) {
        reason = "Metal reports no GPU";
        return false;
    }
    out.name = d.name.UTF8String;
    for (int f = 1; f <= kLastFamilyAsked; ++f)
        if ([d supportsFamily:(MTLGPUFamily) (MTLGPUFamilyApple1 + f - 1)])
            out.apple_family = f;
    out.metal4 = [d supportsFamily:(MTLGPUFamily) 5002]; // MTLGPUFamilyMetal4, named only in newer SDKs
    out.working_set_bytes = d.recommendedMaxWorkingSetSize;
    out.max_buffer_bytes = d.maxBufferLength;
    if (out.apple_family < kFirstFamily || !d.hasUnifiedMemory) {
        reason = out.name + " is not an Apple silicon GPU (M1 or newer), which the Metal engine needs";
        return false;
    }
    return true;
}

} // namespace

bool describe_device(DeviceInfo& out, std::string& reason) {
    @autoreleasepool {
        return describe(MTLCreateSystemDefaultDevice(), out, reason);
    }
}

struct Device::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLLibrary> matmul = nil;        ///< nil: not on this GPU or system
    id<MTLResidencySet> resident = nil; ///< not the queue's, which would read it on every commit, from any thread
    NSMutableArray<id<MTLBuffer>>* buffers = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    DeviceInfo info;
    uint64_t allocated = 0, wrapped = 0;
    // GUILD_METAL_PROFILE=1: every dispatch runs alone in a command buffer of its own, and the GPU's time for each
    // kernel is printed at the end.  Slower than normal running, and blind to what runs side by side there.
    struct Spent {
        double ms = 0;
        uint64_t dispatches = 0;
    };
    bool profile = false;
    std::map<std::string, Spent> spent;

    // Tests only: GUILD_TEST_METAL_FAIL=N has the N-th command buffer report a failure, "N+" every one from there on.
    int64_t fail_from = 0, fail_to = 0, finished = 0;

    // macOS lets go of a residency set's memory about 2.4 s after the last command (macOS 27.2, M6), and the next one
    // then waits while the whole model is wired again: with 2.6 GiB of weights a token took 60 ms or more instead of 7.
    // So a thread repeats the request while the engine is in use and for `keep_for` after that, enough to read an
    // answer and write the next message.  Then the system may reclaim the memory: an idle server should not hold it.
    std::thread keeper;
    std::chrono::duration<double> keep_for{0};
    std::function<bool(bool)> hold;
    std::mutex guard; ///< of what follows, and of `resident`, whose methods are not thread-safe
    std::condition_variable wake;
    Clock::time_point last_use;
    bool closing = false, idle = false;

    void keep_wired() {
        std::unique_lock<std::mutex> lock(guard);
        while (!closing) {
            idle = Clock::now() - last_use > keep_for;
            if (!idle)
                @autoreleasepool {
                    [resident requestResidency];
                }
            lock.unlock(); // a command need not wait for this
            const bool more = hold(!idle);
            lock.lock();
            if (closing || more)
                continue;
            if (idle) // until the next command, or the end
                wake.wait(lock, [this] { return closing || Clock::now() - last_use <= keep_for; });
            else
                wake.wait_for(lock, kAskEvery);
        }
    }
    /// A command is on its way.
    void used() {
        const std::lock_guard<std::mutex> lock(guard);
        last_use = Clock::now();
        if (idle)
            wake.notify_one();
    }

    id<MTLLibrary> compile(const char* source, MTLLanguageVersion version, NSError** e) {
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = version;
        // The defaults trade accuracy for speed (reassociation, approximate exp and sqrt).  The parity tests hold the
        // engine to a reference, and an infinity has to survive to the finite check on the logits.
        o.mathMode = MTLMathModeSafe;
        o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        return [device newLibraryWithSource:@(source) options:o error:e];
    }

    Slice keep(id<MTLBuffer> b, const char* label, uint64_t bytes) {
        b.label = @(label);
        [buffers addObject:b];
        return Slice{(__bridge void*) b, 0, bytes, (uint8_t*) b.contents};
    }
};

Device::Device() : impl_(std::make_unique<Impl>()) {
}

Device::~Device() {
    @autoreleasepool {
        if (impl_->profile) {
            std::vector<std::pair<std::string, Impl::Spent>> rows(impl_->spent.begin(), impl_->spent.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
            double all = 0;
            for (const auto& r : rows)
                all += r.second.ms;
            for (const auto& [name, s] : rows)
                std::fprintf(stderr, "guild metal: %9.2f ms %5.1f%% %7llu x %s\n", s.ms, 100.0 * s.ms / all,
                             (unsigned long long) s.dispatches, name.c_str());
        }
        if (impl_->keeper.joinable()) {
            {
                const std::lock_guard<std::mutex> lock(impl_->guard);
                impl_->closing = true;
            }
            impl_->wake.notify_one();
            impl_->keeper.join();
        }
        [impl_->resident endResidency];
        impl_.reset();
    }
}

std::unique_ptr<Device> Device::open(std::string& err) {
    @autoreleasepool {
        std::unique_ptr<Device> out(new Device());
        Impl& d = *out->impl_;
        d.device = MTLCreateSystemDefaultDevice();
        if (!describe(d.device, d.info, err))
            return nullptr;
        const char* profile = std::getenv("GUILD_METAL_PROFILE");
        d.profile = profile != nullptr && std::atoi(profile) != 0;
        if (const char* fail = std::getenv("GUILD_TEST_METAL_FAIL")) {
            char* end = nullptr;
            d.fail_from = std::strtoll(fail, &end, 10);
            d.fail_to = *end == '+' ? INT64_MAX : d.fail_from;
        }
        d.queue = [d.device newCommandQueue];
        d.buffers = [NSMutableArray array];
        NSError* e = nil;
        d.library = d.compile(kShaderSource, MTLLanguageVersion3_2, &e);
        if (d.queue == nil || d.library == nil) {
            err = "metal: the shaders do not compile: " + text(e);
            return nullptr;
        }
        // Without a single command, macOS keeps the memory of a residency set that is gone, mapped files included: a
        // model that is loaded and dropped unused would stay in memory (github.com/ggml-org/llama.cpp/issues/25937).
        id<MTLCommandBuffer> first = [d.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [first blitCommandEncoder];
        [blit fillBuffer:[d.device newBufferWithLength:16 options:MTLResourceStorageModePrivate]
                   range:NSMakeRange(0, 16)
                   value:0];
        [blit endEncoding];
        [first commit];
        // GUILD_METAL_MATMUL=0 keeps to the matrix-vector kernels, to compare the two
        const char* off = std::getenv("GUILD_METAL_MATMUL");
#if defined(__MAC_26_0) // an SDK that knows the shading language the tensor operations came with
        if (@available(macOS 26.0, *))
            if (d.info.metal4 && d.info.apple_family >= kFirstAcceleratedFamily &&
                (off == nullptr || std::atoi(off) != 0)) {
                d.matmul = d.compile(kMatmulSource, MTLLanguageVersion4_0, &e);
                std::string why = d.matmul == nil ? text(e) : "";
                if (d.matmul == nil || !out->pipeline("mul_mm_f32", why)) {
                    d.matmul = nil; // slower, not broken: the matrix-vector kernels do the same work
                    std::fprintf(stderr, "guild metal: no batched products on this system: %s\n", why.c_str());
                }
            }
#else
        (void) off;
#endif
        return out;
    }
}

const DeviceInfo& Device::info() const {
    return impl_->info;
}

bool Device::has_fast_matmul() const {
    return impl_->matmul != nil;
}

Slice Device::allocate(uint64_t bytes, const char* label, std::string& err) {
    @autoreleasepool {
        id<MTLBuffer> b = nil;
        if (bytes != 0 && bytes <= impl_->info.max_buffer_bytes)
            b = [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b == nil) {
            err = "metal: no memory for " + std::string(label) + " (" + std::to_string(bytes >> 20) + " MiB)";
            return {};
        }
        std::memset(b.contents, 0, bytes);
        impl_->allocated += bytes;
        return impl_->keep(b, label, bytes);
    }
}

Slice Device::wrap(const void* p, uint64_t bytes, const char* label, std::string& err) {
    @autoreleasepool {
        const uint64_t page = (uint64_t) getpagesize();
        id<MTLBuffer> b = nil;
        if (bytes != 0 && (uintptr_t) p % page == 0 && bytes % page == 0 && bytes <= impl_->info.max_buffer_bytes)
            b = [impl_->device newBufferWithBytesNoCopy:const_cast<void*>(p)
                                                 length:bytes
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (b == nil) {
            err = "metal: cannot map " + std::string(label) + " (" + std::to_string(bytes >> 20) + " MiB) for the GPU";
            return {};
        }
        impl_->wrapped += bytes;
        return impl_->keep(b, label, bytes);
    }
}

void Device::keep_resident(double seconds, std::function<bool(bool in_use)> hold) {
    @autoreleasepool {
        const std::lock_guard<std::mutex> lock(impl_->guard);
        if (impl_->resident == nil) {
            MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
            desc.label = @"guild";
            NSError* e = nil;
            impl_->resident = [impl_->device newResidencySetWithDescriptor:desc error:&e];
            if (impl_->resident == nil)
                return; // an optimisation: without the set Metal makes the memory resident per command buffer
        }
        for (id<MTLBuffer> b in impl_->buffers)
            if (![impl_->resident containsAllocation:b])
                [impl_->resident addAllocation:b];
        [impl_->resident commit];
        [impl_->resident requestResidency]; // returns when all of it is there
        impl_->last_use = Clock::now();
        impl_->keep_for = std::chrono::duration<double>(seconds);
        impl_->hold = std::move(hold);
        if (!impl_->keeper.joinable())
            impl_->keeper = std::thread([impl = impl_.get()] { impl->keep_wired(); });
    }
}

Pipeline Device::pipeline(const std::string& function, std::string& err, bool expert_ids) {
    @autoreleasepool {
        const std::string key = function + (expert_ids ? "+ids" : "");
        const auto it = impl_->pipelines.find(key);
        if (it != impl_->pipelines.end())
            return Pipeline{(__bridge void*) it->second, (uint32_t) it->second.maxTotalThreadsPerThreadgroup};
        MTLFunctionConstantValues* c = [MTLFunctionConstantValues new];
        const bool ids = expert_ids;
        [c setConstantValue:&ids type:MTLDataTypeBool atIndex:0];
        NSError* e = nil;
        id<MTLFunction> f = [impl_->library newFunctionWithName:@(function.c_str()) constantValues:c error:&e];
        if (f == nil && impl_->matmul != nil)
            f = [impl_->matmul newFunctionWithName:@(function.c_str())];
        id<MTLComputePipelineState> p = nil;
        if (f != nil) {
            MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = f;
            desc.label = @(key.c_str()); // Metal's validation messages name it
            p = [impl_->device newComputePipelineStateWithDescriptor:desc
                                                             options:MTLPipelineOptionNone
                                                          reflection:nil
                                                               error:&e];
        }
        if (p == nil) {
            err = "metal: no pipeline for " + function + ": " + text(e);
            return {};
        }
        // the kernels split rows over 32 lanes by hand
        if (p.threadExecutionWidth != 32) {
            err = "metal: " + function + " runs with " + std::to_string(p.threadExecutionWidth) +
                  "-wide SIMD groups; the kernels need 32";
            return {};
        }
        impl_->pipelines.emplace(key, p);
        return Pipeline{(__bridge void*) p, (uint32_t) p.maxTotalThreadsPerThreadgroup};
    }
}

uint64_t Device::allocated_bytes() const {
    return impl_->allocated;
}

uint64_t Device::wrapped_bytes() const {
    return impl_->wrapped;
}

struct Commands::Impl {
    Device::Impl* device = nullptr;
    id<MTLCommandBuffer> buffer = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    id<MTLComputePipelineState> kernel = nil; ///< the one set last
    bool committed = false;
    // what a profiled run has waited for already: its GPU time, and the first failure in it
    double measured_ms = 0;
    std::string failure;

    void begin() {
        // Unretained: the Device owns every buffer and pipeline and outlives its command buffers.
        buffer = [device->queue commandBufferWithUnretainedReferences];
        encoder = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (encoder == nil)
            throw std::runtime_error("metal: no command encoder");
    }
    /// After each dispatch of a profiled run: waits for it alone and books its time.
    void measure() {
        if (!device->profile)
            return;
        @autoreleasepool {
            [encoder endEncoding];
            [buffer commit];
            finish();
            auto& s = device->spent[kernel.label.UTF8String];
            s.ms += buffer_ms();
            ++s.dispatches;
            measured_ms += buffer_ms();
            begin();
        }
    }
    /// Waits for the buffer and remembers the first one that failed.
    void finish() {
        [buffer waitUntilCompleted];
        const int64_t n = ++device->finished;
        const bool told_to = n >= device->fail_from && n <= device->fail_to;
        const MTLCommandBufferStatus status = told_to ? MTLCommandBufferStatusError : buffer.status;
        if (status != MTLCommandBufferStatusCompleted && failure.empty())
            failure = "metal: the GPU stopped" +
                      (device->profile ? " in " + std::string(kernel.label.UTF8String) : "") + ": " +
                      (told_to ? "GUILD_TEST_METAL_FAIL" : text(buffer.error));
    }
    double buffer_ms() const {
        return (buffer.GPUEndTime - buffer.GPUStartTime) * 1000.0;
    }
    void check(uint32_t threads) const {
        if (threads > kernel.maxTotalThreadsPerThreadgroup)
            throw std::runtime_error("metal: " + std::string(kernel.label.UTF8String) + " runs at most " +
                                     std::to_string(kernel.maxTotalThreadsPerThreadgroup) +
                                     " threads a group here, not " + std::to_string(threads));
    }
};

Commands::Commands(Device& device) : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        impl_->device = device.impl_.get();
        impl_->begin();
    }
}

Commands::~Commands() {
    @autoreleasepool {
        if (impl_->encoder != nil)
            [impl_->encoder endEncoding]; // Metal requires it even for work that is thrown away
        if (impl_->committed)
            [impl_->buffer waitUntilCompleted]; // the memory it uses may go away after this
        impl_.reset();
    }
}

void Commands::set_pipeline(const Pipeline& p) {
    impl_->kernel = (__bridge id<MTLComputePipelineState>) p.state;
    [impl_->encoder setComputePipelineState:impl_->kernel];
}

void Commands::bind(const Slice& s) {
    [impl_->encoder setBuffer:(__bridge id<MTLBuffer>) s.buffer offset:s.offset atIndex:buffer_index_++];
}

void Commands::bind(const Scratch& s) {
    [impl_->encoder setThreadgroupMemoryLength:(s.bytes + 15) / 16 * 16 atIndex:scratch_index_++];
}

void Commands::bind_bytes(const void* p, size_t n) {
    [impl_->encoder setBytes:p length:n atIndex:buffer_index_++];
}

void Commands::dispatch_groups(uint32_t x, uint32_t y, uint32_t threads) {
    impl_->check(threads);
    [impl_->encoder dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    impl_->measure();
}

void Commands::dispatch_groups_from(const Slice& counts, uint32_t threads) {
    impl_->check(threads);
    [impl_->encoder dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>) counts.buffer
                                      indirectBufferOffset:counts.offset
                                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    impl_->measure();
}

void Commands::dispatch_threads(uint32_t x, uint32_t y) {
    [impl_->encoder dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(x < 256 ? x : 256, 1, 1)];
    impl_->measure();
}

void Commands::barrier() {
    [impl_->encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Commands::commit() {
    if (impl_->committed)
        return;
    @autoreleasepool {
        impl_->device->used();
        [impl_->encoder endEncoding];
        impl_->encoder = nil;
        [impl_->buffer commit];
        impl_->committed = true;
    }
}

bool Commands::wait(std::string& err) {
    @autoreleasepool {
        commit();
        impl_->finish();
        if (!impl_->failure.empty())
            err = impl_->failure;
        return impl_->failure.empty();
    }
}

double Commands::gpu_ms() const {
    return impl_->measured_ms + impl_->buffer_ms();
}

} // namespace guild::metal
