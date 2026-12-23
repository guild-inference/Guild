#pragma once

// Thread affinity where the system has none to offer.  macOS places threads itself and has no call that pins one to a
// CPU, so every request reports ENOTSUP and the pool runs unpinned.
#include <cerrno>
#include <vector>

namespace guild::kernels::cpu::detail {

inline int get_thread_affinity(std::vector<unsigned long>&, std::vector<int>* = nullptr) {
    return ENOTSUP;
}
inline int set_thread_affinity(const std::vector<unsigned long>&) {
    return ENOTSUP;
}
inline int pin_thread_to_cpu(int) {
    return ENOTSUP;
}

} // namespace guild::kernels::cpu::detail
