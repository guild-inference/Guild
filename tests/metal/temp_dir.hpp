// tests/metal/temp_dir.hpp - a directory for one run of a test, under the system's temporary one.
#pragma once

#include <filesystem>
#include <string>
#include <system_error>
#include <unistd.h>

/// Goes away with the process, models and all.  To be declared static: a failed CHECK calls std::exit, which destroys
/// static objects and no others.
class TempDir {
public:
    explicit TempDir(const std::string& name)
        : path_(std::filesystem::temp_directory_path() / ("guild-" + name + "-" + std::to_string(getpid()))) {
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const {
        return path_;
    }

private:
    std::filesystem::path path_;
};
