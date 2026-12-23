// tests/metal/metal_tui_test.cpp - the terminal interface on the Metal engine, driven by its script mode on a small
// random model.  Exit 77: no GPU the engine runs on.
#include "guild/cli/tui.hpp"
#include "guild/metal/device.hpp"
#include "guild/models/registry.hpp"
#include "guild/models/store.hpp"
#include "../check.hpp"
#include "temp_dir.hpp"
#include "tiny_qwen35moe.hpp"

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace guild;

namespace {

/// The screen after the scripted keys and prompts.
std::string screen(const std::string& model, const std::string& data_dir, std::vector<std::string> script,
                   int max_tokens = 8) {
    cli::TuiOptions o;
    o.initial_model = model;
    o.data_dir = data_dir;
    o.override_cols = 160;
    o.override_rows = 40;
    o.max_tokens = max_tokens;
    o.dump_screen_on_exit = true;
    o.script_commands = std::move(script);
    std::ostringstream out;
    std::streambuf* terminal = std::cout.rdbuf(out.rdbuf());
    const int status = cli::run_tui(o);
    std::cout.rdbuf(terminal);
    CHECK(status == 0);
    return out.str();
}

void shows(const std::string& frame, const std::string& text) {
    if (frame.find(text) == std::string::npos)
        std::fprintf(stderr, "no '%s' in:\n%s\n", text.c_str(), frame.c_str());
    CHECK(frame.find(text) != std::string::npos);
}

} // namespace

int main() {
    metal::DeviceInfo info;
    std::string reason;
    if (!metal::describe_device(info, reason)) {
        std::fprintf(stderr, "metal_tui_test skipped: %s\n", reason.c_str());
        return 77;
    }
    static const TempDir dir("metal-tui");
    const std::string path = (dir.path() / "tiny.gguf").string(), data = (dir.path() / "store").string();
    tiny::write_model(path, tiny::Config{});

    // a file is run as it is, under its own geometry
    const std::string answered = screen(path, data, {"the other"});
    shows(answered, "[Native] | Arch: qwen35moe");
    shows(answered, "Completed: ");

    // a catalog name runs the weights the store has for it
    models::StoreOptions store_options;
    store_options.custom_data_dir = data;
    models::ModelStore store(store_options);
    CHECK(store.init());
    auto ornith = models::ModelRegistry::instance().find_builtin("ornith:35b");
    CHECK(ornith.has_value() && !ornith->files.empty());
    ornith->files[0].local_path = path;
    CHECK(store.save_manifest(*ornith));
    shows(screen("ornith:35b", data, {"the other"}), "Model: ornith:35b [Native]");

    // clearing the conversation in the middle of an answer ends the answer; it used to wait for itself
    shows(screen(path, data, {"the other", "WAIT:30", "/clear"}, 3000), "state cleared");

    // a request the engine refuses says why
    std::string word = "the ", long_prompt;
    while (long_prompt.size() < 5000 * word.size())
        long_prompt += word;
    shows(screen(path, data, {long_prompt}), "does not fit the context");

    std::printf("metal_tui_test PASS\n");
    return 0;
}
