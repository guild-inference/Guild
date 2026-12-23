// tests/core/tokenizer_gguf_test.cpp - Tokenizer::load_gguf against Tokenizer::load on the same small vocabulary: the
// directory form is what tools/guild_tokenizer.py writes and the golden tests cover, so equal ids mean an equal
// reading.
#include "guild/artifact/gguf_reader.hpp"
#include "guild/runtime/tokenizer.hpp"
#include "guild/server/json.hpp"
#include "../check.hpp"
#include "../metal/tiny_qwen35moe.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using guild::runtime::Tokenizer;

namespace {

/// The five files of a tokenizer directory, from the GGUF's metadata.
void write_directory(const guild::GgufFile& f, const fs::path& dir) {
    using guild::server::json::JsonValue;
    fs::create_directories(dir);
    const auto quoted = [](const std::string& s) { return JsonValue(s).dump(); };
    const auto tokens = f.string_array("tokenizer.ggml.tokens"), merges = f.string_array("tokenizer.ggml.merges");
    const auto types = f.int32_array("tokenizer.ggml.token_type");
    std::ofstream(dir / "tokenizer.json")
        << "{\"model\":\"gpt2\",\"pre\":\"qwen35\",\"vocab_size\":" << tokens.size()
        << ",\"n_merges\":" << merges.size()
        << ",\"special_ids\":{\"tokenizer.ggml.eos_token_id\":" << f.get("tokenizer.ggml.eos_token_id")->u << "}}";
    std::ofstream vocab(dir / "vocab.json"), list(dir / "merges.txt"), kinds(dir / "token_type.json");
    for (size_t i = 0; i < tokens.size(); ++i) {
        vocab << (i ? "," : "{") << quoted(tokens[i]) << ":" << i;
        kinds << (i ? "," : "[") << types[i];
    }
    vocab << "}";
    kinds << "]";
    for (const std::string& m : merges)
        list << m << "\n";
    std::ofstream(dir / "chat_template.jinja") << f.get("tokenizer.chat_template")->s;
}

void test(const fs::path& dir) {
    const std::string path = (dir / "tokenizer.gguf").string();
    {
        tiny::Writer w;
        w.str("general.architecture", "qwen35moe");
        tiny::write_tokenizer(w, 384);
        w.write(path);
    }
    const guild::GgufFile f(path);
    // the reader's own view keeps 64 elements of an array; the full one has them all, in order
    CHECK(f.get("tokenizer.ggml.tokens")->items.size() == 64 && f.string_array("tokenizer.ggml.tokens").size() == 384);
    CHECK(f.string_array("tokenizer.ggml.tokens")[383] == "<filler 383>");
    CHECK(f.string_array("general.architecture").empty() && f.string_array("no.such.key").empty());
    CHECK(f.int32_array("tokenizer.ggml.tokens").empty()); // strings are not integers

    write_directory(f, dir / "tokenizer");
    Tokenizer from_file, from_dir;
    std::string err;
    CHECK(from_dir.load((dir / "tokenizer").string(), err));
    CHECK(from_file.load_gguf(f, err) && err.empty());
    CHECK(from_file.vocab_size() == 384 && from_file.eos_token_ids() == from_dir.eos_token_ids());
    CHECK(from_file.eos_token_id() == tiny::kImEnd && from_file.chat_template().is_loaded());
    CHECK(from_file.chat_template().source() == tiny::kChatTemplate);
    for (const std::string& text :
         {std::string("the other thing in an onion"), std::string("  spaces\n\n\tand tabs  "),
          std::string("caf\xc3\xa9 \xf0\x9f\x98\x80 1234"),
          std::string("<|im_start|>user\nthe<|im_end|>\n<|endoftext|>"), std::string("<|im_star"), std::string()}) {
        for (const bool special : {false, true}) {
            std::vector<int32_t> a, b;
            CHECK(from_file.encode(text, a, special, err) == from_dir.encode(text, b, special, err));
            CHECK(a == b);
            if (!text.empty())
                CHECK(from_file.decode(a, false) == text);
        }
    }
    std::vector<int32_t> ids;
    CHECK(from_file.encode("the<|im_end|>", ids, true, err) && ids == std::vector<int32_t>({257, tiny::kImEnd}));

    // a chat template that is missing, or that Guild does not render, costs the chat format and nothing else
    for (const char* unknown : {"", "{% for m in messages %}{{ m.content }}{% endfor %}"}) {
        const std::string plain = (dir / "plain.gguf").string();
        tiny::Writer w;
        tiny::write_tokenizer(w, 384, unknown);
        w.write(plain);
        Tokenizer t;
        CHECK(t.load_gguf(guild::GgufFile(plain), err) && t.is_loaded() && !t.chat_template().is_loaded());
        CHECK(err.find("chat template") != std::string::npos);
        CHECK(t.encode("the<|im_end|>", ids, true, err) && ids == std::vector<int32_t>({257, tiny::kImEnd}));
        CHECK(t.eos_token_ids() == from_dir.eos_token_ids());
    }

    // files that carry something else are refused with the reason, and leave no half-loaded tokenizer
    const auto refused = [&](const char* name, auto&& fill, const char* part) {
        tiny::Writer w;
        fill(w);
        w.write((dir / name).string());
        Tokenizer t;
        std::string why;
        CHECK(!t.load_gguf(guild::GgufFile((dir / name).string()), why) && !t.is_loaded());
        if (why.find(part) == std::string::npos)
            std::fprintf(stderr, "%s: %s\n", name, why.c_str());
        CHECK(why.find(part) != std::string::npos);
    };
    const auto small = [](tiny::Writer& w, std::vector<std::string> tokens, std::vector<std::string> merges) {
        w.str("tokenizer.ggml.model", "gpt2");
        w.str("tokenizer.ggml.pre", "qwen35");
        w.i32s("tokenizer.ggml.token_type", std::vector<int32_t>(tokens.size(), 1));
        w.strs("tokenizer.ggml.tokens", tokens);
        w.strs("tokenizer.ggml.merges", merges);
        w.u32("tokenizer.ggml.eos_token_id", 0);
    };
    refused("none.gguf", [](tiny::Writer& w) { w.str("tokenizer.ggml.model", "none"); }, "expected 'gpt2'");
    refused(
        "rules.gguf", [](tiny::Writer& w) { tiny::write_tokenizer(w, 384, tiny::kChatTemplate, 263, "qwen2"); },
        "'qwen2'");
    refused("end.gguf", [](tiny::Writer& w) { tiny::write_tokenizer(w, 384, tiny::kChatTemplate, 384); }, "end token");
    refused("twice.gguf", [&](tiny::Writer& w) { small(w, {"a", "b", "a"}, {"a b"}); }, "duplicate token, id 2");
    refused("merge.gguf", [&](tiny::Writer& w) { small(w, {"a", "b", "ab"}, {"a b", "b a"}); }, "merge 1");
    refused("empty.gguf", [&](tiny::Writer& w) { small(w, {"a", "b"}, {}); }, "incomplete");
}

} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "guild-tokenizer-gguf-test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    test(dir); // which closes its files: Windows does not delete one that is open
    fs::remove_all(dir);
    std::printf("tokenizer_gguf_test PASS\n");
    return 0;
}
