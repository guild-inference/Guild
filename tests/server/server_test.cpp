#include "guild/server/engine.hpp"
#include "guild/server/json.hpp"
#include "guild/server/openai.hpp"
#include "guild/server/server.hpp"

#include <arpa/inet.h>
#include "../check.hpp"
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

class FailingEngine final : public guild::server::MockInferenceEngine {
public:
    enum Mode {
        ReturnFalse,
        Throw,
        FalseSuccess
    };
    FailingEngine(Mode mode, bool partial) : mode_(mode), partial_(partial) {
    }
    bool generate(const guild::server::InferenceRequest&, guild::server::GenerationResult& r) override {
        return fail(r);
    }
    bool generate_stream(const guild::server::InferenceRequest&, guild::server::StreamCallback cb,
                         guild::server::GenerationResult& r) override {
        if (partial_ && cb)
            cb({123, "checked prefix", false});
        return fail(r);
    }

private:
    bool fail(guild::server::GenerationResult& r) {
        if (mode_ == Throw)
            throw std::runtime_error("injected inference failure");
        r.text = "must not become a completion";
        r.completion_tokens = 1;
        r.error_message = "injected inference failure";
        if (mode_ == FalseSuccess) {
            r.finish_reason = "error";
            return true;
        }
        return false;
    }
    Mode mode_;
    bool partial_;
};

struct HttpResponseData {
    int status_code = 0;
    std::string status_message;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

HttpResponseData send_http_request(int port, const std::string& method, const std::string& path,
                                   const std::string& body = "",
                                   const std::vector<std::pair<std::string, std::string>>& extra_headers = {}) {
    HttpResponseData res;
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) {
        return res;
    }

    struct timeval tv {};
    tv.tv_sec = 10;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(sock);
        return res;
    }

    std::string raw_req = method + " " + path + " HTTP/1.1\r\n";
    raw_req += "Host: 127.0.0.1:" + std::to_string(port) + "\r\n";
    raw_req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    raw_req += "Connection: close\r\n";
    for (const auto& h : extra_headers) {
        raw_req += h.first + ": " + h.second + "\r\n";
    }
    raw_req += "\r\n";
    raw_req += body;

    send(sock, raw_req.data(), raw_req.size(), 0);

    std::string raw_resp;
    char buf[4096];
    while (true) {
        ssize_t n = recv(sock, buf, sizeof(buf), 0);
        if (n <= 0)
            break;
        raw_resp.append(buf, static_cast<size_t>(n));
    }
    close(sock);

    size_t header_end = raw_resp.find("\r\n\r\n");
    if (header_end == std::string::npos)
        return res;

    std::string header_part = raw_resp.substr(0, header_end);
    res.body = raw_resp.substr(header_end + 4);

    size_t line_end = header_part.find("\r\n");
    if (line_end != std::string::npos) {
        std::string status_line = header_part.substr(0, line_end);
        size_t s1 = status_line.find(' ');
        if (s1 != std::string::npos) {
            size_t s2 = status_line.find(' ', s1 + 1);
            std::string code_str =
                status_line.substr(s1 + 1, s2 == std::string::npos ? std::string::npos : s2 - s1 - 1);
            res.status_code = std::atoi(code_str.c_str());
            if (s2 != std::string::npos) {
                res.status_message = status_line.substr(s2 + 1);
            }
        }
    }

    return res;
}

} // namespace

int main() {
    signal(SIGPIPE, SIG_IGN);
    std::cout << "[server_test] Starting native HTTP server test suite...\n";

    auto mock_engine = std::make_shared<guild::server::MockInferenceEngine>("Qwen3.8-Flash-Next", 262144,
                                                                            "Hello from the native Guild engine!");

    guild::server::ServerOptions opts;
    opts.host = "127.0.0.1";
    opts.port = 0; // Ephemeral port
    opts.quiet = true;

    auto server = std::make_unique<guild::server::Server>(mock_engine, opts);
    bool started = server->start();
    CHECK(started && "Server failed to start on ephemeral port");
    (void) started;

    int port = server->bound_port();
    CHECK(port > 0 && "Bound port must be > 0");
    std::cout << "[server_test] Server listening on ephemeral port " << port << "\n";

    // ------------------------------------------------------------------------
    // Test 1: GET /health returns 200
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 1: GET /health\n";
        auto resp = send_http_request(port, "GET", "/health");
        CHECK(resp.status_code == 200);

        guild::server::json::JsonValue root;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(resp.body, root, err));
        CHECK(root.is_object());
        CHECK(root["status"].as_string() == "ok");
        CHECK(root["model"].as_string() == "Qwen3.8-Flash-Next");
        CHECK(root["max_context"].as_int() == 262144);
        std::cout << "  -> PASSED (status: 200, status=ok)\n";
    }

    // ------------------------------------------------------------------------
    // Test 2: GET /v1/models returns current model
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 2: GET /v1/models\n";
        auto resp = send_http_request(port, "GET", "/v1/models");
        CHECK(resp.status_code == 200);

        guild::server::json::JsonValue root;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(resp.body, root, err));
        CHECK(root.is_object());
        CHECK(root["object"].as_string() == "list");
        CHECK(root["data"].is_array());
        CHECK(root["data"].size() >= 1);
        CHECK(root["data"][0]["id"].as_string() == "Qwen3.8-Flash-Next");
        std::cout << "  -> PASSED (status: 200, model found)\n";
    }

    // ------------------------------------------------------------------------
    // Test 3: POST /v1/chat/completions non-stream
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 3: POST /v1/chat/completions non-stream\n";
        std::string req_json = "{\"model\":\"Qwen3.8-Flash-Next\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]"
                               ",\"temperature\":0.7,\"stream\":false}";
        auto resp =
            send_http_request(port, "POST", "/v1/chat/completions", req_json, {{"Content-Type", "application/json"}});
        CHECK(resp.status_code == 200);

        guild::server::json::JsonValue root;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(resp.body, root, err));
        CHECK(root.is_object());
        CHECK(root["object"].as_string() == "chat.completion");
        CHECK(root["choices"].is_array());
        CHECK(root["choices"].size() >= 1);
        CHECK(root["choices"][0]["message"]["role"].as_string() == "assistant");
        CHECK(!root["choices"][0]["message"]["content"].as_string().empty());
        CHECK(root["choices"][0]["finish_reason"].as_string() == "stop");
        CHECK(root["usage"]["prompt_tokens"].as_int() > 0);
        CHECK(root["usage"]["completion_tokens"].as_int() > 0);
        std::cout << "  -> PASSED (status: 200, valid choices, usage reported)\n";
    }

    // ------------------------------------------------------------------------
    // Test 4: POST /v1/chat/completions streaming SSE
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 4: POST /v1/chat/completions streaming SSE\n";
        std::string req_json = "{\"model\":\"Qwen3.8-Flash-Next\",\"messages\":[{\"role\":\"user\",\"content\":\"Tell "
                               "me a joke\"}],\"stream\":true}";
        auto resp =
            send_http_request(port, "POST", "/v1/chat/completions", req_json, {{"Content-Type", "application/json"}});
        CHECK(resp.status_code == 200);
        CHECK(resp.body.find("data: ") != std::string::npos);
        CHECK(resp.body.find("chat.completion.chunk") != std::string::npos);
        CHECK(resp.body.find("data: [DONE]") != std::string::npos);
        std::cout << "  -> PASSED (status: 200, received SSE chunks and [DONE])\n";
    }

    // ------------------------------------------------------------------------
    // Test 5: Malformed JSON returns 400
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 5: Malformed JSON returns 400\n";
        std::string req_json = "{\"model\": \"invalid json ... missing brace";
        auto resp =
            send_http_request(port, "POST", "/v1/chat/completions", req_json, {{"Content-Type", "application/json"}});
        CHECK(resp.status_code == 400);

        guild::server::json::JsonValue root;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(resp.body, root, err));
        CHECK(root.is_object());
        CHECK(root["error"].is_object());
        CHECK(root["error"]["type"].as_string() == "invalid_request_error");
        CHECK(root["error"]["code"].as_string() == "parse_error");
        std::cout << "  -> PASSED (status: 400, structured parse_error)\n";
    }

    // ------------------------------------------------------------------------
    // Test 6: Unsupported parameters return structured 400
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 6: Unsupported parameters return structured 400\n";
        std::string req_json = "{\"model\":\"Qwen3.8-Flash-Next\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]"
                               ",\"unknown_experimental_feature\":true}";
        auto resp =
            send_http_request(port, "POST", "/v1/chat/completions", req_json, {{"Content-Type", "application/json"}});
        CHECK(resp.status_code == 400);

        guild::server::json::JsonValue root;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(resp.body, root, err));
        CHECK(root.is_object());
        CHECK(root["error"].is_object());
        CHECK(root["error"]["type"].as_string() == "invalid_request_error");
        CHECK(root["error"]["code"].as_string() == "unsupported_parameter");
        CHECK(root["error"]["param"].as_string() == "unknown_experimental_feature");
        std::cout << "  -> PASSED (status: 400, unsupported_parameter reported)\n";
    }

    // ------------------------------------------------------------------------
    // Test 7: Concurrent requests behave correctly
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 7: Concurrent requests\n";
        const int num_clients = 6;
        std::vector<std::thread> threads;
        std::vector<int> status_codes(num_clients, 0);

        for (int i = 0; i < num_clients; ++i) {
            threads.emplace_back([port, i, &status_codes]() {
                std::string req_json = "{\"model\":\"Qwen3.8-Flash-Next\",\"messages\":[{\"role\":\"user\",\"content\":"
                                       "\"Concurrent test\"}]}";
                auto resp = send_http_request(port, "POST", "/v1/chat/completions", req_json,
                                              {{"Content-Type", "application/json"}});
                status_codes[i] = resp.status_code;
            });
        }

        for (auto& t : threads) {
            t.join();
        }

        for (int i = 0; i < num_clients; ++i) {
            CHECK(status_codes[i] == 200);
        }
        std::cout << "  -> PASSED (6 concurrent requests succeeded with 200)\n";
    }

    // ------------------------------------------------------------------------
    // Test 8: Client disconnect during stream does not crash server
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 8: Client disconnect during stream\n";
        // Configure artificial delay to ensure request is streaming when client drops
        mock_engine->set_delay_ms(10);

        int sock = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(sock >= 0);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

        CHECK(connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

        std::string req = "POST /v1/chat/completions HTTP/1.1\r\n"
                          "Host: 127.0.0.1:" +
                          std::to_string(port) +
                          "\r\n"
                          "Content-Type: application/json\r\n"
                          "Content-Length: 95\r\n"
                          "Connection: close\r\n\r\n"
                          "{\"model\":\"Qwen3.8-Flash-Next\",\"messages\":[{\"role\":\"user\",\"content\":\"Long "
                          "stream\"}],\"stream\":true}";

        send(sock, req.data(), req.size(), 0);

        // Read only first chunk
        char buf[128];
        recv(sock, buf, sizeof(buf), 0);

        // Disconnect abruptly
        close(sock);

        // Reset delay
        mock_engine->set_delay_ms(0);

        // Wait a moment for server worker to handle EPIPE
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        // Verify server is alive and functioning normally
        auto health_resp = send_http_request(port, "GET", "/health");
        CHECK(health_resp.status_code == 200);
        std::cout << "  -> PASSED (client disconnect handled cleanly, server healthy)\n";
    }

    // ------------------------------------------------------------------------
    // Test 9: Clean SIGINT / stop shutdown
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 9: Clean stop shutdown\n";
        CHECK(server->is_running());
        server->stop();
        CHECK(!server->is_running());

        // Connect attempt should fail
        auto resp = send_http_request(port, "GET", "/health");
        CHECK(resp.status_code == 0 && "Connection should fail after server.stop()");
        std::cout << "  -> PASSED (server stopped cleanly, socket closed)\n";
    }

    // ------------------------------------------------------------------------
    // Test 10: Port-already-in-use fails cleanly
    // ------------------------------------------------------------------------
    {
        std::cout << "[server_test] Test 10: Port-already-in-use fails cleanly\n";

        // Bind a dummy socket
        int blocker_fd = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(blocker_fd >= 0);
        int opt = 1;
        setsockopt(blocker_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0; // ephemeral
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(bind(blocker_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        CHECK(listen(blocker_fd, 1) == 0);

        socklen_t len = sizeof(addr);
        getsockname(blocker_fd, reinterpret_cast<sockaddr*>(&addr), &len);
        int blocked_port = ntohs(addr.sin_port);

        guild::server::ServerOptions bad_opts;
        bad_opts.host = "127.0.0.1";
        bad_opts.port = blocked_port;
        bad_opts.quiet = true;

        guild::server::Server conflict_server(mock_engine, bad_opts);
        bool started_conflict = conflict_server.start();
        CHECK(!started_conflict && "Server.start() must return false when port is occupied");
        (void) started_conflict;
        CHECK(!conflict_server.is_running());

        close(blocker_fd);
        std::cout << "  -> PASSED (port conflict detected and refused without crashing)\n";
    }

    // Both endpoint families must handle false returns, exceptions, and an
    // inconsistent engine reporting true with finish_reason=error.
    for (auto mode : {FailingEngine::ReturnFalse, FailingEngine::Throw, FailingEngine::FalseSuccess}) {
        for (bool partial : {false, true}) {
            auto failing = std::make_shared<FailingEngine>(mode, partial);
            guild::server::Server failing_server(failing, opts);
            CHECK(failing_server.start());
            for (bool chat : {false, true}) {
                for (bool stream : {false, true}) {
                    const std::string path = chat ? "/v1/chat/completions" : "/v1/completions";
                    const std::string body =
                        std::string(chat ? "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                                         : "{\"prompt\":\"Hi\",") +
                        "\"stream\":" + (stream ? "true}" : "false}");
                    auto resp = send_http_request(failing_server.bound_port(), "POST", path, body);
                    CHECK(resp.status_code == (stream && partial ? 200 : 500));
                    CHECK(resp.body.find("injected inference failure") != std::string::npos);
                    CHECK(resp.body.find("inference_failed") != std::string::npos);
                    CHECK(resp.body.find("data: [DONE]") == std::string::npos);
                    CHECK(resp.body.find("\"finish_reason\":\"stop\"") == std::string::npos);
                    CHECK(resp.body.find("must not become a completion") == std::string::npos);
                    if (!stream || !partial) {
                        guild::server::json::JsonValue root;
                        std::string err;
                        CHECK(guild::server::json::JsonValue::parse(resp.body, root, err));
                        CHECK(root["error"]["code"].as_string() == "inference_failed");
                        CHECK(!root.contains("choices"));
                    } else {
                        // SSE joins all data: lines of one event with newlines.
                        const size_t begin = resp.body.find("data: {\n");
                        CHECK(begin != std::string::npos);
                        std::istringstream lines(resp.body.substr(begin));
                        std::string line, payload;
                        while (std::getline(lines, line) && !line.empty()) {
                            CHECK(line.rfind("data: ", 0) == 0);
                            payload += line.substr(6) + '\n';
                        }
                        guild::server::json::JsonValue root;
                        std::string err;
                        CHECK(guild::server::json::JsonValue::parse(payload, root, err));
                        CHECK(root["error"]["code"].as_string() == "inference_failed");
                    }
                }
            }
            CHECK(failing_server.telemetry().snapshot().active_requests == 0);
            CHECK(failing_server.telemetry().snapshot().completed_requests == 4);
            failing_server.stop();
        }
    }

    // -------------------------------------------------------------------------
    // Test 11: Stop before start and after failed socket initialization
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 11: Stop before start and after failed initialization\n";
    {
        guild::server::Server unstarted_server(mock_engine, opts);
        unstarted_server.stop();
        unstarted_server.stop();
        CHECK(!unstarted_server.is_running());

        guild::server::ServerOptions invalid_opts = opts;
        invalid_opts.host = "not-an-ipv4-address";
        guild::server::Server invalid_server(mock_engine, invalid_opts);
        CHECK(!invalid_server.start());
        CHECK(!invalid_server.is_running());
        invalid_server.stop();
        invalid_server.stop();
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 12: Repeated start/stop cycles on the same Server instance
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 12: Repeated start/stop cycles on a single Server\n";
    {
        guild::server::Server cycle_server(mock_engine, opts);
        for (int cycle = 0; cycle < 5; ++cycle) {
            CHECK(cycle_server.start());
            CHECK(cycle_server.is_running());
            const int cport = cycle_server.bound_port();
            CHECK(cport > 0);
            auto resp = send_http_request(cport, "GET", "/health");
            CHECK(resp.status_code == 200);
            cycle_server.stop();
            CHECK(!cycle_server.is_running());
            cycle_server.stop(); // idempotent repeat stop
        }
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 13: Concurrent stop() calls and prompt wake-up during listener wait
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 13: Concurrent stop() calls & prompt listener wake-up\n";
    {
        for (int iter = 0; iter < 15; ++iter) {
            guild::server::Server race_server(mock_engine, opts);
            CHECK(race_server.start());
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> stoppers;
            for (int t = 0; t < 4; ++t) {
                stoppers.emplace_back([&race_server]() {
                    race_server.stop();
                    CHECK(!race_server.is_running());
                });
            }
            for (auto& th : stoppers) {
                th.join();
            }
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            CHECK(elapsed_ms < 500);
            CHECK(!race_server.is_running());
        }
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 14: Stop with active idle clients (must not block on 30s SO_RCVTIMEO)
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 14: Stop with active connected clients blocked in recv()\n";
    {
        guild::server::Server active_server(mock_engine, opts);
        CHECK(active_server.start());
        const int aport = active_server.bound_port();

        std::vector<int> idle_fds;
        for (int i = 0; i < 6; ++i) {
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            CHECK(fd >= 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(aport));
            inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            CHECK(connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
            // Send partial header (no \r\n\r\n) so worker enters handle_client and blocks in recv()
            const char partial_req[] = "GET /health HTTP/1.1\r\nHost: localhost";
            (void) send(fd, partial_req, sizeof(partial_req) - 1, MSG_NOSIGNAL);
            idle_fds.push_back(fd);
        }

        // Wait until at least one worker has accepted and started reading
        auto resp_check = std::chrono::steady_clock::now();
        (void) resp_check;
        const auto stop_t0 = std::chrono::steady_clock::now();
        active_server.stop();
        const auto stop_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - stop_t0).count();
        for (int fd : idle_fds) {
            close(fd);
        }
        // Without shutdown(fd, SHUT_RDWR) on active clients, stop() would block for 30,000 ms (SO_RCVTIMEO).
        CHECK(stop_ms < 2000);
        CHECK(!active_server.is_running());
        std::cout << "  -> PASSED (stopped in " << stop_ms << " ms with 6 half-open/queued clients)\n";
    }

    // -------------------------------------------------------------------------
    // Test 15: Stop while clients are actively connecting and requesting
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 15: Stop while clients connect concurrently (TSan stress)\n";
    {
        for (int round = 0; round < 10; ++round) {
            guild::server::Server stress_server(mock_engine, opts);
            CHECK(stress_server.start());
            const int sport = stress_server.bound_port();
            std::atomic<bool> keep_connecting{true};

            std::vector<std::thread> clients;
            for (int c = 0; c < 4; ++c) {
                clients.emplace_back([sport, &keep_connecting]() {
                    while (keep_connecting.load(std::memory_order_relaxed)) {
                        int fd = socket(AF_INET, SOCK_STREAM, 0);
                        if (fd < 0)
                            continue;
                        sockaddr_in addr{};
                        addr.sin_family = AF_INET;
                        addr.sin_port = htons(static_cast<uint16_t>(sport));
                        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
                        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                            const char req[] = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
                            (void) send(fd, req, sizeof(req) - 1, MSG_NOSIGNAL);
                        }
                        close(fd);
                    }
                });
            }

            std::thread stopper([&stress_server, &keep_connecting]() {
                stress_server.stop();
                keep_connecting.store(false, std::memory_order_relaxed);
            });
            stopper.join();
            for (auto& c : clients) {
                c.join();
            }
            CHECK(!stress_server.is_running());
        }
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 16: Reasoning separation (<think>...</think>), reasoning_effort & usage details
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 16: OpenAI reasoning_content separation (non-stream & SSE stream)\n";
    {
        auto think_engine = std::make_shared<guild::server::MockInferenceEngine>(
            "Qwen3.8-Flash-Next", 262144,
            "<think>\nLet me analyze the user's question carefully.\nStep 1: check parity.\n</think>\n\nThe final "
            "verified answer is 42.");
        guild::server::Server think_server(think_engine, opts);
        CHECK(think_server.start());
        const int tport = think_server.bound_port();

        // Non-streaming request with reasoning_effort
        std::string req_body = R"({
            "model": "Qwen3.8-Flash-Next",
            "messages": [{"role": "user", "content": "What is the answer?"}],
            "reasoning_effort": "low",
            "stream": false
        })";
        auto resp =
            send_http_request(tport, "POST", "/v1/chat/completions", req_body, {{"Content-Type", "application/json"}});
        CHECK(resp.status_code == 200);

        guild::server::json::JsonValue root;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(resp.body, root, err));
        const auto& msg = root["choices"][0]["message"];
        CHECK(msg["role"].as_string() == "assistant");
        CHECK(msg["reasoning_content"].as_string() ==
              "Let me analyze the user's question carefully.\nStep 1: check parity.");
        CHECK(msg["content"].as_string() == "The final verified answer is 42.");
        CHECK(root["choices"][0]["finish_reason"].as_string() == "stop");
        CHECK(root["usage"]["completion_tokens_details"]["reasoning_tokens"].as_int() > 0);
        CHECK(think_engine->last_prompt().find("Reasoning effort is set to low.") != std::string::npos);

        // Streaming SSE request: verify reasoning_content deltas and content deltas never leak <think> or </think>
        std::string stream_body = R"({
            "model": "Qwen3.8-Flash-Next",
            "messages": [{"role": "user", "content": "What is the answer?"}],
            "stream": true
        })";
        auto sresp = send_http_request(tport, "POST", "/v1/chat/completions", stream_body,
                                       {{"Content-Type", "application/json"}});
        CHECK(sresp.status_code == 200);
        CHECK(sresp.body.find("<think>") == std::string::npos);
        CHECK(sresp.body.find("</think>") == std::string::npos);
        CHECK(sresp.body.find("\"reasoning_content\":") != std::string::npos);
        CHECK(sresp.body.find("\"reasoning_tokens\":") != std::string::npos);

        std::string streamed_reasoning, streamed_content;
        std::istringstream sse_lines(sresp.body);
        std::string sline;
        while (std::getline(sse_lines, sline)) {
            if (!sline.empty() && sline.back() == '\r')
                sline.pop_back();
            if (sline.rfind("data: {", 0) == 0) {
                guild::server::json::JsonValue chunk;
                if (guild::server::json::JsonValue::parse(sline.substr(6), chunk, err) && chunk["choices"].size() > 0) {
                    const auto& delta = chunk["choices"][0]["delta"];
                    if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
                        streamed_reasoning += delta["reasoning_content"].as_string();
                    }
                    if (delta.contains("content") && delta["content"].is_string()) {
                        streamed_content += delta["content"].as_string();
                    }
                }
            }
        }
        CHECK(streamed_reasoning == "Let me analyze the user's question carefully.\nStep 1: check parity.\n");
        CHECK(streamed_content == "The final verified answer is 42.");

        think_server.stop();
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 17: Tool registration, XML tool_call parsing, schema typing & streaming tool_calls
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 17: OpenAI tool registration and tool_calls (non-stream & SSE stream)\n";
    {
        auto tool_engine = std::make_shared<guild::server::MockInferenceEngine>(
            "Qwen3.8-Flash-Next", 262144,
            "<think>\nThe user asked for weather in San Francisco for 3 days. Calling get_weather.\n</think>\n\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=location>\n"
            "San Francisco, CA\n"
            "</parameter>\n"
            "<parameter=days>\n"
            "3\n"
            "</parameter>\n"
            "<parameter=include_forecast>\n"
            "true\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>");
        guild::server::Server tool_server(tool_engine, opts);
        CHECK(tool_server.start());
        const int tport = tool_server.bound_port();

        std::string tool_req = R"({
            "model": "Qwen3.8-Flash-Next",
            "messages": [{"role": "user", "content": "What is the 3-day weather forecast in San Francisco?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather forecast for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {"type": "string"},
                                "days": {"type": "integer"},
                                "include_forecast": {"type": "boolean"}
                            },
                            "required": ["location"]
                        }
                    }
                }
            ],
            "tool_choice": "auto",
            "stream": false
        })";

        auto resp =
            send_http_request(tport, "POST", "/v1/chat/completions", tool_req, {{"Content-Type", "application/json"}});
        CHECK(resp.status_code == 200);

        // Verify <tools> block was injected into the engine prompt
        const std::string rendered_prompt = tool_engine->last_prompt();
        CHECK(rendered_prompt.find("<tools>") != std::string::npos);
        CHECK(rendered_prompt.find("\"name\":\"get_weather\"") != std::string::npos);

        guild::server::json::JsonValue root;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(resp.body, root, err));
        CHECK(root["choices"][0]["finish_reason"].as_string() == "tool_calls");

        const auto& msg = root["choices"][0]["message"];
        CHECK(msg["content"].is_null());
        CHECK(msg["reasoning_content"].as_string() ==
              "The user asked for weather in San Francisco for 3 days. Calling get_weather.");
        CHECK(msg["tool_calls"].is_array());
        CHECK(msg["tool_calls"].size() == 1);
        CHECK(msg["tool_calls"][0]["id"].as_string().rfind("call_", 0) == 0);
        CHECK(msg["tool_calls"][0]["type"].as_string() == "function");
        CHECK(msg["tool_calls"][0]["function"]["name"].as_string() == "get_weather");

        guild::server::json::JsonValue parsed_args;
        CHECK(guild::server::json::JsonValue::parse(msg["tool_calls"][0]["function"]["arguments"].as_string(),
                                                    parsed_args, err));
        CHECK(parsed_args["location"].as_string() == "San Francisco, CA");
        CHECK(parsed_args["days"].as_int() == 3);
        CHECK(parsed_args["include_forecast"].as_bool() == true);

        // Streaming SSE tool_calls test
        std::string stream_tool_req = R"({
            "model": "Qwen3.8-Flash-Next",
            "messages": [{"role": "user", "content": "What is the 3-day weather forecast in San Francisco?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather forecast for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {"type": "string"},
                                "days": {"type": "integer"},
                                "include_forecast": {"type": "boolean"}
                            }
                        }
                    }
                }
            ],
            "stream": true
        })";
        auto sresp = send_http_request(tport, "POST", "/v1/chat/completions", stream_tool_req,
                                       {{"Content-Type", "application/json"}});
        CHECK(sresp.status_code == 200);
        CHECK(sresp.body.find("\"tool_calls\":[{\"index\":0,\"id\":\"call_") != std::string::npos);
        CHECK(sresp.body.find("\"name\":\"get_weather\"") != std::string::npos);
        CHECK(sresp.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);

        // Reconstruct streamed tool call arguments from SSE chunks
        std::string streamed_args;
        std::istringstream sse_stream(sresp.body);
        std::string line;
        while (std::getline(sse_stream, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (line.rfind("data: {", 0) == 0) {
                guild::server::json::JsonValue chunk;
                if (guild::server::json::JsonValue::parse(line.substr(6), chunk, err) && chunk["choices"].size() > 0) {
                    const auto& delta = chunk["choices"][0]["delta"];
                    if (delta.contains("tool_calls") && delta["tool_calls"].is_array() &&
                        delta["tool_calls"].size() > 0) {
                        const auto& fn = delta["tool_calls"][0]["function"];
                        if (fn.contains("arguments") && fn["arguments"].is_string()) {
                            streamed_args += fn["arguments"].as_string();
                        }
                    }
                }
            }
        }
        guild::server::json::JsonValue reconstructed_args;
        CHECK(guild::server::json::JsonValue::parse(streamed_args, reconstructed_args, err));
        CHECK(reconstructed_args["location"].as_string() == "San Francisco, CA");
        CHECK(reconstructed_args["days"].as_int() == 3);
        CHECK(reconstructed_args["include_forecast"].as_bool() == true);

        tool_server.stop();
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 18: Multi-turn conversation with assistant tool_calls & role:"tool" responses
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 18: Multi-turn assistant tool_calls & tool response ordering\n";
    {
        auto multi_engine = std::make_shared<guild::server::MockInferenceEngine>(
            "Qwen3.8-Flash-Next", 262144, "<think>\nBoth tool results arrived.\n</think>\n\nSF is 18C and NYC is 22C.");
        guild::server::Server multi_server(multi_engine, opts);
        CHECK(multi_server.start());
        const int mport = multi_server.bound_port();

        std::string followup_req = R"({
            "model": "Qwen3.8-Flash-Next",
            "messages": [
                {"role": "user", "content": "Compare weather in SF and NYC"},
                {
                    "role": "assistant",
                    "content": null,
                    "reasoning_content": "Calling get_weather for SF and NYC.",
                    "tool_calls": [
                        {
                            "id": "call_sf_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"location\":\"SF\"}"}
                        },
                        {
                            "id": "call_nyc_2",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"location\":\"NYC\"}"}
                        }
                    ]
                },
                {"role": "tool", "tool_call_id": "call_nyc_2", "content": "{\"temp_c\": 22}"},
                {"role": "tool", "tool_call_id": "call_sf_1", "content": "{\"temp_c\": 18}"}
            ]
        })";

        auto resp = send_http_request(mport, "POST", "/v1/chat/completions", followup_req,
                                      {{"Content-Type", "application/json"}});
        CHECK(resp.status_code == 200);

        const std::string prompt = multi_engine->last_prompt();
        CHECK(prompt.find("<function=get_weather>\n<parameter=location>\nSF\n</parameter>\n</function>") !=
              std::string::npos);
        CHECK(prompt.find("<tool_response>\n{\"temp_c\": 18}\n</tool_response>") != std::string::npos);
        CHECK(prompt.find("<tool_response>\n{\"temp_c\": 22}\n</tool_response>") != std::string::npos);
        // Verify tool responses were ordered to match [call_sf_1, call_nyc_2]
        CHECK(prompt.find("{\"temp_c\": 18}") < prompt.find("{\"temp_c\": 22}"));

        multi_server.stop();
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 19: OpenAI Responses API (POST /v1/responses) & GET /v1/models/{id}
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 19: POST /v1/responses and GET /v1/models/{id}\n";
    {
        auto resp_engine = std::make_shared<guild::server::MockInferenceEngine>(
            "Qwen3.8-Flash-Next", 262144,
            "<think>\nChecking status via tool.\n</think>\n\n"
            "<tool_call>\n<function=check_host>\n<parameter=host>\n192.168.4.22\n</parameter>\n</function>\n</"
            "tool_call>");
        guild::server::Server resp_server(resp_engine, opts);
        CHECK(resp_server.start());
        const int rport = resp_server.bound_port();

        // Single model lookup
        auto m_ok = send_http_request(rport, "GET", "/v1/models/Qwen3.8-Flash-Next");
        CHECK(m_ok.status_code == 200);
        auto m_404 = send_http_request(rport, "GET", "/v1/models/unknown-model");
        CHECK(m_404.status_code == 404);

        // Responses API with reasoning + function_call output
        std::string r_body = R"({
            "model": "Qwen3.8-Flash-Next",
            "instructions": "You are a systems assistant.",
            "input": "Check host 192.168.4.22",
            "reasoning": {"effort": "high"},
            "tools": [
                {
                    "type": "function",
                    "name": "check_host",
                    "description": "Check a host IP",
                    "parameters": {
                        "type": "object",
                        "properties": {"host": {"type": "string"}}
                    }
                }
            ]
        })";
        auto r_resp = send_http_request(rport, "POST", "/v1/responses", r_body, {{"Content-Type", "application/json"}});
        CHECK(r_resp.status_code == 200);

        guild::server::json::JsonValue root;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(r_resp.body, root, err));
        CHECK(root["object"].as_string() == "response");
        CHECK(root["status"].as_string() == "completed");
        CHECK(root["output"].is_array());
        CHECK(root["output"].size() == 2);
        CHECK(root["output"][0]["type"].as_string() == "reasoning");
        CHECK(root["output"][0]["content"][0]["text"].as_string() == "Checking status via tool.");
        CHECK(root["output"][1]["type"].as_string() == "function_call");
        CHECK(root["output"][1]["name"].as_string() == "check_host");
        CHECK(root["output"][1]["arguments"].as_string() == "{\"host\":\"192.168.4.22\"}");

        resp_server.stop();
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 20: KV Prefix Cache telemetry (cached_tokens) & automatic reasoning restoration
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 20: Multi-turn KV prefix cache & reasoning restoration\n";
    {
        auto kv_engine = std::make_shared<guild::server::MockInferenceEngine>(
            "Qwen3.8-Flash-Next", 262144,
            "<think>\nNeed to call get_temp.\n</think>\n\n"
            "<tool_call>\n<function=get_temp>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>");
        guild::server::Server kv_server(kv_engine, opts);
        CHECK(kv_server.start());
        const int kport = kv_server.bound_port();

        std::string turn1_req = R"({
            "model": "Qwen3.8-Flash-Next",
            "messages": [{"role": "user", "content": "Temperature in Tokyo \ud83c\udf21\ufe0f?"}],
            "tools": [{"type": "function", "function": {"name": "get_temp", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        })";
        auto r1 =
            send_http_request(kport, "POST", "/v1/chat/completions", turn1_req, {{"Content-Type", "application/json"}});
        CHECK(r1.status_code == 200);
        guild::server::json::JsonValue root1;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(r1.body, root1, err));
        CHECK(root1["usage"]["prompt_tokens_details"]["cached_tokens"].as_int() == 0);
        const std::string call_id = root1["choices"][0]["message"]["tool_calls"][0]["id"].as_string();

        // Turn 2: Omit reasoning_content on the assistant message; verify server restores it and reports cached_tokens
        // > 0
        kv_engine->set_script("<think>\nTool returned 21C.\n</think>\n\nIt is 21C in Tokyo.");
        std::string turn2_req =
            "{\"model\":\"Qwen3.8-Flash-Next\",\"messages\":["
            "{\"role\":\"user\",\"content\":\"Temperature in Tokyo \\ud83c\\udf21\\ufe0f?\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"" +
            call_id +
            "\",\"type\":\"function\",\"function\":{\"name\":\"get_temp\",\"arguments\":\"{\\\"city\\\":\\\"Tokyo\\\"}"
            "\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"" +
            call_id +
            "\",\"content\":\"21C\"}"
            "],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_temp\",\"parameters\":{\"type\":"
            "\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]}";
        auto r2 =
            send_http_request(kport, "POST", "/v1/chat/completions", turn2_req, {{"Content-Type", "application/json"}});
        CHECK(r2.status_code == 200);
        guild::server::json::JsonValue root2;
        CHECK(guild::server::json::JsonValue::parse(r2.body, root2, err));
        CHECK(root2["usage"]["prompt_tokens_details"]["cached_tokens"].as_int() > 0);
        // Verify restored reasoning_content was rendered into Turn 2's prompt
        CHECK(kv_engine->last_prompt().find("Need to call get_temp.") != std::string::npos);

        kv_server.stop();

        // With a chat template, the next prompt goes on from exactly what the model has seen and written, with thinking
        // and without: anything else changes its own words for it, and has them read again.
        struct Templated : guild::server::MockInferenceEngine {
            guild::runtime::ChatTemplate chat;
            const guild::runtime::ChatTemplate* chat_template() const override {
                return &chat;
            }
        };
        for (const bool think : {false, true}) {
            auto engine = std::make_shared<Templated>();
            CHECK(engine->chat.load_from_string("{# qwen #}", err));
            const std::string written = think ? "Easy.\n</think>\n\nCanberra." : "Canberra.";
            engine->set_script(written);
            guild::server::Server chat_server(engine, opts);
            CHECK(chat_server.start());
            const std::string effort = think ? "\"high\"" : "\"none\"";
            const std::string question = "{\"role\":\"user\",\"content\":\"The capital of Australia?\"}";
            const auto ask = [&](const std::string& messages) {
                const auto r =
                    send_http_request(chat_server.bound_port(), "POST", "/v1/chat/completions",
                                      "{\"messages\":[" + messages + "],\"reasoning_effort\":" + effort + "}",
                                      {{"Content-Type", "application/json"}});
                CHECK(r.status_code == 200);
                return engine->last_prompt();
            };
            const std::string first = ask(question);
            const std::string second =
                ask(question + ",{\"role\":\"assistant\",\"content\":\"Canberra.\"}," + question);
            CHECK(second.rfind(first + written + "<|im_end|>\n", 0) == 0);
            chat_server.stop();
        }
        std::cout << "  -> PASSED\n";
    }

    // -------------------------------------------------------------------------
    // Test 21: Agentic tool call edge cases (unclosed <think>, bare <function=...>,
    //          multi-function <tool_call>, namespace/custom tools, and Responses SSE)
    // -------------------------------------------------------------------------
    std::cout << "[server_test] Test 21: Agentic tool edge cases & Responses SSE tool streaming\n";
    {
        // Case A: Model emits <tool_call> with two <function=...> blocks without closing </think>
        auto edge_engine = std::make_shared<guild::server::MockInferenceEngine>(
            "Qwen3.8-Flash-Next", 262144,
            "<think>\nReading two files in parallel.\n"
            "<tool_call>\n"
            "<function=read_file>\n<parameter=path>\n123\n</parameter>\n</function>\n"
            "<function=read_file>\n<parameter=path>\n456\n</parameter>\n</function>\n"
            "</tool_call>");
        guild::server::Server edge_server(edge_engine, opts);
        CHECK(edge_server.start());
        const int eport = edge_server.bound_port();

        std::string req_a = R"({
            "model": "Qwen3.8-Flash-Next",
            "messages": [{"role": "user", "content": "Read files 123 and 456"}],
            "prompt_cache_key": "agent-session-1",
            "include_reasoning": true,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                        }
                    }
                }
            }]
        })";
        auto resp_a =
            send_http_request(eport, "POST", "/v1/chat/completions", req_a, {{"Content-Type", "application/json"}});
        CHECK(resp_a.status_code == 200);
        // Verify canonical {"type":"function","function":{...}} wrapper in <tools>
        CHECK(edge_engine->last_prompt().find("{\"type\":\"function\",\"function\":{\"name\":\"read_file\"") !=
              std::string::npos);

        guild::server::json::JsonValue root_a;
        std::string err;
        CHECK(guild::server::json::JsonValue::parse(resp_a.body, root_a, err));
        CHECK(root_a["choices"][0]["finish_reason"].as_string() == "tool_calls");
        const auto& msg_a = root_a["choices"][0]["message"];
        CHECK(msg_a["reasoning_content"].as_string() == "Reading two files in parallel.");
        CHECK(msg_a["tool_calls"].size() == 2);
        // Because path uses anyOf:[string, null], "123" and "456" must remain JSON strings, not numbers!
        CHECK(msg_a["tool_calls"][0]["function"]["arguments"].as_string() == "{\"path\":\"123\"}");
        CHECK(msg_a["tool_calls"][1]["function"]["arguments"].as_string() == "{\"path\":\"456\"}");

        // Case B: Streaming POST /v1/responses with namespace and custom tools
        edge_engine->set_script(
            "<think>\nCalling mcp.search.\n</think>\n\n"
            "<tool_call>\n<function=mcp.search>\n<parameter=query>\nguild\n</parameter>\n</function>\n</tool_call>");
        std::string req_b = R"({
            "model": "Qwen3.8-Flash-Next",
            "input": "Search for guild",
            "stream": true,
            "tools": [
                {
                    "type": "namespace",
                    "name": "mcp",
                    "description": "MCP tools",
                    "tools": [{
                        "type": "function",
                        "name": "search",
                        "description": "Search query",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                    }]
                },
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a patch"
                }
            ]
        })";
        auto resp_b = send_http_request(eport, "POST", "/v1/responses", req_b, {{"Content-Type", "application/json"}});
        CHECK(resp_b.status_code == 200);
        CHECK(resp_b.body.find("event: response.created") != std::string::npos);
        CHECK(resp_b.body.find("event: response.in_progress") != std::string::npos);
        CHECK(resp_b.body.find("event: response.output_item.added") != std::string::npos);
        CHECK(resp_b.body.find("\"name\":\"mcp.search\"") != std::string::npos);
        CHECK(resp_b.body.find("event: response.function_call_arguments.delta") != std::string::npos);
        CHECK(resp_b.body.find("event: response.function_call_arguments.done") != std::string::npos);
        CHECK(resp_b.body.find("event: response.output_item.done") != std::string::npos);
        CHECK(resp_b.body.find("event: response.completed") != std::string::npos);

        edge_server.stop();
        std::cout << "  -> PASSED\n";
    }

    std::cout << "\n[server_test] lifecycle, success and failure checks PASSED (Release-active)\n";
    return 0;
}
