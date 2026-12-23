#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bayan {

// Zero-header-dependency HTTPS client powered by runtime dlopen(libcurl.so.4 / libcurl.4.dylib).
// Works out-of-the-box on both macOS arm64 and Xiaomi Pad 5 postmarketOS (musl) without cross-sysroot curl headers!
class HttpClient {
public:
    HttpClient() = default;
    ~HttpClient();
    HttpClient(const HttpClient&) = delete;
    HttpClient& operator=(const HttpClient&) = delete;

    bool init();

    struct Response {
        long status = 0;
        std::string body;
        std::string error;
    };

    Response post_json(const std::string& url, const std::string& json_body, int timeout_sec = 45);
    Response get_bytes(const std::string& url, std::vector<uint8_t>& out_bytes, size_t max_bytes = 2 * 1024 * 1024, int timeout_sec = 20);

private:
    void* dl_ = nullptr;
    void* curl_ = nullptr;
    bool loaded_ = false;
};

} // namespace bayan
