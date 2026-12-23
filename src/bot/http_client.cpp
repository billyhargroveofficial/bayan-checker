#include "http_client.hpp"

#include <cstddef>
#include <cstring>
#include <dlfcn.h>

namespace bayan {

// Minimal libcurl ABI constants (stable across libcurl 7.x and 8.x)
namespace {
constexpr int kCurlGlobalDefault = 3;
constexpr int kCurlOptUrl = 10002;
constexpr int kCurlOptWriteData = 10001;
constexpr int kCurlOptWriteFunction = 20011;
constexpr int kCurlOptPostFields = 10015;
constexpr int kCurlOptPostFieldSize = 60;
constexpr int kCurlOptHttpHeader = 10023;
constexpr int kCurlOptTimeout = 13;
constexpr int kCurlOptConnectTimeout = 78;
constexpr int kCurlOptFollowLocation = 52;
constexpr int kCurlOptMaxRedirs = 68;
constexpr int kCurlOptNoSignal = 99;
constexpr int kCurlOptUserAgent = 10018;
constexpr int kCurlInfoResponseCode = 0x200002;

struct curl_slist;
using fn_global_init = int (*)(long);
using fn_easy_init = void* (*)();
using fn_easy_cleanup = void (*)(void*);
using fn_easy_reset = void (*)(void*);
using fn_easy_setopt = int (*)(void*, int, ...);
using fn_easy_perform = int (*)(void*);
using fn_easy_getinfo = int (*)(void*, int, ...);
using fn_easy_strerror = const char* (*)(int);
using fn_slist_append = curl_slist* (*)(curl_slist*, const char*);
using fn_slist_free_all = void (*)(curl_slist*);

struct CurlApi {
    fn_global_init global_init = nullptr;
    fn_easy_init easy_init = nullptr;
    fn_easy_cleanup easy_cleanup = nullptr;
    fn_easy_reset easy_reset = nullptr;
    fn_easy_setopt easy_setopt = nullptr;
    fn_easy_perform easy_perform = nullptr;
    fn_easy_getinfo easy_getinfo = nullptr;
    fn_easy_strerror easy_strerror = nullptr;
    fn_slist_append slist_append = nullptr;
    fn_slist_free_all slist_free_all = nullptr;
};

CurlApi g_curl;

size_t write_str_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    size_t n = size * nmemb;
    auto* s = static_cast<std::string*>(userdata);
    if (s->size() + n > 16 * 1024 * 1024) return 0;
    s->append(ptr, n);
    return n;
}

struct VecSink {
    std::vector<uint8_t>* vec = nullptr;
    size_t max_bytes = 0;
};

size_t write_vec_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    size_t n = size * nmemb;
    auto* sink = static_cast<VecSink*>(userdata);
    if (sink->vec->size() + n > sink->max_bytes) return 0;
    const auto* b = reinterpret_cast<const uint8_t*>(ptr);
    sink->vec->insert(sink->vec->end(), b, b + n);
    return n;
}

} // namespace

HttpClient::~HttpClient() {
    if (curl_ && g_curl.easy_cleanup) {
        g_curl.easy_cleanup(curl_);
        curl_ = nullptr;
    }
    if (dl_) {
        dlclose(dl_);
        dl_ = nullptr;
    }
}

bool HttpClient::init() {
    if (loaded_) return true;
#if defined(__APPLE__)
    const char* candidates[] = {"/usr/lib/libcurl.4.dylib", "/opt/homebrew/opt/curl/lib/libcurl.4.dylib", "libcurl.4.dylib"};
#else
    const char* candidates[] = {"/usr/lib/libcurl.so.4", "libcurl.so.4", "libcurl.so"};
#endif
    for (const char* path : candidates) {
        dl_ = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        if (dl_) break;
    }
    if (!dl_) return false;

    auto load_sym = [&](auto& fn, const char* name) {
        fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(dl_, name));
        return fn != nullptr;
    };

    if (!load_sym(g_curl.global_init, "curl_global_init") ||
        !load_sym(g_curl.easy_init, "curl_easy_init") ||
        !load_sym(g_curl.easy_cleanup, "curl_easy_cleanup") ||
        !load_sym(g_curl.easy_reset, "curl_easy_reset") ||
        !load_sym(g_curl.easy_setopt, "curl_easy_setopt") ||
        !load_sym(g_curl.easy_perform, "curl_easy_perform") ||
        !load_sym(g_curl.easy_getinfo, "curl_easy_getinfo") ||
        !load_sym(g_curl.easy_strerror, "curl_easy_strerror") ||
        !load_sym(g_curl.slist_append, "curl_slist_append") ||
        !load_sym(g_curl.slist_free_all, "curl_slist_free_all")) {
        return false;
    }

    g_curl.global_init(kCurlGlobalDefault);
    curl_ = g_curl.easy_init();
    loaded_ = (curl_ != nullptr);
    return loaded_;
}

HttpClient::Response HttpClient::post_json(const std::string& url, const std::string& json_body, int timeout_sec) {
    Response r;
    if (!loaded_ && !init()) { r.error = "libcurl_unavailable"; return r; }
    g_curl.easy_reset(curl_);
    curl_slist* hdrs = nullptr;
    hdrs = g_curl.slist_append(hdrs, "Content-Type: application/json");

    g_curl.easy_setopt(curl_, kCurlOptUrl, url.c_str());
    g_curl.easy_setopt(curl_, kCurlOptHttpHeader, hdrs);
    g_curl.easy_setopt(curl_, kCurlOptPostFields, json_body.c_str());
    g_curl.easy_setopt(curl_, kCurlOptPostFieldSize, static_cast<long>(json_body.size()));
    g_curl.easy_setopt(curl_, kCurlOptWriteFunction, write_str_cb);
    g_curl.easy_setopt(curl_, kCurlOptWriteData, &r.body);
    g_curl.easy_setopt(curl_, kCurlOptTimeout, static_cast<long>(timeout_sec));
    g_curl.easy_setopt(curl_, kCurlOptConnectTimeout, 10L);
    g_curl.easy_setopt(curl_, kCurlOptNoSignal, 1L);

    int rc = g_curl.easy_perform(curl_);
    if (rc != 0) {
        r.error = g_curl.easy_strerror(rc);
    } else {
        g_curl.easy_getinfo(curl_, kCurlInfoResponseCode, &r.status);
    }
    g_curl.slist_free_all(hdrs);
    return r;
}

HttpClient::Response HttpClient::get_bytes(const std::string& url, std::vector<uint8_t>& out_bytes, size_t max_bytes, int timeout_sec) {
    Response r;
    if (!loaded_ && !init()) { r.error = "libcurl_unavailable"; return r; }
    out_bytes.clear();
    g_curl.easy_reset(curl_);
    VecSink sink{&out_bytes, max_bytes};

    g_curl.easy_setopt(curl_, kCurlOptUrl, url.c_str());
    g_curl.easy_setopt(curl_, kCurlOptWriteFunction, write_vec_cb);
    g_curl.easy_setopt(curl_, kCurlOptWriteData, &sink);
    g_curl.easy_setopt(curl_, kCurlOptFollowLocation, 1L);
    g_curl.easy_setopt(curl_, kCurlOptMaxRedirs, 3L);
    g_curl.easy_setopt(curl_, kCurlOptUserAgent, "Mozilla/5.0 (compatible; BayanChecker/1.0)");
    g_curl.easy_setopt(curl_, kCurlOptTimeout, static_cast<long>(timeout_sec));
    g_curl.easy_setopt(curl_, kCurlOptConnectTimeout, 10L);
    g_curl.easy_setopt(curl_, kCurlOptNoSignal, 1L);

    int rc = g_curl.easy_perform(curl_);
    if (rc != 0) {
        r.error = g_curl.easy_strerror(rc);
    } else {
        g_curl.easy_getinfo(curl_, kCurlInfoResponseCode, &r.status);
    }
    return r;
}

} // namespace bayan
