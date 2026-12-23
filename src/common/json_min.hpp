#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace bayan {

// Minimal, zero-dependency, standards-compliant JSON value & parser/serializer
// with proper UTF-16 surrogate pair decoding for Telegram JSON payloads.
struct Json {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_int() const { return type == Type::Int; }
    bool is_number() const { return type == Type::Int || type == Type::Double; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    int64_t as_int(int64_t def = 0) const {
        if (type == Type::Int) return i;
        if (type == Type::Double) return static_cast<int64_t>(d);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type == Type::Double) return d;
        if (type == Type::Int) return static_cast<double>(i);
        return def;
    }
    bool as_bool(bool def = false) const {
        return type == Type::Bool ? b : def;
    }
    const std::string& as_str() const {
        static const std::string empty;
        return type == Type::String ? s : empty;
    }
    bool has(const std::string& k) const {
        return type == Type::Object && obj.find(k) != obj.end();
    }
    const Json& at(const std::string& k) const {
        static const Json null_val;
        if (type != Type::Object) return null_val;
        auto it = obj.find(k);
        return it != obj.end() ? it->second : null_val;
    }

    static Json make_null() { return Json{}; }
    static Json make_bool(bool v) { Json j; j.type = Type::Bool; j.b = v; return j; }
    static Json make_int(int64_t v) { Json j; j.type = Type::Int; j.i = v; return j; }
    static Json make_double(double v) { Json j; j.type = Type::Double; j.d = v; return j; }
    static Json make_str(std::string v) { Json j; j.type = Type::String; j.s = std::move(v); return j; }
    static Json make_arr() { Json j; j.type = Type::Array; return j; }
    static Json make_obj() { Json j; j.type = Type::Object; return j; }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    static std::string escape_str(std::string_view in) {
        std::string out;
        out.reserve(in.size() + 8);
        out.push_back('"');
        for (unsigned char c : in) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump() const {
        switch (type) {
            case Type::Null: return "null";
            case Type::Bool: return b ? "true" : "false";
            case Type::Int: return std::to_string(i);
            case Type::Double: {
                if (!std::isfinite(d)) return "0";
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.6g", d);
                return buf;
            }
            case Type::String: return escape_str(s);
            case Type::Array: {
                std::string out = "[";
                for (size_t k = 0; k < arr.size(); ++k) {
                    if (k) out.push_back(',');
                    out += arr[k].dump();
                }
                out.push_back(']');
                return out;
            }
            case Type::Object: {
                std::string out = "{";
                bool first = true;
                for (const auto& [k, v] : obj) {
                    if (!first) out.push_back(',');
                    first = false;
                    out += escape_str(k);
                    out.push_back(':');
                    out += v.dump();
                }
                out.push_back('}');
                return out;
            }
        }
        return "null";
    }

    struct Parser {
        const char* p;
        const char* end;

        void skip_ws() {
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
        }

        static int hex_val(char c) {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            return -1;
        }

        bool parse_hex4(uint32_t& val) {
            if (end - p < 4) return false;
            val = 0;
            for (int k = 0; k < 4; ++k) {
                int h = hex_val(p[k]);
                if (h < 0) return false;
                val = (val << 4) | static_cast<uint32_t>(h);
            }
            p += 4;
            return true;
        }

        bool parse_string(std::string& out) {
            if (p >= end || *p != '"') return false;
            ++p;
            out.clear();
            while (p < end) {
                char c = *p++;
                if (c == '"') return true;
                if (c == '\\') {
                    if (p >= end) return false;
                    char e = *p++;
                    switch (e) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            uint32_t u1 = 0;
                            if (!parse_hex4(u1)) return false;
                            if (u1 >= 0xD800 && u1 <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                                p += 2;
                                uint32_t u2 = 0;
                                if (!parse_hex4(u2)) return false;
                                if (u2 >= 0xDC00 && u2 <= 0xDFFF) {
                                    uint32_t cp = 0x10000 + (((u1 - 0xD800) << 10) | (u2 - 0xDC00));
                                    append_utf8(out, cp);
                                } else {
                                    append_utf8(out, 0xFFFD);
                                }
                            } else {
                                append_utf8(out, u1);
                            }
                            break;
                        }
                        default: out.push_back(e); break;
                    }
                } else {
                    out.push_back(c);
                }
            }
            return false;
        }

        bool parse_value(Json& out, int depth = 0) {
            if (depth > 64) return false;
            skip_ws();
            if (p >= end) return false;
            char c = *p;
            if (c == '"') {
                out.type = Type::String;
                return parse_string(out.s);
            }
            if (c == '{') {
                ++p;
                out.type = Type::Object;
                skip_ws();
                if (p < end && *p == '}') { ++p; return true; }
                while (p < end) {
                    skip_ws();
                    std::string key;
                    if (!parse_string(key)) return false;
                    skip_ws();
                    if (p >= end || *p != ':') return false;
                    ++p;
                    Json val;
                    if (!parse_value(val, depth + 1)) return false;
                    out.obj.emplace(std::move(key), std::move(val));
                    skip_ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; return true; }
                    return false;
                }
                return false;
            }
            if (c == '[') {
                ++p;
                out.type = Type::Array;
                skip_ws();
                if (p < end && *p == ']') { ++p; return true; }
                while (p < end) {
                    Json val;
                    if (!parse_value(val, depth + 1)) return false;
                    out.arr.push_back(std::move(val));
                    skip_ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == ']') { ++p; return true; }
                    return false;
                }
                return false;
            }
            if (c == 't' && end - p >= 4 && std::string_view(p, 4) == "true") {
                p += 4; out = make_bool(true); return true;
            }
            if (c == 'f' && end - p >= 5 && std::string_view(p, 5) == "false") {
                p += 5; out = make_bool(false); return true;
            }
            if (c == 'n' && end - p >= 4 && std::string_view(p, 4) == "null") {
                p += 4; out = make_null(); return true;
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                const char* start = p;
                bool is_flt = false;
                if (*p == '-') ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
                if (p < end && *p == '.') { is_flt = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
                if (p < end && (*p == 'e' || *p == 'E')) {
                    is_flt = true; ++p;
                    if (p < end && (*p == '+' || *p == '-')) ++p;
                    while (p < end && *p >= '0' && *p <= '9') ++p;
                }
                std::string tmp(start, p - start);
                if (is_flt) {
                    out = make_double(std::strtod(tmp.c_str(), nullptr));
                } else {
                    out = make_int(std::strtoll(tmp.c_str(), nullptr, 10));
                }
                return true;
            }
            return false;
        }
    };

    static bool parse(std::string_view sv, Json& out) {
        Parser pr{sv.data(), sv.data() + sv.size()};
        out = Json{};
        return pr.parse_value(out);
    }
};

} // namespace bayan
