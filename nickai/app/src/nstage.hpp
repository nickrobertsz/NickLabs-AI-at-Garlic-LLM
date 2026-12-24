// SPDX-License-Identifier: GPL-3.0-or-later
// NLS1 v1 framing. Header integers are big endian. Both supported targets
// (x86-64 host and Orbis) store the numeric payload in little endian.
#pragma once
#include "nbackend.hpp"
#include "nconfig.hpp"
#include "nhttp.hpp"
#include <cmath>
#include <fcntl.h>
#include <memory>
#include <netinet/tcp.h>
#include <netdb.h>

namespace nstage {
enum { Health = 1, Run, Cancel, Ok, Error };
constexpr size_t MaxBytes = 8u << 20;
inline void require(bool b, const char* msg) { if (!b) throw NativeError(502, "stage_error", msg); }
struct Socket {
    int fd;
    explicit Socket(int f) : fd(f) {}
    ~Socket() { if (fd >= 0) close(fd); }
    Socket(const Socket&) = delete;
};
inline sockaddr_in address(const std::string& ip, int port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    require(inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) == 1, "invalid stage IPv4 address");
    return addr;
}
inline std::string resolve_v4(const std::string& host) {
    uint32_t ip;
    if (NativeConfig::parse_ip4(host, ip)) return host;
    require(!host.empty() && host.size() <= 253 && host.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-") == std::string::npos, "invalid stage host");
    addrinfo hints{}, *result = nullptr;
    hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
    require(getaddrinfo(host.c_str(), nullptr, &hints, &result) == 0 && result, "stage host lookup failed");
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> owned(result, freeaddrinfo);
    char text[INET_ADDRSTRLEN];
    require(inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(result->ai_addr)->sin_addr, text, sizeof text), "invalid stage address");
    return text;
}
inline void prepare(int fd) {
    int flags = fcntl(fd, F_GETFL, 0), one = 1;
    require(flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0, "stage nonblocking socket");
    require(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0, "stage TCP_NODELAY");
}
inline void ready(int fd, short events, double deadline) {
    for (;;) {
        double left = deadline - nclock::mono_s();
        require(left > 0, "stage timeout");
        pollfd p{fd, events, 0};
        int rc = poll(&p, 1, int(left * 1000) + 1);
        if (rc < 0 && errno == EINTR) continue;
        require(rc > 0 && (p.revents & events), "stage closed or timed out");
        return;
    }
}
inline void transfer(int fd, void* ptr, size_t n, bool writing, double deadline) {
    char* p = static_cast<char*>(ptr);
    while (n) {
        ready(fd, writing ? POLLOUT : POLLIN, deadline);
        ssize_t k = writing ? send(fd, p, n, nhttp::SEND_FLAGS) : recv(fd, p, n, 0);
        if (k < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        require(k > 0, "stage disconnected");
        n -= size_t(k); p += k;
    }
}
struct Frame {
    uint8_t op = 0, dtype = 0;
    uint64_t seq = 0;
    uint32_t pos = 0, rows = 0, seed = 0;
    float temperature = 0;
    std::string data;
};
inline void put(char*& p, uint64_t x, unsigned bytes) {
    for (unsigned i = bytes; i; --i) *p++ = char(x >> ((i - 1) * 8));
}
inline uint64_t get(const char*& p, unsigned bytes) {
    uint64_t x = 0;
    while (bytes--) x = (x << 8) | uint8_t(*p++);
    return x;
}
inline void write_frame(int fd, const Frame& f) {
    require(f.data.size() <= MaxBytes, "stage payload too large");
    char h[36] = {'N','L','S','1',1,char(f.op),char(f.dtype),0};
    char* p = h + 8;
    uint32_t bits;
    memcpy(&bits, &f.temperature, 4);
    put(p, f.seq, 8); put(p, f.pos, 4); put(p, f.rows, 4);
    put(p, f.data.size(), 4); put(p, f.seed, 4); put(p, bits, 4);
    double deadline = nclock::mono_s() + 30;
    transfer(fd, h, sizeof h, true, deadline);
    transfer(fd, const_cast<char*>(f.data.data()), f.data.size(), true, deadline);
}
inline Frame read_frame(int fd) {
    char h[36];
    double deadline = nclock::mono_s() + 30;
    transfer(fd, h, sizeof h, false, deadline);
    require(!memcmp(h, "NLS1\1", 5) && !h[7], "invalid stage header");
    Frame f;
    f.op = h[5]; f.dtype = h[6];
    const char* p = h + 8;
    f.seq = get(p, 8); f.pos = get(p, 4); f.rows = get(p, 4);
    uint32_t size = get(p, 4); f.seed = get(p, 4);
    uint32_t bits = get(p, 4);
    memcpy(&f.temperature, &bits, 4);
    require(size <= MaxBytes && f.rows <= 32, "stage frame too large");
    f.data.resize(size);
    transfer(fd, f.data.data(), size, false, deadline);
    return f;
}
// F16C is available on the console's Jaguar and on the x86-64 test host.
__attribute__((target("f16c"))) inline float from_half(uint16_t bits) {
    _Float16 value; memcpy(&value, &bits, 2); return float(value);
}
__attribute__((target("f16c"))) inline uint16_t to_half(float value) {
    _Float16 half = static_cast<_Float16>(value);
    uint16_t bits; memcpy(&bits, &half, 2); return bits;
}

inline std::string run(NativeBackend& be, const Json& info, const Frame& f) {
    uint32_t hidden = info.at("hidden"), ctx = info.at("ctx");
    bool first = info.at("l0") == 0, last = info.at("l1") == info.at("layers");
    size_t width = f.dtype == 1 ? 2 : 4;
    require(f.rows && f.rows <= 32 && f.pos <= ctx && f.rows <= ctx - f.pos &&
            (f.dtype == 1 || f.dtype == 2) && std::isfinite(f.temperature) && f.temperature >= 0,
            "invalid stage chunk");
    size_t count = size_t(f.rows) * hidden;
    require(hidden && hidden <= 65536 && f.data.size() == (first ? f.rows * 4 : count * width), "stage input size");
    std::vector<uint32_t> tokens(first ? f.rows : 0);
    std::vector<float> input(first ? 0 : count), output(last ? 0 : count);
    if (first) memcpy(tokens.data(), f.data.data(), f.data.size());
    else if (width == 4) memcpy(input.data(), f.data.data(), f.data.size());
    else for (size_t i = 0; i < count; ++i) {
        uint16_t h; memcpy(&h, f.data.data() + 2*i, 2); input[i] = from_half(h);
    }
    uint32_t next = 0;
    be.stage_run(first ? tokens.data() : nullptr, first ? nullptr : input.data(), last ? nullptr : output.data(),
                 f.rows, f.pos, f.temperature, f.seed, last ? &next : nullptr);
    if (last) return std::string(reinterpret_cast<char*>(&next), 4);
    if (width == 4) return std::string(reinterpret_cast<char*>(output.data()), count * 4);
    std::string data(count * 2, 0);
    for (size_t i = 0; i < count; ++i) {
        uint16_t h = to_half(output[i]); memcpy(data.data() + 2*i, &h, 2);
    }
    return data;
}
inline void serve(int fd, NativeBackend& be) {
    auto info = be.stage_info();
    uint64_t owner = 0;
    uint32_t cursor = 0;
    try {
        for (;;) {
            auto f = read_frame(fd);
            bool control = !f.dtype && !f.pos && !f.rows && !f.seed && f.temperature == 0 && f.data.empty();
            if (f.op == Health && control && !f.seq) {
                info["seq"] = owner ? Json(owner) : Json(nullptr);
                info["pos"] = cursor;
                f.data = info.dump();
            } else if (f.op == Cancel && control && owner && f.seq == owner) {
                be.stage_reset(); owner = cursor = 0;
            } else {
                require(f.op == Run && f.seq && (!owner || owner == f.seq) && f.pos == cursor, "unexpected stage sequence or position");
                if (!owner) be.stage_reset();
                owner = f.seq;
                f.data = run(be, info, f);
                cursor += f.rows;
            }
            f.op = Ok; f.seed = 0; f.temperature = 0;
            write_frame(fd, f);
        }
    } catch (...) {
        if (owner) be.stage_reset();
        throw;
    }
}
inline void error_reply(int fd, const std::string& reason) {
    Frame f; f.op = Error; f.data = reason.substr(0, 256);
    try { write_frame(fd, f); } catch (...) {}
}
inline Frame exchange(int fd, const Frame& f) {
    write_frame(fd, f);
    auto r = read_frame(fd);
    if (r.op == Error) {
        auto reason = r.data.substr(0, 256);
        throw NativeError(503, "stage_rejected", reason);
    }
    require(r.op == Ok && r.dtype == f.dtype && r.seq == f.seq && r.pos == f.pos &&
            r.rows == f.rows && !r.seed && r.temperature == 0, "stage rejected request or sent mismatched reply");
    return r;
}
class Chain {
    NativeBackend& be;
    Json head;
    std::vector<std::unique_ptr<Socket>> peers;
    std::vector<std::string> ids;
    uint64_t seq;
    bool started = false;
    std::function<void(const std::string&)> failed;
public:
    uint32_t ctx;
    std::string ack;
    Json peer_rtt_ms = Json::object();
    explicit Chain(NativeBackend& b, uint64_t sequence, std::function<void(const std::string&)> on_failure)
        : be(b), head(b.stage_info()), seq(sequence), failed(on_failure), ctx(head.at("ctx")) {}
    void open(const Json& route, const std::string& local_ip, const NativeConfig& net) {
        require(route.is_array() && !route.empty() && route.size() <= 128 && head.at("l0") == 0, "invalid stage route");
        uint32_t end = head.at("l1");
        for (const auto& hop : route) {
            require(hop.is_array() && hop.size() == 3 && hop[0].is_string() && hop[1].is_string() &&
                    hop[2].is_number_integer() && hop[2] >= 1 && hop[2] <= 65535, "invalid stage endpoint");
            std::string id = hop[0], ip = resolve_v4(hop[1]);
            require(!id.empty() && id.size() <= 64 && id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") == std::string::npos &&
                    std::find(ids.begin(), ids.end(), id) == ids.end(), "invalid or duplicate console id");
            if (ids.empty()) require(ip == local_ip && hop[2] == net.stage_port, "wrong stage head");
            else {
                require(net.trusted(ip) && (ids.size() != 1 || net.downstream.empty() || net.downstream == ip), "stage outside configured network");
                try {
                    auto addr = address(ip, hop[2]);
                    auto s = std::make_unique<Socket>(socket(AF_INET, SOCK_STREAM, 0));
                    prepare(s->fd);
                    if (connect(s->fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) < 0) {
                        require(errno == EINPROGRESS, "stage connect failed");
                        ready(s->fd, POLLOUT, nclock::mono_s() + 5);
                        int err = 1; socklen_t n = sizeof err;
                        require(!getsockopt(s->fd, SOL_SOCKET, SO_ERROR, &err, &n) && !err, "stage unavailable");
                    }
                    Frame h; h.op = Health;
                    const double start = nclock::mono_s();
                    auto info = Json::parse(exchange(s->fd, h).data);
                    const double elapsed_ms = (nclock::mono_s() - start) * 1000;
                    require(info.at("model") == head.at("model") && info.at("layers") == head.at("layers") &&
                            info.at("hidden") == head.at("hidden") && info.at("seq").is_null() && info.at("pos") == 0 &&
                            info.at("l0") == end && info.at("l1") > end && info.at("l1") <= head.at("layers") &&
                            info.at("ctx") > 0, "incompatible stage");
                    end = info.at("l1"); ctx = std::min(ctx, info.at("ctx").get<uint32_t>());
                    if (id.size() <= 31 && isalnum(static_cast<unsigned char>(id.front())) &&
                        id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") == std::string::npos)
                        peer_rtt_ms[id] = elapsed_ms;
                    peers.push_back(std::move(s));
                } catch (const NativeError&) { failed(id); throw; }
                catch (const Json::exception&) { failed(id); throw NativeError(502, "stage_error", "invalid health reply from " + id); }
            }
            ids.push_back(id);
            if (!ack.empty()) ack += ",";
            ack += id;
        }
        require(end == head.at("layers"), "incomplete stage range");
    }
    uint32_t step(const uint32_t* tokens, uint32_t n, uint32_t pos, float temp, uint32_t seed) {
        Frame f;
        f.op = Run; f.dtype = 1; f.seq = seq; f.pos = pos; f.rows = n; f.seed = seed; f.temperature = temp;
        f.data.assign(reinterpret_cast<const char*>(tokens), 4 * n);
        started = true;
        f.data = run(be, head, f);
        for (size_t i = 0; i < peers.size(); ++i) {
            try {
                f.data = exchange(peers[i]->fd, f).data;
                size_t expected = i+1 == peers.size() ? 4 : size_t(n) * head.at("hidden").get<unsigned>() * 2;
                require(f.data.size() == expected, "stage output size");
            } catch (...) { failed(ids[i+1]); throw; }
        }
        uint32_t next; memcpy(&next, f.data.data(), 4); return next;
    }
    void finish() {
        if (!started) return;
        Frame f; f.op = Cancel; f.seq = seq;
        for (size_t i = 0; i < peers.size(); ++i) {
            try { require(exchange(peers[i]->fd, f).data.empty(), "invalid cancel acknowledgement"); }
            catch (...) { failed(ids[i+1]); throw; }
        }
    }
    ~Chain() { if (started) be.stage_reset(); }
};
}
