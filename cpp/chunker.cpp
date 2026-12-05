// docpipe native chunker.
//
// Exposes a minimal C ABI so it can be loaded with ctypes from any Python
// build without pybind11 or Python headers. The algorithm is a byte-for-byte
// mirror of docpipe/chunk.py::chunk_bytes (see tests/test_chunk.py).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

inline bool is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

inline bool is_boundary(unsigned char c) {
    return c == '.' || c == '!' || c == '?' || c == ';';
}

inline bool is_continuation(unsigned char c) {
    return (c & 0xC0) == 0x80;
}

}  // namespace

// The library is compiled with -fvisibility=hidden. On Windows MinGW exports
// symbols automatically, but ELF/Mach-O do not: mark the C ABI explicitly.
#if defined(_WIN32)
#define DP_EXPORT __declspec(dllexport)
#else
#define DP_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

DP_EXPORT const char* dp_version() {
    return "0.1.0";
}

// Collapse ASCII whitespace runs to a single space and trim both ends.
// Returns a malloc'd NUL-terminated UTF-8 string (free with dp_free).
DP_EXPORT char* dp_normalize(const char* input) {
    if (input == nullptr) {
        char* empty = static_cast<char*>(std::malloc(1));
        if (empty != nullptr) empty[0] = '\0';
        return empty;
    }
    const std::size_t n = std::strlen(input);
    std::string out;
    out.reserve(n);
    bool previous_was_space = true;  // trims leading whitespace
    for (std::size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(input[i]);
        if (is_ws(c)) {
            if (!previous_was_space) {
                out.push_back(' ');
                previous_was_space = true;
            }
        } else {
            out.push_back(static_cast<char>(c));
            previous_was_space = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    char* result = static_cast<char*>(std::malloc(out.size() + 1));
    if (result == nullptr) return nullptr;
    std::memcpy(result, out.data(), out.size());
    result[out.size()] = '\0';
    return result;
}

DP_EXPORT void dp_free(void* pointer) {
    std::free(pointer);
}

// Write byte offsets of chunks into out_starts/out_ends.
// Returns the number of chunks, or -1 if capacity is too small.
DP_EXPORT int dp_chunk(const char* text, int max_chars, int overlap, int* out_starts,
                       int* out_ends, int capacity) {
    if (text == nullptr || max_chars <= 0 || out_starts == nullptr ||
        out_ends == nullptr || capacity <= 0) {
        return 0;
    }
    const std::size_t n = std::strlen(text);
    if (overlap < 0) overlap = 0;
    if (overlap >= max_chars / 2) overlap = max_chars / 2 - 1;
    if (overlap < 0) overlap = 0;

    std::size_t start = 0;
    int count = 0;
    while (start < n) {
        std::size_t end = start + static_cast<std::size_t>(max_chars);
        if (end > n) end = n;

        if (end < n) {
            const std::size_t lo =
                start + static_cast<std::size_t>(max_chars / 2 > 0 ? max_chars / 2 : 1);
            if (lo < end) {
                std::size_t boundary = 0;
                for (std::size_t i = end; i > lo; --i) {
                    if (is_boundary(static_cast<unsigned char>(text[i - 1]))) {
                        boundary = i;
                        break;
                    }
                }
                if (boundary > start) end = boundary;
            }
        }

        while (end > 0 && end < n &&
               is_continuation(static_cast<unsigned char>(text[end]))) {
            --end;
        }
        if (end <= start) {
            end = start + static_cast<std::size_t>(max_chars);
            if (end > n) end = n;
            while (end > 0 && end < n &&
                   is_continuation(static_cast<unsigned char>(text[end]))) {
                --end;
            }
        }
        if (end <= start) break;
        if (count >= capacity) return -1;

        out_starts[count] = static_cast<int>(start);
        out_ends[count] = static_cast<int>(end);
        ++count;

        if (end >= n) break;
        std::size_t next = end - static_cast<std::size_t>(overlap);
        if (next <= start) next = start + 1;
        while (next < n &&
               is_continuation(static_cast<unsigned char>(text[next]))) {
            ++next;
        }
        start = next;
        while (start < n && is_ws(static_cast<unsigned char>(text[start]))) {
            ++start;
        }
    }
    return count;
}

}  // extern "C"
