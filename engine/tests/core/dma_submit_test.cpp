#include "strata/core/dma_submit.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
namespace {
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
struct Submission { uint8_t* dst; const uint8_t* src; size_t bytes; };
}
int main() {
    std::array<uint8_t, 64> stage{};
    std::array<uint8_t, 3> a{}, b{}, c{};
    const uint8_t* src[] = {a.data(), b.data(), c.data()};
    std::array<uint8_t, 8> admitted{};
    const unsigned long long dst2[] = {0, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(admitted.data())), 0};
    std::vector<Submission> seen;
    bool published = false;
    const auto submit = [&](uint8_t* dst, const uint8_t* from, size_t bytes) {
        seen.push_back({dst, from, bytes}); return 0;
    };
    const auto publish = [&] { published = true; };
    int result = strata::core::submit_expert_copies(stage.data(), dst2, src, 3, 4, 0, submit, publish);
    check(result == 0 && published && seen.size() == 3, "successful mixed batch publishes once");
    check(seen[0].dst == stage.data() && seen[1].dst == admitted.data() &&
          seen[2].dst == stage.data() + 8, "mixed batch selects staging and dst2 destinations");
    check(seen[0].src == a.data() && seen[1].src == b.data() && seen[2].src == c.data(),
          "source order is preserved");
    check(seen[0].bytes == 4 && seen[1].bytes == 4 && seen[2].bytes == 4, "blob extent preserved");
    seen.clear(); published = false;
    const auto fail_first = [&](uint8_t*, const uint8_t*, size_t) {
        seen.push_back({nullptr, nullptr, 0}); return 17;
    };
    result = strata::core::submit_expert_copies(stage.data(), dst2, src, 3, 4, 0, fail_first, publish);
    check(result == 17 && !published && seen.size() == 1, "first failure stops and withholds publication");
    seen.clear(); published = false;
    const auto fail_middle = [&](uint8_t* dst, const uint8_t* from, size_t bytes) {
        seen.push_back({dst, from, bytes}); return seen.size() == 2 ? 23 : 0;
    };
    result = strata::core::submit_expert_copies(stage.data(), dst2, src, 3, 4, 0, fail_middle, publish);
    check(result == 23 && !published && seen.size() == 2, "mixed middle failure stops before later copy");
    check(seen[0].dst == stage.data() && seen[1].dst == admitted.data(), "failure covers stage then dst2");
    seen.clear(); published = false;
    result = strata::core::submit_expert_copies(stage.data(), nullptr, src, 3, 4, 0, submit, publish);
    check(result == 0 && published && seen.size() == 3 && seen[0].dst == stage.data() &&
          seen[1].dst == stage.data() + 4 && seen[2].dst == stage.data() + 8, "staging-only uploads remain ordered");
    std::puts("PASS: DMA submission, mixed destinations, fail-fast, and completion publication");
    return 0;
}
