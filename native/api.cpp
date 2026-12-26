#include "engine.hpp"
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <thread>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
using namespace spider;
static_assert(std::is_trivially_copyable<State>::value);

EXPORT size_t state_size() { return sizeof(State); }
EXPORT int state_initial(State* out, uint64_t seed, int suits, bool empty) {
    if (suits != 1 && suits != 2 && suits != 4) return 0;
    *out = initial(seed, suits, empty);
    return 1;
}
EXPORT void state_observe(const State* s, State* out) { *out = observe(*s); }
EXPORT int state_sample(const State* s, uint64_t seed, State* out) {
    try { *out = sample(*s, seed); return 1; } catch (...) { return 0; }
}
EXPORT bool state_valid(const State* s, bool partial) { return valid(*s, partial); }
EXPORT bool state_won(const State* s) { return won(*s); }
EXPORT uint64_t state_key(const State* s) { return hash(*s); }
EXPORT uint64_t policy_key(const State* s) { return search_key(*s); }
EXPORT int state_legal(const State* s, Move* buf, int capacity) {
    auto moves = legal(*s);
    if (int(moves.size()) <= capacity) std::copy(moves.begin(), moves.end(), buf);
    return int(moves.size());
}
EXPORT bool state_apply(State* s, Move m) { return apply(*s, m); }
EXPORT void state_apply_batch(State* states, const Move* moves, uint8_t* ok,
                              int count, int workers) {
    auto advance = [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i) ok[i] = apply(states[i], moves[i]);
    };
    if (count <= 0) return;
    workers = std::min({workers, count, 16});
    if (workers <= 1) { advance(0, count); return; }
    std::vector<std::thread> pool;
    // Use the caller for the final block. Fall back to serial work if a worker
    // cannot be created, keeping the one-action-per-board contract.
    int k = 0;
    try {
        pool.reserve(workers - 1);
        for (; k < workers - 1; ++k)
            pool.emplace_back(advance, count*k/workers, count*(k+1)/workers);
    } catch (...) {}
    advance(count*k/workers, count);
    for (auto& thread : pool) thread.join();
}
