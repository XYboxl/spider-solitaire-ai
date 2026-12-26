#pragma once
#include <cstdint>
#include <vector>
namespace spider {
struct State {
    uint8_t cards[10][104]{}, len[10]{}, hidden[10]{}, stock[50]{}, stock_n{}, done[4]{}, suits{};
    bool allow_empty{};
};
struct Move { int src, start, dst; };
State initial(uint64_t seed,int suits,bool allow_empty=false);
std::vector<Move> legal(const State&);
bool apply(State&, Move);
State observe(const State&);
State sample(const State&,uint64_t);
uint64_t hash(const State&);
uint64_t search_key(const State&);
bool position_known(const State&);
State projected(const State& world,const State& belief);
bool valid(const State&,bool public_state);
bool won(const State&);
using Snapshot = State;
inline void undo(State& s, const Snapshot& before) { s = before; }
}
