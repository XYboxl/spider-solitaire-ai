#include "engine.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace spider {
namespace {
constexpr uint8_t unknown = 255;
uint64_t random64(uint64_t& seed) {
    uint64_t x = (seed += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
void shuffle(uint8_t* cards, int count, uint64_t seed) {
    while (count > 1) {
        const uint64_t n = count;
        const uint64_t threshold = (uint64_t(0)-n) % n;
        uint64_t x = random64(seed);
        while (x < threshold) x = random64(seed);
        --count;
        std::swap(cards[count], cards[x % n]);
    }
}
bool joins(uint8_t high, uint8_t low) {
    return high < 52 && low < 52 && high == low + 1 && high / 13 == low / 13;
}
bool can_deal(const State& s) {
    if (s.stock_n < 10) return false;
    return s.allow_empty || std::all_of(s.len,s.len+10,[](uint8_t n){return n>0;});
}
bool accepts(const State& s, int col, uint8_t head) {
    if (!s.len[col]) return true;
    auto top = s.cards[col][s.len[col]-1];
    return top < 52 && head < 52 && top % 13 == head % 13 + 1;
}
void settle(State& s, int col) {
    auto& n = s.len[col];
    auto& down = s.hidden[col];
    auto* cards = s.cards[col];
    for (;;) {
        if (n && down == n) --down;
        if (n-down < 13 || cards[n-1] >= 52 || cards[n-1] % 13 != 0) return;
        int first = n-13;
        for (int i=first+1; i<n; ++i)
            if (!joins(cards[i-1],cards[i])) return;
        ++s.done[cards[n-1]/13];
        std::fill(cards+first,cards+n,0);
        n = static_cast<uint8_t>(first);
    }
}
}

State initial(uint64_t seed, int suits, bool empty) {
    if (suits != 1 && suits != 2 && suits != 4) throw std::invalid_argument("invalid suit count");
    State s{};
    s.suits = uint8_t(suits);
    s.allow_empty = empty;
    uint8_t deck[104];
    for (int i=0; i<104; ++i) deck[i] = uint8_t(i % (13*suits));
    shuffle(deck,104,seed);
    int next=0;
    for (int row=0;row<6;++row)
        for (int c=0;c<(row==5?4:10);++c)
            s.cards[c][s.len[c]++] = deck[next++];
    for (int c=0;c<10;++c) s.hidden[c]=s.len[c]-1;
    s.stock_n=50;
    for (int i=49;i>=0;--i) s.stock[i]=deck[next++];
    return s;
}
std::vector<Move> legal(const State& s) {
    std::vector<Move> moves;
    moves.reserve(32);
    for (int c=0;c<10;++c) {
        for (int i=int(s.len[c])-1;i>=s.hidden[c];--i) {
            uint8_t head = s.cards[c][i];
            if (head>=52 || (i+1<s.len[c] && !joins(head,s.cards[c][i+1]))) break;
            for (int d=0;d<10;++d)
                if (d!=c && accepts(s,d,head)) moves.push_back({c,i,d});
        }
    }
    if (can_deal(s)) moves.push_back({-1,0,0});
    return moves;
}
bool apply(State& s, Move m) {
    if (m.src==-1) {
        if (!can_deal(s)) return false;
        for (int c=0;c<10;++c) {
            auto card=s.stock[--s.stock_n];
            s.stock[s.stock_n]=0;
            s.cards[c][s.len[c]++]=card;
            settle(s,c);
        }
        return true;
    }
    const int c=m.src,d=m.dst,i=m.start;
    if (c<0 || c>=10 || d<0 || d>=10 || c==d || i<s.hidden[c] || i>=s.len[c]) return false;
    if (s.cards[c][i]>=52 || !accepts(s,d,s.cards[c][i])) return false;
    for (int k=i+1;k<s.len[c];++k) if (!joins(s.cards[c][k-1],s.cards[c][k])) return false;
    const int n=s.len[c]-i;
    if (s.len[d]+n>104) return false;
    std::memcpy(s.cards[d]+s.len[d],s.cards[c]+i,n);
    std::memset(s.cards[c]+i,0,n);
    s.len[d]+=static_cast<uint8_t>(n);
    s.len[c]=static_cast<uint8_t>(i);
    settle(s,c);
    settle(s,d);
    return true;
}
State observe(const State& state) {
    State s=state;
    for (int c=0;c<10;++c) std::fill_n(s.cards[c],s.hidden[c],unknown);
    std::fill_n(s.stock,s.stock_n,unknown);
    return s;
}
bool position_known(const State& s) {
    for(int i=0;i<s.stock_n;++i) if(s.stock[i]!=unknown) return true;
    for(int col=0;col<10;++col)
        for(int i=0;i<s.hidden[col];++i) if(s.cards[col][i]!=unknown) return true;
    return false;
}
State projected(const State& world,const State& belief) {
    State view=observe(world);
    // Slots below the face-up boundary never move. Undrawn stock retains
    // its original indexes. Copy only positions learned before this action.
    for(int col=0;col<10;++col)
        for(int i=0;i<std::min(view.hidden[col],belief.hidden[col]);++i)
            view.cards[col][i]=belief.cards[col][i];
    for(int i=0;i<std::min(view.stock_n,belief.stock_n);++i) view.stock[i]=belief.stock[i];
    return view;
}
bool valid(const State& s, bool partial) {
    if ((s.suits!=1 && s.suits!=2 && s.suits!=4) || s.stock_n>50 || s.stock_n%10) return false;
    std::array<int,52> used{};
    int total=s.stock_n;
    const int max=8/s.suits;
    for (int suit=0;suit<4;++suit) {
        if ((suit>=s.suits && s.done[suit]) || s.done[suit]>max) return false;
        total+=13*s.done[suit];
        std::fill_n(used.begin()+13*suit,13,s.done[suit]);
    }
    auto count=[&](uint8_t card,bool hidden){
        if (card==unknown) return hidden && partial;
        return card<13*s.suits && ++used[card]<=max;
    };
    for (int c=0;c<10;++c) {
        if (s.len[c]>104 || s.hidden[c]>s.len[c] || (s.len[c] && s.hidden[c]==s.len[c])) return false;
        total+=s.len[c];
        for (int i=0;i<s.len[c];++i) if (!count(s.cards[c][i],i<s.hidden[c])) return false;
    }
    for (int i=0;i<s.stock_n;++i) if (!count(s.stock[i],true)) return false;
    return total==104;
}
State sample(const State& obs,uint64_t seed) {
    if (!valid(obs,true)) throw std::invalid_argument("inconsistent visible board");
    State s=obs;
    int remaining[52]{};
    for (int i=0;i<13*s.suits;++i) remaining[i]=8/s.suits-s.done[i/13];
    auto deduct=[&](uint8_t card){if (card!=unknown) --remaining[card];};
    for (int c=0;c<10;++c) for (int i=0;i<s.len[c];++i) deduct(s.cards[c][i]);
    for (int i=0;i<s.stock_n;++i) deduct(s.stock[i]);
    uint8_t bag[104]; int n=0;
    for (int i=0;i<13*s.suits;++i) for (int k=0;k<remaining[i];++k) bag[n++]=uint8_t(i);
    shuffle(bag,n,seed);
    for (int c=0;c<10;++c) for (int i=0;i<s.hidden[c];++i)
        if (s.cards[c][i]==unknown) s.cards[c][i]=bag[--n];
    for (int i=0;i<s.stock_n;++i) if (s.stock[i]==unknown) s.stock[i]=bag[--n];
    return s;
}
uint64_t hash(const State& s) {
    // Position and length delimiters distinguish columns; unused capacity is ignored.
    uint64_t h=14695981039346656037ULL;
    auto add=[&](uint8_t b){h=(h^b)*1099511628211ULL;};
    add(s.suits); add(s.allow_empty); add(s.stock_n);
    for (auto d:s.done) add(d);
    for (int c=0;c<10;++c) {
        add(s.len[c]); add(s.hidden[c]);
        for (int i=0;i<s.len[c];++i) add(s.cards[c][i]);
    }
    for (int i=0;i<s.stock_n;++i) add(s.stock[i]);
    return h;
}
uint64_t search_key(const State& s) {
    // An undrawn uniformly random row is exchangeable across columns. Once
    // stock positions are known through undo, each labelled column matters.
    uint64_t rules=s.suits*512+s.stock_n*2+s.allow_empty;
    for(auto d:s.done) rules=rules*9+d;
    unsigned down=0, done=0;
    for (auto n:s.hidden) down+=n;
    for (auto n:s.done) done+=n;
    uint64_t progress=(uint64_t(down)*6+s.stock_n/10)*9+done;
    uint64_t low;
    if(std::any_of(s.stock,s.stock+s.stock_n,[](uint8_t b){return b!=unknown;})) {
        low=hash(s);
    } else {
        uint64_t sum=0, combined=0;
        for(int c=0;c<10;++c) {
            uint64_t h=uint64_t(s.hidden[c])+257;
            for(int i=0;i<s.len[c];++i) h=(h^s.cards[c][i])*1099511628211ULL;
            h^=h>>32; h*=0xd6e8feb86659fd93ULL; h^=h>>32;
            sum+=h;
            combined+=h*h;
        }
        low=sum*0x9e3779b97f4a7c15ULL+combined+rules*0xbf58476d1ce4e5b9ULL;
    }
    return (low & ((uint64_t(1)<<52)-1)) | (progress<<52);
}
bool won(const State& s) {
    return s.done[0]+s.done[1]+s.done[2]+s.done[3]==8;
}
}
