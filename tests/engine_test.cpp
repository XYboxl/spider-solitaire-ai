#include "engine.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
using namespace spider;
void require(bool ok,const char* msg) {if(!ok) throw std::runtime_error(msg);}
struct Totals { int steps=0; uint64_t digest=0; };

Totals sample_games(int start,int end) {
    Totals out;
    for(int i=start;i<end;++i) {
        State board=initial(i,4);
        for(int j=0;j<120;++j) {
            auto m=legal(board); if(m.empty()) break;
            require(apply(board,m[(i+17*j)%m.size()]),"legal move");
            ++out.steps;
        }
        require(valid(board,false),"card conservation");
        out.digest^=hash(board);
    }
    return out;
}

int main() {
    State full=initial(8241,4);
    State belief=observe(full);
    for(int i=40;i<50;++i) belief.stock[i]=full.stock[i];
    belief.cards[1][0]=full.cards[1][0];
    State simulated=sample(belief,234);
    require(position_known(belief),"undo knowledge empty");
    require(hash(projected(simulated,belief))==hash(belief),"undo projection discarded a remembered slot");
    State stripped=observe(full);
    require((search_key(stripped)>>52)==(search_key(belief)>>52),"known stock broke progress tracking");
    require(search_key(stripped)!=search_key(belief),"known stock failed to change belief key");
    require(apply(simulated,{-1,0,0}),"deal onto remembered row");
    auto after_projection=projected(simulated,belief);
    for(int i=0;i<40;++i) require(after_projection.stock[i]==255,"future row leak");
    require(after_projection.cards[1][0]==full.cards[1][0],"remembered table mismatch");
    for(int suits:{1,2,4}) for(int seed=0;seed<60;++seed) {
        State s=initial(seed,suits);
        require(valid(s,false),"initial");
        for(int c=0;c<10;++c) require(s.len[c]==(c<4?6:5) && s.hidden[c]==s.len[c]-1,"layout");
        auto obs=observe(s); auto particle=sample(obs,seed+38);
        require(valid(particle,false) && hash(observe(particle))==hash(obs),"sample");
        auto old=s;
        require(!apply(s,{0,0,9}) && !std::memcmp(&old,&s,sizeof(s)),"illegal mutation");
        for(int d=0;d<5;++d) require(apply(s,{-1,0,0}) && valid(s,false),"deal");
        require(!apply(s,{-1,0,0}),"sixth deal");
        undo(s,old); require(!std::memcmp(&s,&old,sizeof(s)),"undo");
    }
    State s{}; s.suits=4; s.len[0]=1; s.cards[0][0]=0;
    s.len[1]=13; s.hidden[1]=1; s.cards[1][0]=32;
    for(int i=1;i<13;++i) s.cards[1][i]=13-i;
    require(apply(s,{0,0,1}) && s.done[0]==1 && s.len[1]==1 && s.hidden[1]==0,"collection");
    s.len[0]=2;s.cards[0][0]=15;s.cards[0][1]=1;
    require(!apply(s,{0,0,2}),"mixed movable suffix");
    require(apply(s,{0,1,2}),"partial suffix");
    s.stock_n=10; require(!apply(s,{-1,0,0}),"empty stock rule");
    s.allow_empty=true;require(apply(s,{-1,0,0}),"empty stock variant");
    auto t=std::chrono::steady_clock::now();
    Totals serial=sample_games(0,1000);
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    t=std::chrono::steady_clock::now();
    Totals second;
    std::thread worker([&]{second=sample_games(500,1000);});
    Totals first=sample_games(0,500);
    worker.join();
    double parallel_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    require(first.steps+second.steps==serial.steps && (first.digest^second.digest)==serial.digest,"parallel divergence");
    std::cout<<"{\"rules\":\"passed\",\"steps\":"<<serial.steps<<",\"checksum\":\""<<serial.digest
             <<"\",\"one_thread_steps_per_sec\":"<<int(serial.steps/seconds)
             <<",\"two_thread_steps_per_sec\":"<<int(serial.steps/parallel_seconds)<<"}\n";
}
