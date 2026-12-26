#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#ifdef _WIN32
#define VISION_API extern "C" __declspec(dllexport)
#else
#define VISION_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct Glyph { uint64_t bits[3]; int label; };
struct Layout {
    int rank[4], suit[4], edge, card_height, white, min_face, border_max, min_gap, max_gap, suits;
    double max_error, margin;
};
struct Result { int backs, count, ys[104], cards[104]; };
struct Pixels {
    const uint8_t* p;
    int width,height,dy,dx,dc;
    const uint8_t* at(int x,int y) const { return p+x*dx+y*dy; }
    bool ink(int x,int y) const {
        auto v=at(x,y);
        return (v[0]<145 && v[dc]<145 && v[2*dc]<145) || (v[0]>125 && v[0]>v[dc]+48);
    }
    bool white(int x,int y,int threshold) const {
        auto v=at(x,y);
        return v[0]>threshold && v[dc]>threshold && v[2*dc]>threshold;
    }
};
int popcount(uint64_t n) {
#ifdef _MSC_VER
    return int(__popcnt64(n));
#else
    return __builtin_popcountll(n);
#endif
}
int select_label(const uint64_t bits[3],const uint64_t mask[3],const Glyph* bank,int count,
                 int pixels,double limit,double margin,double& cost,int known=-1,int color=-1) {
    std::array<int,13> errors;
    errors.fill(10000);
    for(int i=0;i<count;++i) {
        const Glyph& g=bank[i];
        if(g.label<0 || g.label>=13) return -1;
        if(color>=0 && g.label%2!=color) continue;
        int n=popcount((bits[0]^g.bits[0])&mask[0])+popcount((bits[1]^g.bits[1])&mask[1])
             +popcount((bits[2]^g.bits[2])&mask[2]);
        errors[g.label]=std::min(n,errors[g.label]);
    }
    int label=int(std::min_element(errors.begin(),errors.end())-errors.begin());
    int best=errors[label];
    if(best>limit) return -1;
    if(known>=0 && known<13 && errors[known]==best) label=known;
    else {
        errors[label]=10000;
        if(*std::min_element(errors.begin(),errors.end())-best<margin) return -1;
    }
    cost+=double(best)/pixels;
    return label;
}
int classify(const Pixels& image,int top,const int box[4],const Glyph* bank,int count,
             const Layout& layout,double& cost) {
    const int x=box[0],y=top+box[1],w=box[2],h=box[3];
    if(x<0 || y<0 || w<1 || h<1 || x+w>image.width || y+h>image.height) return -1;
    int l=w,r=-1,t=h,b=-1;
    for(int j=0;j<h;++j) for(int i=0;i<w;++i) if(image.ink(x+i,y+j)) {
        l=std::min(l,i); r=std::max(r,i); t=std::min(t,j); b=std::max(b,j);
    }
    if(r<l) return -1;
    uint64_t bits[3]{};
    for(int py=0;py<14;++py) for(int px=0;px<12;++px) {
        const int i=l+(2*px+1)*(r-l+1)/24, j=t+(2*py+1)*(b-t+1)/28;
        const int id=py*12+px;
        if(image.ink(x+i,y+j)) bits[id/64]|=uint64_t(1)<<(id%64);
    }
    const uint64_t all[3]={UINT64_MAX,UINT64_MAX,UINT64_MAX};
    return select_label(bits,all,bank,count,168,168*layout.max_error,168*layout.margin,cost);
}

int exposed_label(const Pixels& image,int top,const int box[4],int gap,const Glyph* bank,int count,
                  const Glyph* raw,int raw_count,const Layout& layout,int known,bool is_suit,double& cost) {
    const int visible=gap-box[1],width=box[2],height=box[3];
    if(visible>=height) return classify(image,top,box,bank,count,layout,cost);
    if(visible<=0 || !raw_count) return known;
    const int x=box[0],y=top+box[1];
    if(x<0 || y<0 || width<=0 || height<=0 || x+width>image.width || y+visible>image.height) return -1;
    uint64_t bits[3]{},mask[3]{};
    int area=0; bool ink=false,red=false;
    for(int py=0;py<12;++py) {
        const int row=(2*py+1)*height/24;
        if(row>=visible) break;
        for(int px=0;px<13;++px) {
            const int col=(2*px+1)*width/26;
            auto p=image.at(x+col,y+row);
            const int id=py*13+px;
            const uint64_t bit=uint64_t(1)<<(id%64);
            mask[id/64]|=bit;
            if(image.ink(x+col,y+row)) {bits[id/64]|=bit;ink=true;}
            if(p[0]>125 && p[0]>p[image.dc]+48) red=true;
            ++area;
        }
    }
    if(!area) return known;
    return select_label(bits,mask,raw,raw_count,area,std::max(1.,area*.10),
                        std::max(1.,area*.018),cost,known,is_suit && ink ? int(red) : -1);
}
}

VISION_API bool vision_same_bytes(const uint8_t* left,const uint8_t* right,size_t size) {
    return left==right || std::memcmp(left,right,size)==0;
}

// Independent MSS grabs expose RGB as a reversed-channel view into BGRA.
// Compare the visible bytes of each row in place without materializing RGB copies.
VISION_API bool vision_same_rows(const uint8_t* left,const uint8_t* right,int height,
                                 int left_step,int right_step,size_t row_bytes) {
    for (int y=0;y<height;++y)
        if (std::memcmp(left+y*left_step,right+y*right_step,row_bytes)!=0) return false;
    return true;
}

VISION_API int vision_stock(const uint8_t* pixels,int width,int height,int dy,int dx,int dc) {
    if (!pixels || width<=0 || width>128 || height<=0) return -1;
    Pixels image{pixels,width,height,dy,dx,dc};
    std::array<bool,128> white{},blue{};
    bool any_blue=false;
    for (int x=0;x<width;++x) {
        int n_white=0,n_blue=0;
        for (int y=0;y<height;++y) {
            n_white+=image.white(x,y,205);
            auto pixel=image.at(x,y);
            n_blue+=(int(pixel[2*dc])-pixel[0]>60);
        }
        white[x]=(n_white*100>height*78);
        blue[x]=(n_blue*100>height*60);
        any_blue|=blue[x];
    }
    int count=0;
    for (int x=0;x<width;) {
        if (!white[x]) { ++x; continue; }
        while(x<width && white[x]) ++x;
        if (std::any_of(blue.begin()+x,blue.begin()+std::min(x+4,width),[](bool v){return v;})) ++count;
    }
    return count>5 || (!count && any_blue) ? -1 : count;
}

VISION_API int vision_column(const uint8_t* pixels,int width,int height,int dy,int dx,int dc,
                             const Layout* layout,const Glyph* ranks,int nr,const Glyph* suits,int ns,
                             const Glyph* raw_ranks,int nrr,const Glyph* raw_suits,int nrs,
                             const uint8_t* expected,int expected_count,int expected_backs,Result* out) {
    const auto& l=*layout;
    if (!pixels || !out || width<=0 || height<=0 || l.edge<0 || l.edge>=width ||
        l.min_face<=0 || l.min_gap<=0 || l.max_gap<l.min_gap) return 0;
    Pixels img{pixels,width,height,dy,dx,dc};
    int first=-1,last=-1,backs=0;
    for(int y=0;y<height;) {
        if(!img.white(l.edge,y,l.white)) {++y;continue;}
        int start=y++;
        while(y<height && img.white(l.edge,y,l.white)) ++y;
        last=y;
        if(first>=0) continue;
        if(y-start>=l.min_face) first=start;
        else if(y-start<=l.border_max) ++backs;
    }
    out->backs=backs; out->count=0;
    if(first<0) return backs==0;
    int dist=last-l.card_height-first;
    if(dist< -3) return 0;
    const bool one=std::abs(dist)<=3;
    const int inferred_lower=one?1:1+std::max(1,(dist-2+l.max_gap-1)/l.max_gap);
    const int inferred_upper=one?1:1+(dist+2)/l.min_gap;
    double best=std::numeric_limits<double>::infinity(),runner=best;
    int ys[104],cards[104];
    // Once a move is known, geometry supplies a strong prior. Test it against
    // *every* exposed rank and suit first, including fully visible flipped
    // cards. An exact expected length resolves equally plausible spacings.
    // Longer stacks may extend below the calibrated first-pass gap range.
    bool has_prior=expected && expected_count>0 && expected_backs==backs;
    for (int pass=has_prior?0:1;pass<2;++pass) {
      int lower=pass==0?expected_count:inferred_lower;
      int upper=pass==0?expected_count:inferred_upper;
      for(int count=lower;count<=std::min(104-backs,upper);++count) {
        if((count==1)!=one || (count>1 && dist<count-1)) continue;
        double cost=0;
        int j=0;
        for(;j<count;++j) {
            int top=first+(one?0:int(std::nearbyint(double(dist)*j/(count-1))));
            const int gap=j+1==count ? l.card_height :
                first+int(std::nearbyint(double(dist)*(j+1)/(count-1)))-top;
            int card=expected && count==expected_count && expected_backs==backs ? expected[j] : 255;
            int r=exposed_label(img,top,l.rank,gap,ranks,nr,raw_ranks,nrr,l,card<52?card%13:-1,false,cost);
            if(r<0) break;
            int s=l.suits==1?0:exposed_label(img,top,l.suit,gap,suits,ns,raw_suits,nrs,l,
                                             card<52?card/13:-1,true,cost);
            if(s<0 || s>=l.suits) break;
            ys[j]=top; cards[j]=13*s+r;
            if(pass==0 && card<52 && cards[j]!=card) break;
        }
        if(j!=count) continue;
        cost/=count;
        if(cost>=best) {runner=std::min(runner,cost);continue;}
        runner=best; best=cost;
        out->count=count;
        std::copy_n(ys,count,out->ys);std::copy_n(cards,count,out->cards);
        if(pass==0) return 1;
      }
    }
    return out->count>0 && runner-best>=.008;
}
