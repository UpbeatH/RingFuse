// Full fields. Four threshold-blind base encodings. No correction stream.
#pragma once
#include "p4.hpp"
#include <memory>
namespace base4 {
using namespace p4;
using V=std::vector<float>;
using U=unsigned char;
using Bytes=std::vector<U>;
constexpr int S=16;
constexpr unsigned magic=0x34424652;
struct Head{unsigned magic,n,kind,depth;double eps[3];};
enum{light=1,sz=2,duo=3,compact=4};
struct Meta{float mn,step;uint32_t offset;uint16_t width,n;};
static_assert(sizeof(Meta)==16);
inline Head read_header(File& in,int n){
 Head h{};in.get(&h,sizeof h,0);
 require(h.magic==magic&&h.n==unsigned(n)&&h.depth==S&&h.kind>=1&&h.kind<=4,"format");
 for(double e:h.eps)require(e>0&&std::isfinite(e),"EB");
 return h;
}
}
