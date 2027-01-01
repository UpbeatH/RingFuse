// Used in both mask contracts. Frame schedules depend only on shape and codec ABI.
#include "fair_io.hpp"
namespace parity {
struct Frame8 {uint64_t offset;uint32_t length;uint32_t raw;};
static_assert(sizeof(Frame8)==16);
struct Slot8 {int z,c,k,m;};
template<class Walk,class Finish>
void drain8(int fd,uint64_t extent,int n,int channels,int D,bool compressed,float* planes,
            uint64_t& events,Walk&& walk,Finish&& finish){
 using namespace burtscher_lc;
 using namespace rf;
 std::vector<Slot8> work;
 walk([&](int z,int c,int k,int m){work.push_back({z,c,k,m});});
 const size_t P=piece(),A=n*n;
 struct Segment {uint64_t off;uint32_t len,raw;float* dest;int z;bool last;};
 std::vector<Segment> jobs;
 std::vector<Frame8> table;
 FairReader io;
 if(compressed){
  for(auto s:work)if(s.c>=0)table.push_back({});
  size_t bytes=table.size()*sizeof(Frame8);
  need(extent>=bytes+16,"trailer");
  io.wait(io.submit({fd,extent-bytes,bytes,(char*)table.data()}));
 }
 uint64_t off=compressed?16:0,raw=0;
 size_t i=0;
 for(auto s:work){
  if(s.c<0){need(!jobs.empty()&&jobs.back().z==s.z,"slab end");jobs.back().last=true;continue;}
  float* dst=planes+(size_t(s.c)*D+s.k%D)*A;
  raw+=4*s.m;
  if(compressed){
   auto f=table.at(i++);
   need(f.offset==off&&f.raw==4u*s.m&&f.length>=8&&f.length<=kMaxSuperEncBytes+4&&f.length<=extent-off,"frame range");
   jobs.push_back({off,f.length,f.raw,dst,s.z,false});off+=f.length;
  }else{
   size_t b=(size_t(s.c)*n+s.k)*A*4;
   for(size_t j=0;j<size_t(s.m)*4;j+=P){
    unsigned len=std::min(P,s.m*4-j);
    jobs.push_back({b+j,len,len,dst+j/4,s.z,false});off+=len;
   }
  }
 }
 need(off+table.size()*sizeof(Frame8)==extent&&raw==uint64_t(channels)*n*A*4,"full field");
 int count=compressed?(P==262144?4:9):20;
 size_t pitch=compressed?kMaxSuperEncBytes+4096:P;
 uint8_t* host=nullptr;ck(cudaMallocHost(&host,count*pitch));
 Dev<uint8_t> pair(compressed?kMaxSuperEncBytes*2:0);
 Dev<int> tmp(compressed?2:0);int blocks=compressed?query_lc_optimal_blocks_512():0;
 struct Run {cudaEvent_t a,b;uint64_t ticket=0;bool live=false;};
 std::vector<Run> slots(count);
 auto retire=[&](Run& r){
  if(!r.live)return;
  ck(cudaEventSynchronize(r.b));
  float ms;ck(cudaEventElapsedTime(&ms,r.a,r.b));events+=llround(ms*1e6);r.live=false;
 };
 auto submit=[&](size_t j){
  if(j>=jobs.size())return;
  auto& s=jobs[j];int k=j%count;
  Req item{fd,s.off,s.len,(char*)host+pitch*k};slots[k].ticket=io.submit(item);
 };
 for(int j=0;j<count;j++){ck(cudaEventCreate(&slots[j].a));ck(cudaEventCreate(&slots[j].b));submit(j);}
 for(size_t j=0;j<jobs.size();j++){
  auto& s=jobs[j];auto& r=slots[j%count];auto p=host+(j%count)*pitch;
  io.wait(r.ticket);
  if(compressed){
   need(load<uint32_t>(p)==s.len-4&&load<uint32_t>(p+4)==s.raw&&s.raw%16384==0,"frame header");
   uint32_t chunks=s.raw/16384,total=8+chunks*2;need(total<=s.len,"short frame");
   for(unsigned k=0;k<chunks;k++){unsigned v=load<uint16_t>(p+8+2*k);need(v&&v<=16384,"chunk");total+=v;}
   need(total==s.len,"frame length");
  }
  ck(cudaEventRecord(r.a));
  if(compressed){
   auto device=pair.p+(j%2)*kMaxSuperEncBytes;
   ck(cudaMemcpyAsync(device,p+4,s.len-4,cudaMemcpyHostToDevice));
   fpcompress_spratio_decode_stream(device,s.dest,tmp.p,tmp.p+1,blocks,nullptr);ck(cudaGetLastError());
  }else ck(cudaMemcpyAsync(s.dest,p,s.len,cudaMemcpyHostToDevice));
  ck(cudaEventRecord(r.b));r.live=true;
  // Keep half a ring ahead of the consumer. Refill a retired slot only
  // after the copy and decoder that consumed its data have completed.
  if(j+1>=size_t(count/2)){
   size_t old=j+1-count/2;
   retire(slots[old%count]);submit(old+count);
  }
  if(s.last)finish(s.z);
 }
 for(auto& r:slots){retire(r);ck(cudaEventDestroy(r.a));ck(cudaEventDestroy(r.b));}
 ck(cudaFreeHost(host));
 io.report(extent-(compressed?16:0));
}
}
