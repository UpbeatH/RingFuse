#include "coupled.hpp"
#include "burtscher_lc_codecs_v170.hpp"
// Reuse the reviewed 18-plane ring and binary64 stencil; no wrapper exec.
#define main g1_raw_uninvoked
#include "../phase3/raw_gpu.cu"
#undef main
namespace direct {
using namespace burtscher_lc;
using p4::ns;
struct EventPair{
 cudaEvent_t begin,end;uint64_t total=0;
 EventPair(){ck(cudaEventCreate(&begin));ck(cudaEventCreate(&end));}
 ~EventPair(){cudaEventDestroy(end);cudaEventDestroy(begin);}
 void start(){ck(cudaEventRecord(begin));}
 void stop(){ck(cudaEventRecord(end));ck(cudaEventSynchronize(end));float ms=0;ck(cudaEventElapsedTime(&ms,begin,end));total+=llround(ms*1e6);}
};
struct Codec{
 Dev<int> counter{2};int blocks=query_lc_optimal_blocks_512();
 Dev<uint8_t> blob{kMaxSuperEncBytes};
 void decode(const uint8_t* p,int len,float* dst,int size,bool speed,EventPair* event){
  need(size>0&&size%16384==0&&len>=4+size/8192&&load<int>(p)==size,"header");
  int bytes=4+size/8192;
  for(int i=0;i<size/16384;i++){
   int v=load<uint16_t>(p+4+2*i);need(v>0&&v<=16384,"chunk");bytes+=v;
  }
  need(bytes==len,"frame extent");
  if(event)event->start();
  blob.in(p,len);
  if(speed)need(!fpcompress_spspeed_decode_on_device(blob.p,dst,size,counter.p,blocks),"speed");
  else fpcompress_spratio_decode_stream(blob.p,dst,counter.p,counter.p+1,blocks,nullptr);
  ck(cudaGetLastError());
  if(event)event->stop();
 }
};
struct Header{uint32_t tag,n,kind,reserved;};
constexpr int D=T+2;
template<typename F> void walk(int n,F&& f){
 int old=0,area=n*n;
 for(int z=0;z<n;z+=T){
  int last=std::min(n,z+T+1);
  need(old==(z?z+1:0),"continuity");
  for(int c=0;c<3;c++){
   for(int k=old;k<last;){
    int cnt=std::min({int(kMaxSuperFloats)/area,D-k%D,last-k});
    need(cnt>0,"frame width");
    f(z,c,k,cnt*area);k+=cnt;
   }
  }
  old=last;f(z,-1,0,0);
 }
 need(old==n,"missing plane");
}

using pair5::Totals;
__global__ void coupled_mask(RawRing ring,int zbase,int op,double tau,unsigned* mask,Totals* rows){
 int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 int n=ring.n,z=zbase+r/n,y=r%n,lane=threadIdx.x%32;
 if(r>=T*n)return;
 Totals accum{};
 for(int x=lane;x<n;x+=32){
  bool hit=false;
  if(z&&y&&x&&x+1<n&&y+1<n&&z+1<n){
   auto p=pair5::coupled(ring,n,op,z,y*n+x);
   accum.add(p.integrals);hit=p.score>tau;
  }
  unsigned ballot=__ballot_sync(0xffffffffu,hit);
  if(!lane)mask[(r*n+x)/32]=ballot;
 }
 for(int d=16;d;d>>=1){
  Totals other{__shfl_down_sync(0xffffffffu,accum.w,d),__shfl_down_sync(0xffffffffu,accum.l,d),__shfl_down_sync(0xffffffffu,accum.h,d)};
  if(lane<d)accum.add(other);
 }
 if(!lane)rows[r]=accum;
}
void execute(const char* path,const char* dest,int kind,int n,int op,double tau){
 p4::File in(path),out(dest,true);int area=n*n,nw=T*area/32;
 uint64_t t0=ns();ck(cudaFree(nullptr));uint64_t init=ns()-t0;
 Dev<float> chunk(3*D*area);Dev<unsigned> mask(nw);
 Dev<Totals> partial(T*n);
 std::vector<unsigned> bits(nw);
 std::vector<Totals> rows(T*n);
 RawRing ring{n,chunk.p};
 uint8_t* buf=nullptr;ck(cudaMallocHost(&buf,kMaxSuperEncBytes));
 Codec codec;EventPair event;pair5::Aggregate result;
 uint64_t decoded=0;auto start=ns();
 if(kind){
  Header h;in.get(&h,sizeof h,0);
  need(h.tag==0x31454650u&&h.n==n&&h.kind==kind&&!h.reserved,"format");
 }else need(in.size==p4::raw_size(n),"raw extent");
 walk(n,[&](int z,int c,int k,int m){
  if(c>=0){
   float* slot=chunk.p+(c*D+k%D)*area;
   if(kind){
    uint32_t len=0;in.get(&len,4,in.bytes);need(len<=kMaxSuperEncBytes,"length");
    in.get(buf,len,in.bytes);codec.decode(buf,len,slot,m*4,false,&event);
   }else{
    in.get(buf,m*4,uint64_t(c*n+k)*area*4);
    event.start();ck(cudaMemcpy(slot,buf,m*4,cudaMemcpyHostToDevice));event.stop();
   }
   decoded+=m*4;
  }else{
   event.start();coupled_mask<<<T*n/8,256>>>(ring,z,op,tau,mask.p,partial.p);ck(cudaGetLastError());
   mask.out(bits.data(),nw);partial.out(rows.data(),T*n);event.stop();
   for(int j=0;j<T*n;j++)if(z+j/n&&z+j/n+1<n&&j%n&&j%n+1<n)result.total.add(rows[j]);
   for(auto x:bits)result.hits+=__builtin_popcount(x);
   out.put(bits.data(),nw*4);
  }
 });
 need(in.bytes==in.size&&decoded==p4::raw_size(n)&&out.size==decoded/96,"extent");
 result.finish(out,kind?"E3":"E2",start,in.bytes,init,event.total);ck(cudaFreeHost(buf));
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==7,"source dest kind n op tau");
 int kind=std::stoi(av[3]),n=p4::dimension(std::stoi(av[4])),op=std::stoi(av[5]);
 double tau=std::stod(av[6]);p4::require((kind==0||kind==1)&&(op==0||op==1)&&std::isfinite(tau),"args");
 direct::execute(av[1],av[2],kind,n,op,tau);return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
