#include "p4.hpp"
#include "burtscher_lc_codecs_v170.hpp"
// Reuse the reviewed 18-plane ring and binary64 stencil; no wrapper exec.
#define main g1_raw_uninvoked
#include "../phase3/raw_gpu.cu"
#undef main
#include "gpu_pipe8.cuh"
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
void build(const char* src,const char* dst,int n,int kind){
 p4::File in(src),out(dst,true);
 need(in.size==p4::raw_size(n)&&(kind==1||kind==2),"ingest");
 Header h{0x31454650u,unsigned(n),unsigned(kind),0};out.put(&h,sizeof h);
 Codec codec;EventPair validation;Dev<float> exact(kMaxSuperFloats);
 std::vector<float> data(kMaxSuperFloats),copy(kMaxSuperFloats);
 LcGpuStageEncoder enc(kMaxSuperFloats);
 Bytes b;std::vector<parity::Frame8> trailer;
 walk(n,[&](int,int c,int k,int m){
  if(c<0)return;
  in.get(data.data(),m*4,uint64_t(c*n+k)*n*n*4);
  if(kind==2)b=fpcompress_spspeed_encode_gpu(data.data(),m);
  else enc.encode_fpcompress_spratio(data.data(),m,b);
  need(b.size()<=kMaxSuperEncBytes,"capacity");
  codec.decode(b.data(),b.size(),exact.p,m*4,kind==2,&validation);
  exact.out(copy.data(),m);need(!memcmp(copy.data(),data.data(),m*4),"lossless");
  uint32_t len=b.size();trailer.push_back({out.size,len+4,unsigned(m*4)});out.put(&len,4);out.put(b.data(),len);
 });
 out.put(trailer.data(),trailer.size()*sizeof(parity::Frame8));out.finish();need(in.size==in.bytes,"complete input");
 printf("{\"build_end_ns\":%lu,\"source_bytes\":%lu,\"archive_bytes\":%lu,\"validation_h2d_decode_ns\":%lu,\"offset_table_bytes\":%lu}\n",out.end,in.bytes,out.size,validation.total,trailer.size()*sizeof(parity::Frame8));
}
void scan(const char* src,const char* dst,const p4::Task& t,int kind){
 p4::File in(src),out(dst,true);
 const int n=t.n,area=n*n,nw=T*area/32;
 auto before=ns();ck(cudaFree(nullptr));auto init=ns()-before;
 Dev<float> chunk(3*D*area);Dev<unsigned> mask(nw);
 std::vector<unsigned> bits(nw);
 RawRing ring{n,chunk.p};
 Query q{Kind(t.op),t.tau,{t.x,t.y,t.z}};
 EventPair event;uint64_t hits=0;
 parity::FairReader meta(parity::depth(),parity::piece(),false,true);
 auto start=ns();
 if(kind){
  Header h;meta.read({in.fd,0,sizeof h,(char*)&h});
  need(h.tag==0x31454650u&&h.n==n&&h.kind==kind&&!h.reserved,"format");
 }else need(in.size==p4::raw_size(n),"raw extent");
 if(kind)meta.report(16);
 parity::drain8(in.fd,in.size,n,3,D,kind,chunk.p,event.total,[&](auto f){walk(n,f);},[&](int z){
   event.start();rawmask<<<T*area/256,256>>>(ring,z,q,mask.p);ck(cudaGetLastError());
   mask.out(bits.data(),nw);event.stop();
   for(auto x:bits)hits+=__builtin_popcount(x);
   out.put(bits.data(),nw*4);
 });
 out.finish();need(out.size==p4::raw_size(n)/96,"coverage");
 p4::stats(kind?"S3":"S2",out,start,hits,in.size,init,event.total);
}
}
#ifndef LIB_ONLY8
int main(int ac,char**av)try{
 p4::leased();p4::require(ac==6||ac==10,"src dest kind n build|op tau dx dy dz");
 int k=std::stoi(av[3]);p4::require(k==1||(!k&&ac==10),"kind");
 if(ac==6){p4::require(!strcmp(av[5],"build"),"build");direct::build(av[1],av[2],p4::dimension(std::stoi(av[4])),k);}
 else direct::scan(av[1],av[2],p4::Task(av+4),k);
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
#endif
