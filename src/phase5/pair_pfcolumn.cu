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
 void decode(const uint8_t* p,int len,float* dst,int size,float eb,EventPair* event){
  need(size>0&&size%16384==0&&len>=16+size/8192&&load<uint64_t>(p)==uint64_t(size)&&load<float>(p+8)==eb,"header");
  int bytes=16+size/8192;
  for(int i=0;i<size/16384;i++){
   int v=load<uint16_t>(p+16+2*i);need(v>0&&v<=16384,"chunk");bytes+=v;
  }
  need(bytes==len,"frame extent");
  if(event)event->start();
  blob.in(p,len);
  pfpl_f32_abs_decode_stream(blob.p,dst,counter.p,counter.p+1,blocks,nullptr);
  ck(cudaGetLastError());
  if(event)event->stop();
 }
};
struct Header{uint32_t tag,n,op;float eb;};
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
__global__ void coupled_mask(RawRing ring,int zbase,int op,double tau,unsigned* mask,Totals* rows,const double* column){
 int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 int n=ring.n,z=zbase+r/n,y=r%n,lane=threadIdx.x%32;
 if(r>=T*n)return;
 Totals accum{};
 for(int x=lane;x<n;x+=32){
  bool hit=false;
  if(z&&y&&x&&x+1<n&&y+1<n&&z+1<n){
   auto p=pair5::coupled(ring,n,op,z,y*n+x);
   accum.add(p.integrals);hit=column[r*n+x]>tau;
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
void execute(const char* path,const char* dest,int n,int op,double tau){
 std::string root=path;
 p4::File col((root+"/declared.f64").c_str());need(col.size==8ull*n*n*n,"column");
 std::vector<double> cpu(T*n*n);
 p4::File in((root+"/base").c_str()),out(dest,true);int area=n*n,nw=T*area/32;
 uint64_t t0=ns();ck(cudaFree(nullptr));uint64_t init=ns()-t0;
 Dev<double> scores(T*n*n);Dev<float> chunk(3*D*area);Dev<unsigned> mask(nw);
 Dev<Totals> partial(T*n);
 std::vector<unsigned> bits(nw);
 std::vector<Totals> rows(T*n);
 RawRing ring{n,chunk.p};
 uint8_t* buf=nullptr;ck(cudaMallocHost(&buf,kMaxSuperEncBytes));
 Codec codec;EventPair event;pair5::Aggregate result;
 uint64_t decoded=0;auto start=ns();
 Header h;in.get(&h,sizeof h,0);
 need(h.tag==0x31504650u&&h.n==unsigned(n)&&h.op==unsigned(op)&&h.eb>0&&std::isfinite(h.eb),"format");
 walk(n,[&](int z,int c,int k,int m){
  if(c>=0){
   float* slot=chunk.p+(c*D+k%D)*area;
   uint32_t len=0;in.get(&len,4,in.bytes);need(len<=kMaxSuperEncBytes,"length");
   in.get(buf,len,in.bytes);codec.decode(buf,len,slot,m*4,h.eb,&event);
   decoded+=m*4;
  }else{
   col.get(cpu.data(),T*area*8,col.bytes);
   event.start();scores.in(cpu.data(),T*area);coupled_mask<<<T*n/8,256>>>(ring,z,op,tau,mask.p,partial.p,scores.p);ck(cudaGetLastError());
   mask.out(bits.data(),nw);partial.out(rows.data(),T*n);event.stop();
   for(int j=0;j<T*n;j++)if(z+j/n&&z+j/n+1<n&&j%n&&j%n+1<n)result.total.add(rows[j]);
   for(auto x:bits)result.hits+=__builtin_popcount(x);
   out.put(bits.data(),nw*4);
  }
 });
 need(in.bytes==in.size&&decoded==p4::raw_size(n)&&out.size==decoded/96,"extent");
 result.finish(out,"PFPL+declared",start,in.bytes+col.bytes,init,event.total);ck(cudaFreeHost(buf));
}
void build(const char* path,const char* destination,int n,int op,float eb){
 p4::File in(path),out(destination,true);
 need(in.size==p4::raw_size(n)&&eb>0&&std::isfinite(eb),"source");
 Header hdr{0x31504650u,unsigned(n),unsigned(op),eb};out.put(&hdr,sizeof hdr);
 Codec codec;Dev<float> dec(kMaxSuperFloats);
 std::vector<float> data(kMaxSuperFloats),copy(kMaxSuperFloats);
 LcGpuStageEncoder enc(kMaxSuperFloats);Bytes b;
 double maxerr=0;uint64_t deviations=0;
 walk(n,[&](int,int c,int k,int m){
  if(c<0)return;
  in.get(data.data(),m*4,uint64_t(c*n+k)*n*n*4);
  ck(cudaMemset(enc.d_enc,0,16));
  enc.encode_pfpl_f32_abs(data.data(),m,eb,b);
  need(b.size()<=kMaxSuperEncBytes,"capacity");
  codec.decode(b.data(),b.size(),dec.p,m*4,eb,nullptr);dec.out(copy.data(),m);
  for(int i=0;i<m;i++){
   auto d=fabs(double(data[i])-copy[i]);need(std::isfinite(d),"nonfinite");maxerr=std::max(maxerr,d);deviations+=d>eb;
  }
  uint32_t len=b.size();out.put(&len,4);out.put(b.data(),len);
 });
 out.finish();need(in.bytes==in.size,"read all");
 printf("{\"build_end_ns\":%lu,\"source_bytes\":%lu,\"archive_bytes\":%lu,\"eb\":%.17g,\"max_error\":%.17g,\"over_eb\":%lu}\n",out.end,in.bytes,out.size,double(eb),maxerr,deviations);
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==7,"src dest n op build|query eb|tau");
 int n=p4::dimension(std::stoi(av[3])),op=std::stoi(av[4]);
 double param=std::stod(av[6]);p4::require((op==0||op==1)&&std::isfinite(param),"args");
 if(!strcmp(av[5],"build"))direct::build(av[1],av[2],n,op,float(param));
 else{p4::require(!strcmp(av[5],"query"),"mode");direct::execute(av[1],av[2],n,op,param);}
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
