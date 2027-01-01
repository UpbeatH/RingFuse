#include "p4.hpp"
#include "burtscher_lc_codecs_v170.hpp"
#include "../phase3/io.cuh"
namespace direct6 {
using namespace rf;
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
constexpr int width=8, D=width+2;
struct SixRing{
 const float* q;
 __device__ double v(int c,int k,int xy) const {return q[(c*D+k%D)*640*640+xy];}
};
__global__ void curl_dot_e(SixRing r,int start,double tau,unsigned *out){
 constexpr int n=640;
 const int i=blockIdx.x*blockDim.x+threadIdx.x,z=start+i/(n*n),k=i%(n*n);
 const int x=k%n,y=k/n;
 bool yes=false;
 if(x>0&&x+1<n&&y>0&&y+1<n&&z>0&&z+1<n){
  double a=(r.v(2,z,k+n)-r.v(2,z,k-n))*.5-(r.v(1,z+1,k)-r.v(1,z-1,k))*.5;
  double b=(r.v(0,z+1,k)-r.v(0,z-1,k))*.5-(r.v(2,z,k+1)-r.v(2,z,k-1))*.5;
  double c=(r.v(1,z,k+1)-r.v(1,z,k-1))*.5-(r.v(0,z,k+n)-r.v(0,z,k-n))*.5;
  yes=((a*r.v(3,z,k)+b*r.v(4,z,k))+c*r.v(5,z,k))>tau;
 }
 unsigned bits=__ballot_sync(0xffffffffu,yes);
 if(!(i&31))out[i/32]=bits;
}
template<typename F> void walk(int n,F&& f){
 int old=0,area=n*n;
 for(int z=0;z<n;z+=width){
  int last=std::min(n,z+width+1);
  need(old==(z?z+1:0),"continuity");
  for(int c=0;c<6;c++){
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
 need(in.size==(2*p4::raw_size(n))&&kind==1,"ingest");
 Header h{0x36454650u,unsigned(n),unsigned(kind),0};out.put(&h,sizeof h);
 Codec codec;Dev<float> exact(kMaxSuperFloats);
 std::vector<float> data(kMaxSuperFloats),copy(kMaxSuperFloats);
 LcGpuStageEncoder enc(kMaxSuperFloats);
 Bytes b;
 walk(n,[&](int,int c,int k,int m){
  if(c<0)return;
  in.get(data.data(),m*4,uint64_t(c*n+k)*n*n*4);
  if(kind==2)b=fpcompress_spspeed_encode_gpu(data.data(),m);
  else enc.encode_fpcompress_spratio(data.data(),m,b);
  need(b.size()<=kMaxSuperEncBytes,"capacity");
  codec.decode(b.data(),b.size(),exact.p,m*4,kind==2,nullptr);
  exact.out(copy.data(),m);need(!memcmp(copy.data(),data.data(),m*4),"lossless");
  uint32_t len=b.size();out.put(&len,4);out.put(b.data(),len);
 });
 out.finish();need(in.size==in.bytes,"complete input");
 printf("{\"build_end_ns\":%lu,\"source_bytes\":%lu,\"archive_bytes\":%lu}\n",out.end,in.bytes,out.size);
}
void scan(const char* src,const char* dst,double tau,int kind){
 p4::File in(src),out(dst,true);
 const int n=640,area=n*n,nw=width*area/32;
 auto before=ns();ck(cudaFree(nullptr));auto init=ns()-before;
 Dev<float> chunk(6*D*area);Dev<unsigned> mask(nw);
 std::vector<unsigned> bits(nw);
 SixRing ring{chunk.p};
 uint8_t* buf=nullptr;ck(cudaMallocHost(&buf,kMaxSuperEncBytes));
 Codec codec;EventPair event;
 uint64_t hits=0,decoded=0;auto start=ns();
 if(kind){
  Header h;in.get(&h,sizeof h,0);
  need(h.tag==0x36454650u&&h.n==n&&h.kind==kind&&!h.reserved,"format");
 }else need(in.size==(2*p4::raw_size(n)),"raw extent");
 walk(n,[&](int z,int c,int k,int m){
  if(c>=0){
   float* slot=chunk.p+(c*D+k%D)*area;
   if(kind){
    uint32_t len=0;in.get(&len,4,in.bytes);need(len<=kMaxSuperEncBytes,"length");
    in.get(buf,len,in.bytes);codec.decode(buf,len,slot,m*4,kind==2,&event);
   }else{
    in.get(buf,m*4,uint64_t(c*n+k)*area*4);
    event.start();ck(cudaMemcpy(slot,buf,m*4,cudaMemcpyHostToDevice));event.stop();
   }
   decoded+=m*4;
  }else{
   event.start();curl_dot_e<<<width*area/256,256>>>(ring,z,tau,mask.p);ck(cudaGetLastError());
   mask.out(bits.data(),nw);event.stop();
   for(auto x:bits)hits+=__builtin_popcount(x);
   out.put(bits.data(),nw*4);
  }
 });
 out.finish();need(in.size==in.bytes&&decoded==(2*p4::raw_size(n))&&out.size==decoded/192,"coverage");
 ck(cudaFreeHost(buf));p4::stats(kind==0?"E2":kind==1?"E3-ratio":"E3-speed",out,start,hits,in.bytes,init,event.total);
}
}
int main(int ac,char**av)try{
 p4::leased();p4::require(ac==5,"input output kind tau|build");
 int code=std::stoi(av[3]);
 p4::require(code==0||code==1,"invalid kind");
 if(!strcmp(av[4],"build"))direct6::build(av[1],av[2],640,code);
 else{
  double tau=std::stod(av[4]);p4::require(std::isfinite(tau),"tau");
  direct6::scan(av[1],av[2],tau,code);
 }
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
