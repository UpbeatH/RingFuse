#include "../phase4/p4.hpp"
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

__device__ __forceinline__ double scalar(const double* g,int op){
 if(op){
  double a=g[7]-g[5],b=g[2]-g[6],c=g[3]-g[1];
  return (a*a+b*b)+c*c;
 }
 double v=0;
 #pragma unroll
 for(int j=0;j<9;j++)v+=g[j]*g[j%3*3+j/3];
 return v*(-.5);
}
template<int phase>
__global__ void pass(RawRing ring,int z0,int op,double tau,double* grad,unsigned* mask){
 const int i=blockIdx.x*blockDim.x+threadIdx.x,n=ring.n;
 const int z=z0+i/(n*n),xy=i%(n*n),x=xy%n,y=xy/n;
 const size_t extent=size_t(n)*n*n,idx=size_t(z)*n*n+xy;
 bool core=x&&y&&z&&x<n-1&&y<n-1&&z<n-1;
 double g[9]={};
 if(phase!=2){
  if(core){
   #pragma unroll
   for(int c=0;c<3;c++){
    g[3*c]=(ring.val(c,z,xy+1)-ring.val(c,z,xy-1))*.5;
    g[3*c+1]=(ring.val(c,z,xy+n)-ring.val(c,z,xy-n))*.5;
    g[3*c+2]=(ring.val(c,z+1,xy)-ring.val(c,z-1,xy))*.5;
   }
  }
  if(phase==1){
   #pragma unroll
   for(int k=0;k<9;k++)grad[k*extent+idx]=g[k];
   return;
  }
 }else{
  #pragma unroll
  for(int k=0;k<9;k++)g[k]=grad[k*extent+idx];
 }
 unsigned word=__ballot_sync(0xffffffffu,core&&scalar(g,op)>tau);
 if(!(i&31))mask[i>>5]=word;
}
void compare(const char* path,const char* dest,bool materialize,int n,int op,double tau){
 uint64_t start=ns();
 p4::File in(path),out(dest,true);
 const int area=n*n,nw=T*area/32;
 auto tick=ns();ck(cudaFree(nullptr));auto init=ns()-tick;
 auto count=uint64_t(9)*area*n;
 size_t free0,total0,free1,total1;
 ck(cudaMemGetInfo(&free0,&total0));
 double* full=nullptr;
 if(materialize){
  need(free0>8*count+(2ull<<30),"free device capacity");
  ck(cudaMalloc(&full,8*count));
 }
 ck(cudaMemGetInfo(&free1,&total1));
 Dev<float> chunk(3*D*area);Dev<unsigned> mask(nw);std::vector<unsigned> bits(nw);
 RawRing ring{n,chunk.p};
 uint8_t* buf=nullptr;ck(cudaMallocHost(&buf,kMaxSuperEncBytes));
 Codec codec;EventPair event;
 uint64_t hits=0,decoded=0,fill=0,drained=0;
 Header h;in.get(&h,sizeof h,0);
 need(h.tag==0x31454650u&&h.n==n&&h.kind==1&&!h.reserved,"format");
 auto emit=[&](int z){
  need(drained==uint64_t(z)*area,"output cursor");
  mask.out(bits.data(),nw);event.stop();
  for(auto x:bits)hits+=__builtin_popcount(x);
  out.put(bits.data(),nw*4);drained+=uint64_t(T)*area;
 };
 walk(n,[&](int z,int c,int k,int m){
  if(c>=0){
   float* slot=chunk.p+(c*D+k%D)*area;
   uint32_t len=0;in.get(&len,4,in.bytes);need(len<=kMaxSuperEncBytes,"length");
   in.get(buf,len,in.bytes);codec.decode(buf,len,slot,m*4,false,&event);
   decoded+=m*4;
  }else{
   need(fill==uint64_t(z)*area,"slab order");
   event.start();
   if(materialize)pass<1><<<T*area/256,256>>>(ring,z,op,tau,full,nullptr);
   else pass<0><<<T*area/256,256>>>(ring,z,op,tau,nullptr,mask.p);
   ck(cudaGetLastError());fill+=uint64_t(T)*area;
   if(materialize)event.stop();else emit(z);
  }
 });
 need(fill==uint64_t(n)*area&&in.size==in.bytes&&decoded==p4::raw_size(n),"coverage");
 if(materialize){
  ck(cudaDeviceSynchronize());
  need(!out.size&&drained==0,"early output");
  for(int z=0;z<n;z+=T){
   event.start();pass<2><<<T*area/256,256>>>(RawRing{n,nullptr},z,op,tau,full,mask.p);
   ck(cudaGetLastError());emit(z);
  }
 }
 need(drained==fill&&out.size==decoded/96,"final mask");
 out.finish();
 printf("{\"arm\":\"%s\",\"fsync_ns\":%lu,\"hot_ns\":%lu,\"hits\":%lu,\"requested_bytes\":%lu,\"mask_bytes\":%lu,\"cuda_init_ns\":%lu,\"gpu_stream_event_ns\":%lu,\"derivative_allocation_bytes\":%lu,\"gpu_free_before\":%lu,\"gpu_free_after\":%lu,\"derivative_planes\":%u,\"decoded_bytes\":%lu}\n",
 materialize?"Mat3D":"Fused",out.end,out.end-start,hits,in.bytes,out.size,init,event.total,materialize?count*8:0,free0,free1,materialize?9*n:0,decoded);
 if(materialize)ck(cudaFree(full));ck(cudaFreeHost(buf));
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==7,"input output mode n op tau");
 int m=std::stoi(av[3]),n=p4::dimension(std::stoi(av[4])),op=std::stoi(av[5]);
 double tau=std::stod(av[6]);p4::require((m==0||m==1)&&(op==0||op==1)&&std::isfinite(tau),"parameters");
 direct::compare(av[1],av[2],m,n,op,tau);return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
