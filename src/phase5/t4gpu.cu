// Tier-1 only. 24A two pinned buffers and streams, 18A compact.
#include "base4.hpp"
#include "rf.cuh"
#include <stdexcept>
namespace base4 {
using rf::Query;using rf::Kind;using rf::CURL2;using rf::HELICITY;using rf::Q;
using rf::PROJECTION2;using rf::STRAIN2;using rf::sq;
inline void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct ThreeSlabs {
 int n; const float *p;
 __device__ double val(int c,int z,int i) const {return p[(c*(3*S)+z%(3*S))*n*n+i];}
};
__global__ void base_mask(ThreeSlabs a,int z0,Query q,unsigned* out) {
 int i=blockIdx.x*blockDim.x+threadIdx.x,n=a.n;
 int z=z0+i/(n*n),xy=i%(n*n),x=xy%n,y=xy/n;
 bool hit=false;
 if(x>0&&y>0&&z>0&&x<n-1&&y<n-1&&z<n-1) {
  double g[9];
  #pragma unroll
  for(int c=0;c<3;c++){
   g[3*c]=(a.val(c,z,xy+1)-a.val(c,z,xy-1))*.5;
   g[3*c+1]=(a.val(c,z,xy+n)-a.val(c,z,xy-n))*.5;
   g[3*c+2]=(a.val(c,z+1,xy)-a.val(c,z-1,xy))*.5;
  }
  double v=0;
  if(q.kind==Q||q.kind==STRAIN2){
   #pragma unroll
   for(int k=0;k<9;k++){
    double t=g[(k%3)*3+k/3];
    v+=q.kind==Q?g[k]*t:sq((g[k]+t)*.5);
   }
   if(q.kind==Q)v*=-.5;
  }else{
   double w[3]={g[7]-g[5],g[2]-g[6],g[3]-g[1]};
   #pragma unroll
   for(int c=0;c<3;c++)v+=w[c]*(q.kind==CURL2?w[c]:q.kind==HELICITY?a.val(c,z,xy):q.dir[c]);
   if(q.kind==PROJECTION2)v*=v;
  }
  hit=v>q.tau;
 }
 unsigned h=__ballot_sync(0xffffffffu,hit);if(!(i&31))out[i>>5]=h;
}

__global__ void unpack(const U* packet,int blocks,float* out){
 int bid=blockIdx.x,tid=threadIdx.x;
 Meta m=reinterpret_cast<const Meta*>(packet)[bid];
 unsigned t=tid*m.width;
 const U* p=packet+blocks*sizeof(Meta)+m.offset+(t>>3);
 unsigned v=unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16);
 unsigned code=(v>>(t&7))&((1u<<m.width)-1u);
 out[bid*256+tid]=__fadd_rn(m.mn,__fmul_rn(float(code),m.step));
}
void scan(const char* src,const char* dest,const Task& t){
 int n=t.n,area=n*n,count=S*area,blocks=count/256;
 File in(src),out(dest,true);auto h=read_header(in,n);
 require(h.kind==duo||h.kind==compact,"GPU layout");
 const int width=h.kind==duo?2:1;
 auto begin=ns();ck(cudaFree(nullptr));auto init=ns()-begin;
 U *stage[2]={},*pack[2]={};
 float* dev=nullptr;unsigned* mask=nullptr;
 size_t capacity=sizeof(Meta)*blocks+2ull*count+16;
 cudaStream_t stream[2];cudaEvent_t sent[2],used[2],first,last;
 ck(cudaEventCreate(&first));ck(cudaEventCreate(&last));
 for(int j=0;j<width;j++){
  ck(cudaStreamCreateWithFlags(&stream[j],cudaStreamNonBlocking));
  ck(cudaEventCreateWithFlags(&sent[j],cudaEventDisableTiming));
  ck(cudaEventCreateWithFlags(&used[j],cudaEventDisableTiming));
  ck(cudaMallocHost(&stage[j],capacity));
  ck(cudaMalloc(&pack[j],capacity));
 }
 ck(cudaMalloc(&dev,9ull*count*sizeof(float)));ck(cudaMalloc(&mask,count/8));
 std::vector<unsigned> buf(count/32);uint64_t hits=0;
 Query q{Kind(t.op),t.tau,{t.x,t.y,t.z}};
 auto compute=stream[0],io=stream[width-1];
 auto start=ns();ck(cudaEventRecord(first,compute));ck(cudaStreamWaitEvent(io,first,0));
 auto emit=[&](int z){
  ThreeSlabs v{n,dev};
  base_mask<<<count/256,256,0,compute>>>(v,z,q,mask);ck(cudaGetLastError());
  ck(cudaMemcpyAsync(buf.data(),mask,count/8,cudaMemcpyDeviceToHost,compute));
  ck(cudaStreamSynchronize(compute));out.put(buf.data(),count/8);
  for(auto a:buf)hits+=__builtin_popcount(a);
 };
 int ordinal=0;
 for(int k=0;k<n/S;k++){
  for(int c=0;c<3;c++,ordinal++){
   int slot=ordinal%width;
   if(ordinal>=width)ck(cudaEventSynchronize(sent[slot]));
   uint64_t len=0;in.get(&len,8,in.bytes);
   require(len>=blocks*sizeof(Meta)+16&&len<=capacity,"frame");
   in.get(stage[slot],len,in.bytes);
   size_t cursor=0;
   for(int i=0;i<blocks;i++){
    Meta m;memcpy(&m,stage[slot]+i*sizeof m,sizeof m);
    require(m.n==256&&m.width<=16&&m.offset==cursor&&std::isfinite(m.mn)&&m.step==float(2*h.eps[c]),"meta");
    cursor+=m.width*32;
   }
   require(sizeof(Meta)*blocks+cursor+16==len,"extent");
   if(ordinal>=width)ck(cudaStreamWaitEvent(io,used[slot],0));
   ck(cudaMemcpyAsync(pack[slot],stage[slot],len,cudaMemcpyHostToDevice,io));
   ck(cudaEventRecord(sent[slot],io));ck(cudaStreamWaitEvent(compute,sent[slot],0));
   unpack<<<blocks,256,0,compute>>>(pack[slot],blocks,dev+(c*3+k%3)*count);
   ck(cudaGetLastError());ck(cudaEventRecord(used[slot],compute));
  }
  if(k)emit((k-1)*S);
 }
 emit(n-S);
 ck(cudaEventRecord(last,compute));ck(cudaEventSynchronize(last));float disk_span;
 ck(cudaEventElapsedTime(&disk_span,first,last));
 out.finish();require(in.size==in.bytes&&out.size==uint64_t(n)*area/8,"coverage");
 printf("{\"arm\":\"%s\",\"mask_bytes\":%lu,\"hits\":%lu,\"requested_bytes\":%lu,\"fsync_ns\":%lu,\"hot_ns\":%lu,\"cuda_init_ns\":%lu,\"stream_span_includes_io_ms\":%.8g}\n",
        width==2?"GPUSlab-2S-base":"GPUSlab-Cmp-base",out.size,hits,in.bytes,out.end,out.end-start,init,double(disk_span));
 for(int j=0;j<width;j++){
  ck(cudaStreamDestroy(stream[j]));ck(cudaEventDestroy(sent[j]));ck(cudaEventDestroy(used[j]));
  ck(cudaFreeHost(stage[j]));ck(cudaFree(pack[j]));
 }
 ck(cudaEventDestroy(first));ck(cudaEventDestroy(last));ck(cudaFree(dev));ck(cudaFree(mask));
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==9,"input mask n op tau 0 0 0");
 base4::scan(av[1],av[2],p4::Task(av+3));return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
