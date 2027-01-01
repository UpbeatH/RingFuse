#include "io.cuh"
#include <chrono>
using namespace rf;
// Input is the complete component-major binary32 field. No offline rearrangement.
// Direct arithmetic on row-major planes, without tiling or full device residency.
struct RawRing {
 int n; const float *p;
 __device__ double val(int c,int z,int i) const {return p[(c*(T+2)+z%(T+2))*n*n+i];}
};
__global__ void rawmask(RawRing a,int z0,Query q,unsigned* out) {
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
static double stamp(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**argv)try{
 need(argc==9,"raw_gpu raw output n op tau nx ny nz");gate();
 int n=checked(std::stoi(argv[3])),k=std::stoi(argv[4]);
 need(k>=0&&k<=HELICITY,"operator");
 Query q{Kind(k),std::stod(argv[5]),{std::stod(argv[6]),std::stod(argv[7]),std::stod(argv[8])}};
 need(std::isfinite(q.tau),"threshold");for(auto x:q.dir)need(std::abs(x)<=1,"direction");
 const int area=n*n,depth=T+2,nw=T*area/32;
 File raw(argv[1]);need(raw.size==uint64_t(n)*area*12,"extent");
 File out(argv[2],true);
 double t=stamp();ck(cudaFree(nullptr));double init=stamp()-t;
 Dev<float> dev(3*depth*area);Dev<unsigned> words(nw);
 std::vector<unsigned> bits(nw);
 // One bounded pinned staging area for four consecutive planes.
 float* buf=nullptr;ck(cudaMallocHost(&buf,4*4*area));RawRing ring{n,dev.p};
 double hot=stamp();int loaded=0;
 uint64_t got=0,hits=0;
 for(int z=0;z<n;z+=T){
  int end=std::min(n,z+T+1);
  need(loaded==(z?z+1:0),"continuity");
  for(int c=0;c<3;c++){
   int first=loaded;
   while(first<end){
    int slot=first%depth,num=std::min(4,std::min(end-first,depth-slot));
    size_t bytes=size_t(num)*area*4;
    raw.get(buf,bytes,(uint64_t(c)*n+first)*area*4);
    ck(cudaMemcpy(dev.p+(c*depth+slot)*area,buf,bytes,cudaMemcpyHostToDevice));
    first+=num;got+=bytes;
   }
  }
  loaded=end;
  rawmask<<<T*area/256,256>>>(ring,z,q,words.p);
  ck(cudaGetLastError());words.out(bits.data(),nw);
  for(auto x:bits)hits+=__builtin_popcount(x);
  out.put(bits.data(),nw*4);
 }
 out.finish();
 double sec=stamp()-hot;
 need(got==raw.size&&loaded==n&&out.size==uint64_t(n)*area/8,"coverage");
 ck(cudaFreeHost(buf));
 printf("{\"arm\":\"Raw-GPU\",\"cuda_init_s\":%.9f,\"hot_s\":%.9f,\"mask_bytes\":%lu,\"hits\":%lu,\"requested_bytes\":%lu,\"raw_h2d\":%lu}\n",init,sec,out.size,hits,got,got);
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
