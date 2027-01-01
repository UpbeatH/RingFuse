// R01. Inner storage order [tile_z][tile_y][tile_x][component][z][y][x].
// State of one 16-plane slab is live until both adjacent slabs have consumed it.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
namespace rf {
constexpr int T=16, V=4096, C=3*V, batch=64;
enum Kind { Q, CURL2, PROJECTION2, STRAIN2, HELICITY };
struct Query { Kind kind; double tau, dir[3]; };
struct Entry { uint64_t off; uint32_t len; float eps[3]; };
struct Frame { uint64_t off; uint32_t len,tiles; };
static_assert(sizeof(Entry)==24 && sizeof(Frame)==16);
struct I { double l,h;
 __device__ I(double a=0):l(a),h(a){}
 __device__ I(double a,double b):l(a),h(b){}
};
__device__ inline I operator+(I a,I b){return {__dadd_rd(a.l,b.l),__dadd_ru(a.h,b.h)};}
__device__ inline I operator-(I a,I b){return {__dsub_rd(a.l,b.h),__dsub_ru(a.h,b.l)};}
__device__ inline I operator*(I a,I b){
 return {fmin(fmin(__dmul_rd(a.l,b.l),__dmul_rd(a.h,b.l)),fmin(__dmul_rd(a.l,b.h),__dmul_rd(a.h,b.h))),
         fmax(fmax(__dmul_ru(a.l,b.l),__dmul_ru(a.h,b.l)),fmax(__dmul_ru(a.l,b.h),__dmul_ru(a.h,b.h)))};
}
__device__ inline I sq(I x) {
 if(x.l>=0)return {__dmul_rd(x.l,x.l),__dmul_ru(x.h,x.h)};
 if(x.h<=0)return {__dmul_rd(x.h,x.h),__dmul_ru(x.l,x.l)};
 return {0.,fmax(__dmul_ru(x.l,x.l),__dmul_ru(x.h,x.h))};
}
__device__ inline double sq(double x){return __dmul_rn(x,x);}
struct Grid {
 int n; float *base, *precise; Entry *info; unsigned *want, *ready;
 __device__ int tile(int x,int y,int z) const {
  const int w=n/T; return ((z/T%3)*w+y/T)*w+x/T;
 }
 template<class A> __device__ A load(int x,int y,int z,int c,bool lossy) const {
  const int id=tile(x,y,z), j=id*C+c*V+(z%16)*256+(y%16)*16+x%16;
  if constexpr(sizeof(A)==sizeof(double)) return lossy?base[j]:precise[j];
  else {
   const double h=base[j], e=info[id].eps[c];
   return {__dsub_rd(h,e),__dadd_ru(h,e)};
  }
 }
 __device__ void mark(int x,int y,int z) const {
  int id=tile(x,y,z);
  if(!ready[id])atomicExch(want+id,1u);
 }
};
template<class A>
__device__ inline A op(Grid a,int x,int y,int z, Query q,bool lossy=false) {
 A g[9];
 #pragma unroll
 for(int c=0;c<3;++c){
  g[c*3]=(a.load<A>(x+1,y,z,c,lossy)-a.load<A>(x-1,y,z,c,lossy))*A(.5);
  g[c*3+1]=(a.load<A>(x,y+1,z,c,lossy)-a.load<A>(x,y-1,z,c,lossy))*A(.5);
  g[c*3+2]=(a.load<A>(x,y,z+1,c,lossy)-a.load<A>(x,y,z-1,c,lossy))*A(.5);
 }
 A r(0.);
 if(q.kind==Q || q.kind==STRAIN2) {
  #pragma unroll
  for(int i=0;i<9;i++){
   int k=(i%3)*3+i/3;
   if(q.kind==Q) r=r+(i==k?sq(g[i]):g[i]*g[k]);
   else r=r+sq((g[i]+g[k])*A(.5));
  }
  return q.kind==Q ? r*A(-.5):r;
 }
 A w[3]={g[7]-g[5],g[2]-g[6],g[3]-g[1]};
 #pragma unroll
 for(int c=0;c<3;c++){
  if(q.kind==CURL2)r=r+sq(w[c]);
  else r=r+w[c]*(q.kind==HELICITY?a.load<A>(x,y,z,c,lossy):A(q.dir[c]));
 }
 return q.kind==PROJECTION2?sq(r):r;
}
// Each word position maps to one voxel (32 positions per uint32_t).
// Outer faces have defined zero bits. Hit and ambiguity are distinct, never XORed.
enum Mode { CERT, REPAIR, RAW, LOSSY };
template<Mode mode>
__global__ void plane(Grid a,int slab,Query q,unsigned* mask,unsigned* pending) {
 int p=blockIdx.x*blockDim.x+threadIdx.x,n=a.n;
 int x=p%n,y=p/n%n,z=slab*T+p/(n*n),k=p/32;
 bool interior=x>0 && x<n-1 && y>0 && y<n-1 && z>0 && z<n-1;
 bool hit=false, ambiguous=false;
 if constexpr(mode==CERT){
  if(interior){
   I b=op<I>(a,x,y,z,q);
   hit=b.l>q.tau;
   ambiguous=!hit && !(b.h<=q.tau);
   if(ambiguous) {
    a.mark(x-1,y,z);a.mark(x+1,y,z);
    a.mark(x,y-1,z);a.mark(x,y+1,z);
    a.mark(x,y,z-1);a.mark(x,y,z+1);
    if(q.kind==HELICITY)a.mark(x,y,z);
   }
  }
 } else {
  if constexpr(mode==REPAIR)interior=interior && ((pending[k]>>(p%32))&1);
  if(interior)hit=op<double>(a,x,y,z,q,mode==LOSSY)>q.tau;
 }
 unsigned h=__ballot_sync(~0u,hit),u=__ballot_sync(~0u,ambiguous);
 if(!(p%32)){
  if constexpr(mode==REPAIR)mask[k]|=h;
  else mask[k]=h;
  if constexpr(mode==CERT)pending[k]=u;
 }
}
// ids name distinct slots found by the host scan of want[]. Cached exact tiles
// remain immutable. Certified cells in the next slab still see the PFPL image.
__global__ void recover(Grid a,const float* diff,const unsigned* ids){
 int b=blockIdx.x,slot=ids[b];
 for(int i=threadIdx.x;i<C;i+=blockDim.x) {
  int j=slot*C+i;
  a.precise[j]=__uint_as_float(__float_as_uint(a.base[j])^__float_as_uint(diff[b*C+i]));
 }
 if(threadIdx.x==0)a.ready[slot]=1;
}
}
