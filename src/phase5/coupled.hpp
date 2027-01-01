#pragma once
#include "../phase4/p4.hpp"
#ifdef __CUDACC__
#define PAIRFUN __device__ __forceinline__
#else
#define PAIRFUN inline
#endif
namespace pair5 {
struct Totals{
 double w,l,h;
 #ifdef __CUDACC__
 __host__ __device__
 #endif
 inline void add(const Totals& b){w+=b.w;l+=b.l;h+=b.h;}
};
struct Result{
 double score;
 Totals integrals;
};
template<class Grid>
PAIRFUN Result coupled(const Grid& grid,int n,int op,int z,int i){
 double g[9],v[3],lap=0;
 for(int c=0;c<3;c++){
  const double mid=grid.val(c,z,i),a=grid.val(c,z,i+1),b=grid.val(c,z,i-1);
  const double d=grid.val(c,z,i+n),e=grid.val(c,z,i-n),u=grid.val(c,z+1,i),t=grid.val(c,z-1,i);
  g[3*c]=(a-b)*0.5;g[3*c+1]=(d-e)*0.5;g[3*c+2]=(u-t)*0.5;v[c]=mid;
  double q=((a+b)+(d+e))+(t+u)-mid*6.;
  lap+=q*q;
 }
 double cx=g[7]-g[5],cy=g[2]-g[6],cz=g[3]-g[1];
 double w=(cx*cx+cy*cy)+cz*cz,h=(cx*v[0]+cy*v[1])+cz*v[2];
 double arg=w;
 if(!op){
  arg=0;
  for(int j=0;j<9;j++)arg+=g[j]*g[3*(j%3)+j/3];
  arg*=-.5;
 }
 return {arg,{w,lap,h}};
}
struct Aggregate {
 Totals total{};uint64_t hits=0;
 void finish(p4::File& out,const char* name,uint64_t begin,uint64_t rd,uint64_t init=0,uint64_t events=0){
  out.finish();
  p4::require(std::isfinite(total.w)&&std::isfinite(total.h)&&std::isfinite(total.l),"integrals");
  printf("{\"arm\":\"%s\",\"omega\":\"%a\",\"laplacian\":\"%a\",\"helicity\":\"%a\",\"hits\":%lu,\"requested_bytes\":%lu,\"mask_bytes\":%lu,\"fsync_ns\":%lu,\"hot_ns\":%lu,\"cuda_init_ns\":%lu,\"gpu_stream_event_ns\":%lu}\n",
   name,total.w,total.l,total.h,hits,rd,out.size,out.end,out.end-begin,init,events);
 }
};
#ifndef __CUDACC__
template<class Grid>
void plane(Grid grid,int n,int z,int op,double threshold,p4::File& out,Aggregate& result,
           std::vector<unsigned char>& mask,std::vector<Totals>& rows,const double* column=nullptr){
 std::fill(mask.begin(),mask.end(),0);
 if(z>0&&z<n-1){
  uint64_t hits=0;
  #pragma omp parallel for schedule(static) reduction(+:hits)
  for(int y=1;y<n-1;y++){
   Totals lane[32]={};
   for(int x=1;x<n-1;x++){
    int xy=y*n+x;
    auto r=coupled(grid,n,op,z,xy);lane[x%32].add(r.integrals);
    double s=column?column[xy]:r.score;
    if(s>threshold){mask[xy/8]|=1u<<(x%8);++hits;}
   }
   for(int d=16;d;d/=2)for(int x=0;x<d;x++)lane[x].add(lane[x+d]);
   rows[y]=lane[0];
  }
  result.hits+=hits;
  for(int y=1;y<n-1;y++)result.total.add(rows[y]);
 }
 out.put(mask.data(),mask.size());
}
#endif
}
#undef PAIRFUN
