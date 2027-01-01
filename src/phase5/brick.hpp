#pragma once
#include "p4.hpp"
#include <memory>
#include <limits>
namespace shard5 {
using namespace p4;
// Domain faces do not participate in stencils. Edge replicas are real
// archive bytes. No dimensions other than the canonical n^3 are evaluated.
constexpr int L=64,H=L+2,V=H*H*H;
using U=unsigned char;
using Plane=std::vector<float>;
using Trip=std::array<Plane,3>;
inline int clamp(int x,int n){return std::min(std::max(x,0),n-1);}
struct Reader{
 File in;
 int n,s,cnt;
 Plane slab;
 double eb=0;
 Reader(const char* path,int side,int channels):in(path),n(side),s(n*n),cnt(channels),slab(uint64_t(cnt)*H*s){
  require((n==512||n==640)&&(cnt==1||cnt==3)&&in.size==raw_size(n),"input");
  Plane data(s);float lo=INFINITY,hi=-INFINITY;
  for(int i=0;i<cnt*n;i++){
   in.get(data.data(),4*s,4ull*i*s);
   for(float v:data){require(std::isfinite(v),"not finite");lo=std::min(lo,v);hi=std::max(hi,v);}
  }
  eb=.001*double(hi-lo);
  require(eb>0&&std::isfinite(eb)&&std::max(std::abs(lo),std::abs(hi))/eb<1e7,"tolerance");
 }
 void load(int z){
  for(int c=0;c<cnt;c++){
   int a=std::max(0,z-1),b=std::min(n,z+L+1);
   float* p=slab.data()+size_t(c)*H*s;
   in.get(p+(z==0?s:0),4ull*(b-a)*s,4ull*(c*n+a)*s);
   if(z==0)memcpy(p,p+s,4*s);
   if(z+L==n)memcpy(p+(H-1)*s,p+(H-2)*s,4*s);
  }
 }
 void gather(int c,int y,int x,Plane& v)const{
  require(c>=0&&c<cnt,"channel");v.resize(V);
  for(int j=0;j<H;j++)for(int k=0;k<H;k++){
   auto p=slab.data()+((c*H+j)*n+clamp(y+k-1,n))*n;
   auto q=v.data()+(j*H+k)*H;
   memcpy(q+1,p+x,L*sizeof(float));q[0]=p[clamp(x-1,n)];q[H-1]=p[clamp(x+L,n)];
  }
 }
};
struct Header{uint32_t magic,side,extent,channels;double eb;};
struct Mask{
 File out;
 int n;
 uint64_t hits=0;
 std::vector<U> buf;
 Mask(const char* path,int side):out(path,true),n(side),buf(size_t(L)*n*n/8){}
 template<class Fn>
 void update(int z,int y,int x,double tau,Fn score){
  for(int a=0;a<L;a++)for(int b=0;b<L;b++)for(int d=0;d<L;d++){
   if(a+z==0||a+z==n-1||b+y==0||b+y==n-1||d+x==0||d+x==n-1)continue;
   int i=((a+1)*H+b+1)*H+d+1;
   auto val=score(i);require(std::isfinite(val),"stencil");
   if(val>tau){
    int r=(a*n+b+y)*n+x+d;buf[r/8]|=1u<<(r%8);hits++;
   }
  }
 }
 void emit(){out.put(buf.data(),buf.size());std::fill(buf.begin(),buf.end(),0);}
};
}
