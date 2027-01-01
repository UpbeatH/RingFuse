#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace dz {
using D=double;
using Matrix=std::array<double,81>;
inline void test(bool b,const char*s){if(!b)throw std::runtime_error(s);}
constexpr D inf=std::numeric_limits<double>::infinity();
inline D up(D a){return std::nextafter(a,inf);}
inline float upper(D a){
 test(!std::isnan(a),"finite input");
 if(a>std::numeric_limits<float>::max())return INFINITY;
 if(a< -std::numeric_limits<float>::max())return -std::numeric_limits<float>::max();
 float f=a;return f<a?std::nextafter(f,INFINITY):f;
}
inline uint16_t encode16(float x){
 test(x>=0,"positive");if(!x)return 0;
 uint32_t i;std::memcpy(&i,&x,4);return (i>>16)+bool(i&65535);
}
inline float decode16(uint16_t x){uint32_t i=uint32_t(x)<<16;float f;std::memcpy(&f,&i,4);return f;}
inline D decode8(uint8_t code){
 int e=(code>>2)&31,f=code&3;
 return (code&128?-1:1)*(e==31?inf:e?std::ldexp(4.+f,e-17):std::ldexp(double(f),-16));
}
inline uint8_t encode8(D x){
 test(!std::isnan(x),"NaN");
 static const auto lut=[](){
  std::array<D,125> a;for(int i=0;i<=124;i++)a[i]=decode8(i);
  return a;
 }();
 if(x<0)return 128+int(std::upper_bound(lut.begin(),lut.end(),-x)-lut.begin())-1;
 return uint8_t(std::lower_bound(lut.begin(),lut.end(),x)-lut.begin());
}
struct Half{uint16_t power[8];uint8_t range[18];};
static_assert(sizeof(Half)==34,"compact");
using Raw=std::array<float,6>;
using Range=std::array<float,18>;
using Z8=std::array<float,8>;using Z16=std::array<float,16>;
struct Box{D lo,hi;};
using R=std::array<Box,9>;
struct Gather {
 Raw raw;Range ranges;Z16 power{};
 Gather(){raw.fill(-INFINITY);ranges.fill(-INFINITY);}
 // Store upper endpoints of g and -g. Include the entirety of the stencil support.
 void add(const float* center,int row,int plane,int vol){
  D g[9];
  for(int k=0;k<3;k++){
   const float* p=center+k*vol;
   raw[2*k]=std::max(raw[2*k],p[0]);raw[2*k+1]=std::max(raw[2*k+1],-p[0]);
   for(int j=0;j<3;j++){
    int a=j==2?plane:j==1?row:1;
    float h=p[a],l=p[-a];
    raw[2*k]=std::max(raw[2*k],std::max(h,l));
    raw[2*k+1]=std::max(raw[2*k+1],std::max(-h,-l));
    D v=(D(h)-l)*.5;int pos=k*3+j;
    g[pos]=v;
    if(v>ranges[2*pos])ranges[2*pos]=upper(v);
    if(-v>ranges[2*pos+1])ranges[2*pos+1]=upper(-v);
   }
  }
  auto sq=[](D a){return a*a;};
  D x=g[7]-g[5],y=g[2]-g[6],z=g[3]-g[1];
  D norm=0.,sym=0.;
  for(int j=0;j<9;j++){
   norm+=sq(g[j]);sym+=sq(.5*(g[j]+g[j%3*3+j/3]));
  }
  // Inflate by an absolute allowance scaled by sum g_i^2. This covers double
  // rounding of the signed contractions even at cancellation, including the
  // subsequent summations. No binary64 underflow from f32 input differences.
  D a[16]={norm,sq(x)+sq(y)+sq(z),sym,sq(x),sq(y),sq(z),
   sq(g[0]+g[4]+g[8]),sq(g[0])+sq(g[4])+sq(g[8]),sq(g[5]+g[7]),
   sq(g[6]+g[2]),sq(g[1]+g[3]),sq(g[0]-g[4]),sq(g[4]-g[8]),
   sq(g[8]-g[0]),sq(x+y+z),sq(x-y+z)};
  for(int j=0;j<16;j++){
   D ceiling=a[j]+norm*0x1p-40;
   if(ceiling>power[j])power[j]=upper(ceiling);
  }
 }
 Half compact()const{
  Half t;
  for(int i=0;i<8;i++){t.power[i]=encode16(power[i]);test(decode16(t.power[i])>=power[i],"quant");}
  for(int i=0;i<18;i++){t.range[i]=encode8(ranges[i]);test(decode8(t.range[i])>=ranges[i],"quant");}
  return t;
 }
};
inline R grad(const Raw& x){
 R r;
 for(int i=0;i<9;i++){
  D magnitude=up((D(x[(i/3)*2])+x[(i/3)*2+1])*.5);
  r[i]={-magnitude,magnitude};
 }
 return r;
}
inline R grad(const Range& x){
 R r;for(int i=0;i<9;i++)r[i]={-D(x[2*i+1]),x[2*i]};return r;
}
inline R grad(const Half& h){
 R r;for(int i=0;i<9;i++)r[i]={-decode8(h.range[2*i+1]),decode8(h.range[2*i])};return r;
}
inline D boxbound(const Matrix& A,const R& s){
 D total=0,norm=0;
 for(int i=0;i<9;i++){
  Box p=s[i];
  if(!std::isfinite(p.hi)||!std::isfinite(p.lo))return inf;
  norm=up(norm+up(std::max(p.lo*p.lo,p.hi*p.hi)));
 }
 for(int i=0;i<9;i++)for(int j=i;j<9;j++){
  D c=A[9*i+j];if(!c)continue;
  Box p=s[i],q=s[j];
  if(i!=j)c*=2;
  D v;
  if(i==j){
   D x=c<0?(p.lo<=0&&p.hi>=0?0.:std::min(p.lo*p.lo,p.hi*p.hi)):std::max(p.lo*p.lo,p.hi*p.hi);
   v=c*(c<0?-up(-x):up(x));
  }else{
   v=std::max({(c*p.lo)*q.lo,(c*p.lo)*q.hi,(c*p.hi)*q.lo,(c*p.hi)*q.hi});
  }
  total+=v;
 }
 return up(total+0x1p-39*norm);
}
struct Dual{D w[16];};
template<typename Vector>
inline D bound(const Dual& sol,const Vector& maxima,int n){
 D total=0;
 for(int i=0;i<n;i++)if(sol.w[i]){
  D z=maxima[i];
  if(!std::isfinite(z))return inf;
  total+=sol.w[i]*z;
 }
 return up(total*(1.+0x1p-44));
}
}
