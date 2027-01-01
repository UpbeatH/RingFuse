#include "p4.hpp"
#include <omp.h>
namespace six {
using namespace p4;
constexpr int n=640,area=n*n;
constexpr uint64_t volume=uint64_t(n)*area;
constexpr uint64_t extent=volume*24;
struct Window{
 std::array<std::array<std::vector<float>,6>,3> buf;
 std::vector<unsigned char> packed;
 File &out;
 double threshold;
 int next=0;
 uint64_t hits=0;
 Window(File& out_,double cut):packed(area/8,0),out(out_),threshold(cut){
  require(std::isfinite(cut),"threshold");
  for(auto& plane:buf)for(auto& v:plane)v.resize(area);
  out.put(packed.data(),packed.size());
 }
 void push(int z){
  require(z==next++&&z<n,"plane order");
  if(z<2)return;
  auto& minus=buf[(z-2)%3];auto& cur=buf[(z-1)%3];auto& plus=buf[z%3];
  uint64_t count=0;
  #pragma omp parallel for schedule(static) reduction(+:count)
  for(int y=1;y<n-1;++y){
   for(int word=0;word<n;word+=8){
    unsigned char bits=0;
    for(int i=0;i<8;++i){
     int x=word+i;
     if(!x||x==n-1)continue;
     int k=y*n+x;
     auto d=[&](int c,int s){return (double(cur[c][k+s])-cur[c][k-s])*.5;};
     auto dz=[&](int c){return (double(plus[c][k])-minus[c][k])*.5;};
     double a=d(2,n)-dz(1),b=dz(0)-d(2,1),c=d(1,1)-d(0,n);
     double v=(a*cur[3][k]+b*cur[4][k])+c*cur[5][k];
     bits|=(v>threshold)<<i;
    }
    count+=__builtin_popcount(unsigned(bits));packed[(y*n+word)/8]=bits;
   }
  }
  out.put(packed.data(),packed.size());hits+=count;
 }
 void close(){
  require(next==n,"coverage");std::fill(packed.begin(),packed.end(),0);
  out.put(packed.data(),packed.size());out.finish();require(out.size==volume/8,"extent");
 }
};
}
#ifndef SIX_HDF
int main(int ac,char** av)try{
 using namespace six;
 leased();require(ac==4,"input output tau");
 File raw(av[1]),out(av[2],true);
 require(raw.size==extent,"expected six 640 cubed float fields");
 Window ring(out,std::stod(av[3]));
 auto start=ns();
 for(int z=0;z<n;z++){
  for(int c=0;c<6;c++)raw.get(ring.buf[z%3][c].data(),4*area,uint64_t(c*n+z)*4*area);
  ring.push(z);
 }
 ring.close();require(raw.bytes==extent,"complete input");stats("E1",out,start,ring.hits,raw.bytes);
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
#endif
