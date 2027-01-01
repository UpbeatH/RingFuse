// Instantiate official INTERFACE target on native 3-D shards.
// The upstream CLIs read truth inside the same process as the query.
// Split those roles, retaining the original codec and operator bodies.
#include "brick.hpp"
#include <iostream>
#include <cassert>
#include <ctime>
#include "SZp_3D.hpp"
#include "utils.hpp"
namespace shard5 {
constexpr int B=6;
constexpr uint32_t TAG=0x5a533548;
constexpr int LIMIT=V*6+4096;
using Buf=std::vector<unsigned char>;
void encode(const char* raw,const char* dest,int n){
 Reader src(raw,n,3);File out(dest,true);
 Header h{TAG,unsigned(n),H,3,src.eb};out.put(&h,sizeof h);
 Plane tile;Buf payload(LIMIT);
 for(int z=0;z<n;z+=L){
  src.load(z);
  for(int y=0;y<n;y+=L)for(int x=0;x<n;x+=L)for(int c=0;c<3;c++){
   // Upstream's first axis is its x. Our first axis is z. Reverse the
   // component order as well. Curl squared is invariant under reflection.
   src.gather(2-c,y,x,tile);size_t len=0;
   SZp_compress(tile.data(),payload.data(),H,H,H,B,h.eb,len);
   require(len>0&&len<=LIMIT,"HSZ frame extent");out.put(&len,sizeof len);out.put(payload.data(),len);
  }
 }
 out.finish();
 printf("{\"archive_bytes\":%lu,\"source_bytes\":%lu,\"requested_bytes\":%lu,\"eb\":%.17g,\"build_end_ns\":%lu}\n",out.size,src.in.size,src.in.bytes,h.eb,out.end);
}
void query(const char* input,const char* output,int n,double tau,bool derivative){
 auto t=ns();File in(input);Mask m(output,n);
 Header h;in.get(&h,sizeof h,0);
 require(h.magic==TAG&&h.side==unsigned(n)&&h.extent==H&&h.channels==3&&std::isfinite(h.eb)&&h.eb>0,"HSZ header");
 std::array<Buf,3> bytes;std::array<U*,3> addr{};Trip v;
 for(auto& a:v)a.resize(V);
 for(int z=0;z<n;z+=L){
  for(int y=0;y<n;y+=L)for(int x=0;x<n;x+=L){
   for(int c=0;c<3;c++){
    size_t len;in.get(&len,sizeof len,in.bytes);require(len>0&&len<=LIMIT,"extent");
    bytes[c].resize(len+64);addr[c]=bytes[c].data();in.get(addr[c],len,in.bytes);
   }
   if(derivative)SZp_dxdydz(addr[2],H,H,H,B,h.eb,v[0].data(),v[1].data(),v[2].data(),decmpState::prePred);
   else SZp_curl(addr,H,H,H,B,h.eb,v[0].data(),v[1].data(),v[2].data(),decmpState::prePred);
   m.update(z,y,x,tau,[&](int i){
    double a=v[2][i],b=v[1][i],c=v[0][i];return (a*a+b*b)+c*c;
   });
  }
  m.emit();
 }
 m.out.finish();require(in.size==in.bytes&&m.out.size==uint64_t(n)*n*n/8,"coverage");
 stats(derivative?"HSZ-dxdydz":"HSZ-curl",m.out,t,m.hits,in.bytes);
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==5||ac==6,"input output side build|curl|gradient [tau]");
 int n=p4::dimension(std::stoi(av[3]));p4::require(n==512||n==640,"real data only");
 if(ac==5){p4::require(!strcmp(av[4],"build"),"build");shard5::encode(av[1],av[2],n);}
 else{
  auto tau=std::stod(av[5]);bool deriv=!strcmp(av[4],"gradient");
  p4::require((deriv||!strcmp(av[4],"curl"))&&std::isfinite(tau),"operator");
  shard5::query(av[1],av[2],n,tau,deriv);
 }
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
