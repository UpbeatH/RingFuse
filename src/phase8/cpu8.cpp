#include "ring8.hpp"
namespace p4 {
void stream(const char* src,const char* dst,const Task& t,bool direct){
 int n=t.n,A=n*n,slots=parity::piece()==262144?5:12;
 File in(src),out(dst,true);require(in.size==raw_size(n),"raw size");
 if(direct)require(!fcntl(in.fd,F_SETFL,fcntl(in.fd,F_GETFL)|O_DIRECT),"direct");
 auto start=ns();
 ThreePlane ring(t,out,slots);parity::FairReader io(parity::depth(),parity::piece(),direct);
 std::vector<std::array<uint64_t,3>> tickets(slots);
 auto prefetch=[&](int z){
  if(z>=n)return;
  for(int k=0;k<3;k++)tickets[z%slots][k]=io.submit({in.fd,uint64_t(k*n+z)*A*4,size_t(A)*4,(char*)ring.layer[z%slots][k].data()});
 };
 for(int z=0;z<slots;z++)prefetch(z);
 for(int z=0;z<n;z++){
  for(auto u:tickets[z%slots])io.wait(u);
  ring.ready(z);if(z>=2)prefetch(z-2+slots);
 }
 ring.close();io.report(in.size);stats(direct?"S1d":"S1",out,start,ring.hits,in.size);
}
}
int main(int ac,char**av)try{
 p4::require(ac==10,"src dest direct n op tau x y z");
 p4::Task t(av+4);check8(t.n,av[1],av[2]);
 p4::stream(av[1],av[2],t,std::stoi(av[3]));return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
