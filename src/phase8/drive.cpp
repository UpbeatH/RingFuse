#include "gate8.hpp"
#include <numeric>
#include <random>
#include <sys/stat.h>
int main(int argc,char**argv)try{
 using namespace parity;
 guard(argc==6,"src, receipt, O_DIRECT, random, seed");
 const bool direct=std::stoi(argv[3]), random=std::stoi(argv[4]);
 const int d=depth();
#ifdef PROCEDURAL_ONLY
 check8(128,argv[1],argv[2]);
#else
 p4::leased();guard(number("IOEQ_CPUS",0)==20,"CPU set");
#endif
 guard(!random||(!direct&&d==20),"random calibration");
 int fd=open(argv[1],O_RDONLY|O_CLOEXEC|O_NOFOLLOW|(direct?O_DIRECT:0));
 struct stat st{};guard(fd>=0&&!fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_size>0,"input");
 size_t n=st.st_size, p=random?30720:1048576,count=(n+p-1)/p;
 FairReader reader(d,p,direct);
 Aligned storage(d*p);
 std::vector<uint64_t> seq(count), tickets(d);
 std::iota(seq.begin(),seq.end(),0);
 if(random){std::mt19937_64 rng(std::stoull(argv[5]));std::shuffle(seq.begin(),seq.end(),rng);}
 uint64_t start=tick();
 for(size_t i=0;i<count;i++){
   size_t j=i%d,off=seq[i]*p;
   if(tickets[j])reader.wait(tickets[j]);
   tickets[j]=reader.submit({fd,off,std::min(p,n-off),storage.at(j*p)});
 }
 for(auto t:tickets)if(t)reader.wait(t);
 auto end=tick();guard(!close(fd),"close");
 p4::File out(argv[2],true);out.put(&n,sizeof(n));out.finish();
 reader.report(n);
 printf("{\"arm\":\"D\",\"requested_bytes\":%zu,\"hot_ns\":%lu,\"fsync_ns\":%lu}\n",n,end-start,out.end);
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
