// Invoke the pinned upstream HPEZ CLI on actual 18 x n x n f32 slabs.
// Query receives *only* the serialized archive. All halo bytes are charged.
// Files passed to the CLI are in-scope, transient Linux memfds. Child cost
// and all data movement are included in the parent spawn -> mask fsync.
#include "p4.hpp"
#include <sys/mman.h>
#include <sys/wait.h>
#include <memory>
#include <cassert>
#include <limits>
#include <functional>
using namespace p4;
constexpr int D=16;
constexpr unsigned magic=0x50455135;
struct Header{unsigned code,side;double tol;};
struct Fd {
 int fd;
 std::string path;
 Fd(const char* s):fd(memfd_create(s,0)),path("/proc/self/fd/"+std::to_string(fd)){require(fd>=0,"memfd");}
 ~Fd(){close(fd);}
 void add(const void* ptr,size_t n){
  while(n){
   auto w=write(fd,ptr,n);if(w<0&&errno==EINTR)continue;require(w>0,"write");
   ptr=static_cast<const char*>(ptr)+w;n-=w;
  }
 }
 void readout(void* ptr,size_t n){
  require(lseek(fd,0,SEEK_SET)==0,"seek");
  while(n){
   auto r=read(fd,ptr,n);if(r<0&&errno==EINTR)continue;require(r>0,"read");
   ptr=static_cast<char*>(ptr)+r;n-=r;
  }
 }
 uint64_t length(){struct stat a{};require(fstat(fd,&a)==0&&a.st_size>0,"no CLI output");return a.st_size;}
};
void run(std::vector<std::string> cmd){
 std::vector<char*> ptr;for(auto& s:cmd)ptr.push_back(s.data());ptr.push_back(nullptr);
 pid_t pid=fork();require(pid>=0,"fork");
 if(pid==0){
  if(dup2(STDERR_FILENO,STDOUT_FILENO)<0)_exit(125);
  execv(ptr[0],ptr.data());_exit(126);
 }
 int rc=0;pid_t w;
 do w=waitpid(pid,&rc,0);while(w<0&&errno==EINTR);
 require(w==pid&&WIFEXITED(rc)&&!WEXITSTATUS(rc),"HPEZ CLI failed");
}
std::string number(double a){char buf[64];snprintf(buf,sizeof buf,"%.17g",a);return buf;}
void encode(const std::string& exe,const std::string& config,File& raw,File& out,int n){
 require(raw.size==raw_size(n),"field");size_t pl=4ull*n*n;
 std::vector<float> p(n*n);
 float lo=INFINITY,hi=-INFINITY;
 for(int z=0;z<n;z++){
  raw.get(p.data(),pl,z*pl);
  for(float x:p){require(std::isfinite(x),"input");lo=std::min(lo,x);hi=std::max(hi,x);}
 }
 double eb=(double(hi)-double(lo))*.001;
 require(eb>0&&std::isfinite(eb),"eb");
 Header g{magic,unsigned(n),eb};out.put(&g,sizeof g);
 for(int z=0;z<n;z+=D){
  Fd input("qpet-ingest"),output("qpet-encoded");
  for(int k=z-1;k<=z+D;k++){
   raw.get(p.data(),pl,pl*std::clamp(k,0,n-1));input.add(p.data(),pl);
  }
  require(input.length()==(D+2)*pl&&lseek(input.fd,0,SEEK_SET)==0,"input fd");
  run({exe,"-f","-i",input.path,"-z",output.path,"-3",std::to_string(n),std::to_string(n),
       std::to_string(D+2),"-c",config,"-q","0","-M","ABS",number(eb),"-m","ABS","-e",number(eb)});
  auto len=output.length();require(len<=(D+2)*pl*2+4096,"frame");
  std::vector<char> frame(len);output.readout(frame.data(),len);
  out.put(&len,sizeof len);out.put(frame.data(),len);
 }
 out.finish();
 printf("{\"build_end_ns\":%lu,\"source_bytes\":%lu,\"requested_bytes\":%lu,\"eb\":%.17g,\"archive_bytes\":%lu,\"cli_calls\":%d}\n",out.end,pl*n,raw.bytes,eb,out.size,n/D);
}
void query(const std::string& exe,File& input,File& out,int n,double tau){
 uint64_t start=ns(),hits=0,physical=0;
 int area=n*n,count=(D+2)*area;
 Header h;input.get(&h,sizeof h,0);require(h.code==magic&&h.side==unsigned(n)&&h.tol>0,"header");
 std::vector<unsigned char> mask(area*D/8);
 for(int z=0;z<n;z+=D){
  std::fill(mask.begin(),mask.end(),0);
  uint64_t len;input.get(&len,8,input.bytes);require(len>0&&len<=count*8ull+4096,"extent");
  Fd output("qpet-decoded");
  {
   Fd file("qpet-compressed");
   {
    std::vector<char> data(len);input.get(data.data(),len,input.bytes);file.add(data.data(),len);
   }
   require(lseek(file.fd,0,SEEK_SET)==0,"seek");
   run({exe,"-f","-s",file.path,"-x",output.path,"-b","-3",std::to_string(n),std::to_string(n),std::to_string(D+2)});
  }
  require(output.length()==4ull*count,"decoded extent");physical+=4ull*count;
  auto p=mmap(nullptr,4ull*count,PROT_READ,MAP_SHARED,output.fd,0);require(p!=MAP_FAILED,"map");
  auto a=static_cast<const float*>(p);
  for(int k=0;k<D;k++)if(z+k>0&&z+k+1<n){
   for(int y=1;y<n-1;y++)for(int x=1;x<n-1;x++){
    int j=k*area+y*n+x,i=j+area;
    double q=((double(a[i+1])+a[i-1])+(double(a[i+n])+a[i-n]))+(double(a[i+area])+a[i-area])-6.*a[i];
    require(std::isfinite(q),"nonfinite");
    if(q>tau){mask[j/8]|=1u<<(j%8);hits++;}
   }
  }
  require(munmap(p,4ull*count)==0,"unmap");out.put(mask.data(),mask.size());
 }
 require(input.bytes==input.size&&out.size==uint64_t(n)*area/8,"coverage");out.finish();
 printf("{\"arm\":\"QPET-Laplace\",\"requested_bytes\":%lu,\"cli_decode_bytes\":%lu,\"cli_calls\":%d,\"hits\":%lu,\"mask_bytes\":%lu,\"fsync_ns\":%lu,\"hot_ns\":%lu}\n",input.bytes,physical,n/D,hits,out.size,out.end,out.end-start);
}
int main(int ac,char** av)try{
 leased();require(ac==7,"hpez raw|archive output side build|query config|threshold");
 int n=dimension(std::stoi(av[4]));require(n==512||n==640,"real dimensions");
 File input(av[2]),out(av[3],true);
 if(!strcmp(av[5],"build"))encode(av[1],av[6],input,out,n);
 else{double tau=std::stod(av[6]);require(!strcmp(av[5],"query")&&std::isfinite(tau),"query");query(av[1],input,out,n,tau);}
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
