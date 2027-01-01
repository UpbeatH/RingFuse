#pragma once
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <array>
#include <vector>
#include <algorithm>
#include <time.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cfenv>
namespace p4 {
inline void require(bool x,const char* m){if(!x)throw std::runtime_error(m);}
inline uint64_t ns(){timespec t{};require(clock_gettime(CLOCK_MONOTONIC,&t)==0,"clock");return 1000000000ULL*t.tv_sec+t.tv_nsec;}
inline void leased(){
 const char* v=getenv("R01_LEASE_FD");
 require(v && !strcmp(v,"9"),"lease number");
 struct stat a{},b{};require(!fstat(9,&a)&&!lstat((getenv("RINGFUSE_LOCK_FILE")?getenv("RINGFUSE_LOCK_FILE"):"./ringfuse.lock"),&b)&&
 S_ISREG(b.st_mode)&&a.st_ino==b.st_ino&&a.st_dev==b.st_dev,"route inode");
 FILE* f=fopen("/proc/self/fdinfo/9","r");require(f,"fdinfo");char line[512];bool held=false;
 while(fgets(line,sizeof line,f))if(!strncmp(line,"lock:",5)&&strstr(line,"FLOCK")&&strstr(line,"WRITE")&&strstr(line," 0 EOF"))held=true;
 fclose(f);require(held&&fegetround()==FE_TONEAREST,"lease or rounding mode");
}
struct File{
 int fd;uint64_t size=0,bytes=0,end=0;
 File(const char* path,bool create=false){
  fd=open(path,O_CLOEXEC|O_NOFOLLOW|(create?O_CREAT|O_WRONLY|O_EXCL:O_RDONLY),0600);
  if(fd<0)throw std::runtime_error(std::string(path)+": "+strerror(errno));
  struct stat s{};require(!fstat(fd,&s)&&S_ISREG(s.st_mode),"regular");size=s.st_size;
 }
 File(const File&)=delete;
 ~File(){if(fd>=0)close(fd);}
 void get(void* ptr,size_t n,uint64_t offset){
  require(offset<=size&&n<=size-offset,"over-read");
  while(n){ssize_t k=pread(fd,ptr,n,offset);if(k<0&&errno==EINTR)continue;
   require(k>0,"short read");bytes+=k;n-=k;ptr=(char*)ptr+k;offset+=k;}
 }
 void put(const void* ptr,size_t n){
  while(n){ssize_t k=write(fd,ptr,n);if(k<0&&errno==EINTR)continue;
   require(k>0,"short write");size+=k;n-=k;ptr=(const char*)ptr+k;}
 }
 void finish(){require(!fsync(fd),"fsync");end=ns();int x=fd;fd=-1;require(!close(x),"close");}
};
struct Task{
 int n,op;double tau,x,y,z;
 Task(char** a):n(std::stoi(a[0])),op(std::stoi(a[1])),tau(std::stod(a[2])),x(std::stod(a[3])),y(std::stod(a[4])),z(std::stod(a[5])){
  require((n==128||n==512||n==640)&&op>=0&&op<=4&&std::isfinite(tau)&&fabs(x)<=1&&fabs(y)<=1&&fabs(z)<=1,"parameters");
 }
};
inline double eval(const double* g,const Task& t,double u,double v,double w){
 double s=0;
 if(t.op==0||t.op==3){
  for(int k=0;k<9;k++){double a=g[k],b=g[k%3*3+k/3],c=(a+b)*.5;s+=(t.op==0?a*b:c*c);}
  return t.op==0?s*(-.5):s;
 }
 double a=g[7]-g[5],b=g[2]-g[6],c=g[3]-g[1];
 if(t.op==1)return (a*a+b*b)+c*c;
 if(t.op==2){double p=(a*t.x+b*t.y)+c*t.z;return p*p;}
 return (a*u+b*v)+c*w;
}
inline int dimension(int n){require(n==128||n==512||n==640,"n");return n;}
inline uint64_t raw_size(int n){return uint64_t(n)*n*n*12;}
inline void stats(const char* arm,const File& mask,uint64_t start,uint64_t hits,uint64_t bytes,uint64_t init=0,uint64_t busy=0){
 printf("{\"arm\":\"%s\",\"mask_bytes\":%lu,\"hits\":%lu,\"requested_bytes\":%lu,\"fsync_ns\":%lu,\"hot_ns\":%lu,\"cuda_init_ns\":%lu,\"gpu_stream_event_ns\":%lu}\n",
 arm,mask.size,hits,bytes,mask.end,mask.end-start,init,busy);
}
}
