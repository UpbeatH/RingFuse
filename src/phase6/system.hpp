#pragma once
#include <stdexcept>
#include <cmath>
#include <array>
#include <omp.h>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <exception>
#include <algorithm>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#include <cerrno>
#include <cfenv>
namespace dz {
inline void need(bool ok,const char* label){if(!ok)throw std::runtime_error(label);}
inline uint64_t ns(){timespec t;need(!clock_gettime(CLOCK_MONOTONIC,&t),"clock");return 1000000000ULL*t.tv_sec+t.tv_nsec;}
inline void lease(){
 struct stat a,b;need(!lstat((getenv("RINGFUSE_LOCK_FILE")?getenv("RINGFUSE_LOCK_FILE"):"./ringfuse.lock"),&a)&&!fstat(9,&b)&&S_ISREG(a.st_mode)&&a.st_ino==b.st_ino&&a.st_dev==b.st_dev,"lease");
 FILE* f=fopen("/proc/self/fdinfo/9","r");need(f,"fdinfo");
 char line[512];bool lock=false;
 while(fgets(line,sizeof line,f))if(!strncmp(line,"lock:",5)&&strstr(line,"FLOCK")&&strstr(line,"WRITE")&&strstr(line,"0 EOF"))lock=true;
 need(lock&&!fclose(f)&&fegetround()==FE_TONEAREST,"contract");
}
struct File {
 int fd;uint64_t size=0,requested=0,end=0;
 File(const char* name,bool create=false,bool direct=false){
  fd=open(name,O_NOFOLLOW|O_CLOEXEC|(direct?O_DIRECT:0)|(create?O_CREAT|O_WRONLY|O_EXCL:O_RDONLY),0600);
  struct stat s;need(fd>=0&&!fstat(fd,&s)&&S_ISREG(s.st_mode),"open");
  size=s.st_size;need(!direct||(fcntl(fd,F_GETFL)&O_DIRECT),"direct");
 }
 File(const File&)=delete;
 ~File(){if(fd>=0)close(fd);}
 void take(void* p,size_t n,uint64_t off){
  need(off<=size&&n<=size-off,"extent");requested+=n;
  while(n){
   auto k=pread(fd,p,n,off);
   if(k<0&&errno==EINTR)continue;
   need(k>0,"read");p=(char*)p+k;off+=k;n-=k;
  }
 }
 void put(const void* data,size_t n){
  size+=n;while(n){
   auto k=write(fd,data,n);
   if(k<0&&errno==EINTR)continue;
   need(k>0,"write");data=(const char*)data+k;n-=k;
  }
 }
 void finish(){
  struct stat s;need(!fsync(fd)&&!fstat(fd,&s)&&s.st_size>=0&&uint64_t(s.st_size)==size&&!close(fd),"sync");fd=-1;end=ns();
 }
};

struct Field {
 const int n,v,plane;
 File f;
 std::vector<float> a;
 Field(int n,const char* raw):n(n),v(n*n*18),plane(n*n),f(raw),a(3*v){
  need((n==512||n==640)&&f.size==12ULL*n*n*n,"source");
 }
 void load(int z){
  need(z%16==0&&z<n,"slab");
  int lo=std::max(z-1,0),hi=std::min(z+17,n);
  for(int i=0;i<3;i++){
   auto p=a.data()+i*v+(lo-(z-1))*plane;
   f.take(p,4ULL*plane*(hi-lo),4ULL*plane*(i*n+lo));
   for(int j=0;j<plane*(hi-lo);j++)need(std::isfinite(p[j]),"finite");
  }
 }
 const float* ptr(int x,int y,int z)const{return a.data()+(z%16+1)*plane+y*n+x;}
};
template<class C> inline void items(const std::string& path,std::vector<C>& a,uint64_t& read){
 File f(path.c_str());need(f.size==sizeof(C)*a.size(),"data shape");f.take(a.data(),f.size,0);read+=f.size;
}
inline void valid(int n){lease();need(n==512||n==640,"width");need(omp_get_max_threads()==20,"threads");}
}
