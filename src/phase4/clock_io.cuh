#pragma once
#include "rf.cuh"
#include "p4.hpp"
#include "burtscher_lc_codecs_v178.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>
#include <limits>
#include <stdexcept>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cerrno>
namespace rf {
using namespace burtscher_lc;
using Bytes=std::vector<uint8_t>;
inline void need(bool b,const char* s){if(!b)throw std::runtime_error(s);}
inline void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
inline void gate() {
 // Launcher must own the lease; refuse an unguarded manual invocation.
 const char* s=getenv("R01_LEASE_FD");
 need(s && *s && strspn(s,"0123456789")==strlen(s),"lease");
 int fd=std::stoi(s);struct stat a{},b{};
 need(fd>=3 && fstat(fd,&a)==0 && lstat((getenv("RINGFUSE_LOCK_FILE")?getenv("RINGFUSE_LOCK_FILE"):"./ringfuse.lock"),&b)==0 &&
     S_ISREG(b.st_mode) && a.st_dev==b.st_dev && a.st_ino==b.st_ino,"lease inode");
 std::string p="/proc/self/fdinfo/"+std::to_string(fd);
 FILE* f=fopen(p.c_str(),"r");need(f,"fdinfo");
 char row[512];bool ok=false;
 while(fgets(row,sizeof row,f)) if(!strncmp(row,"lock:",5) && strstr(row,"FLOCK") && strstr(row,"WRITE"))ok=true;
 fclose(f);need(ok,"missing exclusive lease");
}
struct File {
 int fd;uint64_t size=0,end=0;
 File(std::string p,bool write=false){
  fd=open(p.c_str(),O_CLOEXEC|O_NOFOLLOW|(write?(O_CREAT|O_EXCL|O_WRONLY):O_RDONLY),0600);
  if(fd<0)throw std::runtime_error(p+": "+strerror(errno));
  struct stat st;need(!fstat(fd,&st)&&S_ISREG(st.st_mode),"regular file");size=st.st_size;
 }
 File(const File&)=delete;
 ~File(){if(fd>=0)close(fd);}
 void get(void* b,size_t n,uint64_t off)const{
  need(off<=size && n<=size-off,"extent");
  while(n){ssize_t a=pread(fd,b,n,off);if(a<0&&errno==EINTR)continue;
   need(a>0,"short pread");n-=a;off+=a;b=(char*)b+a;}
 }
 void put(const void* b,size_t n){
  while(n){ssize_t a=write(fd,b,n);if(a<0&&errno==EINTR)continue;
   need(a>0,"short write");n-=a;size+=a;b=(const char*)b+a;}
 }
 void finish(){need(!fsync(fd),"fsync");end=p4::ns();int x=fd;fd=-1;need(!close(x),"close");}
};
template<class A> struct Dev {
 A* p=nullptr;size_t cap;
 Dev(size_t n):cap(n){if(n)ck(cudaMalloc(&p,n*sizeof(A)));}
 Dev(const Dev&)=delete;
 ~Dev(){if(p)cudaFree(p);}
 void in(const A* data,size_t n){need(n<=cap,"overrun");ck(cudaMemcpy(p,data,n*sizeof(A),cudaMemcpyHostToDevice));}
 void out(A* data,size_t n){need(n<=cap,"overrun");ck(cudaMemcpy(data,p,n*sizeof(A),cudaMemcpyDeviceToHost));}
};
constexpr unsigned magic=0x31465252;
struct Header{uint32_t marker,n,blocks;float eb;};
static_assert(sizeof(Header)==16);
inline int checked(int n){need(n==128||n==512||n==640,"dimension");return n;}
template<class A> inline A load(const uint8_t* p){A v;memcpy(&v,p,sizeof(A));return v;}
inline void framecheck(const uint8_t* p,size_t len,int tiles,bool pf,float eb){
 size_t h=pf?16:4;
 need(tiles>=1&&tiles<=batch&&len>=h+6*tiles,"header");
 if(pf)need(load<uint64_t>(p)==tiles*C*4 && load<float>(p+8)==eb,"PFPL header");
 else need(load<uint32_t>(p)==tiles*C*4,"FP header");
 size_t total=h+6*tiles;
 for(int i=0;i<3*tiles;++i){
  unsigned v=load<uint16_t>(p+h+2*i);
  need(v>0&&v<=V*4,"chunk size");total+=v;
 }
 need(total==len,"frame bytes");
}
struct Unpack {
 Dev<uint8_t> buf{batch*(C*4+32)+64};
 Dev<int> tmp{2};
 int blocks=query_lc_optimal_blocks_512();
 void decode(Bytes& b,int count,float eb,float* dst){
  framecheck(b.data(),b.size(),count,eb>0,eb);
  buf.in(b.data(),b.size());
  if(eb>0)pfpl_f32_abs_decode_stream(buf.p,dst,tmp.p,tmp.p+1,blocks,nullptr);
  else fpcompress_spratio_decode_stream(buf.p,dst,tmp.p,tmp.p+1,blocks,nullptr);
  ck(cudaGetLastError());
 }
};
}
