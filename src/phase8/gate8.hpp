#pragma once
#include "fair_io.hpp"
#include "p4.hpp"
inline void check8(int n,const char* src,const char* dst){
#ifdef PROCEDURAL_ONLY
 char cwd[4096];
 int cpus=parity::number("IOEQ_CPUS",8);
 parity::guard(getcwd(cwd,sizeof(cwd))&&(!getenv("RINGFUSE_UNIT_DIR")||std::string(cwd)==getenv("RINGFUSE_UNIT_DIR"))&&
  n==128&&cpus>=1&&cpus<=64&&getenv("CUDA_VISIBLE_DEVICES")&&!*getenv("CUDA_VISIBLE_DEVICES"),"test boundary");
 for(auto x:{src,dst})parity::guard(!strchr(x,'/')&&!strstr(x,".."),"test path");
#else
 (void)n;(void)src;(void)dst;p4::leased();
 parity::guard(parity::depth()==20&&parity::number("IOEQ_CPUS",20)==20,"parity");
#endif
}
