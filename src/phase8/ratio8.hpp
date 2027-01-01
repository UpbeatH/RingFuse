#pragma once
#include <cstdlib>
#include <cstring>
#include <stdexcept>
inline double ratio8(){
 const char* arg=std::getenv("IOEQ_EB");
 if(arg)for(int i=0;i<3;++i){
  const char* modes[]={"1e-2","1e-3","1e-4"};
  if(!std::strcmp(modes[i],arg))return std::strtod(arg,nullptr);
 }
 throw std::runtime_error("missing frozen EB");
}
