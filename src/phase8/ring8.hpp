#pragma once
#include "gate8.hpp"
#include <omp.h>
namespace p4 {
struct Plane {
 float *p=nullptr;
 float* data(){return p;}
 float& operator[](size_t k){return p[k];}
};
using Triple=std::array<Plane,3>;
class ThreePlane{
 const Task task;int n,area,next=0;std::vector<unsigned char> row;
 File& out;
 public:
 int capacity;parity::Aligned buf;std::vector<Triple> layer; uint64_t hits=0;
 ThreePlane(Task t,File& dest,int depth):task(t),n(t.n),area(n*n),row(area/8,0),out(dest),capacity(depth),buf(size_t(3)*area*depth*4),layer(depth){
  for(int z=0;z<capacity;z++)for(int k=0;k<3;k++)layer[z][k].p=(float*)buf.at(size_t(z*3+k)*area*4);
 
  out.put(row.data(),row.size());
 }
 void ready(int z){
  require(z==next++&&z<n,"plane sequence");
  if(z<2)return;
  auto& a=layer[(z-2)%capacity];auto& b=layer[(z-1)%capacity];auto& c=layer[z%capacity];
  uint64_t count=0;
  #pragma omp parallel for reduction(+:count) schedule(static)
  for(int y=1;y<n-1;y++){
   for(int j=0;j<n;j+=8){
    unsigned char mask=0;
    for(int k=0;k<8;++k){
     int x=j+k;if(x<1||x==n-1)continue;
     int idx=y*n+x;
     double grad[9];
     for(int i=0;i<3;i++){
      const float* p=b[i].data()+idx;
      grad[i*3]=(double(p[1])-p[-1])*.5;
      grad[i*3+1]=(double(p[n])-p[-n])*.5;
      grad[i*3+2]=(double(c[i][idx])-a[i][idx])*.5;
     }
     if(eval(grad,task,b[0][idx],b[1][idx],b[2][idx])>task.tau)mask|=1u<<k;
    }
    row[(y*n+j)/8]=mask;count+=__builtin_popcount(mask);
   }
  }
  hits+=count;out.put(row.data(),row.size());
 }
 void close(){
  require(next==n,"planes");std::fill(row.begin(),row.end(),0);
  out.put(row.data(),row.size());out.finish();
  require(out.size==uint64_t(n)*area/8,"output extent");
 }
};
}
