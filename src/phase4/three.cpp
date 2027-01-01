#include "p4.hpp"
#include <omp.h>
namespace p4 {
using Plane=std::vector<float>;
using Triple=std::array<Plane,3>;
class ThreePlane{
 const Task task;int n,area,next=0;std::vector<unsigned char> row;
 File& out;
 public:
 Triple layer[3]; uint64_t hits=0;
 ThreePlane(Task t,File& dest):task(t),n(t.n),area(n*n),row(area/8,0),out(dest){
  for(auto& h:layer)for(auto& c:h)c.resize(area);
  out.put(row.data(),row.size());
 }
 void ready(int z){
  require(z==next++&&z<n,"plane sequence");
  if(z<2)return;
  auto& a=layer[(z+1)%3];auto& b=layer[(z+2)%3];auto& c=layer[z%3];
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
inline void raw(const char* path,const char* dest,const Task& t){
 int n=t.n,area=n*n;File in(path),out(dest,true);require(in.size==raw_size(n),"raw length");
 ThreePlane ring(t,out);
 auto start=ns();
 for(int z=0;z<n;z++){
  for(int k=0;k<3;k++)in.get(ring.layer[z%3][k].data(),area*4,uint64_t(k*n+z)*area*4);
  ring.ready(z);
 }
 ring.close();require(in.bytes==in.size,"read extent");stats("E1",out,start,ring.hits,in.bytes);
}
}
#ifndef WITH_HDF5
int main(int argc,char**argv)try{
 p4::leased();p4::require(argc==9,"E1 raw output n op tau nx ny nz");
 p4::raw(argv[1],argv[2],p4::Task(argv+3));return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
#endif
