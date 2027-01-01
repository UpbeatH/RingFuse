// Declared operator, hidden threshold. Fresh ingest, no oracle inputs.
#include "p4.hpp"
#include <omp.h>
using namespace p4;
int main(int ac,char** av)try{
 leased();require(ac==5,"raw output n op");int n=dimension(std::stoi(av[3])),op=std::stoi(av[4]);
 require(op==0||op==1,"declared only");
 File src(av[1]),dest(av[2],true);
 require(src.size==raw_size(n),"source");
 const int area=n*n;
 std::vector<float> ring(9*area);
 std::vector<double> q(area);
 dest.put(q.data(),area*8);
 for(int k=0;k<n;k++){
  for(int c=0;c<3;c++)src.get(ring.data()+(3*c+k%3)*area,area*4,4ull*(c*n+k)*area);
  if(k<2)continue;
  #pragma omp parallel for schedule(static)
  for(int y=1;y<n-1;y++){
   for(int x=1;x<n-1;x++){
    int i=y*n+x;
    double g[9];
    for(int c=0;c<3;c++){
     auto v=ring.data()+c*3*area+i;
     auto a=v+(k-1)%3*area;
     g[3*c]=(double(a[1])-a[-1])*.5;
     g[3*c+1]=(double(a[n])-a[-n])*.5;
     g[3*c+2]=(double(v[k%3*area])-v[(k-2)%3*area])*.5;
    }
    double r=0;
    if(op==0){
     for(int j=0;j<9;j++)r+=g[j]*g[3*(j%3)+j/3];
     r*=-.5;
    }else{
     double a=g[7]-g[5],b=g[2]-g[6],c=g[3]-g[1];
     r=(a*a+b*b)+c*c;
    }
    q[i]=r;
   }
  }
  dest.put(q.data(),area*8);
 }
 std::fill(q.begin(),q.end(),0.0);dest.put(q.data(),area*8);dest.finish();
 require(src.bytes==src.size&&dest.size==uint64_t(area)*n*8,"length");
 printf("{\"build_end_ns\":%lu,\"source_bytes\":%lu,\"archive_bytes\":%lu,\"declared_operator\":%d}\n",dest.end,src.bytes,dest.size,op);
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
