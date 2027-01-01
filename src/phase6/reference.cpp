#include "system.hpp"
namespace dz{
using A=std::array<double,81>;
struct Threshold{double tau;uint64_t hits;};
void tops(const char* source,const char* output,int n,const char* input,int id){
 valid(n);need(id>=0&&id<40,"position");
 File question(input),out(output,true);A a;
 need(question.size==40*sizeof(A),"question length");question.take(&a,sizeof a,id*sizeof a);
 Field v(n,source);
 uint64_t pop=uint64_t(n-2)*(n-2)*(n-2);
 std::vector<double> values(pop);
 int m=n/8,u=m/2;
 std::vector<double> mx(m*m*m,-INFINITY),large(u*u*u,-INFINITY);
 uint64_t count=0;
 for(int base=0;base<n;base+=16){
  v.load(base);int bad=0;
  #pragma omp parallel for schedule(static) reduction(+:bad,count)
  for(int i=0;i<2*m*m;i++){
   int bx=i%m,by=i/m%m,bz=base/8+i/m/m;
   double best=-INFINITY;
   for(int z=std::max(8*bz,1);z<std::min(n-1,8*bz+8);z++)
    for(int y=std::max(8*by,1);y<std::min(n-1,8*by+8);y++)
     for(int x=std::max(8*bx,1);x<std::min(n-1,8*bx+8);x++){
      double g[9];
      for(int c=0;c<3;c++){
       auto t=v.ptr(x,y,z)+c*v.v;
       for(int k=0;k<3;k++){int s=k==0?1:(k==1?n:n*n);g[3*c+k]=(double(t[s])-t[-s])*.5;}
      }
      double score=0;
      for(int j=0;j<9;j++)for(int k=0;k<9;k++)score+=(g[j]*a[j*9+k])*g[k];
      values[((z-1)*(n-2)+y-1)*(n-2)+x-1]=score;
      ++count;bad+=!std::isfinite(score);best=std::max(best,score);
     }
   bad+=!std::isfinite(best);mx[(bz*m+by)*m+bx]=best;
  }
  need(!bad,"finite");
 }
 need(pop==count,"volume");
 for(int i=0;i<m*m*m;i++){
  int k=((i/(2*m*m))*u+(i/m%m)/2)*u+(i%m)/2;
  large[k]=std::max(large[k],mx[i]);
 }
 Threshold cuts[3];int pos=0;
 for(int t:{1,10,50}){
  auto k=pop-1-(pop*t+500)/1000;
  std::nth_element(values.begin(),values.begin()+k,values.end());double x=values[k];
  uint64_t a=0,b=0;
  #pragma omp parallel for schedule(static) reduction(+:a,b)
  for(size_t j=0;j<pop;j++){a+=values[j]>x;b+=values[j]>=x;}
  auto dist=[&](uint64_t k){return std::abs(int64_t(k)*1000-int64_t(t)*int64_t(pop));};
  cuts[pos++]=dist(a)<=dist(b)?Threshold{x,a}:Threshold{std::nextafter(x,-INFINITY),b};
 }
 out.put(cuts,sizeof cuts);out.put(mx.data(),mx.size()*8);out.put(large.data(),large.size()*8);
 out.finish();
 printf("{\"fsync_ns\":%lu,\"requested_bytes\":%lu,\"centers\":%lu,\"answer_bytes\":%lu,\"operator\":%d}\n",out.end,v.f.requested+question.requested,count,out.size,id);
}
}
int main(int ac,char** av)try{
 dz::need(ac==6,"source output width matrices operator");dz::tops(av[1],av[2],std::stoi(av[3]),av[4],std::stoi(av[5]));return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
