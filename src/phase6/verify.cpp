// Verification TU. No index or pruning code. Check every block and exact rank including tie cases.
#include "system.hpp"
namespace dz{
void verify_field(int n,const char* field,const char* packet,const char* result,const std::string& prefix){
 valid(n);
 File questions(packet),out(result,true),source(field);
 constexpr int B=40;
 struct Question{double A[9][9];};struct Cut{double tau;uint64_t hits;};
 Question q[B];Cut cuts[B][3];
 need(questions.size==sizeof q&&source.size==12ULL*n*n*n,"sizes");
 questions.take(q,sizeof q,0);
 const int m=n/8,u=m/2,nb=m*m*m,coarse=u*u*u;
 std::vector<File*> answers;uint64_t bytes=0;
 for(int k=0;k<B;k++){
  auto path=prefix+"/"+std::to_string(k);
  answers.push_back(new File(path.c_str()));auto& r=*answers.back();
  need(r.size==sizeof cuts[k]+8*(nb+coarse),"score size");r.take(cuts[k],sizeof cuts[k],0);
 }
 uint64_t hits[B][3]{},ties[B][3]{},geprev[B][3]{},total=0;
 int area=n*n,plane=m*m;std::vector<float> stack(18*3*area);
 double successors[B][3];for(int k=0;k<B;k++)for(int j=0;j<3;j++)successors[k][j]=std::nextafter(cuts[k][j].tau,INFINITY);
 for(int z0=0;z0<n;z0+=16){
  int a=z0==0?0:z0-1,b=z0+16==n?n:z0+17;
  for(int c=0;c<3;c++)source.take(stack.data()+(18*c+a-z0+1)*area,4ULL*(b-a)*area,(uint64_t(n)*c+a)*area*4);
  int broken=0;
  #pragma omp parallel for schedule(static) reduction(+:broken)
  for(int k=0;k<B;k++){
   std::vector<double> maxima(2*plane,-INFINITY),paired(u*u,-INFINITY);
   for(int z=std::max(1,z0);z<std::min(z0+16,n-1);z++)
    for(int y=1;y<n-1;y++)for(int x=1;x<n-1;x++){
     auto p=stack.data()+(z-z0+1)*area+y*n+x;
     double g[9];
     for(int d=0;d<3;d++){
      g[3*d]=(double(p[1])-p[-1])/2.;
      g[3*d+1]=(double(p[n])-p[-n])/2.;
      g[3*d+2]=(double(p[area])-p[-area])/2.;
      if(d!=2)p+=18*area;
     }
     double score=0;
     for(int j=0;j<81;j++)score+=q[k].A[j/9][j%9]*g[j/9]*g[j%9];
     for(int j=0;j<3;j++){
      double t=cuts[k][j].tau;
      hits[k][j]+=score>t;
      ties[k][j]+=score==t;
      geprev[k][j]+=score==successors[k][j];
     }
     int t=((z-z0)/8*m+y/8)*m+x/8,v=(y/16)*u+x/16;
     maxima[t]=std::max(maxima[t],score);
     paired[v]=std::max(paired[v],score);
    }
   std::vector<double> small(2*plane),large(u*u);
   auto& r=*answers[k];
   r.take(small.data(),small.size()*8,sizeof cuts[k]+8ULL*plane*(z0/8));
   r.take(large.data(),large.size()*8,sizeof cuts[k]+8ULL*(nb+u*u*(z0/16)));
   broken+=(small!=maxima||large!=paired);
  }
  need(!broken,"maxima");
  total+=uint64_t(n-2)*(n-2)*(std::min(z0+16,n-1)-std::max(z0,1));
 }
 need(total==uint64_t(n-2)*(n-2)*(n-2),"population");
 for(int k=0;k<B;k++){
  int j=0;
  for(int rate:{1,10,50}){
   need(std::isfinite(cuts[k][j].tau)&&cuts[k][j].hits==hits[k][j],"population");
   uint64_t t=(rate*total+500)/1000,high=hits[k][j],lo=high+ties[k][j];
   auto loss=[&](uint64_t v){return std::abs(int64_t(v*1000)-int64_t(total*rate));};
   bool direct=high<=t&&t<lo&&loss(high)<=loss(lo);
   bool lowered=high>t&&high-geprev[k][j]<=t&&loss(high)<loss(high-geprev[k][j]);
   need(direct||lowered,"rank rule");
   j++;
  }
  auto f=answers[k];bytes+=f->requested;need(f->requested==f->size,"ref coverage");delete f;
 }
 out.put(hits,sizeof hits);out.put(ties,sizeof ties);out.put(geprev,sizeof geprev);out.finish();
 printf("{\"fsync_ns\":%lu,\"requested_bytes\":%lu,\"centers_per_operator\":%lu,\"verified_maxima\":%lu}\n",out.end,bytes+questions.size+source.requested,total,uint64_t(B)*(nb+coarse));
}
}
int main(int ac,char** av)try{
 dz::need(ac==6,"field output n matrices scores");dz::verify_field(std::stoi(av[3]),av[1],av[4],av[2],av[5]);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
