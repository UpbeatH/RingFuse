#include "system.hpp"
#include "bounds.hpp"
namespace dz{
struct Input{
 Matrix A;Dual mix[2][3];D tau[3];
};
struct Index {
 std::vector<Raw> raw;std::vector<Range> range;
 std::vector<Z8> z8;std::vector<Z16> z16;
 std::vector<Half> q;
 const int m;uint64_t bytes=0;
 Index(int m,const std::string& stem):m(m){
  int l=m*m*m;
  raw.resize(l);range.resize(l);z8.resize(l);z16.resize(l);q.resize(l);
  items(stem+"0",raw,bytes);items(stem+"1",range,bytes);
  items(stem+"2",z8,bytes);items(stem+"3",z16,bytes);items(stem+"4",q,bytes);
 }
 void filter(const Input& p,File& out) const {
  // Store decisions only. The reference uses independent post-processing.
  using Word=std::array<uint16_t,3>;
  std::vector<Word> results(raw.size());
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(raw.size());i++){
   D hi[15];hi[0]=boxbound(p.A,grad(raw[i]));hi[1]=boxbound(p.A,grad(range[i]));
   hi[2]=hi[3]=inf;
   hi[4]=hi[5]=boxbound(p.A,grad(q[i]));
   Z8 compact;
   for(int h=0;h<8;h++)compact[h]=decode16(q[i].power[h]);
   for(int j=0;j<3;j++){
    hi[6+j]=bound(p.mix[0][j],z8[i],8);
    hi[9+j]=bound(p.mix[1][j],z16[i],16);
    hi[12+j]=bound(p.mix[0][j],compact,8);
    for(int a=0;a<3;a++)hi[2+a]=std::min(hi[2+a],hi[6+3*a+j]);
   }
   for(int k=0;k<3;k++){
    uint16_t v=0;
    for(int r=0;r<15;r++)v|=uint16_t(!(hi[r]<=p.tau[k]))<<r;
    results[i][k]=v;
   }
  }
  out.put(results.data(),sizeof(Word)*results.size());
 }
};
void run(const char* source,const char* result,int n,const char* tasks){
 valid(n);File in(tasks),out(result,true);
 std::array<Input,40> Q;
 static_assert(sizeof(Input)==8*(81+2*3*16+3),"config");
 need(in.size==sizeof Q,"size");in.take(Q.data(),sizeof Q,0);
 for(auto& p:Q){
  for(int i=0;i<81;i++)need(std::abs(p.A[i])<8&&p.A[i]==p.A[(i%9)*9+i/9],"symmetric");
  for(auto& dims:p.mix)for(auto& sol:dims)for(auto a:sol.w)need(std::isfinite(a)&&a>=0,"multiplier");
  for(auto t:p.tau)need(std::isfinite(t),"threshold");
 }
 uint64_t read=in.size;
 for(int k:{8,16}){
  Index idx(n/k,std::string(source)+"/"+std::to_string(k)+"_");read+=idx.bytes;
  for(auto &q:Q)idx.filter(q,out);
 }
 out.finish();
 printf("{\"fsync_ns\":%lu,\"requested_bytes\":%lu,\"answer_bytes\":%lu}\n",out.end,read,out.size);
}
}
int main(int ac,char** av)try{
 dz::need(ac==5,"index output n questions");dz::run(av[1],av[2],std::stoi(av[3]),av[4]);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
