#include "coupled.hpp"
#include "../phase4/slab_build.hpp"
namespace slab {
struct Grid {
 const Layer* ring;
 int n;
 inline double val(int c,int z,int i)const{return ring[(z/S)%3].a[c][z%S*n*n+i];}
};
void query(const char* path,const char* dst,const Task& t){
 int n=t.n,area=n*n,N=n/S,count=S*area;
 require(t.op==0||t.op==1,"known operators only");
 auto start=ns();
 File ix(file(path,"index").c_str()),base(file(path,"rfslab").c_str()),col(file(path,"declared.f64").c_str()),out(dst,true);
 Hdr h;ix.get(&h,sizeof(h),0);
 require(h.magic==magic&&h.n==unsigned(n)&&std::isfinite(h.eb)&&h.eb>0,"header");
 std::vector<Slab> d(N);ix.get(d.data(),N*sizeof(Slab),sizeof(h));require(ix.bytes==ix.size,"index");
 Layer ring[3];for(auto& a:ring)a.init(n);
 auto load=[&](int s){
  Layer& v=ring[s%3];require(v.id==(s<3?-1:s-3),"sequence");
  v.id=s;v.patched=0;
  for(int c=0;c<3;c++){
   auto e=d[s].planes[c];
   require(e.off==base.bytes&&e.len<=unsigned(count*8+4096)&&std::isfinite(e.radius)&&e.radius>=0,"base");
   Buf encoded(e.len);base.get(encoded.data(),e.len,e.off);
   codec(v.a[c],n,h.eb,encoded,false);
  }
 };
  pair5::Aggregate result;
 std::vector<unsigned char> bits(area/8);std::vector<pair5::Totals> rows(n);
 std::vector<double> column(area);
 require(col.size==8ull*n*area,"declared column");
 load(0);
 for(int s=0;s<N;s++){
  if(s+1<N)load(s+1);
  for(int j=0;j<S;j++){
   col.get(column.data(),8*area,col.bytes);
   pair5::plane(Grid{ring,n},n,s*S+j,t.op,t.tau,out,result,bits,rows,column.data());
  }
 }
 require(base.bytes==base.size&&col.bytes==col.size&&out.size==uint64_t(area)*n/8,"extent");
 result.finish(out,"ZFP+declared",start,ix.bytes+base.bytes+col.bytes);
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==9,"archive mask n op tau 0 0 0");
 slab::query(av[1],av[2],p4::Task(av+3));return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
