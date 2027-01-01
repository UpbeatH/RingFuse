#include "slab_build.hpp"
namespace slab {
using U=unsigned char;
using D=__m512d;
constexpr int rd=_MM_FROUND_TO_NEG_INF|_MM_FROUND_NO_EXC,ru=_MM_FROUND_TO_POS_INF|_MM_FROUND_NO_EXC;
inline D val(const float *p){return _mm512_cvtps_pd(_mm256_loadu_ps(p));}
struct I{D a,b;};
inline I operator+(I x,I y){return {_mm512_add_round_pd(x.a,y.a,rd),_mm512_add_round_pd(x.b,y.b,ru)};}
inline I operator-(I x,I y){return {_mm512_sub_round_pd(x.a,y.b,rd),_mm512_sub_round_pd(x.b,y.a,ru)};}
inline I operator*(I x,I y){
 auto mn=[](D a,D b){return _mm512_min_pd(a,b);};auto mx=[](D a,D b){return _mm512_max_pd(a,b);};
 return {mn(mn(_mm512_mul_round_pd(x.a,y.a,rd),_mm512_mul_round_pd(x.a,y.b,rd)),
            mn(_mm512_mul_round_pd(x.b,y.a,rd),_mm512_mul_round_pd(x.b,y.b,rd))),
         mx(mx(_mm512_mul_round_pd(x.a,y.a,ru),_mm512_mul_round_pd(x.a,y.b,ru)),
            mx(_mm512_mul_round_pd(x.b,y.a,ru),_mm512_mul_round_pd(x.b,y.b,ru)))};
}
inline I sqr(I x){
 D a=_mm512_mul_round_pd(x.a,x.a,rd),b=_mm512_mul_round_pd(x.b,x.b,rd),zero=_mm512_setzero_pd();
 auto cross=_mm512_cmp_pd_mask(x.a,zero,_CMP_LE_OQ)&_mm512_cmp_pd_mask(x.b,zero,_CMP_GE_OQ);
 return {_mm512_mask_mov_pd(_mm512_min_pd(a,b),cross,zero),
   _mm512_max_pd(_mm512_mul_round_pd(x.a,x.a,ru),_mm512_mul_round_pd(x.b,x.b,ru))};
}
struct Row{
 const float* p[3][3];int n;
 I test(int x,const double* eps,int op)const{
  I g[9];auto half=_mm512_set1_pd(.5),zero=_mm512_setzero_pd();
  for(int i=0;i<3;i++){
   auto bound=[&](const float* a){
    D v=val(a),e=_mm512_set1_pd(eps[i]);
    return I{_mm512_sub_round_pd(v,e,rd),_mm512_add_round_pd(v,e,ru)};
   };
   auto diff=[&](const float* r,const float* l){
    auto z=bound(r)-bound(l);
    return I{_mm512_mul_round_pd(z.a,half,rd),_mm512_mul_round_pd(z.b,half,ru)};
   };
   auto c=p[i][1]+x;g[3*i]=diff(c+1,c-1);g[3*i+1]=diff(c+n,c-n);g[3*i+2]=diff(p[i][2]+x,p[i][0]+x);
  }
  if(op==1)return (sqr(g[7]-g[5])+sqr(g[2]-g[6]))+sqr(g[3]-g[1]);
  I q{zero,zero};
  for(int i=0;i<9;i++){int k=(i%3)*3+i/3;q=q+(k==i?sqr(g[i]):g[i]*g[k]);}
  auto f=_mm512_set1_pd(-.5);
  return {_mm512_mul_round_pd(q.b,f,rd),_mm512_mul_round_pd(q.a,f,ru)};
 }
 bool exact(int x,const Task& t)const{
  double g[9];
  for(int c=0;c<3;c++){
   auto a=p[c][1]+x;
   g[c*3]=(double(a[1])-a[-1])*.5;
   g[c*3+1]=(double(a[n])-a[-n])*.5;
   g[c*3+2]=(double(p[c][2][x])-p[c][0][x])*.5;
  }
  return eval(g,t,0,0,0)>t.tau;
 }
};
void query(const char* path,const char* dst,const Task& t,bool hierarchical){
 int n=t.n,area=n*n,N=n/S,count=S*area;
 require(t.op==0||t.op==1,"known operators only");
 auto start=ns();
 File ix(file(path,"index").c_str()),base(file(path,"rfslab").c_str()),res(file(path,"rfres").c_str()),out(dst,true);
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
 auto row=[&](int z,int y){
  Row a{};a.n=n;
  for(int j=0;j<3;j++){
   int l=z+j-1;auto& v=ring[(l/S)%3];require(v.id==l/S,"lost plane");
   for(int c=0;c<3;c++)a.p[c][j]=v.a[c].data()+(l%S*n+y)*n;
  }
  return a;
 };
 uint64_t hits=0,undecided=0,quads=0,repaired=0,nonempty=0,groups=0;
 static_assert(S==8,"8x8x8 summary");
 const int groups_per_slab=count/512;
 Buf flat(hierarchical?0:count),upper(hierarchical?groups_per_slab/4:0);
 uint64_t uniform_pos=0,flat_bytes=0;
 
 Buf mask(count/8),pending(count/8);
 load(0);
 for(int s=0;s<N;s++){
  if(s+1<N)load(s+1);
  double eps[3]={};int lo=std::max(0,s-1),hi=std::min(N-1,s+1);
  for(int i=lo;i<=hi;i++)for(int c=0;c<3;c++)eps[c]=std::max(eps[c],double(d[i].planes[c].radius));
  std::fill(mask.begin(),mask.end(),0);std::fill(pending.begin(),pending.end(),0);
  unsigned need=0;
  #pragma omp parallel for schedule(static) reduction(|:need) reduction(+:undecided)
  for(int r=0;r<S*n;r++){
   int y=r%n,z=s*S+r/n;if(!y||y==n-1||!z||z==n-1)continue;
   auto a=row(z,y);D tau=_mm512_set1_pd(t.tau);
   for(int x=0;x<n;x+=8){
    int i=(r*n+x)/8;
    I b=a.test(x,eps,t.op);
    U valid=x==0?0xfe:x+8==n?0x7f:0xff;
    U h=_mm512_cmp_pd_mask(b.a,tau,_CMP_GT_OQ)&valid;
    U u=valid&~h&~_mm512_cmp_pd_mask(b.b,tau,_CMP_LE_OQ);
    mask[i]=h;pending[i]=u;
    if(!u)continue;
    undecided+=__builtin_popcount(u);
    int qt=2*(y>=n/2)+(x>=n/2);
    need|=1u<<(4+qt);
    if((x==n/2&&(u&1))||(x+8==n/2&&(u&128)))need|=1u<<(4+(qt^1));
    if(y==n/2||y==n/2-1)need|=1u<<(4+(qt^2));
    if(r/n==0)need|=1u<<qt;
    if(r/n==S-1)need|=1u<<(8+qt);
   }
  }
  for(int j=lo;j<=hi;j++){
   Layer& v=ring[j%3];int want=((need>>(4*(j-s+1)))&15)&~v.patched;
   if(!want)continue;
   Buf header(36);auto offset=d[j].residual;res.get(header.data(),36,offset);require(!word(header.data()),"codec");
   uint32_t cur=36;
   for(int q=0;q<4;q++){
    auto len=word(&header[20+q*4]);require(word(&header[4+q*4])==unsigned(count/4)&&len<=unsigned(count*5),"length");
    if(want&(1<<q)){
     Buf p(len);res.get(p.data(),p.size(),offset+cur);apply(n,q,v,p);v.patched|=1<<q;quads++;
    }
    cur+=len;
   }
   require(cur==d[j].size,"packet extent");
  }
  // Same compressed archive and interval test for both layouts.
  // Resolve every pending lane before committing its final sign.
  auto complete=[&](int r,int x)->U{
   int i=(r*n+x)/8;
   U result=mask[i];
   if(pending[i]){
    auto a=row(s*S+r/n,r%n);
    for(unsigned bits=pending[i];bits;bits&=bits-1){
     int j=__builtin_ctz(bits);
     if(a.exact(x+j,t))result|=1u<<j;
    }
   }
   return result;
  };
  if(!hierarchical){
   flat_bytes+=count;
   #pragma omp parallel for schedule(static) reduction(+:repaired)
   for(int r=0;r<S*n;r++)for(int x=0;x<n;x+=8){
    int off=r*n+x;
    U bits=complete(r,x);
    repaired+=__builtin_popcount(pending[off/8]);
    for(int k=0;k<8;k++)flat[off+k]=(bits>>k)&1;
   }
   #pragma omp parallel for schedule(static) reduction(+:hits)
   for(int i=0;i<count/8;i++){
    U bits=0;
    for(int k=0;k<8;k++)bits|=flat[8*i+k]<<k;
    mask[i]=bits;hits+=__builtin_popcount(bits);
   }
  }else{
   // Each team member owns a contiguous range of summary bytes
   // plus a private 64-byte stream for mixed cubes. No writer index.
   groups+=upper.size();
   #pragma omp parallel reduction(+:repaired,nonempty,hits,uniform_pos)
   {
    int tid=omp_get_thread_num(),threads=omp_get_num_threads();
    int first=tid*int(upper.size())/threads,last=(tid+1)*int(upper.size())/threads;
    Buf mixed;
    for(int j=first;j<last;j++){
     U state=0;
     for(int k=0;k<4;k++){
      int g=4*j+k,y0=(g/(n/8))*8,x=(g%(n/8))*8;
      U block[64];int pop=0;
      for(int a=0;a<64;a++){
       int r=(a/8)*n+y0+a%8;
       block[a]=complete(r,x);
       repaired+=__builtin_popcount(pending[(r*n+x)/8]);
       pop+=__builtin_popcount(block[a]);
      }
      unsigned code=(pop==0?0:pop==512?1:2);
      if(code==2){++nonempty;mixed.insert(mixed.end(),block,block+64);}
      if(code==1)++uniform_pos;
      state|=code<<(k*2);
     }
     upper[j]=state;
    }
    size_t cur=0;
    for(int j=first;j<last;j++)for(int k=0;k<4;k++){
     int g=4*j+k,y0=(g/(n/8))*8,x=(g%(n/8))*8,code=(upper[j]>>(2*k))&3;
     for(int a=0;a<64;a++){
      int r=(a/8)*n+y0+a%8;
      U b=code==2?mixed.at(cur++):U(0-code);
      mask[(r*n+x)/8]=b;hits+=__builtin_popcount(b);
     }
    }
    require(cur==mixed.size(),"mixed extent");
   }
  }
  out.put(mask.data(),mask.size());
 }
 out.finish();require(repaired==undecided&&base.bytes==base.size&&quads<=unsigned(4*N)&&out.size==uint64_t(area)*n/8,"extent");
 printf("{\"arm\":\"%s\",\"repaired\":%lu,\"mixed_blocks\":%lu,\"all_positive_blocks\":%lu,\"layout_bytes\":%lu,\"upper_bytes_processed\":%lu,\"index_bytes\":%lu,\"base_bytes\":%lu,\"residual_bytes\":%lu,\"quads\":%lu,\"ambiguous\":%lu,\"fsync_ns\":%lu,\"hot_ns\":%lu,\"mask_bytes\":%lu,\"requested_bytes\":%lu,\"hits\":%lu}\n",
 hierarchical?"HierMask":"FlatMask",repaired,nonempty,uniform_pos,flat_bytes+groups+nonempty*64,groups,ix.bytes,base.bytes,res.bytes,quads,undecided,out.end,out.end-start,out.size,ix.bytes+base.bytes+res.bytes,hits);
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==10,"archive output n op threshold x y z upper");
 int upper=std::stoi(av[9]);p4::require(upper==0||upper==1,"format");
 slab::query(av[1],av[2],p4::Task(av+3),upper==1);
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
