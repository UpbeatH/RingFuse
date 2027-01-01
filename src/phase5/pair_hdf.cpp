// HDF5 1.10.4 direct chunks. Coordinate order c,z,y,x; one component per chunk.
// File filter chain is shuffle then Zstd with filter ID 32015. Filters applied
// by workers; direct chunk writes mark both as applied (mask=0).
#define WITH_HDF5
#include "coupled.hpp"
#include <omp.h>
namespace p4 {
struct ThreePlane {
 using Array=std::array<std::vector<float>,3>;
 Array layer[3];
 File& output;
 int n,op,next=0;
 double tau;
 pair5::Aggregate values{};
 std::vector<unsigned char> mask;
 std::vector<pair5::Totals> rows;
 ThreePlane(const Task& t,File& f):output(f),n(t.n),op(t.op),tau(t.tau),mask(n*n/8),rows(n){
  for(auto& a:layer)for(auto& b:a)b.resize(n*n);
  output.put(mask.data(),mask.size());
 }
 struct Grid{
  const Array* data;
  inline double val(int c,int z,int i)const{return data[z%3][c][i];}
 };
 void ready(int z){
  require(z==next++,"sequence");
  if(z>=2)pair5::plane(Grid{layer},n,z-1,op,tau,output,values,mask,rows);
 }
 void close(){
  require(next==n,"planes");
  pair5::plane(Grid{layer},n,n-1,op,tau,output,values,mask,rows);
  require(output.size==uint64_t(n)*n*n/8,"mask");
 }
};
}
#include <memory>
#include <hdf5.h>
#include <zstd.h>
namespace p4 {
constexpr H5Z_filter_t zid=32015;
size_t zfilter(unsigned flags,size_t count,const unsigned* values,size_t n,size_t* size,void** buffer){
 const bool rev=flags&H5Z_FLAG_REVERSE;
 size_t cap=rev?ZSTD_getFrameContentSize(*buffer,n):ZSTD_compressBound(n);
 if(!cap||cap>1ul<<26)return 0;
 auto dst=malloc(cap);if(!dst)return 0;
 size_t got=rev?ZSTD_decompress(dst,cap,*buffer,n):ZSTD_compress(dst,cap,*buffer,n,count?values[0]:3);
 if(ZSTD_isError(got)){free(dst);return 0;}
 free(*buffer);*buffer=dst;*size=cap;return got;
}
void run(const char* in,const char* dest,int n,int dz,const Task* t){
 H5Z_class2_t reg{H5Z_CLASS_T_VERS,zid,1,1,"Zstandard",nullptr,nullptr,zfilter};
 require(!H5Zregister(&reg),"register Zstandard");
 const int b=dz==4?64:32,area=n*n,per=dz*b*b,bytes=per*4,nc=3*(n/b)*(n/b);
 require((dz==4||dz==8)&&n%b==0,"shape");
 hsize_t dim[]={3,unsigned(n),unsigned(n),unsigned(n)},chunk[]={1,unsigned(dz),unsigned(b),unsigned(b)};
 hid_t f=-1,d=-1;
 File source(in);
 uint64_t requested=0;
 if(!t){
  require(source.size==raw_size(n),"input");
  f=H5Fcreate(dest,H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT);require(f>=0,"create");
  hid_t sp=H5Screate_simple(4,dim,nullptr),dcpl=H5Pcreate(H5P_DATASET_CREATE);unsigned level=3;
  require(!H5Pset_chunk(dcpl,4,chunk)&&!H5Pset_shuffle(dcpl)&&!H5Pset_filter(dcpl,zid,H5Z_FLAG_MANDATORY,1,&level),"filters");
  d=H5Dcreate2(f,"xyz",H5T_IEEE_F32LE,sp,H5P_DEFAULT,dcpl,H5P_DEFAULT);require(d>=0,"dataset");
  H5Sclose(sp);H5Pclose(dcpl);
 }else{
  f=H5Fopen(in,H5F_ACC_RDONLY,H5P_DEFAULT);require(f>=0,"HDF5 input");
  hid_t dapl=H5Pcreate(H5P_DATASET_ACCESS);
  require(!H5Pset_chunk_cache(dapl,4*nc+1,uint64_t(nc)*bytes,1.0),"layer cache");
  d=H5Dopen2(f,"xyz",dapl);require(d>=0,"dataset");H5Pclose(dapl);
  auto sp=H5Dget_space(d),dp=H5Dget_create_plist(d);hsize_t got[4];
  require(H5Sget_simple_extent_ndims(sp)==4&&H5Sget_simple_extent_dims(sp,got,nullptr)==4&&std::equal(got,got+4,dim),"dimensions");
  require(H5Pget_chunk(dp,4,got)==4&&std::equal(got,got+4,chunk)&&H5Pget_nfilters(dp)==2,"chunk schema");
  H5Sclose(sp);H5Pclose(dp);
 }
 // Hold one entire decoded layer and one layer of compressed frames.
 std::vector<float> layer(nc*per);
 size_t cap=ZSTD_compressBound(bytes);std::vector<unsigned char> comp(cap*nc);
 std::vector<size_t> sz(nc);
 std::unique_ptr<File> out;std::unique_ptr<ThreePlane> ring;
 if(t){out.reset(new File(dest,true));ring.reset(new ThreePlane(*t,*out));}
 auto start=ns();
 for(int z=0;z<n;z+=dz){
  auto offset=[&](int k){int q=n/b;
   return std::array<hsize_t,4>{unsigned(k/(q*q)),unsigned(z),unsigned(k/q%q*b),unsigned(k%q*b)};};
  if(!t)for(int c=0;c<3;c++)source.get(layer.data()+c*area*dz,area*dz*4,uint64_t(c*n+z)*area*4);
  else for(int k=0;k<nc;k++){
   auto off=offset(k);hsize_t len=0;uint32_t mask=~0u;
   require(!H5Dget_chunk_storage_size(d,off.data(),&len)&&len>0&&len<=cap,"stored size");
   require(!H5Dread_chunk(d,H5P_DEFAULT,off.data(),&mask,comp.data()+k*cap)&&!mask,"read chunk");
   sz[k]=len;requested+=len;
  }
  int fail=0;
  #pragma omp parallel reduction(+:fail)
  {
   std::vector<unsigned char> tmp(bytes),verify(t?0:bytes);
   #pragma omp for schedule(static)
   for(int k=0;k<nc;k++){
    auto pos=offset(k);auto src=comp.data()+k*cap;
    if(t&&ZSTD_decompress(tmp.data(),bytes,src,sz[k])!=size_t(bytes)){++fail;continue;}
    for(int j=0;j<dz;j++)for(int y=0;y<b;y++){
     unsigned char* line=reinterpret_cast<unsigned char*>(layer.data()+(pos[0]*dz+j)*area+(pos[2]+y)*n+pos[3]);
     for(int v=0;v<4;v++){
      auto row=tmp.data()+per*v+(j*b+y)*b;
      if(t)for(int x=0;x<b;x++)line[4*x+v]=row[x];
      else for(int x=0;x<b;x++)row[x]=line[4*x+v];
     }
    }
    if(!t){
     sz[k]=ZSTD_compress(src,cap,tmp.data(),bytes,3);
     if(ZSTD_isError(sz[k])||ZSTD_decompress(verify.data(),bytes,src,sz[k])!=size_t(bytes)||verify!=tmp)++fail;
    }
   }
  }
  require(!fail,"codec");
  if(!t)for(int k=0;k<nc;k++){
   auto off=offset(k);require(!H5Dwrite_chunk(d,H5P_DEFAULT,0,off.data(),sz[k],comp.data()+k*cap),"chunk write");
  }
  else for(int j=0;j<dz;j++){
   for(int c=0;c<3;c++)memcpy(ring->layer[(z+j)%3][c].data(),layer.data()+(c*dz+j)*area,area*4);
   ring->ready(z+j);
  }
 }
 require(!H5Dclose(d)&&!H5Fclose(f),"close HDF5");
 if(t){ring->close();ring->values.finish(*out,"E4",start,requested);}
 else{
  File x(dest);x.finish();
  printf("{\"build_end_ns\":%lu,\"source_bytes\":%lu,\"archive_bytes\":%lu}\n",x.end,source.bytes,x.size);
 }
}
}

int main(int ac,char** av)try{
 p4::leased();p4::require(ac==9,"archive mask n op tau 0 0 0");
 p4::Task t(av+3);p4::require(t.op<=1,"operator");
 p4::run(av[1],av[2],t.n,4,&t);return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
