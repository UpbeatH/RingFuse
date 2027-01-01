#define SIX_HDF
#include "six_cpu.cpp"
#include <hdf5.h>
#include <zstd.h>
#include <memory>
namespace six {
constexpr int dz=4,b=64,per=dz*b*b,bytes=4*per,nc=(n/b)*(n/b);
constexpr H5Z_filter_t zid=32015;
size_t filter(unsigned flags,size_t cnt,const unsigned* opt,size_t nb,size_t* size,void** buf){
 bool decode=(flags&H5Z_FLAG_REVERSE)!=0;
 size_t room=decode?ZSTD_getFrameContentSize(*buf,nb):ZSTD_compressBound(nb);
 if(!room||room>ZSTD_compressBound(bytes))return 0;
 void* tmp=malloc(room);if(!tmp)return 0;
 auto got=decode?ZSTD_decompress(tmp,room,*buf,nb):ZSTD_compress(tmp,room,*buf,nb,cnt?opt[0]:3);
 if(ZSTD_isError(got)){free(tmp);return 0;}
 free(*buf);*size=room;*buf=tmp;return got;
}
void hdf(const char *source,const char *dest,const char* mode){
 bool make=!strcmp(mode,"build");
 File in(source);
 H5Z_class2_t reg{H5Z_CLASS_T_VERS,zid,1,1,"Zstandard",nullptr,nullptr,filter};
 require(!H5Zregister(&reg),"register");
 hsize_t dim[]={6,n,n,n},chunk[]={1,dz,b,b};
 hid_t f=-1,d=-1;
 if(make){
  require(in.size==extent,"source");f=H5Fcreate(dest,H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT);
  auto sp=H5Screate_simple(4,dim,nullptr),prop=H5Pcreate(H5P_DATASET_CREATE);unsigned level=3;
  require(!H5Pset_chunk(prop,4,chunk)&&!H5Pset_shuffle(prop)&&!H5Pset_filter(prop,zid,H5Z_FLAG_MANDATORY,1,&level),"filters");
  d=H5Dcreate2(f,"fields",H5T_IEEE_F32LE,sp,H5P_DEFAULT,prop,H5P_DEFAULT);
  require(d>=0&&!H5Sclose(sp)&&!H5Pclose(prop),"create");
 }else{
  f=H5Fopen(source,H5F_ACC_RDONLY,H5P_DEFAULT);
  auto prop=H5Pcreate(H5P_DATASET_ACCESS);
  require(!H5Pset_chunk_cache(prop,24*nc+1,6ull*nc*bytes,1.0),"cache");
  d=H5Dopen2(f,"fields",prop);require(d>=0&&!H5Pclose(prop),"read");
  auto sp=H5Dget_space(d),dp=H5Dget_create_plist(d);
  hsize_t got[4];require(H5Sget_simple_extent_ndims(sp)==4&&H5Sget_simple_extent_dims(sp,got,nullptr)==4&&std::equal(got,got+4,dim),"dimensions");
  require(H5Pget_chunk(dp,4,got)==4&&std::equal(got,got+4,chunk)&&H5Pget_nfilters(dp)==2,"chunk shape");
  H5Sclose(sp);H5Pclose(dp);
 }
 std::unique_ptr<File> out;
 std::unique_ptr<Window> ring;
 if(!make){out.reset(new File(dest,true));ring.reset(new Window(*out,std::stod(mode)));}
 uint64_t count=0;
 const size_t bound=ZSTD_compressBound(bytes);
 std::vector<float> layer(6*dz*area);
 std::vector<unsigned char> compressed(nc*bound);std::vector<size_t> sizes(nc);
 auto start=ns();
 for(int z=0;z<n;z+=dz){
  for(int c=0;c<6;c++){
   float* here=layer.data()+c*dz*area;
   auto coords=[&](int k){
    return std::array<hsize_t,4>{unsigned(c),unsigned(z),unsigned(k/(n/b)*b),unsigned(k%(n/b)*b)};
   };
   if(make)in.get(here,area*dz*4,uint64_t(c*n+z)*area*4);
   else for(int k=0;k<nc;k++){
    auto pos=coords(k);hsize_t len=0;uint32_t mask=~0u;
    require(!H5Dget_chunk_storage_size(d,pos.data(),&len)&&len>0&&len<=bound,"size");
    require(!H5Dread_chunk(d,H5P_DEFAULT,pos.data(),&mask,compressed.data()+k*bound)&&!mask,"read");
    sizes[k]=len;count+=len;
   }
   int errors=0;
   #pragma omp parallel reduction(+:errors)
   {
    std::vector<unsigned char> temp(bytes),verify(make?bytes:0);
    #pragma omp for schedule(static)
    for(int k=0;k<nc;k++){
     auto pos=coords(k);auto blob=compressed.data()+k*bound;
     if(!make&&ZSTD_decompress(temp.data(),bytes,blob,sizes[k])!=size_t(bytes)){++errors;continue;}
     for(int j=0;j<dz;j++)for(int y=0;y<b;y++){
      auto line=reinterpret_cast<unsigned char*>(here+j*area+(pos[2]+y)*n+pos[3]);
      for(int v=0;v<4;v++){
       auto row=temp.data()+per*v+(j*b+y)*b;
       if(make)for(int x=0;x<b;x++)row[x]=line[4*x+v];
       else for(int x=0;x<b;x++)line[4*x+v]=row[x];
      }
     }
     if(make){
      sizes[k]=ZSTD_compress(blob,bound,temp.data(),bytes,3);
      if(ZSTD_isError(sizes[k])||ZSTD_decompress(verify.data(),bytes,blob,sizes[k])!=size_t(bytes)||verify!=temp)++errors;
     }
    }
   }
   require(!errors,"codec");
   if(make)for(int k=0;k<nc;k++){
    auto pos=coords(k);
    require(!H5Dwrite_chunk(d,H5P_DEFAULT,0,pos.data(),sizes[k],compressed.data()+k*bound),"write");
   }
  }
  if(!make)for(int j=0;j<dz;j++){
   for(int c=0;c<6;c++)memcpy(ring->buf[(z+j)%3][c].data(),layer.data()+(c*dz+j)*area,4*area);
   ring->push(z+j);
  }
 }
 require(!H5Dclose(d)&&!H5Fclose(f),"close");
 if(make){
  File a(dest);a.finish();require(in.bytes==extent,"coverage");
  printf("{\"build_end_ns\":%lu,\"source_bytes\":%lu,\"archive_bytes\":%lu}\n",a.end,in.bytes,a.size);
 }else{ring->close();stats("E4",*out,start,ring->hits,count);}
}
}
int main(int ac,char**av)try{
 p4::leased();p4::require(ac==4,"input output build|tau");six::hdf(av[1],av[2],av[3]);return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
