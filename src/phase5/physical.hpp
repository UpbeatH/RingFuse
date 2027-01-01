// Dense on-disk TileDB and contiguous C-Blosc2 super-chunks, no surrogate.
#pragma once
#include <filesystem>
#include <vector>
#include <memory>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <stdexcept>
#include <cstdio>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#if defined(USE_TILE)
#include <tiledb/tiledb.h>
#elif defined(USE_BLOSC)
#include <blosc2.h>
#else
#error missing library
#endif
namespace b32 {
namespace fs=std::filesystem;
using V=std::vector<float>;
inline void ok(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
inline uint64_t sync_tree(const std::string& root){
 uint64_t bytes=0;
 for(auto& e:fs::directory_iterator(root)){
  ok(!e.is_symlink(),"alias");
  if(e.is_directory()){bytes+=sync_tree(e.path());continue;}
  ok(e.is_regular_file()&&e.hard_link_count()==1,"file");
  int fd=open(e.path().c_str(),O_RDONLY|O_NOFOLLOW|O_CLOEXEC);struct stat st{};
  ok(fd>=0&&!fstat(fd,&st)&&!fsync(fd)&&!close(fd),"fsync file");bytes+=st.st_size;
 }
 int d=open(root.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
 ok(d>=0&&!fsync(d)&&!close(d),"fsync dir");return bytes;
}
struct Storage {
 bool make;
 int total,channels,edge,volume,at=0;
 std::string path;
 uint64_t logical=0;
#if defined(USE_TILE)
 tiledb_ctx_t* ctx=nullptr;
 tiledb_array_t* array=nullptr;
 tiledb_query_t* writer=nullptr;
 void call(int code,const char* action){
  if(code==TILEDB_OK)return;
  tiledb_error_t* err=nullptr;const char* msg=nullptr;
  if(ctx&&tiledb_ctx_get_last_error(ctx,&err)==TILEDB_OK&&err){
   tiledb_error_message(err,&msg);fprintf(stderr,"%s: %s\n",action,msg?msg:"unknown");
   tiledb_error_free(&err);
  }
  throw std::runtime_error(action);
 }
 void setup(int concurrency){
  tiledb_config_t* conf=nullptr;tiledb_error_t* err=nullptr;
  call(tiledb_config_alloc(&conf,&err),"config");
  auto set=[&](const char* name,uint64_t v){call(tiledb_config_set(conf,name,std::to_string(v).c_str(),&err),name);};
  set("sm.compute_concurrency_level",concurrency);
  set("sm.io_concurrency_level",concurrency);
  set("vfs.read_ahead_cache_size",4u<<20);
  set("vfs.read_ahead_size",1u<<20);
  call(tiledb_ctx_alloc(conf,&ctx),"context");tiledb_config_free(&conf);
  if(make){
   tiledb_domain_t* dom=nullptr;call(tiledb_domain_alloc(ctx,&dom),"domain");
   const char* names[]={"brick","component","z","y","x"};
   int32_t ext[]={total,channels,edge,edge,edge};
   for(int k=0;k<5;k++){
    int32_t range[]={0,ext[k]-1},tile=k<2?1:edge;
    tiledb_dimension_t* dim=nullptr;
    call(tiledb_dimension_alloc(ctx,names[k],TILEDB_INT32,range,&tile,&dim),"dimension");
    call(tiledb_domain_add_dimension(ctx,dom,dim),"add dimension");tiledb_dimension_free(&dim);
   }
   tiledb_array_schema_t* schema=nullptr;
   call(tiledb_array_schema_alloc(ctx,TILEDB_DENSE,&schema),"schema");
   call(tiledb_array_schema_set_domain(ctx,schema,dom),"set domain");
   call(tiledb_array_schema_set_tile_order(ctx,schema,TILEDB_ROW_MAJOR),"tile order");
   call(tiledb_array_schema_set_cell_order(ctx,schema,TILEDB_ROW_MAJOR),"cell order");
   tiledb_attribute_t* attr=nullptr;tiledb_filter_list_t* filters=nullptr;
   call(tiledb_attribute_alloc(ctx,"field",TILEDB_FLOAT32,&attr),"attribute");
   call(tiledb_filter_list_alloc(ctx,&filters),"filters");
   for(auto kind:{TILEDB_FILTER_BYTESHUFFLE,TILEDB_FILTER_ZSTD}){
    tiledb_filter_t* filter=nullptr;call(tiledb_filter_alloc(ctx,kind,&filter),"filter");
    int32_t level=3;
    if(kind==TILEDB_FILTER_ZSTD)call(tiledb_filter_set_option(ctx,filter,TILEDB_COMPRESSION_LEVEL,&level),"level");
    call(tiledb_filter_list_add_filter(ctx,filters,filter),"add filter");tiledb_filter_free(&filter);
   }
   call(tiledb_attribute_set_filter_list(ctx,attr,filters),"set filters");
   call(tiledb_array_schema_add_attribute(ctx,schema,attr),"add attribute");
   call(tiledb_array_schema_check(ctx,schema),"check schema");
   call(tiledb_array_create(ctx,path.c_str(),schema),"create");
   tiledb_array_schema_free(&schema);tiledb_attribute_free(&attr);tiledb_filter_list_free(&filters);tiledb_domain_free(&dom);
  }
  call(tiledb_array_alloc(ctx,path.c_str(),&array),"alloc");
  call(tiledb_array_open(ctx,array,make?TILEDB_WRITE:TILEDB_READ),"open");
  if(make){
   call(tiledb_query_alloc(ctx,array,TILEDB_WRITE,&writer),"write query");
   call(tiledb_query_set_layout(ctx,writer,TILEDB_GLOBAL_ORDER),"global writes");
  }
 }
#else
 blosc2_schunk* sc=nullptr;
 void setup(int concurrency){
  blosc2_init();
  if(make){
   auto cp=BLOSC2_CPARAMS_DEFAULTS;auto dp=BLOSC2_DPARAMS_DEFAULTS;
   cp.compcode=BLOSC_ZSTD;cp.clevel=3;cp.typesize=4;cp.nthreads=concurrency;
   dp.nthreads=concurrency;
   for(auto& v:cp.filters)v=0;
   cp.filters[BLOSC2_MAX_FILTERS-1]=BLOSC_SHUFFLE;
   auto st=BLOSC2_STORAGE_DEFAULTS;
   st.urlpath=path.data();st.contiguous=true;st.cparams=&cp;st.dparams=&dp;
   sc=blosc2_schunk_new(&st);
  }else{
   blosc2_set_nthreads(concurrency);sc=blosc2_schunk_open(path.c_str());
  }
  ok(sc&&(make||sc->nchunks==int64_t(channels)*total),"Blosc2 schema");
 }
#endif
 Storage(std::string root,int count,int c,int b,bool w,int threads):
  make(w),total(count),channels(c),edge(b),volume(b*b*b),path(root+"/field"){
  ok((channels==3||channels==6)&&(edge==32||edge==34)&&total>0&&threads>=1,"bounds");
  if(make)ok(mkdir(root.c_str(),0700)==0,"fresh archive");
  ok(make?!fs::exists(path):fs::exists(path),"storage path");setup(threads);
 }
 void transfer(float* buffer,int count){
  ok(at>=0&&count>0&&at+count<=total,"range");
  const uint64_t bytes=uint64_t(count)*channels*volume*4;
#if defined(USE_TILE)
  tiledb_query_t* q=writer;tiledb_subarray_t* sub=nullptr;
  if(!make){
   call(tiledb_query_alloc(ctx,array,TILEDB_READ,&q),"read query");
   call(tiledb_subarray_alloc(ctx,array,&sub),"subarray");
   int32_t a=at,z=at+count-1;
   call(tiledb_subarray_add_range(ctx,sub,0,&a,&z,nullptr),"range");
   call(tiledb_query_set_subarray_t(ctx,q,sub),"set ranges");
   call(tiledb_query_set_layout(ctx,q,TILEDB_GLOBAL_ORDER),"global reads");
  }
  uint64_t len=bytes;
  call(tiledb_query_set_data_buffer(ctx,q,"field",buffer,&len),"buffer");
  call(tiledb_query_submit(ctx,q),"submit");tiledb_query_status_t status;
  call(tiledb_query_get_status(ctx,q,&status),"status");
  ok(len==bytes&&status==TILEDB_COMPLETED,"partial query");
  if(!make){tiledb_query_free(&q);tiledb_subarray_free(&sub);}
#else
  for(int i=0;i<count*channels;i++){
   const int64_t id=int64_t(at)*channels+i;float* values=buffer+i*volume;
   if(make)ok(blosc2_schunk_append_buffer(sc,values,volume*4)==id+1,"append");
   else ok(blosc2_schunk_decompress_chunk(sc,id,values,volume*4)==volume*4,"decode");
  }
#endif
  logical+=bytes;at+=count;
 }
 void close(){
  ok(total==at,"complete traversal");
#if defined(USE_TILE)
  if(make){call(tiledb_query_finalize(ctx,writer),"finalize");tiledb_query_free(&writer);}
  call(tiledb_array_close(ctx,array),"close array");tiledb_array_free(&array);tiledb_ctx_free(&ctx);
#else
  ok(blosc2_schunk_free(sc)==0,"close Blosc2");blosc2_destroy();
#endif
 }
};
}
