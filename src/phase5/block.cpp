#define WITH_HDF5
#include "../phase4/three.cpp"
#include "physical.hpp"
namespace p5 {
using namespace p4;
void run(const char* input,const char* output,int n,const Task* task){
 #if defined(USE_TILE)
 const char* name="TileDB";
 #else
 const char* name="Blosc2";
 #endif
 const int b=32,nc=n/b,vol=b*b*b,batch=8;
 require(n%32==0,"shape");
 bool write=task==nullptr;
 auto start=ns();
 b32::Storage db(write?output:input,nc*nc*nc,3,b,write,8);
 std::unique_ptr<File> raw,out;
 std::unique_ptr<ThreePlane> ring;
 if(write){
  raw.reset(new File(input));require(raw->size==raw_size(n),"data extent");
 }else{
  out.reset(new File(output,true));ring.reset(new ThreePlane(*task,*out));
 }
 std::vector<float> batchdata(batch*3*vol);
 std::vector<float> slab(3*b*n*n);
 for(int z=0;z<n;z+=b){
  if(write)for(int c=0;c<3;c++)raw->get(slab.data()+c*b*n*n,b*n*n*4,uint64_t(c*n+z)*n*n*4);
  for(int y=0;y<n;y+=b)for(int x=0;x<n;x+=b*batch){
   int group=std::min(batch,(n-x)/b);
   if(!write)db.transfer(batchdata.data(),group);
   #pragma omp parallel for schedule(static)
   for(int k=0;k<group*3;k++){
    for(int j=0;j<b;j++)for(int i=0;i<b;i++){
     float* line=slab.data()+((k%3*b+j)*n+i+y)*n+x+(k/3)*b;
     float* chunk=batchdata.data()+((k*b+j)*b+i)*b;
     if(write)memcpy(chunk,line,4*b);else memcpy(line,chunk,4*b);
    }
   }
   if(write)db.transfer(batchdata.data(),group);
  }
  if(!write)for(int i=0;i<b;i++){
   for(int c=0;c<3;c++)memcpy(ring->layer[(z+i)%3][c].data(),slab.data()+(c*b+i)*n*n,4*n*n);
   ring->ready(z+i);
  }
 }
 db.close();require(db.logical==raw_size(n),"logical bytes");
 if(write){
  auto bytes=b32::sync_tree(output);auto finish=ns();
  printf("{\"arm\":\"%s\",\"source_bytes\":%lu,\"archive_bytes\":%lu,\"build_end_ns\":%lu}\n",name,raw->bytes,bytes,finish);
 }else{
  ring->close();stats(name,*out,start,ring->hits,db.logical);
 }
}
}
int main(int argc,char **argv)try{
 p4::leased();p4::require(argc==5||argc==9,"in out n build|op threshold dx dy dz");
 int n=p4::dimension(std::stoi(argv[3]));
 if(argc==5){p4::require(!strcmp(argv[4],"build"),"build");p5::run(argv[1],argv[2],n,nullptr);}
 else{p4::Task t(argv+3);p5::run(argv[1],argv[2],n,&t);}
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
