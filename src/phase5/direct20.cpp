#define WITH_HDF5
#include "../phase4/three.cpp"
namespace direct20 {
using namespace p4;
void run(const char* path,const char* dst,const Task& task){
 const int n=task.n;
 const size_t pb=4*n*n;
 int fd=open(path,O_DIRECT|O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
 struct stat st{};
 require(fd>=0&&fcntl(fd,F_GETFL)&O_DIRECT&&!fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_size==(off_t)raw_size(n)&&!(pb%4096),"direct input");
 void* p=nullptr;
 require(!posix_memalign(&p,4096,pb*3),"aligned");
 File out(dst,true);ThreePlane ring(task,out);
 uint64_t requested=0,t0=ns();
 for(int z=0;z<n;z++){
  int bad=0;
  #pragma omp parallel for schedule(static) reduction(+:bad)
  for(int k=0;k<3;k++){
   auto ptr=(char*)p+k*pb;
   ssize_t got;
   do {got=pread(fd,ptr,pb,uint64_t(k*n+z)*pb);}while(got<0&&errno==EINTR);
   if(got!=ssize_t(pb)){bad++;continue;}
   memcpy(ring.layer[z%3][k].data(),ptr,pb);
  }
  require(!bad,"short nonbuffered read");requested+=3*pb;
  ring.ready(z);
 }
 ring.close();free(p);
 require(!close(fd)&&requested==raw_size(n),"raw extent");
 stats("Raw-Direct-20",out,t0,ring.hits,requested);
}
}
int main(int argc,char** argv)try{
 p4::leased();p4::require(argc==9&&omp_get_max_threads()==20,"raw mask n op tau x y z");
 direct20::run(argv[1],argv[2],p4::Task(argv+3));return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
