#include "native/binary.h"
template<int id,typename... Args> static void call04(int n,cudaStream_t s,Args... vals){
 static CUmodule mod=nullptr;
 static CUfunction fun=nullptr;
 if(!mod){cuda_check(cuModuleLoadData(&mod,bin04));cuda_check(cuModuleGetFunction(&fun,mod,(id==0?"prepare":id==1?"finish":id==2?"gate":"gateback")));}
 void* args[]={(&vals)...,&n};
 cuda_check(cuLaunchKernel(fun,(n+255)/256,1,1,256,1,1,0,(CUstream)s,args,nullptr));
}
static void pre(const float*x,const float*p,int stride,float*b,float*u,int n,cudaStream_t s){
 call04<0>(n,s,x,p,stride,b,u);
}
static void post(const float*x,const float*p,int stride,const float*b,const float*db,const float*du,const float*dr,float*dx,float*dp,int n,cudaStream_t s){
 call04<1>(n,s,x,p,stride,b,db,du,dr,dx,dp);
}
