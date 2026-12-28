// Actual fixed butterfly bridge. Host provides Tensor, Vars, Ctx, API, PTR, wrap, last_error, TRY, fp and cuda_check.
#pragma once
#include <fstream>
#include <iterator>
#pragma optimize("",off)
template<int id,typename... Args> static void call_butterfly(int N,int G,cudaStream_t stream,Args... vals){
 static CUmodule mod=nullptr;static CUfunction fn=nullptr;
 if(!mod){const char*path=std::getenv("ALPHALANG_BUTTERFLY_CUBIN");TORCH_CHECK(path&&*path,"butterfly cubin required");std::ifstream f(path,std::ios::binary);TORCH_CHECK(f.good(),"butterfly cubin missing");std::vector<char>bytes((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());cuda_check(cuModuleLoadData(&mod,bytes.data()));cuda_check(cuModuleGetFunction(&fn,mod,id==0?"alphalang_butterfly_fwd":"alphalang_butterfly_bwd"));}
 void*args[]={(&vals)...,&N,&G};cuda_check(cuLaunchKernel(fn,N,G,1,128,1,1,0,(CUstream)stream,args,nullptr));
}
class ButterflyFixed : public torch::autograd::Function<ButterflyFixed>{
public:
 static Vars forward(Ctx*ctx,Tensor x,Tensor w){
  TORCH_CHECK(x.is_cuda()&&w.is_cuda()&&x.scalar_type()==at::kFloat&&w.scalar_type()==at::kFloat&&x.dim()==3&&x.size(2)==128&&x.is_contiguous()&&w.dim()==5&&(w.size(0)==1||w.size(0)==3)&&w.size(1)==7&&w.size(2)==64&&w.size(3)==2&&w.size(4)==2&&w.is_contiguous());
  int N=(int)(x.size(0)*x.size(1)),G=(int)w.size(0);auto y=at::empty({x.size(0),x.size(1),G,128},x.options());ctx->save_for_backward({x,w});
  call_butterfly<0>(N,G,c10::cuda::getCurrentCUDAStream().stream(),fp(x),fp(w),fp(y));return {y};
 }
 static Vars backward(Ctx*ctx,Vars grads){
  auto fixed=ctx->get_saved_variables();auto x=fixed[0],w=fixed[1],dy=grads[0].contiguous();int B=(int)x.size(0),T=(int)x.size(1),N=B*T,G=(int)w.size(0);
  auto dw=at::empty({7,4,B,T,G,64},x.options()),dx=at::empty({4,B,T,G,64},x.options());
  call_butterfly<1>(N,G,c10::cuda::getCurrentCUDAStream().stream(),fp(x),fp(w),fp(dy),fp(dw),fp(dx));
  // Same product and reduction shapes as original separate broadcast ops.
  Vars stages;for(int s=0;s<7;s++){Vars parts;for(int i=0;i<4;i++)parts.push_back(dw.select(0,s).select(0,i).sum({0,1},false));stages.push_back(at::stack(parts,-1).reshape({G,64,2,2}));}
  auto dwfinal=at::stack(stages,1);
  auto da=dx.select(0,0).sum({2},false)+dx.select(0,1).sum({2},false);auto db=dx.select(0,2).sum({2},false)+dx.select(0,3).sum({2},false);
  auto dxfinal=at::stack({da,db},-1).reshape({B,T,128});return {dxfinal,dwfinal};
 }
};
API void* ar_butterfly_fixed(void*x,void*w){TRY(auto z=ButterflyFixed::apply(PTR(x),PTR(w));return wrap(z[0]);)}
#pragma optimize("",on)
