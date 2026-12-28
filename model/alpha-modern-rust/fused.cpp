#include "driver.h"
using Vars=torch::autograd::variable_list;
using Ctx=torch::autograd::AutogradContext;
static float* fp(const Tensor &t){return t.data_ptr<float>();}
class PackScan : public torch::autograd::Function<PackScan>{
public:
 static Vars forward(Ctx*ctx,Tensor x,Tensor p,Tensor h){
   ctx->set_materialize_grads(false);
   TORCH_CHECK(!h.numel() || (h.device()==x.device() && h.is_contiguous() && h.sizes()==at::IntArrayRef({x.size(0),16,64})));
   TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==3 && x.size(1)==16 && x.size(2)==384 && x.size(0)>0 && x.size(0)<100000);
   bool has=p.numel()!=0;
   TORCH_CHECK(!has || (p.device()==x.device() && p.dim()==2 && p.size(0)==x.size(0) && p.size(1)==128 && p.stride(1)==1));
   auto b=at::empty({x.size(0),16,128},x.options()),u=at::empty_like(b),out=at::empty_like(b),z=at::empty_like(b);
   pre(fp(x),has?fp(p):nullptr,has?(int)p.stride(0):0,fp(b),fp(u),(int)b.numel(),c10::cuda::getCurrentCUDAStream().stream());
   launch_scan(b,u,z);auto tail=at::empty({x.size(0),128},x.options());
   call04<2>((int)b.numel(),c10::cuda::getCurrentCUDAStream().stream(),fp(x),fp(z),h.numel()?fp(h):nullptr,fp(out),fp(tail));
   ctx->save_for_backward({x,p,b,z,h});return {out,tail};
 }
 static Vars backward(Ctx*ctx,Vars grads){
   auto v=ctx->get_saved_variables();auto x=v[0],p=v[1],b=v[2],z=v[3];
   auto h=v[4],dz=at::empty_like(b),dr=at::empty_like(b);
   auto dy=grads[0].defined()?grads[0].contiguous():at::zeros_like(b),dt=grads[1].defined()?grads[1].contiguous():Tensor();
   auto dh=h.numel()?at::empty_like(h):Tensor();
   call04<3>((int)b.numel(),c10::cuda::getCurrentCUDAStream().stream(),fp(x),fp(z),h.numel()?fp(h):nullptr,fp(dy),dt.defined()?fp(dt):nullptr,fp(dz),fp(dr),h.numel()?fp(dh):nullptr);
   auto db=at::empty_like(b),du=at::empty_like(b),dx=at::empty_like(x);
   bool has=p.numel()!=0;auto dp=has?at::empty(p.sizes(),p.options()):Tensor();
   launch_scan_backward(b,z,dz,db,du);
   post(fp(x),has?fp(p):nullptr,has?(int)p.stride(0):0,fp(b),fp(db),fp(du),fp(dr),fp(dx),has?fp(dp):nullptr,(int)b.numel(),c10::cuda::getCurrentCUDAStream().stream());
   return {dx,dp,dh};
 }
};
API int ar_fused(void*x,void*p,void*h,void**v){
 try{auto z=PackScan::apply(PTR(x),p?PTR(p):at::empty({0},PTR(x).options()),h?PTR(h):at::empty({0},PTR(x).options()));
 v[0]=wrap(z[0]);v[1]=wrap(z[1]);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}
}
