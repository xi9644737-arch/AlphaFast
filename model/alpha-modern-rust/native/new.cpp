#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/core/grad_mode.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
using at::Tensor;
static thread_local std::string last_error;
#define API extern "C" __declspec(dllexport)
#define PTR(x) (*reinterpret_cast<Tensor*>(x))
#define TRY(...) try { last_error.clear(); __VA_ARGS__ } catch(const std::exception& e){last_error=e.what();return nullptr;}
API const char* ar_error(){return last_error.c_str();}
API void ar_drop(void* x){delete reinterpret_cast<Tensor*>(x);}
static Tensor* wrap(Tensor x){return new Tensor(std::move(x));}
API void* ar_f32(const float* x,const int64_t* s,int n,int device,bool req){TRY(
 auto t=at::from_blob((void*)x,at::IntArrayRef(s,n),at::TensorOptions().dtype(at::kFloat)).clone();
 if(device>=0)t=t.to(at::Device(at::kCUDA,device));t.set_requires_grad(req);return wrap(t);)}
API void* ar_i64(const int64_t* x,const int64_t* s,int n,int device){TRY(
 auto t=at::from_blob((void*)x,at::IntArrayRef(s,n),at::TensorOptions().dtype(at::kLong)).clone();
 if(device>=0)t=t.to(at::Device(at::kCUDA,device));return wrap(t);)}
API void* ar_zeros(const int64_t*s,int n,int device){TRY(return wrap(at::zeros(at::IntArrayRef(s,n),at::TensorOptions().dtype(at::kFloat).device(device>=0?at::Device(at::kCUDA,device):at::Device(at::kCPU))));)}
API void* ar_clone(void*a){TRY(return wrap(PTR(a).clone());)}
API void* ar_detach(void*a){TRY(return wrap(PTR(a).detach());)}
API int ar_rank(void*a){return (int)PTR(a).dim();}
API int64_t ar_size(void*a,int i){return PTR(a).size(i);}
API int64_t ar_numel(void*a){return PTR(a).numel();}
API int ar_copy_f32(void*a,float*p,int64_t n){try{auto x=PTR(a).detach().to(at::kCPU,at::kFloat).contiguous();if(x.numel()!=n)return -2;std::memcpy(p,x.data_ptr<float>(),n*sizeof(float));return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API void* ar_unary(int op,void*a){TRY(
 auto&x=PTR(a);switch(op){case 0:return wrap(x.tanh());case 1:return wrap(x.abs());case 2:return wrap(at::silu(x));case 3:return wrap(at::gelu(x,"none"));case 4:return wrap(x.exp());case 5:return wrap(x.log());case 6:return wrap(x.square());case 7:return wrap(x.sqrt());case 8:return wrap(x.sum());case 9:return wrap(x.mean());case 10:return wrap(x.contiguous());case 11:return wrap(at::log_softmax(x,-1,at::kFloat));case 12:return wrap(at::logsumexp(x,{-1},false));default:throw std::runtime_error("unary op");})}
API void* ar_binary(int op,void*a,void*b){TRY(
 auto&x=PTR(a);auto&y=PTR(b);switch(op){case 0:return wrap(x+y);case 1:return wrap(x-y);case 2:return wrap(x*y);case 3:return wrap(x/y);case 4:return wrap(at::matmul(x,y));case 5:return wrap(x.eq(y));default:throw std::runtime_error("binary op");})}
API void* ar_scalar(int op,void*a,double x){TRY(
 auto&z=PTR(a);switch(op){case 0:return wrap(z+x);case 1:return wrap(z-x);case 2:return wrap(z*x);case 3:return wrap(z/x);case 4:return wrap(x-z);case 5:return wrap(z.clamp_min(x));case 6:return wrap(z.reciprocal()*x);case 7:return wrap(z.clamp_max(x));default:throw std::runtime_error("scalar op");})}
API void* ar_slice(void*a,int dim,int64_t lo,int64_t hi){TRY(return wrap(PTR(a).slice(dim,lo,hi));)}
API void* ar_select(void*a,int dim,int64_t index){TRY(return wrap(PTR(a).select(dim,index));)}
API void* ar_unsqueeze(void*a,int dim){TRY(return wrap(PTR(a).unsqueeze(dim));)}
API void* ar_transpose(void*a,int d1,int d2){TRY(return wrap(PTR(a).transpose(d1,d2));)}
API void* ar_reshape(void*a,const int64_t*s,int n){TRY(return wrap(PTR(a).reshape(at::IntArrayRef(s,n)));)}
API void* ar_cat(void**a,int n,int dim,bool stack){TRY(std::vector<Tensor>x;for(int i=0;i<n;i++)x.push_back(PTR(a[i]));return wrap(stack?at::stack(x,dim):at::cat(x,dim));)}
API void* ar_linear(void*a,void*w,void*b){TRY(return wrap(at::linear(PTR(a),PTR(w),b? std::optional<Tensor>(PTR(b)):std::nullopt));)}
API void* ar_ln(void*a,int64_t width,void*w,void*b){TRY(return wrap(at::layer_norm(PTR(a),{width},w?std::optional<Tensor>(PTR(w)):std::nullopt,b?std::optional<Tensor>(PTR(b)):std::nullopt,1e-5,true));)}
API void* ar_emb(void*w,void*i){TRY(return wrap(at::embedding(PTR(w),PTR(i),-1,false,false));)}
API void* ar_softmax(void*a,int dim){TRY(return wrap(at::softmax(PTR(a),dim,at::kFloat));)}
API void* ar_ce(void*a,void*y,bool none){TRY(return wrap(at::cross_entropy_loss(PTR(a),PTR(y),std::nullopt,none?at::Reduction::None:at::Reduction::Mean,-100,0.0));)}
API void* ar_gather(void*a,int dim,void*i){TRY(return wrap(PTR(a).gather(dim,PTR(i)));)}
API int ar_backward(void*a){try{PTR(a).backward();return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API void* ar_grad(void*a){TRY(auto g=PTR(a).grad();if(!g.defined())throw std::runtime_error("undefined grad");return wrap(g);)}
API int ar_zero_grad(void*a){try{PTR(a).mutable_grad()=Tensor();return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API void ar_no_grad(bool on){at::GradMode::set_enabled(!on);}
API int ar_copy_into(void*a,void*b){try{at::NoGradGuard guard;PTR(a).copy_(PTR(b));return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API void ar_threads(int n){at::set_num_threads(n);}


API void ar_precision(){at::globalContext().setFloat32MatmulPrecision("high");}
API void* ar_norm(void*a){TRY(return wrap(at::linalg_vector_norm(PTR(a),2.0,std::nullopt,false,std::nullopt));)}
API int ar_mul_(void*a,double x){try{at::NoGradGuard g;PTR(a).mul_(x);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int ar_lerp_(void*a,void*b,double x){try{at::NoGradGuard g;PTR(a).lerp_(PTR(b),x);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int ar_addcmul_(void*a,void*b,void*c,double x){try{at::NoGradGuard g;PTR(a).addcmul_(PTR(b),PTR(c),x);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int ar_addcdiv_(void*a,void*b,void*c,double x){try{at::NoGradGuard g;PTR(a).addcdiv_(PTR(b),PTR(c),x);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}

#include <torch/csrc/autograd/custom_function.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
struct KernelRecord {std::vector<unsigned char> bytes;int shared=0;CUmodule module=nullptr;CUfunction function=nullptr;};
static KernelRecord scan_kernels[2][17];
static void cuda_check(CUresult r){if(r!=CUDA_SUCCESS){const char* txt=nullptr;cuGetErrorString(r,&txt);throw std::runtime_error(txt?txt:"CUDA Driver failure");}}
API int ar_register_kernel(int t,bool backward,const unsigned char*data,int64_t n,int shared){
 try{if(t<1||t>16||n<=0)throw std::runtime_error("kernel metadata");auto &k=scan_kernels[backward?1:0][t];if(k.module)throw std::runtime_error("already loaded");k.bytes.assign(data,data+n);k.shared=shared;return 0;}catch(const std::exception&e){last_error=e.what();return -1;}
}
static CUfunction kernel(int t,bool backward){
 auto &k=scan_kernels[backward?1:0][t];if(k.bytes.empty())throw std::runtime_error("exact Triton cubin not registered");
 if(!k.module){cuda_check(cuModuleLoadData(&k.module,k.bytes.data()));cuda_check(cuModuleGetFunction(&k.function,k.module,backward?"backward_kern":"kern"));}
 return k.function;
}
static void launch_scan(const Tensor& b,const Tensor& u,const Tensor& y){
 c10::cuda::CUDAGuard guard(b.device());int t=(int)b.size(1);auto f=kernel(t,false);CUdeviceptr bp=(CUdeviceptr)b.data_ptr(),up=(CUdeviceptr)u.data_ptr(),yp=(CUdeviceptr)y.data_ptr(),zero=0;void* args[]={&bp,&up,&yp,&zero,&zero};
 auto stream=c10::cuda::getCurrentCUDAStream(b.get_device()).stream();cuda_check(cuLaunchKernel(f,(unsigned)b.size(0),8,1,128,1,1,scan_kernels[0][t].shared,(CUstream)stream,args,nullptr));
}
static void launch_scan_backward(const Tensor& b,const Tensor& y,const Tensor& g,const Tensor& db,const Tensor& du){
 c10::cuda::CUDAGuard guard(b.device());int t=(int)b.size(1);auto f=kernel(t,true);CUdeviceptr bp=(CUdeviceptr)b.data_ptr(),yp=(CUdeviceptr)y.data_ptr(),gp=(CUdeviceptr)g.data_ptr(),dbp=(CUdeviceptr)db.data_ptr(),dup=(CUdeviceptr)du.data_ptr(),zero=0;void* args[]={&bp,&yp,&gp,&dbp,&dup,&zero,&zero};
 auto stream=c10::cuda::getCurrentCUDAStream(b.get_device()).stream();cuda_check(cuLaunchKernel(f,(unsigned)b.size(0),8,1,128,1,1,scan_kernels[1][t].shared,(CUstream)stream,args,nullptr));
}
class ExactScan : public torch::autograd::Function<ExactScan>{
 public:
 static Tensor forward(torch::autograd::AutogradContext*ctx,Tensor b,Tensor u){
   b=b.contiguous();u=u.contiguous();if(b.dim()!=3||b.size(2)!=128||b.size(1)<1||b.size(1)>16||b.sizes()!=u.sizes()||b.scalar_type()!=at::kFloat||u.scalar_type()!=at::kFloat)throw std::runtime_error("scan shape/type");
   auto y=at::empty_like(u);launch_scan(b,u,y);ctx->save_for_backward({b,y});return y;
 }
 static torch::autograd::variable_list backward(torch::autograd::AutogradContext*ctx,torch::autograd::variable_list grads){
   auto saved=ctx->get_saved_variables();auto b=saved[0],y=saved[1],g=grads[0].contiguous();auto db=at::empty_like(b),du=at::empty_like(y);launch_scan_backward(b,y,g,db,du);return {db,du};
 }
};
API void* ar_scan(void*b,void*u){TRY(return wrap(ExactScan::apply(PTR(b),PTR(u)));)}

static std::vector<Tensor> tensorlist(void**a,int n){std::vector<Tensor>t;for(int i=0;i<n;i++)t.push_back(PTR(a[i]));return t;}
API int ar_foreach_scalar(int op,void**a,int n,double v){try{at::NoGradGuard g;auto x=tensorlist(a,n);if(op==0)at::_foreach_mul_(x,v);else if(op==1)at::_foreach_add_(x,v);else if(op==2){std::vector<at::Scalar>s(n,at::Scalar(v));at::_foreach_div_(x,s);}else throw std::runtime_error("foreach scalar");return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int ar_foreach_lerp(void**a,void**b,int n,double v){try{at::NoGradGuard g;at::_foreach_lerp_(tensorlist(a,n),tensorlist(b,n),v);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int ar_foreach_mul_add(void**a,void**b,void**c,int n,double v,bool divide){try{at::NoGradGuard g;auto x=tensorlist(a,n);auto y=tensorlist(b,n);auto z=tensorlist(c,n);if(divide){std::vector<at::Scalar>s(n,at::Scalar(v));at::_foreach_addcdiv_(x,y,z,s);}else at::_foreach_addcmul_(x,y,z,v);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int ar_foreach_sqrt(void**a,void**o,int n){try{at::NoGradGuard g;auto x=at::_foreach_sqrt(tensorlist(a,n));for(int i=0;i<n;i++)o[i]=wrap(x[i]);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}

API int ar_foreach_norm(void**a,void**o,int n){try{auto x=at::_foreach_norm(tensorlist(a,n),2.0);for(int i=0;i<n;i++)o[i]=wrap(x[i]);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int ar_foreach_mul_tensor(void**a,int n,void*b){try{at::NoGradGuard g;at::_foreach_mul_(tensorlist(a,n),PTR(b));return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/CPUGeneratorImpl.h>
API int ar_copy_i64(void*a,int64_t*p,int64_t n){try{auto x=PTR(a).detach().to(at::kCPU,at::kLong).contiguous();if(x.numel()!=n)return -2;std::memcpy(p,x.data_ptr<int64_t>(),n*sizeof(int64_t));return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API void* ar_argmax(void*a,int dim){TRY(return wrap(PTR(a).argmax(dim,false));)}
API int ar_sort(void*a,int dim,void**out){try{auto q=PTR(a).sort(dim,true);out[0]=wrap(std::get<0>(q));out[1]=wrap(std::get<1>(q));return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API void* ar_cumsum(void*a,int dim){TRY(return wrap(PTR(a).cumsum(dim));)}
API void* ar_ge(void*a,double x){TRY(return wrap(PTR(a).ge(x));)}
API void* ar_mask(void*a,void*b,double x){TRY(return wrap(PTR(a).masked_fill(PTR(b),x));)}
API void* ar_sum_dim(void*a,int dim,bool keep){TRY(return wrap(PTR(a).sum({dim},keep));)}
API void* ar_scatter(void*a,int dim,void*idx,void*src){TRY(return wrap(PTR(a).scatter(dim,PTR(idx),PTR(src)));)}
API void* ar_generator(int dev,uint64_t seed){try{auto g=dev<0?at::detail::createCPUGenerator(seed):at::cuda::detail::createCUDAGenerator(dev);g.set_current_seed(seed);return new at::Generator(g);}catch(const std::exception&e){last_error=e.what();return nullptr;}}
API void ar_generator_drop(void*g){delete reinterpret_cast<at::Generator*>(g);}
API void* ar_multinomial(void*a,void*g,int64_t n){TRY(return wrap(at::multinomial(PTR(a),n,false,*reinterpret_cast<at::Generator*>(g)));)}

API void* ar_randperm(void*g,int64_t n){TRY(return wrap(at::randperm(n,*reinterpret_cast<at::Generator*>(g),at::TensorOptions().dtype(at::kLong).device(at::kCPU)));)}
API void* ar_rand(void*g,const int64_t*s,int n){TRY(return wrap(at::rand(at::IntArrayRef(s,n),*reinterpret_cast<at::Generator*>(g),at::TensorOptions().dtype(at::kFloat).device(at::kCPU)));)}
API void* ar_randint(void*g,int64_t high,const int64_t*s,int n){TRY(return wrap(at::randint(high,at::IntArrayRef(s,n),*reinterpret_cast<at::Generator*>(g),at::TensorOptions().dtype(at::kLong).device(at::kCPU)));)}
API void* ar_argsort(void*a,int dim,bool desc){TRY(return wrap(PTR(a).argsort(dim,desc));)}

#include <c10/cuda/CUDACachingAllocator.h>
API int ar_sync(int device){try{c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);auto r=cudaDeviceSynchronize();if(r!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(r));return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int ar_reset_peak(int device){try{c10::cuda::CUDACachingAllocator::resetPeakStats(device);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
API int64_t ar_peak(int device){try{return c10::cuda::CUDACachingAllocator::getDeviceStats(device).allocated_bytes[0].peak;}catch(const std::exception&e){last_error=e.what();return -1;}}

#include "../fused.cpp"
