// Actual strict runtime candidate; tested as part of the native bridge.
// Host must define Tensor, Vars, Ctx, API, PTR, wrap and last_error as its ATen bridge.
#pragma once
#include <torch/csrc/autograd/autograd.h>
#pragma optimize("",off)
// Strict storage candidate. Identical operation and shapes to original Rust
// calls; save original Q/K/V handles only. Output W remains observable when
// the binding address loss (or a caller) actually consumes it.
class HistoryRecompute : public torch::autograd::Function<HistoryRecompute>{
public:
 static Vars evaluate(Tensor q,Tensor k,Tensor v){
  auto w=at::softmax(at::matmul(q,k)/8.0,-1,at::kFloat);
  auto r=at::matmul(w,v);return {r,w};
 }
 static Vars forward(Ctx*ctx,Tensor q,Tensor k,Tensor v){
  ctx->save_for_backward({q,k,v});ctx->set_materialize_grads(false);
  return evaluate(q,k,v);
 }
 static Vars backward(Ctx*ctx,Vars grads){
  auto x=ctx->get_saved_variables();at::AutoGradMode enabled(true);
  // Preserve immutable input sizes, strides, precision and primitive graph.
  auto q=x[0].detach().set_requires_grad(true),k=x[1].detach().set_requires_grad(true),v=x[2].detach().set_requires_grad(true);
  auto r=evaluate(q,k,v);Vars out,cot;
  for(int i=0;i<2;i++)if(grads[i].defined()){out.push_back(r[i]);cot.push_back(grads[i]);}
  TORCH_CHECK(!out.empty());
  return torch::autograd::grad(out,{q,k,v},cot,false,false,true);
 }
};
API int ar_history_recompute(void*q,void*k,void*v,void**out){try{auto z=HistoryRecompute::apply(PTR(q),PTR(k),PTR(v));out[0]=wrap(z[0]);out[1]=wrap(z[1]);return 0;}catch(const std::exception&e){last_error=e.what();return -1;}}
#pragma optimize("",on)
