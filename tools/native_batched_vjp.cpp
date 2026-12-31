// Thin native tensor VJP bridge. All model, loss, event and optimizer laws
// remain Rust. This calls exactly the legacy batched autograd dispatch used
// by LibTorch's is_grads_batched path, without a Python interpreter.
#include <ATen/ATen.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <ATen/LegacyVmapMode.h>
#include <ATen/ops/_add_batch_dim.h>
#include <ATen/ops/_remove_batch_dim.h>
#include <torch/csrc/autograd/autograd.h>
#include <cstdio>
#include <memory>
#include <vector>

namespace {
struct VmapScope {
    int64_t level;
    VmapScope() : level(at::impl::VmapMode::increment_nesting()) {}
    ~VmapScope() { at::impl::VmapMode::decrement_nesting(); }
};
}
extern "C" int undefined_batched_vjp(const void* const* loss_ptrs, int64_t nloss,
                                      const void* const* input_ptrs, int64_t ninput,
                                      void** result, char* error, size_t error_cap) {
    try {
        if (nloss < 2 || ninput < 1) throw std::invalid_argument("bad batched VJP extent");
        torch::autograd::variable_list losses, inputs, basis;
        losses.reserve(nloss); inputs.reserve(ninput); basis.reserve(nloss);
        for (int64_t i=0; i<nloss; ++i) {
            const auto& t=*static_cast<const at::Tensor*>(loss_ptrs[i]);
            if (!t.defined() || !t.requires_grad() || t.numel()!=1)
                throw std::invalid_argument("batched VJP requires real differentiable scalar rows");
            losses.push_back(t);
        }
        for (int64_t i=0; i<ninput; ++i) {
            const auto& t=*static_cast<const at::Tensor*>(input_ptrs[i]);
            if (!t.defined() || !t.requires_grad())
                throw std::invalid_argument("invalid actual covector coordinate");
            inputs.push_back(t);
        }
        // One unit seed per actual loss row; never take a gradient of a
        // weighted sum and pretend it is the complete objective Jacobian.
        auto eye=at::eye(nloss, losses[0].options().requires_grad(false));
        for(int64_t i=0;i<nloss;++i) {
            std::vector<int64_t> shape{nloss};
            auto dims=losses[i].sizes();
            shape.insert(shape.end(),dims.begin(),dims.end());
            basis.push_back(eye.select(1,i).to(losses[i].device(),losses[i].scalar_type()).reshape(shape));
        }
        std::vector<std::unique_ptr<at::Tensor>> out;
        out.reserve(ninput);
        {
            VmapScope v;
            for (auto& b:basis) b=at::_add_batch_dim(b,0,v.level);
            auto grads=torch::autograd::grad(losses,inputs,basis,true,false,true);
            for(auto& g:grads) {
                auto t=g.defined()?at::_remove_batch_dim(g,v.level,nloss,0):at::Tensor();
                out.emplace_back(std::make_unique<at::Tensor>(std::move(t)));
            }
        }
        for(int64_t i=0;i<ninput;++i) result[i]=out[i].release();
        return 0;
    } catch (const std::exception& e) {
        if(error && error_cap) std::snprintf(error,error_cap,"%s",e.what());
        return 1;
    } catch (...) {
        if(error && error_cap) std::snprintf(error,error_cap,"unknown native VJP failure");
        return 1;
    }
}

// Only allocator administration/telemetry, never a distinct model or math.
// The generic c10 allocator API avoids dependence on a CUDA SDK header.
// Output: current allocated, peak allocated, current reserved, peak reserved,
// device free/total. Operation 1 resets peaks; operation 2 releases only
// inactive cache. No model tensors are released or modified.
extern "C" int undefined_cuda_allocator(int index, int op, uint64_t* out) {
    try {
        if(!out || index<0 || op<0 || op>2) return 1;
        auto* a=c10::getDeviceAllocator(c10::DeviceType::CUDA);
        if(!a->initialized()) return 1;
        if(op==1) a->resetPeakStats(index);
        if(op==2) a->emptyCache();
        auto s=a->getDeviceStats(index);
        auto [free,total]=a->getMemoryInfo(index);
        out[0]=s.allocated_bytes[0].current;
        out[1]=s.allocated_bytes[0].peak;
        out[2]=s.reserved_bytes[0].current;
        out[3]=s.reserved_bytes[0].peak;
        out[4]=free; out[5]=total;
        return 0;
    } catch (...) { return 1; }
}