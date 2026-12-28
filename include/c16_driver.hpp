#pragma once
#include <cuda.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace alphalang {
// Generic C16 ABI v1 loader. Caller owns the active CUDA context, buffer
// allocations, exact shapes and stream lifetime. No model-specific dependencies.
class C16Module {
    CUmodule module_ = nullptr;
    CUfunction forward_ = nullptr, backward_ = nullptr;

    static void check(CUresult result, const char* operation) {
        if (result == CUDA_SUCCESS) return;
        const char* description = nullptr;
        cuGetErrorString(result, &description);
        throw std::runtime_error(std::string(operation) + ": " +
                                 (description ? description : "CUDA driver error"));
    }
    static void require(bool value, const char* message) {
        if (!value) throw std::invalid_argument(message);
    }
    static void check_prior(CUdeviceptr p, int stride, int B) {
        require(B > 0 && B < 100000, "C16 ABI v1 requires 0 < B < 100000");
        require(!p || (stride >= 128 &&
            (B == 1 || stride <= (std::numeric_limits<int>::max()-127)/(B-1))),
            "prior stride invalid or index overflow");
    }

public:
    // The exact generated cubin bytes must remain valid during module loading.
    // Load under the caller's active context, before CUDA graph capture.
    explicit C16Module(const void* cubin) {
        require(cubin != nullptr, "missing generated C16 cubin");
        check(cuModuleLoadData(&module_, cubin), "cuModuleLoadData");
        try {
            check(cuModuleGetFunction(&forward_, module_, "alphalang_c16_fwd"),
                  "load generated forward");
            check(cuModuleGetFunction(&backward_, module_, "alphalang_c16_bwd"),
                  "load generated backward");
        } catch (...) {
            cuModuleUnload(module_);
            module_ = nullptr;
            throw;
        }
    }
    C16Module(const C16Module&) = delete;
    C16Module& operator=(const C16Module&) = delete;
    // Caller must first synchronize all streams/graphs using this module, under
    // the original active CUDA context. Destruction must not invalidate work.
    ~C16Module() { if (module_) cuModuleUnload(module_); }

    void forward(CUdeviceptr x, CUdeviceptr prev, int stride, CUdeviceptr history,
                 CUdeviceptr b, CUdeviceptr z, CUdeviceptr out, CUdeviceptr tail,
                 int B, CUstream stream) const {
        check_prior(prev, stride, B);
        require(x && b && z && out && tail, "forward buffers missing");
        // Optional prev and history use zero device pointer.
        void* args[] = {&x,&prev,&stride,&history,&b,&z,&out,&tail,&B};
        check(cuLaunchKernel(forward_, static_cast<unsigned>(B),8,1,128,1,1,
                             0,stream,args,nullptr), "C16 fused forward");
    }
    void backward(CUdeviceptr x, CUdeviceptr prev, int stride, CUdeviceptr b,
                  CUdeviceptr z, CUdeviceptr history, CUdeviceptr dy,
                  CUdeviceptr dt, CUdeviceptr dx, CUdeviceptr dp, CUdeviceptr dh,
                  int B, CUstream stream) const {
        check_prior(prev, stride, B);
        require(x && b && z && dy && dx && (!prev || dp) && (!history || dh),
                "backward buffers missing");
        void* args[] = {&x,&prev,&stride,&b,&z,&history,&dy,&dt,&dx,&dp,&dh,&B};
        check(cuLaunchKernel(backward_, static_cast<unsigned>(B),8,1,128,1,1,
                             0,stream,args,nullptr), "C16 fused backward");
    }
};
} // namespace alphalang
