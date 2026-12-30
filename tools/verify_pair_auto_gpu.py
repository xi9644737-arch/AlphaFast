"""Driver-level GPU verification for compile_pair_auto.

Launches the generated cubins directly through the CUDA driver API (ctypes),
using torch only for tensor storage, reference values and event timing.

Checks:
  1. Linear (input-independent) forward-only source: auto cubin uses the old
     alphalang_pair_bwd ABI and matches the explicit VJP cubin bit-for-bit for
     forward and backward, including strided a views and null gradient inputs.
  2. Gate source (input-dependent VJP): alphalang_pair_auto_bwd matches a
     float64 analytic VJP, including the q=0 kink and tanh saturation.
  3. Event timing of explicit vs auto linear pair kernels.
"""
import ctypes
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_driver():
    lib = ctypes.CDLL("nvcuda.dll")
    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int
    lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.cuModuleLoadData.restype = ctypes.c_int
    lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    lib.cuModuleGetFunction.restype = ctypes.c_int
    lib.cuLaunchKernel.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.cuLaunchKernel.restype = ctypes.c_int
    lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.cuGetErrorName.restype = ctypes.c_int
    return lib


def cu_check(lib, err, what):
    if err:
        name = ctypes.c_char_p()
        lib.cuGetErrorName(err, ctypes.byref(name))
        raise RuntimeError(f"{what}: CUDA driver error {err} {name.value.decode() if name.value else ''}")


class Cubin:
    def __init__(self, lib, path):
        self.lib = lib
        blob = Path(path).read_bytes()
        self._buf = ctypes.create_string_buffer(blob, len(blob))
        self.mod = ctypes.c_void_p()
        cu_check(lib, lib.cuModuleLoadData(ctypes.byref(self.mod), ctypes.cast(self._buf, ctypes.c_void_p)),
                 f"cuModuleLoadData {path}")
        self.funcs = {}

    def func(self, name):
        if name not in self.funcs:
            f = ctypes.c_void_p()
            cu_check(self.lib, self.lib.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()),
                     f"cuModuleGetFunction {name}")
            self.funcs[name] = f
        return self.funcs[name]


def launch(lib, func, args, n, block=256):
    holders = []
    ptrs = []
    for kind, val in args:
        h = ctypes.c_void_p(val) if kind == "ptr" else ctypes.c_int(val)
        holders.append(h)
        ptrs.append(ctypes.cast(ctypes.pointer(h), ctypes.c_void_p))
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
    grid = (n + block - 1) // block
    stream = torch.cuda.current_stream().cuda_stream
    cu_check(lib, lib.cuLaunchKernel(func, grid, 1, 1, block, 1, 1, 0, ctypes.c_void_p(stream), arr, None),
             "cuLaunchKernel")


def pair_fwd(cubin, a, stride_a, b, left, right):
    n = b.numel()
    launch(cubin.lib, cubin.func("alphalang_pair_fwd"), [
        ("ptr", a.data_ptr()), ("int", stride_a), ("ptr", b.data_ptr()),
        ("ptr", left.data_ptr()), ("ptr", right.data_ptr()), ("int", n),
    ], n)


def pair_bwd_old(cubin, gl, gr, ga, gb):
    n = ga.numel()
    launch(cubin.lib, cubin.func("alphalang_pair_bwd"), [
        ("ptr", gl.data_ptr() if gl is not None else 0), ("ptr", gr.data_ptr() if gr is not None else 0),
        ("ptr", ga.data_ptr()), ("ptr", gb.data_ptr()), ("int", n),
    ], n)


def pair_bwd_auto(cubin, a, stride_a, b, gl, gr, ga, gb):
    n = ga.numel()
    launch(cubin.lib, cubin.func("alphalang_pair_auto_bwd"), [
        ("ptr", a.data_ptr()), ("int", stride_a), ("ptr", b.data_ptr()),
        ("ptr", gl.data_ptr() if gl is not None else 0), ("ptr", gr.data_ptr() if gr is not None else 0),
        ("ptr", ga.data_ptr()), ("ptr", gb.data_ptr()), ("int", n),
    ], n)


def bits(t):
    return t.detach().contiguous().cpu().view(torch.int32)


def bits_equal(x, y):
    return torch.equal(bits(x), bits(y))


def bench(fn, iters=300, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def test_linear(lib, results):
    explicit = Cubin(lib, ROOT / "target" / "pair_explicit_build" / "alphalang_pair.cubin")
    auto = Cubin(lib, ROOT / "target" / "pair_auto_linear_build" / "alphalang_pair_auto.cubin")
    for f in ("alphalang_pair_fwd", "alphalang_pair_bwd"):
        auto.func(f)
    torch.manual_seed(353)
    passed = 0
    cases = []
    for batch, stride_a in ((6, 128), (3, 64), (2, 96)):
        base = torch.randn(batch, 16, stride_a, device="cuda")
        a = base[:, :, :64]
        b = torch.randn(batch, 16, 64, device="cuda")
        n = b.numel()
        for gmask in ("both", "left", "right", "none"):
            gk = torch.randn_like(b) if gmask in ("both", "left") else None
            gv = torch.randn_like(b) if gmask in ("both", "right") else None
            if gmask == "none":
                # still need a defined grad for the explicit kernel call; both pointers null
                pass
            l_ref, r_ref = torch.empty_like(b), torch.empty_like(b)
            l_aut, r_aut = torch.empty_like(b), torch.empty_like(b)
            pair_fwd(explicit, a, stride_a, b, l_ref, r_ref)
            pair_fwd(auto, a, stride_a, b, l_aut, r_aut)
            assert bits_equal(l_ref, l_aut), f"fwd left differs batch={batch} stride={stride_a}"
            assert bits_equal(r_ref, r_aut), f"fwd right differs batch={batch} stride={stride_a}"
            da_ref, db_ref = torch.empty_like(b), torch.empty_like(b)
            da_aut, db_aut = torch.empty_like(b), torch.empty_like(b)
            if gmask != "none":
                pair_bwd_old(explicit, gk, gv, da_ref, db_ref)
                pair_bwd_old(auto, gk, gv, da_aut, db_aut)
            else:
                # zero-length output with null grads: run on a real-sized buffer with null pointers
                pair_bwd_old(explicit, None, None, da_ref, db_ref)
                pair_bwd_old(auto, None, None, da_aut, db_aut)
                assert torch.count_nonzero(da_aut) == 0 and torch.count_nonzero(db_aut) == 0
            assert bits_equal(da_ref, da_aut), f"bwd da differs mask={gmask}"
            assert bits_equal(db_ref, db_aut), f"bwd db differs mask={gmask}"
            if gmask == "both":
                # linear fact sanity: right ~ a, left ~ b, db ~ gk, da ~ gv
                assert (l_aut.double() - b.double()).abs().max() < 1e-5
                assert (r_aut.double() - a.double()).abs().max() < 1e-5
                # the relation is linear in real arithmetic; the generated f32
                # gradient combines 0.5 and -0.5 terms, so only real-equivalence
                assert (db_aut.double() - gk.double()).abs().max() < 1e-5
                assert (da_aut.double() - gv.double()).abs().max() < 1e-5
            cases.append({"batch": batch, "stride_a": stride_a, "grads": gmask})
            passed += 1
    # edge values: zeros, subnormals, +/-0, large finite
    edge = torch.tensor([0.0, -0.0, 1e-38, -1e-38, 3.0e38, -3.0e38, 1e-20, -1e-20], device="cuda")
    base = torch.zeros(1, 16, 64, device="cuda")
    a = base[:, :, :64]
    a_flat = a.reshape(-1)
    a_flat[: len(edge)] = edge
    b = torch.randn(1, 16, 64, device="cuda")
    gl_, gr_ = torch.randn_like(b), torch.randn_like(b)
    l_ref, r_ref = torch.empty_like(b), torch.empty_like(b)
    l_aut, r_aut = torch.empty_like(b), torch.empty_like(b)
    pair_fwd(explicit, a, 64, b, l_ref, r_ref)
    pair_fwd(auto, a, 64, b, l_aut, r_aut)
    assert bits_equal(l_ref, l_aut) and bits_equal(r_ref, r_aut), "edge forward differs"
    da_ref, db_ref = torch.empty_like(b), torch.empty_like(b)
    da_aut, db_aut = torch.empty_like(b), torch.empty_like(b)
    pair_bwd_old(explicit, gl_, gr_, da_ref, db_ref)
    pair_bwd_old(auto, gl_, gr_, da_aut, db_aut)
    assert bits_equal(da_ref, da_aut) and bits_equal(db_ref, db_aut), "edge backward differs"
    results["linear_bitwise_pass"] = passed
    results["linear_edge_bitwise"] = True

    # timing at realistic element count
    batch, stride_a = 1024, 80
    base = torch.randn(batch, 16, stride_a, device="cuda")
    a = base[:, :, :64]
    b = torch.randn(batch, 16, 64, device="cuda")
    gk, gv = torch.randn_like(b), torch.randn_like(b)
    out = [torch.empty_like(b) for _ in range(4)]
    results["linear_elems"] = b.numel()
    results["explicit_fwd_ms"] = bench(lambda: pair_fwd(explicit, a, stride_a, b, out[0], out[1]))
    results["auto_fwd_ms"] = bench(lambda: pair_fwd(auto, a, stride_a, b, out[0], out[1]))
    results["explicit_bwd_ms"] = bench(lambda: pair_bwd_old(explicit, gk, gv, out[2], out[3]))
    results["auto_bwd_ms"] = bench(lambda: pair_bwd_old(auto, gk, gv, out[2], out[3]))


def test_gate(lib, results):
    cubin = Cubin(lib, ROOT / "target" / "pair_auto_gate_build" / "alphalang_pair_auto.cubin")
    cubin.func("alphalang_pair_auto_bwd")
    torch.manual_seed(97)
    batch, stride_a = 256, 80
    base = (torch.rand(batch, 16, stride_a, device="cuda") * 4.0 - 2.0)
    q = base[:, :, :64]
    k = torch.randn(batch, 16, 64, device="cuda")
    gl = torch.randn_like(k)
    gr = torch.randn_like(k)
    left, right = torch.empty_like(k), torch.empty_like(k)
    ga, gb = torch.empty_like(k), torch.empty_like(k)
    pair_fwd(cubin, q, stride_a, k, left, right)
    pair_bwd_auto(cubin, q, stride_a, k, gl, gr, ga, gb)
    qd, kd = q.double(), k.double()
    ad = torch.tanh(qd)
    s = torch.sign(ad)
    left_ref = ad * kd + (1.0 - ad.abs()) * 0.25
    right_ref = ad * 0.5 + (1.0 - ad.abs()) * kd
    dl_dq = (1.0 - ad * ad) * (kd - s * 0.25)
    dl_dk = ad
    dr_dq = (1.0 - ad * ad) * (0.5 - s * kd)
    dr_dk = 1.0 - ad.abs()
    ga_ref = gl.double() * dl_dq + gr.double() * dr_dq
    gb_ref = gl.double() * dl_dk + gr.double() * dr_dk
    metrics = {}
    for name, got, ref in (("fwd_left", left, left_ref), ("fwd_right", right, right_ref),
                           ("bwd_ga", ga, ga_ref), ("bwd_gb", gb, gb_ref)):
        diff = (got.double() - ref).abs()
        abs_err = diff.max().item()
        rel = diff / ref.abs().clamp_min(1e-3)
        rel_err = rel.max().item()
        metrics[name] = {"max_abs": abs_err, "max_rel": rel_err}
        assert abs_err < 2e-4 or rel_err < 1e-3, f"{name} error abs={abs_err} rel={rel_err}"
    results["gate_metrics"] = metrics

    # kink at q = 0: sign(0)=0; with gl=1, gr=0 the q-gradient is exactly k
    z = torch.zeros_like(k)
    k2 = torch.randn(4, 16, 64, device="cuda")
    base2 = torch.zeros(4, 16, 64, device="cuda")
    left2, right2 = torch.empty_like(k2), torch.empty_like(k2)
    ga2, gb2 = torch.empty_like(k2), torch.empty_like(k2)
    pair_fwd(cubin, base2, 64, k2, left2, right2)
    assert bits_equal(left2, torch.full_like(left2, 0.25)), "q=0: left must be the constant 0.25"
    assert bits_equal(right2, k2), "q=0: right must be bit-equal to k"
    g = torch.ones_like(k2)
    pair_bwd_auto(cubin, base2, 64, k2, g, z, ga2, gb2)
    assert bits_equal(ga2, k2), "q=0 kink: ga should be bit-equal to k with gl=1, gr=0"
    assert bits_equal(gb2, torch.zeros_like(gb2)), "q=0 kink: gb should be zero with gr=0"
    results["gate_kink_zero_bits"] = True

    # saturation: |q|=20 -> tanh=+/-1 exactly in f32 -> 1-a^2 = 0 -> q-grad exactly 0
    for qval in (20.0, -20.0, 50.0, -50.0):
        qs = torch.full_like(k2, qval)
        gs = torch.ones_like(k2)
        pair_fwd(cubin, qs, 64, k2, left2, right2)
        pair_bwd_auto(cubin, qs, 64, k2, gs, gs, ga2, gb2)
        assert torch.count_nonzero(ga2) == 0, f"saturated q={qval}: ga must be zero"
        # b-gradient stays finite: gb = gl*a + gr*(1-|a|) with a=sign(q)
        assert torch.isfinite(gb2).all()
    results["gate_saturation_zero"] = True

    # one-sided grads (null pointer) vs analytic
    ga3, gb3 = torch.empty_like(k), torch.empty_like(k)
    pair_bwd_auto(cubin, q, stride_a, k, None, gr, ga3, gb3)
    assert ((ga3.double() - gr.double() * dr_dq).abs() / (gr.double() * dr_dq).abs().clamp_min(1e-3)).max() < 1e-3
    assert ((gb3.double() - gr.double() * dr_dk).abs() / (gr.double() * dr_dk).abs().clamp_min(1e-3)).max() < 1e-3
    pair_bwd_auto(cubin, q, stride_a, k, None, None, ga3, gb3)
    assert torch.count_nonzero(ga3) == 0 and torch.count_nonzero(gb3) == 0
    results["gate_null_grads"] = True


def main():
    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    lib = load_driver()
    cu_check(lib, lib.cuInit(0), "cuInit")
    results = {}
    test_linear(lib, results)
    print("linear:", {k: v for k, v in results.items() if k.startswith("linear") or k.endswith("_ms")})
    test_gate(lib, results)
    print("gate_metrics:", results["gate_metrics"])
    print("gate flags:", {k: v for k, v in results.items() if k.startswith("gate_") and v is True})
    import json
    print("RESULT " + json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
