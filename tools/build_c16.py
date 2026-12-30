"""Build a cubin from AlphaLang-generated CUDA using NVIDIA NVRTC.
No Python package imports, credentials, model weights, or runtime GPU execution.
"""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--alpha", required=True, type=Path, help="compiled AlphaLang executable")
ap.add_argument("--source", required=True, type=Path, help="actual .alpha scalar relation source")
ap.add_argument("--out", required=True, type=Path, help="output directory (build artifacts)")
ap.add_argument("--nvrtc", required=True, type=Path, help="explicit NVIDIA nvrtc dynamic library")
ap.add_argument("--arch", default="sm_120")
ap.add_argument("--target", choices=("c16","c16-recompute-b","pair","pair-auto","butterfly","butterfly-warp"), default="c16")
args = ap.parse_args()
if args.arch != "sm_120":
    ap.error("v0.2.0 audited C16 target uses sm_120")
args.out.mkdir(parents=True, exist_ok=True)
symbol = args.target.replace("-", "_")
cu = args.out / f"alphalang_{symbol}.cu"
cubin = args.out / f"alphalang_{symbol}.cubin"
subprocess.run([str(args.alpha.resolve()), f"compile-{args.target}", str(args.source.resolve()), str(cu.resolve())], check=True)
auto_new = args.target == "pair-auto" and "alphalang_pair_auto_bwd" in cu.read_text(encoding="utf-8")
os.environ["PATH"] = str(args.nvrtc.resolve().parent) + os.pathsep + os.environ.get("PATH","")
handle = os.add_dll_directory(str(args.nvrtc.resolve().parent)) if os.name == "nt" else None
n = c.CDLL(str(args.nvrtc.resolve()))
pr = c.c_void_p()
for name, types in [
    ("nvrtcCreateProgram", [c.POINTER(c.c_void_p),c.c_char_p,c.c_char_p,c.c_int,c.c_void_p,c.c_void_p]),
    ("nvrtcCompileProgram", [c.c_void_p,c.c_int,c.POINTER(c.c_char_p)]),
    ("nvrtcDestroyProgram", [c.POINTER(c.c_void_p)]),
    ("nvrtcGetCUBINSize", [c.c_void_p,c.POINTER(c.c_size_t)]),
    ("nvrtcGetCUBIN", [c.c_void_p,c.c_void_p]),
    ("nvrtcGetProgramLogSize", [c.c_void_p,c.POINTER(c.c_size_t)]),
    ("nvrtcGetProgramLog", [c.c_void_p,c.c_void_p]),
]:
    getattr(n,name).argtypes=types
    getattr(n,name).restype=c.c_int
def check(code, label):
    if code: raise RuntimeError(f"{label}: NVIDIA NVRTC error {code}")
def query(k):
    sz=c.c_size_t()
    check(getattr(n,"nvrtcGet"+k+"Size")(pr,c.byref(sz)),k+" size")
    b=c.create_string_buffer(sz.value)
    check(getattr(n,"nvrtcGet"+k)(pr,c.cast(b,c.c_void_p)),k)
    return b.raw
src=cu.read_bytes()
check(n.nvrtcCreateProgram(c.byref(pr),src,f"alphalang_{symbol}.cu".encode(),0,None,None),"create")
flags=[f"--gpu-architecture={args.arch}"]
try:
    err=n.nvrtcCompileProgram(pr,len(flags),(c.c_char_p*len(flags))(*(s.encode() for s in flags)))
    log=query("ProgramLog").decode("utf-8","replace").rstrip("\0")
    if err: raise RuntimeError(f"NVRTC compilation failed ({err}): {log}")
    cubin.write_bytes(query("CUBIN"))
finally:
    check(n.nvrtcDestroyProgram(c.byref(pr)),"destroy")
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if args.target == "pair-auto":
    schema = "alphalang_pair_auto_build_v1" if auto_new else "alphalang_pair_build_v1"
    abi = ["alphalang_pair_fwd", "alphalang_pair_auto_bwd" if auto_new else "alphalang_pair_bwd"]
else:
    schema = f"alphalang_{args.target}_build_v1"
    abi = [f"alphalang_{symbol}_fwd", f"alphalang_{symbol}_bwd"]
meta={"schema":schema,"source_sha256":sha(args.source),"interpreter_sha256":sha(args.alpha),
      "generated_cuda_sha256":sha(cu),"cubin_sha256":sha(cubin),"nvrtc_sha256":sha(args.nvrtc),
      "flags":flags,"abi": abi,"launch":({"grid":["B",8,1],"block":[128,1,1],"shared_static_bytes":512} if args.target.startswith("c16") else {"grid":["N","G",1],"block":[128,1,1],"shared_static_bytes":512} if args.target=="butterfly" else {"grid":["ceil(N*G/4)",1,1],"block":[128,1,1],"shared_static_bytes":0} if args.target=="butterfly-warp" else {"grid":["ceil(n/256)",1,1],"block":[256,1,1],"shared_static_bytes":0}),"compile_log":log}
if args.target == "pair-auto":
    meta["generator_target"] = "pair-auto"
    meta["vjp_mode"] = "automatic"
    meta["vjp_input_dependent"] = auto_new
(args.out/"build_receipt.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
print(json.dumps(meta,indent=2))

