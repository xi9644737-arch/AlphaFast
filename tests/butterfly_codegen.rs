#[test] fn fixed_xor_butterfly_codegen_preserves_scalar_math_and_layout(){
 let source=include_str!("../examples/butterfly_fixed.alpha");
 let out=alphalang::compile_butterfly(source).unwrap();
 assert!(out.contains("return __fadd_rn(__fmul_rn(v0,v2),__fmul_rn(v1,v3));"));
 assert!(out.contains("__shfl_xor_sync(0xffffffffu,x,1<<s)"));
 assert!(out.contains("sh[c^(1<<s)]"));
 assert!(out.contains("dw_parts[base+step]"));
 assert!(out.contains("dx_parts[(side*2+1)*step+i]"));
 assert_eq!(out,alphalang::compile_butterfly(source).unwrap());
 assert!(alphalang::compile_butterfly("print 1;").is_err());
}

#[test] fn alternative_warp_mapping_keeps_math_and_removes_shared_barriers(){
 let source=include_str!("../examples/butterfly_fixed.alpha");let a=alphalang::compile_butterfly(source).unwrap();let b=alphalang::compile_butterfly_warp(source).unwrap();
 assert_eq!(a.split("// Actual E01 fixed XOR").next(),b.split("__device__ __forceinline__ int bw_pair").next());
 assert!(b.contains("v[r^(1<<(s-5))]"));assert!(b.contains("__shfl_xor_sync"));assert!(!b.contains("__syncthreads"));assert!(!b.contains("__shared__"));
 assert!(b.contains("alphalang_butterfly_warp_bwd"));assert_eq!(b,alphalang::compile_butterfly_warp(source).unwrap());
}