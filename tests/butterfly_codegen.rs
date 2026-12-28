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
