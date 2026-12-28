use alphalang::compile_c16;
const SOURCE:&str=include_str!("../examples/c16_fused.alpha");
#[test] fn lowers_real_c16_abi_and_schedule(){
    let s=compile_c16(SOURCE).unwrap();
    assert!(s.contains("alphalang_c16_fwd("));
    assert!(s.contains("alphalang_c16_bwd("));
    assert!(s.contains("__shfl_up_sync(0xffffffffu,x.b,8)"));
    assert!(s.contains("__shfl_up_sync(0xffffffffu,x.b,16)"));
    assert!(s.contains("return fmaf(v0,v1,v2);"));
    assert!(s.contains("return __fmul_rn(v0,v1);"));
    assert!(s.contains("al_prepare_a(x[j])"));
    assert!(s.contains("al_gateback_history_r"));
}
#[test] fn source_relation_actually_controls_generated_math(){
    let base=compile_c16(SOURCE).unwrap();
    let revised=SOURCE.replace("fn prepare_u(a, k) = mul(a, k);","fn prepare_u(a, k) = add(a, k);");
    let changed=compile_c16(&revised).unwrap();
    assert_ne!(base,changed);
    assert!(changed.contains("float al_prepare_u(float v0,float v1){return __fadd_rn(v0,v1);}"));
    assert!(base.contains("float al_prepare_u(float v0,float v1){return __fmul_rn(v0,v1);}"));
}
#[test] fn deterministic_codegen_no_hidden_dependency(){
    assert_eq!(compile_c16(SOURCE).unwrap(),compile_c16(SOURCE).unwrap());
}
#[test] fn compiler_rejects_effects_missing_abi_unknown_calls_and_vector(){
    assert!(compile_c16("print 1;").is_err());
    assert!(compile_c16("fn compose_b(a,b)=mul(a,b);").is_err());
    assert!(compile_c16(&SOURCE.replace("mul(a, k)","system(a, k)")).is_err());
    assert!(compile_c16(&SOURCE.replace("mul(a, k)","[a,k]")).is_err());
}
#[test] fn rejects_arity_and_nonfinite_f32_literal(){
    assert!(compile_c16(&SOURCE.replace("mul(a, k)","mul(a)")).is_err());
    assert!(compile_c16(&SOURCE.replace("mul(a, k)","1e100")).is_err());
}
