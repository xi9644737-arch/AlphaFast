use alphalang::compile_pair;
const SRC:&str=include_str!("../examples/pair_history.alpha");
#[test] fn pair_lowers_two_outputs_and_two_vjp() {
    let x=compile_pair(SRC).unwrap();
    assert!(x.contains("alphalang_pair_fwd("));
    assert!(x.contains("alphalang_pair_bwd("));
    assert!(x.contains("left[i]=al_pair_left(av,bv);"));
    assert!(x.contains("right[i]=al_pair_right(av,bv);"));
    assert!(x.contains("ga[i]=al_pair_vjp_a(gleft,gright);"));
    assert!(x.contains("gr?gr[i]:0.f"));
    assert!(x.contains("a[(i/64)*strideA+i%64]"));
    assert!(x.contains("__fsub_rn(al_mix_first(v0,v1),al_mix_second(v0,v1))"));
}
#[test] fn pair_source_changes_real_dual_output_compilation() {
    let x=compile_pair(SRC).unwrap();
    let y=compile_pair(&SRC.replace("fn pair_left(a,b) = add(mix_first(a,b),mix_second(a,b));","fn pair_left(a,b) = mul(a,b);")).unwrap();
    assert_ne!(x,y);
    assert!(y.contains("float al_pair_left(float v0,float v1){return __fmul_rn(v0,v1);}"));
}
#[test] fn pair_reject_missing_wrong_arity_effects() {
    for invalid in ["print 1;","fn pair_left(a,b)=a;","fn pair_left(a,b)=unknown(a,b);"] {
        assert!(compile_pair(invalid).is_err());
    }
    assert!(compile_pair(&SRC.replace("fn pair_vjp_b(gleft,gright)","fn pair_missing(gleft,gright)")).is_err());
    assert!(compile_pair(&SRC.replace("mul(0.5,a)","[a,b]")).is_err());
}
#[test] fn pair_codegen_deterministic() {
    assert_eq!(compile_pair(SRC).unwrap(),compile_pair(SRC).unwrap());
}
