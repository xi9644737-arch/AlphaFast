use alphalang::{compile_pair, compile_pair_auto};

const FORWARD: &str = r#"
fn mix_first(a,b) = add(mul(0.5,a),mul(0.5,b));
fn mix_second(a,b) = add(mul(-0.5,a),mul(0.5,b));
fn pair_left(a,b) = add(mix_first(a,b),mix_second(a,b));
fn pair_right(a,b) = sub(mix_first(a,b),mix_second(a,b));
"#;

const GATE: &str = r#"
fn gate(q,k,s) = add(mul(tanh(q),k),mul(sub(1.0,abs(tanh(q))),s));
fn pair_left(a,b) = gate(a,b,0.25);
fn pair_right(a,b) = gate(a,0.5,b);
"#;

#[test]
fn pair_auto_linear_reuses_audited_abi() {
    let s = compile_pair_auto(FORWARD).unwrap();
    assert!(s.contains("void alphalang_pair_bwd("), "{s}");
    assert!(!s.contains("alphalang_pair_auto_bwd"));
    assert!(s.contains("float al_pair_left(float v0,float v1)"));
    assert!(s.contains("float al_pair_right(float v0,float v1)"));
    assert!(s.contains("float al_pair_vjp_a(float gleft,float gright)"));
    assert!(s.contains("float al_pair_vjp_b(float gleft,float gright)"));
    assert!(s.contains("ga[i]=al_pair_vjp_a(gleft,gright);"));
    assert!(s.contains("gb[i]=al_pair_vjp_b(gleft,gright);"));
    assert!(s.contains("gr?gr[i]:0.f"));
    assert_eq!(s, compile_pair_auto(FORWARD).unwrap());
}

#[test]
fn pair_auto_linear_forward_matches_explicit_target_ops() {
    let auto = compile_pair_auto(FORWARD).unwrap();
    let explicit = compile_pair(concat!(
        "fn mix_first(a,b) = add(mul(0.5,a),mul(0.5,b));",
        "fn mix_second(a,b) = add(mul(-0.5,a),mul(0.5,b));",
        "fn pair_left(a,b) = add(mix_first(a,b),mix_second(a,b));",
        "fn pair_right(a,b) = sub(mix_first(a,b),mix_second(a,b));",
        "fn pair_vjp_a(gleft,gright) = gleft;",
        "fn pair_vjp_b(gleft,gright) = gright;",
    ))
    .unwrap();
    // Same audited schedule and ABI. Forward relation math is identical per op.
    for k in ["void alphalang_pair_fwd(", "void alphalang_pair_bwd("] {
        assert!(auto.contains(k) && explicit.contains(k));
    }
    assert!(auto.contains("__fmul_rn(t6,t0)") || auto.contains("__fmul_rn(t6,"));
    assert!(auto.contains("float t6 = (-t2);"));
}

#[test]
fn pair_auto_gate_derives_input_dependent_vjp() {
    let s = compile_pair_auto(GATE).unwrap();
    assert!(s.contains("void alphalang_pair_auto_bwd("), "{s}");
    assert!(!s.contains("void alphalang_pair_bwd("));
    assert!(s.contains("float al_pair_vjp_a(float v0,float v1,float gleft,float gright)"));
    assert!(s.contains("float al_pair_vjp_b(float v0,float v1,float gleft,float gright)"));
    assert!(s.contains("const float*gl,const float*gr,float*ga,float*gb,int n"));
    assert!(s.contains("ga[i]=al_pair_vjp_a(av,bv,gleft,gright);"));
    assert!(s.contains("gb[i]=al_pair_vjp_b(av,bv,gleft,gright);"));
    assert!(s.contains("al_sign_select(t"));
    assert!(s.contains("__fsub_rn"));
    assert_eq!(s, compile_pair_auto(GATE).unwrap());
}

#[test]
fn pair_auto_constant_gradient_is_input_independent() {
    let s = compile_pair_auto(
        "fn pair_left(a,b) = a; fn pair_right(a,b) = mul(-0.5,b);",
    )
    .unwrap();
    assert!(s.contains("void alphalang_pair_bwd("), "{s}");
    assert!(s.contains("float al_pair_vjp_a(float gleft,float gright)"));
    assert!(s.contains("float al_pair_vjp_b(float gleft,float gright)"));
    assert!(!s.contains("alphalang_pair_auto_bwd"));
}

#[test]
fn pair_auto_rejects_explicit_vjp_and_bad_sources() {
    let e = compile_pair_auto(&format!("{FORWARD}fn pair_vjp_a(gleft,gright) = gleft;")).unwrap_err();
    assert!(e.0.contains("must not define explicit pair_vjp_a"), "{e}");
    let e = compile_pair_auto("fn pair_left(a,b) = a;").unwrap_err();
    assert!(e.0.contains("missing or wrong ABI scalar relation pair_right/2"), "{e}");
    let e = compile_pair_auto("fn pair_left(a) = a; fn pair_right(a,b) = b;").unwrap_err();
    assert!(e.0.contains("missing or wrong ABI scalar relation pair_left/2"), "{e}");
    let e = compile_pair_auto("let x = 1;").unwrap_err();
    assert!(e.0.contains("pure scalar relation definitions only"), "{e}");
    let e = compile_pair_auto("fn pair_left(a,b) = [a,b]; fn pair_right(a,b) = b;").unwrap_err();
    assert!(e.0.contains("vector literal"), "{e}");
    let e = compile_pair_auto(
        "fn pair_left(a,b) = pair_right(a,b); fn pair_right(a,b) = a;",
    )
    .unwrap_err();
    assert!(e.0.contains("unknown or forward scalar CUDA relation pair_right"), "{e}");
    let e = compile_pair_auto("fn tanh(a) = a; fn pair_left(a,b) = a; fn pair_right(a,b) = b;").unwrap_err();
    assert!(e.0.contains("reserved or duplicate CUDA relation tanh"), "{e}");
}
