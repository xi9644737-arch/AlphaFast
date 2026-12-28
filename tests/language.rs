use alphalang::{alpha,execute,gate,scan,Value};

fn s(x:f64)->Value{Value::Scalar(x)}
fn v(x:&[f64])->Value{Value::Vector(x.to_vec())}
fn close(a:f64,b:f64){assert!((a-b).abs()<1e-12,"{a} != {b}")}
#[test] fn scalar_signed_relation_exact(){assert_eq!(alpha(&s(-0.5),&s(4.),&s(2.)).unwrap(),s(-1.));}
#[test] fn zero_gate_preserves_state(){assert_eq!(alpha(&s(0.),&s(99.),&s(-4.)).unwrap(),s(-4.));}
#[test] fn extrema_are_signed_read(){assert_eq!(alpha(&s(1.),&s(9.),&s(-4.)).unwrap(),s(9.));assert_eq!(alpha(&s(-1.),&s(9.),&s(-4.)).unwrap(),s(-9.));}
#[test] fn query_tanh_matches_formula(){close(gate(&s(0.7),&s(-3.),&s(2.)).unwrap().scalar().unwrap(),0.7f64.tanh()*-3.+(1.-0.7f64.tanh().abs())*2.);}
#[test] fn vector_broadcast_and_sign(){assert_eq!(alpha(&v(&[-0.5,0.5]),&s(4.),&v(&[2.,2.])).unwrap(),v(&[-1.,3.]));}
#[test] fn vector_shape_reject(){assert!(alpha(&v(&[0.]),&v(&[1.,2.]),&s(0.)).is_err());}
#[test] fn finite_contract(){assert!(gate(&s(f64::NAN),&s(1.),&s(0.)).is_err());assert!(alpha(&s(1.),&s(f64::INFINITY),&s(2.)).is_err());assert!(execute("let x = 1e309;",false).is_err());}
#[test] fn outside_coefficient_reject(){assert!(alpha(&s(2.),&s(1.),&s(0.)).is_err());assert!(alpha(&s(2.),&v(&[]),&s(0.)).is_err());}
#[test] fn scan_prefix_causality(){let a=scan(&v(&[0.1,-0.5,0.8]),&v(&[2.,4.,3.]),&s(0.)).unwrap();let b=scan(&v(&[0.1,-0.5,5.]),&v(&[2.,4.,-200.]),&s(0.)).unwrap();if let (Value::Vector(a),Value::Vector(b))=(a,b){assert_eq!(&a[..2],&b[..2]);assert_ne!(a[2],b[2]);}else{panic!()}}
#[test] fn scan_explicit_recurrence(){let q=[-0.1,0.2,0.7];let k=[1.,2.,3.];let mut st=s(-0.4);let out=scan(&v(&q),&v(&k),&st).unwrap();if let Value::Vector(out)=out {for i in 0..3{st=gate(&s(q[i]),&s(k[i]),&st).unwrap();assert_eq!(st,s(out[i]));}}else{panic!()}}
#[test] fn state_and_relation_program(){let src="fn update(a,k,s) = alpha(a,k,s); state s = 0; repeat 3 { set s = update(0.5,2,s); } assert s == 1.75; print s;";assert_eq!(execute(src,true).unwrap(),vec!["1.75"]);}
#[test] fn immutable_and_shape_guard(){assert!(execute("let x=1; set x=2;",false).is_err());assert!(execute("state x=[1,2]; set x=[1];",false).is_err());}
#[test] fn pure_relation_cannot_capture_global(){assert!(execute("let a=1; fn f(x)=x+a; print f(2);",true).is_err());}
#[test] fn precedence_and_parser_errors(){assert_eq!(execute("print -2*3+10/2; assert_close(0.1+0.2,0.3,1e-12);",true).unwrap(),["-1"]);assert!(execute("let x=[1,2;",false).is_err());assert!(execute("print 1/0;",true).is_err());}
#[test] fn check_suppresses_print_but_detects_assert(){assert!(execute("print 2;",false).unwrap().is_empty());assert!(execute("assert 1 == 2;",false).is_err());}
#[test] fn bounded_property_grid(){for i in -20..=20 {for j in -10..=10{for k in -10..=10 {let a=i as f64/20.;let x=j as f64/10.;let y=k as f64/10.;let z=alpha(&s(a),&s(x),&s(y)).unwrap().scalar().unwrap();assert!(z.abs()<=1.+1e-15);close(z,a*x+(1.-a.abs())*y);}}}}
#[test] fn recursive_limit(){assert!(execute("fn f(x)=f(x); print f(0);",true).is_err());}
#[test] fn deterministic_replay(){let p="state x=[0,1]; repeat 5 { set x=gate([0.2,-0.3],[2,3],x); } print x;";assert_eq!(execute(p,true).unwrap(),execute(p,true).unwrap());}
#[test] fn scan_type_index_and_len(){assert_eq!(execute("let r=scan([0,0],[5,6],3); assert len(r)==2; print at(r,1);",true).unwrap(),["3"]);assert!(execute("print at([0],1);",true).is_err());}
