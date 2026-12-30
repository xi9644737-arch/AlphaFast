use alphalang::{coupled_relations,execute};
fn gram(x:&[f64])->[f64;4]{[x[0]*x[0]+x[2]*x[2],x[0]*x[1]+x[2]*x[3],x[0]*x[1]+x[2]*x[3],x[1]*x[1]+x[3]*x[3]]}
fn invariants(s:[f64;4])->(f64,f64){(s[0]+s[3],s[0]*s[3]-s[1]*s[2])}
#[test]fn preserves_per_relation_spectrum_and_recomposes(){let c=0.5_f64.sqrt();let x=[0.75,0.,0.,0.25,0.75*c,-0.25*c,0.75*c,0.25*c];let y=coupled_relations(&x,2,2).unwrap();for i in 0..2{let (a,b)=invariants(gram(&x[i*4..i*4+4]));let (u,v)=invariants(gram(&y[i*4..i*4+4]));assert!((a-u).abs()<1e-12);assert!((b-v).abs()<1e-12);}let s=gram(&y[..4]);let t=gram(&y[4..]);assert!((s[0]*t[1]+s[1]*t[3]-t[0]*s[1]-t[1]*s[3]).abs()>1e-8);}
#[test]fn shape_and_nonfinite_guards(){assert!(coupled_relations(&[0.;8],2,3).is_err());assert!(coupled_relations(&[f64::NAN;8],2,2).is_err());assert!(coupled_relations(&[1.;8],2,2).is_err());}
#[test]fn language_can_call_same_primitive(){let r=execute("state x = [0.1,0,0,0.2,0.2,0,0,0.1]; set x = coupled(x,2,2); assert len(x) == 8;",false);assert!(r.is_ok(),"{:?}",r);}
