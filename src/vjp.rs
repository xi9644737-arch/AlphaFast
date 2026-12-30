//! Source-derived reverse-mode VJP for the pair f32 pointwise target.
//! The forward graph is built from the audited scalar relations with exact
//! f32 literals and explicit rounded operations; no reassociation or algebra
//! simplification is applied. Reverse rules only use the nine scalar
//! intrinsics, with the sign_select zero-at-zero convention for |x|.
use super::{Error, Expr, Parser, Stmt, Tok, lex};
use super::cuda::INTRINSICS;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

const MAX_NODES: usize = 250_000;
const MAX_EXPANSION_DEPTH: usize = 512;

#[derive(Clone)]
struct FnDef {
    name: String,
    params: Vec<String>,
    body: Expr,
}

#[derive(Clone)]
enum FOp {
    In(u8),
    Num(u32),
    Neg(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Tanh(usize),
    Abs(usize),
    Exp(usize),
    Fma(usize, usize, usize),
    SignSelect(usize, usize),
}

#[derive(Clone)]
enum DOp {
    GLeft,
    GRight,
    Const(u32),
    F(usize),
    Neg(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    SignSelect(usize, usize),
}

struct Builder {
    defs: Vec<FnDef>,
    nodes: Vec<FOp>,
    consts: HashMap<u32, usize>,
    calls: HashMap<(usize, Vec<usize>), usize>,
}

impl Builder {
    fn mk(&mut self, op: FOp) -> Result<usize, Error> {
        if self.nodes.len() >= MAX_NODES {
            return Err(Error::new("automatic VJP node limit"));
        }
        self.nodes.push(op);
        Ok(self.nodes.len() - 1)
    }
    fn constant(&mut self, x: f64) -> Result<usize, Error> {
        let f = x as f32;
        if !f.is_finite() {
            return Err(Error::new("CUDA f32 literal overflow"));
        }
        let bits = f.to_bits();
        if let Some(&id) = self.consts.get(&bits) {
            return Ok(id);
        }
        let id = self.mk(FOp::Num(bits))?;
        self.consts.insert(bits, id);
        Ok(id)
    }
    fn call(&mut self, idx: usize, args: Vec<usize>, depth: usize) -> Result<usize, Error> {
        if depth > MAX_EXPANSION_DEPTH {
            return Err(Error::new("automatic VJP expansion depth limit"));
        }
        let key = (idx, args.clone());
        if let Some(&id) = self.calls.get(&key) {
            return Ok(id);
        }
        let params = self.defs[idx].params.clone();
        let body = self.defs[idx].body.clone();
        let mut env = HashMap::new();
        for (p, a) in params.iter().zip(args.iter()) {
            env.insert(p.clone(), *a);
        }
        let id = self.expand(&body, &env, idx, depth)?;
        self.calls.insert(key, id);
        Ok(id)
    }
    fn expand(&mut self, e: &Expr, env: &HashMap<String, usize>, owner: usize, depth: usize) -> Result<usize, Error> {
        if depth > MAX_EXPANSION_DEPTH {
            return Err(Error::new("automatic VJP expansion depth limit"));
        }
        match e {
            Expr::Num(x) => self.constant(*x),
            Expr::Var(v) => env.get(v).copied().ok_or_else(|| Error::new(format!("unknown scalar parameter {v}"))),
            Expr::Vector(_) => Err(Error::new("pair VJP scalar relation cannot contain a vector literal")),
            Expr::Neg(x) => {
                let a = self.expand(x, env, owner, depth + 1)?;
                self.mk(FOp::Neg(a))
            }
            Expr::Bin(op, x, y) => {
                let a = self.expand(x, env, owner, depth + 1)?;
                let b = self.expand(y, env, owner, depth + 1)?;
                let node = match op {
                    Tok::Plus => FOp::Add(a, b),
                    Tok::Minus => FOp::Sub(a, b),
                    Tok::Mul => FOp::Mul(a, b),
                    Tok::Div => FOp::Div(a, b),
                    _ => return Err(Error::new("unsupported scalar CUDA operator")),
                };
                self.mk(node)
            }
            Expr::Call(n, args) => {
                let mut vals = Vec::with_capacity(args.len());
                for x in args {
                    vals.push(self.expand(x, env, owner, depth + 1)?);
                }
                if let Some((_, arity)) = INTRINSICS.iter().find(|(k, _)| *k == n.as_str()) {
                    if vals.len() != *arity {
                        return Err(Error::new(format!("{n} expects {arity} scalar inputs")));
                    }
                    return match n.as_str() {
                        "tanh" => self.mk(FOp::Tanh(vals[0])),
                        "abs" => self.mk(FOp::Abs(vals[0])),
                        "exp" => self.mk(FOp::Exp(vals[0])),
                        "add" => self.mk(FOp::Add(vals[0], vals[1])),
                        "sub" => self.mk(FOp::Sub(vals[0], vals[1])),
                        "mul" => self.mk(FOp::Mul(vals[0], vals[1])),
                        "div" => self.mk(FOp::Div(vals[0], vals[1])),
                        "fma" => self.mk(FOp::Fma(vals[0], vals[1], vals[2])),
                        "sign_select" => self.mk(FOp::SignSelect(vals[0], vals[1])),
                        _ => unreachable!(),
                    };
                }
                let idx = match self.defs.iter().position(|d| d.name == n.as_str()) {
                    Some(i) if i < owner => i,
                    _ => return Err(Error::new(format!("unknown or forward scalar CUDA relation {n}"))),
                };
                let want = self.defs[idx].params.len();
                if vals.len() != want {
                    return Err(Error::new(format!("{n} expects {want} scalar inputs")));
                }
                self.call(idx, vals, depth + 1)
            }
        }
    }
}

fn dmk(dnodes: &mut Vec<DOp>, op: DOp) -> Result<usize, Error> {
    if dnodes.len() >= MAX_NODES {
        return Err(Error::new("automatic VJP cotangent limit"));
    }
    dnodes.push(op);
    Ok(dnodes.len() - 1)
}

fn f_dnode(dnodes: &mut Vec<DOp>, nodes: &[FOp], fid: usize) -> Result<usize, Error> {
    match nodes[fid] {
        FOp::Num(bits) => dmk(dnodes, DOp::Const(bits)),
        _ => dmk(dnodes, DOp::F(fid)),
    }
}

fn mul_contrib(dnodes: &mut Vec<DOp>, nodes: &[FOp], d: usize, operand: usize) -> Result<usize, Error> {
    let od = f_dnode(dnodes, nodes, operand)?;
    dmk(dnodes, DOp::Mul(d, od))
}

fn accumulate(cot: &mut [Option<usize>], dnodes: &mut Vec<DOp>, node: usize, contrib: usize) -> Result<(), Error> {
    match cot[node] {
        Some(existing) => {
            let id = dmk(dnodes, DOp::Add(existing, contrib))?;
            cot[node] = Some(id);
        }
        None => cot[node] = Some(contrib),
    }
    Ok(())
}

fn reverse(nodes: &[FOp], left: usize, right: usize) -> Result<(Vec<DOp>, Option<usize>, Option<usize>), Error> {
    let mut dnodes = Vec::new();
    let gleft = dmk(&mut dnodes, DOp::GLeft)?;
    let gright = dmk(&mut dnodes, DOp::GRight)?;
    let mut cot: Vec<Option<usize>> = vec![None; nodes.len()];
    cot[left] = Some(gleft);
    match cot[right] {
        Some(existing) => {
            let id = dmk(&mut dnodes, DOp::Add(existing, gright))?;
            cot[right] = Some(id);
        }
        None => cot[right] = Some(gright),
    }
    for id in (0..nodes.len()).rev() {
        let Some(d) = cot[id] else { continue; };
        match nodes[id].clone() {
            FOp::In(_) | FOp::Num(_) => {}
            FOp::Neg(x) => {
                let c = dmk(&mut dnodes, DOp::Neg(d))?;
                accumulate(&mut cot, &mut dnodes, x, c)?;
            }
            FOp::Add(x, y) => {
                accumulate(&mut cot, &mut dnodes, x, d)?;
                accumulate(&mut cot, &mut dnodes, y, d)?;
            }
            FOp::Sub(x, y) => {
                accumulate(&mut cot, &mut dnodes, x, d)?;
                let c = dmk(&mut dnodes, DOp::Neg(d))?;
                accumulate(&mut cot, &mut dnodes, y, c)?;
            }
            FOp::Mul(x, y) => {
                let cx = mul_contrib(&mut dnodes, nodes, d, y)?;
                let cy = mul_contrib(&mut dnodes, nodes, d, x)?;
                accumulate(&mut cot, &mut dnodes, x, cx)?;
                accumulate(&mut cot, &mut dnodes, y, cy)?;
            }
            FOp::Div(x, y) => {
                let cx = {
                    let yd = f_dnode(&mut dnodes, nodes, y)?;
                    dmk(&mut dnodes, DOp::Div(d, yd))?
                };
                let dy = {
                    let xd = f_dnode(&mut dnodes, nodes, x)?;
                    let y1 = f_dnode(&mut dnodes, nodes, y)?;
                    let y2 = dmk(&mut dnodes, DOp::Mul(y1, y1))?;
                    let q = dmk(&mut dnodes, DOp::Div(xd, y2))?;
                    let m = dmk(&mut dnodes, DOp::Mul(d, q))?;
                    dmk(&mut dnodes, DOp::Neg(m))?
                };
                accumulate(&mut cot, &mut dnodes, x, cx)?;
                accumulate(&mut cot, &mut dnodes, y, dy)?;
            }
            FOp::Tanh(x) => {
                let self_d = f_dnode(&mut dnodes, nodes, id)?;
                let sq = dmk(&mut dnodes, DOp::Mul(self_d, self_d))?;
                let one = dmk(&mut dnodes, DOp::Const(1.0f32.to_bits()))?;
                let denom = dmk(&mut dnodes, DOp::Sub(one, sq))?;
                let c = dmk(&mut dnodes, DOp::Mul(d, denom))?;
                accumulate(&mut cot, &mut dnodes, x, c)?;
            }
            FOp::Abs(x) => {
                let c = dmk(&mut dnodes, DOp::SignSelect(x, d))?;
                accumulate(&mut cot, &mut dnodes, x, c)?;
            }
            FOp::Exp(x) => {
                let fv = f_dnode(&mut dnodes, nodes, id)?;
                let c = dmk(&mut dnodes, DOp::Mul(d, fv))?;
                accumulate(&mut cot, &mut dnodes, x, c)?;
            }
            FOp::Fma(x, y, z) => {
                let cx = mul_contrib(&mut dnodes, nodes, d, y)?;
                let cy = mul_contrib(&mut dnodes, nodes, d, x)?;
                accumulate(&mut cot, &mut dnodes, x, cx)?;
                accumulate(&mut cot, &mut dnodes, y, cy)?;
                accumulate(&mut cot, &mut dnodes, z, d)?;
            }
            FOp::SignSelect(x, h) => {
                let c = dmk(&mut dnodes, DOp::SignSelect(x, d))?;
                accumulate(&mut cot, &mut dnodes, h, c)?;
            }
        }
    }
    let ga = cot.get(0).copied().flatten();
    let gb = cot.get(1).copied().flatten();
    Ok((dnodes, ga, gb))
}

fn input_dep(nodes: &[FOp]) -> Vec<bool> {
    let mut dep = vec![false; nodes.len()];
    for id in 0..nodes.len() {
        dep[id] = match &nodes[id] {
            FOp::In(_) => true,
            FOp::Num(_) => false,
            FOp::Neg(a) | FOp::Tanh(a) | FOp::Abs(a) | FOp::Exp(a) => dep[*a],
            FOp::Add(a, b) | FOp::Sub(a, b) | FOp::Mul(a, b) | FOp::Div(a, b) | FOp::SignSelect(a, b) => dep[*a] || dep[*b],
            FOp::Fma(a, b, c) => dep[*a] || dep[*b] || dep[*c],
        };
    }
    dep
}

fn independent(grad: Option<usize>, dnodes: &[DOp], dep: &[bool]) -> bool {
    let Some(root) = grad else { return true; };
    let mut need = vec![false; dnodes.len()];
    need[root] = true;
    let mut ok = true;
    for id in (0..dnodes.len()).rev() {
        if !need[id] {
            continue;
        }
        match &dnodes[id] {
            DOp::GLeft | DOp::GRight | DOp::Const(_) => {}
            DOp::F(fid) => {
                if dep[*fid] {
                    ok = false;
                }
            }
            DOp::Neg(a) => need[*a] = true,
            DOp::Add(a, b) | DOp::Sub(a, b) | DOp::Mul(a, b) | DOp::Div(a, b) => {
                need[*a] = true;
                need[*b] = true;
            }
            DOp::SignSelect(fid, d) => {
                if dep[*fid] {
                    ok = false;
                }
                need[*d] = true;
            }
        }
    }
    ok
}

fn cotangent_deps(dnodes: &[DOp], root: usize) -> Vec<bool> {
    let mut need = vec![false; dnodes.len()];
    need[root] = true;
    for id in (0..dnodes.len()).rev() {
        if !need[id] {
            continue;
        }
        match &dnodes[id] {
            DOp::GLeft | DOp::GRight | DOp::Const(_) | DOp::F(_) => {}
            DOp::Neg(a) => need[*a] = true,
            DOp::Add(a, b) | DOp::Sub(a, b) | DOp::Mul(a, b) | DOp::Div(a, b) => {
                need[*a] = true;
                need[*b] = true;
            }
            DOp::SignSelect(_, d) => need[*d] = true,
        }
    }
    need
}

fn forward_deps(nodes: &[FOp], roots: &[usize]) -> Vec<bool> {
    let mut need = vec![false; nodes.len()];
    for &r in roots {
        need[r] = true;
    }
    for id in (0..nodes.len()).rev() {
        if !need[id] {
            continue;
        }
        match &nodes[id] {
            FOp::In(_) | FOp::Num(_) => {}
            FOp::Neg(a) | FOp::Tanh(a) | FOp::Abs(a) | FOp::Exp(a) => need[*a] = true,
            FOp::Add(a, b) | FOp::Sub(a, b) | FOp::Mul(a, b) | FOp::Div(a, b) | FOp::SignSelect(a, b) => {
                need[*a] = true;
                need[*b] = true;
            }
            FOp::Fma(a, b, c) => {
                need[*a] = true;
                need[*b] = true;
                need[*c] = true;
            }
        }
    }
    need
}

fn lit(bits: u32) -> String {
    format!("{:.9e}f", f32::from_bits(bits))
}

fn emit_f(op: &FOp) -> String {
    match op {
        FOp::In(i) => format!("v{i}"),
        FOp::Num(b) => lit(*b),
        FOp::Neg(a) => format!("(-t{a})"),
        FOp::Add(a, b) => format!("__fadd_rn(t{a},t{b})"),
        FOp::Sub(a, b) => format!("__fsub_rn(t{a},t{b})"),
        FOp::Mul(a, b) => format!("__fmul_rn(t{a},t{b})"),
        FOp::Div(a, b) => format!("(t{a}/t{b})"),
        FOp::Tanh(a) => format!("tanhf(t{a})"),
        FOp::Abs(a) => format!("fabsf(t{a})"),
        FOp::Exp(a) => format!("expf(t{a})"),
        FOp::Fma(a, b, c) => format!("fmaf(t{a},t{b},t{c})"),
        FOp::SignSelect(a, h) => format!("al_sign_select(t{a},t{h})"),
    }
}

fn emit_d(op: &DOp, nodes: &[FOp]) -> String {
    match op {
        DOp::GLeft => "gleft".into(),
        DOp::GRight => "gright".into(),
        DOp::Const(b) => lit(*b),
        DOp::F(fid) => format!("t{fid}"),
        DOp::Neg(a) => format!("(-g{a})"),
        DOp::Add(a, b) => format!("__fadd_rn(g{a},g{b})"),
        DOp::Sub(a, b) => format!("__fsub_rn(g{a},g{b})"),
        DOp::Mul(a, b) => format!("__fmul_rn(g{a},g{b})"),
        DOp::Div(a, b) => format!("(g{a}/g{b})"),
        DOp::SignSelect(fid, d) => {
            let x = match &nodes[*fid] {
                FOp::Num(b) => lit(*b),
                _ => format!("t{fid}"),
            };
            format!("al_sign_select({x},g{d})")
        }
    }
}

fn emit_forward_fn(out: &mut String, name: &str, root: usize, nodes: &[FOp]) {
    let need = forward_deps(nodes, &[root]);
    writeln!(out, "__device__ __forceinline__ float {name}(float v0,float v1) {{").unwrap();
    for id in 0..nodes.len() {
        if need[id] {
            writeln!(out, "  float t{id} = {};", emit_f(&nodes[id])).unwrap();
        }
    }
    writeln!(out, "  return t{root};\n}}\n").unwrap();
}

fn emit_vjp_fn(out: &mut String, name: &str, root: Option<usize>, new_abi: bool, nodes: &[FOp], dnodes: &[DOp]) {
    let params = if new_abi { "float v0,float v1,float gleft,float gright" } else { "float gleft,float gright" };
    writeln!(out, "__device__ __forceinline__ float {name}({params}) {{").unwrap();
    let Some(root) = root else {
        writeln!(out, "  return 0.f;\n}}\n").unwrap();
        return;
    };
    let dneed = cotangent_deps(dnodes, root);
    let mut froots = Vec::new();
    for id in 0..dnodes.len() {
        if !dneed[id] {
            continue;
        }
        match &dnodes[id] {
            DOp::F(fid) => froots.push(*fid),
            DOp::SignSelect(fid, _) => {
                if !matches!(nodes[*fid], FOp::Num(_)) {
                    froots.push(*fid);
                }
            }
            _ => {}
        }
    }
    let fneed = forward_deps(nodes, &froots);
    for id in 0..nodes.len() {
        if fneed[id] {
            writeln!(out, "  float t{id} = {};", emit_f(&nodes[id])).unwrap();
        }
    }
    for id in 0..dnodes.len() {
        if dneed[id] {
            writeln!(out, "  float g{id} = {};", emit_d(&dnodes[id], nodes)).unwrap();
        }
    }
    writeln!(out, "  return g{root};\n}}\n").unwrap();
}

const PAIR_AUTO_INPUT_SCHEDULE: &str = r#"
// Automatic VJP whose gradient depends on the current input values.
extern "C" __global__ __launch_bounds__(256) void alphalang_pair_fwd(
    const float*a,int strideA,const float*b,float*left,float*right,int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n)return;
  float av=a[(i/64)*strideA+i%64], bv=b[i];
  left[i]=al_pair_left(av,bv);
  right[i]=al_pair_right(av,bv);
}
extern "C" __global__ __launch_bounds__(256) void alphalang_pair_auto_bwd(
    const float*a,int strideA,const float*b,const float*gl,const float*gr,float*ga,float*gb,int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n)return;
  float av=a[(i/64)*strideA+i%64], bv=b[i];
  float gleft=gl?gl[i]:0.f, gright=gr?gr[i]:0.f;
  ga[i]=al_pair_vjp_a(av,bv,gleft,gright);
  gb[i]=al_pair_vjp_b(av,bv,gleft,gright);
}
"#;

/// Lower pure scalar two-input/two-output relations to a pair CUDA target with
/// an automatically derived reverse-mode VJP. Linear gradients reuse the
/// audited pair ABI; input-dependent gradients use a distinct opt-in ABI.
pub fn compile_pair_auto(src: &str) -> Result<String, Error> {
    if src.len() > 1024 * 1024 {
        return Err(Error::new("CUDA relation program size limit"));
    }
    let mut p = Parser { t: lex(src)?, i: 0 };
    let ast = p.body(false, 0)?;
    let mut defs: Vec<FnDef> = Vec::new();
    let mut names = HashSet::new();
    for st in ast {
        let (name, params, body) = match st {
            Stmt::Fn(n, p, b) => (n, p, b),
            _ => return Err(Error::new("compile-pair-auto accepts pure scalar relation definitions only")),
        };
        if !names.insert(name.clone()) || INTRINSICS.iter().any(|(n, _)| *n == name) || name == "sign_select" {
            return Err(Error::new(format!("reserved or duplicate CUDA relation {name}")));
        }
        if name == "pair_vjp_a" || name == "pair_vjp_b" {
            return Err(Error::new(format!("automatic VJP source must not define explicit {name}")));
        }
        defs.push(FnDef { name, params, body });
    }
    let find = |name: &str| -> Result<usize, Error> {
        match defs.iter().position(|d| d.name == name) {
            Some(i) if defs[i].params.len() == 2 => Ok(i),
            _ => Err(Error::new(format!("missing or wrong ABI scalar relation {name}/2"))),
        }
    };
    let idx_left = find("pair_left")?;
    let idx_right = find("pair_right")?;
    let mut b = Builder { defs, nodes: Vec::new(), consts: HashMap::new(), calls: HashMap::new() };
    let in_a = b.mk(FOp::In(0))?;
    let in_b = b.mk(FOp::In(1))?;
    let left = b.call(idx_left, vec![in_a, in_b], 0)?;
    let right = b.call(idx_right, vec![in_a, in_b], 0)?;
    let (dnodes, ga, gb) = reverse(&b.nodes, left, right)?;
    let dep = input_dep(&b.nodes);
    let old_abi = independent(ga, &dnodes, &dep) && independent(gb, &dnodes, &dep);
    let mut out = String::from("// AlphaLang generated pair CUDA source; do not edit.\n\n__device__ __forceinline__ float al_sign_select(float a,float h){return a>0.f?h:a<0.f?-h:0.f;}\n");
    emit_forward_fn(&mut out, "al_pair_left", left, &b.nodes);
    emit_forward_fn(&mut out, "al_pair_right", right, &b.nodes);
    emit_vjp_fn(&mut out, "al_pair_vjp_a", ga, !old_abi, &b.nodes, &dnodes);
    emit_vjp_fn(&mut out, "al_pair_vjp_b", gb, !old_abi, &b.nodes, &dnodes);
    if old_abi {
        out.push_str(super::cuda::PAIR_SCHEDULE);
    } else {
        out.push_str(PAIR_AUTO_INPUT_SCHEDULE);
    }
    Ok(out)
}
