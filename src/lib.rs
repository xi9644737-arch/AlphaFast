use std::collections::HashMap;
use std::fmt;

const MAX_STEPS: usize = 1_000_000;
const MAX_VECTOR: usize = 65_536;
const MAX_DEPTH: usize = 128;

#[derive(Clone, Debug, PartialEq)]
pub enum Value { Scalar(f64), Vector(Vec<f64>) }
impl Value {
    pub fn scalar(&self) -> Result<f64, Error> {
        match self { Self::Scalar(v) => Ok(*v), _ => Err(Error::new("expected scalar")) }
    }
    fn finite(self) -> Result<Self, Error> {
        let ok = match &self { Self::Scalar(v) => v.is_finite(),
            Self::Vector(v) => v.iter().all(|x| x.is_finite()) };
        if ok { Ok(self) } else { Err(Error::new("non-finite numeric value")) }
    }
    fn same_shape(&self, b: &Self) -> bool {
        match (self,b) { (Self::Scalar(_),Self::Scalar(_))=>true,
            (Self::Vector(a),Self::Vector(b))=>a.len()==b.len(), _=>false }
    }
    fn shape_len(&self) -> Option<usize> {
        match self { Self::Scalar(_)=>None, Self::Vector(v)=>Some(v.len()) }
    }
    fn elem(&self,i:usize)->f64 {
        match self { Self::Scalar(v)=>*v, Self::Vector(v)=>v[i] }
    }
}
impl fmt::Display for Value {
    fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result {
        match self { Self::Scalar(v)=>write!(f,"{}",v), Self::Vector(v)=>{
            write!(f,"[")?; for (i,x) in v.iter().enumerate(){if i>0 {write!(f,", ")?;} write!(f,"{}",x)?;} write!(f,"]")
        }}
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);
impl Error { fn new(s: impl Into<String>)->Self {Self(s.into())} }
impl fmt::Display for Error {fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result {write!(f,"{}",self.0)}}
impl std::error::Error for Error {}

fn mapped(args:&[Value], f: impl Fn(&[f64])->Result<f64,Error>)->Result<Value,Error>{
    let mut dim=None;
    for a in args { if let Some(n)=a.shape_len() {if n>MAX_VECTOR{return Err(Error::new("vector size limit"));}
        if let Some(d)=dim {if d!=n{return Err(Error::new("vector shape mismatch"));}}
        dim=Some(n);
    }}
    let mut buf=vec![0.0;args.len()];
    let n=dim.unwrap_or(1);
    let mut out=Vec::with_capacity(n);
    for i in 0..n { for (j,a) in args.iter().enumerate(){buf[j]=a.elem(i);}
        out.push(f(&buf)?);
    }
    if dim.is_some(){Value::Vector(out).finite()}else{Value::Scalar(out[0]).finite()}
}
fn alpha_scalar(a:f64,k:f64,s:f64)->Result<f64,Error>{
    if !a.is_finite() || !k.is_finite() || !s.is_finite(){return Err(Error::new("non-finite alpha operand"));}
    if !(-1.0..=1.0).contains(&a){return Err(Error::new("alpha coefficient must be in [-1, 1]"));}
    let out=a*k+(1.0-a.abs())*s;
    if out.is_finite(){Ok(out)}else{Err(Error::new("non-finite alpha result"))}
}
/// Signed alpha operator on scalar or equal-length vectors; scalars broadcast explicitly.
pub fn alpha(a:&Value,k:&Value,s:&Value)->Result<Value,Error>{
    a.clone().finite()?;k.clone().finite()?;s.clone().finite()?; if (0..a.shape_len().unwrap_or(1)).any(|i| !(-1.0..=1.0).contains(&a.elem(i))){return Err(Error::new("alpha coefficient must be in [-1, 1]"));}
    mapped(&[a.clone(),k.clone(),s.clone()],|v|alpha_scalar(v[0],v[1],v[2]))
}
/// Model-facing form: a = tanh(q). The signed relation is unchanged.
pub fn gate(q:&Value,k:&Value,s:&Value)->Result<Value,Error>{
    q.clone().finite()?;
    let a=mapped(&[q.clone()],|v|Ok(v[0].tanh()))?;
    alpha(&a,k,s)
}
/// True causal recurrence over scalar q/k sequence; emits post-update state each step.
pub fn scan(q:&Value,k:&Value,s:&Value)->Result<Value,Error>{
    match (q,k,s) {
        (Value::Vector(q),Value::Vector(k),Value::Scalar(s))=>{
            if q.len()!=k.len(){return Err(Error::new("scan sequence length mismatch"));}
            if q.len()>MAX_VECTOR{return Err(Error::new("scan exceeds vector limit"));}
            if !s.is_finite(){return Err(Error::new("non-finite scan initial state"));}
            let mut st=*s;let mut out=Vec::with_capacity(q.len());
            for (&q,&k) in q.iter().zip(k) {
                if !q.is_finite(){return Err(Error::new("non-finite scan query"));}
                st=alpha_scalar(q.tanh(),k,st)?;out.push(st);
            }
            Ok(Value::Vector(out))
        }, _=>Err(Error::new("scan(q_vector, k_vector, scalar_initial) expected"))
    }
}

#[derive(Clone,Debug,PartialEq)]
enum Tok { Num(f64), Id(String), Lb, Rb, Lp, Rp, Lc, Rc, Comma, Semi, Eq, EqEq, Plus, Minus, Mul, Div, Eof }
fn lex(src:&str)->Result<Vec<Tok>,Error>{
    let b=src.as_bytes();let mut i=0;let mut ts=vec![];
    while i<b.len(){
        let c=b[i];
        if c.is_ascii_whitespace(){i+=1;continue;}
        if c==b'#' {while i<b.len()&&b[i]!=b'\n'{i+=1;}continue;}
        if c.is_ascii_alphabetic()||c==b'_'{
            let st=i;i+=1;while i<b.len()&&(b[i].is_ascii_alphanumeric()||b[i]==b'_'){i+=1;}
            ts.push(Tok::Id(src[st..i].into()));continue;
        }
        if c.is_ascii_digit()||c==b'.' {
            let st=i; let mut dot=false;
            while i<b.len()&&(b[i].is_ascii_digit()||(!dot&&b[i]==b'.')) {if b[i]==b'.'{dot=true;}i+=1;}
            if i<b.len()&&(b[i]==b'e'||b[i]==b'E'){i+=1;if i<b.len()&&(b[i]==b'+'||b[i]==b'-'){i+=1;}while i<b.len()&&b[i].is_ascii_digit(){i+=1;}}
            let v=src[st..i].parse::<f64>().map_err(|_|Error::new(format!("invalid numeric literal at byte {st}")))?;
            if !v.is_finite(){return Err(Error::new(format!("non-finite literal at byte {st}")));}
            ts.push(Tok::Num(v));continue;
        }
        let t=match c{
            b'['=>Tok::Lb,b']'=>Tok::Rb,b'('=>Tok::Lp,b')'=>Tok::Rp,b'{'=>Tok::Lc,b'}'=>Tok::Rc,
            b','=>Tok::Comma,b';'=>Tok::Semi,b'+'=>Tok::Plus,b'-'=>Tok::Minus,b'*'=>Tok::Mul,b'/'=>Tok::Div,
            b'=' if i+1<b.len()&&b[i+1]==b'='=>{i+=1;Tok::EqEq},b'='=>Tok::Eq,
            _=>return Err(Error::new(format!("unexpected character at byte {i}")))
        };ts.push(t);i+=1;
    }
    ts.push(Tok::Eof);Ok(ts)
}
#[derive(Clone,Debug)]
enum Expr { Num(f64), Var(String), Vector(Vec<Expr>), Neg(Box<Expr>), Bin(Tok,Box<Expr>,Box<Expr>), Call(String,Vec<Expr>) }
#[derive(Clone,Debug)]
enum Stmt { Bind(String,Expr,bool), Set(String,Expr), Print(Expr), Assert(Expr,Expr), Close(Expr,Expr,Expr), Repeat(Expr,Vec<Stmt>), Fn(String,Vec<String>,Expr) }
struct Parser {t:Vec<Tok>,i:usize}
impl Parser{
    fn cur(&self)->&Tok{&self.t[self.i]}
    fn next(&mut self)->Tok{let a=self.cur().clone();if a!=Tok::Eof{self.i+=1;}a}
    fn eat(&mut self,t:Tok)->bool{if *self.cur()==t{self.next();true}else{false}}
    fn expect(&mut self,t:Tok)->Result<(),Error>{if self.eat(t.clone()){Ok(())}else{Err(Error::new(format!("expected {t:?}, got {:?} at token {}",self.cur(),self.i)))}}
    fn id(&mut self)->Result<String,Error>{match self.next(){Tok::Id(s)=>Ok(s),t=>Err(Error::new(format!("expected identifier, found {t:?}")))}}
    fn list(&mut self,end:Tok,d:usize)->Result<Vec<Expr>,Error>{
        let mut a=vec![];if self.eat(end.clone()){return Ok(a);}
        loop{a.push(self.expr(0,d+1)?);if a.len()>MAX_VECTOR{return Err(Error::new("expression list too large"));}
            if self.eat(end.clone()){break;}self.expect(Tok::Comma)?;
        }Ok(a)
    }
    fn expr(&mut self,prec:u8,d:usize)->Result<Expr,Error>{
        if d>MAX_DEPTH{return Err(Error::new("expression nesting limit"));}
        let mut lhs=match self.next(){
            Tok::Num(v)=>Expr::Num(v),Tok::Id(n)=>if self.eat(Tok::Lp){Expr::Call(n,self.list(Tok::Rp,d)?)}else{Expr::Var(n)},
            Tok::Lb=>Expr::Vector(self.list(Tok::Rb,d)?),Tok::Lp=>{let x=self.expr(0,d+1)?;self.expect(Tok::Rp)?;x},
            Tok::Minus=>Expr::Neg(Box::new(self.expr(3,d+1)?)),
            t=>return Err(Error::new(format!("expected expression, got {t:?}")))
        };
        let mut chain=0;
        loop {
            let p=match self.cur(){Tok::Plus|Tok::Minus=>1,Tok::Mul|Tok::Div=>2,_=>break};
            if p<prec{break;}
            chain+=1;if chain>MAX_DEPTH{return Err(Error::new("operator chain limit"));}
            let op=self.next();let rhs=self.expr(p+1,d+1)?;
            lhs=Expr::Bin(op,Box::new(lhs),Box::new(rhs));
        }Ok(lhs)
    }
    fn body(&mut self,block:bool,d:usize)->Result<Vec<Stmt>,Error>{
        if d>MAX_DEPTH{return Err(Error::new("statement nesting limit"));}
        let mut out=vec![];
        loop{
            if block&&self.eat(Tok::Rc){break;}
            if *self.cur()==Tok::Eof{if block{return Err(Error::new("unclosed repeat block"));}break;}
            let kw=self.id()?;
            let s=match kw.as_str(){
                "let"|"state"=>{let n=self.id()?;self.expect(Tok::Eq)?;let x=self.expr(0,d+1)?;self.expect(Tok::Semi)?;Stmt::Bind(n,x,kw=="state")},
                "set"=>{let n=self.id()?;self.expect(Tok::Eq)?;let x=self.expr(0,d+1)?;self.expect(Tok::Semi)?;Stmt::Set(n,x)},
                "print"=>{let x=self.expr(0,d+1)?;self.expect(Tok::Semi)?;Stmt::Print(x)},
                "assert"=>{let x=self.expr(0,d+1)?;self.expect(Tok::EqEq)?;let y=self.expr(0,d+1)?;self.expect(Tok::Semi)?;Stmt::Assert(x,y)},
                "assert_close"=>{self.expect(Tok::Lp)?;let x=self.expr(0,d+1)?;self.expect(Tok::Comma)?;let y=self.expr(0,d+1)?;self.expect(Tok::Comma)?;let t=self.expr(0,d+1)?;self.expect(Tok::Rp)?;self.expect(Tok::Semi)?;Stmt::Close(x,y,t)},
                "repeat"=>{let n=self.expr(0,d+1)?;self.expect(Tok::Lc)?;Stmt::Repeat(n,self.body(true,d+1)?)},
                "fn"=>{if block{return Err(Error::new("functions must be top-level"));}let n=self.id()?;self.expect(Tok::Lp)?;let mut ps=vec![];if !self.eat(Tok::Rp){loop{let par=self.id()?;if ps.contains(&par){return Err(Error::new("duplicate parameter"));}ps.push(par);if self.eat(Tok::Rp){break;}self.expect(Tok::Comma)?;}}self.expect(Tok::Eq)?;let x=self.expr(0,d+1)?;self.expect(Tok::Semi)?;Stmt::Fn(n,ps,x)},
                _=>return Err(Error::new(format!("unknown statement {kw}")))
            };out.push(s);
        }Ok(out)
    }
}
#[derive(Clone)]
struct Binding {value:Value, mutable:bool}
#[derive(Clone)]
struct Function {params:Vec<String>,body:Expr}
struct Vm {vars:HashMap<String,Binding>,fns:HashMap<String,Function>,steps:usize,output:Vec<String>,emit:bool}
fn is_builtin(n:&str)->bool{matches!(n,"alpha"|"gate"|"tanh"|"abs"|"scan"|"len"|"at"|"coupled")}
impl Vm{
    fn tick(&mut self)->Result<(),Error>{self.steps+=1;if self.steps>MAX_STEPS{Err(Error::new("evaluation step budget exceeded"))}else{Ok(())}}
    fn eval(&mut self,e:&Expr,local:Option<&HashMap<String,Value>>,d:usize)->Result<Value,Error>{
        self.tick()?;if d>MAX_DEPTH{return Err(Error::new("call/evaluation depth limit"));}
        let v=match e{
            Expr::Num(v)=>Value::Scalar(*v),
            Expr::Var(n)=>if let Some(l)=local{l.get(n).cloned().ok_or_else(||Error::new(format!("unknown function argument {n}; functions have no global capture")))?}
              else{self.vars.get(n).map(|v|v.value.clone()).ok_or_else(||Error::new(format!("unknown binding {n}")))?},
            Expr::Vector(xs)=>{let mut out=Vec::with_capacity(xs.len());for x in xs{out.push(self.eval(x,local,d+1)?.scalar()?);}Value::Vector(out)},
            Expr::Neg(x)=>{let a=self.eval(x,local,d+1)?;mapped(&[a],|v|Ok(-v[0]))?},
            Expr::Bin(op,x,y)=>{let a=self.eval(x,local,d+1)?;let b=self.eval(y,local,d+1)?;
                mapped(&[a,b],|v|Ok(match op{Tok::Plus=>v[0]+v[1],Tok::Minus=>v[0]-v[1],Tok::Mul=>v[0]*v[1],Tok::Div=>{if v[1]==0.0{return Err(Error::new("division by zero"));}v[0]/v[1]},_=>unreachable!()}))?},
            Expr::Call(n,args)=>{
                let mut a=vec![];for x in args{a.push(self.eval(x,local,d+1)?);}
                if is_builtin(n){
                    let need=match n.as_str(){"alpha"|"gate"|"scan"|"coupled"=>3,"at"=>2,_=>1};if a.len()!=need{return Err(Error::new(format!("{n} expects {need} arguments")));}
                    match n.as_str(){
                        "alpha"=>alpha(&a[0],&a[1],&a[2])?,
                        "gate"=>gate(&a[0],&a[1],&a[2])?,"scan"=>scan(&a[0],&a[1],&a[2])?,"coupled"=>{let (out,work)=native_relation::eval(&a,MAX_STEPS.saturating_sub(self.steps))?;self.steps=self.steps.saturating_add(work);if self.steps>MAX_STEPS{return Err(Error::new("evaluation step budget exceeded"));}out},
                        "tanh"=>mapped(&a,|v|Ok(v[0].tanh()))?,"abs"=>mapped(&a,|v|Ok(v[0].abs()))?,
                        "len"=>Value::Scalar(a[0].shape_len().ok_or_else(||Error::new("len requires vector"))? as f64),
                        "at"=>{let v=match &a[0]{Value::Vector(v)=>v,_=>return Err(Error::new("at requires vector"))};let i=a[1].scalar()?;
                            if i<0.0||i.fract()!=0.0||i>=v.len() as f64{return Err(Error::new("vector index out of bounds"));}Value::Scalar(v[i as usize])},
                        _=>unreachable!()
                    }
                }else{
                    let f=self.fns.get(n).cloned().ok_or_else(||Error::new(format!("unknown relation {n}")))?;
                    if f.params.len()!=a.len(){return Err(Error::new(format!("{n} expects {} arguments",f.params.len())));}
                    let scope=f.params.into_iter().zip(a).collect();
                    self.eval(&f.body,Some(&scope),d+1)?
                }
            }
        };v.finite()
    }
    fn names(&self,n:&str)->bool{self.vars.contains_key(n)||self.fns.contains_key(n)||is_builtin(n)||matches!(n,"let"|"state"|"set"|"print"|"assert"|"assert_close"|"repeat"|"fn")}
    fn exec(&mut self,ss:&[Stmt],d:usize)->Result<(),Error>{
        if d>MAX_DEPTH{return Err(Error::new("statement execution nesting limit"));}
        for s in ss{self.tick()?;
            match s{
                Stmt::Bind(n,e,mutable)=>{if self.names(n){return Err(Error::new(format!("duplicate or reserved binding {n}")));}let v=self.eval(e,None,0)?;self.vars.insert(n.clone(),Binding{value:v,mutable:*mutable});},
                Stmt::Set(n,e)=>{let v=self.eval(e,None,0)?;let b=self.vars.get_mut(n).ok_or_else(||Error::new(format!("unknown state {n}")))?;
                    if !b.mutable{return Err(Error::new(format!("immutable binding {n}")));}if !b.value.same_shape(&v){return Err(Error::new("state shape cannot change"));}b.value=v;},
                Stmt::Print(e)=>{let v=self.eval(e,None,0)?;if self.emit{let line=v.to_string();if self.output.len()>=4096 || self.output.iter().map(|s|s.len()).sum::<usize>().saturating_add(line.len())>1_000_000{return Err(Error::new("print output limit"));}self.output.push(line);}},
                Stmt::Assert(a,b)=>{let a=self.eval(a,None,0)?;let b=self.eval(b,None,0)?;if a!=b{return Err(Error::new(format!("assertion failed: {a} != {b}")));}},
                Stmt::Close(a,b,t)=>{let a=self.eval(a,None,0)?;let b=self.eval(b,None,0)?;let t=self.eval(t,None,0)?.scalar()?;
                    if t<0.0{return Err(Error::new("negative assertion tolerance"));}if !a.same_shape(&b){return Err(Error::new("assert_close shape mismatch"));}
                    if (0..a.shape_len().unwrap_or(1)).any(|i|(a.elem(i)-b.elem(i)).abs()>t){return Err(Error::new(format!("assert_close failed: {a} vs {b}, tolerance {t}")));}},
                Stmt::Repeat(e,body)=>{let n=self.eval(e,None,0)?.scalar()?;if n<0.0||n.fract()!=0.0||n>MAX_STEPS as f64{return Err(Error::new("repeat count must be a bounded nonnegative integer"));}
                    for _ in 0..n as usize{self.tick()?;self.exec(body,d+1)?;}},
                Stmt::Fn(n,ps,e)=>{if self.names(n){return Err(Error::new(format!("duplicate or reserved relation {n}")));}self.fns.insert(n.clone(),Function{params:ps.clone(),body:e.clone()});},
            }
        }Ok(())
    }
}
/// Parse and execute deterministic code. With emit=false, print is validated but suppressed.
pub fn execute(src:&str,emit:bool)->Result<Vec<String>,Error>{
    if src.len()>4*1024*1024{return Err(Error::new("source size limit"));}
    let mut p=Parser{t:lex(src)?,i:0};let body=p.body(false,0)?;
    let mut v=Vm{vars:HashMap::new(),fns:HashMap::new(),steps:0,output:vec![],emit};
    v.exec(&body,0)?;Ok(v.output)
}


mod native_relation; pub use native_relation::coupled_relations;
mod cuda; mod vjp; pub use cuda::{compile_c16,compile_c16_recompute_b,compile_pair,compile_butterfly,compile_butterfly_warp}; pub use vjp::compile_pair_auto;
