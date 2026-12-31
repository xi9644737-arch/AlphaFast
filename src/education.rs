//! Actual mixed-task environment. This is the environment outside the one
//! native relation field, not a model, action menu, or answer supplied to it.
//! Arbitrary Rust execution is deliberately forbidden without a real OS sandbox.
//! The audited arithmetic-function boundary below accepts a small grammar,
//! reconstructs trusted source from its AST, then really compiles and executes
//! that generated safe Rust with observable exit status and numerical output.
use std::{fs,path::{Path,PathBuf},process::{Command,Stdio,Output},thread,time::{Duration,Instant,SystemTime,UNIX_EPOCH},sync::atomic::{AtomicU64,Ordering}};

type R<T>=Result<T,String>;
#[derive(Clone,Debug,PartialEq)]enum Tok{Fn,Solve,X,Y,I64,Num(i64),Plus,Minus,Star,Slash,Percent,LParen,RParen,LBrace,RBrace,Colon,Comma,Arrow,End}
fn lex(s:&str)->R<Vec<Tok>> {
    if s.len()>2048 || !s.is_ascii(){return Err("restricted arithmetic Rust function only; unsupported arbitrary source is not executed".into());}
    let b=s.as_bytes();let mut i=0;let mut out=vec![];
    while i<b.len(){match b[i]{ b' '|b'\n'|b'\r'|b'\t'=>i+=1,b'0'..=b'9'=>{let start=i;while i<b.len()&&b[i].is_ascii_digit(){i+=1}let n=s[start..i].parse::<i64>().map_err(|_|"integer literal out of range")?;out.push(Tok::Num(n));},b'a'..=b'z'|b'A'..=b'Z'|b'_'=>{let start=i;while i<b.len()&&(b[i].is_ascii_alphanumeric()||b[i]==b'_'){i+=1}out.push(match &s[start..i]{"fn"=>Tok::Fn,"solve"=>Tok::Solve,"x"=>Tok::X,"y"=>Tok::Y,"i64"=>Tok::I64,_=>return Err("unsupported identifier; arbitrary Rust is not executed".into())});},c=>{i+=1;out.push(match c {b'+'=>Tok::Plus,b'-' if i<b.len()&&b[i]==b'>'=>{i+=1;Tok::Arrow},b'-'=>Tok::Minus,b'*'=>Tok::Star,b'/'=>Tok::Slash,b'%'=>Tok::Percent,b'('=>Tok::LParen,b')'=>Tok::RParen,b'{'=>Tok::LBrace,b'}'=>Tok::RBrace,b':'=>Tok::Colon,b','=>Tok::Comma,_=>return Err("unsupported syntax; arbitrary Rust is not executed".into())});}}}
    out.push(Tok::End);Ok(out)
}
#[derive(Clone,Debug)]enum Expr{Num(i64),X,Y,Neg(Box<Expr>),Bin(char,Box<Expr>,Box<Expr>)}
impl Expr{fn canonical(&self)->String {match self{Expr::Num(n)=>format!("{n}i64"),Expr::X=>"x".into(),Expr::Y=>"y".into(),Expr::Neg(x)=>format!("(-{})",x.canonical()),Expr::Bin(op,a,b)=>format!("({} {op} {})",a.canonical(),b.canonical())}}}
struct Parser{tokens:Vec<Tok>,i:usize,nodes:usize}
impl Parser {
    fn peek(&self)->Tok{self.tokens.get(self.i).cloned().unwrap_or(Tok::End)}
    fn take(&mut self,t:Tok)->R<()>{if self.peek()!=t{return Err("restricted function signature or expression syntax rejected".into());}self.i+=1;Ok(())}
    fn expression(&mut self,min:u8,depth:usize)->R<Expr>{
        self.nodes+=1;if depth>48||self.nodes>256{return Err("restricted expression complexity exceeded".into());}
        let token=self.peek();self.i+=1;let mut left=match token{Tok::Num(n)=>Expr::Num(n),Tok::X=>Expr::X,Tok::Y=>Expr::Y,Tok::Minus=>Expr::Neg(Box::new(self.expression(3,depth+1)?)),Tok::LParen=>{let e=self.expression(0,depth+1)?;self.take(Tok::RParen)?;e},_=>return Err("unsupported expression".into())};
        loop{let (p,c)=match self.peek(){Tok::Plus=>(1,'+'),Tok::Minus=>(1,'-'),Tok::Star=>(2,'*'),Tok::Slash=>(2,'/'),Tok::Percent=>(2,'%'),_=>break};if p<min{break;}self.i+=1;let right=self.expression(p+1,depth+1)?;left=Expr::Bin(c,Box::new(left),Box::new(right));}
        Ok(left)
    }
    fn function(mut self)->R<Expr>{for t in [Tok::Fn,Tok::Solve,Tok::LParen,Tok::X,Tok::Colon,Tok::I64,Tok::Comma,Tok::Y,Tok::Colon,Tok::I64,Tok::RParen,Tok::Arrow,Tok::I64,Tok::LBrace]{self.take(t)?;}let e=self.expression(0,0)?;self.take(Tok::RBrace)?;self.take(Tok::End)?;Ok(e)}
}
/// Returns only an arithmetic AST's canonical trusted Rust. It never forwards
/// submitted text to rustc, including comments, attributes, macros or imports.
pub fn safe_rust_arithmetic(source:&str)->R<String>{let expression=Parser{tokens:lex(source)?,i:0,nodes:0}.function()?;Ok(format!("fn solve(x:i64,y:i64)->i64{{{}}}",expression.canonical()))}
#[derive(Clone,Debug)]pub struct RustCase{pub x:i64,pub y:i64,pub expected:i64}
#[derive(Clone,Debug)]pub struct CaseResult{pub x:i64,pub y:i64,pub actual:Option<i64>,pub matched:bool,pub observation:String}
#[derive(Clone,Debug)]pub struct TaskOutcome{pub attempted:bool,pub compiled:bool,pub actual_results:Vec<CaseResult>,pub loss:Option<f64>,pub feedback:String}
static COUNTER:AtomicU64=AtomicU64::new(0);
fn command_with_deadline(mut cmd:Command,limit:Duration)->R<Output>{
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());let mut child=cmd.spawn().map_err(|e|format!("actual tool unavailable: {e}"))?;let start=Instant::now();
    loop{match child.try_wait(){Ok(Some(_))=>return child.wait_with_output().map_err(|e|e.to_string()),Ok(None)=>{},Err(e)=>{let _=child.kill();let _=child.wait();return Err(e.to_string());}}if start.elapsed()>limit{let _=child.kill();let _=child.wait();return Err("actual tool deadline exceeded".into());}thread::sleep(Duration::from_millis(10));}
}
fn trusted_rustc()->R<PathBuf>{
    // Do not resolve a compiler from source- or task-controlled PATH. Choose
    // installed rustup proxy with an absolute path, set via local environment.
    if let Some(path)=std::env::var_os("UNDEFINED_RUSTC"){let p=PathBuf::from(path);if p.is_absolute()&&p.is_file(){return Ok(p)}return Err("UNDEFINED_RUSTC must be an absolute installed compiler path".into());}
    let home=std::env::var_os("USERPROFILE").or_else(||std::env::var_os("HOME")).ok_or("compiler home not configured")?;
    let p=PathBuf::from(home).join(".cargo").join("bin").join(if cfg!(windows){"rustc.exe"}else{"rustc"});if p.is_file(){Ok(p)}else{Err("installed trusted Rust compiler not found".into())}
}
/// Safe subset task: mathematical relation written in Rust, bilingual natural
/// target in caller's task. Input values and expected results stay in the
/// environment until the actual model response has been recorded. Not a
/// general sandbox: unsupported code is refused and no arbitrary execution.
pub fn run_arithmetic_task(source:&str,cases:&[RustCase],workspace:&Path)->TaskOutcome{
    let reject=|msg:String|TaskOutcome{attempted:true,compiled:false,actual_results:vec![],loss:None,feedback:msg};
    if cases.is_empty()||cases.len()>64{return reject("environment needs 1..64 actual test cases".into());}
    let safe=match safe_rust_arithmetic(source){Ok(s)=>s,Err(e)=>return reject(e)};
    let rustc=match trusted_rustc(){Ok(p)=>p,Err(e)=>return reject(e)};
    let base=workspace.join("private").join("native29_arithmetic_runs");if let Err(e)=fs::create_dir_all(&base){return reject(e.to_string())}
    let base=match fs::canonicalize(&base){Ok(p)=>p,Err(e)=>return reject(e.to_string())};
    let nonce=SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();let dir=base.join(format!("{}-{nonce}-{}",std::process::id(),COUNTER.fetch_add(1,Ordering::Relaxed)));if let Err(e)=fs::create_dir(&dir){return reject(e.to_string())}
    let source_path=dir.join("submitted_safe.rs");let executable=dir.join(if cfg!(windows){"submitted_safe.exe"}else{"submitted_safe"});
    // All source emitted below is trusted static code + canonical arithmetic
    // AST; submitted text, filenames, environment, or shell commands never enter.
    let runner=format!("{}\nfn main(){{ let a:Vec<String>=std::env::args().collect(); let x=a[1].parse::<i64>().unwrap(); let y=a[2].parse::<i64>().unwrap(); println!(\"{{}}\",solve(x,y)); }}",safe);
    if let Err(e)=fs::write(&source_path,runner){return reject(e.to_string())}
    let mut rust=Command::new(rustc);rust.current_dir(&dir).arg(&source_path).arg("--crate-name").arg("undefined_checked_arithmetic").arg("--edition=2021").arg("-C").arg("overflow-checks=yes").arg("-o").arg(&executable);
    let result=match command_with_deadline(rust,Duration::from_secs(30)){Ok(x)=>x,Err(e)=>return reject(e)};
    if !result.status.success(){return TaskOutcome{attempted:true,compiled:false,actual_results:vec![],loss:Some(1.),feedback:format!("实际Rust编译失败: {}",String::from_utf8_lossy(&result.stderr).chars().take(500).collect::<String>())}}
    let mut actual_results=vec![];for case in cases{let mut cmd=Command::new(&executable);cmd.current_dir(&dir).arg(case.x.to_string()).arg(case.y.to_string());let (actual,observation)=match command_with_deadline(cmd,Duration::from_secs(2)){Ok(x) if x.status.success()=>{let s=String::from_utf8_lossy(&x.stdout);let value=s.trim().parse::<i64>().ok();(value,format!("实际输出: {}",s.trim()))},Ok(x)=>(None,format!("实际运行失败: {}",x.status)),Err(e)=>(None,e)};actual_results.push(CaseResult{x:case.x,y:case.y,matched:actual==Some(case.expected),actual,observation});}
    let n=actual_results.iter().filter(|x|x.matched).count();let loss=1.-n as f64/cases.len() as f64;let feedback=format!("实际Rust编译成功; {n}/{} 实际执行结果符合目标",cases.len());TaskOutcome{attempted:true,compiled:true,actual_results,loss:Some(loss),feedback}
}

/// Prequential record held by the external task environment. A decision may
/// be scored only once, strictly after its actual response event. New tasks are
/// recorded before feedback; evaluation is not a separate static exam split.
#[derive(Clone,Debug)]pub struct ActualTaskRecord{pub task_id:u64,pub initial_event:u64,pub attempt_event:Option<u64>,pub response:Option<String>,pub feedback_event:Option<u64>,pub loss:Option<f64>}
impl ActualTaskRecord {
    pub fn offered(task_id:u64,initial_event:u64)->Self{Self{task_id,initial_event,attempt_event:None,response:None,feedback_event:None,loss:None}}
    pub fn record_attempt(&mut self,seq:u64,response:String)->R<()>{if seq<=self.initial_event||self.attempt_event.is_some(){return Err("attempt is not a new actual event".into());}self.attempt_event=Some(seq);self.response=Some(response);Ok(())}
    pub fn record_outcome(&mut self,seq:u64,loss:Option<f64>)->R<()>{if self.attempt_event.map(|x|seq<=x).unwrap_or(true)||self.feedback_event.is_some()||loss.map(|x|!x.is_finite()||!(0.0..=1.0).contains(&x)).unwrap_or(false){return Err("feedback may only follow a recorded actual attempt".into());}self.feedback_event=Some(seq);self.loss=loss;Ok(())}
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn restricted_compiler_input(){assert!(safe_rust_arithmetic("fn solve(x:i64,y:i64)->i64{(x+y)*2}").is_ok());for bad in ["fn solve(x:i64,y:i64)->i64{std::process::exit(0)}","fn solve(x:i64,y:i64)->i64{x} fn main(){}","fn solve(x:i64,y:i64)->i64{include!(\"file\")}","fn solve(x:i64,y:i64)->i64{x; y}","fn solve(x:i64,y:i64)->i64{loop{}}"]{assert!(safe_rust_arithmetic(bad).is_err());}}
 #[test]fn actual_before_feedback(){let mut r=ActualTaskRecord::offered(1,2);assert!(r.record_outcome(3,Some(0.)).is_err());r.record_attempt(3,"actual result".into()).unwrap();assert!(r.record_outcome(3,Some(0.)).is_err());r.record_outcome(4,Some(0.)).unwrap();assert!(r.record_outcome(5,Some(1.)).is_err());}
 #[test]#[ignore="manual real trusted compiler mechanism check only, no model training"]fn actual_safe_rust_execution(){let cases=[RustCase{x:3,y:4,expected:14},RustCase{x:7,y:-2,expected:10}];let report=run_arithmetic_task("fn solve(x:i64,y:i64)->i64{(x+y)*2}",&cases,Path::new(env!("CARGO_MANIFEST_DIR")));assert!(report.compiled,"{}",report.feedback);assert_eq!(report.loss,Some(0.));}
}

/// The teacher/environment can supply varied natural-language and mathematical
/// relationships in either language. Only `presentation` is offered to the
/// model; hidden outcomes remain in the actual environment. A Rust task may
/// contain English instructions and Chinese context; the model is not told a
/// semantic capability id, type-specific solver, or list of valid responses.
pub struct MixedArithmeticScene {pub presentation:String,cases:Vec<RustCase>,pub record:ActualTaskRecord}
impl MixedArithmeticScene {
    pub fn new(task_id:u64,offered_event:u64,presentation:String,cases:Vec<RustCase>)->R<Self>{if presentation.is_empty()||cases.is_empty(){return Err("need an actual mixed-language task and actual cases".into());}Ok(Self{presentation,cases,record:ActualTaskRecord::offered(task_id,offered_event)})}
    pub fn attempt(&mut self,event:u64,actual_response:String)->R<()>{self.record.record_attempt(event,actual_response)}
    pub fn reveal_real_result(&mut self,event:u64,workspace:&Path)->R<TaskOutcome>{
        if self.record.attempt_event.map(|s|event<=s).unwrap_or(true)||self.record.feedback_event.is_some(){return Err("real outcome cannot be revealed before its actual submitted code".into());}
        let source=self.record.response.as_deref().ok_or("no actual code was emitted")?;let outcome=run_arithmetic_task(source,&self.cases,workspace);self.record.record_outcome(event,outcome.loss)?;Ok(outcome)
    }
}
/// For real communication, a trusted environment (person, actual application,
/// or actual verifier) reports its own resulting observation after the action.
/// Missing outcome is kept missing, never fabricated as success/zero-loss.
pub fn real_listener_feedback(record:&mut ActualTaskRecord,event:u64,observed_loss:Option<f64>,actual_reply:String)->R<String>{record.record_outcome(event,observed_loss)?;Ok(actual_reply)}
