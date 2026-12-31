//! Exact observed native bilinear covectors in bounded output blocks.
use std::{cell::RefCell,collections::BTreeMap};
use tch::{Tensor,Kind,Device,no_grad};
type R<T>=Result<T,String>;
struct Site{z:Tensor,x:Tensor,q:Tensor}
thread_local!{static CAPTURE:RefCell<Option<Vec<Site>>>=const{RefCell::new(None)};}
pub fn begin_capture()->R<()>{CAPTURE.with(|p|{let mut p=p.borrow_mut();if p.is_some(){return Err("factor capture already active".into())}*p=Some(Vec::new());Ok(())})}
pub fn discard_capture(){CAPTURE.with(|p|{p.borrow_mut().take();});}
pub fn take_capture()->R<FactorCapture>{CAPTURE.with(|p|Ok(FactorCapture{sites:p.borrow_mut().take().ok_or("no actual factor capture")?}))}
pub fn record_site(z:&Tensor,x:&Tensor,q:&Tensor){
 if !z.requires_grad(){return}CAPTURE.with(|p|{if let Some(s)=p.borrow_mut().as_mut(){s.push(Site{z:z.shallow_clone(),x:x.detach(),q:q.detach()})}})
}
pub struct FactorCapture{sites:Vec<Site>}
impl FactorCapture{
 pub fn inputs(&self)->Vec<&Tensor>{self.sites.iter().map(|s|&s.z).collect()}
 pub fn finish(self,gradients:Vec<Tensor>,plan:&FactorPlan)->R<FactorEvidence>{
  if gradients.len()!=self.sites.len(){return Err("factor site VJP mismatch".into())}
  let count=plan.rows.len() as i64;
  let mut sum=Tensor::zeros([count,plan.d,plan.k],(Kind::Double,Device::Cpu));
  // Differentiated x/q and z belong to the same factual native query.
  // For every selected (output) j, accumulate all event rows without subsampling.
  // Tiles may arrive in any order; global weighting precedes this contraction.
  no_grad(||->R<()>{
   let mut xs=Vec::new();let mut qs=Vec::new();let mut zs=Vec::new();
   let mut rows=0; // bounded temporary: stream across event sites
   let flush=|xs:&mut Vec<Tensor>,qs:&mut Vec<Tensor>,zs:&mut Vec<Tensor>,sum:&mut Tensor|->R<()>{
    if xs.is_empty(){return Ok(())}
    let x=Tensor::cat(xs,0);let q=Tensor::cat(qs,0);
    let z=Tensor::cat(zs,0);
    let ix=Tensor::from_slice(&plan.rows).to_device(x.device());let z=z.index_select(1,&ix);
    // one batched GEMM per selected block, not one replay per coordinate
    let xt=x.transpose(0,1);let mut blocks=Vec::new();
    for j in (0..count).step_by(8){let n=(count-j).min(8);
     let w=z.narrow(1,j,n).transpose(0,1).unsqueeze(-1)*q.unsqueeze(0);
     let a=xt.unsqueeze(0).expand([n,plan.d,x.size()[0]],true).bmm(&w);
     blocks.push(a.to_kind(Kind::Double).to_device(Device::Cpu));
    }
    if !blocks.is_empty(){*sum=&*sum+Tensor::cat(&blocks,0);}
    xs.clear();qs.clear();zs.clear();Ok(())
   };
   for(s,g) in self.sites.into_iter().zip(gradients){
    if !g.defined(){continue}
    if s.x.size()!=[g.size()[0],plan.d]||s.q.size()!=[g.size()[0],plan.k]||g.size()[1]!=plan.total{return Err("native bilinear site shape mismatch".into())}
    rows+=g.size()[0];xs.push(s.x);qs.push(s.q);zs.push(g.detach());
    if rows>=2048{flush(&mut xs,&mut qs,&mut zs,&mut sum)?;rows=0;}
   }
   flush(&mut xs,&mut qs,&mut zs,&mut sum)
  })?;
  if sum.isfinite().all().int64_value(&[])!=1{return Err("nonfinite native factor covector".into())}
  Ok(FactorEvidence{rows:plan.rows.clone(),g:sum})
 }
}
pub struct FactorPlan{rows:Vec<i64>,total:i64,d:i64,k:i64}
impl FactorPlan{
 pub fn new(params:&BTreeMap<String,Tensor>,step:u64)->R<Self>{
  let c=params.get("query_C").ok_or("missing native query_C")?;let d=params.get("query_D").ok_or("missing native query_D")?;
  if c.dim()!=2||d.dim()!=2||c.size()[0]!=d.size()[0]||c.size()[0]<=0{return Err("invalid native factor dimensions".into())}
  let total=c.size()[0];let count=64i64.min(total);let start=((step as u128*count as u128)%total as u128) as i64;
  let mut selected=std::collections::BTreeSet::new();
  for i in 0..count{selected.insert((start+i)%total);}
  let zeros=c.detach().square().sum_dim_intlist(&[1i64][..],false,Kind::Double).eq(0.).logical_or(&d.detach().square().sum_dim_intlist(&[1i64][..],false,Kind::Double).eq(0.));
  let ix=zeros.nonzero().flatten(0,-1).to_device(Device::Cpu);
  for i in Vec::<i64>::try_from(&ix).map_err(|e|e.to_string())?{selected.insert(i);}
  Ok(Self{rows:selected.into_iter().collect(),total,d:c.size()[1],k:d.size()[1]})
 }
}
pub struct FactorEvidence{rows:Vec<i64>,g:Tensor}
impl FactorEvidence{
 pub fn append(&mut self,other:Self)->R<()>{if self.rows!=other.rows||self.g.size()!=other.g.size(){return Err("inconsistent native factor evidence row plan".into())}self.g=&self.g+other.g;Ok(())}
 pub fn rows(&self)->&[i64]{&self.rows}
 pub fn propose(&self,params:&BTreeMap<String,Tensor>,lr:f64)->R<FactorProposal>{
  if !lr.is_finite()||lr<=0.{return Err("invalid native relation proximal scale".into())}
  let c=&params["query_C"];let d=&params["query_D"];
  no_grad(||->R<FactorProposal>{
   let ix=Tensor::from_slice(&self.rows).to_device(c.device());
   let cs=c.index_select(0,&ix).to_kind(Kind::Double);let ds=d.index_select(0,&ix).to_kind(Kind::Double);
   let g=self.g.to_device(c.device());let m=cs.unsqueeze(-1)*ds.unsqueeze(1);
   let gram=g.transpose(1,2).bmm(&g);let (eig,_)=gram.f_linalg_eigh("L").map_err(|e|e.to_string())?;
   let s_g=eig.select(1,d.size()[1]-1).clamp_min(0.).sqrt();
   let m_norm=cs.norm_scalaropt_dim(2.,[1i64],false)*ds.norm_scalaropt_dim(2.,[1i64],false);
   // If current rank-one relation is orthogonal to useful G, finite reachability
   // requires traversing its singular gap; use the exact proximal escape scale.
   let tc=g.bmm(&ds.unsqueeze(-1)).squeeze_dim(-1);
   let td=g.transpose(1,2).bmm(&cs.unsqueeze(-1)).squeeze_dim(-1);
   let tangent=tc.square().sum_dim_intlist(&[1i64][..],false,Kind::Double)+td.square().sum_dim_intlist(&[1i64][..],false,Kind::Double);
   let orthogonal=tangent.eq(0.);
   let escape=(&m_norm*1.0001/s_g.clamp_min(1e-300)).clamp_min(lr);
   let eta=escape.where_self(&orthogonal,&Tensor::full_like(&escape,lr));
   let target=&m-eta.reshape([-1,1,1])*&g;
   let gram=target.transpose(1,2).bmm(&target);
   let (eig,v)=gram.f_linalg_eigh("L").map_err(|e|e.to_string())?;
   let sv=eig.select(1,d.size()[1]-1).clamp_min(0.).sqrt();let v=v.select(2,d.size()[1]-1);
   let u=target.bmm(&v.unsqueeze(-1)).squeeze_dim(-1)/sv.clamp_min(1e-300).unsqueeze(-1);
   let gauge=(cs.norm_scalaropt_dim(2.,[1i64],false)/ds.norm_scalaropt_dim(2.,[1i64],false).clamp_min(1e-300)).clamp(1e-8,1e8);
   let both=cs.square().sum_dim_intlist(&[1i64][..],false,Kind::Double).gt(0.).logical_and(&ds.square().sum_dim_intlist(&[1i64][..],false,Kind::Double).gt(0.));
   let gauge=gauge.where_self(&both,&Tensor::ones_like(&gauge));
   let nc=&u*(&sv*&gauge).sqrt().unsqueeze(-1);let nd=&v*(&sv/&gauge).sqrt().unsqueeze(-1);
   let orient=((&nc*&cs).sum_dim_intlist(&[1i64][..],false,Kind::Double)+(&nd*&ds).sum_dim_intlist(&[1i64][..],false,Kind::Double)).ge(0.).to_kind(Kind::Double)*2.-1.;
   let nc=(nc*&orient.unsqueeze(-1)).to_kind(c.kind());let nd=(nd*&orient.unsqueeze(-1)).to_kind(d.kind());
   // Recheck effective descent after conversion to actual working precision.
   let dm=nc.to_kind(Kind::Double).unsqueeze(-1)*nd.to_kind(Kind::Double).unsqueeze(1)-m;
   let work=(&g*dm).sum_dim_intlist(&[1i64,2][..],false,Kind::Double);
   let keep=work.lt(0.).logical_and(&work.isfinite()).logical_and(&s_g.gt(0.));
   let nc=nc.where_self(&keep.unsqueeze(-1),&cs.to_kind(c.kind()));
   let nd=nd.where_self(&keep.unsqueeze(-1),&ds.to_kind(d.kind()));
   let exact=work.where_self(&keep,&Tensor::zeros_like(&work)).sum(Kind::Double).double_value(&[]);
   let changed=keep.sum(Kind::Int64).int64_value(&[]);
   let chosen=keep.nonzero().flatten(0,-1);Ok(FactorProposal{ix:ix.index_select(0,&chosen),c:nc.index_select(0,&chosen),d:nd.index_select(0,&chosen),work:exact,changed:changed as usize})
  })
 }
}
pub struct FactorProposal{pub ix:Tensor,pub c:Tensor,pub d:Tensor,pub work:f64,pub changed:usize}
impl FactorProposal{
 pub fn apply(&self,params:&mut BTreeMap<String,Tensor>)->R<()>{
  no_grad(||{let _=params.get_mut("query_C").ok_or("missing query_C")?.f_index_copy_(0,&self.ix,&self.c).map_err(|e|e.to_string())?;let _=params.get_mut("query_D").ok_or("missing query_D")?.f_index_copy_(0,&self.ix,&self.d).map_err(|e|e.to_string())?;Ok(())})
 }
}

