//! Isolated candidate. Fixed-H exact singleton-NLL curvature on existing
//! native physical motor coefficients, no added objective/parameter/forward.
use tch::{Device,Kind,Tensor};
type R<T>=Result<T,String>;

/// h=(1-Var[Z|a<Z<b])/sigma². Return explicit numerical reliability mask.
/// Unresolved roundoff factors are omitted from the OPTIONAL metric only;
/// the original joint actual NLL retains their original support.
pub(crate) fn singleton_interval_curvature(mu:&Tensor,lo:&Tensor,hi:&Tensor,sigma:&Tensor)->R<(Tensor,Tensor)>{
    let mu=mu.to_kind(Kind::Double);let lo=lo.to_kind(Kind::Double);let hi=hi.to_kind(Kind::Double);let sigma=sigma.to_kind(Kind::Double);
    if mu.size()!=lo.size()||mu.size()!=hi.size()||sigma.numel()!=1||mu.device()!=lo.device()||mu.device()!=hi.device()||mu.device()!=sigma.device(){return Err("invalid actual singleton interval support".into())}
    let ell=crate::field::interval_nll(&mu,&lo,&hi,&sigma);
    let a=(&lo-&mu)/&sigma;let b=(&hi-&mu)/&sigma;
    let lognorm=0.5*(2.*std::f64::consts::PI).ln();
    let la=-a.square()*0.5-lognorm+&ell;let lb=-b.square()*0.5-lognorm+&ell;
    let aa=la.exp();let bb=lb.exp();let diff=&la-&lb;
    let lambda=la.maximum(&lb).exp()*(-(-diff.abs()).expm1())*diff.sign();
    // By integration by parts, 1-Var[Z] = (m-a)A+(b-m)B
    // where m=E[Z|I]=A-B lies strictly inside (a,b).
    // Both terms are positive; no cancellation of three large terms.
    // Keep an independent equivalent identity as a finite-precision check.
    let left=&lambda-&a;let right=&b-&lambda;
    let curvature=&left*&aa+&right*&bb;
    let ac=&a*&aa;let bc=&b*&bb;
    let alternate=lambda.square()-&ac+&bc;
    let roundoff=(lambda.square()+ac.abs()+bc.abs()+(aa.abs()+bb.abs())*lambda.abs())*(128.*f64::EPSILON);
    let h=&curvature/sigma.square();
    let reliable=mu.isfinite().logical_and(&lo.isfinite()).logical_and(&hi.isfinite()).logical_and(&sigma.isfinite()).logical_and(&sigma.gt(0.))
        .logical_and(&lo.lt_tensor(&hi)).logical_and(&ell.isfinite()).logical_and(&h.isfinite())
        .logical_and(&left.gt(0.)).logical_and(&right.gt(0.)).logical_and(&curvature.gt(0.)).logical_and(&curvature.le(1.))
        .logical_and(&(&curvature-&alternate).abs().le_tensor(&(&roundoff+&curvature*1e-7)))
        .logical_and(&roundoff.le_tensor(&(&curvature*1e-5)));
    Ok((h.where_self(&reliable,&Tensor::zeros_like(&h)),reliable))
}
/// Existing raw motor row 48+(2*local_pair+component)%48, feature slot
/// floor((2*local_pair+component)/48) from actual intent, bias appended.
/// weights=h*(original objective weight / original global D).
pub(crate) struct NllCurvatureBatch{pub inputs:Tensor,pub feature_indices:Tensor,pub motor_rows:Tensor,pub weights:Tensor}
#[derive(Debug,Clone,serde::Serialize)]
pub(crate) struct MotorNllMetricReport{
 pub method:String,pub actual_factors:usize,pub positive_factors:usize,pub active_motor_rows:usize,pub iterations:usize,pub residual_relative:f64,
 pub original_prior_slope:f64,pub revised_slope:f64,pub prior_direction_norm:f64,pub revised_direction_norm:f64,pub directional_hessian:f64,pub device:String,
}
struct PreparedBatch{inputs:Tensor,gather:Tensor,root:Tensor,factors:i64}
struct LinearSupport{batches:Vec<PreparedBatch>,active_rows:Tensor,device:Device,width:i64,rows:i64,factors:usize,positive:usize}
fn norm(t:&Tensor)->f64{t.square().sum(Kind::Double).sqrt().double_value(&[])}
fn dot(a:&Tensor,b:&Tensor)->f64{(a*b).sum(Kind::Double).double_value(&[])}
fn finite(t:&Tensor)->bool{t.isfinite().all().int64_value(&[])!=0}
impl LinearSupport{
 fn prepare(batches:&[NllCurvatureBatch],shape:&[i64],device:Device)->R<Self>{
  if !device.is_cuda(){return Err("fixed-H motor metric requires existing GPU model device".into())}
  if shape.len()!=2||shape[0]!=96||shape[1]<2||batches.is_empty(){return Err("missing actual physical motor metric support".into())}
  let rows=shape[0];let width=shape[1];let mut used=std::collections::BTreeSet::new();let mut actual_factors=0usize;let mut positive=0usize;
  struct Staged{inputs:Tensor,ix:Tensor,row:Tensor,root:Tensor}
  let mut staged=Vec::new();
  for batch in batches{
   let inputs=&batch.inputs;let ix=&batch.feature_indices;let row=&batch.motor_rows;let w=&batch.weights;
   if inputs.dim()!=2||inputs.size()[1]!=width||ix.dim()!=1||ix.kind()!=Kind::Int64||row.kind()!=Kind::Int64||row.size()!=ix.size()||w.size()!=ix.size(){return Err("invalid actual compact motor support layout".into())}
   actual_factors=actual_factors.checked_add(ix.numel()).ok_or("actual scalar metric support overflow")?;
   if ix.numel()==0{continue}
   let r=row.to_device(device);let i=ix.to_device(device);let w=w.to_device(device).to_kind(Kind::Double);
   if !finite(&w)||w.lt(0.).any().int64_value(&[])!=0||r.lt(48).logical_or(&r.ge(rows)).any().int64_value(&[])!=0||i.lt(0).logical_or(&i.ge(inputs.size()[0])).any().int64_value(&[])!=0{return Err("invalid actual physical factor coordinates/weight".into())}
   let keep=w.gt(0.).nonzero().reshape([-1]);if keep.numel()==0{continue}
   let i=i.index_select(0,&keep);let r=r.index_select(0,&keep);let root=w.index_select(0,&keep).sqrt();
   let host=Vec::<i64>::try_from(r.to_device(Device::Cpu)).map_err(|e|e.to_string())?;
   used.extend(host);positive=positive.checked_add(keep.numel()).ok_or("positive physical metric support overflow")?;
   // Compact actual features once per native slot, retain native f32;
   // only an individual arithmetic chunk is converted to f64.
   let x=inputs.detach().to_device(device);if !finite(&x){return Err("nonfinite actual native motor features".into())}
   staged.push(Staged{inputs:x,ix:i,row:r,root});
  }
  if positive==0{return Err("no numerically resolved positive actual singleton NLL curvature".into())}
  let active=used.into_iter().collect::<Vec<_>>();let nr=active.len() as i64;
  let mut mapping=vec![0i64;rows as usize];for (j,&r) in active.iter().enumerate(){mapping[r as usize]=j as i64;}
  let active_rows=Tensor::from_slice(&active).to_device(device);let map=Tensor::from_slice(&mapping).to_device(device);
  let batches=staged.into_iter().map(|s|{let factors=s.ix.size()[0];let gather=&s.ix*nr+map.index_select(0,&s.row);PreparedBatch{inputs:s.inputs,gather,root:s.root,factors}}).collect();
  Ok(Self{batches,active_rows,device,width,rows,factors:actual_factors,positive})
 }
 /// U d = sqrt(h*w/D) times actual raw motor directional change.
 fn project(&self,delta:&Tensor)->R<Tensor>{
  if delta.size()!=[self.rows,self.width]||delta.device()!=self.device{return Err("invalid shared motor metric coordinate".into())}
  let coeff=delta.index_select(0,&self.active_rows).to_kind(Kind::Double);let mut out=Vec::with_capacity(self.batches.len());
  for b in &self.batches{let raw=b.inputs.to_kind(Kind::Double).matmul(&coeff.transpose(0,1)).reshape([-1]);out.push(raw.index_select(0,&b.gather)*&b.root);}
  Ok(Tensor::cat(&out,0))
 }
 /// Exact ragged U^T. No D×D covariance.
 fn transpose(&self,factors:&Tensor,kind:Kind)->R<Tensor>{
  if factors.size()!=[self.positive as i64]||factors.device()!=self.device{return Err("invalid actual Woodbury factor coordinate".into())}
  let nr=self.active_rows.size()[0];let mut acc=Tensor::zeros([nr,self.width],(Kind::Double,self.device));let mut offset=0i64;
  for b in &self.batches{
   let local=factors.narrow(0,offset,b.factors).to_kind(Kind::Double)*&b.root;offset+=b.factors;
   let scattered=Tensor::zeros([b.inputs.size()[0]*nr],(Kind::Double,self.device)).index_add(0,&b.gather,&local).reshape([-1,nr]);
   acc+=scattered.transpose(0,1).matmul(&b.inputs.to_kind(Kind::Double));
  }
  Ok(Tensor::zeros([self.rows,self.width],(Kind::Double,self.device)).index_add(0,&self.active_rows,&acc).to_kind(kind))
 }
}
/// Same original covector g, same current prior P. Data-space Woodbury:
/// x=(P^-1+U^TU)^-1 g = Pg-PU^T(I+UPU^T)^-1 UPg.
/// CG must reach true residual tolerance, and same original g must retain
/// strict descent. Otherwise Err, original prior remains unchanged.
pub(crate) fn motor_nll_woodbury<F>(batches:&[NllCurvatureBatch],original_g:&Tensor,prior_g:&Tensor,apply_prior:F,max_iterations:usize,tolerance:f64)->R<(Tensor,MotorNllMetricReport)>
where F:Fn(&Tensor)->R<Tensor>{
 if original_g.size()!=prior_g.size()||original_g.device()!=prior_g.device()||original_g.kind()!=prior_g.kind()||!matches!(original_g.kind(),Kind::Float|Kind::Double)||!finite(original_g)||!finite(prior_g)||max_iterations==0||!tolerance.is_finite()||tolerance<=0.{return Err("invalid unchanged actual motor covector or numerical solver resources".into())}
 tch::no_grad(||->R<(Tensor,MotorNllMetricReport)>{
  let s=LinearSupport::prepare(batches,&original_g.size(),original_g.device())?;
  let kind=original_g.kind();let original=dot(&original_g.to_kind(Kind::Double),&prior_g.to_kind(Kind::Double));
  if !original.is_finite()||original<=0.{return Err("existing motor prior is not positive on original actual g".into())}
  let rhs=s.project(prior_g)?;let rhs_norm=norm(&rhs);
  if !rhs_norm.is_finite(){return Err("nonfinite actual motor metric rhs".into())}
  let operator=|v:&Tensor|->R<Tensor>{let ut=s.transpose(v,kind)?;let put=apply_prior(&ut)?;
   if put.size()!=ut.size()||put.kind()!=kind||put.device()!=ut.device(){return Err("prior application changed native physical coordinate".into())}
   Ok(v+s.project(&put)?)
  };
  let mut y=Tensor::zeros_like(&rhs);let mut r=rhs.shallow_clone();let mut p=r.shallow_clone();let mut rr=dot(&r,&r);let mut iterations=0;
  if rhs_norm>0.{for k in 0..max_iterations{
   let ap=operator(&p)?;let pap=dot(&p,&ap);
   if !pap.is_finite()||pap<=0.||!rr.is_finite(){return Err("actual motor data metric lost SPD numerical action".into())}
   let alpha=rr/pap;y=&y+&p*alpha;r=&r-&ap*alpha;
   let next=dot(&r,&r);iterations=k+1;
   if !next.is_finite(){return Err("nonfinite actual motor metric residual".into())}
   if next.sqrt()<=tolerance*rhs_norm{break}
   p=&r+&p*(next/rr);rr=next;
  }}
  let true_residual=&rhs-operator(&y)?;
  let residual_relative=if rhs_norm>0.{norm(&true_residual)/rhs_norm}else{norm(&true_residual)};
  if !residual_relative.is_finite()||residual_relative>tolerance{return Err(format!("actual singleton NLL Woodbury solve did not converge: relative residual {residual_relative:.6e}, required {tolerance:.6e}, iterations {iterations}"))}
  let revised=prior_g-apply_prior(&s.transpose(&y,kind)?)?;
  let slope=dot(&original_g.to_kind(Kind::Double),&revised.to_kind(Kind::Double));
  let slack=if kind==Kind::Float{2e-5}else{1e-10};
  if !finite(&revised)||!slope.is_finite()||slope<=0.||slope>original*(1.+slack){return Err("actual original-g SPD Woodbury slope not certified".into())}
  let hx=s.project(&revised)?;let curvature=dot(&hx,&hx);
  if !curvature.is_finite(){return Err("nonfinite actual motor local NLL curvature".into())}
  let report=MotorNllMetricReport{method:"full_fixed_h_singleton_nll_woodbury_cg".into(),actual_factors:s.factors,positive_factors:s.positive,active_motor_rows:s.active_rows.size()[0] as usize,iterations,residual_relative,original_prior_slope:-original,revised_slope:-slope,prior_direction_norm:norm(&prior_g.to_kind(Kind::Double)),revised_direction_norm:norm(&revised.to_kind(Kind::Double)),directional_hessian:curvature,device:format!("{:?}",s.device)};
  Ok((revised,report))
 })
}

/// Strict PSD common lower bound of the exact fixed-H singleton NLL
/// curvature. For each native motor row r, M=sum_i h_i*w/D,
/// v=sum_i (h_i*w/D)x_i / sqrt(M). Weighted Cauchy-Schwarz:
/// (v^T d)^2 <= sum_i (h_i*w/D)(x_i^T d)^2.
/// Thus vv^T <= H_r, not equality except constant conditional features.
/// Current prior P is block diagonal over original output rows: its
/// covariances act on each row's trailing tensor axes, never across rows.
/// Solve (P^-1+blockdiag(vv^T))^-1 g by one true prior application
/// and exact rowwise Sherman-Morrison. The original full g is unchanged.
/// This is the optional fallback for nonconverged full Woodbury CG; its
/// directional_hessian report means lower-bound curvature only.
pub(crate) fn motor_nll_common_lower_bound<F>(batches:&[NllCurvatureBatch],original_g:&Tensor,prior_g:&Tensor,apply_prior:F)->R<(Tensor,MotorNllMetricReport)>
where F:Fn(&Tensor)->R<Tensor>{
 if original_g.size()!=prior_g.size()||original_g.device()!=prior_g.device()||original_g.kind()!=prior_g.kind()||!matches!(original_g.kind(),Kind::Float|Kind::Double)||!finite(original_g)||!finite(prior_g){return Err("invalid unchanged motor covector for common curvature".into())}
 tch::no_grad(||->R<(Tensor,MotorNllMetricReport)>{
  let s=LinearSupport::prepare(batches,&original_g.size(),original_g.device())?;
  let nr=s.active_rows.size()[0];let kind=original_g.kind();let d=s.width;
  let mut mass=Tensor::zeros([nr],(Kind::Double,s.device));let mut sx=Tensor::zeros([nr,d],(Kind::Double,s.device));
  for b in &s.batches{
   let w=b.root.square();
   mass=mass.index_add(0,&b.gather.remainder(nr),&w);
   let dense=Tensor::zeros([b.inputs.size()[0]*nr],(Kind::Double,s.device)).index_add(0,&b.gather,&w).reshape([-1,nr]);
   sx+=dense.transpose(0,1).matmul(&b.inputs.to_kind(Kind::Double));
  }
  if !finite(&mass)||mass.le(0.).any().int64_value(&[])!=0||!finite(&sx){return Err("invalid actual singleton row common mass".into())}
  let u0=&sx/mass.sqrt().unsqueeze(1);
  let u=Tensor::zeros([s.rows,d],(Kind::Double,s.device)).index_add(0,&s.active_rows,&u0).to_kind(kind);
  let pu=apply_prior(&u)?;
  if pu.size()!=u.size()||pu.device()!=u.device()||pu.kind()!=u.kind()||!finite(&pu){return Err("invalid original motor row prior action".into())}
  let rowdot=|a:&Tensor,b:&Tensor|(a.to_kind(Kind::Double)*b.to_kind(Kind::Double)).sum_dim_intlist(&[1i64][..],true,Kind::Double);
  let upu=rowdot(&u,&pu);let rhs=rowdot(&u,prior_g);let den:Tensor=1.+&upu;
  if !finite(&den)||upu.lt(0.).any().int64_value(&[])!=0{return Err("actual common lower-bound prior not positive by row".into())}
  let y=&rhs/&den;
  let algebra_residual=norm(&(&den*&y-&rhs))/(norm(&rhs).max(f64::MIN_POSITIVE));
  let slack=if kind==Kind::Float{2e-5}else{1e-10};
  let revised=prior_g-(&pu.to_kind(Kind::Double)*&y).to_kind(kind);
  // Check the actually rounded revised direction, not just scalar identity.
  let rounded_residual=norm(&(rowdot(&u,&revised)-&y))/(norm(&rhs).max(f64::MIN_POSITIVE));
  let residual=algebra_residual.max(rounded_residual);
  if !residual.is_finite()||residual>slack{return Err("actual rowwise common Woodbury residual not certified".into())}
  let prior=dot(&original_g.to_kind(Kind::Double),&prior_g.to_kind(Kind::Double));let slope=dot(&original_g.to_kind(Kind::Double),&revised.to_kind(Kind::Double));
  if !prior.is_finite()||prior<=0.||!finite(&revised)||!slope.is_finite()||slope<=0.||slope>prior*(1.+slack){return Err("actual common lower-bound original-g slope not certified".into())}
  let curvature=rowdot(&u,&revised).square().sum(Kind::Double).double_value(&[]);
  if !curvature.is_finite(){return Err("nonfinite actual common lower-bound curvature".into())}
  Ok((revised.shallow_clone(),MotorNllMetricReport{method:"common_psd_lower_bound_sherman_morrison".into(),actual_factors:s.factors,positive_factors:s.positive,active_motor_rows:nr as usize,iterations:1,residual_relative:residual,original_prior_slope:-prior,revised_slope:-slope,prior_direction_norm:norm(&prior_g.to_kind(Kind::Double)),revised_direction_norm:norm(&revised.to_kind(Kind::Double)),directional_hessian:curvature,device:format!("{:?}",s.device)}))
 })
}
/// Temporary read-only fixed-H fitting diagnostic. Real previously acquired
/// singleton physical targets only; split by entire independent context ID.
/// No unacquired target enters H, no temporary fit enters actual parameter
/// storage. This is a feature sufficiency diagnostic, not a new objective.
pub(crate) struct FixedHFitBatch{pub support:NllCurvatureBatch,pub raw_mean:Tensor,pub raw_target:Tensor,pub lo:Tensor,pub hi:Tensor,pub context_ids:Vec<u64>}
#[derive(Debug,Clone,serde::Serialize)]
pub(crate) struct FixedHFitReport{pub train_factors:usize,pub heldout_factors:usize,pub train_before_rmse:f64,pub train_fit_rmse:f64,pub heldout_before_rmse:f64,pub heldout_fit_rmse:f64,pub heldout_before_interval_fraction:f64,pub heldout_fit_interval_fraction:f64,pub numerical_metric:MotorNllMetricReport}
pub(crate) fn fixed_h_motor_fit_diagnostic(batches:&[FixedHFitBatch],device:Device,width:i64,ridge:f64,max_iterations:usize,tolerance:f64)->R<FixedHFitReport>{
 if !device.is_cuda()||width<2||!ridge.is_finite()||ridge<=0.{return Err("invalid read-only actual fixed-H motor diagnostic".into())}
 tch::no_grad(||{
  let mut train=Vec::new();let mut test=Vec::new();let mut train_residual=Vec::new();let mut test_residual=Vec::new();let mut test_meta=Vec::new();
  for b in batches{
   let n=b.support.feature_indices.numel();
   if [&b.raw_mean,&b.raw_target,&b.lo,&b.hi].iter().any(|v|v.numel()!=n)||b.context_ids.len()!=n{return Err("unaligned actual diagnostic support".into())}
   for held in [false,true]{
    let ids=b.context_ids.iter().enumerate().filter_map(|(i,&ctx)|((ctx%5==0)==held).then_some(i as i64)).collect::<Vec<_>>();
    if ids.is_empty(){continue}
    let ix=Tensor::from_slice(&ids).to_device(device);
    let pick=|v:&Tensor|v.to_device(device).to_kind(Kind::Double).reshape([-1]).index_select(0,&ix);
    let mean=pick(&b.raw_mean);let target=pick(&b.raw_target);let lo=pick(&b.lo);let hi=pick(&b.hi);let residual=&target-&mean;
    if !finite(&residual)||!finite(&lo)||!finite(&hi){return Err("nonfinite actual diagnostic interval".into())}
    let support=NllCurvatureBatch{inputs:b.support.inputs.shallow_clone(),feature_indices:b.support.feature_indices.to_device(device).index_select(0,&ix),motor_rows:b.support.motor_rows.to_device(device).index_select(0,&ix),weights:Tensor::ones([ids.len() as i64],(Kind::Double,device))};
    if held{test.push(support);test_residual.push(residual);test_meta.push((mean,lo,hi));}
    else{train.push(support);train_residual.push(residual);}
   }
  }
  if train.is_empty()||test.is_empty(){return Err("insufficient disjoint actual context fit support".into())}
  let shape=[96,width];let st=LinearSupport::prepare(&train,&shape,device)?;let sh=LinearSupport::prepare(&test,&shape,device)?;
  let rt=Tensor::cat(&train_residual,0);let rh=Tensor::cat(&test_residual,0);
  // Temporary ridge fit residual only: (ridge I+X^TX)d=X^T residual.
  let g=st.transpose(&rt,Kind::Double)?;let prior=&g/ridge;
  let (delta,report)=motor_nll_woodbury(&train,&g,&prior,|v|Ok(v/ridge),max_iterations,tolerance)?;
  let dt=st.project(&delta)?;let dh=sh.project(&delta)?;
  let (m,l,h)=(Tensor::cat(&test_meta.iter().map(|v|v.0.shallow_clone()).collect::<Vec<_>>(),0),Tensor::cat(&test_meta.iter().map(|v|v.1.shallow_clone()).collect::<Vec<_>>(),0),Tensor::cat(&test_meta.iter().map(|v|v.2.shallow_clone()).collect::<Vec<_>>(),0));
  let inside=|v:&Tensor|v.ge_tensor(&l).logical_and(&v.le_tensor(&h)).to_kind(Kind::Double).mean(Kind::Double).double_value(&[]);
  let rmse=|v:&Tensor|v.square().mean(Kind::Double).sqrt().double_value(&[]);
  Ok(FixedHFitReport{train_factors:rt.numel(),heldout_factors:rh.numel(),train_before_rmse:rmse(&rt),train_fit_rmse:rmse(&(rt-dt)),heldout_before_rmse:rmse(&rh),heldout_fit_rmse:rmse(&(rh-&dh)),heldout_before_interval_fraction:inside(&m),heldout_fit_interval_fraction:inside(&(&m+dh)),numerical_metric:report})
 })
}