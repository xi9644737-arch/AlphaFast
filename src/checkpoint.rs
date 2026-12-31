//! Strict checkpoint ownership for the one native Rust relation field.
//! This is a format/transaction module, never an alternate model runtime.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    error::Error,
    fmt,
    fs::{self, OpenOptions},
    io::Write,
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
use tch::{Device, Kind, Tensor};

pub const SCHEMA: &str = "undefined-native-checkpoint-v29";
const ACTIVE_SCHEMA: &str = "undefined-native-active-v29";
static NONCE: AtomicU64 = AtomicU64::new(0);
type Result<T> = std::result::Result<T, CheckpointError>;

#[derive(Debug)]
pub struct CheckpointError(String);
impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.0) }
}
impl Error for CheckpointError {}
impl From<std::io::Error> for CheckpointError {
    fn from(e: std::io::Error) -> Self { Self(e.to_string()) }
}
impl From<serde_json::Error> for CheckpointError {
    fn from(e: serde_json::Error) -> Self { Self(e.to_string()) }
}
impl From<tch::TchError> for CheckpointError {
    fn from(e: tch::TchError) -> Self { Self(e.to_string()) }
}
fn fail<T>(msg: impl Into<String>) -> Result<T> { Err(CheckpointError(msg.into())) }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DType { F32, F64, I64 }
impl DType {
    fn size(self) -> usize { match self { Self::F32=>4, Self::F64|Self::I64=>8 } }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorRecord {
    pub dtype: DType,
    pub shape: Vec<i64>,
    pub offset: u64,
    pub nbytes: u64,
    pub sha256: String,
    pub requires_grad: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRecord { pub nbytes: u64, pub sha256: String }

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyGeometry {
    pub rel_m: u64,
    pub normalization_reference_m: u64,
    pub condition_rank: u64,
    pub eye_mix: f64,
    pub residual_transport_strength: f64,
    pub endpoint_transport_mix: f64,
    pub endpoint_innovation_mix: f64,
    pub curvature_transport_mix: f64,
    pub closed_exposure_mix: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MomentRecord {
    pub m: TensorRecord,
    pub v: TensorRecord,
    pub covariance: Vec<TensorRecord>,
    pub t: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerRecord {
    pub coordinate_system: String,
    pub native_geometry_version: u64,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub steps: u64,
    pub moments: BTreeMap<String, MomentRecord>,
}

/// Runtime continuation is persisted only at an explicitly verified,
/// quiescent event boundary. No partially committed device block or live
/// autograd graph is serialized as if execution had finished.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeClocks {
    pub external: f64,
    pub internal: f64,
    pub eye: f64,
    pub output_pairs: u64,
    pub output_time: f64,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SentRecord {
    pub action: u64,
    pub offset: u64,
    pub version: u64,
    pub carrier: TensorRecord,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeRecord {
    pub working: TensorRecord,
    pub persistent: TensorRecord,
    pub clocks: RuntimeClocks,
    pub next_id: u64,
    pub epoch: u64,
    pub next_input_pair: u64,
    pub next_event_seq: u64,
    pub history_sha256: String,
    pub sent: Vec<SentRecord>,
    #[serde(default)]
    pub closed_actual_ids: Vec<u64>,
}
pub struct SentState {
    pub action: u64,
    pub offset: u64,
    pub version: u64,
    pub carrier: Tensor,
}
pub struct RuntimeState {
    pub working: Tensor,
    pub persistent: Tensor,
    pub clocks: RuntimeClocks,
    pub next_id: u64,
    pub epoch: u64,
    pub next_input_pair: u64,
    pub next_event_seq: u64,
    pub history_sha256: String,
    pub sent: Vec<SentState>,
    pub closed_actual_ids: Vec<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema_id: String,
    pub native_geometry_version: u64,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub operator_semantics_id: Option<String>,
    pub checkpoint_parent_sha256: Option<String>,
    pub source_originals: BTreeMap<String, SourceRecord>,
    pub legacy_geometry: LegacyGeometry,
    pub payload_sha256: String,
    pub payload_nbytes: u64,
    pub parameters: BTreeMap<String, TensorRecord>,
    pub initial: TensorRecord,
    pub optimizer: OptimizerRecord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<RuntimeRecord>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub contexts: BTreeMap<String,RuntimeRecord>,
}

pub struct Moment {
    pub m: Tensor,
    pub v: Tensor,
    pub covariance: Vec<Tensor>,
    pub t: u64,
}

pub struct OptimizerState {
    pub coordinate_system: String,
    pub native_geometry_version: u64,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub steps: u64,
    pub moments: BTreeMap<String, Moment>,
}

pub struct Checkpoint {
    pub parameters: BTreeMap<String, Tensor>,
    pub initial: Tensor,
    pub optimizer: OptimizerState,
    pub runtime: Option<RuntimeState>,
    /// Quiescent independent instances sharing the one parameter/moment set.
    pub contexts: BTreeMap<String,RuntimeState>,
    pub manifest: Manifest,
    /// Hash of the exact original manifest bytes we loaded; a saved child
    /// records it as the parent, rather than hashing a reconstructed JSON.
    pub loaded_manifest_sha256: String,
    // Retained only for the v12→13 chart transition to verify old state slices.
    source_v12_payload: Vec<u8>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ActivePointer {
    schema_id: String,
    generation: String,
    manifest_sha256: String,
    native_geometry_version: u64,
    optimizer_coordinate_system: String,
    steps: u64,
}

fn sha(data: &[u8]) -> String { format!("{:x}", Sha256::digest(data)) }
fn is_hash(v:&str)->bool {
    v.len()==64 && v.bytes().all(|c|c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn checked_numel(shape:&[i64])->Result<usize>{
    if shape.len()>16 { return fail("tensor rank exceeds schema"); }
    shape.iter().try_fold(1usize, |n, &d| {
        let q=usize::try_from(d).map_err(|_|CheckpointError("negative tensor dimension".into()))?;
        n.checked_mul(q).ok_or_else(||CheckpointError("tensor element count overflow".into()))
    })
}
fn tensor_bytes<'a>(rec:&TensorRecord,payload:&'a [u8])->Result<&'a [u8]>{
    let expected=checked_numel(&rec.shape)?.checked_mul(rec.dtype.size())
        .ok_or_else(||CheckpointError("tensor byte count overflow".into()))?;
    let len=usize::try_from(rec.nbytes).map_err(|_|CheckpointError("byte count overflow".into()))?;
    let off=usize::try_from(rec.offset).map_err(|_|CheckpointError("offset overflow".into()))?;
    let end=off.checked_add(len).ok_or_else(||CheckpointError("end offset overflow".into()))?;
    if len!=expected {return fail("tensor byte count does not match dtype/shape");}
    if !is_hash(&rec.sha256){return fail("invalid tensor checksum format");}
    let bytes=payload.get(off..end).ok_or_else(||CheckpointError("tensor outside payload".into()))?;
    if sha(bytes)!=rec.sha256 {return fail("tensor SHA256 mismatch");}
    if rec.requires_grad && rec.dtype==DType::I64 {return fail("integer tensor cannot require gradients");}
    Ok(bytes)
}

fn decode_tensor(rec:&TensorRecord,payload:&[u8],device:Device)->Result<Tensor>{
    let bytes=tensor_bytes(rec,payload)?;
    let t=match rec.dtype {
        DType::F32=>{
            let v:Vec<f32>=bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect();
            if !v.iter().all(|x|x.is_finite()){return fail("nonfinite f32 checkpoint tensor");}
            Tensor::f_from_slice(&v)?
        }
        DType::F64=>{
            let v:Vec<f64>=bytes.chunks_exact(8).map(|b|f64::from_le_bytes(b.try_into().unwrap())).collect();
            if !v.iter().all(|x|x.is_finite()){return fail("nonfinite f64 checkpoint tensor");}
            Tensor::f_from_slice(&v)?
        }
        DType::I64=>{
            let v:Vec<i64>=bytes.chunks_exact(8).map(|b|i64::from_le_bytes(b.try_into().unwrap())).collect();
            Tensor::f_from_slice(&v)?
        }
    };
    // Set leaf gradient flags only after conversion to requested device.
    Ok(t.f_reshape(rec.shape.as_slice())?.f_to_device(device)?.f_set_requires_grad(rec.requires_grad)?)
}
fn encode_tensor(t:&Tensor,payload:&mut Vec<u8>,grad:bool)->Result<TensorRecord>{
    let t=t.detach().f_to_device(Device::Cpu)?.f_contiguous()?;
    let shape=t.size();
    let n=checked_numel(&shape)?;
    let offset=payload.len() as u64;
    let dtype=match t.kind(){
        Kind::Float=>{
            let mut v=vec![0f32;n];t.f_copy_data(&mut v,n)?;
            if v.iter().any(|x|!x.is_finite()){return fail("refuse saving nonfinite tensor");}
            for x in v{payload.extend_from_slice(&x.to_le_bytes())}
            DType::F32
        }
        Kind::Double=>{
            let mut v=vec![0f64;n];t.f_copy_data(&mut v,n)?;
            if v.iter().any(|x|!x.is_finite()){return fail("refuse saving nonfinite tensor");}
            for x in v{payload.extend_from_slice(&x.to_le_bytes())}
            DType::F64
        }
        Kind::Int64=>{
            if grad{return fail("integer tensor cannot require gradients");}
            let mut v=vec![0i64;n];t.f_copy_data(&mut v,n)?;
            for x in v{payload.extend_from_slice(&x.to_le_bytes())}
            DType::I64
        }
        k=>return fail(format!("unsupported checkpoint kind {k:?}"))
    };
    let data=&payload[offset as usize..];
    Ok(TensorRecord{dtype,shape,offset,nbytes:data.len() as u64,sha256:sha(data),requires_grad:grad})
}

/// Explicitly frozen import schema. A present but missing/renamed old
/// tensor is an error, even if a malicious manifest's count still equals 68.
fn legacy_shapes()->BTreeMap<&'static str,Vec<i64>>{
    let entries:&[(&str,&[i64])]=&[
        ("duration",&[]),("code",&[710,368]),("visual_residual",&[192,48]),("action_delta",&[48]),
        ("evidence_step",&[]),("gaze_brain_mix",&[]),("tensor_feedback",&[16,480,2,2,2]),
        ("tensor_eye_input",&[120,48,2,2,2]),("tensor_eye_feedback",&[120,16,2,2,2]),
        ("tensor_eye_output",&[48,120,2,2,2]),("tensor_target",&[45,16,2]),("tensor_phase",&[8,16,2,2]),
        ("tensor_brain_read",&[2,2,2]),("tensor_expression_effect",&[2,360,2,2,2]),("expression_effect_bias",&[2]),
        ("tensor_world_intent",&[6,2,360,2,2,2]),("world_intent_bias",&[6,2]),
        ("brain_motor",&[96,360,2,2,2]),("brain_motor_bias",&[96]),("motor_logscale",&[]),
        ("brain_risk",&[1,360,2,2,2]),("brain_risk_bias",&[]),("state_scale",&[]),("eye_basis",&[120,48]),
        ("tensor_unit",&[2,2,2]),("sensor.weight",&[320,192]),("read_norm.weight",&[320]),("read_norm.bias",&[320]),
        ("rec.weight",&[48,320]),("rec.bias",&[48]),("condition_input.weight",&[128,48]),("condition_state.weight",&[128,320]),
        ("condition_out.weight",&[48,128]),("feedback_gate.weight",&[48,16]),("feedback_gate.bias",&[48]),
        ("extra_transfer.weight",&[48,40]),("extra_language.weight",&[710,40]),("future_readout.weight",&[48,360]),
        ("future_readout.bias",&[48]),("gaze_center.weight",&[1,16]),("gaze_center.bias",&[1]),
        ("position_effect.weight",&[48,2]),("observation_action.weight",&[12,19]),("observation_action.bias",&[12]),
        ("observation_moment.weight",&[48,48]),("observation_phase_step.weight",&[24,16]),("observation_phase_step.bias",&[24]),
        ("observation_phase_feedback.weight",&[24,48]),("brain_write.weight",&[1,65]),("brain_write.bias",&[1]),
        ("view_uncertainty.weight",&[48,16]),("view_uncertainty.bias",&[48]),("intent_drive.weight",&[48,22]),
        ("physical_codec.eta_d",&[2,6]),("physical_codec.eta_cross",&[2,4]),("physical_codec.eta_c",&[4]),
        ("physical_codec.eta_amplitude",&[]),("physical_codec.geometry",&[2]),("physical_codec.version_counter",&[]),
        ("brain_continue.weight",&[1,16]),("brain_continue.bias",&[1]),("brain_duration.weight",&[1,16]),("brain_duration.bias",&[1]),
        ("eye_decay.weight",&[1,16]),("eye_decay.bias",&[1]),("motor_return.weight",&[48,48]),
        ("tensor_exposure.weight",&[1,16]),("tensor_exposure.bias",&[1]),
    ];
    entries.iter().map(|(k,v)|(*k,v.to_vec())).collect()
}

/// V11 adds a continuous 48-coordinate query drive, not six new
/// relation-field positions. Existing parameter shapes remain frozen.
const V11_FROZEN_HISTORICAL:[&str;19]=[
    "code","sensor.weight","visual_residual","read_norm.weight","read_norm.bias","action_delta","extra_language.weight",
    "tensor_target","tensor_phase","tensor_exposure.weight","tensor_exposure.bias","duration","evidence_step",
    "rec.weight","rec.bias","condition_input.weight","condition_state.weight","condition_out.weight","extra_transfer.weight",
];
fn query_v11_shapes()->BTreeMap<&'static str,Vec<i64>> {
    let entries:&[(&str,&[i64])]=&[
        ("query_K",&[3,32,48]),("query_A",&[48,48]),("query_C",&[48,48]),
        ("query_B",&[48,90]),("query_D",&[48,90]),("query_a",&[48]),
        ("query_V1",&[40,187]),("query_V2",&[40,187]),("query_V3",&[10,187]),
        ("query_w",&[3,187]),
    ];
    entries.iter().map(|(k,v)|(*k,v.to_vec())).collect()
}
fn query_v13_shapes()->BTreeMap<&'static str,Vec<i64>> {
    let entries:&[(&str,&[i64])]=&[
        ("query_k",&[3,32]),("query_K",&[3,32,1312]),("query_A",&[1312,1312]),("query_C",&[1312,1312]),
        ("query_B",&[1312,90]),("query_D",&[1312,90]),("query_a",&[1312]),
        ("query_V1",&[40,2715]),("query_V2",&[40,2715]),("query_V3",&[10,2715]),("query_w",&[3,2715]),
    ];
    entries.iter().map(|(k,v)|(*k,v.to_vec())).collect()
}
fn validate_runtime_record<'a>(rt:&'a RuntimeRecord,initial:&TensorRecord,steps:u64,entries:&mut Vec<&'a TensorRecord>)->Result<()> {
        for h in [&rt.working,&rt.persistent] {
            if h.shape!=initial.shape||h.dtype!=initial.dtype||h.requires_grad{
                return fail("runtime working/persistent state mismatch");
            }
            entries.push(h);
        }
        let c=rt.clocks;
        if [c.external,c.internal,c.eye,c.output_time].iter().any(|x|!x.is_finite()||*x<0.)
            ||rt.epoch>steps||rt.next_id==0||rt.next_event_seq==0||!is_hash(&rt.history_sha256){
            return fail("invalid runtime causal clocks/history cursor");
        }
        if rt.closed_actual_ids.iter().any(|&id| id==0||id>=rt.next_id)
            ||rt.closed_actual_ids.windows(2).any(|x|x[0]>=x[1]) {
            return fail("invalid closed actual-action provenance IDs");
        }
        let mut total=0u64;
        for sent in &rt.sent{
            let w=&sent.carrier;
            if sent.action==0||sent.action>=rt.next_id||sent.offset!=total||rt.closed_actual_ids.binary_search(&sent.action).is_err()
                ||w.shape.len()!=2||w.shape[0]<=0||w.shape[1]!=2||w.dtype==DType::I64
                ||w.requires_grad{
                return fail("invalid immutable actual-sent physical provenance");
            }
            total=total.checked_add(w.shape[0] as u64).ok_or_else(||CheckpointError("runtime output cursor overflow".into()))?;
            entries.push(w);
        }
        if total!=rt.clocks.output_pairs{return fail("sent archive does not match actual output cursor");}
    Ok(())
}
fn valid_context_id(id:&str)->bool { !id.is_empty()&&id.len()<=128&&id!="main"&&id.bytes().all(|c|c.is_ascii_alphanumeric()||c==b'-'||c==b'_') }
fn validate(manifest:&Manifest,payload:&[u8])->Result<()>{
    if manifest.schema_id!=SCHEMA {return fail("unsupported checkpoint schema");}
    if manifest.native_geometry_version<6 || manifest.native_geometry_version!=manifest.optimizer.native_geometry_version{
        return fail("checkpoint/optimizer geometry versions disagree");
    }
    if manifest.checkpoint_parent_sha256.as_ref().is_some_and(|p|!is_hash(p)){
        return fail("invalid parent checkpoint hash");
    }
    if !is_hash(&manifest.payload_sha256)||manifest.payload_nbytes!=payload.len() as u64||sha(payload)!=manifest.payload_sha256{
        return fail("checkpoint payload checksum/length mismatch");
    }
    for required in ["09g/model","09g/initial","09g/optimizer","09g/result","formal/model","formal/optimizer","formal/current","conditional/current"]{
        let a=manifest.source_originals.get(required).ok_or_else(||CheckpointError(format!("missing provenance {required}")))?;
        if a.nbytes==0||!is_hash(&a.sha256){return fail("invalid source provenance");}
    }
    let g=&manifest.legacy_geometry;
    if g.rel_m!=20||g.normalization_reference_m!=40||g.condition_rank!=128
        || [g.eye_mix,g.residual_transport_strength,g.endpoint_transport_mix,g.endpoint_innovation_mix,g.curvature_transport_mix,g.closed_exposure_mix]
        .iter().any(|x|!x.is_finite()||*x<0.||*x>1.){
        return fail("invalid inherited geometry");
    }
    let opt=&manifest.optimizer;
    // A geometry version names its actual optimizer coordinate chart, not
    // just a counter. The v6 legacy importer remains readable; native v7
    // must not silently restore a legacy effective readout/input moment.
    match manifest.native_geometry_version {
        6 if opt.coordinate_system=="multimode_effective_gradient_v1"=>{},
        7|8|9 if opt.coordinate_system=="native_relation_event_direct_v2"&&manifest.operator_semantics_id.is_none()=>{},
        10 if opt.coordinate_system=="native_relation_event_direct_v2"&&manifest.operator_semantics_id.as_deref()==Some("conditional_j_flow_rank_one_cross_gram_v10")=>{},
        11 if opt.coordinate_system=="native_relation_event_direct_v2"&&manifest.operator_semantics_id.as_deref()==Some("ellipsoid_query_single_write_v11")=>{},
        12 if opt.coordinate_system=="native_relation_event_direct_v2"&&manifest.operator_semantics_id.as_deref()==Some("ellipsoid_query_information_v12")=>{},
        13 if opt.coordinate_system=="native_relation_event_direct_v2"&&manifest.operator_semantics_id.as_deref()==Some("free_relation_local_query_wide_v13")=>{},
        _=>return fail("unsupported or mismatched optimizer coordinate chart"),
    }
    if opt.coordinate_system.is_empty()||!opt.lr.is_finite()||opt.lr<=0.
        ||!opt.beta1.is_finite()||!(0. ..1.).contains(&opt.beta1)||!opt.beta2.is_finite()||!(0. ..1.).contains(&opt.beta2){
        return fail("invalid optimizer metadata");
    }
    let state_positions=match manifest.native_geometry_version{13=>644,11|12=>486,_=>480};
    if manifest.initial.shape!=[1,state_positions,2,2,2]||manifest.initial.dtype==DType::I64||manifest.initial.requires_grad{
        return fail("invalid high-order initial state shape/dtype");
    }
    if (11..=13).contains(&manifest.native_geometry_version) {
        let old=legacy_shapes();
        let query=if manifest.native_geometry_version==13{query_v13_shapes()}else{query_v11_shapes()};
        if manifest.parameters.len()!=old.len()+query.len(){return fail("V11 exact parameter count mismatch");}
        for (name,shape) in old {
            let rec=manifest.parameters.get(name).ok_or_else(||CheckpointError(format!("missing V11 inherited parameter {name}")))?;
            let dtype=if name=="physical_codec.geometry"||name=="physical_codec.version_counter"{DType::I64}else{DType::F32};
            if rec.shape!=shape||rec.dtype!=dtype||(V11_FROZEN_HISTORICAL.contains(&name)&&rec.requires_grad){return fail(format!("V11 inherited parameter shape/dtype/retired-role mismatch {name}"));}
        }
        for (name,shape) in query {
            let rec=manifest.parameters.get(name).ok_or_else(||CheckpointError(format!("missing V11 query parameter {name}")))?;
            if rec.shape!=shape||rec.dtype!=manifest.initial.dtype||!rec.requires_grad{return fail(format!("V11 query parameter shape/dtype/trainability mismatch {name}"));}
        }
    }
    let mut entries:Vec<&TensorRecord>=manifest.parameters.values().collect();
    entries.push(&manifest.initial);
    for (name,m) in &opt.moments {
        let (expected_shape,expected_dtype,split)=if name=="readout_W"||name=="input_O"{
            if manifest.native_geometry_version>=7{return fail("legacy split moment on native direct chart");}
            let code=manifest.parameters.get("code").ok_or_else(||CheckpointError("split moment requires code parameter".into()))?;
            let rec=manifest.parameters.get("rec.weight").ok_or_else(||CheckpointError("split moment requires rec.weight".into()))?;
            if code.shape.len()!=2||rec.shape.len()!=2||code.shape[1]!=rec.shape[0]+rec.shape[1] {
                return fail("effective readout/input split does not match code chart");
            }
            (vec![code.shape[0], if name=="readout_W"{rec.shape[1]}else{rec.shape[0]}],code.dtype,true)
        }else{
            let para=manifest.parameters.get(name).ok_or_else(||CheckpointError(format!("moment without parameter: {name}")))?;
            if manifest.native_geometry_version>=7&&!para.requires_grad{return fail("native optimizer moment on dormant parameter");}
            (para.shape.clone(),para.dtype,false)
        };
        if m.m.shape!=expected_shape||m.m.dtype!=expected_dtype||m.v.dtype!=expected_dtype||m.t>opt.steps
          ||m.m.requires_grad||m.v.requires_grad||expected_dtype==DType::I64||split&&!m.covariance.is_empty(){
            return fail(format!("invalid optimizer coordinates for {name}"));
        }
        if m.covariance.is_empty(){
            if m.v.shape!=m.m.shape {return fail(format!("diagonal moment shape mismatch {name}"));}
        }else{
            if !m.v.shape.is_empty()||m.covariance.len()>expected_shape.len(){return fail("invalid axis moments");}
            // Axis covariance is stored in original trailing-axis order, each currently 2x2.
            for (c,dim) in m.covariance.iter().zip(&expected_shape[expected_shape.len()-m.covariance.len()..]){
                if c.shape!=[*dim,*dim]||c.dtype!=expected_dtype||c.requires_grad{
                    return fail(format!("covariance axis mismatch {name}"));
                }
            }
        }
        entries.push(&m.m);entries.push(&m.v);entries.extend(m.covariance.iter());
    }
    if let Some(rt)=&manifest.runtime {
        if manifest.checkpoint_parent_sha256.is_none(){return fail("pristine import cannot contain runtime continuation");}
        validate_runtime_record(rt,&manifest.initial,opt.steps,&mut entries)?;
    }
    if !manifest.contexts.is_empty() {
        let main=manifest.runtime.as_ref().ok_or_else(||CheckpointError("context bank needs an explicit main context and global epoch".into()))?;
        if manifest.checkpoint_parent_sha256.is_none(){return fail("pristine import cannot contain a context bank");}
        for (id,rt) in &manifest.contexts{
            if !valid_context_id(id)||rt.epoch!=main.epoch{return fail("invalid context ID or unsynchronized shared epoch");}
            validate_runtime_record(rt,&manifest.initial,opt.steps,&mut entries)?;
        }
    }
    // All records have a disjoint, contiguous byte interval. Check every
    // tensor independently, not merely the global file checksum.
    entries.sort_by_key(|x|x.offset);
    let mut end=0u64;
    for rec in entries{
        if rec.offset!=end{return fail("overlapping or unreferenced tensor bytes");}
        tensor_bytes(rec,payload)?;
        end=end.checked_add(rec.nbytes).ok_or_else(||CheckpointError("payload offset overflow".into()))?;
    }
    if end!=manifest.payload_nbytes{return fail("unreferenced bytes at end of payload");}
    // The exact source generation, not a later explicitly parented one.
    if manifest.checkpoint_parent_sha256.is_none(){
        let expected=legacy_shapes();
        if manifest.native_geometry_version!=6 || opt.coordinate_system!="multimode_effective_gradient_v1"
            ||opt.steps!=189||opt.moments.len()!=52||manifest.parameters.len()!=expected.len(){
            return fail("original import is not exact 09g schema");
        }
        let nontrainable=["state_scale","eye_basis","tensor_unit","physical_codec.geometry","physical_codec.version_counter","physical_codec.eta_d","physical_codec.eta_cross"];
        let actual_moments = [
            "duration","visual_residual","action_delta","evidence_step","sensor.weight","read_norm.weight","read_norm.bias",
            "condition_input.weight","condition_state.weight","condition_out.weight","extra_language.weight","world_intent_bias",
            "tensor_feedback","tensor_eye_input","tensor_eye_feedback","tensor_eye_output","tensor_target","tensor_phase",
            "tensor_brain_read","tensor_expression_effect","expression_effect_bias","tensor_world_intent","brain_motor",
            "brain_motor_bias","brain_risk","brain_risk_bias","rec.weight","rec.bias","feedback_gate.weight","feedback_gate.bias",
            "extra_transfer.weight","future_readout.weight","future_readout.bias","position_effect.weight",
            "observation_action.weight","observation_action.bias","observation_moment.weight","observation_phase_step.weight",
            "observation_phase_step.bias","observation_phase_feedback.weight","brain_write.weight","brain_write.bias",
            "intent_drive.weight","physical_codec.eta_c","physical_codec.eta_amplitude","brain_duration.weight","brain_duration.bias",
            "eye_decay.weight","eye_decay.bias","motor_return.weight","tensor_exposure.weight","tensor_exposure.bias",
        ];
        if actual_moments.len()!=opt.moments.len() || actual_moments.iter().any(|name| !opt.moments.contains_key(*name)){
            return fail("09g optimizer name set mismatch");
        }
        for (name,shape) in expected{
            let rec=manifest.parameters.get(name).ok_or_else(||CheckpointError(format!("missing 09g tensor {name}")))?;
            let dtype=if name=="physical_codec.geometry"||name=="physical_codec.version_counter"{DType::I64}else{DType::F32};
            if rec.shape!=shape||rec.dtype!=dtype||rec.requires_grad==nontrainable.contains(&name){
                return fail(format!("09g schema mismatch {name}"));
            }
        }
    }
    Ok(())
}

/// Runtime provenance must be append-only across actual generations. Hashes
/// cover sent waveform bytes (the parent payload itself is independently
/// validated), so no checkpoint can retract or rewrite a physical ACK.
fn validate_runtime_continuation(p:&RuntimeRecord,c:&RuntimeRecord,delta_steps:u64)->Result<()> {
        if c.clocks.external<p.clocks.external||c.clocks.internal<p.clocks.internal||c.clocks.eye<p.clocks.eye
            ||c.clocks.output_pairs<p.clocks.output_pairs||c.clocks.output_time<p.clocks.output_time
            ||c.next_id<p.next_id||c.epoch<p.epoch||c.next_input_pair<p.next_input_pair||c.next_event_seq<p.next_event_seq
            ||(c.next_event_seq==p.next_event_seq&&c.history_sha256!=p.history_sha256)
            ||(c.next_event_seq>p.next_event_seq&&c.history_sha256==p.history_sha256){
            return fail("runtime causal cursor/history regressed");
        }
        // Across a persisted session every accepted learning step must
        // advance runtime's epoch and event cursor. A save boundary cannot
        // manufacture a training step or silently reset its event lineage.
        let delta_epoch=c.epoch-p.epoch;
        if delta_steps!=delta_epoch||(delta_steps>0&&c.next_event_seq<=p.next_event_seq){
            return fail("optimizer steps and actual runtime learning events disagree");
        }
        if c.sent.len()<p.sent.len()||p.sent.iter().zip(&c.sent).any(|(a,b)|{
            a.action!=b.action||a.offset!=b.offset||a.version!=b.version
                ||a.carrier.dtype!=b.carrier.dtype||a.carrier.shape!=b.carrier.shape
                ||a.carrier.nbytes!=b.carrier.nbytes||a.carrier.sha256!=b.carrier.sha256
        }){
            return fail("cannot retract or rewrite actual sent waveform history");
        }
        if p.closed_actual_ids.iter().any(|id|c.closed_actual_ids.binary_search(id).is_err()){
            return fail("cannot discard closed actual-action provenance");
        }
    Ok(())
}
fn validate_continuation(parent:&Manifest,child:&Manifest)->Result<()> {
    // The actual v8 parent composes the explicit v9 role migration and v10 full reset in a single transaction.
    let composed=matches!((parent.native_geometry_version,child.native_geometry_version),(8,10)|(8,11));
    if child.native_geometry_version<parent.native_geometry_version||(!composed&&child.native_geometry_version>parent.native_geometry_version+1){
        return fail("native optimizer coordinate geometry must explicitly continue or migrate once");
    }
    if child.optimizer.steps<parent.optimizer.steps{
        return fail("optimizer step cursor regressed");
    }
    if child.source_originals.len()!=parent.source_originals.len()
        ||parent.source_originals.iter().any(|(k,p)|child.source_originals.get(k).is_none_or(|c|c.sha256!=p.sha256||c.nbytes!=p.nbytes)){
        return fail("source checkpoint provenance changed");
    }
    if child.optimizer.steps>parent.optimizer.steps&&child.runtime.is_none(){
        return fail("learning continuation must preserve live runtime state");
    }
    let delta_steps=child.optimizer.steps-parent.optimizer.steps;
    if let Some(p)=&parent.runtime{
        let c=child.runtime.as_ref().ok_or_else(||CheckpointError("cannot discard earlier runtime continuation".into()))?;
        validate_runtime_continuation(p,c,delta_steps)?;
    }
    for (id,p) in &parent.contexts {
        let c=child.contexts.get(id).ok_or_else(||CheckpointError(format!("cannot discard independent context {id}")))?;
        validate_runtime_continuation(p,c,delta_steps)?;
    }
    Ok(())
}
/// Verify the inherited 480-coordinate prefix against the parent tensor
/// digest (not a rounded floating comparison). A pure migration may append
/// h but cannot erase or alter the existing eye/brain state.
fn validate_v11_migration(parent:&Manifest,child:&Manifest,payload:&[u8])->Result<()> {
    if parent.native_geometry_version>=11||child.native_geometry_version!=11{return Ok(());}
    let prefix=|p:&TensorRecord,c:&TensorRecord|->Result<()>{
        let bytes=tensor_bytes(c,payload)?;
        if p.dtype!=c.dtype || bytes.len()<p.nbytes as usize
            ||sha(&bytes[..p.nbytes as usize])!=p.sha256{return fail("V11 migration altered inherited relation state");}
        Ok(())
    };
    prefix(&parent.initial,&child.initial)?;
    // Check the old live state exactly when the transition is migration
    // only. Actual subsequent events may legitimately update it.
    if parent.optimizer.steps==child.optimizer.steps {
        for (name,p) in &parent.parameters{
            let c=child.parameters.get(name).ok_or_else(||CheckpointError(format!("V11 migration lost inherited parameter {name}")))?;
            // A composed pre-v10 migration explicitly transforms these two
            // control-row coordinates in the v10 chart. No other inherited
            // parameter is allowed to change without an actual learning step.
            let composed_control_row=parent.native_geometry_version<10
                &&matches!(name.as_str(),"tensor_expression_effect"|"expression_effect_bias");
            if p.sha256!=c.sha256&&!composed_control_row{return fail(format!("V11 migration changed inherited parameter {name}"));}
        }
        if !child.optimizer.moments.is_empty(){return fail("V11 migration must reset changed-action learning moments");}
        if let (Some(p),Some(c))=(&parent.runtime,&child.runtime){
            if p.next_event_seq==c.next_event_seq {prefix(&p.working,&c.working)?;prefix(&p.persistent,&c.persistent)?;}
        }
        for (id,p) in &parent.contexts {
            if let Some(c)=child.contexts.get(id) {
                if p.next_event_seq==c.next_event_seq {prefix(&p.working,&c.working)?;prefix(&p.persistent,&c.persistent)?;}
            }
        }
    }
    Ok(())
}
/// V12 retains the same physical storage and migrates only explicit
/// observation coordinate units. A migration-only generation may not
/// mutate the acquired states, other weights, or historical receipts.
fn validate_v12_migration(parent:&Manifest,child:&Manifest)->Result<()> {
    if child.native_geometry_version!=12||parent.native_geometry_version==12{return Ok(());}
    if parent.native_geometry_version!=11{return fail("V12 requires explicit V11 parent");}
    if parent.initial.sha256!=child.initial.sha256{return fail("V12 changed initial state");}
    if parent.optimizer.steps==child.optimizer.steps {
        for (name,p) in &parent.parameters {
            let c=child.parameters.get(name).ok_or_else(||CheckpointError(format!("V12 migration lost parameter {name}")))?;
            let coordinate=matches!(name.as_str(),"observation_action.weight"|"observation_action.bias");
            if p.sha256!=c.sha256&&!coordinate{return fail(format!("V12 migration changed inherited parameter {name}"));}
        }
        if !child.optimizer.moments.is_empty(){return fail("V12 migration must reset changed-action learning moments");}
        let verify_state=|p:&RuntimeRecord,c:&RuntimeRecord|->Result<()>{
            if p.next_event_seq==c.next_event_seq&&(p.working.sha256!=c.working.sha256||p.persistent.sha256!=c.persistent.sha256){return fail("V12 migration altered acquired state");}
            Ok(())
        };
        if let (Some(p),Some(c))=(&parent.runtime,&child.runtime){verify_state(p,c)?;}
        for (id,p) in &parent.contexts{if let Some(c)=child.contexts.get(id){verify_state(p,c)?;}}
    }
    Ok(())
}
/// Extract old query coordinates in old row-major order, so that the
/// digest detects even a one-bit alteration in any retained subblock.
fn v13_old_query_bytes(name:&str,old:&TensorRecord,new:&TensorRecord,payload:&[u8])->Result<Vec<u8>>{
    let bytes=tensor_bytes(new,payload)?;
    if old.dtype!=new.dtype{return fail("V13 query migration dtype changed");}
    let width=old.dtype.size();
    let mut restored=Vec::with_capacity(old.nbytes as usize);
    let mut append=|idx:usize|->Result<()> {
        let start=idx.checked_mul(width).ok_or_else(||CheckpointError("query index overflow".into()))?;
        restored.extend_from_slice(bytes.get(start..start+width).ok_or_else(||CheckpointError("query index outside payload".into()))?);
        Ok(())
    };
    match name {
        "query_K"=>{for i in 0..96{for j in 0..48{append(i*1312+j)?;}}},
        "query_A"|"query_C"=>{for i in 0..48{for j in 0..48{append(i*1312+j)?;}}},
        "query_B"|"query_D"=>{for i in 0..48*90{append(i)?;}},
        "query_a"=>{for i in 0..48{append(i)?;}},
        "query_V1"|"query_V2"|"query_V3"|"query_w"=>{
            for i in 0..old.shape[0] as usize{
                for j in 0..187 {
                    let k=match j{0..=47=>j,48..=137=>1312+j-48,138..=185=>1402+j-138,_=>2714};
                    append(i*2715+k)?;
                }
            }
        }
        _=>return fail("unknown V13 query parameter"),
    }
    Ok(restored)
}
/// Independently recompute the disclosed chart lift for validation from
/// the exact original bytes. It is not an alternate model execution path.
fn lift_v12_relation(h:&Tensor)->Result<Tensor>{
    let mut blocks=vec![h.narrow(1,0,120)];
    for (start,rows) in [(120,20),(280,20),(440,5)]{
        let x=h.narrow(1,start,rows*8).reshape([-1,rows,8,2,2,2]).permute([0,1,3,2,4,5]).reshape([-1,rows*2,32]).to_kind(Kind::Double);
        let gram=Tensor::eye(32,(Kind::Double,Device::Cpu))-x.transpose(-1,-2).matmul(&x);
        let (e,v)=gram.linalg_eigh("L");
        if e.le(0.).any().int64_value(&[])!=0{return fail("V12 state has no strictly admissible free chart");}
        let w=x.matmul(&((&v*e.rsqrt().unsqueeze(-2)).matmul(&v.transpose(-1,-2)))).to_kind(h.kind());
        blocks.push(w.reshape([-1,rows,2,8,2,2]).permute([0,1,3,2,4,5]).reshape([-1,rows*8,2,2,2]));
    }
    blocks.push(h.narrow(1,480,6));
    Ok(Tensor::cat(&blocks,1))
}
/// Capacity migration is its own quiescent generation, not a learning
/// event and not an opportunity to rewrite old state or physical history.
fn validate_v13_migration(parent:&Manifest,child:&Manifest,parent_payload:&[u8],payload:&[u8])->Result<()> {
    if child.native_geometry_version!=13||parent.native_geometry_version==13{return Ok(());}
    if parent.native_geometry_version!=12{return fail("V13 requires explicit V12 parent");}
    if child.optimizer.steps!=parent.optimizer.steps||!child.optimizer.moments.is_empty(){return fail("V13 capacity migration must retain step cursor and reset changed mixed moments");}
    let same_prefix=|p:&TensorRecord,c:&TensorRecord|->Result<()>{
        let old=tensor_bytes(p,parent_payload)?;let new=tensor_bytes(c,payload)?;
        let w=p.dtype.size();
        if p.dtype!=c.dtype||old[..120*8*w]!=new[..120*8*w]
            ||old[480*8*w..486*8*w]!=new[480*8*w..486*8*w]{
            return fail("V13 changed acquired eye/query state bytes");
        }
        let old=decode_tensor(p,parent_payload,Device::Cpu)?;
        let new=decode_tensor(c,payload,Device::Cpu)?;
        let expected=lift_v12_relation(&old)?;
        let exact=expected.narrow(1,120,360).to_kind(Kind::Double);
        let actual=new.narrow(1,120,360).to_kind(Kind::Double);
        let error=(&actual-&exact).abs().max().double_value(&[]);
        let scale=exact.abs().max().double_value(&[]);
        if !error.is_finite()||error>1e-5*(1.+scale){return fail("V13 relation does not match the prescribed free-coordinate lift");}
        Ok(())
    };
    same_prefix(&parent.initial,&child.initial)?;
    let k=child.parameters.get("query_k").ok_or_else(||CheckpointError("missing V13 local query bias".into()))?;
    let zero=decode_tensor(k,payload,Device::Cpu)?.abs().max().double_value(&[]);
    if zero!=0.{return fail("V13 query_k initial value must be zero");}
    let query=query_v11_shapes();
    for (name,p) in &parent.parameters {
        let c=child.parameters.get(name).ok_or_else(||CheckpointError(format!("V13 migration lost parameter {name}")))?;
        if query.contains_key(name.as_str()){
            if sha(&v13_old_query_bytes(name,p,c,payload)?)!=p.sha256{return fail(format!("V13 changed retained query block {name}"));}
        }else if p.sha256!=c.sha256||p.requires_grad!=c.requires_grad{return fail(format!("V13 changed inherited parameter {name}"));}
    }
    let same_context=|p:&RuntimeRecord,c:&RuntimeRecord|->Result<()>{
        if p.next_event_seq!=c.next_event_seq||p.next_id!=c.next_id||p.next_input_pair!=c.next_input_pair
            ||p.clocks!=c.clocks||p.closed_actual_ids!=c.closed_actual_ids||p.sent.len()!=c.sent.len(){return fail("V13 migration changes actual events");}
        same_prefix(&p.working,&c.working)?;same_prefix(&p.persistent,&c.persistent)?;
        Ok(())
    };
    if let (Some(p),Some(c))=(&parent.runtime,&child.runtime){same_context(p,c)?;}
    if parent.contexts.len()!=child.contexts.len(){return fail("V13 capacity migration changed context bank");}
    for (id,p) in &parent.contexts{if let Some(c)=child.contexts.get(id){same_context(p,c)?;}}
    Ok(())
}
fn read_manifest_payload(path:&Path)->Result<(Manifest,Vec<u8>,String)>{
    let raw=fs::read(path.join("manifest.json"))?;
    let manifest:Manifest=serde_json::from_slice(&raw)?;
    let payload=fs::read(path.join("tensors.bin"))?;
    validate(&manifest,&payload)?;
    Ok((manifest,payload,sha(&raw)))
}
fn decode_runtime(r:&RuntimeRecord,payload:&[u8],device:Device)->Result<RuntimeState>{
        let sent=r.sent.iter().map(|s|->Result<SentState>{Ok(SentState{
            action:s.action,offset:s.offset,version:s.version,carrier:decode_tensor(&s.carrier,payload,device)?})})
            .collect::<Result<Vec<_>>>()?;
        Ok(RuntimeState{working:decode_tensor(&r.working,payload,device)?,
            persistent:decode_tensor(&r.persistent,payload,device)?,clocks:r.clocks,next_id:r.next_id,
            epoch:r.epoch,next_input_pair:r.next_input_pair,next_event_seq:r.next_event_seq,
            history_sha256:r.history_sha256.clone(),sent,closed_actual_ids:r.closed_actual_ids.clone()})
}
pub fn load_checkpoint(path:&Path,device:Device)->Result<Checkpoint>{
    let(manifest,payload,loaded_manifest_sha256)=read_manifest_payload(path)?;
    let mut parameters=BTreeMap::new();
    for (name,rec) in &manifest.parameters{parameters.insert(name.clone(),decode_tensor(rec,&payload,device)?);}
    let initial=decode_tensor(&manifest.initial,&payload,device)?;
    let o=&manifest.optimizer;
    let mut moments=BTreeMap::new();
    for (n,m) in &o.moments{
        moments.insert(n.clone(),Moment{
            m:decode_tensor(&m.m,&payload,device)?,v:decode_tensor(&m.v,&payload,device)?,
            covariance:m.covariance.iter().map(|c|decode_tensor(c,&payload,device)).collect::<Result<_>>()?,t:m.t});
    }
    let optimizer=OptimizerState{coordinate_system:o.coordinate_system.clone(),native_geometry_version:o.native_geometry_version,
        lr:o.lr,beta1:o.beta1,beta2:o.beta2,steps:o.steps,moments};
    let runtime=manifest.runtime.as_ref().map(|r|decode_runtime(r,&payload,device)).transpose()?;
    let contexts=manifest.contexts.iter().map(|(id,r)|Ok((id.clone(),decode_runtime(r,&payload,device)?))).collect::<Result<BTreeMap<_,_>>>()?;
    let source_v12_payload=if manifest.native_geometry_version==12{payload}else{Vec::new()};
    Ok(Checkpoint{parameters,initial,optimizer,runtime,contexts,manifest,loaded_manifest_sha256,source_v12_payload})
}

fn tmp_suffix()->String{
    let t=SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    format!("{}-{t}-{}",std::process::id(),NONCE.fetch_add(1,Ordering::Relaxed))
}
fn sync_file(path:&Path,bytes:&[u8])->Result<()>{
    let mut out=OpenOptions::new().write(true).create_new(true).open(path)?;
    out.write_all(bytes)?;out.sync_all()?;Ok(())
}

fn encode_runtime(r:&RuntimeState,payload:&mut Vec<u8>)->Result<RuntimeRecord>{
        let working=encode_tensor(&r.working,payload,false)?;
        let persistent=encode_tensor(&r.persistent,payload,false)?;
        let sent=r.sent.iter().map(|s|->Result<SentRecord>{Ok(SentRecord{
            action:s.action,offset:s.offset,version:s.version,carrier:encode_tensor(&s.carrier,payload,false)?})})
            .collect::<Result<Vec<_>>>()?;
        Ok(RuntimeRecord{working,persistent,clocks:r.clocks,next_id:r.next_id,epoch:r.epoch,
            next_input_pair:r.next_input_pair,next_event_seq:r.next_event_seq,
            history_sha256:r.history_sha256.clone(),sent,closed_actual_ids:r.closed_actual_ids.clone()})
}
pub fn save_checkpoint(checkpoint:&Checkpoint,destination:&Path)->Result<Manifest>{
    // An existing generation is immutable. Store and manifest are written
    // together into a unique sibling directory and published by rename.
    if destination.exists(){return fail("checkpoint generation already exists");}
    if !is_hash(&checkpoint.loaded_manifest_sha256){return fail("missing actual parent manifest hash");}
    let parent=destination.parent().ok_or_else(||CheckpointError("checkpoint destination has no parent".into()))?;
    fs::create_dir_all(parent)?;
    let mut payload=Vec::new();
    let mut parameters=BTreeMap::new();
    for (name,t) in &checkpoint.parameters {
        parameters.insert(name.clone(),encode_tensor(t,&mut payload,t.requires_grad())?);
    }
    let initial=encode_tensor(&checkpoint.initial,&mut payload,false)?;
    let o=&checkpoint.optimizer;
    let mut moments=BTreeMap::new();
    for (name,m) in &o.moments {
        moments.insert(name.clone(),MomentRecord{
            m:encode_tensor(&m.m,&mut payload,false)?,v:encode_tensor(&m.v,&mut payload,false)?,
            covariance:m.covariance.iter().map(|c|encode_tensor(c,&mut payload,false)).collect::<Result<_>>()?,t:m.t});
    }
    let runtime=checkpoint.runtime.as_ref().map(|r|encode_runtime(r,&mut payload)).transpose()?;
    let contexts=checkpoint.contexts.iter().map(|(id,r)|Ok((id.clone(),encode_runtime(r,&mut payload)?))).collect::<Result<BTreeMap<_,_>>>()?;
    let manifest=Manifest{
        schema_id:SCHEMA.into(),native_geometry_version:o.native_geometry_version,
        operator_semantics_id:match o.native_geometry_version{
            10=>Some("conditional_j_flow_rank_one_cross_gram_v10".into()),
            11=>Some("ellipsoid_query_single_write_v11".into()),
            12=>Some("ellipsoid_query_information_v12".into()),
            13=>Some("free_relation_local_query_wide_v13".into()),
            _=>None},
        checkpoint_parent_sha256:Some(checkpoint.loaded_manifest_sha256.clone()),
        source_originals:checkpoint.manifest.source_originals.clone(),
        legacy_geometry:checkpoint.manifest.legacy_geometry.clone(),
        payload_sha256:sha(&payload),payload_nbytes:payload.len() as u64,parameters,initial,
        runtime,contexts,
        optimizer:OptimizerRecord{coordinate_system:o.coordinate_system.clone(),native_geometry_version:o.native_geometry_version,
            lr:o.lr,beta1:o.beta1,beta2:o.beta2,steps:o.steps,moments},
    };
    validate(&manifest,&payload)?;
    validate_continuation(&checkpoint.manifest,&manifest)?;
    validate_v11_migration(&checkpoint.manifest,&manifest,&payload)?;
    validate_v12_migration(&checkpoint.manifest,&manifest)?;
    validate_v13_migration(&checkpoint.manifest,&manifest,&checkpoint.source_v12_payload,&payload)?;
    let temp=parent.join(format!(".native-checkpoint-tmp-{}",tmp_suffix()));
    fs::create_dir(&temp)?;
    let result=(||->Result<()>{
        sync_file(&temp.join("tensors.bin"),&payload)?;
        let raw=serde_json::to_vec_pretty(&manifest)?;
        sync_file(&temp.join("manifest.json"),&raw)?;
        // Verify the staged files, not just the buffers, before publication.
        let (_,_,_)=read_manifest_payload(&temp)?;
        if destination.exists(){return fail("checkpoint generation already exists");}
        fs::rename(&temp,destination)?;
        Ok(())
    })();
    // Do not recursively remove a computed path. Only our own newly created
    // exact files, then this verified empty directory, may be cleaned up.
    if result.is_err() && temp.exists() {
        let _=fs::remove_file(temp.join("manifest.json"));
        let _=fs::remove_file(temp.join("tensors.bin"));
        let _=fs::remove_dir(&temp);
    }
    result?;
    Ok(manifest)
}
fn valid_generation(g:&str)->bool{
    // One ordinary relative directory name, not a traversal or Windows
    // rooted/prefixed path. No arbitrary old checkpoint fallback.
    let mut c=Path::new(g).components();
    matches!(c.next(),Some(Component::Normal(_)))&&c.next().is_none()
        &&g!="current.json"&&g!="native29_current.json"&&!g.contains(['/', '\\', ':'])&&!g.starts_with('.')
}
fn active_generation(root:&Path,g:&str)->Result<PathBuf>{
    if !valid_generation(g){return fail("invalid active generation directory");}
    let base=root.canonicalize()?;
    let target=base.join(g).canonicalize()?;
    if target.parent()!=Some(base.as_path()) {return fail("active generation escapes model root");}
    Ok(target)
}
/// Explicit pointer promotion. Never invoked by import or restore. The caller
/// must have separately satisfied capability/acceptance policy.
pub fn commit_active(root:&Path,generation:&str)->Result<()>{
    let target=active_generation(root,generation)?;
    let (man,payload,manifest_sha256)=read_manifest_payload(&target)?;
    let path=root.join("native29_current.json");
    // A continuation may only replace the actual current parent.
    if path.exists(){
        let previous:ActivePointer=serde_json::from_slice(&fs::read(&path)?)?;
        if previous.schema_id!=ACTIVE_SCHEMA{return fail("wrong existing active-pointer schema");}
        let prev_target=active_generation(root,&previous.generation)?;
        let (prev,prev_payload,actual_parent_sha)=read_manifest_payload(&prev_target)?;
        if actual_parent_sha!=previous.manifest_sha256||prev.native_geometry_version!=previous.native_geometry_version
            ||prev.optimizer.coordinate_system!=previous.optimizer_coordinate_system||prev.optimizer.steps!=previous.steps{
            return fail("current parent pointer/checkpoint disagreement");
        }
        if man.checkpoint_parent_sha256.as_ref()!=Some(&previous.manifest_sha256)
            ||man.optimizer.steps<previous.steps{
            return fail("new checkpoint is not an explicit continuation of current generation");
        }
        validate_continuation(&prev,&man)?;
        validate_v11_migration(&prev,&man,&payload)?;
        validate_v12_migration(&prev,&man)?;
        validate_v13_migration(&prev,&man,&prev_payload,&payload)?;
    }
    let ptr=ActivePointer{schema_id:ACTIVE_SCHEMA.into(),generation:generation.into(),manifest_sha256,
        native_geometry_version:man.native_geometry_version,optimizer_coordinate_system:man.optimizer.coordinate_system,
        steps:man.optimizer.steps};
    let temp=root.join(format!(".native-active-tmp-{}",tmp_suffix()));
    sync_file(&temp,&serde_json::to_vec_pretty(&ptr)?)?;
    let write=fs::rename(&temp,&path);
    if write.is_err(){let _=fs::remove_file(&temp);}
    write?;
    Ok(())
}
pub fn load_active_checkpoint(root:&Path,device:Device)->Result<Checkpoint>{
    let ptr:ActivePointer=serde_json::from_slice(&fs::read(root.join("native29_current.json"))?)?;
    if ptr.schema_id!=ACTIVE_SCHEMA||!is_hash(&ptr.manifest_sha256){return fail("invalid active pointer");}
    let target=active_generation(root,&ptr.generation)?;
    let cp=load_checkpoint(&target,device)?;
    if ptr.manifest_sha256!=cp.loaded_manifest_sha256||ptr.native_geometry_version!=cp.optimizer.native_geometry_version
        ||ptr.optimizer_coordinate_system!=cp.optimizer.coordinate_system||ptr.steps!=cp.optimizer.steps{
        return fail("active pointer/checkpoint disagreement");
    }
    Ok(cp)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn byte_encoding_scalar_negative_zero_and_shape(){
        let val=Tensor::from_slice(&[-0.0f32,1.25]).reshape([1,2]).set_requires_grad(true);
        let mut bytes=Vec::new();
        let rec=encode_tensor(&val,&mut bytes,true).unwrap();
        assert_eq!(bytes[..4],(-0.0f32).to_le_bytes());
        let out=decode_tensor(&rec,&bytes,Device::Cpu).unwrap();
        assert_eq!(rec.shape,vec![1,2]);assert!(out.requires_grad());
        let mut back=Vec::new();encode_tensor(&out,&mut back,true).unwrap();assert_eq!(bytes,back);
        let mut bad=bytes;bad[0]^=1;assert!(decode_tensor(&rec,&bad,Device::Cpu).is_err());
        let scalar=Tensor::from(189i64);let mut raw=Vec::new();let s=encode_tensor(&scalar,&mut raw,false).unwrap();
        assert!(s.shape.is_empty());assert_eq!(decode_tensor(&s,&raw,Device::Cpu).unwrap().int64_value(&[]),189);
    }
    #[test]
    fn reject_path_traversal_and_legacy_shape_set(){
        assert_eq!(legacy_shapes().len(),68);
        for invalid in ["","../tmp","..","C:\\tmp","a\\b","a/b","current.json","."]{assert!(!valid_generation(invalid));}
        assert!(valid_generation("native29-import"));
    }
    // Actual checkpoint integrity/roundtrip check is opt-in so CI neither
    // depends on nor publishes private user weights.
    #[test]
    fn actual_import_roundtrip(){
        let Some(path)=std::env::var_os("UNDEFINED_29_IMPORT")else{return;};
        let path=PathBuf::from(path);
        let cp=load_checkpoint(&path,Device::Cpu).unwrap();
        assert_eq!(cp.parameters.len(),68);assert_eq!(cp.optimizer.moments.len(),52);
        assert_eq!(cp.optimizer.steps,189);assert_eq!(cp.initial.size(),[1,480,2,2,2]);
        // Check bitwise Rust serialization of every imported tensor.
        let payload=fs::read(path.join("tensors.bin")).unwrap();
        let verify=|t:&Tensor,r:&TensorRecord|{
            let mut v=Vec::new();let x=encode_tensor(t,&mut v,r.requires_grad).unwrap();
            assert_eq!(x.shape,r.shape);assert_eq!(x.dtype,r.dtype);
            assert_eq!(v,tensor_bytes(r,&payload).unwrap());
        };
        for (n,t) in &cp.parameters{verify(t,&cp.manifest.parameters[n]);}
        verify(&cp.initial,&cp.manifest.initial);
        for (n,m) in &cp.optimizer.moments{
            let o=&cp.manifest.optimizer.moments[n];verify(&m.m,&o.m);verify(&m.v,&o.v);
            assert_eq!(m.covariance.len(),o.covariance.len());
            for (x,r) in m.covariance.iter().zip(&o.covariance){verify(x,r);}
            assert_eq!(m.t,o.t);
        }
    }
    #[test]
    fn actual_atomic_generation_and_pointer_recovery(){
        let Some(path)=std::env::var_os("UNDEFINED_29_IMPORT")else{return;};
        let path=PathBuf::from(path);
        let cp=load_checkpoint(&path,Device::Cpu).unwrap();
        // Private test scratch is not the real active root or pointer.
        let root=path.parent().unwrap().join(format!(".native29-checkpoint-test-{}",tmp_suffix()));
        fs::create_dir(&root).unwrap();
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let g1=root.join("generation-1");
            let man=save_checkpoint(&cp,&g1).unwrap();
            assert_eq!(man.checkpoint_parent_sha256.as_deref(),Some(cp.loaded_manifest_sha256.as_str()));
            assert!(save_checkpoint(&cp,&g1).is_err());
            assert!(!root.join("native29_current.json").exists());
            commit_active(&root,"generation-1").unwrap();
            let current=load_active_checkpoint(&root,Device::Cpu).unwrap();
            assert_eq!(current.optimizer.steps,189);
            assert_eq!(current.manifest.payload_sha256,cp.manifest.payload_sha256);
            let g2=root.join("generation-2");
            save_checkpoint(&current,&g2).unwrap();
            commit_active(&root,"generation-2").unwrap();
            assert!(commit_active(&root,"generation-1").is_err());
            let restored=load_active_checkpoint(&root,Device::Cpu).unwrap();
            assert_eq!(restored.manifest.payload_sha256,cp.manifest.payload_sha256);
            assert_eq!(restored.optimizer.moments.len(),52);
            // Deliberately corrupt only a temporary child, verify refusal.
            let p=g2.join("tensors.bin");
            let mut damaged=fs::read(&p).unwrap();damaged[0]^=1;fs::write(&p,damaged).unwrap();
            assert!(load_active_checkpoint(&root,Device::Cpu).is_err());
        }));
        for name in ["generation-1","generation-2"]{
            let dir=root.join(name);let _=fs::remove_file(dir.join("manifest.json"));let _=fs::remove_file(dir.join("tensors.bin"));let _=fs::remove_dir(dir);
        }
        let _=fs::remove_file(root.join("native29_current.json"));let _=fs::remove_dir(&root);
        if let Err(e)=result{std::panic::resume_unwind(e);}
    }
    #[test]
    fn actual_import_plus_runtime_state_roundtrip() {
        let Some(path)=std::env::var_os("UNDEFINED_29_IMPORT")else{return;};
        let path=PathBuf::from(path);
        let mut cp=load_checkpoint(&path,Device::Cpu).unwrap();
        assert!(cp.runtime.is_none());
        let initial=cp.initial.copy();
        let persistent=initial.copy();
        // State/clock serialization fixture only, not a learned task or
        // evidence that actual behavior succeeded.
        let working=&initial+0.0000001;
        let sent=Tensor::from_slice(&[0.25f32,-0.125,0.375,0.5]).reshape([2,2]);
        let clocks=RuntimeClocks{external:4.,internal:3.5,eye:2.25,output_pairs:2,output_time:0.1};
        let hash=sha(b"checkpoint runtime continuation serialization fixture");
        cp.runtime=Some(RuntimeState{working:working.copy(),persistent:persistent.copy(),clocks,
            next_id:14,epoch:1,next_input_pair:17,next_event_seq:11,history_sha256:hash.clone(),
            sent:vec![SentState{action:8,offset:0,version:5,carrier:sent.copy()}],closed_actual_ids:vec![8,12]});
        let root=path.parent().unwrap().join(format!(".native29-runtime-test-{}",tmp_suffix()));
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let g=root.join("valid");
            save_checkpoint(&cp,&g).unwrap();
            let restored=load_checkpoint(&g,Device::Cpu).unwrap();
            let rt=restored.runtime.unwrap();
            assert!(restored.initial.equal(&initial));assert!(rt.working.equal(&working));
            assert!(rt.persistent.equal(&persistent));assert!(!rt.working.equal(&rt.persistent));
            assert_eq!(rt.clocks,clocks);
            assert_eq!((rt.next_id,rt.epoch,rt.next_input_pair,rt.next_event_seq),(14,1,17,11));
            assert_eq!(rt.history_sha256,hash);
            assert_eq!(rt.closed_actual_ids,vec![8,12]);
            assert_eq!(rt.sent.len(),1);assert_eq!(rt.sent[0].action,8);assert_eq!(rt.sent[0].offset,0);
            assert_eq!(rt.sent[0].version,5);assert!(rt.sent[0].carrier.equal(&sent));
            assert_eq!(restored.optimizer.steps,189);
            // A new child cannot modify acknowledged waveform bytes, even
            // with a perfectly valid global payload and per-tensor hashes.
            let mut continuation=load_checkpoint(&g,Device::Cpu).unwrap();
            continuation.runtime.as_mut().unwrap().sent[0].carrier=&sent+0.01;
            assert!(save_checkpoint(&continuation,&root.join("rewritten")).is_err());
            continuation.runtime=None;
            assert!(save_checkpoint(&continuation,&root.join("dropped")).is_err());
            // The synthetic bad generation is refused before it is written.
            cp.runtime.as_mut().unwrap().sent[0].offset=1;
            assert!(save_checkpoint(&cp,&root.join("bad")).is_err());
            assert!(!root.join("bad").exists());
        }));
        let dir=root.join("valid");let _=fs::remove_file(dir.join("manifest.json"));
        let _=fs::remove_file(dir.join("tensors.bin"));let _=fs::remove_dir(dir);let _=fs::remove_dir(&root);
        if let Err(e)=result{std::panic::resume_unwind(e);}
    }
    // The actual old lesson remains immutable and strictly loadable. This is
    // a storage/coordinate migration check, never a training experiment.
    #[test]
    fn actual_v7_209_backward_compatible_and_v8_schema() {
        let Some(path)=std::env::var_os("UNDEFINED_30_ORIGIN")else{return;};
        let path=PathBuf::from(path);
        let mut cp=load_checkpoint(&path,Device::Cpu).unwrap();
        assert_eq!(cp.loaded_manifest_sha256,"82ad47f4e54010f5e375a5fb4f0a39f3101729c85ad7ef5bdac2f5721455caeb");
        assert_eq!(cp.manifest.payload_sha256,"75e018b01050b276c7f50fe01aedf147db39acf292c4749271fd5d4c132d6ef0");
        assert_eq!(cp.parameters.len(),68);assert_eq!(cp.optimizer.moments.len(),48);
        assert_eq!(cp.optimizer.steps,209);assert_eq!(cp.optimizer.native_geometry_version,7);
        assert_eq!(cp.optimizer.coordinate_system,"native_relation_event_direct_v2");
        let payload=fs::read(path.join("tensors.bin")).unwrap();
        let verify=|t:&Tensor,r:&TensorRecord|{
            let mut bytes=Vec::new();let rec=encode_tensor(t,&mut bytes,r.requires_grad).unwrap();
            assert_eq!(rec.sha256,r.sha256);assert_eq!(bytes,tensor_bytes(r,&payload).unwrap());
        };
        for (n,t) in &cp.parameters{verify(t,&cp.manifest.parameters[n]);}
        verify(&cp.initial,&cp.manifest.initial);
        for (n,m) in &cp.optimizer.moments{
            let rec=&cp.manifest.optimizer.moments[n];verify(&m.m,&rec.m);verify(&m.v,&rec.v);
            for (c,x) in m.covariance.iter().zip(&rec.covariance){verify(c,x);}
        }
        let r=cp.runtime.as_ref().unwrap();let rec=cp.manifest.runtime.as_ref().unwrap();
        assert_eq!(r.epoch,20);assert_eq!(r.next_event_seq,387);assert_eq!(r.clocks.output_pairs,38);
        assert_eq!(r.sent.len(),10);assert_eq!(r.closed_actual_ids.len(),20);
        verify(&r.working,&rec.working);verify(&r.persistent,&rec.persistent);
        for (s,x) in r.sent.iter().zip(&rec.sent){verify(&s.carrier,&x.carrier);}
        let historical_sha=r.history_sha256.clone();
        let root=path.parent().unwrap().join(format!(".native30-schema-test-{}",tmp_suffix()));
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            cp.optimizer.steps+=1; // absent actual accepted learning event; refuse
            assert!(save_checkpoint(&cp,&root.join("fabricated")).is_err());
            cp.optimizer.steps-=1;
            // Schema migration fixture (actual moment changes are owned by
            // learn::migrate_native_v8 and tested there). No parameter writes.
            cp.optimizer.native_geometry_version=8;
            let g=root.join("v8");
            save_checkpoint(&cp,&g).unwrap();
            let restored=load_checkpoint(&g,Device::Cpu).unwrap();
            assert_eq!(restored.optimizer.native_geometry_version,8);
            assert_eq!(restored.optimizer.steps,209);
            assert_eq!(restored.runtime.as_ref().unwrap().history_sha256,historical_sha);
            assert_eq!(restored.runtime.as_ref().unwrap().epoch,20);
            assert_eq!(restored.manifest.payload_sha256,cp.manifest.payload_sha256);
            // The same direct optimizer coordinate chart cannot be mislabeled.
            cp.optimizer.coordinate_system="multimode_effective_gradient_v1".into();
            assert!(save_checkpoint(&cp,&root.join("wrong-chart")).is_err());
        }));
        let g=root.join("v8");let _=fs::remove_file(g.join("manifest.json"));
        let _=fs::remove_file(g.join("tensors.bin"));let _=fs::remove_dir(g);let _=fs::remove_dir(&root);
        if let Err(e)=result{std::panic::resume_unwind(e);}
        assert_eq!(sha(&fs::read(path.join("tensors.bin")).unwrap()),cp.manifest.payload_sha256);
        assert_eq!(sha(&fs::read(path.join("manifest.json")).unwrap()),cp.loaded_manifest_sha256);
    }
    #[test]
    fn actual_217_import_and_independent_context_bank_roundtrip(){
        let Some(path)=std::env::var_os("UNDEFINED_1251_ORIGIN")else{return;};
        let path=PathBuf::from(path);
        let mut cp=load_checkpoint(&path,Device::Cpu).unwrap();
        assert_eq!(cp.loaded_manifest_sha256,"86468f0f65b75de92e00d0ab1a4e4cb03239d568d16933c63d8e89d8db2512db");
        assert_eq!(cp.manifest.payload_sha256,"91bab105833f1d16b493c6810eb39b22ceb9928ac11cde0ccfc76ba7a75a828a");
        assert_eq!(cp.optimizer.steps,217);assert_eq!(cp.optimizer.moments.len(),46);
        assert!(cp.contexts.is_empty());
        let main=cp.runtime.as_ref().unwrap();
        assert_eq!((main.epoch,main.next_event_seq,main.clocks.output_pairs),(28,2106,142));
        assert_eq!(main.sent.len(),42);assert_eq!(main.closed_actual_ids.len(),83);
        let mh=main.history_sha256.clone();
        let mw=main.working.copy();let mp=main.persistent.copy();
        // Distinct independent *serialization fixtures*, not learning tasks.
        for (i,id) in ["context-a","context-b"].into_iter().enumerate(){
            let carrier=Tensor::from_slice(&[0.1f32+i as f32,0.25]).reshape([1,2]);
            cp.contexts.insert(id.into(),RuntimeState{working:&cp.initial+0.001*(i+1) as f64,persistent:cp.initial.copy(),
                clocks:RuntimeClocks{external:1.+i as f64,internal:0.5,eye:0.1,output_pairs:1,output_time:0.2},
                next_id:3,epoch:28,next_input_pair:2,next_event_seq:4,history_sha256:sha(id.as_bytes()),
                sent:vec![SentState{action:1,offset:0,version:3,carrier}],closed_actual_ids:vec![1]});
        }
        let root=path.parent().unwrap().join(format!(".native1251-bank-test-{}",tmp_suffix()));
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            cp.optimizer.native_geometry_version=9; // schema-only scratch migration; no learned values changed
            let g=root.join("bank");save_checkpoint(&cp,&g).unwrap();
            let mut restored=load_checkpoint(&g,Device::Cpu).unwrap();
            assert_eq!(restored.parameters.len(),68);assert_eq!(restored.optimizer.steps,217);assert_eq!(restored.optimizer.native_geometry_version,9);
            assert_eq!(restored.contexts.len(),2);
            let main=restored.runtime.as_ref().unwrap();
            assert_eq!(main.history_sha256,mh);assert!(main.working.equal(&mw));assert!(main.persistent.equal(&mp));
            assert!(!restored.contexts["context-a"].working.equal(&restored.contexts["context-b"].working));
            for (k,v) in &restored.contexts{
                let orig=&cp.contexts[k];assert_eq!(v.clocks,orig.clocks);assert_eq!(v.history_sha256,orig.history_sha256);
                assert!(v.working.equal(&orig.working));assert!(v.persistent.equal(&orig.persistent));
                assert!(v.sent[0].carrier.equal(&orig.sent[0].carrier));
            }
            restored.contexts.get_mut("context-b").unwrap().epoch=27;
            assert!(save_checkpoint(&restored,&root.join("bad-epoch")).is_err());
            restored.contexts.get_mut("context-b").unwrap().epoch=28;
            restored.contexts.remove("context-a");
            assert!(save_checkpoint(&restored,&root.join("lost-context")).is_err());
            let mut restored=load_checkpoint(&g,Device::Cpu).unwrap();
            restored.contexts.get_mut("context-a").unwrap().sent[0].carrier+=0.1;
            assert!(save_checkpoint(&restored,&root.join("rewritten-context")).is_err());
        }));
        let g=root.join("bank");let _=fs::remove_file(g.join("manifest.json"));let _=fs::remove_file(g.join("tensors.bin"));let _=fs::remove_dir(g);let _=fs::remove_dir(root);
        if let Err(e)=result{std::panic::resume_unwind(e);}
        assert_eq!(sha(&fs::read(path.join("manifest.json")).unwrap()),cp.loaded_manifest_sha256);
        assert_eq!(sha(&fs::read(path.join("tensors.bin")).unwrap()),cp.manifest.payload_sha256);
    }

    #[test]
    fn actual_217_v11_query_schema_and_immutable_state_prefix(){
        let Some(path)=std::env::var_os("UNDEFINED_1251_ORIGIN")else{return;};
        let path=PathBuf::from(path);
        let mut cp=load_checkpoint(&path,Device::Cpu).unwrap();
        let old_initial=cp.initial.copy();
        let old_work=cp.runtime.as_ref().unwrap().working.copy();
        let old_persist=cp.runtime.as_ref().unwrap().persistent.copy();
        let grow=|h:&Tensor|Tensor::cat(&[h,&Tensor::zeros([1,6,2,2,2],(h.kind(),h.device()))],1);
        cp.initial=grow(&cp.initial);
        let rt=cp.runtime.as_mut().unwrap();
        rt.working=grow(&rt.working);rt.persistent=grow(&rt.persistent);
        for (name,shape) in query_v11_shapes(){
            cp.parameters.insert(name.into(),Tensor::zeros(shape.as_slice(),(cp.initial.kind(),Device::Cpu)).set_requires_grad(true));
        }
        for name in V11_FROZEN_HISTORICAL {cp.parameters.insert(name.into(),cp.parameters[name].detach());}
        cp.optimizer.native_geometry_version=11;
        cp.optimizer.moments.clear();
        let root=path.parent().unwrap().join(format!(".native11-schema-test-{}",tmp_suffix()));
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let g=root.join("v11");save_checkpoint(&cp,&g).unwrap();
            let mut restored=load_checkpoint(&g,Device::Cpu).unwrap();
            assert_eq!(restored.parameters.len(),78);assert_eq!(restored.optimizer.steps,217);
            assert_eq!(restored.optimizer.native_geometry_version,11);
            assert_eq!(restored.manifest.operator_semantics_id.as_deref(),Some("ellipsoid_query_single_write_v11"));
            assert!(restored.initial.narrow(1,0,480).equal(&old_initial));
            let rt=restored.runtime.as_ref().unwrap();
            assert!(rt.working.narrow(1,0,480).equal(&old_work));assert!(rt.persistent.narrow(1,0,480).equal(&old_persist));
            assert_eq!(rt.working.size(),[1,486,2,2,2]);
            assert_eq!(rt.sent.len(),42);assert_eq!(rt.closed_actual_ids.len(),83);
            restored.optimizer.native_geometry_version=12;
            let w=(&restored.parameters["observation_action.weight"]+0.01).detach().set_requires_grad(true);
            restored.parameters.insert("observation_action.weight".into(),w);
            let v12=root.join("v12");save_checkpoint(&restored,&v12).unwrap();
            let checked=load_checkpoint(&v12,Device::Cpu).unwrap();
            assert_eq!(checked.optimizer.native_geometry_version,12);
            assert_eq!(checked.manifest.operator_semantics_id.as_deref(),Some("ellipsoid_query_information_v12"));
            let rec=restored.parameters["rec.weight"].copy();
            restored.parameters.insert("rec.weight".into(),&rec+0.01);
            assert!(save_checkpoint(&restored,&root.join("bad-v12-param")).is_err());
            restored.parameters.insert("rec.weight".into(),rec);
            restored.runtime.as_mut().unwrap().working+=0.01;
            assert!(save_checkpoint(&restored,&root.join("bad-v12-state")).is_err());
            let _=fs::remove_file(v12.join("manifest.json"));let _=fs::remove_file(v12.join("tensors.bin"));let _=fs::remove_dir(v12);
            let k=cp.parameters.remove("query_K").unwrap();
            assert!(save_checkpoint(&cp,&root.join("missing")).is_err());
            cp.parameters.insert("query_K".into(),Tensor::zeros([3,32,47],(Kind::Float,Device::Cpu)).set_requires_grad(true));
            assert!(save_checkpoint(&cp,&root.join("wrong-shape")).is_err());
            cp.parameters.insert("query_K".into(),k);
            let v=cp.parameters["rec.weight"].set_requires_grad(true);
            cp.parameters.insert("rec.weight".into(),v);
            assert!(save_checkpoint(&cp,&root.join("revived-retired")).is_err());
            cp.parameters.insert("rec.weight".into(),cp.parameters["rec.weight"].detach());
            let old_rec=cp.parameters["rec.weight"].copy();
            cp.parameters.insert("rec.weight".into(),&old_rec+0.001);
            assert!(save_checkpoint(&cp,&root.join("changed-old-param")).is_err());
            cp.parameters.insert("rec.weight".into(),old_rec);
            cp.initial+=0.01;
            assert!(save_checkpoint(&cp,&root.join("changed-old-state")).is_err());
        }));
        let g=root.join("v11");let _=fs::remove_file(g.join("manifest.json"));let _=fs::remove_file(g.join("tensors.bin"));let _=fs::remove_dir(g);let _=fs::remove_dir(root);
        if let Err(e)=result{std::panic::resume_unwind(e);}
        assert_eq!(sha(&fs::read(path.join("manifest.json")).unwrap()),cp.loaded_manifest_sha256);
        assert_eq!(sha(&fs::read(path.join("tensors.bin")).unwrap()),cp.manifest.payload_sha256);
    }

    #[test]
    fn actual_218_v12_to_v13_capacity_schema_and_strict_blocks(){
        let Some(path)=std::env::var_os("UNDEFINED_V12_ORIGIN")else{return;};
        let path=PathBuf::from(path);
        let mut cp=load_checkpoint(&path,Device::Cpu).unwrap();
        assert_eq!(cp.loaded_manifest_sha256,"01f14a0dd5d2cf8c78521d1a45f3520f49a9b103103d4c3d0112bb8cd63bd15c");
        assert_eq!(cp.manifest.payload_sha256,"c8ebb3d7f72f80c0db5d4797ab0f74dcaa9ca6640504e43f1cd1f9fa13145ae2");
        assert_eq!(cp.optimizer.steps,218);assert_eq!(cp.optimizer.native_geometry_version,12);
        assert!(cp.optimizer.moments.is_empty());
        let old_initial=cp.initial.copy();
        let grow=|h:&Tensor|Tensor::cat(&[lift_v12_relation(h).unwrap(),Tensor::zeros([1,158,2,2,2],(h.kind(),h.device()))],1);
        cp.initial=grow(&cp.initial);
        if let Some(r)=cp.runtime.as_mut(){r.working=grow(&r.working);r.persistent=grow(&r.persistent);}
        for r in cp.contexts.values_mut(){r.working=grow(&r.working);r.persistent=grow(&r.persistent);}
        for (name,sh) in query_v13_shapes(){
            if name=="query_k" {cp.parameters.insert(name.into(),Tensor::zeros(sh.as_slice(),(cp.initial.kind(),Device::Cpu)).set_requires_grad(true));continue;}
            let old=cp.parameters[name].detach();let t=Tensor::zeros(sh.as_slice(),(old.kind(),old.device()));
            match name {
                "query_K"=>t.narrow(2,0,48).copy_(&old),
                "query_A"|"query_C"=>t.narrow(0,0,48).narrow(1,0,48).copy_(&old),
                "query_B"|"query_D"|"query_a"=>t.narrow(0,0,48).copy_(&old),
                _=>{
                    t.narrow(1,0,48).copy_(&old.narrow(1,0,48));
                    t.narrow(1,1312,90).copy_(&old.narrow(1,48,90));
                    t.narrow(1,1402,48).copy_(&old.narrow(1,138,48));
                    t.narrow(1,2714,1).copy_(&old.narrow(1,186,1));
                }
            }
            cp.parameters.insert(name.into(),t.set_requires_grad(true));
        }
        cp.optimizer.native_geometry_version=13;
        let root=path.parent().unwrap().join(format!(".native13-schema-test-{}",tmp_suffix()));
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let g=root.join("v13");save_checkpoint(&cp,&g).unwrap();
            let checked=load_checkpoint(&g,Device::Cpu).unwrap();
            assert_eq!(checked.optimizer.steps,218);assert_eq!(checked.optimizer.native_geometry_version,13);
            assert_eq!(checked.initial.size(),[1,644,2,2,2]);assert!(checked.initial.narrow(1,0,120).equal(&old_initial.narrow(1,0,120)));assert!(checked.initial.narrow(1,480,6).equal(&old_initial.narrow(1,480,6)));
            assert_eq!(checked.parameters.len(),79);assert_eq!(checked.manifest.operator_semantics_id.as_deref(),Some("free_relation_local_query_wide_v13"));
            let old=cp.parameters["query_V1"].detach().copy();
            let changed=old.copy();let _=changed.narrow(1,1402,1).fill_(100.);
            cp.parameters.insert("query_V1".into(),changed.set_requires_grad(true));
            assert!(save_checkpoint(&cp,&root.join("bad-query")).is_err());
            cp.parameters.insert("query_V1".into(),old.set_requires_grad(true));
            cp.initial+=0.01;
            assert!(save_checkpoint(&cp,&root.join("bad-state")).is_err());
        }));
        let g=root.join("v13");let _=fs::remove_file(g.join("manifest.json"));let _=fs::remove_file(g.join("tensors.bin"));let _=fs::remove_dir(g);let _=fs::remove_dir(root);
        if let Err(e)=result{std::panic::resume_unwind(e);}
        assert_eq!(sha(&fs::read(path.join("manifest.json")).unwrap()),cp.loaded_manifest_sha256);
        assert_eq!(sha(&fs::read(path.join("tensors.bin")).unwrap()),cp.manifest.payload_sha256);
    }

}


