//! Immutable experimental device timing, not a learned model, target or
//! per-task wall-clock input. Calibrate once on a frozen native CUDA row
//! and a legal target-independent physical reference frame. The external
//! virtual unit is the reference mouth's time for 24 physical pairs.
use std::{collections::BTreeMap,fs,io::Write,path::Path,process::Command,time::Instant};
use serde::{Deserialize,Serialize};
use sha2::{Digest,Sha256};
use tch::{Cuda,Device,Kind,Tensor};
use crate::{field::{Control,Model},physical::{PhysicalPacket,RawSource,Utf8Port,LANES}};

type R<T>=Result<T,String>;
const SCHEMA:&str="undefined-v20-physical-service-profile-v1";
const PROTOCOL:&str="native-ready-single-row-v20;mouth-24-pairs-pure-utf8-inverse;eye-24-pairs-real-projection-quantization;fixed-1warm-7samples;deterministic-reference;no-task";
const STAGES:[&str;10]=["mouth_reference","observation_choice","sensor_command","thought_control","thought","intent_proposal","terminal","observation_receipt","ack_receipt","eye_frame"];
const SAMPLES:usize=7;
const REF_PAIRS:usize=24;
const REF_SLOTS:usize=2;

#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
struct HardwareIdentity {
    cuda_device_index:usize,
    gpu_inventory:Vec<String>,
    cuda_visible_devices:Option<String>,
    cuda_device_order:Option<String>,
    cuda_runtime_version:i64,
    cudnn_version:i64,
    backend:String,
    os:String,
    arch:String,
}

#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
struct ReferenceIdentity {
    operator_version:u64,
    state_shape:Vec<i64>,
    persistent_shape:Vec<i64>,
    state_dtype:String,
    physical_grouping:usize,
    codec_block_n:usize,
    calibrated_codec_version:u64,
    reference_pairs:usize,
    reference_capacity_slots:usize,
    reference_proposal_pairs:usize,
    reference_proposal_ended:bool,
    reference_bytes:usize,
    reference_phase_bits:u64,
    reference_precision_bits:u64,
    reference_duration_bits:u64,
    reference_thought_span_bits:u64,
    reference_forecast_elapsed_bits:u64,
    reference_source_count:usize,
    reference_center:usize,
    reference_radius:usize,
    reference_measurement_pairs:usize,
    software_package_version:String,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Timing {
    samples_ns:Vec<u64>,
    median_ns:u64,
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServiceProfile {
    schema:String,
    protocol:String,
    hardware:HardwareIdentity,
    reference:ReferenceIdentity,
    timings:BTreeMap<String,Timing>,
    /// These are normalized, fixed external virtual-unit durations.
    pub observation_choice:f64,
    pub sensor_command:f64,
    pub thought_control:f64,
    pub thought:f64,
    pub intent_proposal:f64,
    pub terminal:f64,
    pub observation_receipt:f64,
    pub ack_receipt:f64,
    pub eye_frame:f64,
    digest:String,
}

impl ServiceProfile {
    fn calculated_digest(&self)->R<String>{
        // Hash integers/raw nanoseconds and the complete immutable reference
        // identity, not platform-dependent rounding of decimal f64 ratios.
        // validate() separately checks every public ratio against the raw
        // median quotient. This also permits exact stable JSON round trips.
        let payload=serde_json::to_vec(&(&self.schema,&self.protocol,&self.hardware,&self.reference,&self.timings)).map_err(|e|e.to_string())?;
        Ok(format!("{:x}",Sha256::digest(payload)))
    }
    pub fn sha256(&self)->&str{&self.digest}
    fn ratio(&self,name:&str)->R<f64>{
        let m=self.timings.get("mouth_reference").ok_or("missing mouth service reference")?.median_ns;
        let n=self.timings.get(name).ok_or("missing native service timing")?.median_ns;
        if m==0||n==0{return Err("nonpositive actual device calibration median".into())}
        let v=n as f64/m as f64;
        if !v.is_finite()||v<=0.{return Err("invalid normalized physical service duration".into())}Ok(v)
    }
    /// Integrity, complete seven-sample median receipts, protocol shape,
    /// and normalized durations. Device/model identity is checked at load.
    pub fn validate(&self)->R<()>{
        if self.schema!=SCHEMA||self.protocol!=PROTOCOL||self.hardware.backend!="tch-0.26.0"
            ||self.reference.operator_version<19||self.reference.state_shape!=[1,644,2,2,2]||self.reference.persistent_shape!=self.reference.state_shape
            ||self.reference.state_dtype!="f32"||self.reference.reference_pairs!=REF_PAIRS||self.reference.reference_measurement_pairs!=REF_PAIRS
            ||self.reference.reference_capacity_slots!=REF_SLOTS||self.reference.reference_proposal_pairs>REF_SLOTS*LANES
            ||!(1..=4).contains(&self.reference.physical_grouping)||self.reference.codec_block_n<2
            ||self.reference.reference_bytes!=REF_PAIRS*2*self.reference.physical_grouping/8
            ||self.reference.reference_phase_bits!=0.37f64.to_bits()||self.reference.reference_precision_bits!=0.125f64.to_bits()
            ||self.reference.reference_duration_bits!=0.25f64.to_bits()||self.reference.reference_thought_span_bits!=0.25f64.to_bits()
            ||self.reference.reference_forecast_elapsed_bits!=0.1f64.to_bits()||self.reference.reference_source_count!=1
            ||self.reference.reference_center!=REF_PAIRS/2||self.reference.reference_radius!=REF_PAIRS
            ||self.timings.len()!=STAGES.len()||self.hardware.gpu_inventory.is_empty(){
            return Err("invalid experimental physical service protocol/reference".into())
        }
        for name in STAGES {
            let t=self.timings.get(name).ok_or("missing actual service calibration stage")?;
            if t.samples_ns.len()!=SAMPLES||t.samples_ns.iter().any(|&x|x==0){return Err("invalid positive synchronous service sample".into())}
            let mut v=t.samples_ns.clone();v.sort_unstable();
            if t.median_ns!=v[SAMPLES/2] {return Err("actual service median does not match its samples".into())}
        }
        for (name,actual) in self.stage_durations(){
            let expected=self.ratio(name)?;
            if !actual.is_finite()||actual<=0.||(actual-expected).abs()>8.*f64::EPSILON*expected.abs(){return Err(format!("physical service duration {name} does not match actual median quotient"))}
        }
        if self.digest!=self.calculated_digest()?{return Err("immutable physical service profile SHA256 mismatch".into())}
        Ok(())
    }
    fn stage_durations(&self)->[(&'static str,f64);9]{
        [("observation_choice",self.observation_choice),("sensor_command",self.sensor_command),("thought_control",self.thought_control),("thought",self.thought),
         ("intent_proposal",self.intent_proposal),("terminal",self.terminal),("observation_receipt",self.observation_receipt),("ack_receipt",self.ack_receipt),("eye_frame",self.eye_frame)]
    }
    /// Only genuinely selected, physically arrived frame count contributes.
    /// A zero count is not an actual acquisition and must not create a fact.
    pub fn eye_readout_duration(&self,frames:usize)->R<f64>{
        if frames==0{return Err("no actual physical frame selected for eye readout".into())}
        let d=self.eye_frame*frames as f64;
        if !d.is_finite()||d<=0.{return Err("invalid finite eye service duration".into())}Ok(d)
    }
}

fn hardware(device:Device)->R<HardwareIdentity>{
    let Device::Cuda(index)=device else{return Err("physical service calibration/profile requires native CUDA, no CPU-model fallback".into())};
    // Record the actual device inventory and mapping, not a guessed GPU type.
    // No task or model data is passed to this standard hardware query.
    let output=Command::new("nvidia-smi").args(["--query-gpu=uuid,name,driver_version","--format=csv,noheader,nounits"]).output().map_err(|e|format!("cannot identify actual CUDA hardware: {e}"))?;
    if !output.status.success(){return Err("cannot establish actual CUDA device inventory".into())}
    let inventory=String::from_utf8(output.stdout).map_err(|e|e.to_string())?;
    let gpu_inventory=inventory.lines().map(|x|x.trim().to_string()).filter(|x|!x.is_empty()).collect::<Vec<_>>();
    if gpu_inventory.is_empty(){return Err("empty CUDA hardware inventory".into())}
    Ok(HardwareIdentity{cuda_device_index:index,gpu_inventory,cuda_visible_devices:std::env::var("CUDA_VISIBLE_DEVICES").ok(),cuda_device_order:std::env::var("CUDA_DEVICE_ORDER").ok(),
        cuda_runtime_version:tch::utils::version_cudart(),cudnn_version:tch::utils::version_cudnn(),backend:"tch-0.26.0".into(),os:std::env::consts::OS.into(),arch:std::env::consts::ARCH.into()})
}
fn validate_parent(model:&Model,h:&Tensor,persistent:&Tensor)->R<()>{
    if model.operator_version<19||h.size()!=[1,model.state_positions(),2,2,2]||model.state_positions()!=644||persistent.size()!=h.size()||h.kind()!=Kind::Float||persistent.kind()!=h.kind()||persistent.device()!=h.device()||!matches!(h.device(),Device::Cuda(_)){
        return Err("invalid frozen native CUDA service-reference state".into())
    }
    Ok(())
}
fn timed(index:usize,mut f:impl FnMut()->R<()>)->R<Timing>{
    f()?;Cuda::synchronize(index as i64); // exactly one warmup
    let mut samples_ns=Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES{
        Cuda::synchronize(index as i64);
        let start=Instant::now();
        f()?;
        Cuda::synchronize(index as i64);
        let ns=u64::try_from(start.elapsed().as_nanos()).map_err(|_|"physical service timer overflow".to_string())?;
        if ns==0{return Err("physical device service calibration yielded a zero wall sample".into())}
        samples_ns.push(ns);
    }
    let mut sorted=samples_ns.clone();sorted.sort_unstable();
    Ok(Timing{samples_ns,median_ns:sorted[SAMPLES/2]})
}

fn calibrate(model:&Model,h:&Tensor,persistent:&Tensor,hw:HardwareIdentity)->R<ServiceProfile>{
    tch::no_grad(||{
        let h=h.detach();let persistent=persistent.detach();
        let dev=h.device();let opts=(h.kind(),dev);let index=hw.cuda_device_index;
        let codec=model.codec()?.snapshot();
        let reference_bytes=REF_PAIRS*2*codec.m/8;
        // The byte pattern has no language task/label. It is just a legal
        // UTF8 physical frame whose known shape allows inverse transport.
        let src=RawSource::utf8_chunk((0..reference_bytes).map(|i|0x21+(i%31) as u8).collect());
        let block=codec.encode(&src,0)?;
        if block.pair_count()!=REF_PAIRS{return Err("reference did not produce one full physical frame".into())}
        let packet=PhysicalPacket::new_ended(block.snapshot())?;
        let phase=Tensor::full([1,LANES as i64],0.37,opts);
        let control=Control{mode:0,center:REF_PAIRS/2,radius:REF_PAIRS,precision:0.125,duration:0.25,phase:phase.shallow_clone(),logp:Tensor::zeros([],opts),mode_logits:Tensor::zeros([3],opts),latent:None};
        let mut received=PhysicalPacket::acquire_batch(&[(&packet,control.center,control.radius,control.precision,Some(&phase),control.duration)])?;
        let measured=received.pop().ok_or("missing actual reference physical measurement")?;
        if measured.samples!=REF_PAIRS{return Err("reference did not actually acquire 24 physical pairs".into())}
        let frame=block.carrier.reshape([1,48]);
        // The real one-row deterministic proposal path fixes the reference
        // drive shape for every timing sample, including a naturally empty drive; no actual action or task is
        // committed, and the reference does not depend on a target.
        let proposal=||->R<(usize,bool)>{
            let basis=model.native_read_basis(&h)?;
            let intent_basis=model.intent_read_basis(&basis)?;
            let spans=model.intent_durations_from_basis(&intent_basis)?;
            let intent=model.intent_at_from_basis(&intent_basis,&spans)?.pop().ok_or("no actual reference native intention")?;
            let drive=model.drive_batch(&[&intent.state],&[REF_SLOTS],&[0],false)?.pop().ok_or("no reference native drive")?;
            let forecast=model.forecast_action_batch(&h,&[&intent],&[&drive],&[0.1])?.pop().ok_or("no reference native forecast")?;
            let decision=model.intervention_logits_batch(&[&forecast]).gt(0.).int64_value(&[0]);
            std::hint::black_box(decision);
            Ok((drive.length/2,drive.ended))
        };
        let (reference_proposal_pairs,reference_proposal_ended)=proposal()?;
        let reference=ReferenceIdentity{operator_version:model.operator_version,state_shape:h.size(),persistent_shape:persistent.size(),state_dtype:"f32".into(),physical_grouping:codec.m,codec_block_n:codec.n,
            calibrated_codec_version:codec.version,reference_pairs:REF_PAIRS,reference_capacity_slots:REF_SLOTS,reference_proposal_pairs,reference_proposal_ended,reference_bytes,
            reference_phase_bits:0.37f64.to_bits(),reference_precision_bits:0.125f64.to_bits(),reference_duration_bits:0.25f64.to_bits(),reference_thought_span_bits:0.25f64.to_bits(),reference_forecast_elapsed_bits:0.1f64.to_bits(),
            reference_source_count:1,reference_center:control.center,reference_radius:control.radius,reference_measurement_pairs:measured.samples,software_package_version:env!("CARGO_PKG_VERSION").into()};
        // Validate the legal reference outside the timed transducer; no target comparison inside the mouth service sample.
        let mut check_port=Utf8Port::new();let check_text=check_port.accept(&codec,&block)?;check_port.finish()?;
        if check_text.as_bytes()!=src.data.as_slice(){return Err("actual reference inverse transducer did not roundtrip".into())}
        let mut timings=BTreeMap::new();
        timings.insert("mouth_reference".into(),timed(index,||{
            let mut port=Utf8Port::new();
            // The actual inverse transport includes its physical carrier
            // transfer and UTF8 conversion, not brain feedback or scoring.
            let text=port.accept(&codec,&block)?;port.finish()?;
            std::hint::black_box(text);Ok(())
        })?);
        timings.insert("eye_frame".into(),timed(index,||{
            let m=PhysicalPacket::acquire_batch(&[(&packet,control.center,control.radius,control.precision,Some(&phase),control.duration)])?;
            if m.len()!=1||m[0].samples!=REF_PAIRS{return Err("invalid actual device reference acquisition".into())}
            std::hint::black_box(m);Ok(())
        })?);
        timings.insert("observation_choice".into(),timed(index,||{
            let basis=model.native_read_basis(&h)?;
            let choices=model.source_choice_basis(&basis,&[vec![(REF_PAIRS,0.,0.,0.,0.,None)]])?;
            let scores=choices.scores();let selected=scores[0].argmax(0,false).int64_value(&[]) as usize;
            let choice=model.observation_control_from_basis(&choices,&[selected],false)?;
            std::hint::black_box(choice);
            // Fixed full-frame request prediction as an actual constituent
            // of LOOK setup; no external data or target participates.
            std::hint::black_box(model.predict_measurement_pairs_batch(&h,&[&control],&[REF_PAIRS],&[0])?);
            Ok(())
        })?);
        timings.insert("sensor_command".into(),timed(index,||{
            let r=model.sensor_command_coordinates(&h,&control,REF_PAIRS,true)?;
            std::hint::black_box(model.sensor_command_batch(&h,&r)?);Ok(())
        })?);
        timings.insert("thought_control".into(),timed(index,||{
            std::hint::black_box(model.thought_control_batch(&h,false)?);Ok(())
        })?);
        timings.insert("thought".into(),timed(index,||{
            std::hint::black_box(model.think_batch(&h,&[0.25])?);Ok(())
        })?);
        timings.insert("intent_proposal".into(),timed(index,||{
            if proposal()? != (reference_proposal_pairs,reference_proposal_ended){return Err("deterministic reference proposal changed physical shape".into())}Ok(())
        })?);
        timings.insert("terminal".into(),timed(index,||{
            std::hint::black_box(model.terminal_control_batch(&h,false)?);Ok(())
        })?);
        timings.insert("observation_receipt".into(),timed(index,||{
            // The separately timed sensor_command accounts for its own
            // close receipt; this stage is actual acquisition application.
            let u=model.observation_batch(&h,&persistent,&[&measured],&[REF_PAIRS],false)?.pop().ok_or("missing native reference optical receipt")?;
            std::hint::black_box(model.predict_measurement_pairs_batch(&u.working,&[&control],&[REF_PAIRS],&[0])?);
            std::hint::black_box(u);Ok(())
        })?);
        timings.insert("ack_receipt".into(),timed(index,||{
            // One actual physical native ACK frame feedback only, not a
            // mouth inverse or a fictitious external action.
            let next=model.actuate_batch(&h,&frame)?;std::hint::black_box(model.commit_batch(&next,&persistent,&frame,false)?);Ok(())
        })?);
        let mut p=ServiceProfile{schema:SCHEMA.into(),protocol:PROTOCOL.into(),hardware:hw,reference,timings,
            observation_choice:0.,sensor_command:0.,thought_control:0.,thought:0.,intent_proposal:0.,terminal:0.,observation_receipt:0.,ack_receipt:0.,eye_frame:0.,digest:String::new()};
        p.observation_choice=p.ratio("observation_choice")?;p.sensor_command=p.ratio("sensor_command")?;p.thought_control=p.ratio("thought_control")?;
        p.thought=p.ratio("thought")?;p.intent_proposal=p.ratio("intent_proposal")?;p.terminal=p.ratio("terminal")?;
        p.observation_receipt=p.ratio("observation_receipt")?;p.ack_receipt=p.ratio("ack_receipt")?;p.eye_frame=p.ratio("eye_frame")?;
        p.digest=p.calculated_digest()?;p.validate()?;Ok(p)
    })
}

/// Immutable on-disk experimental device protocol. Supplying a pre-existing
/// profile never recalibrates it, even when calibration is explicitly enabled.
pub fn load_or_calibrate(model:&Model,h:&Tensor,persistent:&Tensor)->R<ServiceProfile>{
    validate_parent(model,h,persistent)?;
    let file=std::env::var_os("UNDEFINED_PHYSICAL_SERVICE_PROFILE").ok_or("UNDEFINED_PHYSICAL_SERVICE_PROFILE required for v20 device service protocol")?;
    let path=Path::new(&file);
    let hw=hardware(h.device())?;
    match fs::read(path){
        Ok(raw)=>{
            let mut p:ServiceProfile=serde_json::from_slice(&raw).map_err(|e|format!("invalid immutable physical service profile: {e}"))?;
            p.validate()?;
            let codec=model.codec()?;
            if p.hardware!=hw||p.reference.operator_version!=model.operator_version||p.reference.state_shape!=h.size()||
                p.reference.persistent_shape!=persistent.size()||p.reference.physical_grouping!=codec.m||p.reference.codec_block_n!=codec.n||
                p.reference.software_package_version!=env!("CARGO_PKG_VERSION"){
                return Err("physical service profile device/operator/reference shape differs; no automatic recalibration".into())
            }
            // Canonical ratios are reconstructed from exact immutable raw
            // integer timings, not an approximate f64 JSON parser.
            p.observation_choice=p.ratio("observation_choice")?;p.sensor_command=p.ratio("sensor_command")?;
            p.thought_control=p.ratio("thought_control")?;p.thought=p.ratio("thought")?;p.intent_proposal=p.ratio("intent_proposal")?;
            p.terminal=p.ratio("terminal")?;p.observation_receipt=p.ratio("observation_receipt")?;p.ack_receipt=p.ratio("ack_receipt")?;p.eye_frame=p.ratio("eye_frame")?;
            Ok(p)
        }
        Err(e) if e.kind()==std::io::ErrorKind::NotFound=>{
            if std::env::var("UNDEFINED_CALIBRATE_PHYSICAL_SERVICE").ok().as_deref()!=Some("1"){return Err("immutable physical service profile missing; explicit UNDEFINED_CALIBRATE_PHYSICAL_SERVICE=1 required to create once".into())}
            let p=calibrate(model,h,persistent,hw)?;
            let bytes=serde_json::to_vec_pretty(&p).map_err(|e|e.to_string())?;
            // create_new cannot overwrite an existing profile even under a
            // concurrent attempt. A partial file is rejected on subsequent
            // load, never silently re-created or used as measurements.
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e|format!("cannot create immutable physical service profile: {e}"))?;
            f.write_all(&bytes).and_then(|_|f.sync_all()).map_err(|e|format!("cannot durably persist actual service profile: {e}"))?;
            Ok(p)
        }
        Err(e)=>Err(format!("cannot read physical service profile: {e}"))
    }
}