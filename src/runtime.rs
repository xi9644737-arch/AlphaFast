//! One event clock, one native relationship field, one physical port. The runtime
//! does not own a language model or a second trainable world state.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;use std::rc::Rc;use crate::motor_cv::{MotorCvFact,MotorCvCoefficients,leave_row_out};
use tch::{Device, Kind, Tensor};
use crate::field::{Control, Drive, DriveDensity, Forecast, Intent, Model};
use crate::physical::{Measurement, PhysicalBlock, PhysicalBoundary, PhysicalCodec, PhysicalPacket, PortGeometry, RawSource, SourceFormat, Utf8Port};
use crate::learn::{DecisionCredit, OutcomeReceipt, LossGroup, PooledLossGroup, pool_loss_groups, VerifiedLoss, UpdateReport, RelativeDiagnostics, verified_step, verified_step_same_replay, verified_step_same_replay_screen, JointEvidencePlan, JointGradientAccumulator, verified_step_joint_precomputed_screen, verified_step_joint_precomputed_evidence_screen, MotorConditionEvidence, MotorCurvatureBatch, SignedMetricEvidence, RiskConditionEvidence, VjpReport};
use crate::checkpoint::{OptimizerState,RuntimeState,RuntimeClocks,SentState};
use serde::{Serialize,Deserialize};
use sha2::{Digest,Sha256};

mod fact_storage;
pub type Id = u64;
pub type R<T> = Result<T, String>;
const DEVICE_PAIRS: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Clocks {
    /// Monotone actual environment/device timestamp; no lookahead.
    pub external: f64,
    /// Completed native internal computation, independent of wire positions.
    pub internal: f64,
    /// Actual sensor integration, independent of internal computation.
    pub eye: f64,
    /// Acknowledged output pair count and accumulated actual transmission time.
    pub output_pairs: u64,
    pub output_time: f64,
}
impl Default for Clocks {
    fn default() -> Self { Self { external:0., internal:0., eye:0., output_pairs:0, output_time:0. } }
}
#[derive(Debug,Clone,PartialEq,Serialize,Deserialize)]
pub struct CompletionRelativeDiagnostics {pub feature_scatter:f64,pub feature_target_crosscov_l2:f64,pub normalized_feature_target_crosscov:Option<f64>,pub grouped_target_motor_covector_l2:f64,pub grouped_residual_motor_covector_l2:f64,pub spp:f64,pub stt:f64,pub spt:f64,pub gain:Option<f64>,pub correlation:Option<f64>,pub distinguishable_groups:usize,pub source_coordinate_support:usize}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EventKind {
    SessionBegin,
    TaskCreditBaseline { action:Id, source:String, baseline:f64, reference_count:usize },
    PhysicalPolicyOutcome{action:Id,physical_policy_loss:f64},
    ActualMotorCvRegistration{proposal:Id,phase:u8,actual_intervenes:bool},
    ActualMotorCvReceipt{proposal:Id,phase:u8,actual_intervenes:bool,original_base:f64,actual_outcome:Option<f64>,b0:Option<f64>,b1:Option<f64>,other_n0:usize,other_n1:usize},
    ActualMotorCvWindow{fixed_opportunities:usize,registered:usize,eligible:usize,scored:usize,unscored:usize,eligible_scored:usize,eligible_unscored:usize,original_c2:f64,residual_c2:f64,branch_support:[[usize;2];3]},
    CorrectionOpportunity{source:Id,prior_action:Id,prior_exact_loss:f64,prior_physical_policy_loss:f64,#[serde(default)] feedback_source:Option<Id>},
    CorrectionTeacherBound{source:Id,final_action:Id,output_offset:u64},
    CorrectionObservationPhase{source:Id,output_offset:u64,previously_unique_pairs:usize},
    CorrectionPhysicalProof{source:Id,decision:Id,version:u64,pairs:usize,nbits:usize,pre_action_evidence:bool},
    AcquiredTeacherRequest { decision:Id, source:Id, original_source:Id, original_covered:usize, original_pairs:usize, novel_requested:usize },
    AcquiredTeacherMeasured {decision:Id,source:Id,novel_pairs:usize,terminal_boundary:bool},
    ActualListenerWireFeedback{final_action:Id,outcome_seq:u64,action:Id,offset:u64,version:u64,pairs:usize,signed_residual:Vec<f64>,residual_square_sum:f64},
    ActualWireDifference { source:Id,action:Id,global_pairs:Vec<u64>,actual_projection:Vec<f64>,teacher_projection:Vec<f64>,signed_residual:Vec<f64>,quantization_bound:f64,trainable:bool },
    EchoTeacherBound { source:Id,input_offset:u64,output_offset:u64,prior_measurements:usize,wire_fragments:usize },
    ActualEchoProjectionOwner{source:Id,action:Id,opportunity:Id,proposal_seq:u64,scratch:bool,decisions:Vec<Id>,observed_pairs:usize,effective_rank:f64,version:u64},
    ActualEchoExtentFeedback{action:Id,outcome_seq:u64,output_start:u64,actual_pairs:u64,target_pairs:u64,target_nbits:usize,version:u64,terminal:Vec<(Id,u64,f64)>},
    ActualEchoExtentBoundaryOwner{action:Id,opportunity:Id,output_start:u64,target_nbits:usize,version:u64,boundaries:Vec<usize>},
    ActualProposalCertificateOwner{source:Id,action:Id,proposal_seq:u64,nonintervention:bool,local_pairs:Vec<usize>,boundaries:Vec<usize>,proof_decisions:Vec<Id>,#[serde(default)] opportunity:u64,#[serde(default)] correction:bool,#[serde(default)] complete:bool,#[serde(default)] scratch:bool,#[serde(default)] version:u64,#[serde(default)] subset_sizes:Vec<usize>},
    RelativeTeacherEvidence {source:Id,decision:Id,version:u64,grouping:usize,local_pairs:Vec<usize>,canonical_values:Vec<f64>,contradictions:usize},
    AcquiredPhysicalSubsets {source:Id,decision:Id,version:u64,local_pairs:Vec<usize>,before:Vec<usize>,after:Vec<usize>},
    VerifiedExternalEcho {source:Id,decision:Id,version:u64,pairs:usize,nbits:usize,forecast_elapsed:f64,actual_external_success:bool,pre_action_evidence:bool},
    VerifiedExternalEchoRejected {source:Id,decision:Id,reason:String},
    PhysicalPortFailure {action:Id,reason:String},
    ActualPortGeometry {action:Id,version:u64,pairs:usize,invalid_pairs:usize,max_normalized_distance:f64,actual_mean_distance_loss:f64,limit:f64,trainable:bool},
    IndependentInformationCredit { prior_decision:Id, later_decision:Id, novel_pairs:usize, pre_error:f64, post_error:f64, #[serde(default)] novelty_weight:f64 },
    ActualObservationAcquisitionCredit {decision:Id,source:Id,novelty_weight:f64,sample_cost:f64,eta:f64,baseline:f64,baseline_count:usize,coefficient:f64},
    ActualSensorDeviceCost{decision:Id,source:Id,completed:bool,physical_start:f64,physical_end:f64,exposure:f64,readout_service:f64,consumed_time:f64,reference_frame_time:f64,frame_cost:f64,pair_capacity_cost:f64,legacy_sample_cost:Option<f64>,profile_sha256:String},
    ActualObservationServiceCredit{decision:Id,source:Id,novelty_weight:f64,frame_cost:f64,pair_capacity_cost:f64,eta:f64,baseline:f64,baseline_count:usize,coefficient:f64},
    ActualSensorWorkCost{decision:Id,source:Id,completed:bool,processed_pairs:usize,frame_cost:f64,legacy_sample_cost:Option<f64>},
    PhysicalConstraintNovelty {decision:Id,source:Id,global_pairs:Vec<u64>,versions:Vec<u64>,before:Vec<Option<usize>>,after:Vec<Option<usize>>,weights:Vec<f64>,total_weight:f64},
    ObservationExpressionCredit {decision:Id,source:Id,pairs:usize,complete:bool,pre_error:f64,post_error:f64,gain:f64},
    AutonomousFeedbackYield,
    // Historical v14 frozen diagnostic records; never emitted by live runtime.
    ActualCompletionContrast {actual_actions:bool,slot:usize,source_coordinate_support:usize,complete_source_coordinate_support:usize,old_mse:f64,candidate_mse:f64,old:Option<CompletionRelativeDiagnostics>,candidate:Option<CompletionRelativeDiagnostics>},
    ActualTransferProbe {decision:Id,source:Id,complete:bool,actual_measurement_pair:bool,intents_are_scratch_rehearsals:bool,columns:Vec<String>,values:Vec<f64>},
    NativeBatch { operation:String, width:usize },
    Available { source:Id, pairs:usize, cause:Option<Id> },
    SourceRetired { source:Id },
    DemonstrationAvailable { source:Id, action:Id, original_source:Id, aligned_for_learning:bool },
    SensorCommand{decision:Id,source:Id,open:bool,reason:String},
    SensorPhysicalCaptured{decision:Id,source:Id,pairs:Vec<u64>,versions:Vec<u64>,request_pairs:usize,request_end:Option<u64>,exposure:f64,readout_service:f64,physical_ready:f64},
    SensorBrainReceived{decision:Id,source:Id,pairs:Vec<u64>,physical_ready:f64,state_fault:Option<String>},
    NativeServiceStarted{operation:String,finish:f64},
    NativeEventStarted{operation:String},
    NativeEventCompleted{operation:String,started_seq:u64},
    SensorWorkRequested{decision:Id,source:Id,request_pairs:usize,request_end:Option<u64>},
    NativeServiceCompleted{operation:String,start:f64,finish:f64},
    SensorServiceScheduled{decision:Id,source:Id,ready:f64,request_pairs:usize,request_end:Option<u64>,readout_service:f64},
    OutputServiceScheduled{ticket:Id,action:Id,ready:f64},
    AckBrainReceived{#[serde(default)] ticket:Id,action:Id,accepted:usize,physical_ready:f64,state_fault:Option<String>},
    AckPhysicalCaptured{ticket:Id,action:Id,pairs:usize,physical_ready:f64},
    ObserveRequested { decision:Id, source:Id, center:usize, radius:usize, precision:f64, duration:f64 },
    Measured { decision:Id, source:Id, pairs:Vec<usize>, cost:f64, duration:f64, persisted:bool, phase:Vec<f64>, received_norm:f64, samples:usize, precision:f64, terminal_boundary:Option<u64>, global_pairs:Vec<u64>, versions:Vec<u64>, measured_values:Vec<f64> },
    Think { decision:Id, duration:f64, persisted:bool },
    IntentComputed { duration:f64 },
    InternalProposal { pending_source:Id, dependency_decision:Id, nbits:usize, pairs:usize, natural_risk:f64, action_risk:f64 },
    RiskOpportunitiesDeclared{slots:usize},
    TerminalPreferencePrepared{decision:Id,action:Id,decision_seq:u64,baseline:f64,slots:usize,phase:u8,trial_start:u64,output_origin:u64},
    TerminalPreferencePaired{decision:Id,final_action:Id,decision_seq:u64,outcome_seq:u64,baseline:f64,target:f64,delta:f64,slots:usize,phase:u8},
    TaskContinuationRiskAligned{action:Id,final_action:Id,natural:bool,target:f64,exact_loss:f64,slots:usize,actual_seq:u64,correction:bool},
    TaskPredictionAligned { final_action:Id, predicted_action:Id, natural:bool, #[serde(default)] actual_policy_target:Option<f64>, #[serde(default)] actual_exact_loss:Option<f64>, #[serde(default)] graded:bool, #[serde(default)] correction:bool },
    NaturalRetentionRiskAligned { prior_action:Id, predicted_action:Id, actual_prior_policy_target:f64, actual_action_policy_target:f64 },
    StaticRetentionComparisonDiagnostic{prior_action:Id,actual_action:Id,actual_prior_policy_target:f64,actual_action_policy_target:f64,used_for_continuation_risk:bool},
    Wait { decision:Id, source:Option<Id> },
    Proposed { action:Id, nbits:usize, pairs:usize, ended:bool, natural_risk:f64, action_risk:f64 },
    ActualCandidateRefinement {action:Id,dt:f64,chosen:bool,initial:Vec<f64>,candidate:Vec<f64>,conditional_mean:Vec<f64>,conditional_scale:f64,noise:Vec<f64>,actual_choice_probability:f64},
    NoIntervention { action:Id },
    BehaviorDensity { decision:Id, logp:f64 },
    ObservationChoice { source:Id, mode:usize, #[serde(default)] covered:usize, #[serde(default)] information_rate:f64, #[serde(default,skip_serializing_if="Option::is_none")] source_cost:Option<f64>, age:f64, relation:f64, center:usize, radius:usize, precision:f64, duration:f64, sampled:bool, raw_latents:Vec<f64> },
    AutonomousTerminal { action:Id, decision:Id },
    Revision { discarded:Id },
    Committed { action:Id, nbits:usize, pairs:usize, version:u64 },
    OutputPolled { ticket:Id, action:Id, pairs:usize },
    Sent { ticket:Id, action:Id, offset:usize, pairs:usize, duration:f64, complete:bool },
    Persisted { decision:Id, action:Id, write:bool },
    PortResult { action:Id, valid:bool, stream_end:bool },
    PortClosed { valid:bool },
    Interrupted { action:Option<Id>, reason:String },
    Outcome { action:Id, loss:f64 },
    TaskResolved { final_action:Id, actual_ids:Vec<Id> },
    Learning { accepted:bool, epoch:u64 },
    Fault { context:String, reason:String },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event { pub seq:u64, pub clock:Clocks, pub epoch:u64, pub kind:EventKind }

/// No packet/values exposed through this metadata. The model sees source extent,
/// previous actual coverage and cost, never the not-yet-acquired waveform.
#[derive(Debug)]
pub struct Available { pub id:Id, pub pairs:usize, pub arrival:f64, pub cause:Option<Id>, pub covered:usize, pub information_rate:f64, pub cost:f64, pub age:f64, pub relation:f64, pub evidence:Option<Tensor> }
struct WireTeacher {action:Id,offset:u64,version:u64,carrier:Tensor,trainable:bool}
impl WireTeacher{fn snapshot(&self)->Self{Self{action:self.action,offset:self.offset,version:self.version,carrier:snapshot(&self.carrier),trainable:self.trainable}}}
#[derive(Clone,Copy)]
struct CertifiedPair {local:usize,value:[f64;2],grid:[i64;2]}
/// Snapshot of the actual strict physical constraint refinement at that
/// measurement. Members are possible grid points, never selected truth.
#[derive(Clone)]
struct AcquiredSubset {local:usize,previous:usize,members:Vec<usize>}
struct SameHProjection{owners:Vec<Id>,local:Vec<i64>,operator:Tensor,values:Tensor,bound:Tensor,weight:Tensor,rank:f64,slots:usize}
struct JointCertificateProof{binding:Arc<EchoTeacher>,subsets:Vec<AcquiredSubset>,certified:Vec<CertifiedPair>,boundaries:Vec<(usize,bool)>,external_boundaries:Vec<(usize,bool)>,direct:Option<SameHProjection>}
#[derive(Default)]
struct CertificateOwners{pairs:BTreeMap<usize,Id>,boundary:BTreeMap<usize,Id>,boundary_first:BTreeMap<usize,(Id,bool)>,withdrawn:BTreeSet<usize>}
struct EchoTeacher {owners:Arc<std::cell::RefCell<CertificateOwners>>,source:Id,input_offset:u64,output_offset:u64,version:u64,delta:Tensor,input_angles:Tensor,output_angles:Tensor,amplitude:Tensor,grouping:usize,remaining:std::cell::RefCell<BTreeMap<usize,BTreeSet<usize>>>,codec:PhysicalCodec,radius:f64,expected_digest:Option<Vec<u8>>,forecast_elapsed:Option<f64>,boundary:std::cell::Cell<Option<PhysicalBoundary>>,complete:std::cell::Cell<bool>,wire:Vec<WireTeacher>,legacy:Option<Id>,prior_measures:BTreeMap<Id,BTreeSet<Id>>}
struct PendingExpressionCredit {decision:Id,epoch:u64,binding:Arc<EchoTeacher>,subsets:Vec<AcquiredSubset>,full:Option<Arc<VerifiedEcho>>}
struct PortTeacher { binding:Arc<EchoTeacher>, prior:BTreeSet<usize>, boundaries:Vec<(usize,bool)>, success:bool }
struct RelativeExample {complete:bool,source:Id,version:u64,grouping:usize,local:usize,prediction:Tensor,target:[f64;2]}
struct VerifiedEcho {block:PhysicalBlock,elapsed:f64,pre_action_evidence:bool}
impl VerifiedEcho{
    fn drive(&self,h:&Tensor)->Drive{let pairs=self.block.pair_count();let first=self.block.pair_offset as usize%DEVICE_PAIRS;Drive{wave:self.block.carrier.reshape([-1]),length:2*pairs,ended:true,nbits:self.block.nbits,logp:zero_lp(h),pair_offset:self.block.pair_offset as usize,raw:None,noise:None,behavior_mean:None,behavior_scale:None,behavior_discrete:None,refinement:Vec::new(),slots:(first+pairs+DEVICE_PAIRS-1)/DEVICE_PAIRS}}
}
struct Source { evidence:Option<Tensor>, packet:PhysicalPacket, arrival:f64, cause:Option<Id>, forecast_cause:Option<Id>, demonstration:Option<Id>, teacher_original:Option<(Id,usize)>, wire_teacher:Vec<WireTeacher>, echo_teacher:Option<Arc<EchoTeacher>>, visited:BTreeSet<usize>, constraints:BTreeMap<(u64,u64),Vec<usize>>, information_sum:f64, information_version:Option<u64>, acquisition_sum:f64, acquisition_count:usize, cost:f64, raw:Option<RawSource>, dictionary_cached:bool, pair_offset:u64, epoch:u64 }
#[derive(Clone,Copy)]
struct ConstraintNovelty{before:Option<usize>,after:Option<usize>,weight:f64}
fn source_information_rate(source:&Source,current_version:u64)->f64{
    if source.information_version!=Some(current_version)||source.packet.pair_count()==0{return 0.}
    (source.information_sum/source.packet.pair_count() as f64).clamp(0.,1.)
}
struct PreparedObservation {look:Looking,measurement:Measurement,service_cost:Option<(f64,f64)>,known_before:BTreeSet<u64>,novelty:Vec<ConstraintNovelty>,len:usize,pair_offset:u64,demonstration:Option<Id>,is_teacher:bool,wire_teacher:Vec<WireTeacher>,echo_teacher:Option<Arc<EchoTeacher>>,presentation:Option<Presentation>}
fn intersect_actual_constraints(source:&mut Source,m:&Measurement,support:&[Option<Vec<usize>>],q:usize,version:u64)->R<Vec<ConstraintNovelty>>{
    if support.len()!=m.pairs.global_pairs.len(){return Err("actual constraint support row mismatch".into())}
    let capacity=q.checked_mul(q).filter(|n|*n>1).ok_or("invalid physical constraint alphabet")?;let norm=(capacity as f64).ln();
    if source.information_version!=Some(version){
        source.information_version=Some(version);source.information_sum=source.constraints.iter().filter(|((_,v),s)|*v==version&&!s.is_empty()).map(|(_,s)|((capacity as f64)/(s.len() as f64)).ln()/norm).sum();source.acquisition_sum=0.;source.acquisition_count=0;
    }
    let mut out=Vec::with_capacity(support.len());
    for (i,values) in support.iter().enumerate(){
        let Some(values)=values else{out.push(ConstraintNovelty{before:None,after:None,weight:0.});continue};
        let mut values=values.clone();values.sort_unstable();values.dedup();if values.iter().any(|&k|k>=capacity){return Err("actual constraint outside physical grid".into())}
        let key=(m.pairs.global_pairs[i],m.pairs.versions[i]);
        let (before,after)=if let Some(existing)=source.constraints.get_mut(&key){let before=existing.len();existing.retain(|k|values.binary_search(k).is_ok());(before,existing.len())}else{let after=values.len();source.constraints.insert(key,values);(capacity,after)};
        let weight=if after>0&&before>after{((before as f64)/(after as f64)).ln()/norm}else{0.};
        let information=|n:usize|if n==0{0.}else{((capacity as f64)/(n as f64)).ln()/norm};source.information_sum+=information(after)-information(before);
        out.push(ConstraintNovelty{before:Some(before),after:Some(after),weight});
    }Ok(out)
}
struct InformationEvidence {later:Id,control:Control,source_len:usize,pair_offset:u64,indices:Vec<i64>,weights:Vec<f64>,target:Tensor,valid:Tensor,bound:f64}
struct PendingInformationCredit {prior:Id,epoch:u64,evidence:Arc<InformationEvidence>}
struct Looking { command:Option<Tensor>,request_len:usize,request_boundary:Option<PhysicalBoundary>,readout_service:f64,intrinsic_work:bool,teacher:Option<BTreeSet<usize>>,request_state:Tensor,prefix:Option<Arc<PrefixTape>>,prefix_len:usize,id:Id, source:Id, control:Control, start:f64, ready:f64, prediction:Tensor, prediction_seq:u64, prediction_epoch:u64, originating_forecast:Option<(Id,u64,Tensor)> }
struct Proposed { action:Id, block:PhysicalBlock, codec:PhysicalCodec, ended:bool }
struct Committed { proposal:Proposed, acknowledged:usize, actual_fragments:Vec<Tensor> }
struct Flight { ticket:Id, action:Id, offset:usize, count:usize, issued:f64 }

/// The only value that an output device receives. Returning this object is not
/// execution; only acknowledging an actual prefix makes it irreversible.
pub struct Emission { pub ticket:Id, pub action:Id, pub pair_offset:u64, pub block_offset:usize, pub carrier:Tensor, pub version:u64 }
/// Actual sent waveform snapshot; accessors always return detached copies.
struct Sent { action:Id, offset:u64, version:u64, carrier:Tensor }
pub struct SentView { pub action:Id, pub offset:u64, pub version:u64, pub carrier:Tensor }
struct PreparedAck {ticket:Id,action:Id,accepted:usize,complete:bool,frame:Tensor,elapsed:f64,captured_at:f64}
enum ReadyReceipt{Eye(PreparedObservation),Mouth(PreparedAck,PortDelivery)}
pub struct PortDelivery { pub action:Id, pub accepted:usize, pub complete:bool, pub text:String, pub valid:Option<bool>, pub stream_end:bool, pub state_fault:Option<String> }

/// Forecasts are registered at proposal time, before physical output or future
/// external feedback. Scratch natural/acted states are never the actual state.
pub struct Prediction {
    pub action:Id, pub seq:u64, pub epoch:u64,
    pub world:Tensor, pub goal:Tensor, pub participant:Tensor,
    pub natural_risk:Tensor, pub action_risk:Tensor, pub external:Tensor, pub selected_external:Tensor, pub intervenes:bool, pub forecast_state:Tensor, pub motor_intent:Tensor, pub drive_slots:usize, pub drive_pair_offset:u64,
}
struct Actual { first_seq:u64, last_seq:u64, credit_end:usize, nonintervention:bool, complete:bool, ended:bool, interrupted:bool }
pub struct ActualOutcome { pub extent:Option<EchoExtentFact>,pub echo_cv_protocol:bool,pub action:Id, pub event_seq:u64, pub loss:f64, pub physical_policy_loss:Option<f64>, pub correction:bool, pub task_source:Option<Id>, pub credit_receipts:Vec<OutcomeReceipt>, pub prediction_receipt:OutcomeReceipt, pub epoch:u64, pub baseline:Option<f64>, pub baseline_count:usize, pub observed:Option<Tensor>, pub matched_complete_prediction:bool, pub natural_retention_fact:Option<f64>, pub continuation_risk_receipts:Vec<OutcomeReceipt>, pub risk_slot_bound:Option<usize>, pub sequential_risk:bool, pub terminal_preference_receipts:Vec<TerminalPreferenceReceipt> }
#[derive(Clone,Copy,Debug)]
struct TerminalPreferenceAnchor{decision:Id,decision_seq:u64,baseline:f64,slots:usize,phase:u8,trial_start:u64}
#[derive(Clone,Copy,Debug)]
pub struct TerminalPreferenceReceipt{pub decision:Id,pub decision_seq:u64,pub outcome_seq:u64,pub baseline:f64,pub target:f64,pub delta:f64,pub slots:usize,pub phase:u8}
#[derive(Clone,Debug)]
pub struct EchoExtentFact{output_start:u64,actual_pairs:u64,target_pairs:u64,target_nbits:usize,version:u64,terminal:Vec<EchoExtentTerminal>}
#[derive(Clone,Copy,Debug)]
struct EchoExtentTerminal{decision:Id,decision_seq:u64,delivered:u64,delta:f64}
impl ActualOutcome{
    fn policy_loss(&self)->f64{self.physical_policy_loss.unwrap_or(self.loss)}
    fn policy_category(&self)->usize{self.physical_policy_loss.is_some() as usize}
}

/// The physical target really acquired is preserved with the prediction made
/// at request time and the actual resulting message/field prediction. Nothing
/// in this struct can stand in for an unobserved part of the source.
pub struct ObservationTrace {
    info_before:Option<Tensor>, info_after:Option<Tensor>, info_seen:BTreeSet<u64>, info_gain_sum:f64, info_count:usize, info_weight:f64, acquisition_coefficient:Option<f64>, acquisition_service:bool, expression_gain:Option<f64>,
    pub decision:Id, pub source:Id, pub prediction_seq:u64, pub measured_seq:u64, pub epoch:u64, pub prediction_epoch:u64,
    pub predicted:Tensor, pub actual:Tensor, pub valid:Tensor, pub received:Tensor, pub post_prediction:Tensor, pub originating_forecast:Option<(Id,u64,Tensor)>,
}

/// Fixed actual historical trajectory. Physical controls retain the raw sampled
/// latents, physical measurement targets retain actual selected signals, and
/// every persistent choice is replayed as it really happened.
struct ObservationPolicy { source:Id, available:Vec<Available>, control:Control, source_sampled:bool }
enum WorkPolicy { Explicit, NativeThought{sampled:bool}, Observation(ObservationPolicy) }
enum ReplayOp {
    EpochBoundary{working:Tensor,persistent:Tensor},
    OriginSeed{action:Id,origin:OriginSnapshot},
    PendingSensor{decision:Id,request_state:Tensor,prefix:Option<Arc<PrefixTape>>,prefix_len:usize,control:Control,source_len:usize,pair_offset:u64,cause:Option<Id>,teacher:Option<BTreeSet<usize>>},
    Terminal{decision:Id,sampled:bool,done:bool},
    SensorCommand{coordinates:Tensor},
    SensorRequest{decision:Id,policy:Option<ObservationPolicy>,control:Control,source_len:usize,pair_offset:u64,cause:Option<Id>,teacher:Option<BTreeSet<usize>>},
    SensorComplete{epoch:u64,decision:Id,write_id:Id,measurement:Measurement,source_len:usize,control:Control,pair_offset:u64,write:bool,sampled:bool,presentation:Option<Presentation>,demonstration:Option<Id>,is_teacher:bool,wire_teacher:Vec<WireTeacher>,echo_teacher:Option<(Arc<EchoTeacher>,bool)>,relative_teacher:Vec<CertifiedPair>,acquired_subsets:Vec<AcquiredSubset>,verified_teacher:Option<Arc<VerifiedEcho>>,joint_scratch:Vec<JointCertificateProof>},
    EchoWireFeedback{decision:Id,measurement:Measurement,binding:Arc<EchoTeacher>,append:bool},
    ListenerWireFeedback{epoch:u64,final_action:Id,outcome_seq:u64,action:Id,offset:u64,version:u64,residual:Tensor,actual:Tensor},
    PortGeometryFeedback{epoch:u64,action:Id,geometry:PortGeometry,original:Tensor,teacher:Option<PortTeacher>},
    ProposalCertificateFeedback{epoch:u64,action:Id,binding:Arc<EchoTeacher>,certified:Vec<CertifiedPair>,subsets:Vec<AcquiredSubset>,boundaries:Vec<(usize,bool)>,external_boundaries:Vec<(usize,bool)>,direct:Option<SameHProjection>},
    Think{decision:Id,duration:f64,origin:WorkPolicy,write:bool,sampled:bool},
    ObservationWait{decision:Id,policy:ObservationPolicy},
    ThoughtWait{decision:Id,duration:f64,sampled:bool},
    Intent{decision:Id,duration:f64,write:bool,sampled:bool},
    Proposal{action:Id,drive:Drive,elapsed:f64,intervenes:bool,sampled:bool,behavior_intervention_logit:Option<Tensor>},
    ActualOutput{decision:Id,frame:Tensor,elapsed:f64,write:bool,sampled:bool},
}
struct Presentation { raw:RawSource,pair_offset:u64,center:usize,radius:usize,precision:f64,dictionary_cached:bool,request_boundary:Option<PhysicalBoundary> }
enum PrefixOp{SensorCommand{coordinates:Tensor},Sensor{measurement:Measurement,len:usize,write:bool},Think{duration:f64,write:bool},Intent{duration:f64,write:bool},Output{frame:Tensor,elapsed:f64,write:bool}}
struct PrefixTape{initial:Tensor,persistent:Tensor,ops:Vec<Option<PrefixOp>>}
impl PrefixTape{
    fn replay_span(&self,model:&Model,start:usize,end:usize,mut h:Tensor,mut p:Tensor)->R<(Tensor,Tensor)>{
        if start>end||end>self.ops.len(){return Err("invalid retained actual prefix extent".into());}
        for op in self.ops[start..end].iter().flatten(){match op{
            PrefixOp::SensorCommand{coordinates}=>{h=model.sensor_command_batch(&h,coordinates)?;p=model.query_commit(&h,&p).0;}
            PrefixOp::Sensor{measurement,len,write}=>{let u=model.observation_replay(&h,&p,measurement,*len,*write)?;h=u.working;p=u.persistent;}
            PrefixOp::Think{duration,write}=>{let next=model.think(&h,*duration)?;h=next;p=if v11_state(&h){model.query_commit(&h,&p).0}else{model.commit_replay(&h,&p,*write)};}
            PrefixOp::Intent{duration,write}=>{let next=model.intent_at(&h,*duration)?.state;h=next;p=if v11_state(&h){model.query_commit(&h,&p).0}else{model.commit_replay(&h,&p,*write)};}
            PrefixOp::Output{frame,elapsed,write}=>{h=model.actuate(&h,frame,*elapsed)?;p=model.commit_replay(&h,&p,*write);}
        }}Ok((h,p))
    }
}
struct OriginSnapshot {before:Tensor,prefix:Option<Arc<PrefixTape>>,prefix_len:usize,duration:f64,drive:Drive,elapsed:f64,intervenes:bool}
struct ReplayPrediction { risk:Tensor, risk_logit:Tensor, natural_risk_logit:Tensor, risk_features:Tensor, natural_risk_features:Tensor, intervenes:bool, external:Tensor, drive:Drive, forecast_state:Tensor, motor_intent:Tensor, drive_slots:usize, drive_pair_offset:u64,motor_signals:std::cell::RefCell<BTreeMap<usize,Tensor>>,sampled_wave:std::cell::RefCell<Option<Tensor>>,port_wave:std::cell::RefCell<Option<Tensor>> }
impl ReplayPrediction{fn signal(&self,model:&Model,slots:usize)->R<Tensor>{let mut cache=self.motor_signals.borrow_mut();if let Some(x)=cache.get(&slots){return Ok(x.shallow_clone())}let x=model.motor_signal_at_pair(&self.motor_intent,slots,self.drive_pair_offset as usize)?;cache.insert(slots,x.shallow_clone());Ok(x)}
    fn wave(&self,model:&Model)->R<Option<Tensor>>{if let Some(w)=self.sampled_wave.borrow().as_ref(){return Ok(Some(w.shallow_clone()))}let Some(w)=model.fixed_noise_from_signal(&self.signal(model,self.drive.slots)?,&self.drive)?else{return Ok(None)};*self.sampled_wave.borrow_mut()=Some(w.shallow_clone());Ok(Some(w))}
}
struct ReplayMeasure { epoch:u64, decision:Id,pair_scores:Option<[Option<(Tensor,f64)>;5]>, relative_teacher:Vec<RelativeExample>, certified_likelihood:Option<(Tensor,f64)>, certified_risk_bound:Option<(Tensor,f64)>, complete_boundary:Option<(Tensor,f64)>, complete_expression:Option<(Tensor,f64)>, expression_risk_bound:Option<(Tensor,f64)>, verified_decision:Option<(Tensor,f64)>, predicted:Option<Tensor>, actual:Tensor, valid:Tensor, post_prediction:Tensor, originating_forecast:Option<Tensor>, demo_projection:Option<Tensor>, demo_actual:Option<Tensor>, wire_correction:Option<(Tensor,f64)>, extra_echo:Vec<(Option<(Tensor,Tensor,Tensor,f64)>,Option<(Tensor,f64)>,Option<(Tensor,f64)>)>, teacher_rehearsal:Option<(Tensor,f64)>, rehearsal_boundary:Option<(Tensor,f64)>, boundary_loss:Option<(Tensor,f64)>, teacher_projection:Option<Tensor>, teacher_mask:Option<Tensor>, teacher_actual:Option<Tensor>, teacher_quantization_bound:f64, teacher_boundary:Option<(Tensor,f64)>, quantization_bound:f64 }
struct PortReplay {action:Id,epoch:u64,distance:Tensor,count:f64,lost_legal:Tensor,legal_count:f64,keep_boundary:Option<(Tensor,f64)>,target:Option<(Tensor,f64)>,intent_mass:Option<(Tensor,f64)>,intent_risk_bound:Option<(Tensor,f64)>,boundary:Option<(Tensor,f64)>}
struct ProposalCertificateReplay {action:Id,epoch:u64,relative:Vec<RelativeExample>,mass:Option<(Tensor,f64)>,risk:Option<(Tensor,f64)>,boundary:Option<(Tensor,f64)>,direct:Option<(Tensor,f64,Vec<Id>)>}
type ListenerWireKey=(Id,u64,u64);
struct ListenerWireReplay{epoch:u64,key:ListenerWireKey,wave:Tensor,residual:Tensor,actual:Tensor}
fn listener_wire_coverage(ops:&[ReplayOp])->BTreeSet<ListenerWireKey>{
    let mut covered=BTreeSet::new();for op in ops{if let ReplayOp::ListenerWireFeedback{action,offset,version,residual,..}=op{for j in 0..residual.size()[0] as u64{covered.insert((*action,*offset+j,*version));}}}covered
}
pub struct FixedReplay {listener_wire:Vec<ListenerWireReplay>,proposal_certificates:Vec<ProposalCertificateReplay>,pub working:Tensor,pub persistent:Tensor,port_geometry:Vec<PortReplay>, credits:BTreeMap<Id,Tensor>, geometry_credits:BTreeMap<Id,Tensor>,terminal_logits:BTreeMap<Id,Tensor>, sampled:BTreeSet<Id>,raw_proposals:BTreeSet<Id>, motor_scores:BTreeMap<Id,MotorReplayScore>, predictions:BTreeMap<Id,ReplayPrediction>, measurements:Vec<ReplayMeasure> }
fn snapshot_measurement(m:&Measurement)->Measurement {Measurement{mean:snapshot(&m.mean),ordered_moment:snapshot(&m.ordered_moment),position:snapshot(&m.position),region:m.region.clone(),channel_valid:snapshot(&m.channel_valid),sample_cost:m.sample_cost,duration:m.duration,quantization_bound:m.quantization_bound,phase:m.phase.as_ref().map(snapshot),samples:m.samples,precision:m.precision,terminal_boundary:m.terminal_boundary,pairs:m.pairs.snapshot()}}
fn physical_error(pred:&Tensor,actual:&Tensor,mask:&Tensor)->R<Tensor>{
    if pred.size()!=actual.size()||mask.size()!=actual.size()||mask.any().int64_value(&[])==0{return Err("no real matching physical measurement coordinates".into());}
    let m=mask.to_kind(pred.kind());Ok(((pred-actual.detach()).square()*&m).sum(pred.kind())/m.sum(pred.kind()))
}
fn pair_error(pred:&Tensor,actual:&Tensor,mask:&Tensor,bound:f64)->R<(Tensor,f64)>{
    if pred.size()!=actual.size()||mask.size()!=actual.size()||mask.any().int64_value(&[])==0{return Err("no actual matching measured pair coordinates".into());}
    let m=mask.to_kind(pred.kind());let n=m.sum(pred.kind()).double_value(&[]);
    let err=((pred-actual.detach()).abs()-bound).clamp_min(0.).square();Ok(((err*&m).sum(pred.kind()),n))
}
fn pooled_mean(xs:Vec<(Tensor,f64)>)->Option<Tensor>{if xs.is_empty(){None}else{let n=xs.iter().map(|(_,n)|n).sum::<f64>();let kind=xs[0].0.kind();Some(Tensor::stack(&xs.into_iter().map(|(t,_)|t).collect::<Vec<_>>(),0).sum(kind)/n)}}
fn mean_losses(xs:Vec<Tensor>)->Option<Tensor>{if xs.is_empty(){None}else{let kind=xs[0].kind();Some(Tensor::stack(&xs,0).mean(kind))}}
enum DeferredFields { Density(Tensor), Latents(Vec<Tensor>), Measured{phase:Option<Tensor>,norm:Option<Tensor>,values:Tensor} }
struct DeferredEvent { index:usize, fields:DeferredFields }
impl DeferredFields {
    fn tensors(&self)->Vec<&Tensor>{match self{Self::Density(t)=>vec![t],Self::Latents(v)=>v.iter().collect(),Self::Measured{phase,norm,values}=>phase.iter().chain(norm.iter()).chain(std::iter::once(values)).collect()}}
    fn materialize(&self,kind:&mut EventKind,data:&[f64])->R<()>{
        match (self,kind) {
            (Self::Density(_),k@EventKind::BehaviorDensity{..})=>{if data.len()!=1{return Err("deferred density extent".into())}if !data[0].is_finite(){*k=EventKind::Fault{context:"actual behavior density".into(),reason:"nonfinite log probability".into()};}else if let EventKind::BehaviorDensity{logp,..}=k{*logp=data[0];}},
            (Self::Latents(_),EventKind::ObservationChoice{raw_latents,..})=>{if data.iter().any(|v|!v.is_finite()){return Err("nonfinite actual control latents".into())}*raw_latents=data.to_vec();},
            (Self::Measured{phase,norm,..},EventKind::Measured{phase:out_phase,received_norm,measured_values,..})=>{if data.iter().any(|v|!v.is_finite()){return Err("nonfinite actual measurement log".into())}let n=phase.as_ref().map_or(0,Tensor::numel);*out_phase=data[..n].to_vec();let k=n+usize::from(norm.is_some());*received_norm=if norm.is_some(){data[n]}else{0.};*measured_values=data[k..].to_vec();},
            _=>return Err("deferred actual event type mismatch".into())
        }Ok(())
    }
}
#[derive(Clone,Copy)]
struct MotorCvScope{phase:u8,base:Option<f64>}
#[derive(Clone,Copy)]
struct RegisteredMotorCv{scope:MotorCvScope,intervenes:bool}
pub struct Session {
    pub model:Model,
    working:Tensor, persistent:Tensor,
    pub clocks:Clocks,
    sources:BTreeMap<Id,Source>,
    looking:Option<Looking>,
    proposal:Option<Proposed>, committed:Option<Committed>, flight:Option<Flight>,
    sent:Vec<Sent>, port:Utf8Port,
    actuals:BTreeMap<Id,Actual>,
    predictions:BTreeMap<Id,Prediction>,
    origins:BTreeMap<Id,OriginSnapshot>,
    credits:Vec<DecisionCredit>,
    /// Epoch index of each credit. Old graphs remain audit metadata only; after
    /// a real optimizer update new losses must be built from fresh causal replay.
    credit_epoch:Vec<u64>,
    outcomes:Vec<ActualOutcome>,historical_loss_sum:f64,historical_loss_count:u64,historical_physical_policy_loss_sum:f64,historical_physical_policy_loss_count:u64,
    measurements:Vec<ObservationTrace>, pending_information_credit:Vec<PendingInformationCredit>, pending_expression_credit:Vec<PendingExpressionCredit>,
    learned_outcomes:BTreeSet<usize>,
    events:Vec<Event>, deferred_enabled:bool, deferred:Vec<DeferredEvent>, hashed_events:usize,
    next_id:Id, epoch:u64, next_input_pair:u64, information_codec_version:u64,
    event_base:u64, history_sha256:String, closed_actual_ids:BTreeSet<Id>, port_open:bool,
    sent_base:u64,retired_ack_sha256:Option<String>,
    device_service_sha:Option<String>,causal_event_frontier:bool,terminal:Option<Id>,trial_start:Option<(u64,[(Option<f64>,usize);2])>,trial_correction:bool,risk_slot_bound:Option<usize>,trial_output_origin:u64,terminal_preference_anchors:Vec<TerminalPreferenceAnchor>,task_input:Option<Id>,task_input_received:bool,correction_feedback_source:Option<Id>,correction_feedback_received:bool,motor_cv_scope:Option<MotorCvScope>,motor_cv_registered:BTreeMap<Id,RegisteredMotorCv>,
    replay_initial_working:Tensor, replay_initial_persistent:Tensor, replay_ops:Vec<ReplayOp>,
}

fn scalar(t:&Tensor)->R<f64> {
    if t.numel()!=1 { return Err("expected scalar physical control".into()); }
    let v=t.double_value(&[]);
    if !v.is_finite() { return Err("nonfinite control scalar".into()); }
    Ok(v)
}
// Candidate acceptance consumes exactly the same scalar values, in
// existing group order, materialized with one detached f64 device transfer.
fn verified_loss_vector(groups:Vec<LossGroup>)->R<Vec<VerifiedLoss>>{
    if groups.is_empty(){return Ok(Vec::new())}
    if groups.iter().any(|g|g.loss.numel()!=1){return Err("candidate actual loss is not scalar".into())}
    let values=Tensor::stack(&groups.iter().map(|g|g.loss.detach().reshape([]).to_kind(Kind::Double)).collect::<Vec<_>>(),0).to_device(Device::Cpu);
    let values=Vec::<f64>::try_from(values).map_err(|e|e.to_string())?;
    if values.iter().any(|v|!v.is_finite()){return Err("nonfinite candidate actual loss".into())}
    Ok(groups.into_iter().zip(values).map(|(g,value)|VerifiedLoss{name:g.name,value}).collect())
}
fn snapshot(t:&Tensor)->Tensor { t.detach().copy() }
fn state_ok(t:&Tensor)->bool { (t.size()==[1,480,2,2,2]||t.size()==[1,486,2,2,2]||t.size()==[1,644,2,2,2]) && t.isfinite().all().int64_value(&[])!=0 }
fn v11_state(t:&Tensor)->bool{t.size()==[1,486,2,2,2]||t.size()==[1,644,2,2,2]}
fn finite_rows(t:&Tensor)->R<Vec<bool>>{let n=t.size().first().copied().ok_or("missing batch dimension")?;let bits=t.detach().reshape([n,-1]).isfinite().all_dim(1,false).to_kind(Kind::Int64).to_device(tch::Device::Cpu);Ok(Vec::<i64>::try_from(bits).map_err(|e|e.to_string())?.into_iter().map(|x|x!=0).collect())}
fn matching_verified(t:&Tensor,base:&Tensor,verified:bool)->bool{if verified{same_state_layout(t,base)}else{matching_state(t,base)}}
fn concatenate_read_bases(rows:&[crate::field::NativeReadBasis])->crate::field::NativeReadBasis{
    crate::field::NativeReadBasis{state:Tensor::cat(&rows.iter().map(|b|b.state.shallow_clone()).collect::<Vec<_>>(),0),view:Tensor::cat(&rows.iter().map(|b|b.view.shallow_clone()).collect::<Vec<_>>(),0),history:Tensor::cat(&rows.iter().map(|b|b.history.shallow_clone()).collect::<Vec<_>>(),0),brain:Tensor::cat(&rows.iter().map(|b|b.brain.shallow_clone()).collect::<Vec<_>>(),0)}
}
fn matching_state(t:&Tensor,base:&Tensor)->bool{state_ok(t)&&t.size()==base.size()&&t.kind()==base.kind()&&t.device()==base.device()}
fn same_state_layout(t:&Tensor,base:&Tensor)->bool{t.size()==base.size()&&t.kind()==base.kind()&&t.device()==base.device()}
fn finite_time(t:f64)->bool { t.is_finite() && t>=0. }
fn physical_len(nbits:usize,m:usize)->R<usize> {
    if m==0 { return Err("invalid physical grouping".into()); }
    let d=m.checked_mul(2).ok_or("physical grouping overflow")?;
    Ok(nbits.checked_add(d-1).ok_or("physical bit extent overflow")?/d)
}

fn replay_policy_parts(model:&Model,h:&Tensor,p:&ObservationPolicy)->R<(Tensor,Tensor)>{
    let selected=p.available.iter().find(|x|x.id==p.source).ok_or("actual source metadata missing")?;
    let n=selected.pairs;let (mut lp,geometry)=model.observation_logp_parts_with_evidence(h,n,selected.information_rate,selected.cost,selected.age,selected.relation,selected.evidence.as_ref(),&p.control)?;
    if p.source_sampled {
        let mut ids=Vec::new();let mut metadata=Vec::new();
        for v in &p.available {
            if v.pairs==0{continue;}ids.push(v.id);metadata.push((v.pairs,v.information_rate,v.cost,v.age,v.relation,v.evidence.as_ref()));
        }
        let i=ids.iter().position(|x|*x==p.source).ok_or("actual sampled source missing")?;
        lp=lp+model.observation_source_scores(h,&metadata)?.log_softmax(0,Kind::Double).get(i as i64);
    }Ok((lp,geometry))
}
fn replay_policy(model:&Model,h:&Tensor,p:&ObservationPolicy)->R<Tensor>{Ok(replay_policy_parts(model,h,p)?.0)}
fn zero_lp(h:&Tensor)->Tensor{h.sum(h.kind())*0.}
/// Query the prior physical intention's direct continuous motor field at only
/// the later actually observed demonstration coordinates. The demonstration
/// is not a next-character label; the actual quantization interval is respected
/// without pretending that a hard device round has a smooth derivative.
fn acquired_query_slots(p:&ReplayPrediction,m:&Measurement,pair_offset:u64)->Option<usize>{
    if p.drive_pair_offset!=pair_offset{return None;}acquired_slots(p.drive_slots,m,pair_offset)
}
fn acquired_slots(base_slots:usize,m:&Measurement,pair_offset:u64)->Option<usize>{
    let last=*m.region.iter().max()?;
    let pairs=(pair_offset as usize%DEVICE_PAIRS).checked_add(last)?.checked_add(1)?;
    let slots=pairs.checked_add(DEVICE_PAIRS-1)?/DEVICE_PAIRS;
    let slots=slots.max(base_slots);
    if slots>4096{None}else{Some(slots)}
}
fn project_demonstration(model:&Model,p:&ReplayPrediction,m:&Measurement,control:&Control,source_len:usize,pair_offset:u64)->R<Option<Tensor>>{
    // Query the same brain motor field at actual acquired teacher coordinates.
    // This does not enlarge the former actual drive or its policy likelihood.
    let Some(slots)=acquired_query_slots(p,m,pair_offset)else{return Ok(None)};
    project_motor_signal(&p.signal(model,slots)?,slots,m,pair_offset)
}
fn project_pairs(carrier:&Tensor,m:&Measurement,rows:&[i64])->Tensor{
    if let Some(phase)=m.pairs.phase.as_ref(){
        let idx=Tensor::from_slice(rows).to_device(carrier.device());let a=phase.index_select(0,&idx);
        let u=Tensor::stack(&[a.cos(),a.sin()],1);(carrier*&u).sum_dim_intlist(&[1i64][..],true,carrier.kind())*u
    }else{carrier.shallow_clone()}
}
fn project_motor(model:&Model,motor:&Tensor,slots:usize,m:&Measurement,_control:&Control,_source_len:usize,pair_offset:u64)->R<Option<Tensor>>{
    let z=model.motor_signal_at_pair(motor,slots,pair_offset as usize)?;project_motor_signal(&z,slots,m,pair_offset)
}
fn project_motor_signal(signal:&Tensor,slots:usize,m:&Measurement,pair_offset:u64)->R<Option<Tensor>>{
    let first=2*(pair_offset as usize%DEVICE_PAIRS);let capacity=slots*48-first;let z=signal.squeeze_dim(0);
    let predicted=z.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,capacity as i64).tanh().reshape([-1,2]);
    if m.pairs.local_pairs.iter().any(|p|*p>=capacity/2){return Err("acquired teacher pair beyond motor extent".into());}
    let ids=m.pairs.local_pairs.iter().map(|p|*p as i64).collect::<Vec<_>>();
    let idx=Tensor::from_slice(&ids).to_device(predicted.device());let rows=(0..ids.len() as i64).collect::<Vec<_>>();
    Ok(Some(project_pairs(&predicted.index_select(0,&idx),m,&rows)))
}
/// The existence of any genuinely acquired later physical pair certifies
/// earlier complete byte boundaries continued. No unseen waveform is used.
/// Actual termination requires the physically acquired terminal fact.
fn visible_boundaries(model:&Model,m:&Measurement,pair_offset:u64,slots:usize)->R<Vec<(usize,bool)>>{
    let Some(&last)=m.region.iter().max()else{return Ok(vec![])};
    let geometry=model.physical_grouping()?;let cap=slots*48-2*(pair_offset as usize%DEVICE_PAIRS);
    let terminal=m.terminal_boundary.filter(|e|e.nbits%8==0).map(|e|e.nbits/8);
    let mut out=Vec::new();for i in 1..=cap*geometry/8{
        let extent=(8*i+2*geometry-1)/(2*geometry);
        if terminal==Some(i){out.push((i,false));break}
        if extent<=last{out.push((i,true));}else{break}
    }Ok(out)
}
fn wire_overlap(w:&WireTeacher,m:&Measurement)->(Vec<i64>,Vec<i64>){
    let mut rows=Vec::new();let mut offsets=Vec::new();
    for (i,(&p,&v)) in m.pairs.global_pairs.iter().zip(&m.pairs.versions).enumerate(){if v==w.version&&p>=w.offset&&p-w.offset<w.carrier.size()[0] as u64{rows.push(i as i64);offsets.push((p-w.offset) as i64);}}
    (rows,offsets)
}
fn actual_wire_values(w:&WireTeacher,m:&Measurement,rows:&[i64],offsets:&[i64])->(Tensor,Tensor,Tensor){
    let ri=Tensor::from_slice(rows).to_device(w.carrier.device());let oi=Tensor::from_slice(offsets).to_device(w.carrier.device());
    let actual=project_pairs(&w.carrier.index_select(0,&oi),m,rows);let teacher=m.pairs.values.index_select(0,&ri).detach();let valid=m.pairs.valid.index_select(0,&ri);(actual,teacher,valid)
}
fn actual_wire_correction(model:&Model,predictions:&BTreeMap<Id,ReplayPrediction>,wire:&[WireTeacher],m:&Measurement,covered:&BTreeSet<ListenerWireKey>)->R<Option<(Tensor,f64)>>{
    let mut rebuilt=BTreeMap::new();let mut terms=Vec::new();
    for w in wire.iter().filter(|w|w.trainable){
        let (rows,offsets)=wire_overlap(w,m);let (rows,offsets):(Vec<_>,Vec<_>)=rows.into_iter().zip(offsets).filter(|(_,o)|!covered.contains(&(w.action,w.offset+*o as u64,w.version))).unzip();if rows.is_empty(){continue}
        let Some(p)=predictions.get(&w.action)else{continue};
        if !rebuilt.contains_key(&w.action){if let Some(x)=p.wave(model)?{rebuilt.insert(w.action,x);}}
        let Some(y)=rebuilt.get(&w.action)else{continue};
        let Some(start)=w.offset.checked_sub(p.drive.pair_offset as u64)else{continue};
        let indices=offsets.iter().map(|o|*o+start as i64).collect::<Vec<_>>();if indices.iter().any(|&j|j<0||j>=y.size()[0]){return Err("actual wire feedback exceeds its own sampled action".into());}
        let ix=Tensor::from_slice(&indices).to_device(y.device());let candidate=project_pairs(&y.index_select(0,&ix),m,&rows);
        let ri=Tensor::from_slice(&rows).to_device(y.device());let target=m.pairs.values.index_select(0,&ri).detach();let valid=m.pairs.valid.index_select(0,&ri);
        if valid.any().int64_value(&[])!=0{terms.push(pair_error(&candidate,&target,&valid,m.quantization_bound)?);}
    }
    if terms.is_empty(){return Ok(None)}let count=terms.iter().map(|(_,n)|n).sum();let kind=terms[0].0.kind();Ok(Some((Tensor::stack(&terms.into_iter().map(|(t,_)|t).collect::<Vec<_>>(),0).sum(kind),count)))
}
/// Same local lifted lattice; only carrier phase differs between actual input
/// and output physical offsets. Rotate proposed/actual output BACK to the
/// acquired input's coordinate before applying the actually measured phase.
fn echo_projection(carrier:&Tensor,e:&EchoTeacher,m:&Measurement,rows:&[i64])->Tensor{
    let local=rows.iter().map(|&i|m.pairs.local_pairs[i as usize] as i64).collect::<Vec<_>>();
    let idx=Tensor::from_slice(&local).to_device(carrier.device());let d=e.delta.index_select(0,&idx);let c=d.cos();let s=d.sin();let x=carrier.select(1,0);let y=carrier.select(1,1);
    let back=Tensor::stack(&[&c*&x+&s*&y,-&s*&x+&c*&y],1);project_pairs(&back,m,rows)
}
// The feasible set is derived only from actual selected physical projections,
// not from a raw source, hidden codepoint, model prediction or future read.
fn certify_echo_pairs(e:&EchoTeacher,m:&Measurement)->R<(Vec<CertifiedPair>,Vec<AcquiredSubset>,usize)>{
    let q=1usize<<e.grouping;let n=m.pairs.local_pairs.len();if n==0{return Ok((vec![],vec![],0))}
    let dev=m.pairs.values.device();let kind=m.pairs.values.kind();
    let indices=Tensor::from_slice(&m.pairs.local_pairs.iter().map(|&p|p as i64).collect::<Vec<_>>()).to_device(dev);
    let raw=(0..q*q).flat_map(|k|[(k/q) as i64,(k%q) as i64]).collect::<Vec<_>>();
    let grid=(Tensor::from_slice(&raw).to_device(dev).to_kind(kind)*2./(q-1) as f64-1.).reshape([1,(q*q) as i64,2]);
    let a=e.input_angles.index_select(0,&indices).reshape([-1,1]);let c=a.cos();let s=a.sin();let x=grid.select(2,0);let y=grid.select(2,1);
    let carriers=Tensor::stack(&[&c*&x-&s*&y,&s*&x+&c*&y],2)*&e.amplitude;
    let projected=if let Some(p)=m.pairs.phase.as_ref(){let u=Tensor::stack(&[p.cos(),p.sin()],1).unsqueeze(1);(&carriers*&u).sum_dim_intlist(&[2i64][..],true,kind)*u}else{carriers};
    // Conservative physical interval slack for operation-order roundoff.
    let tolerance=if kind==Kind::Double{1e-11}else{2e-6}* (1.+m.quantization_bound);
    let fits=(projected-m.pairs.values.unsqueeze(1)).abs().le(m.quantization_bound+tolerance).logical_or(&m.pairs.valid.unsqueeze(1).logical_not()).all_dim(2,false);
    let mask=Vec::<i64>::try_from(fits.to_kind(Kind::Int64).to_device(tch::Device::Cpu).reshape([-1])).map_err(|x|x.to_string())?;
    let mut remaining=e.remaining.borrow_mut();let mut found=Vec::new();let mut subsets=Vec::new();let mut contradictions=0;
    for (i,&local) in m.pairs.local_pairs.iter().enumerate(){if m.pairs.versions[i]!=e.version{continue}
        let r=remaining.entry(local).or_insert_with(||(0..q*q).collect());let previous=r.len();
        r.retain(|&k|mask[i*q*q+k]!=0);
        if previous>0&&r.is_empty(){contradictions+=1;e.owners.borrow_mut().withdrawn.insert(local);}
        if !r.is_empty()&&r.len()<previous{subsets.push(AcquiredSubset{local,previous,members:r.iter().copied().collect()});}
        if previous>1&&r.len()==1{let k=*r.iter().next().unwrap();let coord=|d:usize|2.*d as f64/(q-1) as f64-1.;found.push(CertifiedPair{local,value:[coord(k/q),coord(k%q)],grid:[(k/q) as i64,(k%q) as i64]});}
    }
    Ok((found,subsets,contradictions))
}
fn subset_evidence_event(e:&EchoTeacher,decision:Id,subsets:&[AcquiredSubset])->Option<EventKind>{
    (!subsets.is_empty()).then(||EventKind::AcquiredPhysicalSubsets{source:e.source,decision,version:e.version,local_pairs:subsets.iter().map(|s|s.local).collect(),before:subsets.iter().map(|s|s.previous).collect(),after:subsets.iter().map(|s|s.members.len()).collect()})
}
/// Verify snapshots against later *contradictions* only. Never refine their
/// candidates using future evidence; the exact list is frozen at acquisition.
fn subset_targets(e:&EchoTeacher,subsets:&[AcquiredSubset],h:&Tensor)->R<Option<(Vec<i64>,Vec<usize>,Tensor)>>{
    let q=1usize<<e.grouping;let mut local=Vec::new();let mut counts=Vec::new();let mut ix=Vec::new();let mut grid=Vec::new();
    let remaining=e.remaining.borrow();
    for s in subsets{
        if s.local>=e.output_angles.size()[0] as usize||s.members.is_empty()||s.members.len()>=s.previous||s.previous>q*q||s.members.iter().any(|&k|k>=q*q)||s.members.windows(2).any(|x|x[0]>=x[1]){return Err("invalid actual acquired subset snapshot".into())}
        // A contradiction withdraws even historical support. A later
        // valid refinement never replaces this earlier set.
        let Some(final_set)=remaining.get(&s.local).filter(|r|!r.is_empty())else{continue};
        if !final_set.iter().all(|k|s.members.binary_search(k).is_ok()){return Err("actual acquired subsets not nested".into())}
        local.push(s.local as i64);counts.push(s.members.len());
        for &k in &s.members{ix.push(s.local as i64);grid.extend([(k/q) as i64,(k%q) as i64]);}
    }
    if local.is_empty(){return Ok(None)}
    let ix=Tensor::from_slice(&ix).to_device(h.device());let a=e.output_angles.index_select(0,&ix);let c=a.cos();let s=a.sin();
    let t=(Tensor::from_slice(&grid).to_device(h.device()).to_kind(h.kind())*2./(q-1) as f64-1.).reshape([-1,2]);
    let x=t.select(1,0);let y=t.select(1,1);let target=Tensor::stack(&[&c*&x-&s*&y,&s*&x+&c*&y],1)*&e.amplitude;
    Ok(Some((local,counts,target)))
}
fn register_echo_boundaries(model:&Model,e:&EchoTeacher,decision:Id,m:&Measurement)->R<()>{
    if let Some(slots)=acquired_slots(1,m,e.output_offset){let mut owners=e.owners.borrow_mut();
        for (i,go) in visible_boundaries(model,m,e.output_offset,slots)?{
            match owners.boundary_first.get(&i){Some(&(_,old)) if old!=go=>return Err("contradictory actual acquired echo boundary".into()),Some(_)=>{},None=>{owners.boundary_first.insert(i,(decision,go));}}
        }
    }Ok(())
}
fn scratch_echo_boundaries(model:&Model,e:&EchoTeacher,decision:Id,m:&Measurement,slots:usize)->R<Vec<(usize,bool)>>{
    let owners=e.owners.borrow();Ok(visible_boundaries(model,m,e.output_offset,slots)?.into_iter().filter(|(i,go)|!owners.boundary.contains_key(i)&&owners.boundary_first.get(i)==Some(&(decision,*go))).collect())
}
fn proposal_certificate_slots(model:&Model,e:&EchoTeacher,cert:&[CertifiedPair],edges:&[(usize,bool)],fallback:usize)->R<usize>{
    let grouping=model.physical_grouping()?;let n=cert.iter().map(|p|p.local+1).chain(edges.iter().map(|(b,_)|(8*b+2*grouping-1)/(2*grouping))).max().unwrap_or(0);
    Ok(fallback.max((e.output_offset as usize%DEVICE_PAIRS+n+DEVICE_PAIRS-1)/DEVICE_PAIRS).max(1))
}
fn joint_verified_boundaries<'a>(acquired:&'a[(usize,bool)],external:&'a[(usize,bool)])->R<&'a[(usize,bool)]>{
    if external.is_empty(){return Ok(acquired)}
    if acquired.iter().any(|(i,go)|external.get(i.saturating_sub(1))!=Some(&(*i,*go))){return Err("actual acquired and factual listener extent contradict".into())}
    Ok(external)
}
fn joint_certificate_slots(model:&Model,e:&EchoTeacher,subsets:&[AcquiredSubset],edges:&[(usize,bool)],fallback:usize)->R<usize>{
    let grouping=model.physical_grouping()?;let n=subsets.iter().map(|p|p.local+1).chain(edges.iter().map(|(b,_)|(8*b+2*grouping-1)/(2*grouping))).max().unwrap_or(0);
    Ok(fallback.max((e.output_offset as usize%DEVICE_PAIRS+n+DEVICE_PAIRS-1)/DEVICE_PAIRS).max(1))
}
/// Factual linear projection directions before one H. Per local physical
/// pair leverage shares exactly one unit of weight per independent rank.
fn same_h_projection(e:&EchoTeacher,past:&[(Id,Measurement)],proofs:&BTreeSet<Id>,withdrawn:&BTreeSet<usize>)->R<Option<SameHProjection>>{
    let dev=e.delta.device();let kind=Kind::Double;let mut owners=Vec::new();let mut local=Vec::new();let mut vals=Vec::new();let mut ops=Vec::new();let mut bounds=Vec::new();
    for (id,m) in past.iter().filter(|(id,_)|proofs.contains(id)){
        let selected=m.pairs.local_pairs.iter().enumerate().filter_map(|(i,&j)|(!withdrawn.contains(&j)&&m.pairs.versions.get(i)==Some(&e.version)).then_some((i as i64,j as i64))).collect::<Vec<_>>();
        if selected.is_empty(){continue}
        let n=selected.len() as i64;let ri=Tensor::from_slice(&selected.iter().map(|x|x.0).collect::<Vec<_>>()).to_device(dev);
        let li=Tensor::from_slice(&selected.iter().map(|x|x.1).collect::<Vec<_>>()).to_device(dev);
        let a=e.delta.index_select(0,&li).to_kind(kind);let c=a.cos();let t=a.sin();
        let back=Tensor::stack(&[Tensor::stack(&[c.shallow_clone(),t.shallow_clone()],1),Tensor::stack(&[-&t,c],1)],1);
        let project=if let Some(phase)=m.pairs.phase.as_ref(){let a=phase.index_select(0,&ri).to_kind(kind);let u=Tensor::stack(&[a.cos(),a.sin()],1);u.unsqueeze(2)*u.unsqueeze(1)}else{Tensor::eye(2,(kind,dev)).unsqueeze(0).expand([n,2,2],true)};
        let mask=m.pairs.valid.index_select(0,&ri).to_kind(kind);
        let op=project.bmm(&back)*mask.unsqueeze(-1);
        vals.push(m.pairs.values.index_select(0,&ri).to_kind(kind));ops.push(op);owners.push(*id);
        local.extend(selected.iter().map(|x|x.1));bounds.extend(std::iter::repeat_n(m.quantization_bound,n as usize));
    }
    if local.is_empty(){return Ok(None)}
    let operator=Tensor::cat(&ops,0);let values=Tensor::cat(&vals,0);let rows=operator.reshape([-1,2]);
    let ix=Tensor::from_slice(&local).to_device(dev).reshape([-1,1]).expand([-1,2],true).reshape([-1]);
    let count=e.delta.numel() as i64;let gram=Tensor::zeros([count,4],(kind,dev)).index_add(0,&ix,&(rows.unsqueeze(2)*rows.unsqueeze(1)).reshape([-1,4])).reshape([count,2,2]);
    let a=gram.select(1,0).select(1,0);let b=gram.select(1,0).select(1,1);let c=gram.select(1,1).select(1,1);
    let trace=&a+&c;let det=&a*&c-b.square();
    let rank2=det.gt_tensor(&(trace.square()*64.*f64::EPSILON));let positive=trace.gt(0.);
    // Numerical rank is not a claim of uniquely observable lattice value.
    let det_safe=det.where_self(&rank2,&Tensor::ones_like(&det));
    let inv2=Tensor::stack(&[Tensor::stack(&[c.shallow_clone(),-&b],1),Tensor::stack(&[-&b,a.shallow_clone()],1)],1)/det_safe.reshape([-1,1,1]);
    let trace_safe=trace.where_self(&positive,&Tensor::ones_like(&trace));let inv1=&gram/trace_safe.square().reshape([-1,1,1]);
    let inverse=inv2.where_self(&rank2.reshape([-1,1,1]),&inv1);
    let raw=(rows.unsqueeze(1).bmm(&inverse.index_select(0,&ix)).squeeze_dim(1)*&rows).sum_dim_intlist(&[1i64][..],false,kind);
    if raw.isfinite().all().int64_value(&[])!=1||raw.lt(-1e-7).logical_or(&raw.gt(1.+1e-7)).any().int64_value(&[])!=0{return Err("actual projection leverage invalid".into())}
    let rank=(positive.to_kind(kind)+rank2.to_kind(kind)).sum(kind).double_value(&[]);
    if rank<=0.{return Ok(None)}
    let slots=((e.output_offset as usize%DEVICE_PAIRS+1+*local.iter().max().unwrap() as usize+DEVICE_PAIRS-1)/DEVICE_PAIRS).max(1);
    Ok(Some(SameHProjection{owners,local,operator:operator.detach(),values:values.detach(),bound:Tensor::from_slice(&bounds).to_device(dev).reshape([-1,1]),weight:raw.clamp(0.,1.).reshape([-1,2]).detach(),rank,slots}))
}
fn same_h_projection_loss(signal:&Tensor,e:&EchoTeacher,p:&SameHProjection)->R<(Tensor,f64,Vec<Id>)>{
    let first=2*(e.output_offset as usize%DEVICE_PAIRS);let capacity=signal.size()[1] as usize*48-first;
    if p.local.iter().any(|&j|j<0||j as usize>=capacity/2){return Err("same-H actual projection exceeds physical output extent".into())}
    let raw=signal.squeeze_dim(0).narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,capacity as i64).tanh().reshape([-1,2]);
    let y=raw.index_select(0,&Tensor::from_slice(&p.local).to_device(signal.device())).to_kind(Kind::Double);
    let predicted=p.operator.bmm(&y.unsqueeze(-1)).squeeze_dim(-1);
    let loss=(((predicted-&p.values).abs()-&p.bound).clamp_min(0.).square()*&p.weight).sum(Kind::Double);
    Ok((loss,p.rank,p.owners.clone()))
}
fn joint_certificate_terms(model:&Model,arena:&mut Option<(&mut EvidenceArena,usize)>,p:&mut ProposalCertificateReplay,signal:&Tensor,e:&EchoTeacher,subsets:&[AcquiredSubset],boundaries:&[(usize,bool)],intent:&Tensor,direct:Option<&SameHProjection>)->R<()>{
    if let Some((local,counts,target))=subset_targets(e,subsets,intent)?{
        if let Some((a,row))=arena.as_mut(){a.subsets.push(AcquiredSubsetJob{row:*row,id:p.action,epoch:p.epoch,proposal:true,intent:intent.detach(),signal:signal.shallow_clone(),offset:e.output_offset as usize,local,counts,target,radius:e.radius});}
        else{p.mass=Some(model.acquired_subset_nll_batch(&[signal],&[e.output_offset as usize],&[local],&[counts],&[target],&[e.radius])?.pop().ok_or("missing actual joint mass")?);}
    }
    if !boundaries.is_empty(){p.boundary=replay_boundary(model,arena,p.action,BoundaryKind::PriorPort,signal,e.output_offset as usize,boundaries.to_vec())?;}
    if let Some(d)=direct{p.direct=Some(same_h_projection_loss(signal,e,d)?);}
    Ok(())
}
fn relative_examples(model:&Model,signal:&Tensor,e:&EchoTeacher,slots:usize,certified:&[CertifiedPair],score:bool)->R<(Vec<RelativeExample>,Option<(Tensor,f64)>,Option<(Tensor,f64)>)>{
    let remaining=e.remaining.borrow();let certified=certified.iter().copied().filter(|p|remaining.get(&p.local).is_some_and(|r|r.len()==1)).collect::<Vec<_>>();if certified.is_empty(){return Ok((vec![],None,None))}
    let first=2*(e.output_offset as usize%DEVICE_PAIRS);let cap=slots*48-first;
    let y=signal.squeeze_dim(0).narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,cap as i64).tanh().reshape([-1,2]);
    if certified.iter().any(|p|p.local>=cap/2){return Err("certified relative teacher beyond actual acquired output extent".into())}
    let ix=Tensor::from_slice(&certified.iter().map(|p|p.local as i64).collect::<Vec<_>>()).to_device(y.device());let y=y.index_select(0,&ix);
    let a=e.output_angles.index_select(0,&ix);let c=a.cos();let s=a.sin();let x=y.select(1,0);let yy=y.select(1,1);
    let canonical=Tensor::stack(&[&c*&x+&s*&yy,-&s*&x+&c*&yy],1)/&e.amplitude;
        let target=(Tensor::from_slice(&certified.iter().flat_map(|p|p.grid).collect::<Vec<_>>()).to_device(y.device()).to_kind(y.kind())*2./((1usize<<e.grouping)-1) as f64-1.).reshape([-1,2]);
    let tx=target.select(1,0);let ty=target.select(1,1);let physical=Tensor::stack(&[&c*&tx-&s*&ty,&s*&tx+&c*&ty],1)*&e.amplitude;
    let local=certified.iter().map(|p|p.local as i64).collect::<Vec<_>>();let (likelihood,risk)=if score{(Some(model.certified_wire_logmass(signal,e.output_offset as usize,&local,&physical,e.radius)?),Some(model.certified_wire_risk_bound(signal,e.output_offset as usize,&local,&physical,e.radius)?))}else{(None,None)};
    Ok((certified.iter().enumerate().map(|(i,p)|RelativeExample{complete:false,source:e.source,version:e.version,grouping:e.grouping,local:p.local,prediction:canonical.get(i as i64),target:p.value}).collect(),likelihood,risk))
}
// The full external echo is independently verified only after true actual
// end boundary and unique observation of every physical pair. A hash of the
// already externally verified source checks transport equality; source bytes
// never generate any target coordinate. No model action or receipt is created.
fn complete_verified_echo(e:&EchoTeacher,m:&Measurement,pre_action_evidence:bool)->R<Option<Arc<VerifiedEcho>>>{
    if let Some(b)=m.terminal_boundary{if b.version==e.version&&b.end_pair==e.input_offset+e.input_angles.size()[0] as u64{e.boundary.set(Some(b));}}
    if e.complete.get(){return Ok(None)}
    let (Some(boundary),Some(digest),Some(elapsed))=(e.boundary.get(),e.expected_digest.as_ref(),e.forecast_elapsed)else{return Ok(None)};
    let n=e.input_angles.size()[0] as usize;
    if boundary.nbits==0||boundary.nbits%8!=0||physical_len(boundary.nbits,e.grouping)?!=n{return Ok(None)}
    let q=1usize<<e.grouping;let remaining=e.remaining.borrow();let mut grid=Vec::with_capacity(2*n);
    for j in 0..n{let Some(r)=remaining.get(&j).filter(|r|r.len()==1)else{return Ok(None)};let k=*r.iter().next().unwrap();grid.extend([(k/q) as i64,(k%q) as i64]);}
    let block=match e.codec.carrier(&grid,e.output_offset).and_then(|carrier|PhysicalBlock::new(carrier,SourceFormat::Utf8,boundary.nbits,e.output_offset,e.version)){Ok(b)=>b,Err(reason)=>{drop(remaining);for (local,r) in e.remaining.borrow_mut().iter_mut(){r.clear();e.owners.borrow_mut().withdrawn.insert(*local);}e.complete.set(true);return Err(reason)}};
    let raw=e.codec.decode(&block);if !raw.as_ref().is_ok_and(|raw|raw.strict_text().is_ok()&&Sha256::digest(&raw.data).as_slice()==digest.as_slice()){drop(remaining);for (local,r) in e.remaining.borrow_mut().iter_mut(){r.clear();e.owners.borrow_mut().withdrawn.insert(*local);}e.complete.set(true);return Err("fully acquired external echo physical proof contradicts verified source; all relative and likelihood certificates withdrawn".into());}
    e.complete.set(true);Ok(Some(Arc::new(VerifiedEcho{block,elapsed,pre_action_evidence})))
}
fn full_certificate(e:&EchoTeacher,w:&VerifiedEcho)->R<(Vec<CertifiedPair>,Vec<(usize,bool)>)>{
    let n=w.block.pair_count();let q=1usize<<e.grouping;let r=e.remaining.borrow();let mut cert=Vec::with_capacity(n);
    for j in 0..n{let k=*r.get(&j).filter(|x|x.len()==1).and_then(|x|x.iter().next()).ok_or("withdrawn complete physical certificate")?;let f=|x:usize|2.*x as f64/(q-1) as f64-1.;cert.push(CertifiedPair{local:j,value:[f(k/q),f(k%q)],grid:[(k/q) as i64,(k%q) as i64]});}
    let bytes=w.block.nbits/8;Ok((cert,(1..=bytes).map(|j|(j,j<bytes)).collect()))
}
fn certificate_target(e:&EchoTeacher,cert:&[CertifiedPair],h:&Tensor)->Tensor{
    let ix=Tensor::from_slice(&cert.iter().map(|p|p.local as i64).collect::<Vec<_>>()).to_device(h.device());
    let a=e.output_angles.index_select(0,&ix);let c=a.cos();let s=a.sin();
    let t=(Tensor::from_slice(&cert.iter().flat_map(|p|p.grid).collect::<Vec<_>>()).to_device(h.device()).to_kind(h.kind())*2./((1usize<<e.grouping)-1) as f64-1.).reshape([-1,2]);
    let x=t.select(1,0);let y=t.select(1,1);Tensor::stack(&[&c*&x-&s*&y,&s*&x+&c*&y],1)*&e.amplitude
}
struct ExpressionCreditWork {
    row:usize,trace:usize,decision:Id,source:Id,complete:bool,
    before:Tensor,after:Tensor,slots:usize,offset:usize,local:Vec<i64>,target:Tensor,radius:f64,boundaries:Vec<(usize,bool)>,subset_counts:Option<Vec<usize>>,
}
fn expression_credit_work(row:usize,trace_index:usize,entry:&PendingExpressionCredit,trace:&ObservationTrace)->R<Option<ExpressionCreditWork>>{
    let (Some(before),Some(after))=(trace.info_before.as_ref(),trace.info_after.as_ref())else{return Ok(None)};
    let e=&entry.binding;let full=entry.full.as_deref();
    let (local,target,boundaries,subset_counts)=if let Some(w)=full{
        if e.remaining.borrow().values().any(|r|r.is_empty()){return Ok(None)}
        let (pairs,b)=full_certificate(e,w)?;(pairs.iter().map(|p|p.local as i64).collect::<Vec<_>>(),w.block.carrier.shallow_clone(),b,None)
    }else{let Some((local,counts,target))=subset_targets(e,&entry.subsets,before)?else{return Ok(None)};(local,target,vec![],Some(counts))};
    if local.is_empty(){return Ok(None)}
    let slots=(e.output_offset as usize%DEVICE_PAIRS+local.iter().map(|&p|p as usize+1).max().unwrap()+DEVICE_PAIRS-1)/DEVICE_PAIRS;
    Ok(Some(ExpressionCreditWork{row,trace:trace_index,decision:trace.decision,source:e.source,complete:full.is_some(),before:before.shallow_clone(),after:after.shallow_clone(),slots,offset:e.output_offset as usize,local,target,radius:e.radius,boundaries,subset_counts}))
}
fn external_echo_event(e:&EchoTeacher,decision:Id,w:&VerifiedEcho)->EventKind{
    EventKind::VerifiedExternalEcho{source:e.source,decision,version:e.version,pairs:w.block.pair_count(),nbits:w.block.nbits,forecast_elapsed:w.elapsed,actual_external_success:true,pre_action_evidence:w.pre_action_evidence}
}
fn relative_evidence_event(e:&EchoTeacher,decision:Id,certified:&[CertifiedPair],contradictions:usize)->Option<EventKind>{
    if certified.is_empty()&&contradictions==0{return None}Some(EventKind::RelativeTeacherEvidence{source:e.source,decision,version:e.version,grouping:e.grouping,local_pairs:certified.iter().map(|p|p.local).collect(),canonical_values:certified.iter().flat_map(|p|p.value).collect(),contradictions})
}
fn echo_motor(model:&Model,motor:&Tensor,e:&EchoTeacher,m:&Measurement,slots:usize)->R<Tensor>{
    let z=model.motor_signal_at_pair(motor,slots,e.output_offset as usize)?;echo_motor_signal(&z,e,m,slots)
}
fn echo_motor_signal(signal:&Tensor,e:&EchoTeacher,m:&Measurement,slots:usize)->R<Tensor>{
    let first=2*(e.output_offset as usize%DEVICE_PAIRS);let cap=slots*48-first;let z=signal.squeeze_dim(0);
    let y=z.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,cap as i64).tanh().reshape([-1,2]);
    let ids=m.pairs.local_pairs.iter().map(|p|*p as i64).collect::<Vec<_>>();if ids.iter().any(|i|*i>=y.size()[0]){return Err("actual echo read exceeds proposed physical extent".into());}
    let ix=Tensor::from_slice(&ids).to_device(y.device());let rows=(0..ids.len() as i64).collect::<Vec<_>>();Ok(echo_projection(&y.index_select(0,&ix),e,m,&rows))
}
fn echo_overlap(w:&WireTeacher,e:&EchoTeacher,m:&Measurement)->(Vec<i64>,Vec<i64>){
    let mut rows=Vec::new();let mut offsets=Vec::new();
    for (i,&j) in m.pairs.local_pairs.iter().enumerate(){let p=e.output_offset+j as u64;if m.pairs.versions[i]==e.version&&w.version==e.version&&p>=w.offset&&p-w.offset<w.carrier.size()[0] as u64{rows.push(i as i64);offsets.push((p-w.offset) as i64);}}
    (rows,offsets)
}
fn echo_actual_values(w:&WireTeacher,e:&EchoTeacher,m:&Measurement,rows:&[i64],offsets:&[i64])->(Tensor,Tensor,Tensor){
    let ri=Tensor::from_slice(rows).to_device(w.carrier.device());let oi=Tensor::from_slice(offsets).to_device(w.carrier.device());
    (echo_projection(&w.carrier.index_select(0,&oi),e,m,rows),m.pairs.values.index_select(0,&ri).detach(),m.pairs.valid.index_select(0,&ri))
}
fn echo_actual_events(source:Id,decision:Id,e:&EchoTeacher,m:&Measurement)->R<Vec<EventKind>>{
    let mut events=Vec::new();for w in &e.wire{let(rows,off)=echo_overlap(w,e,m);if rows.is_empty(){continue}let(a,t,v)=echo_actual_values(w,e,m,&rows,&off);let d=&a-&t;let r=d.sign()*(d.abs()-m.quantization_bound).clamp_min(0.)*v.to_kind(d.kind());
        let vec=|x:&Tensor|Vec::<f64>::try_from(x.detach().to_device(tch::Device::Cpu).to_kind(Kind::Double).reshape([-1])).map_err(|e|e.to_string());
        events.push(EventKind::ActualWireDifference{source,action:w.action,global_pairs:rows.iter().map(|&i|e.output_offset+m.pairs.local_pairs[i as usize] as u64).collect(),actual_projection:vec(&a)?,teacher_projection:vec(&t)?,signed_residual:vec(&r)?,quantization_bound:m.quantization_bound,trainable:w.trainable&&e.prior_measures.get(&w.action).is_some_and(|set|set.contains(&decision))});
    }Ok(events)
}
fn echo_wire_correction(model:&Model,predictions:&BTreeMap<Id,ReplayPrediction>,e:&EchoTeacher,m:&Measurement,decision:Id,covered:&BTreeSet<ListenerWireKey>)->R<Option<(Tensor,f64)>>{
    let mut rebuilt=BTreeMap::new();let mut terms=Vec::new();
    for w in e.wire.iter().filter(|w|w.trainable&&e.prior_measures.get(&w.action).is_some_and(|set|set.contains(&decision))){let(rows,offsets)=echo_overlap(w,e,m);let (rows,offsets):(Vec<_>,Vec<_>)=rows.into_iter().zip(offsets).filter(|(_,o)|!covered.contains(&(w.action,w.offset+*o as u64,w.version))).unzip();if rows.is_empty(){continue}
        let Some(p)=predictions.get(&w.action)else{continue};if !rebuilt.contains_key(&w.action){if let Some(x)=p.wave(model)?{rebuilt.insert(w.action,x);}}
        let Some(y)=rebuilt.get(&w.action)else{continue};let Some(start)=w.offset.checked_sub(p.drive.pair_offset as u64)else{continue};
        let indices=offsets.iter().map(|o|*o+start as i64).collect::<Vec<_>>();if indices.iter().any(|&j|j<0||j>=y.size()[0]){return Err("echo feedback exceeds actual sampled action".into())}
        let ix=Tensor::from_slice(&indices).to_device(y.device());let candidate=echo_projection(&y.index_select(0,&ix),e,m,&rows);let ri=Tensor::from_slice(&rows).to_device(y.device());let target=m.pairs.values.index_select(0,&ri).detach();let valid=m.pairs.valid.index_select(0,&ri);if valid.any().int64_value(&[])!=0{terms.push(pair_error(&candidate,&target,&valid,m.quantization_bound)?);}
    }
    if terms.is_empty(){return Ok(None)}let count=terms.iter().map(|(_,n)|n).sum();let kind=terms[0].0.kind();Ok(Some((Tensor::stack(&terms.into_iter().map(|(t,_)|t).collect::<Vec<_>>(),0).sum(kind),count)))
}
fn echo_legacy(model:&Model,predictions:&BTreeMap<Id,ReplayPrediction>,e:&EchoTeacher,m:&Measurement,decision:Id)->R<(Option<Tensor>,Option<(Tensor,f64)>)>{
    let Some(p)=e.legacy.filter(|id|e.prior_measures.get(id).is_some_and(|set|set.contains(&decision))).and_then(|id|predictions.get(&id))else{return Ok((None,None))};
    let Some(slots)=acquired_slots(p.drive_slots,m,e.output_offset)else{return Ok((None,None))};
    // Echo boundary evidence has exactly one owner (actual proposal or
    // earliest acquired scratch). The legacy observed projection remains
    // separate physical evidence, but must not supervise the same boundary.
    let signal=p.signal(model,slots)?;let y=echo_motor_signal(&signal,e,m,slots)?;Ok((Some(y),None))
}
struct ProposalDensity{drive:DriveDensity,intervention:Tensor,logit:Tensor,signal:Tensor}
/// Actual continuous Gaussian score evaluated at the factual rounded raw
/// sample. The discrete continuation and intervention score is unchanged.
#[derive(Clone,Copy)]
struct CvDriveExtent{length:usize,ended:bool,nbits:usize,pair_offset:usize,slots:usize}
struct MotorCvReplay{before:Tensor,intent:Tensor,natural_view:Tensor,natural_risk_logit:Tensor,drive:CvDriveExtent,elapsed:f64,intervenes:bool,factual_logit:Tensor,current_logit:Tensor}
struct MotorPathScore{mean:Tensor,scale:Tensor,raw_fact:Tensor,mean_fact:Tensor,scale_fact:Tensor,choice:Tensor,choice_fact:Tensor}
struct MotorReplayScore{path:Vec<MotorPathScore>,mean:Tensor,scale:Tensor,boundary:Tensor,intervention:Tensor,conditional:Tensor,raw_fact:Tensor,mean_fact:Tensor,scale_fact:Tensor,intent_audit:Option<Tensor>,cv:Option<MotorCvReplay>}
impl MotorReplayScore{
    fn from_density(d:&ProposalDensity,actual:&Drive,intent:&Intent,before:&Tensor,forecast:&Forecast,elapsed:f64,intervenes:bool,factual_logit:Option<&Tensor>,model:&Model)->R<Option<Self>>{
        if model.operator_version<18||actual.raw.is_none(){return Ok(None)}
        let raw=actual.refinement.first().map(|r|&r.before).unwrap_or_else(||actual.raw.as_ref().unwrap());
        let mean=d.drive.normal_mean.as_ref().ok_or("missing actual replay normal mean")?;
        let scale=d.drive.scale.as_ref().ok_or("missing actual replay normal scale")?;
        let mean_fact=actual.behavior_mean.as_ref().ok_or("missing factual sampled motor mean")?;
        let scale_fact=actual.behavior_scale.as_ref().ok_or("missing factual sampled motor scale")?;
        if raw.size()!=mean.size()||raw.size()!=mean_fact.size()||scale.numel()!=1||scale_fact.numel()!=1{return Err("invalid factual actual Gaussian motor coordinates".into())}
        let cv=factual_logit.map(|fact|{let (nv,nr)=model.control_variate_natural(forecast);MotorCvReplay{before:before.shallow_clone(),intent:intent.state.shallow_clone(),natural_view:nv,natural_risk_logit:nr,drive:CvDriveExtent{length:actual.length,ended:actual.ended,nbits:actual.nbits,pair_offset:actual.pair_offset,slots:actual.slots},elapsed,intervenes,factual_logit:fact.detach(),current_logit:d.logit.shallow_clone()}});
        if d.drive.path.len()!=actual.refinement.len()||d.drive.path_choice.len()!=actual.refinement.len(){return Err("actual refinement density path mismatch".into())}let path=d.drive.path.iter().zip(&d.drive.path_choice).zip(&actual.refinement).map(|(((mean,scale),choice),r)|MotorPathScore{mean:mean.shallow_clone(),scale:scale.shallow_clone(),raw_fact:r.after.detach(),mean_fact:r.behavior_mean.detach(),scale_fact:r.behavior_scale.detach(),choice:choice.shallow_clone(),choice_fact:r.behavior_choice.detach()}).collect();Ok(Some(Self{path,mean:mean.shallow_clone(),scale:scale.shallow_clone(),boundary:d.drive.discrete.shallow_clone(),intervention:d.intervention.shallow_clone(),conditional:&d.drive.discrete+&d.intervention,raw_fact:raw.detach(),mean_fact:mean_fact.detach(),scale_fact:scale_fact.detach(),intent_audit:(std::env::var("UNDEFINED_VERIFY_SYSTEM_GRAPH").ok().as_deref()==Some("1")).then(||intent.state.detach()),cv}))
    }
}
struct ReplayCursor{listener_wire:Vec<ListenerWireReplay>,listener_coverage:BTreeSet<ListenerWireKey>,proposal_certificates:Vec<ProposalCertificateReplay>,working:Tensor,persistent:Tensor,credits:BTreeMap<Id,Tensor>,geometry_credits:BTreeMap<Id,Tensor>,terminal_logits:BTreeMap<Id,Tensor>,sampled_ids:BTreeSet<Id>,raw_proposals:BTreeSet<Id>,motor_scores:BTreeMap<Id,MotorReplayScore>,predictions:BTreeMap<Id,ReplayPrediction>,port_motor:BTreeMap<Id,(Tensor,Drive)>,measures:Vec<ReplayMeasure>,port_geometry:Vec<PortReplay>,sensor_prior:BTreeMap<Id,(Tensor,Option<Tensor>)>,teacher_prior:BTreeMap<Id,(Tensor,BTreeSet<usize>)>,last_intent:Option<(Tensor,Intent)>}
impl ReplayCursor{
    fn new(initial:&Tensor,persistent:&Tensor,listener_coverage:BTreeSet<ListenerWireKey>)->Self{Self{listener_wire:Vec::new(),listener_coverage,proposal_certificates:Vec::new(),working:initial.shallow_clone(),persistent:persistent.shallow_clone(),credits:BTreeMap::new(),geometry_credits:BTreeMap::new(),terminal_logits:BTreeMap::new(),sampled_ids:BTreeSet::new(),raw_proposals:BTreeSet::new(),motor_scores:BTreeMap::new(),predictions:BTreeMap::new(),port_motor:BTreeMap::new(),measures:Vec::new(),port_geometry:Vec::new(),sensor_prior:BTreeMap::new(),teacher_prior:BTreeMap::new(),last_intent:None}}
    fn finish(self)->FixedReplay{FixedReplay{listener_wire:self.listener_wire,proposal_certificates:self.proposal_certificates,working:self.working,persistent:self.persistent,credits:self.credits,geometry_credits:self.geometry_credits,terminal_logits:self.terminal_logits,sampled:self.sampled_ids,raw_proposals:self.raw_proposals,motor_scores:self.motor_scores,predictions:self.predictions,measurements:self.measures,port_geometry:self.port_geometry}}
}
enum ReplayReady{None,ProposalCertificateSignal(Tensor),Command(Tensor),Think(Tensor),Intent(Intent),Output(Tensor),Sensor(Measurement,crate::field::ObservationUpdate,Option<Tensor>,Option<Tensor>,Option<Tensor>),Request(Tensor,Option<Tensor>),Proposal(Forecast,Option<ProposalDensity>),PortSignals(Tensor,Option<Tensor>)}
#[derive(Hash,PartialEq,Eq)]
enum RepresentationFormatKey{Bits,Utf8,Bytes,Tensor(String,Vec<usize>)}
#[derive(Hash,PartialEq,Eq)]
struct RepresentationKey{data:Vec<u8>,nbits:usize,format:RepresentationFormatKey,offset:u64,dictionary_cached:bool}
impl RepresentationKey{fn new(p:&Presentation)->Self{let format=match &p.raw.format{SourceFormat::Bits=>RepresentationFormatKey::Bits,SourceFormat::Utf8=>RepresentationFormatKey::Utf8,SourceFormat::Bytes=>RepresentationFormatKey::Bytes,SourceFormat::Tensor{dtype,shape}=>RepresentationFormatKey::Tensor(dtype.clone(),shape.clone())};Self{data:p.raw.data.clone(),nbits:p.raw.nbits,format,offset:p.pair_offset,dictionary_cached:p.dictionary_cached}}}
struct RepresentationCache{packets:Vec<PhysicalPacket>,packet_index:std::collections::HashMap<RepresentationKey,usize>,dictionary_encoder:Option<crate::physical_cache::CachedEncoder>,prefix:BTreeMap<usize,BTreeMap<usize,(Tensor,Tensor)>>}
impl RepresentationCache{
    fn new()->Self{Self{packets:vec![],packet_index:std::collections::HashMap::new(),dictionary_encoder:None,prefix:BTreeMap::new()}}
    fn prefix(&mut self,tape:&Arc<PrefixTape>,model:&Model,end:usize)->R<Tensor>{
        // Same immutable causal tape and same candidate parameter evaluation.
        // Never use an endpoint beyond this requested causal prefix.
        let key=Arc::as_ptr(tape) as usize;let cache=self.prefix.entry(key).or_default();
        let (start,h,p)=if let Some((&at,(h,p)))=cache.range(..=end).next_back(){(at,h.shallow_clone(),p.shallow_clone())}else{(0,tape.initial.shallow_clone(),tape.persistent.shallow_clone())};
        if start==end{return Ok(h)}let (h,p)=tape.replay_span(model,start,end,h,p)?;cache.insert(end,(h.shallow_clone(),p));Ok(h)
    }
}
fn representation_packet(model:&Model,p:&Presentation,source_len:usize,cache:&mut RepresentationCache)->R<usize>{
    let key=RepresentationKey::new(p);let index=if let Some(&i)=cache.packet_index.get(&key){i}else{let block=if p.dictionary_cached{if cache.dictionary_encoder.is_none(){cache.dictionary_encoder=Some(crate::physical_cache::CachedEncoder::new(model.codec()?)?);}cache.dictionary_encoder.as_mut().unwrap().encode(&p.raw,p.pair_offset)?.0}else{model.codec()?.encode(&p.raw,p.pair_offset)?};let packet=PhysicalPacket::new_ended(block)?;cache.packets.push(packet);let i=cache.packets.len()-1;cache.packet_index.insert(key,i);i};
    if cache.packets[index].pair_count()!=source_len{return Err("candidate physical extent changed actual recorded control".into())}Ok(index)
}
fn represented_measurement(model:&Model,measurement:&Measurement,presentation:&Option<Presentation>,source_len:usize,represent:bool,cache:&mut RepresentationCache)->R<Measurement>{
    if represent{if let Some(p)=presentation{let index=representation_packet(model,p,source_len,cache)?;return PhysicalPacket::acquire_batch_clipped(&[(&cache.packets[index],p.center,p.radius,p.precision,measurement.phase.as_ref(),measurement.duration,source_len,p.request_boundary)]).map(|mut v|v.remove(0));}}
    Ok(snapshot_measurement(measurement))
}
fn represented_measurements_batch(model:&Model,ops:&[&ReplayOp],represent:bool,cache:&mut RepresentationCache)->R<Vec<Measurement>>{
    let mut requests=Vec::new();let mut result=(0..ops.len()).map(|_|None).collect::<Vec<Option<Measurement>>>();
    for (j,op) in ops.iter().enumerate(){if let ReplayOp::SensorComplete{measurement,presentation,source_len,..}=op{
        if represent{if let Some(p)=presentation{let k=representation_packet(model,p,*source_len,cache)?;requests.push((j,k,p,measurement,*source_len));continue;}}
        result[j]=Some(snapshot_measurement(measurement));
    }else{return Err("nonmeasurement in real acquisition frontier".into())}}
    if !requests.is_empty(){let selected=requests.iter().map(|(_,k,p,m,n)|(&cache.packets[*k],p.center,p.radius,p.precision,m.phase.as_ref(),m.duration,*n,p.request_boundary)).collect::<Vec<_>>();
        let acquired=PhysicalPacket::acquire_batch_clipped(&selected)?;if acquired.len()!=requests.len(){return Err("candidate real selected acquisition count changed".into())}
        for ((j,_,_,_,_),m) in requests.into_iter().zip(acquired){result[j]=Some(m);}
    }result.into_iter().map(|m|m.ok_or_else(||"missing actual candidate measurement".into())).collect()
}
/// A dependency closure of actual loss terms, not a new choice policy.
/// Actual states and event order are always replayed in full. Only unused
/// scratch predictions and analytically zero score covectors are omitted.
struct ReplayPlan{prediction:BTreeSet<Id>,port_motor:BTreeSet<Id>,credit:BTreeSet<Id>,measure:BTreeSet<Id>,port_prefix:Option<usize>}
impl ReplayPlan{
    fn from_actual(row:&Session,indices:&[usize],fallback:Option<f64>)->R<Self>{row.select_outcomes(indices)?;Self::from_actual_with_fallback(row,indices,[fallback,None])}
    fn from_actual_with_fallback(row:&Session,indices:&[usize],fallback:[Option<f64>;2])->R<Self>{
        let mut plan=Self{prediction:BTreeSet::new(),port_motor:BTreeSet::new(),credit:BTreeSet::new(),measure:BTreeSet::new(),port_prefix:None};
        let outcomes=row.select_shared_receipts(indices)?;
        for o in outcomes{
            if o.matched_complete_prediction{plan.prediction.insert(o.prediction_receipt.decision_id);}
            plan.prediction.extend(o.continuation_risk_receipts.iter().map(|r|r.decision_id));
            plan.credit.extend(o.terminal_preference_receipts.iter().map(|r|r.decision));if let Some(e)=&o.extent{plan.credit.extend(e.terminal.iter().map(|r|r.decision));}
            if o.epoch==row.epoch&&o.policy_loss()!=o.baseline.or(fallback[o.policy_category()]).unwrap_or(0.){plan.credit.extend(o.credit_receipts.iter().map(|c|c.decision_id));}
        }
        for m in &row.measurements{if m.epoch==row.epoch&&m.prediction_epoch==row.epoch&&(m.info_weight>0.||m.acquisition_coefficient.is_some_and(|x|x!=0.)||m.expression_gain.is_some_and(|x|x!=0.)){plan.credit.insert(m.decision);}}
        for op in &row.replay_ops{if let ReplayOp::SensorComplete{decision,..}=op{plan.measure.insert(*decision);}}
        let add_echo=|p:&mut Self,e:&EchoTeacher|{p.prediction.extend(e.legacy);p.prediction.extend(e.wire.iter().filter(|w|w.trainable).map(|w|w.action));};
        for op in &row.replay_ops{match op{
            ReplayOp::SensorRequest{decision,cause,..}|ReplayOp::PendingSensor{decision,cause,..}=>{if plan.measure.contains(decision){plan.prediction.extend(*cause);}},
            ReplayOp::SensorComplete{demonstration,wire_teacher,echo_teacher,..}=>{plan.prediction.extend(*demonstration);plan.prediction.extend(wire_teacher.iter().filter(|w|w.trainable).map(|w|w.action));if let Some((e,_))=echo_teacher{add_echo(&mut plan,e);}},
            ReplayOp::EchoWireFeedback{binding,..}=>add_echo(&mut plan,binding),ReplayOp::ListenerWireFeedback{action,..}=>{plan.prediction.insert(*action);},ReplayOp::PortGeometryFeedback{action,..}|ReplayOp::ProposalCertificateFeedback{action,..}=>{plan.port_motor.insert(*action);},_=>{}
        }}Ok(plan)
    }
    fn port_prefix(row:&Session)->Self{
        let mut plan=Self{prediction:BTreeSet::new(),port_motor:BTreeSet::new(),credit:BTreeSet::new(),measure:BTreeSet::new(),port_prefix:Some(0)};
        for (i,op) in row.replay_ops.iter().enumerate(){if let ReplayOp::PortGeometryFeedback{action,..}=op{plan.port_motor.insert(*action);plan.port_prefix=Some(i+1);}}plan
    }
    fn need_prediction(&self,id:Id)->bool{self.prediction.contains(&id)}
    fn need_port_motor(&self,id:Id)->bool{self.port_motor.contains(&id)}
    fn need_credit(&self,id:Id)->bool{self.credit.contains(&id)}
    fn need_measure(&self,id:Id)->bool{self.measure.contains(&id)}
}
#[derive(Clone,Copy)]
enum CertificateKind{Partial,Complete,PriorPort}
struct CertificateJob{row:usize,id:Id,epoch:u64,source:Id,kind:CertificateKind,intent:Tensor,signal:Tensor,offset:usize,local:Vec<i64>,grid:Vec<[i64;2]>,target:Tensor,radius:f64,boundaries:Vec<(usize,bool)>}
struct AcquiredSubsetJob{row:usize,id:Id,epoch:u64,proposal:bool,intent:Tensor,signal:Tensor,offset:usize,local:Vec<i64>,counts:Vec<usize>,target:Tensor,radius:f64}
#[derive(Clone,Copy)]
enum BoundaryKind{Rehearsal,Teacher,PriorPort,KeepPort}
struct BoundaryJob{row:usize,id:Id,kind:BoundaryKind,signal:Tensor,offset:usize,boundaries:Vec<(usize,bool)>}
struct PolicyJob{row:usize,id:Id,h:Tensor,policy:ObservationPolicy}
struct ScalarPolicyJob{row:usize,id:Id,h:Tensor,actual:(bool,bool,f64)}
struct DemonstratorJob{row:usize,id:Id,h:Tensor,intent:Tensor,drive:Drive,elapsed:f64}
#[derive(Default)]
struct EvidenceArena{certificates:Vec<CertificateJob>,subsets:Vec<AcquiredSubsetJob>,demonstrators:Vec<DemonstratorJob>,policies:Vec<PolicyJob>,scalar_policies:Vec<ScalarPolicyJob>,boundaries:Vec<BoundaryJob>}
impl CertificateKind{
    fn objective(self)->&'static str{match self{Self::Partial=>"actual_certified_physical_log_surprisal",Self::Complete=>"actual_verified_expression_log_surprisal",Self::PriorPort=>"actual_preproposal_certified_physical_log_surprisal"}}
}
/// Exact fixed-H conditional risk features from the same real matched
/// episodes as the existing pooled BCE, with the same actual group support.
#[derive(Default)]
struct RiskConditionCollector{features:Vec<Tensor>,logits:Vec<Tensor>,targets:Vec<f64>,weights:Vec<f64>,context_ids:Vec<usize>,pairs:Vec<i64>,episodes:usize}
impl RiskConditionCollector{
    fn host_stage_from(&mut self,start:usize)->R<()> {
        if start>self.features.len()||self.features.len()!=self.logits.len(){return Err("actual risk factual stage extent mismatch".into())}
        if start==self.features.len(){return Ok(())}
        let feat=self.features.split_off(start);let logit=self.logits.split_off(start);
        let features=Tensor::stack(&feat,0).detach().to_device(Device::Cpu);
        let logits=Tensor::stack(&logit,0).detach().to_device(Device::Cpu);
        self.features.extend(features.unbind(0));self.logits.extend(logits.unbind(0));
        Ok(())
    }
    fn observe(&mut self,context:usize,replay:&FixedReplay,outcomes:&[&ActualOutcome])->R<()>{
        for o in outcomes{
            if o.sequential_risk{
                if o.continuation_risk_receipts.is_empty(){continue}
                let d=o.risk_slot_bound.unwrap_or(1) as f64;
                for r in &o.continuation_risk_receipts{
                    let p=replay.predictions.get(&r.decision_id).ok_or("actual continuation risk collector missing branch prediction")?;
                    self.features.push(p.risk_features.detach().reshape([-1]));self.logits.push(p.risk_logit.detach().reshape([]));self.targets.push(r.actual_loss);self.context_ids.push(context);self.weights.push(1./d);
                }
                self.episodes+=1;continue;
            }
            if !o.matched_complete_prediction{continue}
            let y=o.prediction_receipt.actual_loss;if !(0. ..=1.).contains(&y){continue}
            let Some(p)=replay.predictions.get(&o.prediction_receipt.decision_id)else{continue};
            let index=self.features.len() as i64;
            self.features.push(p.risk_features.detach().reshape([-1]));self.logits.push(p.risk_logit.detach().reshape([]));self.targets.push(y);self.context_ids.push(context);
            if let Some(y0)=o.natural_retention_fact{self.weights.push(0.5);self.features.push(p.natural_risk_features.detach().reshape([-1]));self.logits.push(p.natural_risk_logit.detach().reshape([]));self.targets.push(y0);self.context_ids.push(context);self.weights.push(0.5);self.pairs.push(index);}
            else{self.weights.push(1.);}
            self.episodes+=1;
        }Ok(())
    }
    fn finish(self,denominators:&BTreeMap<String,f64>,weights:&BTreeMap<String,f64>,fixed_opportunities:usize)->R<Option<RiskConditionEvidence>>{
        if self.episodes==0{return Ok(None)}
        let d=*denominators.get("actual_action_risk").ok_or("missing factual risk condition denominator")?;
        let w=*weights.get("actual_action_risk").ok_or("missing actual risk condition weight")?;
        if d!=self.episodes as f64||!w.is_finite()||w<0.||w==0.{return Err("inconsistent actual conditional risk objective support".into())}
        let mut features=Tensor::stack(&self.features,0).to_kind(Kind::Double);let dev=features.device();let n=features.size()[0];
        // Direct fixed-H feature geometry, not inferred from small
        // probability differences. No label enters the brain calculation.
        let (common_sq,diff_sq)=if self.pairs.is_empty(){(0.,0.)}else{
            let ix=Tensor::from_slice(&self.pairs).to_device(dev);let a=features.index_select(0,&ix);let b=features.index_select(0,&(&ix+1));
            let common=(&a+&b)*0.5;let difference=&a-&b;
            let v=Tensor::stack(&[common.square().sum(Kind::Double),difference.square().sum(Kind::Double)],0).to_device(tch::Device::Cpu);
            (v.double_value(&[0]),v.double_value(&[1]))
        };
        features=Tensor::cat(&[features,Tensor::ones([n,1],(Kind::Double,dev))],1);
        let logits=Tensor::stack(&self.logits,0).to_kind(Kind::Double);
        let targets=Tensor::from_slice(&self.targets).to_device(dev);
        let factors=Tensor::from_slice(&self.weights).to_device(dev)*(w/d);
        Ok(Some(RiskConditionEvidence{features,logits,targets,factors,paired:self.pairs.len(),common_sq,diff_sq,context_ids:self.context_ids,pair_first:self.pairs,episode_weights:self.weights,fixed_opportunities}))
    }
}
struct MotorMomentGroup{mass:Tensor,wx:Tensor,we:Tensor,wxe:Tensor,wx2:Tensor,wgrid:Tensor,wgrid2:Tensor,distinct:Vec<BTreeSet<(usize,Id)>>,curvature_batches:Vec<MotorCurvatureBatch>,eta_gradient:Tensor,eta_metric:Tensor,legacy_physical_u:Tensor}
impl MotorMomentGroup{
    fn new(device:Device,width:i64)->Self{
        let v=||Tensor::zeros([96],(Kind::Double,device));let m=||Tensor::zeros([96,width],(Kind::Double,device));
        Self{mass:v(),wx:m(),we:v(),wxe:m(),wx2:v(),wgrid:v(),wgrid2:v(),distinct:(0..96).map(|_|BTreeSet::new()).collect(),curvature_batches:Vec::new(),eta_gradient:Tensor::zeros([], (Kind::Double,device)),eta_metric:Tensor::zeros([], (Kind::Double,device)),legacy_physical_u:Tensor::zeros([], (Kind::Double,device))}
    }
}
#[derive(Default)]
struct MotorMomentCollector{raw_nll:Vec<crate::motor_nll_credit::NllCurvatureBatch>,raw_nll_width:Option<i64>,groups:BTreeMap<&'static str,MotorMomentGroup>,reconstruction:Vec<Tensor>,unavailable:bool}
impl MotorMomentCollector{
    fn observe_raw_nll(&mut self,model:&Model,jobs:&[AcquiredSubsetJob],rows:&[&Session])->R<()>{
        if model.operator_version<20||self.unavailable{return Ok(())}tch::no_grad(||->R<()>{let mut by_slots:BTreeMap<usize,Vec<&AcquiredSubsetJob>>=BTreeMap::new();for j in jobs{if j.epoch==rows[j.row].epoch&&j.counts.contains(&1){by_slots.entry(j.signal.size()[1] as usize).or_default().push(j);}}
        for(slots,jobs)in by_slots{for part in jobs.chunks(128){let intents=Tensor::cat(&part.iter().map(|j|j.intent.shallow_clone()).collect::<Vec<_>>(),0);let native=model.motor_linear_inputs_batch(&intents,slots,&vec![0;part.len()])?;let reconstructed=model.motor_signal_from_linear_inputs(&native)?;let actual=Tensor::cat(&part.iter().map(|j|j.signal.detach()).collect::<Vec<_>>(),0);let dev=native.device();let width=native.size()[2];let cap=48*slots as i64;let mut fi=Vec::new();let mut raw=Vec::new();let mut shifted=Vec::new();let mut mr=Vec::new();let mut radii=Vec::new();let mut targets=Vec::new();
        for(i,j)in part.iter().enumerate(){let first=2*(j.offset%24) as i64;let mut at=0i64;for(&p,&count)in j.local.iter().zip(&j.counts){if count==1{targets.push(j.target.get(at).reshape([-1]));for l in 0..2i64{let k=2*p+l;if k<0||k+first>=cap{return Err("actual NLL metric coordinate outside real support".into())}fi.push(i as i64*slots as i64+k/48);raw.push(i as i64*cap+k);shifted.push(i as i64*cap+first+k);mr.push(48+k%48);radii.push(j.radius);}}at+=count as i64;}if at!=j.target.size()[0]{return Err("actual NLL metric target arity mismatch".into())}}
        if fi.is_empty(){continue}let ix=|v:&[i64]|Tensor::from_slice(v).to_device(dev);let actual_mu=actual.narrow(2,48,48).reshape([-1]).index_select(0,&ix(&shifted)).to_kind(Kind::Double);let local_mu=reconstructed.narrow(2,48,48).reshape([-1]).index_select(0,&ix(&raw)).to_kind(Kind::Double);let err=(&actual_mu-&local_mu).abs().max();if err.double_value(&[])>5e-4{return Err("actual raw NLL metric intent reconstruction discrepancy".into())}self.reconstruction.push(err);let target=Tensor::cat(&targets,0).to_kind(Kind::Double);let radius=Tensor::from_slice(&radii).to_device(dev);let(lo,hi)=crate::field::certified_interval_bounds(&target,&radius);let(h,_ok)=crate::motor_nll_credit::singleton_interval_curvature(&actual_mu,&lo,&hi,&model.motor_scale().to_kind(Kind::Double))?;let x=native.reshape([-1,width]);let n=x.size()[0];let x=Tensor::cat(&[x,Tensor::ones([n,1],(native.kind(),dev))],1);self.raw_nll_width=Some(width+1);self.raw_nll.push(crate::motor_nll_credit::NllCurvatureBatch{inputs:x.detach(),feature_indices:ix(&fi),motor_rows:ix(&mr),weights:h.detach()});}}
        Ok(())})
    }
    /// Frozen initial actual replay only. Conditional inner-rectangle
    /// log-surprisal ψ=log1p(−log P) on exactly the real physical support.
    /// Positive location metric h_mu and exact gradient g_mu define
    /// a=h_mu/2, ae=g_mu/2; the native raw z is separately reconstructed.
    fn observe(&mut self,model:&Model,jobs:&[CertificateJob],rows:&[&Session],row_base:usize)->R<()>{
        if model.operator_version<16||self.unavailable{return Ok(())}
        tch::no_grad(||->R<()>{
            let mut groups:BTreeMap<(&'static str,usize),Vec<&CertificateJob>>=BTreeMap::new();
            for job in jobs{if job.epoch==rows[job.row].epoch&&!job.local.is_empty(){groups.entry((job.kind.objective(),job.signal.size()[1] as usize)).or_default().push(job);}}
            let tile=std::env::var("UNDEFINED_REPLAY_TILE").ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(256).clamp(1,128);
            for ((name,slots),jobs) in groups{
                let largest=jobs.iter().map(|j|2*j.local.len()).max().unwrap_or(0);
                if largest>4096{self.groups.clear();self.reconstruction.clear();self.unavailable=true;return Ok(())}
                let tile=tile.min((4096/largest.max(1)).max(1));
                for part in jobs.chunks(tile){
                let h=Tensor::cat(&part.iter().map(|j|j.intent.detach()).collect::<Vec<_>>(),0);
                let inputs=model.motor_linear_inputs_batch(&h,slots,&vec![0;part.len()])?;
                let dim=inputs.size()[2];let cap=(48*slots) as i64;let packed=Tensor::cat(&part.iter().map(|j|j.signal.detach()).collect::<Vec<_>>(),0);
                let local=model.motor_signal_from_linear_inputs(&inputs)?;
                // Vector gather uses actual local scalar coordinate only.
                // Absolute physical padding solely selects actual signal z.
                let mut feature_ix=Vec::new();let mut raw_ix=Vec::new();let mut packed_ix=Vec::new();let mut motor_rows=Vec::new();let mut grid=Vec::new();let mut radii=Vec::new();let mut targets=Vec::new();
                let g=self.groups.entry(name).or_insert_with(||MotorMomentGroup::new(h.device(),dim+1));
                for (j,job) in part.iter().enumerate(){
                    if job.grid.len()!=job.local.len(){return Err("actual motor certificate grid extent".into())}
                    let first=2*(job.offset%24) as i64;targets.push(job.target.detach().reshape([-1]));
                    for (&p,grid_pair) in job.local.iter().zip(&job.grid){for lane in 0..2i64{
                        let k=2*p+lane;if k<0||k+first>=cap{return Err("actual motor certificate coordinate extent".into())}
                        let row=48+k%48;feature_ix.push(j as i64*slots as i64+k/48);raw_ix.push(j as i64*cap+k);packed_ix.push(j as i64*cap+first+k);motor_rows.push(row);grid.push(grid_pair[lane as usize] as f64);radii.push(job.radius);
                        g.distinct[row as usize].insert((row_base+job.row,job.source));
                    }}
                }
                let index=|v:&[i64]|Tensor::from_slice(v).to_device(h.device());
                let z=packed.narrow(2,48,48).reshape([-1]).index_select(0,&index(&packed_ix)).to_kind(Kind::Double);
                let raw=local.narrow(2,48,48).reshape([-1]).index_select(0,&index(&raw_ix)).to_kind(Kind::Double);
                self.reconstruction.push((&raw-&z).abs().max());
                // Retain each actual native feature slot once, plus the bias coordinate;
                // selected scalar components refer back to it without copying D values.
                let feature_indices=index(&feature_ix);
                let compact=inputs.reshape([-1,dim]).to_kind(Kind::Double);
                let count=compact.size()[0];let compact=Tensor::cat(&[compact,Tensor::ones([count,1],(Kind::Double,h.device()))],1);
                let x=compact.index_select(0,&feature_indices);
                let target=Tensor::cat(&targets,0).to_kind(Kind::Double);let radius=Tensor::from_slice(&radii).to_device(h.device());
                let (lo,hi)=crate::field::certified_interval_bounds(&target,&radius);
                let eta=model.parameters.get("motor_logscale").ok_or("missing actual motor scale")?;
                let sigma=model.motor_scale().to_kind(Kind::Double);
                // Historical old physical U only; no gradient, no objective.
                let inward=(&radius*0.125).clamp_max(0.125);let inner=target.maximum(&(-1.+&inward)).minimum(&(1.-&inward));let shift=(&inner-&target).abs();let d=&radius-&shift;
                g.legacy_physical_u+=(((&z-inner.atanh()).square()+sigma.square())/d.square()).sum(Kind::Double);
                let (grad_mu,metric_mu,grad_eta,metric_eta)=crate::field::interval_risk_differentials(&z,&lo,&hi,&sigma,eta,model.operator_version>=18);
                let a=metric_mu*0.5;let ae=&grad_mu*0.5;let (_,base_risk)=crate::field::interval_log_surprisal(&z,&lo,&hi,&sigma);
                g.eta_gradient+=grad_eta.sum(Kind::Double);g.eta_metric+=metric_eta.sum(Kind::Double);
                let grid=Tensor::from_slice(&grid).to_device(h.device());let rx=index(&motor_rows);
                let ag=&a*&grid;let ax=&x*&a.unsqueeze(1);
                g.mass=g.mass.index_add(0,&rx,&a);g.wx=g.wx.index_add(0,&rx,&ax);g.we=g.we.index_add(0,&rx,&ae);g.wxe=g.wxe.index_add(0,&rx,&(&x*&ae.unsqueeze(1)));
                g.wx2=g.wx2.index_add(0,&rx,&(x.square().sum_dim_intlist(&[1i64][..],false,Kind::Double)*&a));g.wgrid=g.wgrid.index_add(0,&rx,&ag);g.wgrid2=g.wgrid2.index_add(0,&rx,&(&ag*&grid));
                // Store all fixed actual interval factors and positive local metric
                // weights before the same true pooled objective scale w/D.
                g.curvature_batches.push(MotorCurvatureBatch{inputs:compact.detach(),feature_indices:feature_indices.detach(),motor_rows:rx.detach(),weights:a.detach(),raw_mean:z.detach(),lo:lo.detach(),hi:hi.detach(),risk_weights:Tensor::ones_like(&a),base_risk:base_risk.detach(),grad_mu:grad_mu.detach(),grad_eta:grad_eta.detach()});
            }}Ok(())
        })
    }
    fn finish(self,denominators:&BTreeMap<String,f64>,weights:&BTreeMap<String,f64>)->R<Option<MotorConditionEvidence>>{
        if self.unavailable{return Ok(None)}if !self.raw_nll.is_empty(){let name="actual_preproposal_certified_intent_mass";let w=*weights.get(name).ok_or("actual singleton metric missing raw joint objective")?;let d=*denominators.get(name).ok_or("actual singleton metric missing full support")?;if !d.is_finite()||d<=0.||!w.is_finite()||w<0.{return Err("actual singleton metric global weight invalid".into())}let dev=self.raw_nll[0].inputs.device();let width=self.raw_nll_width.ok_or("actual raw motor width absent")?;let zero=MotorMomentGroup::new(dev,width);let reconstruction=Tensor::stack(&self.reconstruction,0).max().double_value(&[]);let raw_nll_batches=self.raw_nll.into_iter().map(|mut b|{b.weights=&b.weights*(w/d);b}).collect();return Ok(Some(MotorConditionEvidence{raw_nll_batches,eta_gradient:0.,eta_metric:0.,legacy_physical_u_monitor:0.,curvature_batches:Vec::new(),mass:zero.mass,weighted_x:zero.wx,weighted_e:zero.we,weighted_xe:zero.wxe,weighted_x2:zero.wx2,weighted_grid:zero.wgrid,weighted_grid2:zero.wgrid2,distinct:vec![0;96],raw_reconstruction_error:reconstruction}))}let Some(first)=self.groups.values().next()else{return Ok(None)};
        let mut total=MotorMomentGroup::new(first.mass.device(),first.wx.size()[1]);
        for (name,g) in self.groups{let Some(&w)=weights.get(name)else{continue};let Some(&d)=denominators.get(name)else{return Err("motor moment group missing true denominator".into())};if w==0.{continue}if d<=0.||!d.is_finite(){return Err("invalid actual motor moment denominator".into())}
            let c=w/d;total.mass+=g.mass*c;total.wx+=g.wx*c;total.we+=g.we*c;total.wxe+=g.wxe*c;total.wx2+=g.wx2*c;total.wgrid+=g.wgrid*c;total.wgrid2+=g.wgrid2*c;
            for (a,b) in total.distinct.iter_mut().zip(g.distinct){a.extend(b);}
            total.eta_gradient+=g.eta_gradient*c;total.eta_metric+=g.eta_metric*c;total.legacy_physical_u+=g.legacy_physical_u*c;
            for mut batch in g.curvature_batches{batch.weights=&batch.weights*c;batch.risk_weights=&batch.risk_weights*c;total.curvature_batches.push(batch);}
        }
        let reconstruction=if self.reconstruction.is_empty(){0.}else{Tensor::stack(&self.reconstruction,0).max().double_value(&[])};
        if !reconstruction.is_finite(){return Err("nonfinite raw motor reconstruction".into())}
        let distinct=total.distinct.iter().map(BTreeSet::len).collect::<Vec<_>>();
        let eta_gradient=total.eta_gradient.double_value(&[]);let eta_metric=total.eta_metric.double_value(&[]);let legacy_physical_u_monitor=total.legacy_physical_u.double_value(&[]);
        if !eta_gradient.is_finite()||!eta_metric.is_finite()||eta_metric<0.{return Err("invalid frozen actual interval scale differential".into())}
        Ok(Some(MotorConditionEvidence{raw_nll_batches:Vec::new(),mass:total.mass,weighted_x:total.wx,weighted_e:total.we,weighted_xe:total.wxe,weighted_x2:total.wx2,weighted_grid:total.wgrid,weighted_grid2:total.wgrid2,distinct,raw_reconstruction_error:reconstruction,curvature_batches:total.curvature_batches,eta_gradient,eta_metric,legacy_physical_u_monitor}))
    }
}
// Segment actual physical interval-error terms over ragged selected rows.
// Each score remains attached to its own genuine measure and actual valid
// component denominator; no averaging by task class or padded length.
fn settle_replay_pair_scores(cursors:&mut [Option<ReplayCursor>],tile:usize)->R<()>{
    struct Job{row:usize,measure:usize,slot:usize,pred:Tensor,target:Tensor,mask:Tensor,bound:f64}
    let mut jobs=Vec::new();
    for (row,cursor) in cursors.iter().enumerate(){for (measure,m) in cursor.as_ref().unwrap().measures.iter().enumerate(){
        let mut push=|slot:usize,pred:&Tensor,target:&Tensor,mask:&Tensor,bound:f64|{jobs.push(Job{row,measure,slot,pred:pred.shallow_clone(),target:target.detach(),mask:mask.shallow_clone(),bound});};
        push(0,&m.post_prediction,&m.actual,&m.valid,m.quantization_bound);if let Some(p)=&m.predicted{push(1,p,&m.actual,&m.valid,m.quantization_bound);}
        if let Some(p)=&m.originating_forecast{push(2,p,&m.actual,&m.valid,m.quantization_bound);}
        if let (Some(p),Some(t))=(&m.demo_projection,&m.demo_actual){push(3,p,t,&m.valid,m.teacher_quantization_bound);}
        if let (Some(p),Some(t),Some(mask))=(&m.teacher_projection,&m.teacher_actual,&m.teacher_mask){push(4,p,t,mask,m.teacher_quantization_bound);}
    }}
    for part in jobs.chunks(tile.max(1)){
        let first=&part[0].pred;let mut indices=Vec::new();let mut bounds=Vec::new();let mut preds=Vec::new();let mut targets=Vec::new();let mut masks=Vec::new();
        for (j,x) in part.iter().enumerate(){if x.pred.size()!=x.target.size()||x.mask.size()!=x.target.size()||x.pred.device()!=first.device()||x.pred.kind()!=first.kind(){return Err("no actual matching measured pair coordinates".into())}
            indices.extend(std::iter::repeat_n(j as i64,x.pred.numel()));bounds.extend(std::iter::repeat_n(x.bound,x.pred.numel()));preds.push(x.pred.reshape([-1]));targets.push(x.target.reshape([-1]));masks.push(x.mask.reshape([-1]));
        }
        let ix=Tensor::from_slice(&indices).to_device(first.device());let bound=Tensor::from_slice(&bounds).to_device(first.device()).to_kind(first.kind());let mask=Tensor::cat(&masks,0);let valid=mask.to_kind(first.kind());
        let err=((Tensor::cat(&preds,0)-Tensor::cat(&targets,0)).abs()-bound).clamp_min(0.).square()*valid;
        let sums=Tensor::zeros([part.len() as i64],(first.kind(),first.device())).index_add(0,&ix,&err);
        let counts=Tensor::zeros([part.len() as i64],(Kind::Int64,first.device())).index_add(0,&ix,&mask.to_kind(Kind::Int64));
        let counts=Vec::<i64>::try_from(counts.to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
        for (j,x) in part.iter().enumerate(){if counts[j]<=0{return Err("no actual matching measured pair coordinates".into())}
            let m=&mut cursors[x.row].as_mut().unwrap().measures[x.measure];let score=m.pair_scores.get_or_insert_with(||std::array::from_fn(|_|None));score[x.slot]=Some((sums.get(j as i64),counts[j] as f64));
        }
    }Ok(())
}
fn replay_pair_score(m:&ReplayMeasure,slot:usize,pred:&Tensor,target:&Tensor,mask:&Tensor,bound:f64)->R<(Tensor,f64)>{
    if let Some(score)=m.pair_scores.as_ref().and_then(|s|s[slot].as_ref()){Ok((score.0.shallow_clone(),score.1))}else{pair_error(pred,target,mask,bound)}
}
impl EvidenceArena{
    fn scalar_policy(&mut self,row:usize,id:Id,h:&Tensor,terminal:bool,chosen:bool,duration:f64)->Tensor{
        self.scalar_policies.push(ScalarPolicyJob{row,id,h:h.shallow_clone(),actual:(terminal,chosen,duration)});
        zero_lp(h).detach()
    }
    fn policy(&mut self,row:usize,id:Id,h:&Tensor,p:&ObservationPolicy)->Tensor{
        let available=p.available.iter().map(|a|Available{id:a.id,pairs:a.pairs,arrival:a.arrival,cause:a.cause,covered:a.covered,information_rate:a.information_rate,cost:a.cost,age:a.age,relation:a.relation,evidence:a.evidence.as_ref().map(Tensor::shallow_clone)}).collect();
        self.policies.push(PolicyJob{row,id,h:h.shallow_clone(),policy:ObservationPolicy{source:p.source,available,control:p.control.snapshot(),source_sampled:p.source_sampled}});zero_lp(h).detach()
    }
    fn settle(self,model:&Model,cursors:&mut [Option<ReplayCursor>])->R<()>{
        let tile=std::env::var("UNDEFINED_REPLAY_TILE").ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(256).clamp(1,1024);
        // Same actual sampled native controls evaluated together after
        // all causal state dependencies are assembled; never resample.
        for part in self.scalar_policies.chunks(tile){
            let hs=Tensor::cat(&part.iter().map(|j|j.h.shallow_clone()).collect::<Vec<_>>(),0);
            let actual=part.iter().map(|j|j.actual).collect::<Vec<_>>();
            let density=model.causal_scalar_policy_batch(&hs,&actual)?;
            if density.len()!=part.len(){return Err("actual scalar policy arena density count".into())}
            for (job,(lp,z)) in part.iter().zip(density){let cursor=cursors[job.row].as_mut().ok_or("missing scalar policy replay cursor")?;cursor.credits.insert(job.id,lp);if let Some(z)=z{cursor.terminal_logits.insert(job.id,z);}}
        }
        for part in self.policies.chunks(tile){
            let hs=Tensor::cat(&part.iter().map(|j|j.h.shallow_clone()).collect::<Vec<_>>(),0);
            let sources=part.iter().map(|j|j.policy.available.iter().filter(|a|a.pairs>0).collect::<Vec<_>>()).collect::<Vec<_>>();
            let selected=sources.iter().zip(part).map(|(a,j)|a.iter().position(|s|s.id==j.policy.source).ok_or_else(||"actual selected policy source disappeared".to_string())).collect::<R<Vec<_>>>()?;
            let metadata=sources.iter().map(|a|a.iter().map(|s|(s.pairs,s.information_rate,s.cost,s.age,s.relation,s.evidence.as_ref())).collect::<Vec<_>>()).collect::<Vec<_>>();
            let basis=model.source_choice_basis(&model.native_read_basis(&hs)?,&metadata)?;
            let controls=part.iter().map(|j|&j.policy.control).collect::<Vec<_>>();let mut density=model.observation_logp_parts_from_basis(&basis,&selected,&controls)?;
            let scores=basis.scores();for (i,j) in part.iter().enumerate(){if j.policy.source_sampled{density[i].0=&density[i].0+scores[i].log_softmax(0,Kind::Double).get(selected[i] as i64);}}
            if density.len()!=part.len(){return Err("actual policy arena density count".into())}
            for (job,(lp,geometry)) in part.iter().zip(density){let cursor=cursors[job.row].as_mut().unwrap();cursor.credits.insert(job.id,lp);cursor.geometry_credits.insert(job.id,geometry);}
        }
        for part in self.certificates.chunks(tile){
            let signals=part.iter().map(|j|&j.signal).collect::<Vec<_>>();let offsets=part.iter().map(|j|j.offset).collect::<Vec<_>>();let local=part.iter().map(|j|j.local.clone()).collect::<Vec<_>>();
            let targets=part.iter().map(|j|j.target.shallow_clone()).collect::<Vec<_>>();let radii=part.iter().map(|j|j.radius).collect::<Vec<_>>();let boundaries=part.iter().map(|j|j.boundaries.clone()).collect::<Vec<_>>();
            let results=model.certified_expression_terms_batch(&signals,&offsets,&local,&targets,&radii,&boundaries)?;
            if results.len()!=part.len(){return Err("actual certificate arena row count".into())}
            for (job,(mass,risk,boundary)) in part.iter().zip(results){
                let cursor=cursors[job.row].as_mut().ok_or("missing actual evidence cursor")?;
                match job.kind{
                    CertificateKind::Partial=>{let m=cursor.measures.iter_mut().find(|m|m.decision==job.id).ok_or("actual partial certificate missing original measurement")?;m.certified_likelihood=Some(mass);m.certified_risk_bound=Some(risk);}
                    CertificateKind::Complete=>{let m=cursor.measures.iter_mut().find(|m|m.decision==job.id).ok_or("actual full certificate missing original measurement")?;m.complete_expression=Some(mass);m.expression_risk_bound=Some(risk);if boundary.1>0.{m.complete_boundary=Some(boundary);}}
                    CertificateKind::PriorPort=>{let p=cursor.proposal_certificates.iter_mut().find(|p|p.action==job.id).ok_or("actual prior certificate missing actual proposal")?;if mass.1>0.{p.mass=Some(mass);p.risk=Some(risk);}if boundary.1>0.{p.boundary=Some(boundary);}}
                }
            }
        }
        // Partial support has its own exact ragged union probability.
        // Neither the old singleton component curvature nor final set is
        // substituted for the actual earlier candidate set.
        for part in self.subsets.chunks(tile){
            let signals=part.iter().map(|j|&j.signal).collect::<Vec<_>>();let offsets=part.iter().map(|j|j.offset).collect::<Vec<_>>();
            let local=part.iter().map(|j|j.local.clone()).collect::<Vec<_>>();let counts=part.iter().map(|j|j.counts.clone()).collect::<Vec<_>>();
            let targets=part.iter().map(|j|j.target.shallow_clone()).collect::<Vec<_>>();let radii=part.iter().map(|j|j.radius).collect::<Vec<_>>();
            let results=model.acquired_subset_nll_batch(&signals,&offsets,&local,&counts,&targets,&radii)?;
            if results.len()!=part.len(){return Err("actual acquired support arena row count".into())}
            for (job,mass) in part.iter().zip(results){
                let cursor=cursors[job.row].as_mut().ok_or("missing actual acquired support cursor")?;
                if !job.proposal{return Err("obsolete fragmented certificate job".into())}
                let p=cursor.proposal_certificates.iter_mut().find(|p|p.action==job.id).ok_or("actual joint support missing response H")?;
                p.mass=Some(mass);
            }
        }        for part in self.boundaries.chunks(tile){
            let signals=part.iter().map(|j|&j.signal).collect::<Vec<_>>();let offsets=part.iter().map(|j|j.offset).collect::<Vec<_>>();let boundaries=part.iter().map(|j|j.boundaries.clone()).collect::<Vec<_>>();
            let scores=model.demonstrated_boundaries_batch(&signals,&offsets,&boundaries)?;
            if scores.len()!=part.len(){return Err("actual boundary arena row count".into())}
            for (job,value) in part.iter().zip(scores){let cursor=cursors[job.row].as_mut().unwrap();match job.kind{
                BoundaryKind::Rehearsal=>cursor.measures.iter_mut().find(|m|m.decision==job.id).ok_or("actual rehearsal boundary missing observation")?.rehearsal_boundary=Some(value),
                BoundaryKind::Teacher=>cursor.measures.iter_mut().find(|m|m.decision==job.id).ok_or("actual teacher boundary missing observation")?.teacher_boundary=Some(value),
                BoundaryKind::PriorPort=>cursor.proposal_certificates.iter_mut().find(|p|p.action==job.id).ok_or("actual prior boundary missing proposal")?.boundary=Some(value),
                BoundaryKind::KeepPort=>cursor.port_geometry.iter_mut().find(|p|p.action==job.id).ok_or("actual successful boundary missing ACK")?.keep_boundary=Some(value),
            }}
        }
        for part in self.demonstrators.chunks(tile){
            let h=Tensor::cat(&part.iter().map(|j|j.h.shallow_clone()).collect::<Vec<_>>(),0);let intents=Tensor::cat(&part.iter().map(|j|j.intent.shallow_clone()).collect::<Vec<_>>(),0);
            let drives=part.iter().map(|j|&j.drive).collect::<Vec<_>>();let elapsed=part.iter().map(|j|j.elapsed).collect::<Vec<_>>();
            let scores=model.verified_demonstrator_decision_from_intents_batch(&h,&intents,&drives,&elapsed)?;
            if scores.len()!=part.len(){return Err("actual verified demonstration arena row count".into())}
            for (job,value) in part.iter().zip(scores){let m=cursors[job.row].as_mut().unwrap().measures.iter_mut().find(|m|m.decision==job.id).ok_or("actual demonstration missing original measurement")?;m.verified_decision=Some(value);}
        }Ok(())
    }
}
fn replay_boundary(model:&Model,arena:&mut Option<(&mut EvidenceArena,usize)>,id:Id,kind:BoundaryKind,signal:&Tensor,offset:usize,boundaries:Vec<(usize,bool)>)->R<Option<(Tensor,f64)>>{
    if boundaries.is_empty(){return Ok(None)}
    if let Some((a,row))=arena.as_mut(){a.boundaries.push(BoundaryJob{row:*row,id,kind,signal:signal.shallow_clone(),offset,boundaries});Ok(None)}
    else{Ok(Some((model.demonstrated_boundary_from_signal(signal,offset,&boundaries)?*boundaries.len() as f64,boundaries.len() as f64)))}
}
fn replay_step(model:&Model,cursor:ReplayCursor,op:&ReplayOp,represent_actual_sources:bool,ready:ReplayReady,cache:&mut RepresentationCache,plan:Option<&ReplayPlan>,defer_state_check:bool,mut arena:Option<(&mut EvidenceArena,usize)>)->R<ReplayCursor>{
    let ReplayCursor{mut listener_wire,listener_coverage,mut proposal_certificates,mut working,mut persistent,mut credits,mut geometry_credits,mut terminal_logits,mut sampled_ids,mut raw_proposals,mut motor_scores,mut predictions,mut port_motor,mut measures,mut port_geometry,mut sensor_prior,mut teacher_prior,mut last_intent}=cursor;
    let layout=working.shallow_clone();let port_only=plan.is_some_and(|p|p.port_prefix.is_some());
    let need_prediction=|id:Id|plan.is_none_or(|p|p.need_prediction(id));let need_port_motor=|id:Id|plan.is_some_and(|p|p.need_port_motor(id));let need_credit=|id:Id|plan.is_none_or(|p|p.need_credit(id));let need_measure=|id:Id|plan.is_none_or(|p|p.need_measure(id));
        match op {
            ReplayOp::OriginSeed{action,origin}=>{if need_prediction(*action)||need_port_motor(*action){
                let before=if let Some(tape)=&origin.prefix{cache.prefix(tape,model,origin.prefix_len)?}else{origin.before.shallow_clone()};
                let intent=model.intent_at(&before,origin.duration)?;
                if !need_prediction(*action){port_motor.insert(*action,(intent.state,origin.drive.snapshot()));}else{let f=model.forecast_action(&before,&intent,&origin.drive,origin.elapsed)?;
                let natural_risk_logit=f.natural_risk_logit.shallow_clone();
                let natural_risk_features=f.natural_risk_features.detach();let risk_features=if origin.intervenes{f.action_risk_features.detach()}else{natural_risk_features.shallow_clone()};
                let (risk,risk_logit,external,forecast_state)=if origin.intervenes{(f.action_risk,f.action_risk_logit,f.external_prediction,f.acted)}else{(f.natural_risk,f.natural_risk_logit,f.natural_external,f.natural)};
                predictions.insert(*action,ReplayPrediction{risk,risk_logit,natural_risk_logit,risk_features,natural_risk_features,intervenes:origin.intervenes,external,forecast_state,motor_intent:intent.state,drive:origin.drive.snapshot(),drive_slots:origin.drive.slots,drive_pair_offset:origin.drive.pair_offset as u64,motor_signals:std::cell::RefCell::new(BTreeMap::new()),sampled_wave:std::cell::RefCell::new(None),port_wave:std::cell::RefCell::new(None)});}}
            }
            ReplayOp::PendingSensor{decision,request_state,prefix,prefix_len,control,source_len,pair_offset,cause,teacher}=>{if need_measure(*decision){
                let request=if let Some(tape)=prefix{cache.prefix(tape,model,*prefix_len)?}else{request_state.shallow_clone()};
                let prior=model.predict_measurement_pairs(&request,control,*source_len,*pair_offset)?;
                let earlier=if let Some(p)=cause.and_then(|id|predictions.get(&id)){Some(model.predict_measurement_pairs(&p.forecast_state,control,*source_len,*pair_offset)?)}else{None};
                sensor_prior.insert(*decision,(prior,earlier));if let Some(mask)=teacher{teacher_prior.insert(*decision,(request,mask.clone()));}}
            }
            ReplayOp::EpochBoundary{working:w,persistent:p}=>{working=w.shallow_clone();persistent=p.shallow_clone();last_intent=None;}
            ReplayOp::Terminal{decision,sampled,done}=>{credits.insert(*decision,if *sampled&&need_credit(*decision){if let Some((a,row))=arena.as_mut(){a.scalar_policy(*row,*decision,&working,true,*done,0.)}else{let z=model.terminal_logit_at(&working);let lp=model.terminal_logp_at(&working,*done);terminal_logits.insert(*decision,z);lp}}else{zero_lp(&working).detach()});if *sampled{sampled_ids.insert(*decision);}}
            ReplayOp::SensorCommand{coordinates}=>{working=match ready{ReplayReady::Command(x)=>x,_=>model.sensor_command_batch(&working,coordinates)?};persistent=model.query_commit(&working,&persistent).0;}
            ReplayOp::SensorRequest{decision,policy,control,source_len,pair_offset,cause,teacher}=>{
                if need_measure(*decision){let (prior,earlier)=if let ReplayReady::Request(p,e)=ready{(p,e)}else{let prior=model.predict_measurement_pairs(&working,control,*source_len,*pair_offset)?;
                let earlier=if let Some(id)=cause {if let Some(pred)=predictions.get(id){Some(model.predict_measurement_pairs(&pred.forecast_state,control,*source_len,*pair_offset)?)}else{None}}else{None};
                (prior,earlier)};sensor_prior.insert(*decision,(prior,earlier));if let Some(mask)=teacher{teacher_prior.insert(*decision,(working.shallow_clone(),mask.clone()));}}
                let lp=match policy{Some(p)=>{if p.source_sampled||p.control.latent.is_some(){sampled_ids.insert(*decision);}if need_credit(*decision){if let Some((a,row))=arena.as_mut(){a.policy(*row,*decision,&working,p)}else{let (lp,geometry)=replay_policy_parts(model,&working,p)?;geometry_credits.insert(*decision,geometry);lp}}else{zero_lp(&working).detach()}},None=>zero_lp(&working)};credits.insert(*decision,lp);
            }
            ReplayOp::SensorComplete{epoch,decision,write_id,measurement,source_len,control,pair_offset,write,sampled,presentation,demonstration,is_teacher,wire_teacher,echo_teacher,relative_teacher,acquired_subsets:_,verified_teacher:_,joint_scratch}=>{
                // Historical fixed replay uses the exact actual measurement.
                // Representation verification may re-present the same actually
                // available raw source through the candidate physical codec,
                // with the same recorded region/phase/time. No unselected read.
                let (represented,update,teacher_signal,post,teacher_intent)=match ready{
                    ReplayReady::Sensor(m,update,signal,post,intent)=>(m,update,signal,post,intent),
                    _=>{let m=represented_measurement(model,measurement,presentation,*source_len,represent_actual_sources,cache)?;
                        let update=model.observation_replay(&working,&persistent,&m,*source_len,*write)?;(m,update,None,None,None)}
                };let m=&represented;
                working=update.working;persistent=update.persistent;if !port_only{
                // Persistent archive is not read by current policy; omit write propensity.
                credits.insert(*write_id,zero_lp(&working));
                let (prior,earlier)=sensor_prior.remove(decision).map(|(p,e)|(Some(p),e)).unwrap_or((None,None));
                // All demonstrator targets below are the original genuinely
                // observed projection, not a candidate-reencoded answer.
                let mut demo_projection=if let Some(action)=demonstration{if let Some(p)=predictions.get(action){project_demonstration(model,p,measurement,control,*source_len,*pair_offset)?}else{None}}else{None};
                let mut boundary_loss=if let Some(action)=demonstration{if let Some(p)=predictions.get(action){
                    if let Some(slots)=acquired_query_slots(p,measurement,*pair_offset){let targets=visible_boundaries(model,measurement,*pair_offset,slots)?;if targets.is_empty(){None}else{Some((model.demonstrated_boundary_from_signal(&p.signal(model,slots)?,*pair_offset as usize,&targets)?*targets.len() as f64,targets.len() as f64))}}else{None}
                }else{None}}else{None};
                let (teacher_projection,teacher_mask,teacher_boundary)=if let Some((motor,novel))=teacher_prior.remove(decision){
                    if let Some(slots)=acquired_slots(1,measurement,*pair_offset){
                        let rows=measurement.pairs.local_pairs.iter().map(|p|if novel.contains(p){1i64}else{0i64}).collect::<Vec<_>>();
                        let mask=Tensor::from_slice(&rows).to_device(measurement.pairs.valid.device()).reshape([-1,1]).ne(0).expand_as(&measurement.pairs.valid).logical_and(&measurement.pairs.valid);
                        if mask.any().int64_value(&[])!=0{
                            let signal=model.motor_signal_at_pair(&motor,slots,*pair_offset as usize)?;let projected=project_motor_signal(&signal,slots,measurement,*pair_offset)?;
                            let targets=visible_boundaries(model,measurement,*pair_offset,slots)?;
                            let boundary=replay_boundary(model,&mut arena,*decision,BoundaryKind::Teacher,&signal,*pair_offset as usize,targets)?;
                            (projected,Some(mask),boundary)
                        }else{(None,None,None)}
                    }else{(None,None,None)}
                }else{(None,None,None)};
                // The actual emitted sampled drive at these exact coordinates
                // receives signed local error through its original noise and
                // brain intent. This is neither a hidden outcome nor a new
                // sample, and it also gives the original motor scale credit.
                let mut wire_correction=actual_wire_correction(model,&predictions,wire_teacher,measurement,&listener_coverage)?;
                if let Some((e,true))=echo_teacher{let (p,b)=echo_legacy(model,&predictions,e,measurement,*decision)?;demo_projection=p;boundary_loss=b;wire_correction=echo_wire_correction(model,&predictions,e,measurement,*decision,&listener_coverage)?;}
                // Measured projection is a distinct real receipt. The joint
                // probability target is owned by one actual response H, not
                // every observation. Scratch is permitted only as real H fallback.
                let certified_relative=Vec::new();
                let (teacher_rehearsal,rehearsal_boundary)=if let Some((e,_))=echo_teacher{if let Some(slots)=acquired_slots(1,measurement,e.output_offset){
                    let signal=if let Some(z)=teacher_signal.as_ref(){z.narrow(1,0,slots as i64)}else{let motor=model.intent(&working)?.state;model.motor_signal_at_pair(&motor,slots,e.output_offset as usize)?};
                    let y=echo_motor_signal(&signal,e,measurement,slots)?;
                    
                    (Some(pair_error(&y,&measurement.pairs.values,&measurement.pairs.valid,measurement.quantization_bound)?),None)
                }else{(None,None)}}else if *is_teacher{if let Some(slots)=acquired_slots(1,measurement,*pair_offset){
                    let signal=if let Some(z)=teacher_signal.as_ref(){z.shallow_clone()}else{let motor=model.intent(&working)?.state;model.motor_signal_at_pair(&motor,slots,*pair_offset as usize)?};
                    let projected=project_motor_signal(&signal,slots,measurement,*pair_offset)?;
                    let target=if let Some(p)=projected{Some(pair_error(&p,&measurement.pairs.values,&measurement.pairs.valid,measurement.quantization_bound)?)}else{None};
                    let boundaries=visible_boundaries(model,measurement,*pair_offset,slots)?;
                    let boundary=replay_boundary(model,&mut arena,*decision,BoundaryKind::Rehearsal,&signal,*pair_offset as usize,boundaries)?;
                    (target,boundary)
                }else{(None,None)}}else{(None,None)};
                for proof in joint_scratch{
                    let e=&proof.binding;let edges=joint_verified_boundaries(&proof.boundaries,&proof.external_boundaries)?;let slots=joint_certificate_slots(model,e,&proof.subsets,edges,1)?.max(proof.direct.as_ref().map_or(1,|d|d.slots));
                    let intent=if let Some(z)=teacher_intent.as_ref(){z.shallow_clone()}else{model.intent(&working)?.state};let signal=if teacher_intent.is_some()&&echo_teacher.as_ref().is_some_and(|(b,_)|b.output_offset==e.output_offset)&&teacher_signal.as_ref().is_some_and(|z|z.size()[1] as usize>=slots){teacher_signal.as_ref().unwrap().narrow(1,0,slots as i64)}else{model.motor_signal_at_pair(&intent,slots,e.output_offset as usize)?};
                    let (relative,_,_)=relative_examples(model,&signal,e,slots,&proof.certified,false)?;
                    let mut p=ProposalCertificateReplay{action:*decision,epoch:*epoch,relative,mass:None,risk:None,boundary:None,direct:None};
                    joint_certificate_terms(model,&mut arena,&mut p,&signal,e,&proof.subsets,edges,&intent,proof.direct.as_ref())?;
                    proposal_certificates.push(p);
                }
                let certified_likelihood=None;let certified_risk_bound=None;let complete_expression=None;let expression_risk_bound=None;let complete_boundary=None;let verified_decision=None;
                measures.push(ReplayMeasure{pair_scores:None,relative_teacher:certified_relative,certified_likelihood,certified_risk_bound,complete_boundary,complete_expression,expression_risk_bound,verified_decision,epoch:*epoch,decision:*decision,predicted:prior,actual:m.pairs.values.detach(),valid:m.pairs.valid.shallow_clone(),post_prediction:if let Some(p)=post{p}else{model.predict_measurement_pairs(&working,control,*source_len,*pair_offset)?},originating_forecast:earlier,demo_actual:demo_projection.as_ref().map(|_|measurement.pairs.values.detach()),demo_projection,wire_correction,extra_echo:Vec::new(),teacher_rehearsal,rehearsal_boundary,boundary_loss,teacher_actual:teacher_mask.as_ref().map(|_|measurement.pairs.values.detach()),teacher_quantization_bound:measurement.quantization_bound,teacher_projection,teacher_mask,teacher_boundary,quantization_bound:m.quantization_bound});}
            }
            ReplayOp::ListenerWireFeedback{epoch,action,offset,version,residual,actual,..}=>{
                if !port_only{
                    let p=predictions.get(action).ok_or("actual listener receipt lost sampled prediction")?;
                    let wave=if let Some(w)=p.port_wave.borrow().as_ref(){w.shallow_clone()}else{p.wave(model)?.ok_or("actual listener receipt lost frozen sampled noise")?};
                    let start=offset.checked_sub(p.drive.pair_offset as u64).ok_or("actual listener offset before sampled proposal")? as i64;
                    let count=residual.size()[0];if start+count>wave.size()[0]||count<=0||residual.size()!=actual.size(){return Err("actual listener feedback exceeds factual ACK extent".into())}
                    listener_wire.push(ListenerWireReplay{epoch:*epoch,key:(*action,*offset,*version),wave:wave.narrow(0,start,count),residual:residual.shallow_clone(),actual:actual.shallow_clone()});
                }
            }
            ReplayOp::EchoWireFeedback{decision,measurement,binding,append}=>{
                // Late external verification attaches loss only, after the
                // original actual observation and output choices replayed.
                if let Some(m)=measures.iter_mut().find(|m|m.decision==*decision){
                    let (p,b)=echo_legacy(model,&predictions,binding,measurement,*decision)?;
                    let wire=echo_wire_correction(model,&predictions,binding,measurement,*decision,&listener_coverage)?;
                    if *append{
                        let demo=p.map(|x|(x,measurement.pairs.values.detach(),measurement.pairs.valid.shallow_clone(),measurement.quantization_bound));
                        m.extra_echo.push((demo,b,wire));
                    }else{
                        m.demo_actual=p.as_ref().map(|_|measurement.pairs.values.detach());m.demo_projection=p;m.boundary_loss=b;
                        m.wire_correction=wire;
                    }
                }
            }
            ReplayOp::PortGeometryFeedback{epoch,action,geometry,original,teacher}=>{
                let (intent,drive)=if let Some(p)=predictions.get(action){(&p.motor_intent,&p.drive)}else if let Some((intent,drive))=port_motor.get(action){(intent,drive)}else{return Err("actual ACK lost sampled origin".into())};
                let (raw_signal,prior_signal)=match ready{ReplayReady::PortSignals(s,p)=>(s,p),_=>{let x=if let Some(p)=predictions.get(action){p.signal(model,drive.slots)?}else{model.motor_signal_at_pair(intent,drive.slots,drive.pair_offset)?};(x,None)}};
                let wave=model.fixed_noise_from_signal(&raw_signal,drive)?.ok_or("actual ACK decoder feedback missing original noise")?;if let Some(p)=predictions.get(action){*p.port_wave.borrow_mut()=Some(wave.shallow_clone());}
                let dist=if port_only{None}else{Some(geometry.discrepancy(&wave)?.0)};
                let mut distance=dist.as_ref().map(|d|d.sum(d.kind())).unwrap_or_else(||zero_lp(&wave));let mut count=dist.as_ref().map_or(0.,|d|d.numel() as f64);
                let mut lost=zero_lp(&wave).detach();let mut legal_count=0.;
                let mut target=None;let intent_mass=None;let intent_risk_bound=None;let boundary=None;let mut keep_boundary=None;
                if let Some(t)=teacher{
                    let e=&t.binding;let n=e.input_angles.size()[0] as usize;
                    let slots=((e.output_offset as usize%DEVICE_PAIRS+n+DEVICE_PAIRS-1)/DEVICE_PAIRS).max(drive.slots);
                    let remaining=e.remaining.borrow();let mut rows=Vec::new();let mut grid=Vec::new();let mut values=Vec::<f64>::new();let q=(1usize<<e.grouping)-1;
                    for &j in &t.prior{if let Some(r)=remaining.get(&j).filter(|r|r.len()==1){let k=*r.iter().next().unwrap();rows.push(j as i64);grid.push([(k/(q+1)) as i64,(k%(q+1)) as i64]);values.extend([2.*(k/(q+1)) as f64/q as f64-1.,2.*(k%(q+1)) as f64/q as f64-1.]);}}
                    let signal=if port_only{raw_signal.shallow_clone()}else if let Some(s)=prior_signal{s}else if slots==drive.slots&&e.output_offset as usize==drive.pair_offset{raw_signal.shallow_clone()}else{model.motor_signal_at_pair(intent,slots,e.output_offset as usize)?};
                    
                    if !port_only&&!rows.is_empty(){
                        let ix=Tensor::from_slice(&rows).to_device(wave.device());
                        let centres=Tensor::from_slice(&values).to_device(wave.device()).to_kind(wave.kind()).reshape([-1,2]);
                        
                        // Correct-disc sampled feedback uses only matching full
                        // physical extent; unknown parts keep unspecific geometry.
                        if wave.size()[0]==n as i64&&drive.ended{
                            let y=geometry.normalized(&wave).index_select(0,&ix);
                            let norm=(&y-&centres).square().sum_dim_intlist(&[1i64][..],false,y.kind()).clamp_min(1e-24).sqrt();
                            target=Some(((norm-(geometry.limit()-8e-6)).clamp_min(0.).square().sum(y.kind()),rows.len() as f64));
                            let dist=dist.as_ref().ok_or("missing actual port geometry loss")?;distance=&distance-dist.index_select(0,&ix).sum(dist.kind());count-=rows.len() as f64;
                        }
                    }
                    // Only a genuine complete successful listener receipt plus
                    // independent full acquisition may protect a correct disc.
                    if t.success&&e.complete.get()&&wave.size()[0]==n as i64&&drive.ended&&remaining.len()==n&&remaining.values().all(|r|r.len()==1){
                        let mut values=Vec::<f64>::new();for j in 0..n{let k=*remaining[&j].iter().next().unwrap();values.extend([2.*(k/(q+1)) as f64/q as f64-1.,2.*(k%(q+1)) as f64/q as f64-1.]);}
                        let centres=Tensor::from_slice(&values).to_device(wave.device()).to_kind(wave.kind()).reshape([-1,2]);
                        let norm=|x:&Tensor|(geometry.normalized(x)-&centres).square().sum_dim_intlist(&[1i64][..],false,x.kind()).sqrt();
                        if norm(original).lt(geometry.limit()).all().int64_value(&[])!=0{
                            // Same correct codeword in the fixed actual block,
                            // never merely any point of the legal union.
                            lost=norm(&wave).ge(geometry.limit()).to_kind(wave.kind()).sum(wave.kind()).detach();legal_count=n as f64;
                            // Actual completed, correct, independently certified
                            // emitted boundary only. Keep this distinct from
                            // general teacher boundary BCE and task proxy.
                            if !port_only&&drive.ended&&drive.nbits>0&&drive.nbits%8==0&&drive.pair_offset as u64==e.output_offset{
                                let k=drive.nbits/8;let visible=(1..=k).map(|i|(i,i<k)).collect::<Vec<_>>();
                                keep_boundary=replay_boundary(model,&mut arena,*action,BoundaryKind::KeepPort,&signal,e.output_offset as usize,visible)?;
                            }
                        }
                    }
                }
                port_geometry.push(PortReplay{action:*action,epoch:*epoch,distance,count,lost_legal:lost,legal_count,keep_boundary,target,intent_mass,intent_risk_bound,boundary});
            }
            ReplayOp::ProposalCertificateFeedback{epoch,action,binding,certified,subsets,boundaries,external_boundaries,direct}=>{
                if !port_only{
                    let e=binding;
                    let (intent,drive)=if let Some(p)=predictions.get(action){(&p.motor_intent,&p.drive)}else{let (i,d)=port_motor.get(action).ok_or("actual certificate proposal missing original intent")?;(i,d)};
                    let edges=joint_verified_boundaries(boundaries,external_boundaries)?;let slots=joint_certificate_slots(model,e,subsets,edges,drive.slots)?.max(direct.as_ref().map_or(1,|d|d.slots));
                    let signal=match ready{ReplayReady::ProposalCertificateSignal(s)=>s,_=>model.motor_signal_at_pair(intent,slots,e.output_offset as usize)?};
                    let (relative,_,_)=relative_examples(model,&signal,e,slots,certified,false)?;
                    let mut p=ProposalCertificateReplay{action:*action,epoch:*epoch,relative,mass:None,risk:None,boundary:None,direct:None};
                    joint_certificate_terms(model,&mut arena,&mut p,&signal,e,subsets,edges,intent,direct.as_ref())?;
                    proposal_certificates.push(p);
                }
            }
            ReplayOp::Think{decision,duration,origin,write,sampled}=>{
                let lp=if need_credit(*decision){match origin {WorkPolicy::Explicit=>zero_lp(&working),WorkPolicy::NativeThought{sampled:true}=>if let Some((a,row))=arena.as_mut(){a.scalar_policy(*row,*decision,&working,false,true,*duration)}else{model.thought_logp_at(&working,true,*duration)},WorkPolicy::NativeThought{sampled:false}=>zero_lp(&working),WorkPolicy::Observation(p)=>if let Some((a,row))=arena.as_mut(){a.policy(*row,*decision,&working,p)}else{replay_policy(model,&working,p)?}}}else{zero_lp(&working).detach()};
                let next=match ready{ReplayReady::Think(x)=>x,_=>model.think(&working,*duration)?};let msg=Tensor::zeros([1,48],(next.kind(),next.device()));
                let lp=lp;
                persistent=if v11_state(&working){model.query_commit(&next,&persistent).0}else{model.commit_replay(&next,&persistent,*write)};working=next;credits.insert(*decision,lp);
                if matches!(origin,WorkPolicy::NativeThought{sampled:true})||matches!(origin,WorkPolicy::Observation(p) if p.source_sampled||p.control.latent.is_some()){sampled_ids.insert(*decision);}
            }
            ReplayOp::ObservationWait{decision,policy}=>{credits.insert(*decision,if need_credit(*decision){if let Some((a,row))=arena.as_mut(){a.policy(*row,*decision,&working,policy)}else{replay_policy(model,&working,policy)?}}else{zero_lp(&working).detach()});if policy.source_sampled||policy.control.latent.is_some(){sampled_ids.insert(*decision);}}
            ReplayOp::ThoughtWait{decision,duration,sampled}=>{credits.insert(*decision,if *sampled&&need_credit(*decision){if let Some((a,row))=arena.as_mut(){a.scalar_policy(*row,*decision,&working,false,false,*duration)}else{model.thought_logp_at(&working,false,*duration)}}else{zero_lp(&working).detach()});if *sampled{sampled_ids.insert(*decision);}}
            ReplayOp::Intent{decision,duration,write,sampled}=>{
                let before=working.shallow_clone();let intent=match ready{ReplayReady::Intent(x)=>x,_=>model.intent_at(&working,*duration)?};
                working=intent.state.shallow_clone();persistent=if v11_state(&working){model.query_commit(&working,&persistent).0}else{model.commit_replay(&working,&persistent,*write)};
                credits.insert(*decision,zero_lp(&working));last_intent=Some((before,intent));
            }
            ReplayOp::Proposal{action,drive,elapsed,intervenes,sampled,behavior_intervention_logit}=>{
                let (before,intent)=last_intent.take().ok_or("actual proposal missing actual prelinguistic calculation")?;
                let nc=*sampled&&need_credit(*action);let np=need_prediction(*action);let nm=need_port_motor(*action);
                if nc||np{
                    let (f,planned_lp)=match ready{ReplayReady::Proposal(f,lp)=>(f,lp),_ => (model.forecast_action(&before,&intent,drive,*elapsed)?,None)};
                    let mut signal_cache=BTreeMap::new();
                    let lp=if nc{let d=if let Some(d)=planned_lp{d}else{let score=model.intervention_logit(&intent,&f).reshape([]).to_kind(Kind::Double);let signal=model.motor_signal_at_pair(&intent.state,drive.slots,drive.pair_offset)?;let mut density=model.drive_density_from_signal(&intent.state,drive,drive.slots,&signal)?;if !drive.refinement.is_empty(){model.refinement_path_density_batch(&before,&[&intent],&[drive],&[*elapsed],std::slice::from_mut(&mut density))?;}ProposalDensity{drive:density,signal,logit:score.shallow_clone(),intervention:if drive.length==0{zero_lp(&score)}else if *intervenes{score.log_sigmoid()}else{(-&score).log_sigmoid()}}};
                        signal_cache.insert(drive.slots,d.signal.shallow_clone());
                        if let Some(m)=MotorReplayScore::from_density(&d,drive,&intent,&before,&f,*elapsed,*intervenes,behavior_intervention_logit.as_ref(),model)?{motor_scores.insert(*action,m);}
                        &d.drive.total+&d.intervention}else{zero_lp(&working).detach()};credits.insert(*action,lp);
                    if nm&&!np{port_motor.insert(*action,(intent.state.shallow_clone(),drive.snapshot()));}if np{let natural_risk_logit=f.natural_risk_logit.shallow_clone();let natural_risk_features=f.natural_risk_features.detach();let risk_features=if *intervenes{f.action_risk_features.detach()}else{natural_risk_features.shallow_clone()};let risk=if *intervenes{f.action_risk}else{f.natural_risk};let risk_logit=if *intervenes{f.action_risk_logit}else{f.natural_risk_logit};let external=if *intervenes{f.external_prediction}else{f.natural_external};
                        let forecast_state=if *intervenes{f.acted}else{f.natural};predictions.insert(*action,ReplayPrediction{risk,risk_logit,natural_risk_logit,risk_features,natural_risk_features,intervenes:*intervenes,external,forecast_state,motor_intent:intent.state,drive:drive.snapshot(),drive_slots:drive.slots,drive_pair_offset:drive.pair_offset as u64,motor_signals:std::cell::RefCell::new(signal_cache),sampled_wave:std::cell::RefCell::new(None),port_wave:std::cell::RefCell::new(None)});}
                }else{if nm{port_motor.insert(*action,(intent.state,drive.snapshot()));}credits.insert(*action,zero_lp(&working).detach());}
                if *sampled{sampled_ids.insert(*action);if drive.raw.is_some()&&drive.length>0{raw_proposals.insert(*action);}}
            }
            ReplayOp::ActualOutput{decision,frame,elapsed,write,sampled}=>{
                let next=match ready{ReplayReady::Output(x)=>x,_=>model.actuate(&working,frame,*elapsed)?};
                credits.insert(*decision,zero_lp(&next));
                persistent=model.commit_replay(&next,&persistent,*write);working=next;
            }
        }
        if matches!(op,ReplayOp::SensorCommand{..}|ReplayOp::SensorComplete{..}|ReplayOp::Think{..}|ReplayOp::Intent{..}|ReplayOp::ActualOutput{..}|ReplayOp::EpochBoundary{..})&&(!matching_verified(&working,&layout,defer_state_check)||!matching_verified(&persistent,&layout,defer_state_check)){return Err("actual history replay left valid native field layout".into());}
        Ok(ReplayCursor{listener_wire,listener_coverage,proposal_certificates,working,persistent,credits,geometry_credits,terminal_logits,sampled_ids,raw_proposals,motor_scores,predictions,port_motor,measures,port_geometry,sensor_prior,teacher_prior,last_intent})
}
fn replay_history(model:&Model,initial:&Tensor,persistent_initial:&Tensor,ops:&[ReplayOp],represent_actual_sources:bool)->R<FixedReplay>{replay_history_planned(model,initial,persistent_initial,ops,represent_actual_sources,None)}
fn replay_history_planned(model:&Model,initial:&Tensor,persistent_initial:&Tensor,ops:&[ReplayOp],represent_actual_sources:bool,plan:Option<&ReplayPlan>)->R<FixedReplay>{
    let mut cursor=ReplayCursor::new(initial,persistent_initial,listener_wire_coverage(ops));let mut cache=RepresentationCache::new();
    for op in ops {cursor=replay_step(model,cursor,op,represent_actual_sources,ReplayReady::None,&mut cache,plan,false,None)?;}
    Ok(cursor.finish())
}
/// A frontier contains at most one next actual state-changing event per
/// independent row. Local scalar operations remain in recorded order; no
/// cross-row state or receipt ever becomes another row's input.
fn replay_batch(model:&Model,rows:&[&Session],represent:bool)->R<(Vec<FixedReplay>,[usize;4])>{replay_batch_planned(model,rows,represent,None)}
fn replay_batch_planned(model:&Model,rows:&[&Session],represent:bool,plans:Option<&[ReplayPlan]>)->R<(Vec<FixedReplay>,[usize;4])>{
    replay_batch_planned_budgeted(model,rows,represent,plans,None)
}
/// Memory is a computation budget only; it cannot alter any actual row or
/// its events. Abort this disposable graph before the allocator reaches the
/// reserved device margin; exact tiled replay is the recovery path.
const FULL_GRAPH_BUDGET_ERROR:&str="actual whole-window CUDA graph exceeds safe allocator budget";
fn check_graph_budget(device:Device,budget:Option<u64>)->R<()>{
    if let Some(limit)=budget{
        let m=crate::device::cuda_allocator_memory(device,0).ok_or("whole-window CUDA allocator telemetry unavailable")?;
        if m.allocated>limit{return Err(FULL_GRAPH_BUDGET_ERROR.into())}
    }
    Ok(())
}
fn replay_batch_planned_budgeted(model:&Model,rows:&[&Session],represent:bool,plans:Option<&[ReplayPlan]>,budget:Option<u64>)->R<(Vec<FixedReplay>,[usize;4])>{
    replay_batch_planned_evidence(model,rows,represent,plans,budget,None,0)
}
/// Immutable factual replay schedule. Every index refers to an existing
/// per-row actual operation; no tensor or policy output affects scheduling.
enum ReplayScheduleStep{Serial(Vec<(usize,usize)>),Frontier(usize,Vec<usize>,Vec<usize>)}
struct ReplaySchedule{steps:Vec<ReplayScheduleStep>,lengths:Vec<usize>}
impl ReplaySchedule{
    fn compile(rows:&[&Session],plans:Option<&[ReplayPlan]>)->R<Self>{
        if plans.is_some_and(|p|p.len()!=rows.len()){return Err("actual replay schedule plan mismatch".into())}
        fn tag(op:&ReplayOp)->Option<usize>{match op{ReplayOp::Think{..}=>Some(0),ReplayOp::Intent{..}=>Some(1),ReplayOp::ActualOutput{..}=>Some(2),ReplayOp::SensorComplete{..}=>Some(3),ReplayOp::SensorRequest{..}=>Some(4),ReplayOp::Proposal{..}=>Some(5),ReplayOp::PortGeometryFeedback{..}=>Some(6),ReplayOp::SensorCommand{..}=>Some(7),ReplayOp::ProposalCertificateFeedback{..}=>Some(8),_=>None}}
        let mut offsets=vec![0;rows.len()];let mut steps=Vec::new();
        loop{
            if plans.is_some_and(|p|p.iter().zip(&offsets).all(|(r,at)|r.port_prefix.is_some_and(|limit|*at>=limit))){break}
            let mut ready:[Vec<usize>;9]=std::array::from_fn(|_|Vec::new());let mut serial=Vec::new();
            for (i,row) in rows.iter().enumerate(){while offsets[i]<row.replay_ops.len(){if let Some(k)=tag(&row.replay_ops[offsets[i]]){ready[k].push(i);break}serial.push((i,offsets[i]));offsets[i]+=1;}}
            if !serial.is_empty(){steps.push(ReplayScheduleStep::Serial(serial));}
            if ready.iter().all(Vec::is_empty){break}
            for (k,ids) in ready.into_iter().enumerate(){if ids.is_empty(){continue}let indices=ids.iter().map(|&i|offsets[i]).collect::<Vec<_>>();for &i in &ids{offsets[i]+=1;}steps.push(ReplayScheduleStep::Frontier(k,ids,indices));}
        }
        Ok(Self{steps,lengths:rows.iter().map(|r|r.replay_ops.len()).collect()})
    }
    fn validate(&self,rows:&[&Session])->R<()>{if self.lengths.len()!=rows.len()||self.lengths.iter().zip(rows).any(|(&n,r)|n!=r.replay_ops.len()){return Err("actual replay tape changed after schedule compilation".into())}Ok(())}
}
fn replay_batch_planned_evidence(model:&Model,rows:&[&Session],represent:bool,plans:Option<&[ReplayPlan]>,budget:Option<u64>,motor:Option<&mut MotorMomentCollector>,row_base:usize)->R<(Vec<FixedReplay>,[usize;4])>{
    let schedule=ReplaySchedule::compile(rows,plans)?;replay_batch_scheduled(model,rows,represent,plans,budget,motor,row_base,&schedule)
}
fn replay_batch_scheduled(model:&Model,rows:&[&Session],represent:bool,plans:Option<&[ReplayPlan]>,budget:Option<u64>,motor:Option<&mut MotorMomentCollector>,row_base:usize,schedule:&ReplaySchedule)->R<(Vec<FixedReplay>,[usize;4])>{
    let device=rows.first().ok_or("no independent ready replay rows")?.working.device();
    check_graph_budget(device,budget)?;
    if plans.is_some_and(|p|p.len()!=rows.len()){return Err("one actual dependency plan per independent row required".into());}
    let mut cursors=rows.iter().map(|r|Some(ReplayCursor::new(&r.replay_initial_working,&r.replay_initial_persistent,listener_wire_coverage(&r.replay_ops)))).collect::<Vec<_>>();
    schedule.validate(rows)?;
    // One immutable parameter projection chart per actual replay evaluation.
    // Every frontier shares its parameter-only graph; candidate and gradient
    // tiles each construct a new chart. No state or receipt is shared.
    let projection=(model.operator_version>=20).then(||model.query_projection_bundle());
    let mut widths=[0usize;4];let mut cache=RepresentationCache::new();let mut arena=EvidenceArena::default();let mut budget_ops=0usize;
    for step in &schedule.steps{
        match step{
        ReplayScheduleStep::Serial(entries)=>{for &(i,index) in entries{
            let op=&rows[i].replay_ops[index];let c=cursors[i].take().unwrap();cursors[i]=Some(replay_step(model,c,op,represent,ReplayReady::None,&mut cache,plans.map(|p|&p[i]),false,Some((&mut arena,i)))?);
            if budget.is_some(){budget_ops+=1;if budget_ops%64==0{check_graph_budget(device,budget)?;}}
        }},
        ReplayScheduleStep::Frontier(k,ids,indices)=>{let k=*k;
            let states=Tensor::cat(&ids.iter().map(|&i|cursors[i].as_ref().unwrap().working.shallow_clone()).collect::<Vec<_>>(),0);
            let ops=ids.iter().zip(indices).map(|(&i,&index)|&rows[i].replay_ops[index]).collect::<Vec<_>>();
            let batch=(||->R<Vec<ReplayReady>> {match k {
                0=>{let durations=ops.iter().map(|o|if let ReplayOp::Think{duration,..}=o{*duration}else{unreachable!()}).collect::<Vec<_>>();
                    let x=model.think_batch(&states,&durations)?;Ok((0..ids.len()).map(|j|ReplayReady::Think(x.narrow(0,j as i64,1))).collect())},
                1=>{let durations=ops.iter().map(|o|if let ReplayOp::Intent{duration,..}=o{*duration}else{unreachable!()}).collect::<Vec<_>>();
                    Ok(model.intent_at_batch(&states,&durations)?.into_iter().map(ReplayReady::Intent).collect())},
                2=>{let frames=Tensor::cat(&ops.iter().map(|o|if let ReplayOp::ActualOutput{frame,..}=o{frame.shallow_clone()}else{unreachable!()}).collect::<Vec<_>>(),0);
                    // Older operator versions may have actual elapsed effects;
                    // only batch when the currently defined actuator API is
                    // duration independent (v11+).
                    if model.operator_version<11{return Err("legacy actuator replay requires own elapsed interval".into());}
                    let x=model.actuate_batch(&states,&frames)?;Ok((0..ids.len()).map(|j|ReplayReady::Output(x.narrow(0,j as i64,1))).collect())},
                3=>{let persistent=Tensor::cat(&ids.iter().map(|&i|cursors[i].as_ref().unwrap().persistent.shallow_clone()).collect::<Vec<_>>(),0);
                    let ms=represented_measurements_batch(model,&ops,represent,&mut cache)?;let mut lengths=Vec::new();let mut writes=Vec::new();
                    for op in &ops {if let ReplayOp::SensorComplete{source_len,write,..}=op{lengths.push(*source_len);writes.push(*write);}else{unreachable!()}}
                    let refs=ms.iter().collect::<Vec<_>>();let updates=model.observation_batch_with_projection(&states,&persistent,&refs,&lengths,false,projection.as_ref())?;
                    if updates.len()!=ids.len(){return Err("missing actual independent replay observation row".into());}
                    let mut teacher_rows=Vec::new();let mut groups:BTreeMap<usize,Vec<(usize,usize,usize)>>=BTreeMap::new();
                    for (j,op) in ops.iter().enumerate(){if plans.is_some_and(|p|p[ids[j]].port_prefix.is_some()){continue;}if let ReplayOp::SensorComplete{measurement,pair_offset,is_teacher,echo_teacher,verified_teacher,..}=op{
                        let offset=if let Some((e,_))=echo_teacher{Some(e.output_offset)}else if *is_teacher{Some(*pair_offset)}else{None};
                        if let Some(offset)=offset{if let Some(slots)=verified_teacher.as_ref().map(|w|(offset as usize%DEVICE_PAIRS+w.block.pair_count()+DEVICE_PAIRS-1)/DEVICE_PAIRS).or_else(||acquired_slots(1,measurement,offset)){let pos=teacher_rows.len();teacher_rows.push(j);groups.entry(slots).or_default().push((pos,j,offset as usize));}}
                    }}
                    let mut teacher_signals=(0..updates.len()).map(|_|None).collect::<Vec<Option<Tensor>>>();let mut teacher_intents=(0..updates.len()).map(|_|None).collect::<Vec<Option<Tensor>>>();
                    if !teacher_rows.is_empty(){let teacher_states=Tensor::cat(&teacher_rows.iter().map(|&i|updates[i].working.shallow_clone()).collect::<Vec<_>>(),0);let intents=model.rehearsal_intent_batch(&teacher_states)?;for (pos,&j) in teacher_rows.iter().enumerate(){teacher_intents[j]=Some(intents.narrow(0,pos as i64,1));}
                        for (slots,group) in groups{let ti=Tensor::from_slice(&group.iter().map(|(pos,_,_)|*pos as i64).collect::<Vec<_>>()).to_device(intents.device());let selected=intents.index_select(0,&ti);let offsets=group.iter().map(|(_,_,o)|*o).collect::<Vec<_>>();let signal=model.motor_signal_at_pairs_batch(&selected,slots,&offsets)?;
                            for (row,(_,j,_)) in group.iter().enumerate(){teacher_signals[*j]=Some(signal.narrow(0,row as i64,1));}
                        }
                    }
                    let mut post=if plans.is_some_and(|p|ids.iter().all(|&i|p[i].port_prefix.is_some())){None}else{model.predict_measurement_pairs_batch(&Tensor::cat(&updates.iter().map(|u|u.working.shallow_clone()).collect::<Vec<_>>(),0),&ops.iter().map(|o|if let ReplayOp::SensorComplete{control,..}=o{control}else{unreachable!()}).collect::<Vec<_>>(),&lengths,&ops.iter().map(|o|if let ReplayOp::SensorComplete{pair_offset,..}=o{*pair_offset}else{unreachable!()}).collect::<Vec<_>>()).ok().map(|v|v.into_iter())};
                    Ok(ms.into_iter().zip(updates).enumerate().map(|(j,(m,mut u))|{u.persistent=model.commit_replay(&u.working,&persistent.narrow(0,j as i64,1),writes[j]);u.write=writes[j];ReplayReady::Sensor(m,u,teacher_signals[j].take(),post.as_mut().and_then(Iterator::next),teacher_intents[j].take())}).collect())
                },4=>{
                    let mut hs=Vec::new();let mut cs=Vec::new();let mut ls=Vec::new();let mut os=Vec::new();let mut map=Vec::new();let mut out=(0..ids.len()).map(|_|ReplayReady::None).collect::<Vec<_>>();
                    for (j,(&i,op)) in ids.iter().zip(&ops).enumerate(){if let ReplayOp::SensorRequest{decision,control,source_len,pair_offset,cause,..}=op{
                        if plans.is_some_and(|p|!p[i].need_measure(*decision)){continue}let c=cursors[i].as_ref().unwrap();let a=hs.len();hs.push(c.working.shallow_clone());cs.push(control);ls.push(*source_len);os.push(*pair_offset);
                        let b=cause.and_then(|id|c.predictions.get(&id)).map(|prev|{let b=hs.len();hs.push(prev.forecast_state.shallow_clone());cs.push(control);ls.push(*source_len);os.push(*pair_offset);b});map.push((j,a,b));
                    }}
                    if !hs.is_empty(){let v=model.predict_measurement_pairs_batch(&Tensor::cat(&hs,0),&cs,&ls,&os)?;for (j,a,b) in map{out[j]=ReplayReady::Request(v[a].shallow_clone(),b.map(|b|v[b].shallow_clone()));}}
                    Ok(out)
                },5=>{
                    // Actual proposal forecasts are scratch state transitions,
                    // never actual ACKs. Batch only real causal dependencies
                    // from these independent row histories. Empty-at-origin
                    // drives use the existing exact serial no-frame law.
                    let mut out=(0..ids.len()).map(|_|ReplayReady::None).collect::<Vec<_>>();
                    let mut chosen=Vec::new();let mut before=Vec::new();let mut intents=Vec::new();let mut drives=Vec::new();let mut elapsed=Vec::new();let mut need_lp=Vec::new();
                    if model.operator_version<11{return Ok(out)}
                    for (j,(&i,op)) in ids.iter().zip(&ops).enumerate(){if let ReplayOp::Proposal{action,drive,elapsed:e,intervenes,sampled,..}=op{
                        let nc=*sampled&&plans.map_or(true,|p|p[i].need_credit(*action));let np=plans.map_or(true,|p|p[i].need_prediction(*action));
                        if !(nc||np)||(2*(drive.pair_offset%24)+drive.length+47)/48==0{continue}
                        let (pre,intent)=cursors[i].as_ref().unwrap().last_intent.as_ref().ok_or("actual proposal missing real intent prefix")?;
                        chosen.push(j);before.push(pre);intents.push(intent);drives.push(drive);elapsed.push(*e);need_lp.push((nc,*intervenes));
                    }}
                    if !chosen.is_empty(){
                        let mut selected=(0..chosen.len()).map(|_|None).collect::<Vec<Option<Forecast>>>();let mut density_facts=(0..chosen.len()).map(|_|None).collect::<Vec<Option<(DriveDensity,Tensor)>>>();
                        let needed=need_lp.iter().enumerate().filter_map(|(i,&(nc,_))|nc.then_some(i)).collect::<Vec<_>>();
                        let mut slots:BTreeMap<usize,Vec<usize>>=BTreeMap::new();for &i in &needed{slots.entry(drives[i].slots).or_default().push(i);}
                        for (slot,group) in slots{
                            let states=Tensor::cat(&group.iter().map(|&i|&intents[i].state).collect::<Vec<_>>(),0);
                            let offsets=group.iter().map(|&i|drives[i].pair_offset).collect::<Vec<_>>();
                            let signals=model.motor_signal_at_pairs_batch(&states,slot,&offsets)?;
                            let signal_rows=(0..group.len()).map(|j|signals.narrow(0,j as i64,1)).collect::<Vec<_>>();let actual=group.iter().map(|&i|drives[i]).collect::<Vec<_>>();
                            let mut density=model.drive_density_from_signals_batch(&states,&actual,&signal_rows.iter().collect::<Vec<_>>())?;if actual.iter().any(|d|!d.refinement.is_empty()){let pre=Tensor::cat(&group.iter().map(|&i|before[i]).collect::<Vec<_>>(),0);let native=group.iter().map(|&i|intents[i]).collect::<Vec<_>>();let times=group.iter().map(|&i|elapsed[i]).collect::<Vec<_>>();let paired=model.refinement_path_density_batch(&pre,&native,&actual,&times,&mut density)?;for (&i,f) in group.iter().zip(paired){selected[i]=f;}}
                            for ((&i,drive_density),signal) in group.iter().zip(density).zip(signal_rows){density_facts[i]=Some((drive_density,signal));}
                        }
                        let forecast=model.forecast_missing_batch(&Tensor::cat(&before,0),&intents,&drives,&elapsed,selected,projection.as_ref())?;let forecast_refs=forecast.iter().collect::<Vec<_>>();let logits=model.intervention_logits_batch(&forecast_refs);
                        for (i,(j,f)) in chosen.into_iter().zip(forecast).enumerate(){let lp=density_facts[i].take().map(|(drive_density,signal)|{let score=logits.get(i as i64).to_kind(Kind::Double);ProposalDensity{drive:drive_density,signal,logit:score.shallow_clone(),intervention:if drives[i].length==0{zero_lp(&score)}else if need_lp[i].1{score.log_sigmoid()}else{(-&score).log_sigmoid()}}});out[j]=ReplayReady::Proposal(f,lp);}
                    }
                    Ok(out)
                },6=>{
                    let mut jobs:BTreeMap<usize,Vec<(usize,bool,Tensor,usize)>>=BTreeMap::new();let mut out=(0..ids.len()).map(|_|None).collect::<Vec<Option<Tensor>>>();let mut priors=(0..ids.len()).map(|_|None).collect::<Vec<Option<Tensor>>>();
                    for (j,(&i,op)) in ids.iter().zip(&ops).enumerate(){if let ReplayOp::PortGeometryFeedback{action,teacher,..}=op{
                        let cursor=cursors[i].as_ref().unwrap();let (intent,drive)=if let Some(p)=cursor.predictions.get(action){(&p.motor_intent,&p.drive)}else{let(p,d)=cursor.port_motor.get(action).ok_or("actual port arena missing original action")?;(p,d)};
                        if let Some(p)=cursor.predictions.get(action){if let Some(z)=p.motor_signals.borrow().get(&drive.slots){out[j]=Some(z.shallow_clone());}else{jobs.entry(drive.slots).or_default().push((j,false,intent.shallow_clone(),drive.pair_offset));}}
                        else{jobs.entry(drive.slots).or_default().push((j,false,intent.shallow_clone(),drive.pair_offset));}
                        if !plans.is_some_and(|p|p[i].port_prefix.is_some()){if let Some(t)=teacher{let e=&t.binding;let n=e.input_angles.size()[0] as usize;let slots=((e.output_offset as usize%DEVICE_PAIRS+n+DEVICE_PAIRS-1)/DEVICE_PAIRS).max(drive.slots);if slots!=drive.slots||e.output_offset as usize!=drive.pair_offset{jobs.entry(slots).or_default().push((j,true,intent.shallow_clone(),e.output_offset as usize));}}}
                    }}
                    for (slots,group) in jobs{let hs=Tensor::cat(&group.iter().map(|(_,_,h,_)|h.shallow_clone()).collect::<Vec<_>>(),0);let offsets=group.iter().map(|(_,_,_,o)|*o).collect::<Vec<_>>();let signals=model.motor_signal_at_pairs_batch(&hs,slots,&offsets)?;
                        for (k,(j,prior,_,_)) in group.into_iter().enumerate(){if prior{priors[j]=Some(signals.narrow(0,k as i64,1));}else{out[j]=Some(signals.narrow(0,k as i64,1));}}
                    }
                    Ok(out.into_iter().zip(priors).map(|(s,p)|if let Some(s)=s{ReplayReady::PortSignals(s,p)}else{ReplayReady::None}).collect())
                },7=>{
                    let coords=Tensor::cat(&ops.iter().map(|o|if let ReplayOp::SensorCommand{coordinates}=o{coordinates.shallow_clone()}else{unreachable!()}).collect::<Vec<_>>(),0);
                    let next=model.sensor_command_batch(&states,&coords)?;
                    Ok((0..ids.len()).map(|j|ReplayReady::Command(next.narrow(0,j as i64,1))).collect())
                },8=>{
                    let mut jobs:BTreeMap<usize,Vec<(usize,Tensor,usize)>>=BTreeMap::new();
                    let mut out=(0..ids.len()).map(|_|ReplayReady::None).collect::<Vec<_>>();
                    for (j,(&i,op)) in ids.iter().zip(&ops).enumerate(){if let ReplayOp::ProposalCertificateFeedback{action,binding:e,subsets,boundaries,external_boundaries,direct,..}=op{
                        if plans.is_some_and(|p|p[i].port_prefix.is_some()){continue}
                        let cursor=cursors[i].as_ref().unwrap();let (intent,drive)=if let Some(p)=cursor.predictions.get(action){(&p.motor_intent,&p.drive)}else{let (s,d)=cursor.port_motor.get(action).ok_or("actual proposal certificate arena missing intent")?;(s,d)};
                        let edges=joint_verified_boundaries(boundaries,external_boundaries)?;let slots=joint_certificate_slots(model,e,subsets,edges,drive.slots)?.max(direct.as_ref().map_or(1,|d|d.slots));
                        if e.output_offset as usize==drive.pair_offset{if let Some(p)=cursor.predictions.get(action){if let Some(z)=p.motor_signals.borrow().get(&slots){out[j]=ReplayReady::ProposalCertificateSignal(z.shallow_clone());continue;}}}
                        jobs.entry(slots).or_default().push((j,intent.shallow_clone(),e.output_offset as usize));
                    }}
                    for (slots,group) in jobs{let hs=Tensor::cat(&group.iter().map(|(_,h,_)|h.shallow_clone()).collect::<Vec<_>>(),0);let offsets=group.iter().map(|(_,_,o)|*o).collect::<Vec<_>>();let signals=model.motor_signal_at_pairs_batch(&hs,slots,&offsets)?;
                        for (k,(j,_,_)) in group.into_iter().enumerate(){out[j]=ReplayReady::ProposalCertificateSignal(signals.narrow(0,k as i64,1));}
                    }Ok(out)
                },_=>unreachable!()
            }})();
            let results=match batch{Ok(v) if v.len()==ids.len()=>{if k<4{widths[k]=widths[k].max(ids.len());}v},_=>ids.iter().map(|_|ReplayReady::None).collect()};
            for ((&i,op),value) in ids.iter().zip(ops).zip(results){let c=cursors[i].take().unwrap();cursors[i]=Some(replay_step(model,c,op,represent,value,&mut cache,plans.map(|p|&p[i]),true,Some((&mut arena,i)))?);}
            check_graph_budget(device,budget)?;
            if k<4{let validity=Tensor::cat(&ids.iter().map(|&i|{let c=cursors[i].as_ref().unwrap();Tensor::cat(&[c.working.reshape([1,-1]),c.persistent.reshape([1,-1])],1)}).collect::<Vec<_>>(),0);
            if finite_rows(&validity)?.iter().any(|v|!*v){return Err("actual history replay left nonfinite native field in a ready row".into());}}
        }}
    }
    if let Some(motor)=motor{
        let optional=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||if crate::learn::CURRENT_V18_RISK_REVISION>=14{motor.observe_raw_nll(model,&arena.subsets,rows)}else{motor.observe(model,&arena.certificates,rows,row_base)}));
        match optional{Ok(Ok(()))=>{},other=>{let reason=match other{Ok(Err(e))=>e,Err(v)=>v.downcast_ref::<String>().cloned().or_else(||v.downcast_ref::<&str>().map(|x|x.to_string())).unwrap_or_else(||"optional motor moment tensor panic".into()),_=>unreachable!()};
            eprintln!("optional actual motor curvature unavailable: {reason}");*motor=MotorMomentCollector{unavailable:true,..MotorMomentCollector::default()};
            if device.is_cuda()&&reason.to_ascii_lowercase().contains("memory"){let _=crate::device::cuda_allocator_memory(device,2);}
        }}
    }
    arena.settle(model,&mut cursors)?;settle_replay_pair_scores(&mut cursors,256)?;check_graph_budget(device,budget)?;
    Ok((cursors.into_iter().map(|c|c.unwrap().finish()).collect(),widths))
}
/// Strict conservative lower bound for the same fixed support tiled candidate.
fn candidate_partial_lower_bound(plan:&JointEvidencePlan,den:&BTreeMap<String,f64>,mass:&SignedMass,tiles:&[Vec<PooledLossGroup>],rows:usize)->R<Option<f64>>{
    let signed=|n:&str|matches!(n,"actual_information_credit"|"actual_observation_expression_credit"|"actual_observation_acquisition_credit"|"actual_observation_service_credit"|"actual_task_credit");
    let nonneg=|n:&str|matches!(n,"actual_prior_measurement"|"actual_condition_measurement"|"actual_future_physical_feedback"|"actual_world_prediction"|"actual_action_risk"|"actual_demonstrated_physical_drive"|"actual_acquired_teacher_physical_drive"|"actual_verified_complete_expression"|"actual_certified_physical_likelihood"|"actual_preproposal_certified_intent_mass"|"actual_sampled_port_distance"|"actual_certified_sampled_target_disc"|"actual_signed_wire_correction"|"actual_relative_expression"|"actual_port_preserve_legal"|"actual_port_preserve_boundary"|"actual_terminal_paired_preference"|"actual_demonstrated_boundary"|"actual_acquired_teacher_boundary");
    let e=(rows as f64+8.)*f32::EPSILON as f64;if e>=0.01{return Ok(None)}let gamma=e/(1.-e);
    let mut lower=0.;let mut abs=0.;for (n,&w) in &plan.weights{if w==0.{continue}let Some(&d)=den.get(n)else{return Ok(None)};if d<=0.||!d.is_finite()||w<0.{return Ok(None)}
        let v=if signed(n){let Some((m,md))=mass.get(n)else{return Ok(None)};if *md!=d{return Ok(None)};-2.*m.iter().sum::<f64>()*(1.+gamma)*w/d}
        else if nonneg(n){if n=="actual_relative_expression"{0.}else{let mut sum=0.;for tile in tiles{for g in tile.iter().filter(|g|g.name==*n){let x=scalar(&g.numerator.reshape([]))?;if !x.is_finite()||x<0.{return Ok(None)}sum+=x;}}sum*(1.-gamma)*w/d}}else{return Ok(None)};
        lower+=v;abs+=v.abs();
    }let bound=lower-(1.+abs)*gamma;if bound.is_finite(){Ok(Some(bound))}else{Ok(None)}
}
fn actual_port_prefix_totals(rows:&[&Session],model:&Model)->R<(f64,f64)>{
    let plans=rows.iter().map(|r|ReplayPlan::port_prefix(r)).collect::<Vec<_>>();
    let (replayed,_)=replay_batch_planned(model,rows,true,Some(&plans))?;
    let mut numerator=0.;let mut denominator=0.;
    for (row,rep) in rows.iter().zip(&replayed){for p in rep.port_geometry.iter().filter(|p|p.epoch==row.epoch&&p.legal_count>0.){numerator+=scalar(&p.lost_legal.reshape([]))?;denominator+=p.legal_count;}}
    Ok((numerator,denominator))
}
fn actual_port_prefix_value(rows:&[&Session],model:&Model)->R<Option<f64>>{
    let (n,d)=actual_port_prefix_totals(rows,model)?;Ok((d>0.).then(||n/d))
}
fn actual_port_prefix_tiled_value(rows:&[&Session],model:&Model,tile:usize)->R<Option<f64>>{
    let mut n=0.;let mut d=0.;
    for part in rows.chunks(tile){let device=model.parameters.values().next().ok_or("candidate model missing parameters")?.device();let own=if part.first().is_some_and(|r|r.working.device()!=device){Session::materialize_actual_replay_tile(part,device)?}else{Vec::new()};let refs=if own.is_empty(){part.to_vec()}else{own.iter().collect::<Vec<_>>()};let (a,b)=actual_port_prefix_totals(&refs,model)?;n+=a;d+=b;}
    Ok((d>0.).then(||n/d))
}
fn leave_context_baselines(means:&[Option<f64>])->Vec<Option<(f64,usize)>>{
    // Exact mathematical leave-one-row-out sum, with prefix/suffix so even
    // floating point accumulation never includes the current row.
    let n=means.len();let mut suffix=vec![(0f64,0usize);n+1];
    for i in (0..n).rev(){let (s,c)=suffix[i+1];suffix[i]=if let Some(v)=means[i]{(s+v,c+1)}else{(s,c)};}
    let(mut prefix,mut count)=(0f64,0usize);let mut out=Vec::with_capacity(n);
    for i in 0..n{let (s,c)=suffix[i+1];let others=count+c;out.push((others>0).then(||( (prefix+s)/others as f64,others)));if let Some(v)=means[i]{prefix+=v;count+=1;}}
    out
}
fn category_context_baselines(means:&[[Option<f64>;2]])->Vec<[Option<(f64,usize)>;2]>{
    let exact=leave_context_baselines(&means.iter().map(|v|v[0]).collect::<Vec<_>>());
    let graded=leave_context_baselines(&means.iter().map(|v|v[1]).collect::<Vec<_>>());
    exact.into_iter().zip(graded).map(|(a,b)|[a,b]).collect()
}
#[test]
fn physical_policy_baseline_never_borrows_exact_category(){
    let v=category_context_baselines(&[[Some(1.),Some(0.25)],[Some(0.),None],[None,Some(0.75)]]);
    assert_eq!(v,vec![[Some((0.,1)),Some((0.75,1))],[Some((1.,1)),Some((0.5,2))],[Some((0.5,2)),Some((0.25,1))]]);
}
struct MotorPathReference{mean_ref:Tensor,choice_ref:Tensor}
struct MotorScoreReference{path:Vec<MotorPathReference>,mean_ref:Tensor,boundary_ref:Tensor,conditional_ref:Tensor,raw_fact:Tensor,mean_fact:Tensor,scale_fact:Tensor,intent_audit:Option<Tensor>,fixed_intervention_ref:Option<Tensor>,cv_logit_ref:Rc<std::cell::RefCell<Option<Tensor>>>}
impl MotorScoreReference{
    fn from_score(s:&MotorReplayScore)->Self{Self{path:s.path.iter().map(|p|MotorPathReference{mean_ref:p.mean.detach().copy(),choice_ref:p.choice.detach().copy()}).collect(),mean_ref:s.mean.detach().copy(),boundary_ref:s.boundary.detach().copy(),conditional_ref:s.conditional.detach().copy(),raw_fact:s.raw_fact.detach().copy(),mean_fact:s.mean_fact.detach().copy(),scale_fact:s.scale_fact.detach().copy(),intent_audit:s.intent_audit.as_ref().map(Tensor::shallow_clone),fixed_intervention_ref:s.cv.as_ref().map(|c|c.current_logit.detach().copy()),cv_logit_ref:Rc::new(std::cell::RefCell::new(None))}}
    fn local_chart(&self,s:&MotorReplayScore)->Self{Self{path:s.path.iter().map(|p|MotorPathReference{mean_ref:p.mean.detach().copy(),choice_ref:p.choice.detach().copy()}).collect(),mean_ref:s.mean.detach().copy(),boundary_ref:self.boundary_ref.shallow_clone(),conditional_ref:self.conditional_ref.shallow_clone(),raw_fact:self.raw_fact.shallow_clone(),mean_fact:self.mean_fact.shallow_clone(),scale_fact:self.scale_fact.shallow_clone(),intent_audit:self.intent_audit.as_ref().map(Tensor::shallow_clone),fixed_intervention_ref:s.cv.as_ref().map(|c|c.current_logit.detach().copy()),cv_logit_ref:Rc::new(std::cell::RefCell::new(None))}}
}
fn listener_anchor_diagnostic(replay:&FixedReplay)->Option<Tensor>{
    if replay.listener_wire.is_empty(){return None}
    let errors=Tensor::cat(&replay.listener_wire.iter().map(|w|(&w.wave.detach().to_kind(Kind::Double)-w.actual.to_kind(Kind::Double)).reshape([-1])).collect::<Vec<_>>(),0);
    let r2=Tensor::stack(&replay.listener_wire.iter().map(|w|w.residual.square().sum(Kind::Double)).collect::<Vec<_>>(),0).sum(Kind::Double);
    Some(Tensor::stack(&[errors.abs().max(),errors.square().sum(Kind::Double),r2,Tensor::from(errors.numel() as f64).to_device(errors.device())],0))
}
fn report_listener_anchors(stats:&[Tensor])->R<()>{
    if stats.is_empty(){return Ok(())}let t=Tensor::stack(stats,0);let values=Tensor::stack(&[t.select(1,0).max(),t.select(1,1).sum(Kind::Double),t.select(1,2).sum(Kind::Double),t.select(1,3).sum(Kind::Double)],0).to_device(Device::Cpu);
    let v=Vec::<f64>::try_from(values).map_err(|e|e.to_string())?;
    if v.iter().any(|x|!x.is_finite())||v[3]<=0.{return Err("invalid frozen actual listener anchor reconstruction".into())}
    println!("actual listener wire frozen anchor: contexts={}, physical_scalar_support={}, max_reconstruction_error={:.9e}, rms_reconstruction_error={:.9e}, actual_residual_square_sum={:.12e}",stats.len(),v[3],v[0],(v[1]/v[3]).sqrt(),v[2]);
    Ok(())
}
struct ScoreReference{listener:BTreeMap<ListenerWireKey,Tensor>,full:BTreeMap<Id,Tensor>,geometry:BTreeMap<Id,Tensor>,motor:BTreeMap<Id,MotorScoreReference>,cv:BTreeMap<Id,MotorCvCoefficients>}
impl ScoreReference{
    fn from_replay(replay:&FixedReplay)->Self{Self{listener:replay.listener_wire.iter().map(|w|(w.key,w.wave.detach().to_kind(Kind::Double))).collect(),full:replay.credits.iter().map(|(&id,p)|(id,p.detach().to_kind(Kind::Double))).collect(),geometry:replay.geometry_credits.iter().map(|(&id,p)|(id,p.detach().to_kind(Kind::Double))).collect(),motor:replay.motor_scores.iter().map(|(&id,m)|(id,MotorScoreReference::from_score(m))).collect(),cv:BTreeMap::new()}}
    // A different fixed-parent forward topology (gradient tiles or the
    // independent serial oracle) may differ in roundoff. Use its frozen
    // numerical mean only as delta origin; actual raw/mean/scale facts and
    // the original discrete density reference never change. Candidate
    // passes MUST use the original production reference, not this chart.
    fn local_motor_chart(&self,replay:&FixedReplay)->R<Self>{
        if self.motor.len()!=replay.motor_scores.len(){return Err("same frozen actual motor score support changed".into())}
        let motor=replay.motor_scores.iter().map(|(&id,s)|self.motor.get(&id).ok_or("missing same factual motor reference".to_string()).map(|m|(id,m.local_chart(s)))).collect::<R<BTreeMap<_,_>>>()?;
        if self.listener.len()!=replay.listener_wire.len()||replay.listener_wire.iter().any(|w|!self.listener.contains_key(&w.key)){return Err("same frozen actual listener support changed".into())}
        Ok(Self{listener:replay.listener_wire.iter().map(|w|(w.key,w.wave.detach().to_kind(Kind::Double))).collect(),full:self.full.iter().map(|(&id,v)|(id,v.shallow_clone())).collect(),geometry:self.geometry.iter().map(|(&id,v)|(id,v.shallow_clone())).collect(),motor,cv:self.cv.clone()})
    }
    // Symmetric bounded density contrast, with unit derivative at the frozen density.
    fn contrast(&self,id:Id,lp:&Tensor,geometry:bool)->R<Tensor>{let r=if geometry{&self.geometry}else{&self.full};let p0=r.get(&id).ok_or("missing frozen actual score density")?;Ok(((lp.to_kind(Kind::Double)-p0.to_kind(Kind::Double))*0.5).tanh()*2.)}
}
#[test]
fn frozen_actual_score_contrast_is_centered_bounded_and_tangent()->R<()>{
    let p0=Tensor::from(-7.25f64);let lp=p0.copy().set_requires_grad(true);
    let reference=ScoreReference{listener:BTreeMap::new(),full:BTreeMap::from([(1,p0.detach())]),geometry:BTreeMap::new(),motor:BTreeMap::new(),cv:BTreeMap::new()};
    let f=reference.contrast(1,&lp,false)?;assert_eq!(f.double_value(&[]),0.);
    let grad=Tensor::f_run_backward(&[&f],&[&lp],false,false).map_err(|e|e.to_string())?;
    assert_eq!(grad[0].double_value(&[]),1.);
    for q in [-1e9,1e9]{let v=reference.contrast(1,&Tensor::from(q),false)?.double_value(&[]);assert!(v.is_finite()&&v.abs()<=2.);assert_eq!(v,q.signum()*2.);}
    assert!(reference.contrast(2,&lp,false).is_err());
    Ok(())
}
// Flatten actual signed scalar receipts before executing the finite contrast.
// Task denominators count real independent trials, not the decisions in them.
struct MotorCvPair{b:MotorCvCoefficients,boundary:Tensor,boundary_ref:Tensor,before:Tensor,intent:Tensor,natural_view:Tensor,natural_risk_logit:Tensor,drive:CvDriveExtent,elapsed:f64,intervenes:bool,factual_logit:Tensor,fixed_logit:Tensor,fixed_logit_ref:Tensor,cv_logit_ref:Rc<std::cell::RefCell<Option<Tensor>>>}
struct MotorPathPair{mean:Tensor,mean_ref:Tensor,scale:Tensor,raw_fact:Tensor,mean_fact:Tensor,scale_fact:Tensor,choice:Tensor,choice_ref:Tensor,choice_fact:Tensor}
struct MotorScorePair{path:Vec<MotorPathPair>,mean:Tensor,mean_ref:Tensor,scale:Tensor,conditional:Tensor,conditional_ref:Tensor,raw_fact:Tensor,mean_fact:Tensor,scale_fact:Tensor,cv:Option<MotorCvPair>}
impl MotorScorePair{
    fn new(m:&MotorReplayScore,r:&MotorScoreReference,b:Option<MotorCvCoefficients>)->R<Self>{
        let cv=if let Some(b)=b{let c=m.cv.as_ref().ok_or("registered factual motor CV missing actual prediction graph")?;Some(MotorCvPair{b,boundary:m.boundary.shallow_clone(),boundary_ref:r.boundary_ref.shallow_clone(),before:c.before.shallow_clone(),intent:c.intent.shallow_clone(),natural_view:c.natural_view.shallow_clone(),natural_risk_logit:c.natural_risk_logit.shallow_clone(),drive:c.drive,elapsed:c.elapsed,intervenes:c.intervenes,factual_logit:c.factual_logit.shallow_clone(),fixed_logit:c.current_logit.shallow_clone(),fixed_logit_ref:r.fixed_intervention_ref.as_ref().ok_or("missing factual frozen intervention reference")?.shallow_clone(),cv_logit_ref:r.cv_logit_ref.clone()})}else{None};
        if m.path.len()!=r.path.len(){return Err("actual refinement path support changed".into())}let path=m.path.iter().zip(&r.path).map(|(p,q)|MotorPathPair{mean:p.mean.shallow_clone(),mean_ref:q.mean_ref.shallow_clone(),scale:p.scale.shallow_clone(),raw_fact:p.raw_fact.shallow_clone(),mean_fact:p.mean_fact.shallow_clone(),scale_fact:p.scale_fact.shallow_clone(),choice:p.choice.shallow_clone(),choice_ref:q.choice_ref.shallow_clone(),choice_fact:p.choice_fact.shallow_clone()}).collect();Ok(Self{path,mean:m.mean.shallow_clone(),mean_ref:r.mean_ref.shallow_clone(),scale:m.scale.shallow_clone(),conditional:m.conditional.shallow_clone(),conditional_ref:r.conditional_ref.shallow_clone(),raw_fact:r.raw_fact.shallow_clone(),mean_fact:r.mean_fact.shallow_clone(),scale_fact:r.scale_fact.shallow_clone(),cv})
    }
}
struct CvMetricTerm{phi:Tensor,c:f64,b:f64}
struct AnchoredMotorTerms{full:Tensor,raw:Tensor}
/// Batched factual physical continuous-law log ratio. The actual rounded
/// sample z, actual sampled mu0 and scale0 are immutable. Only replay mean
/// change relative to the frozen numerical chart enters the ratio. No exact
/// equality of distinct f32 execution graphs or rounding-bin probability is
/// claimed. This is the original continuous score family in stable coordinates.
fn anchored_motor_deltas(motor:&[Option<MotorScorePair>],base:&Tensor)->R<AnchoredMotorTerms>{
    let mut indices=Vec::new();let mut owners=Vec::new();let mut raw=Vec::new();let mut fact=Vec::new();let mut current=Vec::new();let mut frozen=Vec::new();let mut scale=Vec::new();let mut scale0=Vec::new();let mut discrete=Vec::new();let mut discrete0=Vec::new();
    for (i,m) in motor.iter().enumerate(){if let Some(m)=m{
        let n=m.raw_fact.numel();if n==0||m.mean.numel()!=n||m.mean_ref.numel()!=n||m.mean_fact.numel()!=n{return Err("invalid factual raw density extent".into())}
        let j=indices.len() as i64;indices.push(i as i64);owners.extend(std::iter::repeat_n(j,n));raw.push(m.raw_fact.reshape([-1]));fact.push(m.mean_fact.reshape([-1]));current.push(m.mean.reshape([-1]));frozen.push(m.mean_ref.reshape([-1]));scale.push(m.scale.reshape([]));scale0.push(m.scale_fact.reshape([]));discrete.push(m.conditional.reshape([]));discrete0.push(m.conditional_ref.reshape([]));
    }}
    if indices.is_empty(){return Ok(AnchoredMotorTerms{full:base.shallow_clone(),raw:Tensor::zeros_like(base)})}
    let dev=base.device();let owner=Tensor::from_slice(&owners).to_device(dev);
    let s=Tensor::stack(&scale,0).to_kind(Kind::Double);let s0=Tensor::stack(&scale0,0).to_kind(Kind::Double);
    let t=s.log()-s0.log();let t_coord=t.index_select(0,&owner);let s0coord=s0.index_select(0,&owner);
    let u=(Tensor::cat(&raw,0).to_kind(Kind::Double)-Tensor::cat(&fact,0).to_kind(Kind::Double))/&s0coord;
    let d=(Tensor::cat(&current,0).to_kind(Kind::Double)-Tensor::cat(&frozen,0).to_kind(Kind::Double))/s0coord;
    // -1/2[(u-d)^2 exp(-2t)-u^2]-t, using expm1 to avoid subtraction of near-equal squares.
    let q=&t_coord*(-2.);let element=-0.5*(u.square()*q.expm1()+q.exp()*(d.square()-2.*&u*&d))-&t_coord;
    let raw_delta=Tensor::zeros([indices.len() as i64],(Kind::Double,dev)).index_add(0,&owner,&element);
    let mut pi=Vec::new();let mut pr=Vec::new();let mut pf=Vec::new();let mut pm=Vec::new();let mut pm0=Vec::new();let mut ps=Vec::new();let mut ps0=Vec::new();let mut pc=Vec::new();let mut pc0=Vec::new();let mut pcf=Vec::new();let mut po=Vec::new();
    for (j,&i) in indices.iter().enumerate(){let m=motor[i as usize].as_ref().unwrap();for p in &m.path{let n=p.raw_fact.numel();if n==0||p.mean.numel()!=n||p.mean_ref.numel()!=n||p.mean_fact.numel()!=n{return Err("invalid refinement Gaussian extent".into())}let k=pi.len() as i64;pi.push(j as i64);po.extend(std::iter::repeat_n(k,n));pr.push(p.raw_fact.reshape([-1]));pf.push(p.mean_fact.reshape([-1]));pm.push(p.mean.reshape([-1]));pm0.push(p.mean_ref.reshape([-1]));ps.push(p.scale.reshape([]));ps0.push(p.scale_fact.reshape([]));pc.push(p.choice.reshape([]));pc0.push(p.choice_ref.reshape([]));pcf.push(p.choice_fact.reshape([]));}}
    let (raw_delta,choice_delta)=if pi.is_empty(){let z=Tensor::zeros_like(&raw_delta);(raw_delta,z)}else{
        let po=Tensor::from_slice(&po).to_device(dev);let pi=Tensor::from_slice(&pi).to_device(dev);
        let s=Tensor::stack(&ps,0).to_kind(Kind::Double);let sf=Tensor::stack(&ps0,0).to_kind(Kind::Double);let t=(s.log()-sf.log()).index_select(0,&po);let sf=sf.index_select(0,&po);
        let u=(Tensor::cat(&pr,0).to_kind(Kind::Double)-Tensor::cat(&pf,0).to_kind(Kind::Double))/&sf;let d=(Tensor::cat(&pm,0).to_kind(Kind::Double)-Tensor::cat(&pm0,0).to_kind(Kind::Double))/sf;
        let q=&t*(-2.);let v=-0.5*(u.square()*q.expm1()+q.exp()*(d.square()-2.*&u*&d))-&t;
        let path=Tensor::zeros([pi.numel() as i64],(Kind::Double,dev)).index_add(0,&po,&v);let path=Tensor::zeros_like(&raw_delta).index_add(0,&pi,&path);
        let current=Tensor::stack(&pc,0).to_kind(Kind::Double);let reference=Tensor::stack(&pc0,0).to_kind(Kind::Double);let actual=Tensor::stack(&pcf,0).to_kind(Kind::Double);
        if actual.gt(0.).all().int64_value(&[])==0||reference.ge(0.).all().int64_value(&[])==0{return Err("invalid factual refinement choice support".into())}
        // Same-topology frozen probability chart. Zero candidate support gives -infinity, hence bounded contrast -2, not a fabricated epsilon.
        let choice=(&actual+&current-&reference).clamp(0.,1.).log()-actual.log();let choice=Tensor::zeros_like(&raw_delta).index_add(0,&pi,&choice);(raw_delta+path,choice)
    };
    let delta=&raw_delta+choice_delta+Tensor::stack(&discrete,0).to_kind(Kind::Double)-Tensor::stack(&discrete0,0).to_kind(Kind::Double);
    if delta.isnan().any().int64_value(&[])!=0||delta.eq(f64::INFINITY).any().int64_value(&[])!=0{return Err("invalid factual anchored motor score ratio".into())}
    let ix=Tensor::from_slice(&indices).to_device(dev);Ok(AnchoredMotorTerms{full:base.index_copy(0,&ix,&delta),raw:Tensor::zeros_like(base).index_copy(0,&ix,&raw_delta)})
}
struct CvBatchTerms{indices:Vec<usize>,length_phi:Tensor,za_phi:Tensor,compensator:Tensor,b:Vec<f64>}
fn registered_motor_cv_terms(model:&Model,motor:&[Option<MotorScorePair>],raw_delta:&Tensor,capture:bool)->R<Option<CvBatchTerms>>{
    let mut ids=Vec::new();let mut before=Vec::new();let mut intents=Vec::new();let mut nv=Vec::new();let mut nr=Vec::new();let mut extents=Vec::new();let mut elapsed=Vec::new();let mut owners=Vec::new();let mut raws=Vec::new();let mut means=Vec::new();let mut refs_mu=Vec::new();let mut facts=Vec::new();let mut scales=Vec::new();let mut facts_scale=Vec::new();let mut b=Vec::new();let mut db=Vec::new();let mut fact_logits=Vec::new();let mut fixed_logits=Vec::new();let mut fixed_refs=Vec::new();let mut length=Vec::new();let mut length0=Vec::new();let mut chosen=Vec::new();
    for (i,m) in motor.iter().enumerate(){if let Some(m)=m{if let Some(c)=m.cv.as_ref(){
        ids.push(i);before.push(c.before.shallow_clone());intents.push(c.intent.shallow_clone());nv.push(c.natural_view.shallow_clone());nr.push(c.natural_risk_logit.shallow_clone());elapsed.push(c.elapsed);
        b.push(if c.intervenes{c.b.b1}else{c.b.b0});db.push(c.b.b1-c.b.b0);chosen.push(if c.intervenes{1i64}else{0i64});
        fact_logits.push(c.factual_logit.reshape([]));fixed_logits.push(c.fixed_logit.reshape([]));fixed_refs.push(c.fixed_logit_ref.reshape([]));length.push(c.boundary.reshape([]));length0.push(c.boundary_ref.reshape([]));
        // Actual rounded physical raw and actual sample parameters are fixed.
        // Same-chart changes only; do not draw another waveform. Gradients
        // go through both candidate mean and scale, and the real forecast.
        let extent=c.drive;if extent.length!=m.raw_fact.numel(){return Err("CV factual raw extent changed".into())}
        owners.extend(std::iter::repeat_n((ids.len()-1) as i64,extent.length));extents.push(extent);
        raws.push(m.raw_fact.reshape([-1]));means.push(m.mean.reshape([-1]));refs_mu.push(m.mean_ref.reshape([-1]));facts.push(m.mean_fact.reshape([-1]));scales.push(m.scale.reshape([]));facts_scale.push(m.scale_fact.reshape([]));
    }}}
    if ids.is_empty(){return Ok(None)}
    let dev=raw_delta.device();let ix=Tensor::from_slice(&ids.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(dev);
    let owner=Tensor::from_slice(&owners).to_device(dev);let sf=Tensor::stack(&facts_scale,0).to_kind(Kind::Double).index_select(0,&owner);let sc=Tensor::stack(&scales,0).to_kind(Kind::Double).index_select(0,&owner);
    let raw=Tensor::cat(&raws,0).to_kind(Kind::Double);let u=(&raw-Tensor::cat(&facts,0).to_kind(Kind::Double))/&sf;
    let z=(&raw+(Tensor::cat(&means,0).to_kind(Kind::Double)-Tensor::cat(&refs_mu,0).to_kind(Kind::Double))+(sc-sf)*u).to_kind(raws[0].kind()).tanh();
    let zero=Tensor::zeros([],(z.kind(),dev));let mut at=0i64;let mut drives=Vec::with_capacity(extents.len());for old in extents{drives.push(Drive{wave:z.narrow(0,at,old.length as i64),length:old.length,ended:old.ended,nbits:old.nbits,logp:zero.shallow_clone(),pair_offset:old.pair_offset,raw:None,noise:None,slots:old.slots,behavior_mean:None,behavior_scale:None,behavior_discrete:None,refinement:Vec::new()});at+=old.length as i64;}
    let l_fact=Tensor::stack(&fact_logits,0).to_kind(Kind::Double);
    let l_fixed=&l_fact+(Tensor::stack(&fixed_logits,0).to_kind(Kind::Double)-Tensor::stack(&fixed_refs,0).to_kind(Kind::Double));
    let sign=Tensor::from_slice(&chosen).to_device(dev).to_kind(Kind::Double)*2.-1.;
    let intervention=(&l_fixed*&sign).log_sigmoid()-(&l_fact*&sign).log_sigmoid();
    let za=raw_delta.index_select(0,&ix)+intervention;let za_phi=(&za*0.5).tanh()*2.;
    let ld=Tensor::stack(&length,0).to_kind(Kind::Double)-Tensor::stack(&length0,0).to_kind(Kind::Double);let length_phi=(&ld*0.5).tanh()*2.;
    let mut logits=Vec::new();
    // Same real forecast operator, only acted branch for the control
    // variate. Bound temporary graph width; actual trajectories remain fixed.
    let width=std::env::var("UNDEFINED_REPLAY_TILE").ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(256).clamp(1,1024);
    for start in (0..ids.len()).step_by(width){let end=(start+width).min(ids.len());let refs=drives[start..end].iter().collect::<Vec<_>>();
        logits.push(model.control_variate_intervention_logits(&Tensor::cat(&before[start..end],0),&Tensor::cat(&intents[start..end],0),&Tensor::cat(&nv[start..end],0),&Tensor::cat(&nr[start..end],0),&refs,&elapsed[start..end])?);}
    let logit=Tensor::cat(&logits,0).reshape([-1]).to_kind(Kind::Double);let mut frozen=Vec::new();
    for (j,&i) in ids.iter().enumerate(){let r=&motor[i].as_ref().unwrap().cv.as_ref().unwrap().cv_logit_ref;let mut slot=r.borrow_mut();if capture{if slot.is_some(){return Err("frozen CV logit was recentered".into())}*slot=Some(logit.get(j as i64).detach());}frozen.push(slot.as_ref().ok_or("candidate CV missing frozen graph reference")?.shallow_clone());}
    let effective=&l_fact+(&logit-Tensor::stack(&frozen,0));
    let compensation=(effective.sigmoid()-l_fact.sigmoid())*Tensor::from_slice(&db).to_device(dev);
    if compensation.isfinite().all().int64_value(&[])==0{return Err("nonfinite factual motor CV compensation".into())}
    Ok(Some(CvBatchTerms{indices:ids,length_phi,za_phi,compensator:compensation,b}))
}
#[derive(Default)]
struct SignedScoreBucket{lp:Vec<Tensor>,p0:Vec<Tensor>,motor:Vec<Option<MotorScorePair>>,coeff:Vec<f64>,part:Vec<usize>,count:f64,zero:Option<Tensor>}
#[derive(Default)]
struct SignedScoreArena{buckets:BTreeMap<&'static str,SignedScoreBucket>}
impl SignedScoreArena{
    fn add(&mut self,name:&'static str,reference:&ScoreReference,id:Id,lp:&Tensor,geometry:bool,coeff:f64,count:f64)->R<()>{self.add_part(name,reference,id,lp,geometry,coeff,count,2)}
    fn add_part(&mut self,name:&'static str,reference:&ScoreReference,id:Id,lp:&Tensor,geometry:bool,coeff:f64,count:f64,part:usize)->R<()>{
        if part>=3{return Err("invalid actual signed partition".into())}
        let p0=(if geometry{&reference.geometry}else{&reference.full}).get(&id).ok_or("missing frozen actual score density")?;
        if lp.numel()!=1||p0.numel()!=1||!coeff.is_finite(){return Err("invalid actual score density shape or coefficient".into())}
        let b=self.buckets.entry(name).or_default();
        b.lp.push(if coeff==0.{lp.detach().reshape([]).to_kind(Kind::Double)}else{lp.reshape([]).to_kind(Kind::Double)});b.p0.push(p0.reshape([]).to_kind(Kind::Double));b.motor.push(None);b.coeff.push(coeff);b.part.push(part);b.count+=count;Ok(())
    }
    fn add_motor_part(&mut self,name:&'static str,reference:&ScoreReference,id:Id,lp:&Tensor,coeff:f64,part:usize,m:Option<&MotorReplayScore>)->R<()>{
        self.add_part(name,reference,id,lp,false,coeff,0.,part)?;
        if let Some(m)=m{let cv=reference.cv.get(&id).copied();if coeff!=0.||cv.is_some(){let r=reference.motor.get(&id).ok_or("missing actual frozen factual physical motor reference")?;*self.buckets.get_mut(name).unwrap().motor.last_mut().unwrap()=Some(MotorScorePair::new(m,r,cv)?);}}
        Ok(())
    }
    fn zero(&mut self,name:&'static str,actual:&Tensor,count:f64){let b=self.buckets.entry(name).or_default();if b.zero.is_none(){b.zero=Some(actual.detach());}b.count+=count;}
    fn count(&mut self,name:&'static str,count:f64){self.buckets.entry(name).or_default().count+=count;}
    fn finish(self)->R<Vec<PooledLossGroup>>{self.finish_with_mass().map(|(g,_,_)|g)}
    fn finish_with_mass(self)->R<(Vec<PooledLossGroup>,SignedMass,Vec<(usize,PooledLossGroup)>)>{self.finish_with_cv(None,false,false,0.,true).map(|(g,m,p,_)|(g,m,p))}
    fn finish_with_cv(self,model:Option<&Model>,capture:bool,cv_active:bool,cv_den:f64,probe_parts:bool)->R<(Vec<PooledLossGroup>,SignedMass,Vec<(usize,PooledLossGroup)>,Vec<CvMetricTerm>)>{
        let mut groups=Vec::new();let mut mass=BTreeMap::new();let mut parts=Vec::new();let mut cv_metric=Vec::new();let mut cv_numerators=Vec::new();
        for (name,b) in self.buckets{
            let has_cv=b.motor.iter().any(|m|m.as_ref().is_some_and(|m|m.cv.is_some()));
            if b.count==0.&&!has_cv{continue}
            let mut m=[0.;3];let mut part_values:[Vec<Tensor>;3]=[vec![],vec![],vec![]];
            let numerator=if b.lp.is_empty(){let z=b.zero.ok_or("missing actual zero score evidence")?;Tensor::zeros([], (Kind::Double,z.device()))}
            else{
                let lp=Tensor::stack(&b.lp,0);let p0=Tensor::stack(&b.p0,0);let motor=anchored_motor_deltas(&b.motor,&(&lp-&p0))?;
                let contrast=(&motor.full*0.5).tanh()*2.;if contrast.isfinite().all().int64_value(&[])==0{return Err("invalid actual decision density".into())}
                let coef=Tensor::from_slice(&b.coeff).to_device(lp.device());let mut weighted=contrast*coef;let mut is_cv=vec![false;b.coeff.len()];
                if has_cv{
                    let cv=registered_motor_cv_terms(model.ok_or("actual registered CV requires its owning native model")?,&b.motor,&motor.raw,capture)?.ok_or("actual registered CV vanished")?;
                    let ix=Tensor::from_slice(&cv.indices.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(lp.device());let c=Tensor::from_slice(&cv.indices.iter().map(|&i|b.coeff[i]).collect::<Vec<_>>()).to_device(lp.device());let ba=Tensor::from_slice(&cv.b).to_device(lp.device());
                    weighted=weighted.index_copy(0,&ix,&((&cv.length_phi+&cv.za_phi)*&c));
                    // Pure computational correction with the SAME phi, but
                    // fixed predeclared K. This is not an extra true target.
                    cv_numerators.push((-&cv.za_phi*ba+cv.compensator).sum(Kind::Double));
                    let mut length_mass=0.;for (j,&i) in cv.indices.iter().enumerate(){is_cv[i]=true;if probe_parts{length_mass+=b.coeff[i].abs();cv_metric.push(CvMetricTerm{phi:cv.za_phi.get(j as i64),c:b.coeff[i],b:cv.b[j]});}}
                    if length_mass>0.{m[2]+=length_mass;part_values[2].push((&cv.length_phi*&c).sum(Kind::Double));}
                }
                // Non-CV score terms unchanged. For CV, length shares the
                // dense other policy partition; raw +/- is combined later
                // with the fixed-weight normalized correction.
                for p in 0..3{let ix=b.part.iter().zip(&b.coeff).enumerate().filter_map(|(i,(&j,&c))|(j==p&&c!=0.&&!is_cv[i]).then_some(i as i64)).collect::<Vec<_>>();
                    if !ix.is_empty(){m[p]+=ix.iter().map(|&i|b.coeff[i as usize].abs()).sum::<f64>();if probe_parts{part_values[p].push(weighted.index_select(0,&Tensor::from_slice(&ix).to_device(lp.device())).sum(Kind::Double));}}}
                weighted.sum(Kind::Double)
            };
            for p in 0..3{if !part_values[p].is_empty(){parts.push((p,PooledLossGroup{name:name.into(),numerator:Tensor::stack(&part_values[p],0).sum(Kind::Double),denominator:b.count}));}}
            mass.insert(name.to_owned(),(m,b.count));groups.push(PooledLossGroup{name:name.into(),numerator,denominator:b.count});
        }
        if cv_active{
            let device=model.ok_or("CV fixed normalization requires its actual model")?.parameters.values().next().ok_or("missing native parameters")?.device();
            let numerator=if cv_numerators.is_empty(){Tensor::zeros([], (Kind::Double,device))}else{Tensor::stack(&cv_numerators,0).sum(Kind::Double)};
            groups.push(PooledLossGroup{name:"actual_task_credit_cv".into(),numerator,denominator:cv_den});
        }
        Ok((groups,mass,parts,cv_metric))
    }
}
type SignedMass=BTreeMap<String,([f64;3],f64)>;
fn add_signed_mass(total:&mut SignedMass,tile:SignedMass){
    for (name,(a,d)) in tile{let v=total.entry(name).or_insert(([0.;3],0.));for p in 0..3{v.0[p]+=a[p];}v.1+=d;}
}
fn weighted_signed_mass(plan:&JointEvidencePlan,mass:&SignedMass)->R<[f64;3]>{
    let mut w=[0.;3];for (name,&(a,d)) in mass{if !d.is_finite()||d<=0.{return Err("invalid actual signed coefficient mass".into())}let c=plan.weights.get(name).ok_or("actual signed mass missing joint weight")?;for p in 0..3{if !a[p].is_finite()||a[p]<0.{return Err("invalid partition coefficient mass".into())}w[p]+=c*a[p]/d;}}if w.iter().any(|x|!x.is_finite()||*x<0.){return Err("invalid weighted signed mass".into())}Ok(w)
}
fn signed_part_scores(plan:&JointEvidencePlan,terms:Vec<(usize,PooledLossGroup)>,mass:&SignedMass)->R<Vec<(usize,Tensor)>>{
    let mut parts:[Vec<Tensor>;3]=[Vec::new(),Vec::new(),Vec::new()];
    for (p,g) in terms{let &(_,d)=mass.get(&g.name).ok_or("actual signed partition missing global denominator")?;let w=plan.weights.get(&g.name).ok_or("actual signed partition missing joint weight")?;if d<=0.{return Err("invalid actual signed partition denominator".into())}if *w!=0.{parts[p].push(g.numerator*(*w/d));}}
    Ok(parts.into_iter().enumerate().filter_map(|(p,v)|if v.is_empty(){None}else{Some((p,Tensor::stack(&v,0).sum(Kind::Double)))}).collect())
}
fn signed_oracle_errors(a:&Option<SignedMetricEvidence>,b:&Option<SignedMetricEvidence>)->R<(f64,Vec<(f64,f64,f64)>)>{
    let mut all=Vec::new();let compare=|x:&Tensor,y:&Tensor|{let n=y.norm().double_value(&[]);let d=(x-y).norm().double_value(&[]);(d,n,d/(1.+n))};
    match (a,b){(Some(a),Some(b))=>{if a.parts.len()!=b.parts.len(){return Err("actual signed oracle partition support changed".into())}all.push(compare(&a.gradient,&b.gradient));for ((x,wx),(y,wy)) in a.parts.iter().zip(&b.parts){if wx!=wy{return Err("actual signed oracle partition coefficient mass changed".into())}all.push(compare(x,y));}},(None,None)=>{},_=>return Err("actual signed oracle support changed".into())}
    Ok((all.iter().map(|q|q.2).fold(0.,f64::max),all))
}
fn actual_replay_error_stats(parts:&[Tensor])->(f64,f64){
    if parts.is_empty(){return (0.,0.)}let x=Tensor::cat(&parts.iter().map(|q|q.detach().reshape([-1]).to_kind(Kind::Double)).collect::<Vec<_>>(),0);
    (x.abs().max().double_value(&[]),x.square().mean(Kind::Double).sqrt().double_value(&[]))
}
fn signed_evidence(gradient:Vec<(usize,Tensor)>,mass:[f64;3],vjp:&VjpReport)->R<Option<SignedMetricEvidence>>{
    let total=mass.iter().sum::<f64>();if total==0.{return Ok(None)}
    let mut parts=Vec::new();let mut seen=BTreeSet::new();
    for (p,g) in gradient{if p>=3||!seen.insert(p){return Err("invalid signed metric partition".into())}if mass[p]>0.{parts.push((g,mass[p]));}}
    if parts.len()!=mass.iter().filter(|&&m|m>0.).count(){return Ok(None)}
    let sum=Tensor::stack(&parts.iter().map(|(g,_)|g.shallow_clone()).collect::<Vec<_>>(),0).sum_dim_intlist(&[0i64][..],false,parts[0].0.kind());
    Ok(Some(SignedMetricEvidence{gradient:sum,coefficient_mass:total,parts,vjp:VjpReport{requested_width:vjp.requested_width,batched_calls:vjp.batched_calls,serial_calls:vjp.serial_calls,fallback:vjp.fallback.clone()}}))
}
#[test]
fn signed_score_arena_preserves_fixed_density_and_trial_denominators()->R<()>{
    let p=Tensor::from_slice(&[-3f32,2.,-7.]).set_requires_grad(true);
    let q=Tensor::from_slice(&[-3.5f32,1.,-8.]);
    let reference=ScoreReference{listener:BTreeMap::new(),full:(0..3).map(|i|(i as Id,q.get(i))).collect(),geometry:BTreeMap::new(),motor:BTreeMap::new(),cv:BTreeMap::new()};
    let mut arena=SignedScoreArena::default();
    for (i,c) in [(0,0.25),(1,-0.5),(2,0.)]{arena.add_part("actual_task_credit",&reference,i,&p.get(i as i64),false,c,0.,if c>0.{0}else if c<0.{1}else{2})?;}
    arena.count("actual_task_credit",2.);
    let (groups,mass,parts)=arena.finish_with_mass()?;assert_eq!(groups.len(),1);assert_eq!(groups[0].denominator,2.);assert_eq!(mass["actual_task_credit"],([0.25,0.5,0.],2.));assert_eq!(parts.len(),2);assert!(parts.iter().all(|(_,p)|p.denominator==2.));
    let expected=reference.contrast(0,&p.get(0),false)?*0.25-reference.contrast(1,&p.get(1),false)?*0.5;
    assert!((&groups[0].numerator-&expected).abs().double_value(&[])<1e-7);
    let g=Tensor::f_run_backward(&[&groups[0].numerator],&[&p],true,false).map_err(|e|e.to_string())?;
    let oracle=Tensor::f_run_backward(&[&expected],&[&p],false,false).map_err(|e|e.to_string())?;
    assert!((&g[0]-&oracle[0]).abs().max().double_value(&[])<1e-7);assert_eq!(g[0].double_value(&[2]),0.);
    Ok(())
}
fn loss_groups_pooled(replay:&FixedReplay,outcomes:&[&ActualOutcome],actual_credits:&[DecisionCredit],measured:&[ObservationTrace],epoch:u64)->R<Vec<PooledLossGroup>>{
    loss_groups_pooled_with_baseline(replay,outcomes,actual_credits,measured,epoch,None)
}
fn loss_groups_pooled_with_baseline(replay:&FixedReplay,outcomes:&[&ActualOutcome],actual_credits:&[DecisionCredit],measured:&[ObservationTrace],epoch:u64,independent_fallback:Option<f64>)->R<Vec<PooledLossGroup>>{
    let reference=ScoreReference::from_replay(replay);
    loss_groups_pooled_referenced(replay,outcomes,actual_credits,measured,epoch,independent_fallback,&reference)
}
fn loss_groups_pooled_referenced(replay:&FixedReplay,outcomes:&[&ActualOutcome],actual_credits:&[DecisionCredit],measured:&[ObservationTrace],epoch:u64,independent_fallback:Option<f64>,score_reference:&ScoreReference)->R<Vec<PooledLossGroup>>{
    let mut scores=SignedScoreArena::default();let mut groups=loss_groups_pooled_arena(replay,outcomes,actual_credits,measured,epoch,[independent_fallback,None],score_reference,&mut scores,None)?;
    groups.extend(scores.finish()?);if groups.is_empty(){return Err("no matching real current-epoch prediction/decision/measurement objectives".into())}Ok(groups)
}
fn loss_groups_pooled_arena(replay:&FixedReplay,outcomes:&[&ActualOutcome],actual_credits:&[DecisionCredit],measured:&[ObservationTrace],epoch:u64,independent_fallback:[Option<f64>;2],score_reference:&ScoreReference,scores:&mut SignedScoreArena,joint_opportunities:Option<f64>)->R<Vec<PooledLossGroup>>{
    let mut before=Vec::new();let mut after=Vec::new();let mut risks=Vec::new();let mut terminal_preference=Vec::new();let mut external=Vec::new();let mut future_physical=Vec::new();let mut demonstration=Vec::new();let mut boundary=Vec::new();let mut teacher_drive=Vec::new();let mut teacher_boundary=Vec::new();let mut signed_wire=Vec::new();let mut certified_mass=Vec::new();let mut certified_risk=Vec::new();let mut complete_boundary=Vec::new();let mut complete_expression=Vec::new();let mut expression_risk_bound=Vec::new();let mut verified_decisions=Vec::new();let mut port_distance=Vec::new();let mut port_retention=Vec::new();let mut port_keep_boundary=Vec::new();let mut port_target=Vec::new();let mut port_intent=Vec::new();let mut port_intent_risk=Vec::new();let mut port_boundary=Vec::new();for p in replay.port_geometry.iter().filter(|p|p.epoch==epoch){if p.count>0.{port_distance.push((p.distance.shallow_clone(),p.count));}if p.legal_count>0.{port_retention.push((p.lost_legal.shallow_clone(),p.legal_count));}if let Some((x,n))=&p.keep_boundary{port_keep_boundary.push((x.shallow_clone(),*n));}if let Some((x,n))=&p.target{port_target.push((x.shallow_clone(),*n));}if let Some((x,n))=&p.intent_mass{port_intent.push((x.shallow_clone(),*n));}if let Some((x,n))=&p.intent_risk_bound{port_intent_risk.push((x.shallow_clone(),*n));}if let Some((x,n))=&p.boundary{port_boundary.push((x.shallow_clone(),*n));}}
        // Each response contributes raw -log(product of all actually supported
    // intervals and boundaries), never a coordinate mean or log1p.
    let mut joint=Vec::new();let mut direct_receipts=BTreeSet::new();for p in replay.proposal_certificates.iter().filter(|p|p.epoch==epoch){
        if let Some((x,n,ids))=&p.direct{teacher_drive.push((x.shallow_clone(),*n));direct_receipts.extend(ids.iter().copied());}
        let mut terms=Vec::new();if let Some((x,_))=&p.mass{terms.push(x.to_kind(Kind::Double));}if let Some((x,_))=&p.boundary{terms.push(x.to_kind(Kind::Double));}
        if !terms.is_empty(){joint.push(Tensor::stack(&terms,0).sum(Kind::Double));}
    }
    // Initial and optional correction are predeclared; unexecuted slots
    // receive no likelihood target, but cannot inflate weight of a response.
    let echo_opportunities=outcomes.iter().any(|o|o.epoch==epoch&&o.echo_cv_protocol);
    if joint_opportunities.is_some()||echo_opportunities||!joint.is_empty(){
        let numerator=if joint.is_empty(){Tensor::zeros([], (Kind::Double,replay.working.device()))}else{Tensor::stack(&joint,0).sum(Kind::Double)};
        let denominator=joint_opportunities.unwrap_or_else(||if echo_opportunities{2.}else{outcomes.iter().filter(|o|o.epoch==epoch).count().max(1) as f64});
        port_intent.push((numerator,denominator));
    }
    // These are actually acquired physical channels only, and the prior
    // comparison is frozen at the real request occurrence. It is not a full
    // external answer nor a fabricated observation of unread content.
    for m in replay.measurements.iter().filter(|m|m.epoch==epoch) {
        let post=replay_pair_score(m,0,&m.post_prediction,&m.actual,&m.valid,m.quantization_bound)?;
        if let Some(pred)=m.predicted.as_ref(){
            let pre=replay_pair_score(m,1,pred,&m.actual,&m.valid,m.quantization_bound)?;
            // Immediate fit of a just-acquired pair is not a demonstrated
            // policy reward. Actual normalized task losses credit decisions.
            before.push(pre);
        }
        if let Some(origin)=m.originating_forecast.as_ref(){future_physical.push(replay_pair_score(m,2,origin,&m.actual,&m.valid,m.quantization_bound)?);}
        if let Some((loss,n))=m.boundary_loss.as_ref(){boundary.push((loss.shallow_clone(),*n));}
        if let (Some(pred),Some(actual))=(&m.demo_projection,&m.demo_actual){demonstration.push(replay_pair_score(m,3,pred,actual,&m.valid,m.teacher_quantization_bound)?);}
        if let Some((loss,count))=&m.wire_correction{signed_wire.push((loss.shallow_clone(),*count));}
        for (demo,b,w) in &m.extra_echo{
            if let Some((p,y,mask,q))=demo{demonstration.push(pair_error(p,y,mask,*q)?);}
            if let Some((x,n))=b{boundary.push((x.shallow_clone(),*n));}
            if let Some((x,n))=w{signed_wire.push((x.shallow_clone(),*n));}
        }
        if let Some((loss,count))=&m.certified_risk_bound{certified_risk.push((loss.shallow_clone(),*count));}if let Some((loss,count))=&m.complete_boundary{complete_boundary.push((loss.shallow_clone(),*count));}if let Some((loss,count))=&m.complete_expression{complete_expression.push((loss.shallow_clone(),*count));}if let Some((loss,count))=&m.expression_risk_bound{expression_risk_bound.push((loss.shallow_clone(),*count));}if let Some((loss,count))=&m.certified_likelihood{certified_mass.push((loss.shallow_clone(),*count));}if let Some((loss,count))=&m.verified_decision{verified_decisions.push((loss.shallow_clone(),*count));}if let Some((loss,count))=&m.teacher_rehearsal{if !direct_receipts.contains(&m.decision){teacher_drive.push((loss.shallow_clone(),*count));}}
        if let Some((loss,n))=&m.rehearsal_boundary{teacher_boundary.push((loss.shallow_clone(),*n));}
        if let (Some(pred),Some(mask),Some(actual))=(&m.teacher_projection,&m.teacher_mask,&m.teacher_actual){teacher_drive.push(replay_pair_score(m,4,pred,actual,mask,m.teacher_quantization_bound)?);}
        if let Some((loss,n))=&m.teacher_boundary{teacher_boundary.push((loss.shallow_clone(),*n));}
        after.push(post);
    }
    for w in replay.listener_wire.iter().filter(|w|w.epoch==epoch){
        let reference=score_reference.listener.get(&w.key).ok_or("missing frozen actual listener waveform reference")?;
        if reference.size()!=w.wave.size()||w.wave.size()!=w.residual.size(){return Err("actual listener residual shape changed".into())}
        let y=w.wave.to_kind(Kind::Double);let residual=&w.residual.to_kind(Kind::Double)-(&y-reference);
        signed_wire.push((residual.square().sum(Kind::Double),residual.numel() as f64));
    }
    // Fixed actual later-independent evidence; do not re-evaluate the
    // reward under candidate params (only actual sampled log density changes).
    for reference in measured.iter().filter(|m|m.epoch==epoch&&m.prediction_epoch==epoch&&m.info_weight>0.){
        if replay.sampled.contains(&reference.decision){
            if let Some(lp)=replay.credits.get(&reference.decision){scores.add("actual_information_credit",score_reference,reference.decision,lp,false,-reference.info_gain_sum/reference.info_weight,1.)?;}
        }
    }
    for reference in measured.iter().filter(|m|m.epoch==epoch&&m.prediction_epoch==epoch){
        if let Some(gain)=reference.expression_gain.filter(|x|*x!=0.){if replay.sampled.contains(&reference.decision){if let Some(lp)=replay.credits.get(&reference.decision){scores.add("actual_observation_expression_credit",score_reference,reference.decision,lp,false,-gain,1.)?;}}}
    }
    for reference in measured.iter().filter(|m|m.epoch==epoch&&m.prediction_epoch==epoch){
        if let Some(coefficient)=reference.acquisition_coefficient{
            if replay.sampled.contains(&reference.decision){let group=if reference.acquisition_service{"actual_observation_service_credit"}else{"actual_observation_acquisition_credit"};if coefficient==0.{scores.zero(group,&replay.working,1.);}else{let lp=replay.geometry_credits.get(&reference.decision).ok_or("missing actual sampled observation geometry credit")?;scores.add(group,score_reference,reference.decision,lp,true,-coefficient,1.)?;}}
        }
    }
    let mut seen_cv=BTreeSet::new();
    for o in outcomes {
        if let Some(e)=&o.extent{
            // Same terminal family, but replace duplicate sparse G-pair
            // supervision by the observed irreversible delivery extent.
            // This is exact marginal length-error supervision, not a
            // manufactured counterfactual semantic result.
            if !e.terminal.is_empty(){
                let mut terms=Vec::new();
                for r in &e.terminal{
                    if r.decision_seq>=o.event_seq||!replay.sampled.contains(&r.decision){return Err("invalid actual external extent terminal receipt".into())}
                    let z=replay.terminal_logits.get(&r.decision).ok_or("actual extent terminal missing same historical logit")?.to_kind(Kind::Double).reshape([]);
                    let t=if r.delta>0.{(-&z).softplus()*r.delta}else{z.softplus()*(-r.delta)};terms.push(t);
                }
                terminal_preference.push(Tensor::stack(&terms,0).sum(Kind::Double)/e.terminal.len() as f64);
            }
        }else if !o.terminal_preference_receipts.is_empty(){
            let d=o.terminal_preference_receipts[0].slots as f64;let mut terms=Vec::new();
            for r in &o.terminal_preference_receipts{
                if r.slots as f64!=d||d<=0.||r.decision_seq>=r.outcome_seq||!replay.sampled.contains(&r.decision){return Err("invalid actual paired terminal preference receipt".into())}
                let z=replay.terminal_logits.get(&r.decision).ok_or("actual terminal preference missing pre-choice logit")?.to_kind(Kind::Double).reshape([]);
                let term=if r.delta>0.{(-&z).softplus()*r.delta}else if r.delta<0.{z.softplus()*(-r.delta)}else{z.detach()*0.};terms.push(term);
            }
            terminal_preference.push(Tensor::stack(&terms,0).sum(Kind::Double)/d);
        }
        if o.sequential_risk&&!o.continuation_risk_receipts.is_empty(){
            let d=o.risk_slot_bound.unwrap_or(1) as f64;let mut terms=Vec::new();
            for r in &o.continuation_risk_receipts{
                let p=replay.predictions.get(&r.decision_id).ok_or("actual continuation risk branch prediction missing")?;
                let y=r.actual_loss;if !(0. ..=1.).contains(&y){return Err("invalid factual continuation risk target".into())}
                let logit=&p.risk_logit;terms.push(((-logit).softplus()*y+logit.softplus()*(1.-y)).mean(logit.kind()));
            }
            risks.push(Tensor::stack(&terms,0).sum(terms[0].kind())/d);
        }
        if let Some(p)=replay.predictions.get(&o.prediction_receipt.decision_id){
            if o.matched_complete_prediction {
                // Single actual risk episode. Only the static echo retention
                // fact may pair a known natural outcome with an executed action.
                let y=o.prediction_receipt.actual_loss;
                if !o.sequential_risk&&(0. ..=1.).contains(&y){
                    let bce=|logit:&Tensor,target:f64|((-logit).softplus()*target+logit.softplus()*(1.-target)).mean(logit.kind());
                    let factual=bce(&p.risk_logit,y);
                    let loss=if let Some(y0)=o.natural_retention_fact{
                        if !p.intervenes||!o.correction||!o.echo_cv_protocol||o.physical_policy_loss.is_none()||!(0. ..=1.).contains(&y0){return Err("invalid paired actual natural retention risk".into())}
                        (factual+bce(&p.natural_risk_logit,y0))*0.5
                    }else{factual};
                    risks.push(loss);
                }
                if let Some(target)=o.observed.as_ref(){
                    if target.size()!=p.external.size(){return Err("actual result coordinate does not match prior external prediction".into());}
                    external.push((&p.external-target.to_device(p.external.device()).to_kind(p.external.kind())).square().mean(p.external.kind()));
                }
            }
        }
        let mut trial_policy=false;
        for receipt in &o.credit_receipts {
            if let Some(lp)=replay.credits.get(&receipt.decision_id).filter(|_|replay.sampled.contains(&receipt.decision_id)){
                let original=actual_credits.iter().find(|c|c.decision_id==receipt.decision_id).ok_or("actual control credit missing")?;
                if o.epoch==epoch{
                    let b=o.baseline.or(independent_fallback[o.policy_category()]).unwrap_or(0.);
                    // Same causal receipt validation as causal_score_loss,
                    // now once on host metadata and one batched finite check.
                    if original.decision_id!=receipt.decision_id||receipt.event_seq<=original.event_seq||!receipt.actual_loss.is_finite()||!b.is_finite(){return Err("invalid causal actual task score receipt".into())}
                    let c=receipt.actual_loss-b;let part=if replay.raw_proposals.contains(&receipt.decision_id)&&c>0.{0}else if replay.raw_proposals.contains(&receipt.decision_id)&&c<0.{1}else{2};if score_reference.cv.contains_key(&receipt.decision_id)&&!seen_cv.insert(receipt.decision_id){return Err("actual registered motor proposal assigned more than one true terminal receipt".into())}scores.add_motor_part("actual_task_credit",score_reference,receipt.decision_id,lp,c,part,replay.motor_scores.get(&receipt.decision_id))?;trial_policy=true;
                }
            }
        }
        if trial_policy{scores.count("actual_task_credit",1.);}
    }
    // Zero-outcome registered actual proposals still carry the zero-mean
    // control term once, WITHOUT a reward label or an extra scored trial.
    for (&id,_) in &score_reference.cv{if !seen_cv.contains(&id){let m=replay.motor_scores.get(&id).ok_or("registered unscored actual CV proposal not replayed")?;let lp=replay.credits.get(&id).ok_or("registered unscored actual CV density absent")?;scores.add_motor_part("actual_task_credit",score_reference,id,lp,0.,2,Some(m))?;}}
    let mut groups=Vec::new();
    for (name,terms) in [("actual_prior_measurement",before),("actual_condition_measurement",after),("actual_future_physical_feedback",future_physical),("actual_demonstrated_physical_drive",demonstration),("actual_signed_wire_correction",signed_wire),("actual_acquired_teacher_physical_drive",teacher_drive),("actual_demonstrated_boundary",boundary),("actual_acquired_teacher_boundary",teacher_boundary),("actual_verified_demonstrator_decision",verified_decisions),("actual_sampled_port_distance",port_distance),("actual_certified_sampled_target_disc",port_target),("actual_preproposal_certified_intent_mass",port_intent),("actual_port_preserve_legal",port_retention),("actual_port_preserve_boundary",port_keep_boundary)] {if !terms.is_empty(){let denominator=terms.iter().map(|(_,n)|n).sum::<f64>();let kind=if name=="actual_signed_wire_correction"{Kind::Double}else{terms[0].0.kind()};let numerator=Tensor::stack(&terms.into_iter().map(|(t,_)|t).collect::<Vec<_>>(),0).sum(kind);groups.push(PooledLossGroup{name:name.into(),numerator,denominator});}}
    for (name,terms) in [("actual_action_risk",risks),("actual_world_prediction",external),("actual_terminal_paired_preference",terminal_preference)] {
        if !terms.is_empty(){let denominator=terms.len() as f64;let kind=terms[0].kind();let numerator=Tensor::stack(&terms,0).sum(kind);groups.push(PooledLossGroup{name:name.into(),numerator,denominator});}
    }
    Ok(groups)
}
// A common output bias cannot reduce this objective. Each actual source is
// counted once per physical coordinate, at its first truly identifiable read.
// Group by same codec and local physical position; not by character identity.
fn preferred_relative(replay:&FixedReplay,epoch:u64)->Vec<&RelativeExample>{
    // Keep one whole actual H per source for cross-context relative
    // diagnostics/loss. No coordinate-wise splicing across responses.
    let mut selected:BTreeMap<(u64,usize,Id),&Vec<RelativeExample>>=BTreeMap::new();
    for p in replay.proposal_certificates.iter().filter(|p|p.epoch==epoch){
        if let Some(e)=p.relative.first(){let key=(e.version,e.grouping,e.source);
            if selected.get(&key).is_none_or(|old|p.relative.len()>old.len()){selected.insert(key,&p.relative);}
        }
    }
    selected.into_values().flat_map(|v|v.iter()).collect()
}
// These are detached actual replay diagnostics, not new objectives.
fn centered_relative_stats(pred:&Tensor,target:&Tensor)->Tensor{
    tch::no_grad(||{let p=pred.detach().to_kind(Kind::Double);let t=target.detach().to_kind(Kind::Double);
        let p=&p-p.mean_dim(&[0i64][..],true,Kind::Double);let t=&t-t.mean_dim(&[0i64][..],true,Kind::Double);
        Tensor::stack(&[p.square().sum(Kind::Double),t.square().sum(Kind::Double),(&p*&t).sum(Kind::Double)],0)
    })
}
fn finish_relative_stats(stats:&[Tensor],support:usize)->Option<RelativeDiagnostics>{
    if stats.is_empty(){return None}
    let sum=Tensor::stack(stats,0).sum_dim_intlist(&[0i64][..],false,Kind::Double).to_device(tch::Device::Cpu);
    let v=Vec::<f64>::try_from(sum).ok()?;if v.len()!=3||v.iter().any(|x|!x.is_finite()){return None}
    let (spp,stt,spt)=(v[0],v[1],v[2]);let gain=(stt>0.).then(||spt/stt);
    let correlation=(spp>0.&&stt>0.).then(||(spt/spp.sqrt()/stt.sqrt()).clamp(-1.,1.));
    Some(RelativeDiagnostics{spp,stt,spt,gain,correlation,distinguishable_groups:stats.len(),source_coordinate_support:support})
}
fn relative_group<'a>(rows:impl IntoIterator<Item=(usize,&'a FixedReplay,u64)>)->Option<PooledLossGroup>{relative_group_diagnostic(rows,None)}
fn relative_group_diagnostic<'a>(rows:impl IntoIterator<Item=(usize,&'a FixedReplay,u64)>,diagnostic:Option<&mut Option<RelativeDiagnostics>>)->Option<PooledLossGroup>{
    let mut grouped:BTreeMap<(u64,usize,usize),BTreeMap<(usize,Id),&RelativeExample>>=BTreeMap::new();
    for (context,replay,epoch) in rows{for e in preferred_relative(replay,epoch){
        grouped.entry((e.version,e.grouping,e.local)).or_default().entry((context,e.source)).or_insert(e);
    }}
    let mut numerator=Vec::new();let mut denominator=0.;let mut stats=Vec::new();let mut support=0;
    for group in grouped.values(){let v=group.values().copied().collect::<Vec<_>>();let n=v.len();if n<2||v.iter().all(|x|x.target==v[0].target){continue}
        let predictions=Tensor::stack(&v.iter().map(|e|e.prediction.shallow_clone()).collect::<Vec<_>>(),0);
        let targets=Tensor::from_slice(&v.iter().flat_map(|e|e.target).collect::<Vec<_>>()).to_device(predictions.device()).to_kind(predictions.kind()).reshape([n as i64,2]);
        if diagnostic.is_some(){stats.push(centered_relative_stats(&predictions,&targets));support+=n;}let residual=predictions-targets;let centered=&residual-residual.mean_dim(&[0i64][..],true,residual.kind());
        numerator.push(centered.square().sum(centered.kind()));denominator+=2.*(n-1) as f64;
    }
    if let Some(value)=diagnostic{*value=finish_relative_stats(&stats,support);}
    if numerator.is_empty(){None}else{let kind=numerator[0].kind();Some(PooledLossGroup{name:"actual_relative_expression".into(),numerator:Tensor::stack(&numerator,0).sum(kind),denominator})}
}
type RelativeKey=(u64,usize,usize);
type RelativeReference=BTreeMap<RelativeKey,Tensor>;
type RelativeCollector=BTreeMap<RelativeKey,BTreeMap<(usize,Id),(Tensor,[f64;2])>>;
fn collect_relative(c:&mut RelativeCollector,context:usize,replay:&FixedReplay,epoch:u64){
    for e in preferred_relative(replay,epoch){
        c.entry((e.version,e.grouping,e.local)).or_default().entry((context,e.source)).or_insert_with(||(e.prediction.detach().copy(),e.target));
    }
}
fn relative_reference(c:RelativeCollector,diagnostic:&mut Option<RelativeDiagnostics>)->(RelativeReference,Option<PooledLossGroup>){
    let mut means=BTreeMap::new();let mut terms=Vec::new();let mut denominator=0.;let mut stats=Vec::new();let mut support=0;
    for (key,group) in c{let values=group.into_values().collect::<Vec<_>>();let n=values.len();if n<2||values.iter().all(|v|v.1==values[0].1){continue;}
        let pred=Tensor::stack(&values.iter().map(|v|v.0.shallow_clone()).collect::<Vec<_>>(),0);
        let target=Tensor::from_slice(&values.iter().flat_map(|v|v.1).collect::<Vec<_>>()).to_device(pred.device()).to_kind(pred.kind()).reshape([n as i64,2]);
        stats.push(centered_relative_stats(&pred,&target));support+=n;let residual=pred-target;let mean=residual.mean_dim(&[0i64][..],true,residual.kind());let centered=&residual-&mean;
        terms.push(centered.square().sum(centered.kind()));means.insert(key,mean.detach());denominator+=2.*(n-1) as f64;
    }
    let group=if terms.is_empty(){None}else{Some(PooledLossGroup{name:"actual_relative_expression".into(),numerator:Tensor::stack(&terms,0).sum(terms[0].kind()),denominator})};
    *diagnostic=finish_relative_stats(&stats,support);(means,group)
}
fn relative_tile(rows:&[(&Session,&FixedReplay)],means:&RelativeReference,denominator:f64)->Option<PooledLossGroup>{
    let mut terms=Vec::new();
    for (row,replay) in rows{for e in preferred_relative(replay,row.epoch){
        let key=(e.version,e.grouping,e.local);let Some(mean)=means.get(&key)else{continue};
        let target=Tensor::from_slice(&e.target).to_device(e.prediction.device()).to_kind(e.prediction.kind());
        let delta=&e.prediction-target-mean.reshape([2]);terms.push(delta.square().sum(delta.kind()));
    }}
    // This global centered statistic has one global denominator, not a
    // separate per-tile denominator. The detached mean gives its exact
    // derivative because the sum of all centered residuals is zero.
    if terms.is_empty(){None}else{Some(PooledLossGroup{name:"actual_relative_expression".into(),numerator:Tensor::stack(&terms,0).sum(terms[0].kind()),denominator})}
}
fn loss_groups_diagnostic(replay:&FixedReplay,outcomes:&[&ActualOutcome],actual_credits:&[DecisionCredit],measured:&[ObservationTrace],epoch:u64,diag:Option<&mut Option<RelativeDiagnostics>>)->R<Vec<LossGroup>>{let reference=ScoreReference::from_replay(replay);loss_groups_diagnostic_referenced(replay,outcomes,actual_credits,measured,epoch,diag,&reference)}
fn loss_groups_diagnostic_referenced(replay:&FixedReplay,outcomes:&[&ActualOutcome],actual_credits:&[DecisionCredit],measured:&[ObservationTrace],epoch:u64,diag:Option<&mut Option<RelativeDiagnostics>>,reference:&ScoreReference)->R<Vec<LossGroup>>{let mut group=loss_groups_pooled_referenced(replay,outcomes,actual_credits,measured,epoch,None,reference)?;if let Some(g)=relative_group_diagnostic([(0,replay,epoch)],diag){group.push(g);}pool_loss_groups(&[group])}
fn loss_groups(replay:&FixedReplay,outcomes:&[&ActualOutcome],actual_credits:&[DecisionCredit],measured:&[ObservationTrace],epoch:u64)->R<Vec<LossGroup>>{loss_groups_diagnostic(replay,outcomes,actual_credits,measured,epoch,None)}
impl Session {
    pub fn new(model:Model,working:Tensor,persistent:Option<Tensor>)->R<Self> {Self::new_independent(model,working,persistent,0)}
    pub fn new_independent(model:Model,working:Tensor,persistent:Option<Tensor>,epoch:u64)->R<Self> {
        Self::new_independent_shared(model,working,persistent,epoch,None)
    }
    /// Shared runner passes the codec version from the once-validated common
    /// model. It is not a cached learned value across optimizer epochs.
    pub(crate) fn new_independent_shared(model:Model,working:Tensor,persistent:Option<Tensor>,epoch:u64,shared_codec_version:Option<u64>)->R<Self>{
        let persistent=persistent.unwrap_or_else(||working.shallow_clone());
        if !state_ok(&working)||!matching_state(&persistent,&working)||(if model.operator_version>=13{working.size()!=[1,644,2,2,2]}else if model.operator_version>=11{working.size()!=[1,486,2,2,2]}else{working.size()!=[1,480,2,2,2]}){return Err("native relationship state layout does not match explicit operator version".into());}
        let replay_initial_working=snapshot(&working);let replay_initial_persistent=snapshot(&persistent);
        let information_codec_version=match shared_codec_version{Some(v)=>v,None=>model.codec()?.version};let mut s=Self{model,working,persistent,clocks:Clocks::default(),sources:BTreeMap::new(),looking:None,proposal:None,committed:None,flight:None,sent:Vec::new(),port:Utf8Port::new(),actuals:BTreeMap::new(),predictions:BTreeMap::new(),origins:BTreeMap::new(),credits:Vec::new(),credit_epoch:Vec::new(),outcomes:Vec::new(),historical_loss_sum:0.,historical_loss_count:0,historical_physical_policy_loss_sum:0.,historical_physical_policy_loss_count:0,measurements:Vec::new(),pending_information_credit:Vec::new(),pending_expression_credit:Vec::new(),learned_outcomes:BTreeSet::new(),events:Vec::new(),deferred_enabled:false,deferred:Vec::new(),hashed_events:0,next_id:1,epoch,next_input_pair:0,information_codec_version,event_base:0,history_sha256:format!("{:x}",Sha256::digest([])),closed_actual_ids:BTreeSet::new(),port_open:false,sent_base:0,retired_ack_sha256:None,device_service_sha:None,causal_event_frontier:false,terminal:None,trial_start:None,trial_correction:false,risk_slot_bound:None,trial_output_origin:0,terminal_preference_anchors:Vec::new(),task_input:None,task_input_received:false,correction_feedback_source:None,correction_feedback_received:false,motor_cv_scope:None,motor_cv_registered:BTreeMap::new(),replay_initial_working,replay_initial_persistent,replay_ops:Vec::new()};
        s.record(EventKind::SessionBegin); Ok(s)
    }
    fn id(&mut self)->R<Id> { let id=self.next_id;self.next_id=self.next_id.checked_add(1).ok_or("runtime id exhausted")?;Ok(id) }
    fn hash_ready_events(&mut self){while self.hashed_events<self.events.len(){let event=&self.events[self.hashed_events];let mut digest=Sha256::new();digest.update(self.history_sha256.as_bytes());digest.update(serde_json::to_vec(event).expect("finite event metadata"));self.history_sha256=format!("{:x}",digest.finalize());self.hashed_events+=1;}}
    fn record(&mut self,kind:EventKind)->u64 { let seq=self.event_base+self.events.len() as u64;self.events.push(Event{seq,clock:self.clocks,epoch:self.epoch,kind});if self.deferred.is_empty(){self.hash_ready_events();}seq }
    fn deferred_record(&mut self,kind:EventKind,fields:DeferredFields)->R<u64>{
        let seq=self.event_base+self.events.len() as u64;
        if self.deferred_enabled{
            let index=self.events.len();self.deferred.push(DeferredEvent{index,fields});
            self.events.push(Event{seq,clock:self.clocks,epoch:self.epoch,kind});
        }else{
            let mut kind=kind;let mut values=Vec::new();
            for t in fields.tensors(){values.extend(Vec::<f64>::try_from(t.detach().to_device(tch::Device::Cpu).to_kind(Kind::Double).reshape([-1])).map_err(|e|e.to_string())?);}
            fields.materialize(&mut kind,&values)?;self.record(kind);
        }Ok(seq)
    }
    /// Freeze actual before/after observation states and actual uniquely
    /// identified targets at their original event; settle only while their
    /// parameter epoch remains unchanged. No score participates in a past choice.
    pub fn settle_expression_credits(rows:&mut [Session],tile:usize)->R<()>{
        if rows.is_empty(){return Ok(())}Self::audit_shared(rows)?;Self::settle_information_credits(rows,tile)?;
        let mut work=Vec::new();
        for (i,row) in rows.iter().enumerate(){for pending in &row.pending_expression_credit{
            if pending.epoch!=row.epoch{return Err("settling actual expression credit after parameter epoch changed".into())}
            if let Some((j,trace))=row.measurements.iter().enumerate().find(|(_,m)|m.decision==pending.decision&&m.epoch==row.epoch&&m.prediction_epoch==row.epoch){
                if let Some(job)=expression_credit_work(i,j,pending,trace)?{work.push(job);}
            }
        }}
        let mut settled=Vec::new();
        tch::no_grad(||->R<()>{
            let model=&rows[0].model;let tile=tile.max(1);
            for part in work.chunks(tile){
                let hs=Tensor::cat(&part.iter().flat_map(|w|[w.before.shallow_clone(),w.after.shallow_clone()]).collect::<Vec<_>>(),0);
                let intents=model.rehearsal_intent_batch(&hs)?;
                let mut groups:BTreeMap<usize,Vec<usize>>=BTreeMap::new();for (j,w) in part.iter().enumerate(){groups.entry(w.slots).or_default().push(j);}
                let mut signals=(0..2*part.len()).map(|_|None).collect::<Vec<Option<Tensor>>>();
                for (slots,indices) in groups{
                    let index=Tensor::from_slice(&indices.iter().flat_map(|&j|[(2*j) as i64,(2*j+1) as i64]).collect::<Vec<_>>()).to_device(hs.device());
                    let offsets=indices.iter().flat_map(|&j|[part[j].offset;2]).collect::<Vec<_>>();
                    let signal=model.motor_signal_at_pairs_batch(&intents.index_select(0,&index),slots,&offsets)?;
                    for (k,&j) in indices.iter().enumerate(){for a in 0..2{signals[2*j+a]=Some(signal.narrow(0,(2*k+a) as i64,1));}}
                }
                let refs=signals.iter().map(|v|v.as_ref().expect("actual expression score row")).collect::<Vec<_>>();
                let offsets=part.iter().flat_map(|w|[w.offset;2]).collect::<Vec<_>>();
                let local=part.iter().flat_map(|w|[w.local.clone(),w.local.clone()]).collect::<Vec<_>>();
                let targets=part.iter().flat_map(|w|[w.target.shallow_clone(),w.target.shallow_clone()]).collect::<Vec<_>>();
                let radii=part.iter().flat_map(|w|[w.radius;2]).collect::<Vec<_>>();
                let boundaries=part.iter().flat_map(|w|[w.boundaries.clone(),w.boundaries.clone()]).collect::<Vec<_>>();
                let mut score_rows=(0..refs.len()).map(|_|None).collect::<Vec<Option<(Tensor,f64)>>>();
                for partial in [false,true]{
                    let ids=(0..refs.len()).filter(|&i|part[i/2].subset_counts.is_some()==partial).collect::<Vec<_>>();
                    if ids.is_empty(){continue}
                    let rr=ids.iter().map(|&i|refs[i]).collect::<Vec<_>>();let oo=ids.iter().map(|&i|offsets[i]).collect::<Vec<_>>();
                    let ll=ids.iter().map(|&i|local[i].clone()).collect::<Vec<_>>();let tt=ids.iter().map(|&i|targets[i].shallow_clone()).collect::<Vec<_>>();let rradii=ids.iter().map(|&i|radii[i]).collect::<Vec<_>>();
                    let scores=if partial{let cc=ids.iter().map(|&i|part[i/2].subset_counts.as_ref().unwrap().clone()).collect::<Vec<_>>();
                        model.acquired_subset_nll_batch(&rr,&oo,&ll,&cc,&tt,&rradii)?
                    }else{let bb=ids.iter().map(|&i|boundaries[i].clone()).collect::<Vec<_>>();{
                        let counts=ll.iter().map(|l|vec![1;l.len()]).collect::<Vec<_>>();
                        let m=model.acquired_subset_nll_batch(&rr,&oo,&ll,&counts,&tt,&rradii)?;
                        let b=model.demonstrated_boundaries_batch(&rr,&oo,&bb)?;
                        m.into_iter().zip(b).map(|((x,n),(y,k))|(x+y.to_kind(Kind::Double),n+k)).collect()
                    }};
                    for (i,v) in ids.into_iter().zip(scores){score_rows[i]=Some(v);}
                }
                let scores=score_rows.into_iter().map(|v|v.ok_or("missing actual before/after subset expression risk".into())).collect::<R<Vec<_>>>()?;
                if scores.iter().any(|(_,n)|*n<=0.){return Err("empty actual expression credit support".into())}
                let risks=Tensor::stack(&scores.into_iter().map(|(risk,_)|risk.reshape([])).collect::<Vec<_>>(),0).to_kind(Kind::Double).reshape([part.len() as i64,2]);
                // Actual U credit only, on the same acquired-state pair.
                // Retired candidate V15 probe is not evaluated in the live runtime.
                let values=Vec::<f64>::try_from(risks.flatten(0,-1).to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
                for (j,w) in part.iter().enumerate(){let pre=values[2*j];let post=values[2*j+1];let gain=pre-post;if !gain.is_finite(){return Err("nonfinite actual expression observation credit".into())}
                    settled.push((w.row,w.trace,EventKind::ObservationExpressionCredit{decision:w.decision,source:w.source,pairs:w.local.len(),complete:w.complete,pre_error:pre,post_error:post,gain},gain));
                }
            }Ok(())
        })?;
        for (i,j,event,gain) in settled{rows[i].measurements[j].expression_gain=Some(gain);rows[i].record(event);}
        for row in rows{row.pending_expression_credit.clear();}Ok(())
    }
    pub fn enable_deferred_events(rows:&mut [Session]){for row in rows{row.deferred_enabled=true;}}
    /// Actual event fields are immutable detached device values. Group by
    /// device, transfer once per device, and hash the original ordered events.
    pub fn flush_deferred_events(rows:&mut [Session])->R<()>{
        struct Batch{device:tch::Device,kind:Kind,tensors:Vec<Tensor>, ranges:Vec<(usize,usize,usize,usize)> ,count:usize}
        let mut batches:Vec<Batch>=Vec::new();
        for (i,row) in rows.iter().enumerate(){for (j,event) in row.deferred.iter().enumerate(){
            let ts=event.fields.tensors();let Some(first)=ts.first()else{continue};let device=first.device();let kind=if ts.iter().all(|x|x.kind()==first.kind()){first.kind()}else{Kind::Double};
            if ts.iter().any(|x|x.device()!=device){return Err("mixed devices in actual event".into())}
            let k=batches.iter().position(|b|b.device==device&&b.kind==kind).unwrap_or_else(||{batches.push(Batch{device,kind,tensors:Vec::new(),ranges:Vec::new(),count:0});batches.len()-1});
            let batch=&mut batches[k];let start=batch.count;for t in ts{batch.count+=t.numel();batch.tensors.push(t.detach().to_kind(kind).reshape([-1]));}
            batch.ranges.push((i,j,start,batch.count));
        }}
        for batch in batches{let values=Vec::<f64>::try_from(Tensor::cat(&batch.tensors,0).to_device(tch::Device::Cpu).to_kind(Kind::Double)).map_err(|e|e.to_string())?;
            for (i,j,a,b) in batch.ranges{let row=&mut rows[i];let event=&row.deferred[j];event.fields.materialize(&mut row.events[event.index].kind,&values[a..b])?;}
        }
        for row in rows{row.deferred.clear();row.hash_ready_events();}Ok(())
    }
    fn density(&mut self,id:Id,t:&Tensor){self.deferred_record(EventKind::BehaviorDensity{decision:id,logp:0.},DeferredFields::Density(t.detach())).expect("actual scalar behavior density");}
    fn time(&mut self,t:f64)->R<()> {
        if !finite_time(t)||t<self.clocks.external {return Err("external event must be monotone actual time".into());}
        self.clocks.external=t;Ok(())
    }
    fn credit(&mut self,id:Id,seq:u64,logp:Tensor) {self.density(id,&logp);self.credits.push(DecisionCredit{decision_id:id,event_seq:seq,log_prob:logp});self.credit_epoch.push(self.epoch); }
    pub fn working(&self)->&Tensor { &self.working }
    pub fn persistent(&self)->&Tensor { &self.persistent }
    pub fn event_count(&self)->usize{self.events.len()}
    pub fn feedback_yield_count_since(&self,start_event_index:usize)->usize{self.events.get(start_event_index..).map_or(0,|es|es.iter().filter(|e|matches!(e.kind,EventKind::AutonomousFeedbackYield)).count())}
    pub fn feedback_yielded_since(&self,start_event_index:usize)->bool{self.feedback_yield_count_since(start_event_index)>0}
    pub fn events(&self)->&[Event] { assert!(self.deferred.is_empty(),"flush actual event tape before publication"); &self.events }
    pub fn predictions(&self)->&BTreeMap<Id,Prediction> { &self.predictions }
    pub fn outcomes(&self)->&[ActualOutcome] {&self.outcomes}
    pub fn measurements(&self)->&[ObservationTrace] {&self.measurements}
    pub fn current_credits(&self)->impl Iterator<Item=&DecisionCredit> { self.credits.iter().zip(&self.credit_epoch).filter_map(move |(c,&e)|if e==self.epoch{Some(c)}else{None}) }
    pub fn epoch(&self)->u64 { self.epoch }
    pub fn available(&self)->Vec<Available> { self.sources.iter().map(|(&id,s)|Available{id,pairs:s.packet.pair_count(),arrival:s.arrival,cause:s.cause,covered:s.visited.len(),information_rate:source_information_rate(s,self.information_codec_version),cost:s.cost,age:(self.clocks.external-s.arrival).max(0.),relation:if s.cause.is_some(){1.}else{0.},evidence:s.evidence.as_ref().map(snapshot)}).collect() }
    /// The external task opportunity starts with the next actual event. Its
    /// baseline is fixed before any of its sampled choices. Old feedback
    /// remains physically available; this does not reset H or eye state.
    fn actual_loss_history(&self)->(f64,u64){(self.outcomes.iter().filter(|o|!o.correction).fold(self.historical_loss_sum,|sum,o|sum+o.loss),self.historical_loss_count+self.outcomes.iter().filter(|o|!o.correction).count() as u64)}
    fn actual_baseline(&self)->(Option<f64>,usize){let(sum,count)=self.actual_loss_history();(if count==0{None}else{Some(sum/count as f64)},count as usize)}
    fn physical_policy_loss_history(&self)->(f64,u64){self.outcomes.iter().filter(|o|!o.correction).filter_map(|o|o.physical_policy_loss).fold((self.historical_physical_policy_loss_sum,self.historical_physical_policy_loss_count),|(s,n),v|(s+v,n+1))}
    fn policy_baselines(&self)->[(Option<f64>,usize);2]{
        // The exact score is an actual separate outcome of every task,
        // including graded physical tasks; its historical sum is never mixed
        // with the continuous physical policy loss or its baseline.
        let graded=self.physical_policy_loss_history();
        [self.actual_baseline(),(if graded.1==0{None}else{Some(graded.0/graded.1 as f64)},graded.1 as usize)]
    }
    pub fn begin_task(&mut self,time:f64)->R<()> {
        self.time(time)?;
        if self.terminal.is_some()||self.wire_open()||self.proposal.is_some(){return Err("previous actual task not yet closed".into());}
        let baselines=self.policy_baselines();
        self.motor_cv_registered.clear();self.risk_slot_bound=None;self.trial_output_origin=self.clocks.output_pairs;self.terminal_preference_anchors.clear();self.trial_start=Some((self.event_base+self.events.len() as u64,baselines));self.trial_correction=false;self.task_input=None;self.task_input_received=false;self.correction_feedback_source=None;self.correction_feedback_received=false;self.motor_cv_scope=None;Ok(())
    }
    /// Resource-declared maximum actual local proposal opportunities per
    /// response. This denominator is fixed before information or choices.
    pub fn declare_risk_opportunities(&mut self,slots:usize)->R<()>{
        if slots==0||self.trial_start.is_none()||self.task_input.is_some()||self.trial_correction||self.risk_slot_bound.is_some(){return Err("risk opportunities must be declared once before actual task presentation".into())}
        self.risk_slot_bound=Some(slots);self.record(EventKind::RiskOpportunitiesDeclared{slots});Ok(())
    }
    /// External echo protocol pre-registration before any actual input or
    /// proposal draw. Only the learner sees this scope; it is not brain H.
    pub fn register_echo_motor_cv(&mut self)->R<()>{
        if self.task_input.is_some()||self.trial_correction||self.motor_cv_scope.is_some(){return Err("motor CV echo opportunity must be registered before physical presentation".into())}
        let (_,baselines)=self.trial_start.ok_or("motor CV echo needs an actual declared opportunity")?;
        self.motor_cv_scope=Some(MotorCvScope{phase:0,base:baselines[1].0});Ok(())
    }
    /// A genuinely new chance to act after the preceding listener outcome,
    /// on the very same still-available physical source and evolved H.
    pub fn begin_echo_correction(&mut self,source:Id,feedback_source:Id,prior_outcome_index:usize,time:f64)->R<()>{
        if self.trial_start.is_some()||self.terminal.is_some()||self.wire_open()||self.proposal.is_some(){return Err("previous actual task or output not closed before correction".into())}
        self.sources.get(&source).ok_or("correction source no longer physically available")?;
        // Eligibility is the real listener result, not teaching-proof availability.
        let o=self.outcomes.get(prior_outcome_index).ok_or("missing true prior listener result")?;
        let grade=o.physical_policy_loss.ok_or("correction requires a real graded listener result")?;
        if !self.closed_actual_ids.contains(&o.action)||o.epoch!=self.epoch||o.task_source!=Some(source)||prior_outcome_index+1!=self.outcomes.len(){return Err("correction requires latest closed actual same-epoch listener result".into())}
        let action=o.action;let loss=o.loss;let cv_scope=if o.echo_cv_protocol{let emitted=o.credit_receipts.iter().any(|c|self.actuals.get(&c.decision_id).is_some_and(|a|!a.nonintervention))||self.actuals.get(&o.action).is_some_and(|a|!a.nonintervention);Some(MotorCvScope{phase:if emitted{2}else{1},base:Some(grade)})}else{None};let feedback=self.sources.get(&feedback_source).ok_or("correction listener feedback not physically available")?;if feedback.cause!=Some(action)||feedback.arrival>time{return Err("correction feedback must be the actual prior listener response".into())}
        // Same actual source identity must have been bound to the earlier
        // opportunity: the teacher's real wire/legacy or source task event.
        let received=self.measurements.iter().any(|m|m.source==source&&m.epoch==self.epoch&&m.valid.any().int64_value(&[])!=0);
        self.time(time)?;let seq=self.record(EventKind::CorrectionOpportunity{source,prior_action:action,prior_exact_loss:loss,prior_physical_policy_loss:grade,feedback_source:Some(feedback_source)});
        self.trial_output_origin=self.clocks.output_pairs;self.terminal_preference_anchors.clear();self.trial_start=Some((seq,[(Some(loss),1),(Some(grade),1)]));self.trial_correction=true;self.task_input=Some(source);self.task_input_received=received;self.correction_feedback_source=Some(feedback_source);self.correction_feedback_received=false;self.motor_cv_scope=cv_scope;
        // The old teacher's Arc remains attached to its original immutable
        // receipts. New actual observations should use the newly available
        // physical output start, not incorrectly rehearse the old sent phase.
        // This is only an external training reference: it enters no brain H.
        if let Some(old)=self.sources.get(&source).and_then(|s|s.echo_teacher.clone()){
            let codec=self.model.codec()?;if codec.version==old.version{
                let output_offset=self.clocks.output_pairs;let output_angles=snapshot(&codec.angles(old.input_angles.size()[0] as usize,output_offset)?);let delta=&output_angles-&old.input_angles;
                let remaining=old.remaining.borrow().clone();let count=remaining.values().filter(|r|r.len()==1).count();
                let binding=Arc::new(EchoTeacher{owners:old.owners.clone(),source,input_offset:old.input_offset,output_offset,version:old.version,delta,input_angles:snapshot(&old.input_angles),output_angles,amplitude:snapshot(&old.amplitude),grouping:old.grouping,remaining:std::cell::RefCell::new(remaining),codec:codec.snapshot(),radius:old.radius,expected_digest:old.expected_digest.clone(),forecast_elapsed:None,boundary:std::cell::Cell::new(old.boundary.get()),complete:std::cell::Cell::new(false),wire:vec![],legacy:None,prior_measures:BTreeMap::new()});
                self.sources.get_mut(&source).unwrap().echo_teacher=Some(binding);
                self.record(EventKind::CorrectionObservationPhase{source,output_offset,previously_unique_pairs:count});
            }
        }
        Ok(())
    }
    /// An explicit new external response opportunity, not a semantic label.
    /// Bind only the source the external caller actually presented for this
    /// opportunity. Generic unsolicited sources do not impose this dependency.
    pub fn publish_task_input(&mut self,source:&RawSource,time:f64)->R<Id>{
        if self.trial_start.is_none()||self.task_input.is_some(){return Err("new task input requires an explicit fresh task opportunity".into());}
        let id=self.publish_available(source,time,None)?;self.task_input=Some(id);self.task_input_received=false;Ok(id)
    }
    pub(crate) fn publish_task_input_cached(&mut self,source:&RawSource,time:f64,encoder:&mut crate::physical_cache::CachedEncoder)->R<Id>{
        if self.trial_start.is_none()||self.task_input.is_some(){return Err("new task input requires an explicit fresh task opportunity".into());}
        let id=self.publish_available_inner(source,time,None,Some(encoder))?;self.task_input=Some(id);self.task_input_received=false;Ok(id)
    }
    fn pending_initial_task_evidence(&self)->Option<(Id,Id)>{
        if self.model.operator_version>=19{return None}
        let looking=self.looking.as_ref()?;
        // A listener reply is a separate causal source of this new optional
        // response, not a second original stimulus. Only when the eye has
        // already chosen its first actual acquisition do we hold a NEW
        // physical action until that acquisition arrives. No global reading
        // requirement, no forced source choice, and no invalidation of
        // already committed wire or a prior actual autonomous terminal.
        if self.trial_correction&&!self.correction_feedback_received&&self.correction_feedback_source==Some(looking.source)&&!self.wire_open(){return Some((looking.source,looking.id));}
        if self.task_input_received{return None;}let source=self.task_input?;
        (looking.source==source).then_some((source,looking.id))
    }
    pub fn terminal_action(&self)->Option<Id>{self.terminal}
    pub fn pending_action(&self)->Option<Id> { self.proposal.as_ref().map(|p|p.action) }
    pub fn committed_action(&self)->Option<Id> { self.committed.as_ref().map(|p|p.proposal.action) }
    pub fn look_pending(&self)->Option<Id> { self.looking.as_ref().map(|p|p.id) }
    pub fn sent(&self)->Vec<SentView> { self.sent_since(0) }
    /// External listener's actual comparator receipt. It is post-action
    /// supervision only, never an observation or a write into H.
    /// Actual listener's already scored total output extent. This method is
    /// called only after the external comparison, and stores scalar learning
    /// facts; it neither changes the working state nor chooses future actions.
    pub fn bind_actual_echo_extent(&mut self,index:usize,output_start:u64,actual_pairs:u64,target_pairs:u64,target_nbits:usize,grouping:usize,version:u64,time:f64)->R<()>{
        if self.model.operator_version<20{return Ok(())}
        if target_pairs==0||target_nbits==0||target_nbits%8!=0||grouping==0||physical_len(target_nbits,grouping)? as u64!=target_pairs{return Err("invalid factual external echo extent".into())}
        if output_start!=self.trial_output_origin||self.clocks.output_pairs.checked_sub(output_start)!=Some(actual_pairs){return Err("external echo extent differs from actual ACK history".into())}
        let o=self.outcomes.get(index).ok_or("actual extent missing scored outcome")?;
        if o.epoch!=self.epoch||o.physical_policy_loss.is_none()||o.extent.is_some(){return Err("actual extent requires unique current scored response".into())}
        let action=o.action;let outcome_seq=o.event_seq;
        let allowed=o.credit_receipts.iter().map(|x|x.decision_id).collect::<BTreeSet<_>>();
        let decision_set=self.replay_ops.iter().filter_map(|op|match op{ReplayOp::Terminal{decision,sampled:true,..} if allowed.contains(decision)=>Some(*decision),_=>None}).collect::<BTreeSet<_>>();
        let mut terminal=Vec::with_capacity(decision_set.len());
        for credit in self.credits.iter().filter(|c|decision_set.contains(&c.decision_id)){
            let seq=credit.event_seq;if seq>=outcome_seq{return Err("external length receipt precedes terminal decision".into())}
            let event=self.events.get(seq.checked_sub(self.event_base).ok_or("terminal extent event retired")? as usize).filter(|e|e.seq==seq).ok_or("terminal extent missing causal event")?;
            let delivered=event.clock.output_pairs.checked_sub(output_start).ok_or("terminal predates this real response")?;
            if delivered>actual_pairs{return Err("terminal extent exceeds factual closed ACK".into())}
            // e(m)=|m−N|/(max(m,N)+1), exact unit-pair increment.
            // Positive => stop reduces known extent error; negative =>
            // continuation towards still missing output. No forced stop,
            // no claim that the content is right or a future pair exists.
            let n=target_pairs as f64;let m=delivered as f64;
            let delta=if delivered<target_pairs{-1./(n+1.)}else{(n+1.)/((m+1.)*(m+2.))};
            terminal.push(EchoExtentTerminal{decision:credit.decision_id,decision_seq:seq,delivered,delta});
        }
        if terminal.len()!=decision_set.len(){return Err("actual terminal extent support incomplete".into())}
        self.time(time)?;
        self.record(EventKind::ActualEchoExtentFeedback{action,outcome_seq,output_start,actual_pairs,target_pairs,target_nbits,version,terminal:terminal.iter().map(|r|(r.decision,r.delivered,r.delta)).collect()});
        self.outcomes[index].extent=Some(EchoExtentFact{output_start,actual_pairs,target_pairs,target_nbits,version,terminal});
        Ok(())
    }
    pub fn bind_actual_listener_wire_feedback(&mut self,final_action:Id,output_start:u64,version:u64,residual:&[f64],time:f64)->R<()>{
        if self.model.operator_version<20{return Ok(())}
        if residual.is_empty(){return Ok(())}if residual.len()%2!=0||residual.iter().any(|r|!r.is_finite()){return Err("invalid actual listener physical residual".into())}
        let o=self.outcomes.iter().find(|o|o.action==final_action&&o.epoch==self.epoch&&o.physical_policy_loss.is_some()).ok_or("actual listener residual requires genuine scored response")?;
        let outcome_seq=o.event_seq;
        let actual_ids=self.events.iter().rev().find_map(|ev|match &ev.kind{EventKind::TaskResolved{final_action:a,actual_ids} if *a==final_action=>Some(actual_ids.iter().copied().collect::<BTreeSet<_>>()),_=>None}).ok_or("actual listener residual requires closed real response")?;
        if !self.closed_actual_ids.contains(&final_action){return Err("actual listener receipt before task closure".into())}
        if self.replay_ops.iter().any(|op|matches!(op,ReplayOp::ListenerWireFeedback{final_action:a,..} if *a==final_action)){return Err("duplicate actual listener receipt".into())}
        let coverage=listener_wire_coverage(&self.replay_ops);let mut next=output_start;let mut pos=0usize;let mut jobs=Vec::new();
        let matched=residual.len()/2;
        for sent in self.sent.iter().filter(|s|actual_ids.contains(&s.action)){
            if pos==matched{break}
            if sent.offset!=next||sent.version!=version{return Err("actual listener receipt ACK offset/version mismatch".into())}
            let n=(sent.carrier.size()[0] as usize).min(matched-pos);
            if n==0{continue}
            let origin=self.origins.get(&sent.action).ok_or("actual listener ACK lacks originating physical proposal")?;
            let local=sent.offset.checked_sub(origin.drive.pair_offset as u64).ok_or("actual listener ACK before sampled proposal")? as usize;
            if local+n>origin.drive.length/2{return Err("actual listener ACK beyond proposed physical extent".into())}
            let actual=sent.carrier.narrow(0,0,n as i64);
            let sampled=self.replay_ops.iter().any(|op|matches!(op,ReplayOp::Proposal{action,sampled:true,..} if *action==sent.action));
            let expected=origin.drive.wave.reshape([-1]).narrow(0,(2*local) as i64,(2*n) as i64).reshape([n as i64,2]);
            if sampled&&origin.drive.raw.is_some()&&origin.drive.noise.is_some()&&actual.equal(&expected){
                for j in 0..n as u64{if coverage.contains(&(sent.action,sent.offset+j,version)){return Err("duplicate actual listener ACK coordinate".into())}}
                let values=residual[2*pos..2*(pos+n)].to_vec();
                let r=Tensor::from_slice(&values).to_device(actual.device()).reshape([n as i64,2]);
                jobs.push((sent.action,sent.offset,snapshot(&actual),r,values));
            }
            next+=n as u64;pos+=n;
        }
        if pos!=matched{return Err("actual listener receipt includes unacknowledged physical pairs".into())}
        self.time(time)?;
        for (action,offset,actual,r,values) in jobs{let pairs=values.len()/2;let residual_square_sum=values.iter().map(|v|v*v).sum::<f64>();if !residual_square_sum.is_finite(){return Err("nonfinite actual listener residual norm".into())}
            self.record(EventKind::ActualListenerWireFeedback{final_action,outcome_seq,action,offset,version,pairs,signed_residual:values,residual_square_sum});
            self.replay_ops.push(ReplayOp::ListenerWireFeedback{epoch:self.epoch,final_action,outcome_seq,action,offset,version,residual:r,actual});
        }Ok(())
    }
    pub fn sent_since(&self,offset:u64)->Vec<SentView>{self.sent.iter().skip_while(|x|x.offset+x.carrier.size()[0] as u64<=offset).map(|x|{let skip=offset.saturating_sub(x.offset).min(x.carrier.size()[0] as u64);SentView{action:x.action,offset:x.offset+skip,version:x.version,carrier:snapshot(&x.carrier.narrow(0,skip as i64,x.carrier.size()[0]-skip as i64))}}).collect()}

    /// External data is made physically available, without updating H. A new
    /// source can arrive during sensing, thought, or an outstanding emission.
    pub fn publish_available(&mut self,source:&RawSource,time:f64,cause:Option<Id>)->R<Id> {self.publish_available_inner(source,time,cause,None)}
    fn publish_available_inner(&mut self,source:&RawSource,time:f64,cause:Option<Id>,encoder:Option<&mut crate::physical_cache::CachedEncoder>)->R<Id> {
        if let Some(a)=cause { if !self.actuals.contains_key(&a)&&!self.closed_actual_ids.contains(&a) {return Err("feedback must refer to an actual sent action or actual abstention".into());} }
        self.time(time)?;
        let pair_offset=self.next_input_pair;let (block,dictionary_cached)=if let Some(encoder)=encoder{encoder.encode(source,pair_offset)?}else{(self.model.codec()?.encode(source,pair_offset)?,false)};
        let pairs=block.pair_count();
        let packet=PhysicalPacket::new_ended(block)?;
        self.next_input_pair=self.next_input_pair.checked_add(pairs as u64).ok_or("input position overflow")?;
        let id=self.id()?;
        // A full predicted block is valid for a later real complete-block
        // response, not for feedback caused by only its partially sent prefix.
        let forecast_cause=cause.filter(|id|self.actuals.get(id).is_some_and(|a|a.complete&&!a.interrupted));
        self.sources.insert(id,Source{evidence:None,packet,arrival:time,cause,forecast_cause,demonstration:None,teacher_original:None,wire_teacher:Vec::new(),echo_teacher:None,visited:BTreeSet::new(),constraints:BTreeMap::new(),information_sum:0.,information_version:None,acquisition_sum:0.,acquisition_count:0,cost:0.,raw:Some(source.clone()),dictionary_cached,pair_offset,epoch:self.epoch});
        let seq=self.record(EventKind::Available{source:id,pairs,cause});
        if cause.is_none()&&self.trial_start.is_none(){let baselines=self.policy_baselines();self.trial_start=Some((seq,baselines));self.trial_correction=false;self.risk_slot_bound=None;self.trial_output_origin=self.clocks.output_pairs;self.terminal_preference_anchors.clear();}
        Ok(id)
    }
    /// For a real external physical device already using the declared codec,
    /// the source is the immutable received physical block, not decoded text.
    pub fn publish_physical(&mut self,block:PhysicalBlock,time:f64,cause:Option<Id>)->R<Id> {
        if let Some(a)=cause {if !self.actuals.contains_key(&a)&&!self.closed_actual_ids.contains(&a){return Err("feedback action has not happened".into());}}
        self.time(time)?;let pairs=block.pair_count();let pair_offset=block.pair_offset;
        let packet=PhysicalPacket::new(block)?;let id=self.id()?;
        let forecast_cause=cause.filter(|id|self.actuals.get(id).is_some_and(|a|a.complete&&!a.interrupted));
        self.sources.insert(id,Source{evidence:None,packet,arrival:time,cause,forecast_cause,demonstration:None,teacher_original:None,wire_teacher:Vec::new(),echo_teacher:None,visited:BTreeSet::new(),constraints:BTreeMap::new(),information_sum:0.,information_version:None,acquisition_sum:0.,acquisition_count:0,cost:0.,raw:None,dictionary_cached:false,pair_offset,epoch:self.epoch});
        let seq=self.record(EventKind::Available{source:id,pairs,cause});
        if cause.is_none()&&self.trial_start.is_none(){let baselines=self.policy_baselines();self.trial_start=Some((seq,baselines));self.trial_correction=false;self.risk_slot_bound=None;self.trial_output_origin=self.clocks.output_pairs;self.terminal_preference_anchors.clear();}
        Ok(id)
    }
    pub fn arrive_feedback(&mut self,action:Id,source:&RawSource,time:f64)->R<Id> { self.publish_available(source,time,Some(action)) }
    /// A genuine externally supplied example after an independent attempt and
    /// its real reported outcome. It is simply a real available physical source.
    /// Direct carrier teaching is enabled only when the original task source
    /// was actually acquired before that action; still requires later actual
    /// selected demonstration measurements. No hidden expected text enters H.
    pub fn publish_demonstration(&mut self,action:Id,original_source:Id,example:&RawSource,time:f64)->R<Id>{
        if !self.actuals.contains_key(&action)||!self.outcomes.iter().any(|x|x.action==action){return Err("demonstration requires independent actual attempt and real outcome first".into());}
        let final_pred=self.predictions.get(&action).ok_or("missing actual prior physical intent")?;
        let actual_ids=self.events.iter().rev().find_map(|e|match &e.kind{EventKind::TaskResolved{final_action,actual_ids} if *final_action==action=>Some(actual_ids.clone()),_=>None}).unwrap_or_else(||vec![action]);
        let first=self.sent.iter().filter(|s|actual_ids.contains(&s.action)).min_by_key(|s|s.offset);
        // A whole expression begins at the first actual transmitted pair,
        // not at the last terminal/silence/new block proposal's offset.
        let pair_offset=first.map_or(final_pred.drive_pair_offset,|s|s.offset);
        let first_action=first.map_or(action,|s|s.action);
        let seen_before=|a:Id|self.predictions.get(&a).is_some_and(|p|self.measurements.iter().any(|m|m.source==original_source&&m.measured_seq<p.seq&&m.valid.any().int64_value(&[])!=0));
        let eligible=seen_before(first_action)&&self.predictions.get(&first_action).is_some_and(|p|p.drive_pair_offset==pair_offset);
        let mut wire_teacher=Vec::new();
        for sent in self.sent.iter().filter(|s|actual_ids.contains(&s.action)){
            let Some(origin)=self.origins.get(&sent.action)else{continue};
            let Some(local)=sent.offset.checked_sub(origin.drive.pair_offset as u64)else{continue};
            let count=sent.carrier.size()[0] as usize;let start=2*local as usize;
            if start+2*count>origin.drive.length{continue}
            let expected=origin.drive.wave.reshape([-1]).narrow(0,start as i64,(2*count) as i64).reshape([-1,2]);
            // Directional external feedback is grounded in exact ACK. An
            // altered carrier is not the originally sampled action.
            if !sent.carrier.equal(&expected){continue}
            wire_teacher.push(WireTeacher{action:sent.action,offset:sent.offset,version:sent.version,carrier:snapshot(&sent.carrier),trainable:seen_before(sent.action)&&origin.drive.noise.is_some()});
        }
        let original_pairs=self.sources.get(&original_source).map_or(0,|s|s.packet.pair_count());
        self.time(time)?;let codec=self.model.codec()?;
        // Verified teacher presents the same physical output origin; only
        // later actually sampled coordinates are supervision, never hidden bits.
        let block=codec.encode(example,pair_offset)?;let pairs=block.pair_count();
        let packet=PhysicalPacket::new_ended(block)?;let id=self.id()?;
        self.sources.insert(id,Source{evidence:None,packet,arrival:time,cause:Some(action),forecast_cause:None,demonstration:eligible.then_some(first_action),teacher_original:if eligible{None}else{Some((original_source,original_pairs))},wire_teacher,echo_teacher:None,visited:BTreeSet::new(),constraints:BTreeMap::new(),information_sum:0.,information_version:None,acquisition_sum:0.,acquisition_count:0,cost:0.,raw:Some(example.clone()),dictionary_cached:false,pair_offset,epoch:self.epoch});
        self.record(EventKind::Available{source:id,pairs,cause:Some(action)});
        self.record(EventKind::DemonstrationAvailable{source:id,action:first_action,original_source,aligned_for_learning:eligible});Ok(id)
    }
    /// The external echo environment has independently verified that the
    /// exact presented source is the whole demonstrated expression, and has
    /// already durably recorded this real attempt/result. No raw source value
    /// is read here. The only training references are actual measurement IDs.
    pub fn bind_acquired_echo_teacher(&mut self,source:Id,final_action:Option<Id>,output_offset:u64,time:f64)->R<bool>{self.bind_echo_teacher_scoped(source,final_action,output_offset,time,false)}
    pub fn bind_acquired_echo_correction_teacher(&mut self,source:Id,final_action:Id,output_offset:u64,time:f64)->R<bool>{self.bind_echo_teacher_scoped(source,Some(final_action),output_offset,time,true)}
    fn bind_echo_teacher_scoped(&mut self,source:Id,final_action:Option<Id>,output_offset:u64,time:f64,correction:bool)->R<bool>{
        if !final_action.is_some_and(|id|self.outcomes.iter().any(|o|o.action==id)&&self.events.iter().any(|e|matches!(&e.kind,EventKind::TaskResolved{final_action,..} if *final_action==id))){return Ok(false);}
        let Some(src)=self.sources.get(&source)else{return Ok(false)};if correction{
            if !self.outcomes.iter().any(|o|Some(o.action)==final_action&&o.correction&&o.task_source==Some(source)&&o.epoch==self.epoch){return Err("correction teacher requires genuine same-source correction result".into())}
            if self.events.iter().any(|ev|matches!(&ev.kind,EventKind::CorrectionTeacherBound{source:s,final_action:a,..} if *s==source&&Some(*a)==final_action)){return Err("correction teacher already bound".into())}
        }else if src.echo_teacher.is_some(){return Err("echo source already bound".into());}
        let input_offset=src.pair_offset;let n=src.packet.pair_count();let codec=self.model.codec()?;let expected_digest=src.raw.as_ref().filter(|raw|raw.format==SourceFormat::Utf8).map(|raw|Sha256::digest(&raw.data).to_vec());
        // The position change is pure phase only for the same physical codec.
        // Otherwise the separately observed original teacher route is needed.
        if n==0||src.packet.block_extents().iter().any(|b|b.2!=codec.version){return Ok(false);}
        let actual_ids=final_action.map(|action|self.events.iter().rev().find_map(|v|match &v.kind{EventKind::TaskResolved{final_action,actual_ids} if *final_action==action=>Some(actual_ids.clone()),_=>None}).unwrap_or_else(||vec![action])).unwrap_or_default();
        let first=self.sent.iter().filter(|s|actual_ids.contains(&s.action)).min_by_key(|s|s.offset);if first.is_some_and(|s|s.offset!=output_offset){return Ok(false);}
        let first_action=first.map(|s|s.action).or(final_action);
                let h_received=self.events.iter().filter_map(|ev|match &ev.kind{EventKind::SensorBrainReceived{decision,source:s,state_fault:None,..} if *s==source=>Some((*decision,ev.seq)),_=>None}).collect::<BTreeMap<_,_>>();
        let legacy_receipt=!self.causal_event_frontier;let h_seq=|m:&ObservationTrace|h_received.get(&m.decision).copied().or_else(||legacy_receipt.then_some(m.measured_seq));
        let seen_before=|a:Id|self.predictions.get(&a).is_some_and(|p|self.measurements.iter().any(|m|m.source==source&&h_seq(m).is_some_and(|seq|seq<p.seq)&&m.valid.any().int64_value(&[])!=0));
        let legacy=first_action.filter(|&a|seen_before(a)&&self.predictions.get(&a).is_some_and(|p|p.drive_pair_offset==output_offset));
        let mut wire=Vec::new();for sent in self.sent.iter().filter(|s|actual_ids.contains(&s.action)&&s.version==codec.version){
            let Some(origin)=self.origins.get(&sent.action)else{continue};let Some(local)=sent.offset.checked_sub(origin.drive.pair_offset as u64)else{continue};let count=sent.carrier.size()[0] as usize;let start=2*local as usize;
            if start+2*count>origin.drive.length{continue}let expected=origin.drive.wave.reshape([-1]).narrow(0,start as i64,(2*count) as i64).reshape([-1,2]);if !sent.carrier.equal(&expected){continue}
            wire.push(WireTeacher{action:sent.action,offset:sent.offset,version:sent.version,carrier:snapshot(&sent.carrier),trainable:seen_before(sent.action)&&origin.drive.noise.is_some()});
        }
        let prior_measures=actual_ids.iter().filter_map(|&action|self.predictions.get(&action).map(|p|(action,self.measurements.iter().filter(|m|m.source==source&&h_seq(m).is_some_and(|seq|seq<p.seq)).map(|m|m.decision).collect::<BTreeSet<_>>()))).collect::<BTreeMap<_,_>>();
        let forecast_elapsed=first_action.and_then(|id|self.origins.get(&id)).map(|x|x.elapsed);let amplitude=snapshot(&codec.amplitude());let radius=amplitude.double_value(&[])*(1./(codec.q()-1) as f64-8e-6)/std::f64::consts::SQRT_2;let input_angles=snapshot(&codec.angles(n,input_offset)?);let output_angles=snapshot(&codec.angles(n,output_offset)?);let delta=&output_angles-&input_angles;let binding=Arc::new(EchoTeacher{owners:src.echo_teacher.as_ref().map(|e|e.owners.clone()).unwrap_or_default(),source,input_offset,output_offset,version:codec.version,delta,input_angles,output_angles,amplitude,grouping:codec.m,remaining:std::cell::RefCell::new(BTreeMap::new()),codec:codec.snapshot(),radius,expected_digest,forecast_elapsed,boundary:std::cell::Cell::new(None),complete:std::cell::Cell::new(false),wire,legacy,prior_measures});
        self.time(time)?;
        let first_effect=actual_ids.iter().filter_map(|id|self.actuals.get(id)).map(|a|a.first_seq).min().unwrap_or(0);let ids=self.measurements.iter().filter(|m|m.source==source&&m.epoch==self.epoch).map(|m|(m.decision,m.measured_seq<first_effect)).collect::<BTreeMap<_,_>>();
        let received=&h_received;
        let proof_times=self.measurements.iter().filter(|m|m.source==source&&m.epoch==self.epoch).filter_map(|m|{
            received.get(&m.decision).copied().or_else(||(!self.causal_event_frontier).then_some(m.measured_seq)).map(|seq|(m.decision,seq))
        }).collect::<BTreeMap<_,_>>();
        let mut past=Vec::new();let mut relative_events=Vec::new();let mut gains=Vec::new();let mut new_certificates=BTreeMap::new();let mut snapshots=Vec::new();let mut available_sets:BTreeMap<usize,AcquiredSubset>=BTreeMap::new();let mut available_edges=BTreeMap::new();let mut proof_ids=BTreeSet::new();for op in &mut self.replay_ops{if let ReplayOp::SensorComplete{decision,measurement,echo_teacher,relative_teacher,acquired_subsets,verified_teacher,..}=op{if ids.contains_key(decision)&&proof_times.contains_key(decision){
            // This is a supervised target attachment only, not a change of
            // any real prior operation or the input passed to its state.
            let(certified,subsets,contradictions)=certify_echo_pairs(&binding,measurement)?;register_echo_boundaries(&self.model,&binding,*decision,measurement)?;
                        new_certificates.insert(*decision,certified.clone());
            for subset in &subsets{available_sets.insert(subset.local,subset.clone());}
            for &(i,go) in &visible_boundaries(&self.model,measurement,binding.output_offset,acquired_slots(1,measurement,binding.output_offset).unwrap_or(1))?{
                if let Some(old)=available_edges.insert(i,go){if old!=go{return Err("contradictory received joint boundary".into())}}
            }
            proof_ids.insert(*decision);
            snapshots.push((proof_times[decision],*decision,available_sets.values().cloned().collect::<Vec<_>>(),available_edges.iter().map(|(&i,&go)|(i,go)).collect::<Vec<_>>(),proof_ids.iter().copied().collect::<Vec<_>>()));
            if correction{
                // Reconstruct only the actual measured prefix/boundary in the
                // independent new output phase. No old proof or state change.
                match complete_verified_echo(&binding,measurement,ids[decision]){Ok(Some(w))=>relative_events.push(EventKind::CorrectionPhysicalProof{source,decision:*decision,version:binding.version,pairs:w.block.pair_count(),nbits:w.block.nbits,pre_action_evidence:w.pre_action_evidence}),Ok(None)=>{},Err(reason)=>relative_events.push(EventKind::VerifiedExternalEchoRejected{source,decision:*decision,reason})}
            }else{
                *echo_teacher=Some((binding.clone(),false));if let Some(ev)=relative_evidence_event(&binding,*decision,&certified,contradictions){relative_events.push(ev);}if let Some(ev)=subset_evidence_event(&binding,*decision,&subsets){relative_events.push(ev);}*relative_teacher=certified;*acquired_subsets=subsets;let verified=match complete_verified_echo(&binding,measurement,ids[decision]){Ok(w)=>w,Err(reason)=>{relative_events.push(EventKind::VerifiedExternalEchoRejected{source,decision:*decision,reason});None}};if let Some(w)=verified.as_ref(){relative_events.push(external_echo_event(&binding,*decision,w));}gains.push((*decision,acquired_subsets.clone(),verified.clone()));*verified_teacher=verified;
            }
            past.push((*decision,snapshot_measurement(measurement)));
        }}}
        // Exact first real action begins the echo. The independently
        // acquired prefix fixes only the facts actually known at its proposal.
        // Later certificates can verify success, not create earlier knowledge.
        if let Some(a)=first_action{
            if let (Some(p),Some(origin))=(self.predictions.get(&a),self.origins.get(&a)){
                if origin.drive.pair_offset as u64==output_offset{
                    let seqs=self.measurements.iter().filter(|m|m.source==source&&h_seq(m).is_some_and(|seq|seq<p.seq)).map(|m|m.decision).collect::<BTreeSet<_>>();
                    let mut prior=BTreeSet::new();let mut edges=BTreeMap::new();
                    for op in &self.replay_ops{if let ReplayOp::SensorComplete{decision,measurement,relative_teacher,..}=op{if seqs.contains(decision){
                        if correction{if let Some(cert)=new_certificates.get(decision){prior.extend(cert.iter().map(|c|c.local));}}else{prior.extend(relative_teacher.iter().map(|c|c.local));}
                        let slots=((output_offset as usize%DEVICE_PAIRS+n+DEVICE_PAIRS-1)/DEVICE_PAIRS).max(origin.drive.slots);
                        for (i,go) in visible_boundaries(&self.model,measurement,output_offset,slots)?{edges.insert(i,go);}
                    }}}
                    let boundaries=edges.into_iter().collect::<Vec<_>>();
                    let success=actual_ids.len()==1&&final_action==Some(a)&&origin.drive.ended&&origin.drive.length==2*n&&self.outcomes.iter().any(|o|o.action==a&&o.epoch==self.epoch&&o.loss==0.&&o.matched_complete_prediction)
                        &&self.events.iter().any(|ev|matches!(&ev.kind,EventKind::PortResult{action,valid:true,stream_end:true} if *action==a));
                    for op in &mut self.replay_ops{if let ReplayOp::PortGeometryFeedback{action,teacher,..}=op{if *action==a{if correction&&teacher.is_some(){return Err("correction output binding already present".into())}*teacher=Some(PortTeacher{binding:binding.clone(),prior:prior.clone(),boundaries:boundaries.clone(),success});}}}
                }
            }
        }
        // A real fact is acquired once. Conditional training may reuse that
        // fact in another genuinely occurring response H(t). Each response
        // contributes at most one complete joint likelihood; never combine
        // coordinates predicted at different H(t) into one probability.
        let mut proposals=actual_ids.iter().filter_map(|id|{
            let p=self.predictions.get(id)?;let origin=self.origins.get(id)?;let actual=self.actuals.get(id)?;
            if origin.drive.pair_offset as u64!=output_offset||!self.replay_ops.iter().any(|op|matches!(op,ReplayOp::Proposal{action,..} if action==id)){return None}
            Some((*id,p.seq,actual.nonintervention))
        }).collect::<Vec<_>>();proposals.sort_by_key(|x|x.1);
        snapshots.sort_by_key(|x|x.0);
        let withdrawn=binding.owners.borrow().withdrawn.clone();
        for (_,_,sets,_,_) in &mut snapshots{sets.retain(|s|!withdrawn.contains(&s.local));}
        let q=1usize<<binding.grouping;
        let full=|sets:&[AcquiredSubset],edges:&[(usize,bool)]|->bool{
            if let Some(&(end,false))=edges.last(){let extent=(8*end+2*binding.grouping-1)/(2*binding.grouping);
                sets.len()==extent&&sets.iter().enumerate().all(|(i,s)|s.local==i&&s.members.len()==1)&&edges.len()==end&&edges.iter().enumerate().all(|(i,e)|e.0==i+1&&e.1==(i+1<end))
            }else{false}
        };
        // Fixed condition-only order: select the first actual response
        // proposal with full support, otherwise the latest actual proposal
        // having any support. No ranking by its sampled output or result.
        let mut selected=None;
        for (action,pseq,nonintervention) in proposals{
            if let Some((_,_,sets,edges,proofs))=snapshots.iter().rev().find(|x|x.0<pseq){
                if sets.is_empty()&&edges.is_empty(){continue}
                let complete=full(sets,edges);
                selected=Some((action,pseq,nonintervention,false,complete,sets.clone(),edges.clone(),proofs.clone()));
                if complete{break}
            }
        }
        if !selected.as_ref().is_some_and(|x|x.4){
            // Prefer the first real acquired complete H if no complete
            // actual proposal exists. Only when no real proposal has any
            // support use a partial actual acquired H in this response.
            let start=if correction{self.events.iter().rev().find_map(|ev|matches!(&ev.kind,EventKind::CorrectionOpportunity{source:s,..} if *s==source).then_some(ev.seq)).unwrap_or(u64::MAX)}else{0};
            let fallback=snapshots.iter().find(|x|x.0>start&&full(&x.2,&x.3)).or_else(||if selected.is_none(){snapshots.iter().rev().find(|x|x.0>start&&(!x.2.is_empty()||!x.3.is_empty()))}else{None});
            if let Some((seq,decision,sets,edges,proofs))=fallback{
                selected=Some((*decision,*seq,false,true,full(sets,edges),sets.clone(),edges.clone(),proofs.clone()));
            }
        }
        if let Some((action,proposal_seq,nonintervention,scratch,complete,subsets,boundaries,proof_decisions))=selected{
            let certified=subsets.iter().filter_map(|s|if s.members.len()==1{let k=s.members[0];let f=|x:usize|2.*x as f64/(q-1) as f64-1.;Some(CertifiedPair{local:s.local,value:[f(k/q),f(k%q)],grid:[(k/q) as i64,(k%q) as i64]})}else{None}).collect::<Vec<_>>();
            let opportunity=final_action.ok_or("joint certificate missing genuine response")?;
            let support=proof_decisions.iter().copied().filter(|id|proof_times.get(id).is_some_and(|seq|if scratch{*seq<=proposal_seq}else{*seq<proposal_seq})).collect::<BTreeSet<_>>();
            if support.len()!=proof_decisions.len(){return Err("same-H direct projection claims unreceived future information".into())}
            let direct=same_h_projection(&binding,&past,&support,&withdrawn)?;
            if let Some(p)=&direct{self.record(EventKind::ActualEchoProjectionOwner{source,action,opportunity,proposal_seq,scratch,decisions:p.owners.clone(),observed_pairs:p.local.len(),effective_rank:p.rank,version:binding.version});}
            // A genuine post-response listener has also supplied the actual
            // desired byte length. Use it once at this same causal H, even
            // if the eye only resolved part of the physical source. Never
            // relabel this as a complete sensory certificate.
            let external_boundaries=if let Some(e)=self.outcomes.iter().find(|o|o.action==opportunity&&o.epoch==self.epoch).and_then(|o|o.extent.as_ref()){
                if e.output_start!=output_offset||e.version!=binding.version||physical_len(e.target_nbits,binding.grouping)? as u64!=e.target_pairs{return Err("actual listener target and acquired echo extent disagree".into())}
                let n=e.target_nbits/8;(1..=n).map(|i|(i,i<n)).collect::<Vec<_>>()
            }else{Vec::new()};
            joint_verified_boundaries(&boundaries,&external_boundaries)?;
            if !external_boundaries.is_empty(){self.record(EventKind::ActualEchoExtentBoundaryOwner{action,opportunity,output_start:output_offset,target_nbits:8*external_boundaries.len(),version:binding.version,boundaries:external_boundaries.iter().map(|x|x.0).collect()});}
            self.record(EventKind::ActualProposalCertificateOwner{source,action,proposal_seq,nonintervention,local_pairs:subsets.iter().map(|p|p.local).collect(),boundaries:boundaries.iter().map(|x|x.0).collect(),proof_decisions,opportunity,correction,complete,scratch,version:binding.version,subset_sizes:subsets.iter().map(|p|p.members.len()).collect()});
            if scratch{
                let op=self.replay_ops.iter_mut().find(|op|matches!(op,ReplayOp::SensorComplete{decision,..} if *decision==action)).ok_or("joint scratch missing actual acquired state")?;
                if let ReplayOp::SensorComplete{joint_scratch,..}=op{joint_scratch.push(JointCertificateProof{binding:binding.clone(),subsets,certified,boundaries,external_boundaries,direct});}
            }else{
                self.replay_ops.push(ReplayOp::ProposalCertificateFeedback{epoch:self.epoch,action,binding:binding.clone(),certified,subsets,boundaries,external_boundaries,direct});
            }
        }
        for (decision,subsets,full) in gains{if (!subsets.is_empty()||full.is_some())&&self.measurements.iter().any(|m|m.decision==decision&&m.epoch==self.epoch&&m.prediction_epoch==self.epoch){self.pending_expression_credit.push(PendingExpressionCredit{decision,epoch:self.epoch,binding:binding.clone(),subsets,full});}}

        if !correction{self.sources.get_mut(&source).unwrap().echo_teacher=Some(binding.clone());}else{self.record(EventKind::CorrectionTeacherBound{source,final_action:final_action.ok_or("missing actual correction final action")?,output_offset});}
        self.record(EventKind::EchoTeacherBound{source,input_offset,output_offset,prior_measurements:past.len(),wire_fragments:binding.wire.len()});
        for ev in relative_events{self.record(ev);}for (decision,measurement) in past{for ev in echo_actual_events(source,decision,&binding,&measurement)?{self.record(ev);}self.replay_ops.push(ReplayOp::EchoWireFeedback{decision,measurement,binding:binding.clone(),append:correction});}
        Ok(true)
    }
    /// The real environment can withdraw a source only when it is no longer
    /// available. The model is not secretly allowed to recover retired data.
    pub fn retire_source(&mut self,source:Id,time:f64)->R<()> {
        self.time(time)?;if self.looking.as_ref().is_some_and(|l|l.source==source){return Err("cannot withdraw a sensor request without explicit cancellation".into());}
        self.sources.remove(&source).ok_or("source is not physically available")?;self.record(EventKind::SourceRetired{source});Ok(())
    }

    /// Learned source selection based only on public physical availability.
    /// Deterministic scoring evaluates current LOOK vs wait; stochastic training
    /// samples the actual source choice and records the actual log conditional.
    fn select_source(&self,sample:bool)->R<Option<(Id,Tensor)>> {
        let mut ids=Vec::new();let mut metadata=Vec::new();
        for (&id,s) in &self.sources {
            let len=s.packet.pair_count();if len==0 {continue;}
            ids.push(id);metadata.push((len,source_information_rate(s,self.information_codec_version),s.cost,(self.clocks.external-s.arrival).max(0.),if s.cause.is_some(){1.}else{0.},s.evidence.as_ref()));
        }
        if ids.is_empty(){return Ok(None);}
        let logits=self.model.observation_source_scores(&self.working,&metadata)?;
        let (i,lp)=if sample {
            let dist=logits.log_softmax(0,Kind::Float);let i=dist.exp().multinomial(1,false).int64_value(&[0]) as usize;
            (i,dist.get(i as i64))
        }else{(logits.argmax(0,false).int64_value(&[]) as usize,logits.get(0)*0.)};
        Ok(Some((ids[i],lp)))
    }

    /// One real autonomous observation decision. This operation does not block
    /// until all observations finish or force expression to wait. Mode 1 means
    /// independent internal work; mode 2 means defer acquisition for now, not
    /// end the conversation or forbid another future observation.
    pub fn choose_observation(&mut self,time:f64,sample:bool)->R<Option<Id>> {self.choose_observation_budget(time,sample,f64::INFINITY)}
    fn choose_observation_budget(&mut self,time:f64,sample:bool,work_budget:f64)->R<Option<Id>> {
        self.time(time)?;
        if self.looking.is_some() {return Err("sensor is busy; thought/output remain independently available".into());}
        let Some((source,source_logp))=self.select_source(sample)? else {return Ok(None)};
        let available=self.available();
        let s=&self.sources[&source];let len=s.packet.pair_count();
        let mut control=self.model.observation_control_with_evidence(&self.working,len,source_information_rate(s,self.information_codec_version),s.cost,(self.clocks.external-s.arrival).max(0.),if s.cause.is_some(){1.}else{0.},s.evidence.as_ref(),sample)?;
        control.logp=&control.logp+source_logp;
        let (id,work)=self.finish_observation_choice(source,available,control,time,sample,work_budget,None,false)?;
        if let Some((duration,lp,origin))=work{self.think_inner(duration,lp,time,sample,origin).map(Some)}else{Ok(id)}
    }
    fn finish_observation_choice(&mut self,source:Id,available:Vec<Available>,control:Control,time:f64,sample:bool,work_budget:f64,predicted:Option<(Tensor,Option<(Id,u64,Tensor)>)>,defer_command:bool)->R<(Option<Id>,Option<(f64,Tensor,WorkPolicy)>)>{

        let metadata=available.iter().find(|x|x.id==source).ok_or("actual selected source disappeared")?;
        let latents=control.latent.as_ref().map(|l|[&l.extent,&l.resolution,&l.span,&l.phase].into_iter().map(|t|t.detach()).collect::<Vec<_>>()).unwrap_or_default();
        let event=EventKind::ObservationChoice{source,mode:control.mode,covered:metadata.covered,information_rate:metadata.information_rate,source_cost:self.causal_event_frontier.then_some(metadata.cost),age:metadata.age,relation:metadata.relation,center:control.center,radius:control.radius,precision:control.precision,duration:control.duration,sampled:sample,raw_latents:vec![]};
        if latents.is_empty(){self.record(event);}else{self.deferred_record(event,DeferredFields::Latents(latents))?;}
        let policy=ObservationPolicy{source,available,control:control.snapshot(),source_sampled:sample};
        match control.mode {
            0=>self.start_observation_inner(source,control,time,Some(policy),predicted,defer_command).map(|id|(Some(id),None)),
            1=>{if control.duration>work_budget {self.record(EventKind::Interrupted{action:None,reason:"chosen internal work exceeds actual resource".into()});Ok((None,None))}else{Ok((None,Some((control.duration,control.logp,WorkPolicy::Observation(policy))))) }},
            2=>{let id=self.id()?;let seq=self.record(EventKind::Wait{decision:id,source:Some(source)});self.credit(id,seq,control.logp);self.replay_ops.push(ReplayOp::ObservationWait{decision:id,policy});Ok((None,None))},
            _=>Err("unknown actual observation mode".into()),
        }
    }
    /// Only for a device's actual chosen physical control (also used by
    /// autonomous choose_observation). Starts a timed physical request, not a
    /// fabricated measurement. No source value is accessed until completion.
    pub fn start_observation(&mut self,source:Id,control:Control,time:f64,_sample:bool)->R<Id> {
        // Explicit physical mechanism fixture; if the caller supplied a real
        // sampled Control, retain the genuine latent density and metadata.
        let policy=if control.latent.is_some(){Some(ObservationPolicy{source,available:self.available(),control:control.snapshot(),source_sampled:false})}else{None};
        self.start_observation_inner(source,control,time,policy,None,false)
    }
    fn start_observation_inner(&mut self,source:Id,control:Control,time:f64,policy:Option<ObservationPolicy>,predicted:Option<(Tensor,Option<(Id,u64,Tensor)>)>,defer_command:bool)->R<Id> {
        self.time(time)?;
        if self.looking.is_some(){return Err("one physical sensor request already outstanding".into());}
        let s=self.sources.get(&source).ok_or("source not available yet")?;
        let source_len=s.packet.pair_count();let pair_offset=s.pair_offset;let cause=s.forecast_cause;let request_boundary=s.packet.available_boundary();
        if s.arrival>time||control.mode!=0||control.center>=s.packet.pair_count()||!control.duration.is_finite()||control.duration<=0.||!finite_time(control.precision){return Err("invalid actual sensor operation".into());}
        let teacher_meta=if let Some((original,total))=s.teacher_original{
            let covered=self.measurements.iter().filter(|m|m.source==original&&m.valid.any().int64_value(&[])!=0).flat_map(|m|m.info_seen.iter().copied()).collect::<BTreeSet<_>>().len().min(total);
            if covered>0 {
                let lo=control.center.saturating_sub(control.radius);let hi=control.center.saturating_add(control.radius).min(source_len-1);
                let novel=(lo..=hi).filter(|p|!s.visited.contains(p)).collect::<BTreeSet<_>>();
                if !novel.is_empty(){Some((original,total,covered,novel))}else{None}
            }else{None}
        }else{None};
        let teacher=teacher_meta.as_ref().map(|(_,_,_,m)|m.clone());
        let readout_service=0.; // only a legacy audit field; no fabricated service delay
        let ready=if self.causal_event_frontier{time}else{time+control.duration};if !ready.is_finite(){return Err("sensor time overflow".into());}
        let id=self.id()?;
        let seq=self.record(EventKind::ObserveRequested{decision:id,source,center:control.center,radius:control.radius,precision:control.precision,duration:control.duration});
        let (prediction,originating_forecast)=if let Some(v)=predicted{v}else{let prediction=self.model.predict_measurement_pairs(&self.working,&control,source_len,pair_offset)?;
        // The forecast state was computed before the actual originating
        // action. At the later selected measurement we merely query that
        // prior causal forecast on the *actually selected* physical geometry.
        // If its parameter epoch is obsolete, retain archival evidence but do
        // not fabricate a current-epoch prior prediction by reinterpreting it.
        let originating_forecast=if let Some(id)=cause {
            if let Some(p)=self.predictions.get(&id){Some((id,p.seq,self.model.predict_measurement_pairs(&p.forecast_state,&control,source_len,pair_offset)?))}else{None}
        }else{None};(prediction,originating_forecast)};
        self.credit(id,seq,control.logp.shallow_clone());self.replay_ops.push(ReplayOp::SensorRequest{decision:id,policy,control:control.snapshot(),source_len,pair_offset,cause,teacher:teacher.clone()});
        if let Some((original,total,covered,novel))=teacher_meta{self.record(EventKind::AcquiredTeacherRequest{decision:id,source,original_source:original,original_covered:covered,original_pairs:total,novel_requested:novel.len()});}
        let coordinates=if self.model.operator_version>=19{Some(self.model.sensor_command_coordinates(&self.working,&control,source_len,true)?)}else{None};
        self.looking=Some(Looking{command:coordinates.as_ref().map(Tensor::shallow_clone),request_len:source_len,request_boundary,readout_service,intrinsic_work:self.causal_event_frontier,teacher,request_state:snapshot(&self.working),prefix:None,prefix_len:self.replay_ops.len().saturating_sub(1),id,source,control,start:time,ready,prediction,prediction_seq:seq,prediction_epoch:self.epoch,originating_forecast});
        if self.causal_event_frontier{self.record(EventKind::SensorWorkRequested{decision:id,source,request_pairs:source_len,request_end:request_boundary.map(|b|b.end_pair)});}
        if let Some(c)=coordinates{if !(defer_command&&self.causal_event_frontier){self.record_sensor_command(id,source,true,"actual_request",c,defer_command)?;}}Ok(id)
    }
    fn record_sensor_command(&mut self,decision:Id,source:Id,open:bool,reason:&str,coordinates:Tensor,defer:bool)->R<()>{
        let coordinates=snapshot(&coordinates);
        self.record(EventKind::SensorCommand{decision,source,open,reason:reason.to_owned()});
        self.replay_ops.push(ReplayOp::SensorCommand{coordinates:coordinates.shallow_clone()});
        if !defer{let h=self.model.sensor_command_batch(&self.working,&coordinates)?;if !matching_state(&h,&self.working){return Err("invalid physical sensor command state".into())}self.persistent=self.model.query_commit(&h,&self.persistent).0;self.working=h;}
        Ok(())
    }
    fn finish_sensor_commands_batch(rows:&mut [Session],ids:&[usize])->R<()>{
        if ids.is_empty()||rows[0].model.operator_version<19{return Ok(())}
        let hs=Tensor::cat(&ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
        let coords=ids.iter().map(|&i|match rows[i].replay_ops.last(){Some(ReplayOp::SensorCommand{coordinates})=>Ok(coordinates.shallow_clone()),_=>Err("missing actual deferred sensor command".to_string())}).collect::<R<Vec<_>>>()?;
        let next=rows[0].model.sensor_command_batch(&hs,&Tensor::cat(&coords,0))?;let valid=finite_rows(&next)?;
        if valid.iter().any(|v|!*v){return Err("nonfinite sensor command batch row".into())}for (j,&i) in ids.iter().enumerate(){let h=next.narrow(0,j as i64,1);rows[i].persistent=rows[i].model.query_commit(&h,&rows[i].persistent).0;rows[i].working=h;}
        Ok(())
    }
    pub fn complete_observation(&mut self,decision:Id,time:f64,sample:bool)->R<Measurement> {
        let mut prepared=self.prepare_observation(decision,time,None,false,false)?;
        Self::actual_constraint_novelty(std::slice::from_mut(self),&[0],std::slice::from_mut(&mut prepared))?;
        let up=self.model.observation(&self.working,&self.persistent,&prepared.measurement,prepared.len,sample);
        let result=self.finish_observation(prepared,up,sample,false,None)?;
        Self::settle_information_credits(std::slice::from_mut(self),64)?;Ok(result)
    }
    fn actual_constraint_novelty(rows:&mut [Session],ids:&[usize],prepared:&mut [PreparedObservation])->R<()>{
        if ids.len()!=prepared.len(){return Err("actual constraint acquisition row mismatch".into())}
        if ids.is_empty(){return Ok(())}
        // The current known physical codec alone may certify its actual
        // version. An unknown version or invalid component is no evidence.
        let codec=rows[0].model.codec()?;
        let support=codec.actual_constraint_support_batch(&prepared.iter().map(|p|&p.measurement).collect::<Vec<_>>())?;
        if support.len()!=prepared.len(){return Err("actual constraint batch support mismatch".into())}
        for ((&i,p),sets) in ids.iter().zip(prepared.iter_mut()).zip(support){
            let row=&mut rows[i];let src=row.sources.get_mut(&p.look.source).ok_or("actual constraint source retired")?;
            p.novelty=intersect_actual_constraints(src,&p.measurement,&sets,usize::try_from(codec.q()).map_err(|_|"invalid actual physical lattice")?,codec.version)?;
            row.record(EventKind::PhysicalConstraintNovelty{decision:p.look.id,source:p.look.source,global_pairs:p.measurement.pairs.global_pairs.clone(),versions:p.measurement.pairs.versions.clone(),before:p.novelty.iter().map(|n|n.before).collect(),after:p.novelty.iter().map(|n|n.after).collect(),weights:p.novelty.iter().map(|n|n.weight).collect(),total_weight:p.novelty.iter().map(|n|n.weight).sum()});
        }Ok(())
    }
    pub fn settle_information_credits(rows:&mut [Session],tile:usize)->R<()>{
        if rows.is_empty(){return Ok(())}Self::audit_shared(rows)?;
        let mut jobs=Vec::new();
        for (i,row) in rows.iter().enumerate(){for p in &row.pending_information_credit{
            if p.epoch!=row.epoch{return Err("settling actual independent information after parameter change".into())}
            let j=row.measurements.iter().position(|m|m.decision==p.prior&&m.epoch==row.epoch&&m.prediction_epoch==row.epoch).ok_or("missing original actual observation trace")?;
            if let (Some(before),Some(after))=(&row.measurements[j].info_before,&row.measurements[j].info_after){jobs.push((i,j,p.prior,p.evidence.clone(),before.shallow_clone(),after.shallow_clone()));}
        }}
        let mut settled=Vec::new();
        tch::no_grad(||->R<()>{
            let model=&rows[0].model;
            for part in jobs.chunks(tile.max(1)){
                let h=Tensor::cat(&part.iter().flat_map(|(_,_,_,_,a,b)|[a.shallow_clone(),b.shallow_clone()]).collect::<Vec<_>>(),0);
                let controls=part.iter().flat_map(|(_,_,_,e,_,_)|[&e.control;2]).collect::<Vec<_>>();let lengths=part.iter().flat_map(|(_,_,_,e,_,_)|[e.source_len;2]).collect::<Vec<_>>();let offsets=part.iter().flat_map(|(_,_,_,e,_,_)|[e.pair_offset;2]).collect::<Vec<_>>();
                let predicted=model.predict_measurement_pairs_batch(&h,&controls,&lengths,&offsets)?;
                let mut scores=Vec::new();for (k,(_,_,_,e,_,_)) in part.iter().enumerate(){
                    let ix=Tensor::from_slice(&e.indices).to_device(h.device());let weights=Tensor::from_slice(&e.weights).to_kind(Kind::Double).to_device(h.device());let mask=e.valid.to_kind(Kind::Double);
                    let n=mask.sum_dim_intlist(&[1i64][..],false,Kind::Double).clamp_min(1.);
                    for a in 0..2{let pred=predicted[2*k+a].index_select(0,&ix).to_kind(Kind::Double);let err=((pred-e.target.to_kind(Kind::Double)).abs()-e.bound).clamp_min(0.).square()*&mask;
                        let per=err.sum_dim_intlist(&[1i64][..],false,Kind::Double)/&n;scores.push((per*&weights).sum(Kind::Double));}
                }
                let values=Vec::<f64>::try_from(Tensor::stack(&scores,0).to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
                for (k,(i,j,prior,e,_,_)) in part.iter().enumerate(){let pre=values[2*k];let post=values[2*k+1];let weight=e.weights.iter().sum::<f64>();if !pre.is_finite()||!post.is_finite()||!weight.is_finite()||weight<=0.{return Err("nonfinite actual weighted information comparison".into())}
                    settled.push((*i,*j,pre-post,weight,e.indices.len(),EventKind::IndependentInformationCredit{prior_decision:*prior,later_decision:e.later,novel_pairs:e.indices.len(),pre_error:pre/weight,post_error:post/weight,novelty_weight:weight}));
                }
            }Ok(())
        })?;
        for (i,j,gain,weight,count,event) in settled{let m=&mut rows[i].measurements[j];m.info_gain_sum+=gain;m.info_weight+=weight;m.info_count+=count;rows[i].record(event);}
        for row in rows{row.pending_information_credit.clear();}Ok(())
    }
    // Real intrinsic physical readout work, not fabricated latency. Each
    // processed pair costs one pair of work, independent of q or d.
    fn charge_sensor_work(&mut self,l:&Looking,physical_end:f64,completed:bool,processed_pairs:usize,legacy_sample_cost:Option<f64>)->R<Option<(f64,f64)>>{
        if !l.intrinsic_work{return Ok(None)}
        if !physical_end.is_finite()||physical_end<l.start||completed!=(processed_pairs>0)||completed!=legacy_sample_cost.is_some(){return Err("invalid actual sensor work receipt".into())}
        let pair_cost=processed_pairs as f64;let frame_cost=pair_cost/DEVICE_PAIRS as f64;
        let src=self.sources.get_mut(&l.source).ok_or("actual work source withdrawn")?;src.cost+=frame_cost;
        if !src.cost.is_finite(){return Err("nonfinite cumulative actual sensor work".into())}
        self.record(EventKind::ActualSensorWorkCost{decision:l.id,source:l.source,completed,processed_pairs,frame_cost,legacy_sample_cost});
        Ok(Some((frame_cost,pair_cost)))
    }
    fn prepare_observation(&mut self,decision:Id,time:f64,measured:Option<Measurement>,defer_command:bool,capture_only:bool)->R<PreparedObservation>{
        self.time(time)?;
        let l=self.looking.as_ref().ok_or("no physical observation outstanding")?;
        if l.id!=decision||time<l.ready{return Err("observation completion is not actually due".into());}
        let mut l=self.looking.take().unwrap();if capture_only&&l.intrinsic_work{l.ready=time;}
        let src=self.sources.get_mut(&l.source).ok_or("actual source removed")?;
        let known_before=src.visited.iter().map(|&i|src.pair_offset+i as u64).collect::<BTreeSet<_>>();
        let measurement_result=if let Some(m)=measured{Ok(m)}else{src.packet.acquire(l.control.center,l.control.radius,l.control.precision,Some(&l.control.phase),l.control.duration)};
        let measurement=match measurement_result{Ok(m)=>m,Err(e)=>{self.clocks.eye+=l.control.duration;self.charge_sensor_work(&l,l.ready,false,0,None)?;if self.model.operator_version>=19{let c=-l.command.as_ref().ok_or("missing open physical sensor command")?;self.record_sensor_command(l.id,l.source,false,"actual_device_failure",c,false)?;}return Err(e)}};
        if !capture_only{for p in &measurement.region {src.visited.insert(*p);}if !l.intrinsic_work{src.cost+=measurement.sample_cost;}src.evidence=Some(snapshot(&measurement.mean));}
        self.clocks.eye+=l.control.duration;
        let len=if capture_only{l.request_len}else{src.packet.pair_count()};let pair_offset=src.pair_offset;let demonstration=src.demonstration;let is_teacher=src.demonstration.is_some()||src.teacher_original.is_some();let wire_teacher=src.wire_teacher.iter().map(WireTeacher::snapshot).collect();let echo_teacher=src.echo_teacher.clone();
        let presentation=if src.epoch==self.epoch{src.raw.as_ref().map(|raw|Presentation{raw:raw.clone(),pair_offset:src.pair_offset,center:l.control.center,radius:l.control.radius,precision:l.control.precision,dictionary_cached:src.dictionary_cached,request_boundary:if capture_only{l.request_boundary}else{None}})}else{None};
        if capture_only{
            self.record(EventKind::SensorPhysicalCaptured{decision:l.id,source:l.source,pairs:measurement.pairs.global_pairs.clone(),versions:measurement.pairs.versions.clone(),request_pairs:l.request_len,request_end:l.request_boundary.map(|b|b.end_pair),exposure:l.control.duration,readout_service:l.readout_service,physical_ready:l.ready});
        }
        let service_cost=self.charge_sensor_work(&l,l.ready,true,measurement.samples,Some(measurement.sample_cost))?;
        if !capture_only&&self.model.operator_version>=19{let c=-l.command.as_ref().ok_or("missing open physical sensor command")?;self.record_sensor_command(l.id,l.source,false,"completed",c,defer_command)?;}
        Ok(PreparedObservation{look:l,measurement,service_cost,known_before,novelty:Vec::new(),len,pair_offset,demonstration,is_teacher,wire_teacher,echo_teacher,presentation})
    }
    fn finish_observation(&mut self,prepared:PreparedObservation,update:R<crate::field::ObservationUpdate>,sample:bool,verified:bool,post:Option<Tensor>)->R<Measurement>{
        let PreparedObservation{look:l,measurement,service_cost,known_before,novelty,len,pair_offset,demonstration,is_teacher,wire_teacher,echo_teacher,presentation}=prepared;let decision=l.id;
        match update{
            Ok(up)=>{
                if !matching_verified(&up.working,&self.working,verified)||!matching_verified(&up.persistent,&self.persistent,verified){self.record(EventKind::Fault{context:"measurement".into(),reason:"invalid resulting relation state".into()});return Err("measurement update produced invalid state".into());}
                let info_before=if self.model.operator_version>=12{Some(snapshot(&self.working))}else{None};
                self.working=up.working;self.persistent=up.persistent;
                let seq=self.deferred_record(EventKind::Measured{decision,source:l.source,pairs:measurement.region.clone(),cost:measurement.sample_cost,duration:l.control.duration,persisted:up.write,phase:vec![],received_norm:0.,samples:measurement.samples,precision:measurement.precision,terminal_boundary:measurement.terminal_boundary.map(|x|x.end_pair),global_pairs:measurement.pairs.global_pairs.clone(),versions:measurement.pairs.versions.clone(),measured_values:vec![]},DeferredFields::Measured{phase:Some(l.control.phase.detach()),norm:Some(up.message.detach().square().sum(Kind::Float).sqrt()),values:measurement.pairs.values.detach()})?;
                // The durable choice was made after the actual measurement and
                // uses its own decision occurrence. It never gates temporary F.
                let (relative_teacher,acquired_subsets,relative_event,subset_event,verified_teacher,verified_event)=if let Some(e)=echo_teacher.as_ref(){let(certified,subsets,contradictions)=certify_echo_pairs(e,&measurement)?;register_echo_boundaries(&self.model,e,decision,&measurement)?;let ev=relative_evidence_event(e,decision,&certified,contradictions);let se=subset_evidence_event(e,decision,&subsets);let (verified,ve)=match complete_verified_echo(e,&measurement,false){Ok(w)=>{let ev=w.as_ref().map(|v|external_echo_event(e,decision,v));(w,ev)},Err(reason)=>(None,Some(EventKind::VerifiedExternalEchoRejected{source:l.source,decision,reason}))};(certified,subsets,ev,se,verified,ve)}else{(vec![],vec![],None,None,None,None)};let gain_subsets=acquired_subsets.clone();let gain_full=verified_teacher.clone();let write_id=self.id()?;self.density(write_id,&up.logp);self.credit(write_id,seq,zero_lp(&self.working));self.replay_ops.push(ReplayOp::SensorComplete{epoch:self.epoch,decision,write_id,measurement:snapshot_measurement(&measurement),source_len:len,control:l.control.snapshot(),pair_offset,write:up.write,sampled:sample,presentation,demonstration,is_teacher,wire_teacher:wire_teacher.iter().map(WireTeacher::snapshot).collect(),echo_teacher:echo_teacher.as_ref().map(|e|(e.clone(),true)),relative_teacher,acquired_subsets,verified_teacher,joint_scratch:vec![]});if let Some(ev)=relative_event{self.record(ev);}if let Some(ev)=subset_event{self.record(ev);}if let Some(ev)=verified_event{self.record(ev);}
                let post_prediction=if let Some(p)=post{p}else{self.model.predict_measurement_pairs(&self.working,&l.control,len,pair_offset)?};
                if let Some(novel)=&l.teacher{let actual=measurement.region.iter().filter(|p|novel.contains(p)).count();if actual>0{let edge=measurement.terminal_boundary.is_some()&&measurement.region.last().is_some_and(|p|novel.contains(p));self.record(EventKind::AcquiredTeacherMeasured{decision,source:l.source,novel_pairs:actual,terminal_boundary:edge});}}

                // Report the actual emitted, actually observed teacher and
                // signed interval discrepancy at matching physical positions.
                // These are factual external feedback, not decoded labels.
                for w in &wire_teacher{
                    let (rows,offsets)=wire_overlap(w,&measurement);if rows.is_empty(){continue}
                    let (actual,teacher,mask)=actual_wire_values(w,&measurement,&rows,&offsets);
                    let diff=&actual-&teacher;let residual=diff.sign()*(diff.abs()-measurement.quantization_bound).clamp_min(0.)*mask.to_kind(diff.kind());
                    let vector=|x:&Tensor|Vec::<f64>::try_from(x.detach().to_device(tch::Device::Cpu).to_kind(Kind::Double).reshape([-1])).map_err(|e|e.to_string());
                    self.record(EventKind::ActualWireDifference{source:l.source,action:w.action,global_pairs:rows.iter().map(|i|measurement.pairs.global_pairs[*i as usize]).collect(),actual_projection:vector(&actual)?,teacher_projection:vector(&teacher)?,signed_residual:vector(&residual)?,quantization_bound:measurement.quantization_bound,trainable:w.trainable});
                }
                if let Some(e)=echo_teacher.as_ref(){for ev in echo_actual_events(l.source,decision,e,&measurement)?{self.record(ev);}}
                let valid=measurement.pairs.valid.shallow_clone();
                if self.model.operator_version>=12 {
                    let indices=novelty.iter().enumerate().filter_map(|(i,n)|(n.weight>0.).then_some(i as i64)).collect::<Vec<_>>();
                    let evidence=if indices.is_empty(){None}else{let ix=Tensor::from_slice(&indices).to_device(self.working.device());let weights=indices.iter().map(|&i|novelty[i as usize].weight).collect::<Vec<_>>();
                        Some(Arc::new(InformationEvidence{later:decision,control:l.control.snapshot(),source_len:len,pair_offset,indices,weights,target:measurement.pairs.values.index_select(0,&ix).detach(),valid:measurement.pairs.valid.index_select(0,&ix).detach(),bound:measurement.quantization_bound}))};
                    for old in self.measurements.iter_mut().filter(|old|old.source==l.source&&old.epoch==self.epoch&&old.prediction_epoch==self.epoch&&old.measured_seq<seq) {
                        // Factual physical coverage is unchanged; only the
                        // scoring novelty is actual useful constraint shrink.
                        old.info_seen.extend(measurement.pairs.global_pairs.iter().copied());
                        if let Some(e)=evidence.as_ref(){if old.info_before.is_some()&&old.info_after.is_some(){self.pending_information_credit.push(PendingInformationCredit{prior:old.decision,epoch:self.epoch,evidence:e.clone()});}}
                    }
                }
                let acquisition_service=service_cost.is_some();
                let actual_cost=service_cost.map_or(measurement.sample_cost,|(_,pairs)|pairs);
                let acquisition_coefficient=if l.control.mode==0&&l.control.latent.is_some()&&l.prediction_epoch==self.epoch&&novelty.iter().any(|n|n.before.is_some())&&actual_cost.is_finite()&&actual_cost>0.{
                    let weight=novelty.iter().map(|n|n.weight).sum::<f64>();let eta=weight/actual_cost;
                    if !eta.is_finite()||(acquisition_service&&!(0. ..=1.+1e-10).contains(&eta)){return Err("invalid actual acquisition efficiency".into())}
                    let src=self.sources.get_mut(&l.source).ok_or("actual acquisition source missing")?;let count=src.acquisition_count;let baseline=if count>0{src.acquisition_sum/count as f64}else{0.};let coefficient=eta-baseline;
                    src.acquisition_sum+=eta;src.acquisition_count+=1;
                    if let Some((frame_cost,pair_capacity_cost))=service_cost{self.record(EventKind::ActualObservationServiceCredit{decision,source:l.source,novelty_weight:weight,frame_cost,pair_capacity_cost,eta,baseline,baseline_count:count,coefficient});}
                    else{self.record(EventKind::ActualObservationAcquisitionCredit{decision,source:l.source,novelty_weight:weight,sample_cost:measurement.sample_cost,eta,baseline,baseline_count:count,coefficient});}
                    Some(coefficient)
                }else{None};
                let mut info_seen=known_before;info_seen.extend(measurement.pairs.global_pairs.iter().copied());
                if (self.task_input==Some(l.source)||self.correction_feedback_source==Some(l.source))&&valid.any().int64_value(&[])!=0{if self.task_input==Some(l.source){self.task_input_received=true;}if self.correction_feedback_source==Some(l.source){self.correction_feedback_received=true;}}self.measurements.push(ObservationTrace{info_before,info_after:if self.model.operator_version>=12{Some(snapshot(&self.working))}else{None},info_seen,info_gain_sum:0.,info_count:0,info_weight:0.,acquisition_coefficient,acquisition_service,expression_gain:None,decision,source:l.source,prediction_seq:l.prediction_seq,measured_seq:seq,epoch:self.epoch,prediction_epoch:l.prediction_epoch,predicted:l.prediction,actual:measurement.pairs.values.detach(),valid,received:up.message,post_prediction,originating_forecast:l.originating_forecast});
                if l.prediction_epoch==self.epoch&&(!gain_subsets.is_empty()||gain_full.is_some()){if let Some(e)=echo_teacher.as_ref(){self.pending_expression_credit.push(PendingExpressionCredit{decision,epoch:self.epoch,binding:e.clone(),subsets:gain_subsets,full:gain_full});}}


            }
            Err(reason)=>{self.deferred_record(EventKind::Measured{decision,source:l.source,pairs:measurement.region.clone(),cost:measurement.sample_cost,duration:l.control.duration,persisted:false,phase:vec![],received_norm:0.,samples:measurement.samples,precision:measurement.precision,terminal_boundary:measurement.terminal_boundary.map(|x|x.end_pair),global_pairs:measurement.pairs.global_pairs.clone(),versions:measurement.pairs.versions.clone(),measured_values:vec![]},DeferredFields::Measured{phase:None,norm:None,values:measurement.pairs.values.detach()})?;self.record(EventKind::Fault{context:"actual measurement update".into(),reason:reason.clone()});return Err(reason)}
        }
        Ok(measurement)
    }
    pub fn look_ready_at(&self)->Option<f64> {self.looking.as_ref().map(|l|l.ready)}
    pub fn cancel_observation(&mut self,time:f64,reason:impl Into<String>)->R<()> {if self.looking.as_ref().is_some_and(|l|l.intrinsic_work&&time>=l.ready){return Err("cannot cancel actually due physical sensor under service protocol".into())}self.time(time)?;let l=self.looking.take().ok_or("no physical observation pending")?;self.clocks.eye+=(time-l.start).min(l.control.duration);self.charge_sensor_work(&l,time,false,0,None)?;let reason=reason.into();self.record(EventKind::Interrupted{action:None,reason:reason.clone()});if self.model.operator_version>=19{let c=-l.command.as_ref().ok_or("missing open physical sensor command")?;self.record_sensor_command(l.id,l.source,false,&reason,c,false)?;}Ok(())}

    /// Independent actual native internal work. A caller schedules resources;
    /// the model chooses this duration through thought_control in normal use.
    pub fn think_chosen(&mut self,duration:f64,logp:Tensor,time:f64,sample:bool)->R<Id> {self.think_inner(duration,logp,time,sample,WorkPolicy::Explicit)}
    fn think_inner(&mut self,duration:f64,logp:Tensor,time:f64,sample:bool,origin:WorkPolicy)->R<Id> {
        self.time(time)?;if !finite_time(duration)||duration<=0.{return Err("internal work duration must be positive and finite".into());}
        let next=self.model.think(&self.working,duration)?;
        self.finish_thought(duration,logp,sample,origin,next,false)
    }
    fn finish_thought(&mut self,duration:f64,logp:Tensor,sample:bool,origin:WorkPolicy,next:Tensor,verified:bool)->R<Id>{
        let id=self.id()?;
        if !matching_verified(&next,&self.working,verified){return Err("native internal calculation produced invalid field".into());}
        let query=v11_state(&self.working);
        let (write,write_lp)=if query{let (p,write,_)=self.model.query_commit(&next,&self.persistent);if !matching_verified(&p,&self.persistent,verified){return Err("invalid query durable state".into());}self.working=next;self.persistent=p;(write,None)}else{
            let msg=Tensor::zeros([1,48],(next.kind(),next.device()));
            let (persistent,write,write_lp)=self.model.commit(&next,&self.persistent,&msg,sample);
            if !matching_state(&persistent,&self.persistent){return Err("invalid native persistent field".into());}
            self.working=next;self.persistent=persistent;(write,Some(write_lp))
        };
        self.clocks.internal+=duration;
        let seq=self.record(EventKind::Think{decision:id,duration,persisted:write});if let Some(lp)=write_lp{self.density(id,&lp);}self.credit(id,seq,logp);self.replay_ops.push(ReplayOp::Think{decision:id,duration,origin,write,sampled:sample});Ok(id)
    }
    pub fn choose_thought(&mut self,time:f64,sample:bool)->R<Option<Id>> {self.choose_thought_budget(time,sample,f64::INFINITY)}
    fn choose_thought_budget(&mut self,time:f64,sample:bool,budget:f64)->R<Option<Id>> {
        self.time(time)?;let (go,duration,lp)=self.model.thought_control(&self.working,sample);
        if go {
            if duration>budget||duration<=0. {self.record(EventKind::Interrupted{action:None,reason:"internal work resource unavailable".into()});return Ok(None);}
            self.think_inner(duration,lp,time,sample,WorkPolicy::NativeThought{sampled:sample}).map(Some)
        }else{let id=self.id()?;let seq=self.record(EventKind::Wait{decision:id,source:None});self.credit(id,seq,lp);self.replay_ops.push(ReplayOp::ThoughtWait{decision:id,duration,sampled:sample});Ok(None)}
    }

    fn future_pair_offset(&self)->R<u64>{
        let left=self.committed.as_ref().map_or(0,|c|c.proposal.block.pair_count()-c.acknowledged);
        self.clocks.output_pairs.checked_add(left as u64).ok_or_else(||"physical output offset overflow".into())
    }
    fn remember_prediction(&mut self,action:Id,seq:u64,intent:Intent,forecast:Forecast,intervenes:bool,drive:&Drive){
        let selected_external=if intervenes{forecast.external_prediction.shallow_clone()}else{forecast.natural_external.shallow_clone()};
        let forecast_state=if intervenes{forecast.acted}else{forecast.natural};
        self.predictions.insert(action,Prediction{action,seq,epoch:self.epoch,world:intent.world,goal:intent.goal,participant:intent.participant,natural_risk:forecast.natural_risk,action_risk:forecast.action_risk,external:forecast.external_prediction,selected_external,intervenes,forecast_state,motor_intent:intent.state,drive_slots:drive.slots,drive_pair_offset:drive.pair_offset as u64});
    }
    /// The brain forms its own physical drive and compares the future risk of
    /// acting and not acting. No decoding occurs to choose a waveform. This may
    /// run while the already committed block is still being transmitted, and
    /// while the sensor is busy. Any old *uncommitted* proposal is replaceable.
    pub fn stage_expression(&mut self,time:f64,slots:usize,forecast_elapsed:f64,sample:bool)->R<Option<Id>> {
        self.time(time)?;
        if slots==0||!finite_time(forecast_elapsed){return Err("invalid physical proposal budget".into());}
        let before=self.working.shallow_clone();
        let intent=self.model.intent(&before)?;
        self.finish_intent(before,intent,slots,forecast_elapsed,sample)
    }
    fn finish_intent(&mut self,before:Tensor,intent:Intent,slots:usize,forecast_elapsed:f64,sample:bool)->R<Option<Id>>{
        let pair_offset=self.future_pair_offset()?;
        self.record_actual_intent(&intent,sample,false)?;
        let mut drive=self.model.drive(&intent.state,slots,pair_offset as usize,sample)?;let eligible=self.pending_initial_task_evidence().is_none();let mut refined=self.model.refine_drive_batch(&before,&[&intent],std::slice::from_mut(&mut drive),&[forecast_elapsed],sample,&[eligible])?;
        let forecast=match refined.pop().flatten(){Some(f)=>f,None=>self.model.forecast_action(&before,&intent,&drive,forecast_elapsed)?};
        let score=self.model.intervention_logit(&intent,&forecast).reshape([]);
        let wanted=if drive.length==0||self.pending_initial_task_evidence().is_some(){false}else if sample {Tensor::rand([],(Kind::Float,score.device())).double_value(&[])<score.sigmoid().double_value(&[])}else{scalar(&score)?>0.};
        let logp=if sample&&drive.length>0 {if wanted{score.log_sigmoid()}else{(-&score).log_sigmoid()}}else{&score*0.};
        let a=scalar(&forecast.natural_risk.reshape([]))?;let b=scalar(&forecast.action_risk.reshape([]))?;
        self.finish_proposal(before,intent,drive,forecast,forecast_elapsed,sample,wanted,logp,score,a,b)
    }
    fn record_actual_intent(&mut self,intent:&Intent,sample:bool,verified:bool)->R<()>{
        if !matching_verified(&intent.state,&self.working,verified)||!finite_time(intent.duration){return Err("invalid real prelinguistic native computation".into());}
        // This is the actual formation of a physical intention, not the
        // scratch future after an action. Account for its independent work.
        let query=v11_state(&self.working);
        self.clocks.internal+=intent.duration;
        let (write,write_lp)=if query{self.working=intent.state.shallow_clone();let (p,write,_)=self.model.query_commit(&self.working,&self.persistent);if !matching_verified(&p,&self.persistent,verified){return Err("invalid query intent durable state".into());}self.persistent=p;(write,None)}else{
            self.working=intent.state.shallow_clone();
            let zero=Tensor::zeros([1,48],(self.working.kind(),self.working.device()));
            let (persist,write,lp)=self.model.commit(&self.working,&self.persistent,&zero,sample);
            if !matching_state(&persist,&self.persistent){return Err("invalid prelinguistic durable state".into());}
            self.persistent=persist;(write,Some(lp))
        };
        let seq=self.record(EventKind::IntentComputed{duration:intent.duration});let intent_id=self.id()?;if let Some(lp)=write_lp{self.density(intent_id,&lp);}self.credit(intent_id,seq,zero_lp(&self.working));self.replay_ops.push(ReplayOp::Intent{decision:intent_id,duration:intent.duration,write,sampled:sample});
        Ok(())
    }
    fn finish_proposal(&mut self,before:Tensor,intent:Intent,drive:Drive,forecast:Forecast,forecast_elapsed:f64,sample:bool,wanted:bool,logp:Tensor,behavior_intervention_logit:Tensor,a:f64,b:f64)->R<Option<Id>>{
        self.finish_proposal_shared(before,intent,drive,forecast,forecast_elapsed,sample,wanted,logp,behavior_intervention_logit,a,b,None)
    }
    fn finish_proposal_shared(&mut self,before:Tensor,intent:Intent,drive:Drive,forecast:Forecast,forecast_elapsed:f64,sample:bool,wanted:bool,logp:Tensor,behavior_intervention_logit:Tensor,a:f64,b:f64,validated_codec:Option<&PhysicalCodec>)->R<Option<Id>>{
        let pair_offset=self.future_pair_offset()?;
        // The brain may calculate an internal proposal while its own first
        // acquisition of this new task source is still in flight. That
        // counterfactual drive is not an executed choice, action receipt, or
        // terminal. The next dispatch receives due evidence before reforming
        // intent. Other sources, already acquired tasks, and ongoing wire
        // output remain independent; there is no global reading barrier.
        if let Some((source,dependency_decision))=self.pending_initial_task_evidence(){
            self.record(EventKind::InternalProposal{pending_source:source,dependency_decision,nbits:drive.nbits,pairs:drive.length/2,natural_risk:a,action_risk:b});
            if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
            return Ok(None)
        }
        let action=self.id()?;let codec=match validated_codec{Some(c)=>c.fork_frozen(),None=>self.model.codec()?.snapshot()};
        let pairs=drive.length/2;
        let m=codec.m;
        if drive.length%2!=0||pairs!=physical_len(drive.nbits,m)?||drive.wave.numel()<drive.length {return Err("brain drive violated physical extent".into());}
        let seq=self.record(EventKind::Proposed{action,nbits:drive.nbits,pairs,ended:drive.ended,natural_risk:a,action_risk:b});for r in &drive.refinement{let n=r.before.numel();let packed=Tensor::cat(&[r.before.reshape([-1]),r.after.reshape([-1]),r.behavior_mean.reshape([-1]),r.noise.reshape([-1]),r.behavior_scale.reshape([-1]),r.behavior_choice.reshape([-1])],0).to_kind(Kind::Double).to_device(Device::Cpu);let v=Vec::<f64>::try_from(packed).map_err(|e|e.to_string())?;self.record(EventKind::ActualCandidateRefinement{action,dt:r.dt,chosen:r.chosen,initial:v[0..n].to_vec(),candidate:v[n..2*n].to_vec(),conditional_mean:v[2*n..3*n].to_vec(),noise:v[3*n..4*n].to_vec(),conditional_scale:v[4*n],actual_choice_probability:v[4*n+1]});}
        self.origins.insert(action,OriginSnapshot{before:snapshot(&before),prefix:None,prefix_len:self.replay_ops.len().saturating_sub(1),duration:intent.duration,drive:drive.snapshot(),elapsed:forecast_elapsed,intervenes:wanted&&pairs>0});
        self.remember_prediction(action,seq,intent,forecast,wanted&&pairs>0,&drive);self.replay_ops.push(ReplayOp::Proposal{action,drive:drive.snapshot(),elapsed:forecast_elapsed,intervenes:wanted&&pairs>0,sampled:sample,behavior_intervention_logit:(self.motor_cv_scope.is_some()&&crate::learn::CURRENT_V18_RISK_REVISION<13).then(||behavior_intervention_logit.detach())});if sample&&pairs>0&&drive.raw.is_some()&&crate::learn::CURRENT_V18_RISK_REVISION<13{if let Some(scope)=self.motor_cv_scope{self.motor_cv_registered.insert(action,RegisteredMotorCv{scope,intervenes:wanted});self.record(EventKind::ActualMotorCvRegistration{proposal:action,phase:scope.phase,actual_intervenes:wanted});}}
        // The complete latent proposal and its action/abstention choice are
        // sampled on this actual path. A replaced proposal has no own receipt.
        self.credit(action,seq,&drive.logp+logp);
        if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
        if !wanted||pairs==0 {
            let done=self.record(EventKind::NoIntervention{action});self.actuals.insert(action,Actual{first_seq:done,last_seq:done,credit_end:self.credits.len(),nonintervention:true,complete:true,ended:false,interrupted:false});
            // Silence is a real local no-act decision, not terminal or port closure.
            return Ok(None);
        }
        let block=PhysicalBlock::new(drive.wave.flatten(0,-1).narrow(0,0,drive.length as i64).reshape([pairs as i64,2]),SourceFormat::Utf8,drive.nbits,pair_offset,codec.version)?;
        // Snapshot only at physical commitment, not during forecast. The
        // proposed graph itself is retained for actual policy learning.
        self.proposal=Some(Proposed{action,block,codec,ended:drive.ended});Ok(Some(action))
    }
    pub fn discard_proposal(&mut self,time:f64)->R<()> {self.time(time)?;let p=self.proposal.take().ok_or("no uncommitted proposal")?;self.record(EventKind::Revision{discarded:p.action});Ok(())}
    pub fn commit_next(&mut self,time:f64)->R<Id> {
        self.time(time)?;if self.committed.is_some(){return Err("one immutable physical commitment block already queued".into());}
        let mut p=self.proposal.take().ok_or("no current physical proposal")?;
        if p.block.pair_offset!=self.clocks.output_pairs {return Err("pending physical offset changed; brain must revise proposal".into());}
        p.block=p.block.snapshot();let action=p.action;
        self.record(EventKind::Committed{action,nbits:p.block.nbits,pairs:p.block.pair_count(),version:p.block.version});
        self.committed=Some(Committed{proposal:p,acknowledged:0,actual_fragments:Vec::new()});Ok(action)
    }
    pub fn poll_output(&mut self,max_pairs:usize,time:f64)->R<Option<Emission>> {
        self.time(time)?;
        if self.flight.is_some(){return Err("an output/device acknowledgement is already outstanding".into());}
        let Some(c)=self.committed.as_ref() else {return Ok(None)};
        if max_pairs==0 {return Ok(None);}
        let pair_at=c.proposal.block.pair_offset+c.acknowledged as u64;
        let count=max_pairs.min(DEVICE_PAIRS-pair_at as usize%DEVICE_PAIRS).min(c.proposal.block.pair_count()-c.acknowledged);
        // v14 native own-action feedback uses block-local lanes; keep each
        // actual transport fragment inside both physical frame boundaries.
        let count=if self.model.operator_version>=14{count.min(DEVICE_PAIRS-c.acknowledged%DEVICE_PAIRS)}else{count};
        if count==0{return Err("invalid empty committed wire extent".into());}
        let action=c.proposal.action;let offset=c.acknowledged;let pair_offset=c.proposal.block.pair_offset+offset as u64;let version=c.proposal.block.version;
        let carrier=snapshot(&c.proposal.block.carrier.narrow(0,offset as i64,count as i64));
        let ticket=self.id()?;self.flight=Some(Flight{ticket,action,offset,count,issued:time});self.record(EventKind::OutputPolled{ticket,action,pairs:count});
        Ok(Some(Emission{ticket,action,pair_offset,block_offset:offset,carrier,version}))
    }
    /// Only the actual device ACK advances output and actual native action.
    /// The previously predicted scratch state is not copied into H. A complete
    /// independently reversible block is decoded only after all of its actual
    /// pairs were acknowledged. Failure to decode never invents replacement text.
    pub fn ack_output(&mut self,ticket:Id,accepted:usize,time:f64,sample:bool)->R<PortDelivery> {
        // Protocol ACK means the device confirms the exact dispatched prefix.
        // If the device measures a different actual carrier, use the measured
        // ACK instead, down below. Neither path invents unsent waveform data.
        self.ack_impl(ticket,accepted,None,time,sample)
    }
    pub fn ack_measured_output(&mut self,ticket:Id,carrier:&Tensor,time:f64,sample:bool)->R<PortDelivery> {
        let shape=carrier.size();if shape.len()!=2||shape[1]!=2||carrier.isfinite().all().int64_value(&[])==0{return Err("invalid actual measured output waveform".into());}
        self.ack_impl(ticket,shape[0] as usize,Some(carrier),time,sample)
    }
    fn ack_impl(&mut self,ticket:Id,accepted:usize,measured:Option<&Tensor>,time:f64,sample:bool)->R<PortDelivery> {
        match self.prepare_ack(ticket,accepted,measured,time)?{
            Err(delivery)=>Ok(delivery),
            Ok(p)=>{let next=self.model.actuate(&self.working,&p.frame,p.elapsed);self.finish_ack(p,next,None,sample,false,false,false)}
        }
    }
    fn prepare_ack(&mut self,ticket:Id,accepted:usize,measured:Option<&Tensor>,time:f64)->R<Result<PreparedAck,PortDelivery>>{
        self.time(time)?;
        let flight=self.flight.as_ref().ok_or("no output acknowledgement pending")?;
        if flight.ticket!=ticket||accepted>flight.count{return Err("unexpected or excessive actual acknowledgement".into());}
        let flight=self.flight.take().unwrap();let elapsed=time-flight.issued;
        let c=self.committed.as_mut().ok_or("missing committed physical block")?;
        if c.proposal.action!=flight.action||c.acknowledged!=flight.offset{return Err("device acknowledgement order mismatch".into());}
        let action=flight.action;
        if accepted==0 {return Ok(Err(PortDelivery{action,accepted,complete:false,text:String::new(),valid:None,stream_end:false,state_fault:None}));}
        let actual=match measured{Some(t)=>snapshot(t).to_device(c.proposal.block.carrier.device()).to_kind(c.proposal.block.carrier.kind()),None=>snapshot(&c.proposal.block.carrier.narrow(0,flight.offset as i64,accepted as i64))};
        c.actual_fragments.push(snapshot(&actual));
        let offset=c.proposal.block.pair_offset+flight.offset as u64;let version=c.proposal.block.version;
        c.acknowledged+=accepted;let complete=c.acknowledged==c.proposal.block.pair_count();
        self.sent.push(Sent{action,offset,version,carrier:snapshot(&actual)});
        self.clocks.output_pairs=self.clocks.output_pairs.checked_add(accepted as u64).ok_or("actual output clock overflow")?;self.clocks.output_time+=elapsed;
        let seq=self.record(EventKind::Sent{ticket,action,offset:flight.offset,pairs:accepted,duration:elapsed,complete});
        let credit_end=self.credits.len();
        let record=self.actuals.entry(action).or_insert(Actual{first_seq:seq,last_seq:seq,credit_end,nonintervention:false,complete:false,ended:false,interrupted:false});record.last_seq=seq;record.credit_end=credit_end;
        // The actual ACK is a physical event; pack the actual accepted values
        // into device width, not the hypothetical candidate or a language token.
        let flat=actual.flatten(0,-1).to_device(self.working.device()).to_kind(self.working.kind());
        let leading=2*(if self.model.operator_version>=14{flight.offset%DEVICE_PAIRS}else{offset as usize%DEVICE_PAIRS});
        let prefix=Tensor::zeros([leading as i64],(self.working.kind(),self.working.device()));
        let tail=Tensor::zeros([(48-leading-flat.numel()) as i64],(self.working.kind(),self.working.device()));
        let frame=Tensor::cat(&[prefix,flat,tail],0).reshape([1,48]);
        Ok(Ok(PreparedAck{ticket,action,accepted,complete,frame,elapsed,captured_at:time}))
    }
    fn finish_ack(&mut self,prepared:PreparedAck,next:R<Tensor>,prepared_commit:Option<(Tensor,bool,Tensor)>,sample:bool,defer_terminal:bool,next_verified:bool,commit_verified:bool)->R<PortDelivery>{
        let fault=self.apply_ack_state(&prepared,next,prepared_commit,sample,next_verified,commit_verified)?;
        let mut delivery=self.finalize_ack_port(&prepared)?;delivery.state_fault=fault;
        if delivery.stream_end&&!defer_terminal{self.choose_terminal(delivery.action,sample)?;}
        Ok(delivery)
    }
    fn apply_ack_state(&mut self,prepared:&PreparedAck,next:R<Tensor>,prepared_commit:Option<(Tensor,bool,Tensor)>,sample:bool,next_verified:bool,commit_verified:bool)->R<Option<String>>{
        let PreparedAck{action,frame,elapsed,..}=prepared;let action=*action;let elapsed=*elapsed;
        let mut state_fault=None;
        match next {
            Ok(next) if matching_verified(&next,&self.working,next_verified)=>{
                let (persistent,write,lp)=prepared_commit.unwrap_or_else(||self.model.commit(&next,&self.persistent,frame,sample));
                if matching_verified(&persistent,&self.persistent,commit_verified){self.working=next;self.persistent=persistent;
                    let id=self.id()?;let persist_seq=self.record(EventKind::Persisted{decision:id,action,write});self.density(id,&lp);self.credit(id,persist_seq,zero_lp(&self.working));self.replay_ops.push(ReplayOp::ActualOutput{decision:id,frame:snapshot(frame),elapsed,write,sampled:sample});self.actuals.get_mut(&action).unwrap().credit_end=self.credits.len();
                }else{state_fault=Some("invalid actual persistent state after acknowledgement".into());}
            }
            Ok(_)=>{state_fault=Some("invalid actual working state after acknowledgement".into());},
            Err(e)=>{state_fault=Some(e);}
        }
        if let Some(reason)=state_fault.clone(){self.record(EventKind::Fault{context:"actual physical acknowledgement".into(),reason});}
        Ok(state_fault)
    }
    fn finalize_ack_port(&mut self,prepared:&PreparedAck)->R<PortDelivery>{self.finalize_ack_port_decoded(prepared,None)}
    fn finalize_ack_port_decoded(&mut self,prepared:&PreparedAck,decoded:Option<(PhysicalBlock,crate::physical::DecodedAck)>)->R<PortDelivery>{
        let PreparedAck{action,accepted,complete,..}=prepared;let action=*action;let accepted=*accepted;let complete=*complete;
        let mut text=String::new();let mut valid=None;let mut stream_end=false;
        if complete {
            let c=self.committed.take().unwrap();stream_end=c.proposal.ended;
            let(received,result,geometry,facts)=if let Some((received,decoded))=decoded{
                let result=self.port.accept_decoded_ack(&received,decoded.raw);(received,result,decoded.geometry,decoded.facts)
            }else{
                let received=PhysicalBlock::new(Tensor::cat(&c.actual_fragments,0),c.proposal.block.format.clone(),c.proposal.block.nbits,c.proposal.block.pair_offset,c.proposal.block.version)?;
                let(result,geometry)=self.port.accept_diagnostic(&c.proposal.codec,&received);(received,result,geometry,None)
            };
            if let Some(geometry)=geometry{
                let limit=geometry.limit();
                let(bad,max_normalized_distance,actual_mean_distance_loss,identical)=if let Some(f)=facts{(f.bad,f.max_normalized_distance,f.mean_distance_loss,f.identical)}else{
                    (geometry.actual_invalid().to_kind(Kind::Int64).sum(Kind::Int64).int64_value(&[]) as usize,
                     geometry.actual_norm.max().double_value(&[]),(&geometry.actual_norm-(limit-8e-6)).clamp_min(0.).square().mean(geometry.actual_norm.kind()).double_value(&[]),
                     received.carrier.equal(&c.proposal.block.carrier))
                };
                // Only precisely acknowledged model waveform has its own
                // real sampled latent. A corrupted external ACK is logged but
                // never blamed on the model's unrelated sampled carrier.
                let trainable=identical&&self.origins.get(&action).is_some_and(|o|o.drive.noise.is_some()&&o.drive.length==2*received.pair_count()&&o.drive.pair_offset as u64==received.pair_offset&&o.drive.nbits==received.nbits);
                self.record(EventKind::ActualPortGeometry{action,version:received.version,pairs:received.pair_count(),invalid_pairs:bad,max_normalized_distance,actual_mean_distance_loss,limit,trainable});
                if trainable{self.replay_ops.push(ReplayOp::PortGeometryFeedback{epoch:self.epoch,action,geometry,original:snapshot(&received.carrier),teacher:None});}
            }
            match result {Ok(v)=>{text=v;valid=Some(true)},Err(reason)=>{valid=Some(false);self.record(EventKind::PhysicalPortFailure{action,reason});}}
            if stream_end&&valid==Some(true){if let Err(reason)=self.port.finish(){valid=Some(false);self.record(EventKind::PhysicalPortFailure{action,reason});}}
            self.record(EventKind::PortResult{action,valid:valid.unwrap_or(false),stream_end});
            self.actuals.get_mut(&action).unwrap().ended=stream_end;self.actuals.get_mut(&action).unwrap().complete=true;
            self.port_open=!stream_end&&valid==Some(true);
            if stream_end||valid==Some(false) {self.port=Utf8Port::new();}
        }
        Ok(PortDelivery{action,accepted,complete,text,valid,stream_end,state_fault:None})
    }
    // Only real already-captured complete ACKs go through the batch
    // mechanical inverse. Partial blocks retain their original pending state.
    // All rows are independent and port consumption stays in their own order.
    fn finalize_ack_frontier(rows:&mut [Session],prepared:&[(usize,PreparedAck)])->R<Vec<PortDelivery>>{
        let mut blocks=Vec::<(usize,PhysicalBlock)>::new();
        for (j,(i,p)) in prepared.iter().enumerate(){if p.complete{let c=rows[*i].committed.as_ref().ok_or("missing complete actual ACK commitment")?;
            blocks.push((j,PhysicalBlock{carrier:Tensor::cat(&c.actual_fragments,0),format:c.proposal.block.format.clone(),nbits:c.proposal.block.nbits,pair_offset:c.proposal.block.pair_offset,version:c.proposal.block.version}));
        }}
        PhysicalBlock::validate_batch(&blocks.iter().map(|(_,b)|b).collect::<Vec<_>>())?;
        let decoded={
            let jobs=blocks.iter().map(|(j,b)|{let i=prepared[*j].0;let row=&rows[i];let c=row.committed.as_ref().expect("validated real complete commitment");(&c.proposal.codec,b,&c.proposal.block.carrier,row.port.predecode_error(b))}).collect::<Vec<_>>();
            PhysicalCodec::decode_ack_batch(&jobs)?
        };
        let mut completed=blocks.into_iter().zip(decoded).map(|((j,b),d)|(j,(b,d))).collect::<BTreeMap<_,_>>();
        prepared.iter().enumerate().map(|(j,(i,p))|rows[*i].finalize_ack_port_decoded(p,completed.remove(&j))).collect()
    }
    /// Independent physical ACKs; every acknowledged fragment is first
    /// recorded as an immutable fact, then the same native actuator runs
    /// on the ready row batch. No hypothetical waveform is substituted.
    pub fn acknowledge_outputs_batch(rows:&mut [Session],due:&[(usize,u64,usize,f64)],sample:bool)->R<Vec<(usize,PortDelivery)>>{
        Self::audit_shared(rows)?;
        let mut seen=BTreeSet::new();for &(i,ticket,count,time) in due{
            if i>=rows.len()||!seen.insert(i)||!finite_time(time)||time<rows[i].clocks.external||rows[i].flight.as_ref().is_none_or(|f|f.ticket!=ticket||count>f.count){return Err("invalid or duplicate actual ready ACK".into());}
        }
        let mut prepared=Vec::new();let mut result=Vec::new();
        for &(i,ticket,count,time) in due{match rows[i].prepare_ack(ticket,count,None,time)?{Ok(p)=>prepared.push((i,p)),Err(d)=>result.push((i,d))}}
        if !prepared.is_empty(){
            let states=Tensor::cat(&prepared.iter().map(|(i,_)|rows[*i].working.shallow_clone()).collect::<Vec<_>>(),0);
            let frames=Tensor::cat(&prepared.iter().map(|(_,p)|p.frame.shallow_clone()).collect::<Vec<_>>(),0);
            let next=rows[0].model.actuate_batch(&states,&frames);
            let persistent=Tensor::cat(&prepared.iter().map(|(i,_)|rows[*i].persistent.shallow_clone()).collect::<Vec<_>>(),0);
            let mut commits=next.as_ref().ok().and_then(|x|rows[0].model.commit_batch(x,&persistent,&frames,sample).ok()).map(|v|v.into_iter().map(Some).collect::<Vec<_>>()).unwrap_or_else(||prepared.iter().map(|_|None).collect());
            let valid_next=if let Ok(x)=&next{finite_rows(x)?}else{vec![false;prepared.len()]};
            let valid_commit=if commits.iter().all(Option::is_some){finite_rows(&Tensor::cat(&commits.iter().map(|v|v.as_ref().unwrap().0.shallow_clone()).collect::<Vec<_>>(),0))?}else{vec![false;prepared.len()]};
            let width=prepared.len();let mut terminals=Vec::new();
            for (j,(i,p)) in prepared.into_iter().enumerate(){let row=&mut rows[i];
                let x=match &next{Ok(t)=>{row.record(EventKind::NativeBatch{operation:"actual_ack".into(),width});if valid_next[j]{Ok(t.narrow(0,j as i64,1))}else{Err("nonfinite actual ACK state".into())}},Err(e)=>{row.record(EventKind::Fault{context:"native ACK batch".into(),reason:e.clone()});row.model.actuate(&row.working,&p.frame,p.elapsed)}};
                let d=row.finish_ack(p,x,commits.get_mut(j).and_then(Option::take),sample,true,valid_next[j],valid_commit[j])?;
                if d.stream_end&&row.committed.is_none()&&row.flight.is_none(){terminals.push((i,d.action));}result.push((i,d));
            }
            if !terminals.is_empty(){let states=Tensor::cat(&terminals.iter().map(|(i,_)|rows[*i].working.shallow_clone()).collect::<Vec<_>>(),0);
                let choices=rows[0].model.terminal_control_batch(&states,sample)?;
                for ((i,action),(done,lp)) in terminals.into_iter().zip(choices){rows[i].finish_terminal(action,sample,done,lp)?;}
            }
        }
        result.sort_by_key(|(i,_)|*i);Ok(result)
    }
    /// A device failure may leave an incomplete block in the true sent log.
    /// The unsent suffix was never executed. It is not silently decoded or
    /// assigned an action success; a pending proposal at the obsolete offset
    /// is discarded explicitly so that a fresh causal choice is needed.
    pub fn interrupt_output(&mut self,time:f64,reason:impl Into<String>)->R<()> {
        self.time(time)?;let reason=reason.into();let c=self.committed.take().ok_or("no output commitment")?;self.flight=None;
        if let Some(a)=self.actuals.get_mut(&c.proposal.action){a.interrupted=true;}
        self.record(EventKind::Interrupted{action:Some(c.proposal.action),reason});
        if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
        self.port=Utf8Port::new();self.port_open=false;Ok(())
    }
    /// Actual result is provided by the real environment. This records actual
    /// supervision, not a fabricated observation of the source or a prediction.
    /// It deliberately does not force its contents into H; publish_available/
    /// arrive_feedback and a genuine observation perform that physical work.
    pub fn record_outcome(&mut self,action:Id,loss:f64,time:f64)->R<usize> {self.record_actual_outcome(action,loss,None,time)}
    pub fn record_task_outcome(&mut self,action:Id,loss:f64,time:f64)->R<usize>{self.record_outcome_scoped(action,loss,None,None,time,false)}
    pub fn record_task_outcome_graded(&mut self,action:Id,exact_loss:f64,physical_policy_loss:f64,time:f64)->R<usize>{self.record_outcome_scoped(action,exact_loss,Some(physical_policy_loss),None,time,false)}
    pub fn record_actual_outcome(&mut self,action:Id,loss:f64,observed:Option<Tensor>,time:f64)->R<usize> {self.record_outcome_scoped(action,loss,None,observed,time,true)}
    /// Actual ACK must contain the identical physical extent and values of
    /// the forecast drive. A modified or partial transmission is not the
    /// action whose risk was predicted.
    fn exact_executed_drive(&self,action:Id)->bool{
        let Some(a)=self.actuals.get(&action)else{return false};
        if !a.complete||a.interrupted{return false;}
        if a.nonintervention{return true;}
        let Some(origin)=self.origins.get(&action)else{return false};
        let frames=self.sent.iter().filter(|s|s.action==action).map(|s|s.carrier.shallow_clone()).collect::<Vec<_>>();
        if frames.is_empty(){return false;}
        let actual=Tensor::cat(&frames,0).reshape([-1]);let expected=origin.drive.wave.reshape([-1]).narrow(0,0,origin.drive.length as i64);
        actual.size()==expected.size()&&actual.equal(&expected)
    }
    fn matched_task_prediction(&self,final_action:Id,trial_start:u64)->Option<Id>{
        // Real task score compares the entire result, not an arbitrary last
        // prefix. Only unique complete physical expression, or genuinely
        // completed zero-action branch, has an unambiguous local forecast.
        if self.task_input.is_none(){return None;}
        let physical=self.actuals.iter().filter(|(_,a)|a.first_seq>=trial_start&&!a.nonintervention).collect::<Vec<_>>();
        if physical.is_empty(){return if self.terminal==Some(final_action)&&self.actuals.get(&final_action).is_some_and(|a|a.nonintervention)&&self.exact_executed_drive(final_action){Some(final_action)}else{None};}
        if physical.len()==1{let (&id,a)=physical[0];if a.ended&&self.exact_executed_drive(id){return Some(id);}}
        None
    }
    fn record_outcome_scoped(&mut self,action:Id,loss:f64,physical_policy_loss:Option<f64>,observed:Option<Tensor>,time:f64,local_branch:bool)->R<usize>{
        self.time(time)?;
        if !loss.is_finite()||physical_policy_loss.is_some_and(|v|!v.is_finite()||!(0. ..=1.).contains(&v))||observed.as_ref().is_some_and(|t|t.isfinite().all().int64_value(&[])==0){return Err("nonfinite external outcome".into());}
        let a=self.actuals.get(&action).ok_or("cannot score an unexecuted or merely predicted action")?;
        let first=a.first_seq;let last=a.last_seq;let end=a.credit_end;
        let pred=self.predictions.get(&action).ok_or("missing prior prediction for actual action")?;
        if pred.seq>=first{return Err("prediction is not pre-action".into());}
        let category=physical_policy_loss.is_some() as usize;let (baseline,baseline_count)=self.trial_start.map_or((None,0),|(_,b)|b[category]);let trial_start=self.trial_start.map_or(0,|(seq,_)|seq);
        let risk_action=if local_branch{self.exact_executed_drive(action).then_some(action)}else{self.matched_task_prediction(action,trial_start)};
        let risk_action=risk_action.filter(|id|self.predictions.get(id).zip(self.actuals.get(id)).is_some_and(|(p,a)|p.seq<a.first_seq));
        let sequential_risk=self.model.operator_version>=19;
        let declared=if sequential_risk&&!local_branch{self.risk_slot_bound}else{None};
        let target=physical_policy_loss.unwrap_or(loss);
        let mut continuation=Vec::new();
        if sequential_risk&&(0. ..=1.).contains(&target){
            if let Some(d)=declared{
                // Count all real local sampled proposals in this response,
                // including uncommitted/partial ones which receive no label.
                let sampled=self.replay_ops.iter().filter_map(|op|match op{ReplayOp::Proposal{action:id,sampled:true,..}=>self.predictions.get(id).filter(|p|p.seq>=trial_start&&p.seq<=last).map(|_|*id),_=>None}).collect::<BTreeSet<_>>();
                if sampled.len()>d{return Err("actual sampled proposal count exceeded predeclared risk opportunity bound".into())}
                for id in sampled{
                    let Some(a)=self.actuals.get(&id)else{continue};let Some(p)=self.predictions.get(&id)else{continue};
                    if a.first_seq<trial_start||a.last_seq>last||p.seq>=a.first_seq||self.closed_actual_ids.contains(&id){continue}
                    if risk_action==Some(id)||self.exact_executed_drive(id){continuation.push((id,a.nonintervention,a.last_seq));}
                }
            }else if let Some(id)=risk_action{let a=&self.actuals[&id];continuation.push((id,a.nonintervention,a.last_seq));}
        }
        // Only declared static echo correction has the environmental no-op
        // retention invariant. The already happened prior outcome is a target
        // at replay/learning time, never read into the forward brain state.
        // matched_task_prediction proves one complete physically ACKed action
        // in this opportunity; local/unmatched/retained-only paths do not pair.
        let retained_fact=if !local_branch&&self.trial_correction&&physical_policy_loss.is_some()&&baseline_count==1&&
            self.motor_cv_scope.is_some_and(|s|s.phase>0&&s.base==baseline)&&risk_action.is_some_and(|id|!self.actuals[&id].nonintervention){
            self.outcomes.last().and_then(|prior|{
                let y0=prior.physical_policy_loss?;
                let feedback=self.correction_feedback_source.and_then(|id|self.sources.get(&id))?;
                if prior.epoch==self.epoch&&prior.event_seq<trial_start&&prior.task_source==self.task_input&&
                    self.closed_actual_ids.contains(&prior.action)&&feedback.cause==Some(prior.action)&&baseline==Some(y0)&&prior.echo_cv_protocol&&
                    (0. ..=1.).contains(&y0){Some((prior.action,y0))}else{None}
            })
        }else{None};
        let seq=self.record(EventKind::Outcome{action,loss});let policy_seq=if let Some(v)=physical_policy_loss{self.record(EventKind::PhysicalPolicyOutcome{action,physical_policy_loss:v})}else{seq};
        if let Some(id)=risk_action{let natural=self.actuals[&id].nonintervention;self.record(EventKind::TaskPredictionAligned{final_action:action,predicted_action:id,natural,actual_policy_target:Some(physical_policy_loss.unwrap_or(loss)),actual_exact_loss:Some(loss),graded:physical_policy_loss.is_some(),correction:self.trial_correction});}
        if let (Some((prior_action,y0)),Some(predicted_action),Some(ya))=(retained_fact,risk_action,physical_policy_loss){
            if sequential_risk{self.record(EventKind::StaticRetentionComparisonDiagnostic{prior_action,actual_action:predicted_action,actual_prior_policy_target:y0,actual_action_policy_target:ya,used_for_continuation_risk:false});}
            else{self.record(EventKind::NaturalRetentionRiskAligned{prior_action,predicted_action,actual_prior_policy_target:y0,actual_action_policy_target:ya});}
        }
        let continuation_risk_receipts=continuation.into_iter().map(|(id,natural,actual_seq)|{
            self.record(EventKind::TaskContinuationRiskAligned{action:id,final_action:action,natural,target,exact_loss:loss,slots:declared.unwrap_or(1),actual_seq,correction:self.trial_correction});
            OutcomeReceipt{decision_id:id,event_seq:policy_seq,actual_loss:target}
        }).collect::<Vec<_>>();
        if seq<=last{return Err("outcome cannot precede actual action".into());}
        // A result cannot train choices occurring after the action that caused
        // it. Include causal prior choices only in the current parameter epoch.
        // Historical earlier-epoch log probabilities require actual replay.
        let credit_receipts:Vec<OutcomeReceipt>=self.credits.iter().zip(&self.credit_epoch).take(end).filter(|(c,e)|**e==self.epoch&&c.event_seq<policy_seq&&c.event_seq>=trial_start).map(|(c,_)|OutcomeReceipt{decision_id:c.decision_id,event_seq:policy_seq,actual_loss:physical_policy_loss.unwrap_or(loss)}).collect();
        let mut terminal_preference_receipts=Vec::new();
        if sequential_risk&&!local_branch&&physical_policy_loss.is_some(){
            let eligible=self.terminal_preference_anchors.iter().filter(|a|a.trial_start==trial_start&&a.decision_seq<policy_seq&&a.decision_seq>=trial_start&&credit_receipts.iter().any(|r|r.decision_id==a.decision)).copied().collect::<Vec<_>>();
            let mut seen=BTreeSet::new();
            if eligible.len()>self.risk_slot_bound.unwrap_or(0){return Err("actual terminal preference support exceeds predeclared opportunities".into())}
            for a in eligible{if !seen.insert(a.decision){return Err("duplicate actual terminal preference evidence".into())}let delta=target-a.baseline;
                self.record(EventKind::TerminalPreferencePaired{decision:a.decision,final_action:action,decision_seq:a.decision_seq,outcome_seq:policy_seq,baseline:a.baseline,target,delta,slots:a.slots,phase:a.phase});
                terminal_preference_receipts.push(TerminalPreferenceReceipt{decision:a.decision,decision_seq:a.decision_seq,outcome_seq:policy_seq,baseline:a.baseline,target,delta,slots:a.slots,phase:a.phase});
            }
        }
        self.outcomes.push(ActualOutcome{extent:None,echo_cv_protocol:self.motor_cv_scope.is_some(),action,event_seq:seq,loss,physical_policy_loss,correction:self.trial_correction,task_source:self.task_input,epoch:self.epoch,baseline,baseline_count,credit_receipts,prediction_receipt:OutcomeReceipt{decision_id:risk_action.unwrap_or(action),event_seq:policy_seq,actual_loss:physical_policy_loss.unwrap_or(loss)},observed:observed.map(|t|snapshot(&t)),matched_complete_prediction:risk_action.is_some(),natural_retention_fact:retained_fact.map(|(_,y)|y),continuation_risk_receipts,risk_slot_bound:declared,sequential_risk,terminal_preference_receipts});Ok(self.outcomes.len()-1)
    }
    /// Finish one already verified learning transaction. Only the optimizer's
    /// accepted mutation can advance epoch; restart graph leaves without
    /// resetting either continuous field. Physical committed codec snapshots
    /// and actual sent history remain independent of parameter changes.
    fn learning_committed(&mut self,accepted:bool,outcome_indices:&[usize])->R<()> {self.learning_committed_inner(accepted,outcome_indices,false,None)}
    fn learning_committed_inner(&mut self,accepted:bool,outcome_indices:&[usize],shared_transaction:bool,codec_version:Option<u64>)->R<()> {
        // The batch caller already established genuine fresh evidence at
        // transaction scope. Empty local receipts never constitute evidence.
        if shared_transaction{self.select_shared_receipts(outcome_indices)?;}else{self.select_outcomes(outcome_indices)?;}
        // Every parameter transaction uses in-place writes even when restored.
        // Snapshot the real numerical state without resetting its contents.
        self.working=self.working.detach();self.persistent=self.persistent.detach();
        for source in self.sources.values_mut(){source.packet.detach_for_epoch();}
        if let Some(l)=self.looking.as_mut(){l.control.phase=l.control.phase.detach();l.control.logp=l.control.logp.detach();l.prediction=l.prediction.detach();}
        if accepted {
            self.epoch=self.epoch.checked_add(1).ok_or("learning epoch overflow")?;self.information_codec_version=match codec_version{Some(v)=>v,None=>self.model.codec()?.version};
            for &i in outcome_indices {self.learned_outcomes.insert(i);}
            let tape=Arc::new(PrefixTape{initial:snapshot(&self.replay_initial_working),persistent:snapshot(&self.replay_initial_persistent),ops:self.replay_ops.iter().map(|op|match op{
                ReplayOp::SensorCommand{coordinates}=>Some(PrefixOp::SensorCommand{coordinates:snapshot(coordinates)}),
                ReplayOp::SensorComplete{measurement,source_len,write,..}=>Some(PrefixOp::Sensor{measurement:snapshot_measurement(measurement),len:*source_len,write:*write}),
                ReplayOp::Think{duration,write,..}=>Some(PrefixOp::Think{duration:*duration,write:*write}),
                ReplayOp::Intent{duration,write,..}=>Some(PrefixOp::Intent{duration:*duration,write:*write}),
                ReplayOp::ActualOutput{frame,elapsed,write,..}=>Some(PrefixOp::Output{frame:snapshot(frame),elapsed:*elapsed,write:*write}),
                _=>None}).collect()});
            for o in self.origins.values_mut(){if o.prefix.is_none(){o.prefix=Some(tape.clone());}}
            if let Some(l)=self.looking.as_mut(){if l.prefix.is_none(){l.prefix=Some(tape.clone());}}
            self.replay_initial_working=snapshot(&self.working);self.replay_initial_persistent=snapshot(&self.persistent);
            self.replay_ops.clear();
            let referenced:BTreeSet<_>=self.sources.values().flat_map(|s|s.cause.into_iter().chain(s.demonstration).chain(s.wire_teacher.iter().map(|w|w.action)).chain(s.echo_teacher.iter().flat_map(|e|e.wire.iter().map(|w|w.action).chain(e.legacy)))).chain(self.outcomes.iter().enumerate().filter(|(i,_)|!self.learned_outcomes.contains(i)).map(|(_,o)|o.action)).collect();
            let committed=self.committed.as_ref().map(|c|c.proposal.action);self.origins.retain(|id,_|Some(*id)==committed||(self.actuals.contains_key(id)&&(!self.closed_actual_ids.contains(id)||referenced.contains(id))));
            for (&action,o) in &self.origins {
                self.replay_ops.push(ReplayOp::OriginSeed{action,origin:OriginSnapshot{before:snapshot(&o.before),prefix:o.prefix.clone(),prefix_len:o.prefix_len,duration:o.duration,drive:o.drive.snapshot(),elapsed:o.elapsed,intervenes:o.intervenes}});
            }
            if let Some(l)=&self.looking {
                if let Some(src)=self.sources.get(&l.source) {self.replay_ops.push(ReplayOp::PendingSensor{decision:l.id,request_state:snapshot(&l.request_state),prefix:l.prefix.clone(),prefix_len:l.prefix_len,control:l.control.snapshot(),source_len:src.packet.pair_count(),pair_offset:src.pair_offset,cause:src.forecast_cause,teacher:l.teacher.clone()});}
            }
            for c in &mut self.credits{c.log_prob=c.log_prob.detach();}
            for op in &mut self.replay_ops{if let ReplayOp::SensorComplete{presentation,..}=op{*presentation=None;}}
            for pred in self.predictions.values_mut(){
                pred.world=pred.world.detach();pred.goal=pred.goal.detach();pred.participant=pred.participant.detach();
                pred.natural_risk=pred.natural_risk.detach();pred.action_risk=pred.action_risk.detach();pred.external=pred.external.detach();
                pred.selected_external=pred.selected_external.detach();pred.forecast_state=pred.forecast_state.detach();pred.motor_intent=pred.motor_intent.detach();
            }
            for m in &mut self.measurements{m.info_before=None;m.info_after=None;m.predicted=m.predicted.detach();m.received=m.received.detach();m.post_prediction=m.post_prediction.detach();
                if let Some((_,_,t))=&mut m.originating_forecast{*t=t.detach();}
            }
            if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
        }
        self.record(EventKind::Learning{accepted,epoch:self.epoch});Ok(())
    }
    /// The active optimizer is invoked only against real recorded outcomes.
    /// It performs the transactional finite replay and parameter/moment rollback;
    /// only verified accepted updates invalidate old uncommitted output graphs.
    pub fn commit_learning<F>(&mut self,optimizer:&mut OptimizerState,outcome_indices:&[usize],groups:&[LossGroup],replay:F)->R<UpdateReport>
    where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>> {
        if outcome_indices.is_empty()||outcome_indices.iter().any(|&i|i>=self.outcomes.len()||self.learned_outcomes.contains(&i)){return Err("fresh actual outcome required for learning transaction".into());}
        let report=verified_step(&mut self.model.parameters,optimizer,groups,replay)?;
        self.learning_committed(report.accepted,outcome_indices)?;Ok(report)
    }
    /// Exact frozen event replay, not a claim that a candidate policy would
    /// choose the same physical trajectory. Actual sampled latents and durable
    /// choices are replayed, and each measured signal is exactly the actual one.
    pub fn fixed_replay(&self)->R<FixedReplay>{replay_history(&self.model,&self.replay_initial_working,&self.replay_initial_persistent,&self.replay_ops,false)}
    /// Accepted epochs consume their actual measurements once; an unsuccessful
    /// transaction leaves those real observations available for another attempt.
    pub fn has_unlearned_measurements(&self)->bool{self.measurements.iter().any(|m|m.epoch==self.epoch&&m.valid.any().int64_value(&[])!=0)||self.replay_ops.iter().any(|op|matches!(op,ReplayOp::PortGeometryFeedback{epoch,..}|ReplayOp::ListenerWireFeedback{epoch,..} if *epoch==self.epoch))}
    pub fn actual_objectives(&self,outcome_indices:&[usize])->R<Vec<LossGroup>> {self.actual_objectives_diagnostic(outcome_indices,None)}
    fn actual_objectives_diagnostic(&self,outcome_indices:&[usize],diag:Option<&mut Option<RelativeDiagnostics>>)->R<Vec<LossGroup>> {
        let outcomes=self.select_outcomes(outcome_indices)?;
        let plan=ReplayPlan::from_actual(self,outcome_indices,None)?;let replay=replay_history_planned(&self.model,&self.replay_initial_working,&self.replay_initial_persistent,&self.replay_ops,true,Some(&plan))?;
        loss_groups_diagnostic(&replay,&outcomes,&self.credits,&self.measurements,self.epoch,diag)
    }
    fn select_outcomes(&self,indices:&[usize])->R<Vec<&ActualOutcome>>{
        if indices.is_empty()&&!self.has_unlearned_measurements(){return Err("fresh genuine actual outcome or physical acquisition required".into());}
        self.select_shared_receipts(indices)
    }
    /// Validate only factual receipt identity. An empty independent row is
    /// permitted inside a transaction with genuine fresh evidence elsewhere;
    /// a registered zero-mean CV opportunity is not an outcome or acquisition.
    fn select_shared_receipts(&self,indices:&[usize])->R<Vec<&ActualOutcome>>{
        let unique:BTreeSet<_>=indices.iter().copied().collect();
        if unique.len()!=indices.len()||indices.iter().any(|i|*i>=self.outcomes.len()||self.learned_outcomes.contains(i)){return Err("invalid or already consumed actual independent receipt".into());}
        Ok(indices.iter().map(|&i|&self.outcomes[i]).collect())
    }
    /// Learn from actual selected control densities, actual physical evidence
    /// and actual externally observed consequences. Finite verification
    /// recomputes precisely these objective groups on the same recorded causal
    /// history; representation-dependent sensor readings are true re-presented
    /// source/control pairs, never hidden source labels. This is local learning
    /// verification, not a claim of improved autonomous behavior. The next
    /// genuinely different user/environment task provides prequential evidence.
    pub fn learn_actual(&mut self,optimizer:&mut OptimizerState,outcome_indices:&[usize])->R<UpdateReport>{
        Self::settle_expression_credits(std::slice::from_mut(self),64)?;
        if self.model.operator_version!=optimizer.native_geometry_version{return Err("actual learner relation version differs from optimizer".into())}
        let mut relative_before=None;let mut relative_after=None;
        let initial_plan=ReplayPlan::from_actual(self,outcome_indices,None)?;
        let initial_replay=replay_history_planned(&self.model,&self.replay_initial_working,&self.replay_initial_persistent,&self.replay_ops,true,Some(&initial_plan))?;
        let score_reference=ScoreReference::from_replay(&initial_replay);if let Some(d)=listener_anchor_diagnostic(&initial_replay){report_listener_anchors(&[d])?;}
        let groups=loss_groups_diagnostic_referenced(&initial_replay,&self.select_outcomes(outcome_indices)?,&self.credits,&self.measurements,self.epoch,Some(&mut relative_before),&score_reference)?;
        drop(initial_replay);
        for &id in outcome_indices {let o=&self.outcomes[id];if o.epoch==self.epoch{let (source,baseline,count)=if let Some(b)=o.baseline{(if o.correction{"actual_prior_listener_state"}else{"prior_actual_history"},b,o.baseline_count)}else{("zero_no_independent_reference",0.,0)};let source=if o.policy_category()==1{format!("physical_policy_{source}")}else{source.into()};self.record(EventKind::TaskCreditBaseline{action:o.action,source,baseline,reference_count:count});}}

        let outcomes:Vec<_>=outcome_indices.iter().map(|&i|&self.outcomes[i]).collect();
        let ops=&self.replay_ops;let initial=&self.replay_initial_working;let persist=&self.replay_initial_persistent;
        let credits=&self.credits;let measured=&self.measurements;let epoch=self.epoch;let residual=self.model.residual_strength;let geometry=self.model.operator_version;
        let plan=ReplayPlan::from_actual(self,outcome_indices,None)?;let mut report=verified_step_same_replay(&mut self.model.parameters,optimizer,&groups,|params|{
            let candidate=Model::new_at(params.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),residual,geometry)?;
            let replay=replay_history_planned(&candidate,initial,persist,ops,true,Some(&plan))?;
            let groups=loss_groups_diagnostic_referenced(&replay,&outcomes,credits,measured,epoch,Some(&mut relative_after),&score_reference)?;
            verified_loss_vector(groups)
        })?;
        report.relative_before=relative_before;if report.accepted{report.relative_after=relative_after;}self.learning_committed(report.accepted,outcome_indices)?;Ok(report)
    }
    /// One optimizer transaction, shared storage, independent actual histories.
    /// Row-specific counts are pooled before any objective normalization.
    pub fn learn_contexts(rows:&mut [Session],optimizer:&mut OptimizerState,indices:&[Vec<usize>])->R<UpdateReport>{Self::learn_contexts_with_motor_cv(rows,optimizer,indices,0)}
    pub fn learn_contexts_with_motor_cv(rows:&mut [Session],optimizer:&mut OptimizerState,indices:&[Vec<usize>],fixed_opportunities:usize)->R<UpdateReport>{
        if rows.is_empty(){return Err("empty shared actual logical window".into())}
        let device=rows[0].model.parameters.values().next().ok_or("shared actual model missing parameters")?.device();
        let host_staged=device.is_cuda()&&rows[0].working.device()==Device::Cpu;
        let credit_tile=std::env::var("UNDEFINED_REPLAY_TILE").ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(256).clamp(1,1024);
        if host_staged{
            // Actual GPU settlement was completed before host storage.
            for row in rows.iter(){row.require_closed_fact_storage()?;}
        }else{Self::settle_expression_credits(rows,credit_tile)?;}
        Self::audit_shared(rows)?;
        if rows.len()!=indices.len(){return Err("one independent receipt list per context required".into());}
        if rows[0].model.operator_version!=optimizer.native_geometry_version{return Err("shared learner relation version differs from optimizer".into())}
        // Receipt validation AND at least one true fresh outcome or
        // acquired measurement are required before any CV calculation.
        for (r,ids) in rows.iter().zip(indices){r.select_shared_receipts(ids)?;}
        let genuine=rows.iter().zip(indices).map(|(row,ids)|!ids.is_empty()||row.has_unlearned_measurements()).collect::<Vec<_>>();
        if !genuine.iter().any(|v|*v){return Err("no fresh actual batch evidence".into());}
        // Independent context results from this exact frozen parameter
        // window are a post-hoc action-independent control variate. They
        // are never fed into decisions or H. Keep this coefficient fixed
        // throughout all candidate evaluations and exclude the whole own row.
        let mut context_means=Vec::with_capacity(rows.len());
        for (row,ids) in rows.iter().zip(indices){let mut losses:[Vec<f64>;2]=[Vec::new(),Vec::new()];let mut seen=BTreeSet::new();
            for &id in ids{if !seen.insert(id)||id>=row.outcomes.len()||row.learned_outcomes.contains(&id){return Err("invalid actual independent baseline receipt".into());}let o=&row.outcomes[id];if o.epoch==row.epoch&&!o.correction{losses[o.policy_category()].push(o.policy_loss());}}
            context_means.push(losses.map(|v|if v.is_empty(){None}else{Some(v.iter().sum::<f64>()/v.len() as f64)}));
        }
        let independent=category_context_baselines(&context_means);
        for (i,row) in rows.iter_mut().enumerate(){for &id in &indices[i]{
            let o=&row.outcomes[id];if o.epoch!=row.epoch{continue;}
            let (source,baseline,reference_count)=if let Some(b)=o.baseline{(if o.correction{"actual_prior_listener_state"}else{"prior_actual_history"},b,o.baseline_count)}
                else if let Some((b,n))=independent[i][o.policy_category()]{("independent_context_loo",b,n)}else{("zero_no_independent_reference",0.,0)};
            let source=if o.policy_category()==1{format!("physical_policy_{source}")}else{source.into()};
            row.record(EventKind::TaskCreditBaseline{action:o.action,source,baseline,reference_count});
        }}
        // Every raw proposal actually sampled in the declared echo protocol
        // is eligible independent of subsequent execution/scoring. Other
        // contexts provide real Y only; no own-row outcome enters B0/B1.
        let mut cv_facts=Vec::<MotorCvFact>::new();
        if fixed_opportunities>0{
            for (i,row) in rows.iter().enumerate(){
                let mut observed=BTreeMap::new();
                for o in row.select_shared_receipts(&indices[i])?{if o.epoch!=row.epoch{continue}
                    for receipt in &o.credit_receipts{if row.motor_cv_registered.contains_key(&receipt.decision_id){
                        if o.physical_policy_loss.is_none(){return Err("declared echo CV scored without true graded physical consequence".into())}
                        if observed.insert(receipt.decision_id,o.policy_loss()).is_some(){return Err("one registered CV proposal assigned two true outcomes".into())}
                    }}
                }
                for (&id,r) in &row.motor_cv_registered{cv_facts.push(MotorCvFact{row:i,proposal:id,phase:r.scope.phase,base:r.scope.base.or(independent[i][1].map(|(b,_)|b)).unwrap_or(0.),actual_intervenes:r.intervenes,observed:observed.get(&id).copied()});}
            }
        }
        let (cv_by_row,cv_diag)=leave_row_out(&cv_facts)?;
        let cv_active=!cv_by_row.is_empty();
        if cv_active&&fixed_opportunities==0{return Err("registered motor CV missing predeclared fixed normalization".into())}
        // Report factual coefficient comparison separately from true gradient
        // or external capability. K was fixed by the environment before draws.
        if !cv_facts.is_empty(){
            println!("actual motor CV fixed K={fixed_opportunities}; independent factual coefficient diagnostic {}",serde_json::to_string(&cv_diag).map_err(|e|e.to_string())?);
            rows[0].record(EventKind::ActualMotorCvWindow{fixed_opportunities,registered:cv_diag.registered,eligible:cv_diag.eligible,scored:cv_diag.scored,unscored:cv_diag.unscored,eligible_scored:cv_diag.eligible_scored,eligible_unscored:cv_diag.eligible_unscored,original_c2:cv_diag.original_c2_sum,residual_c2:cv_diag.residual_c2_sum,branch_support:cv_diag.branch_support});
            for f in &cv_facts{let b=cv_by_row.get(&f.row).and_then(|m|m.get(&f.proposal));rows[f.row].record(EventKind::ActualMotorCvReceipt{proposal:f.proposal,phase:f.phase,actual_intervenes:f.actual_intervenes,original_base:f.base,actual_outcome:f.observed,b0:b.map(|x|x.b0),b1:b.map(|x|x.b1),other_n0:b.map_or(0,|x|x.n0),other_n1:b.map_or(0,|x|x.n1)});}
        }
        let active=genuine.iter().enumerate().map(|(i,&real)|real||cv_by_row.get(&i).is_some_and(|m|!m.is_empty())).collect::<Vec<_>>();
        println!("actual shared evidence scope: contexts={} genuine={} cv_only={} inactive={}",rows.len(),genuine.iter().filter(|&&x|x).count(),active.iter().zip(&genuine).filter(|&(&a,&g)|a&&!g).count(),active.iter().filter(|&&x|!x).count());
        // One frozen dependency closure per active independent context;
        // all candidate evaluations use these same actual receipt facts.
        let plans=rows.iter().zip(indices).zip(&active).enumerate().filter_map(|(i,((row,ids),&has))|if has{Some(ReplayPlan::from_actual_with_fallback(row,ids,independent[i].map(|v|v.map(|(b,_)|b))).map(|mut p|{if let Some(m)=cv_by_row.get(&i){p.credit.extend(m.keys().copied());}p}))}else{None}).collect::<R<Vec<_>>>()?;
        let mut pruned_proposals=0;let mut pruned_seeds=0;let mut pi=0;
        for (row,&has) in rows.iter().zip(&active){if !has{continue}let plan=&plans[pi];pi+=1;for op in &row.replay_ops{match op{
            ReplayOp::Proposal{action,sampled,..} if !plan.need_prediction(*action)&&!plan.need_port_motor(*action)&&!(*sampled&&plan.need_credit(*action))=>pruned_proposals+=1,
            ReplayOp::OriginSeed{action,..} if !plan.need_prediction(*action)&&!plan.need_port_motor(*action)=>pruned_seeds+=1,_=>{}
        }}}
        let schedule_rows=rows.iter().zip(&active).filter_map(|(r,&has)|has.then_some(r)).collect::<Vec<_>>();let whole_schedule=ReplaySchedule::compile(&schedule_rows,Some(&plans))?;drop(schedule_rows);let tile_schedules=std::cell::RefCell::new(BTreeMap::<(usize,usize),Arc<ReplaySchedule>>::new());
        let replay_diagnostic=std::cell::RefCell::new(None::<RelativeDiagnostics>);let initial_motor_evidence=std::cell::RefCell::new(None::<MotorConditionEvidence>);let initial_risk_evidence=std::cell::RefCell::new(None::<RiskConditionEvidence>);
        let probe_signed=rows[0].model.operator_version<20||std::env::var("UNDEFINED_VERIFY_SYSTEM_GRAPH").ok().as_deref()==Some("1");
        let score_references=std::cell::RefCell::new(BTreeMap::<usize,ScoreReference>::new());let listener_anchor_stats=std::cell::RefCell::new(Vec::<Tensor>::new());
        let global_support=std::cell::RefCell::new(BTreeMap::<String,f64>::new());let early_baseline=std::cell::RefCell::new(None::<(JointEvidencePlan,f64)>);let early_rejection=std::cell::RefCell::new(None::<crate::learn::CandidateLowerBound>);let signed_mass=std::cell::RefCell::new(SignedMass::new());let signed_terms=std::cell::RefCell::new(Vec::<(usize,PooledLossGroup)>::new());let cv_terms=std::cell::RefCell::new(Vec::<CvMetricTerm>::new());
        let metric_scales=|plan:&JointEvidencePlan|->R<(f64,f64)>{
            if !cv_active{return Ok((0.,0.))}
            let mass=signed_mass.borrow();let d=mass.get("actual_task_credit").map(|x|x.1).unwrap_or(0.);
            let w=plan.weights.get("actual_task_credit").copied().unwrap_or(0.);
            let w0=plan.weights.get("actual_task_credit_cv").copied().ok_or("missing independent fixed motor CV weight")?;
            if fixed_opportunities==0||!w0.is_finite()||w0!=0.05||!w.is_finite()||d<=0.{return Err("invalid real/original and independently fixed CV normalization".into())}
            Ok((w/d,w0/fixed_opportunities as f64))
        };
        let metric_mass=|plan:&JointEvidencePlan|->R<[f64;3]>{
            let mut total=weighted_signed_mass(plan,&signed_mass.borrow())?;
            if cv_active{let(a,k)=metric_scales(plan)?;for f in &cv_facts{if let Some(b)=cv_by_row.get(&f.row).and_then(|m|m.get(&f.proposal)){let c=f.observed.map_or(0.,|y|y-f.base);let ba=if f.actual_intervenes{b.b1}else{b.b0};let q=a*c-k*ba;if q>0.{total[0]+=q}else if q<0.{total[1]-=q}}}}
            Ok(total)
        };
        let metric_parts=|plan:&JointEvidencePlan|->R<Vec<(usize,Tensor)>>{
            let mut terms=signed_part_scores(plan,std::mem::take(&mut *signed_terms.borrow_mut()),&signed_mass.borrow())?;
            if cv_active{let(a,k)=metric_scales(plan)?;let mut groups:[Vec<Tensor>;2]=[vec![],vec![]];
                for v in std::mem::take(&mut *cv_terms.borrow_mut()){let q=a*v.c-k*v.b;if q!=0.{groups[usize::from(q<0.)].push(v.phi*q);}}
                for (part,values) in groups.into_iter().enumerate(){if !values.is_empty(){let t=Tensor::stack(&values,0).sum(Kind::Double);if let Some((_,old))=terms.iter_mut().find(|(p,_)|*p==part){*old=&*old+t;}else{terms.push((part,t));}}}terms.sort_by_key(|(p,_)|*p);
            }
            Ok(terms)
        };
                let joint_opportunity_share=if fixed_opportunities>0&&rows.iter().any(|r|r.outcomes.iter().any(|o|o.epoch==r.epoch&&o.echo_cv_protocol)||!r.motor_cv_registered.is_empty()){
            Some(fixed_opportunities as f64/active.iter().filter(|&&x|x).count().max(1) as f64)
        }else{None};
        let calculate_budgeted=|rows:&[Session],model:&Model,budget:Option<u64>,collect_motor:bool,capture_score:bool|->R<Vec<LossGroup>>{
            let mut batches=Vec::new();let mut scores=SignedScoreArena::default();
            let active_rows=rows.iter().zip(&active).filter_map(|(r,&has)|if has{Some(r)}else{None}).collect::<Vec<_>>();
            let mut motor=MotorMomentCollector::default();let mut risk=RiskConditionCollector::default();let (replayed,_widths)=replay_batch_scheduled(model,&active_rows,true,Some(&plans),budget,collect_motor.then_some(&mut motor),0,&whole_schedule)?;
            let mut replays=replayed.iter();
            for (i,((row,ids),&has)) in rows.iter().zip(indices).zip(&active).enumerate(){if !has{continue;}
                let outcomes=row.select_shared_receipts(ids)?;
                let replay=replays.next().ok_or("missing independent candidate replay row")?;
                if collect_motor{risk.observe(i,replay,&outcomes)?;}
                if capture_score{if let Some(d)=listener_anchor_diagnostic(replay){listener_anchor_stats.borrow_mut().push(d);}let mut r=ScoreReference::from_replay(replay);r.cv=cv_by_row.get(&i).cloned().unwrap_or_default();score_references.borrow_mut().insert(i,r);}
                let references=score_references.borrow();let reference=references.get(&i).ok_or("missing frozen context score reference")?;
                match loss_groups_pooled_arena(replay,&outcomes,&row.credits,&row.measurements,row.epoch,independent[i].map(|v|v.map(|(b,_)|b)),reference,&mut scores,joint_opportunity_share){Ok(g)=>batches.push(g),Err(e) if e=="no matching real current-epoch prediction/decision/measurement objectives"=>{},Err(e)=>return Err(e)}}
            let (g,mass,parts,cv)=scores.finish_with_cv(Some(model),capture_score,cv_active,fixed_opportunities as f64,probe_signed&&capture_score)?;if capture_score{*signed_mass.borrow_mut()=mass;}*signed_terms.borrow_mut()=parts;*cv_terms.borrow_mut()=cv;batches.push(g);if let Some(g)=relative_group_diagnostic(active_rows.iter().zip(&replayed).enumerate().map(|(i,(row,rep))|(i,rep,row.epoch)),Some(&mut *replay_diagnostic.borrow_mut())){batches.push(vec![g]);}
            let result=pool_loss_groups(&batches)?;
            if collect_motor{let mut denominators=BTreeMap::new();for b in &batches{for g in b{*denominators.entry(g.name.clone()).or_insert(0.)+=g.denominator;}}*global_support.borrow_mut()=denominators.clone();let plan=JointEvidencePlan::new(result.iter().map(|g|g.name.clone()))?;*initial_risk_evidence.borrow_mut()=risk.finish(&denominators,&plan.weights,fixed_opportunities)?;*initial_motor_evidence.borrow_mut()=match std::panic::catch_unwind(std::panic::AssertUnwindSafe(||motor.finish(&denominators,&plan.weights))){Ok(Ok(v))=>v,Ok(Err(e))=>{eprintln!("optional actual motor curvature unavailable: {e}");None},Err(_)=>{eprintln!("optional actual motor curvature finalization panic");None}};}
            Ok(result)
        };
        let calculate=|rows:&[Session],model:&Model|calculate_budgeted(rows,model,None,false,false);
        let active_indices=active.iter().enumerate().filter_map(|(i,&v)|v.then_some(i)).collect::<Vec<_>>();
        let grad_tile=std::env::var("UNDEFINED_GRAD_TILE").or_else(|_|std::env::var("UNDEFINED_GPU_TILE")).ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(64).clamp(1,1024);
        let replay_tile=std::env::var("UNDEFINED_REPLAY_TILE").ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(256).clamp(1,1024);
        let joint=std::env::var("UNDEFINED_LEARNING_MODE").map_or(true,|x|x=="joint");
        let mut actual_grad_tile=grad_tile;let mut actual_replay_tile=replay_tile;
        let residual=rows[0].model.residual_strength;let geometry=rows[0].model.operator_version;
        let factor_plan=if geometry>=20&&joint{Some(crate::factor_credit::FactorPlan::new(&rows[0].model.parameters,optimizer.steps)?)}else{None};let factor_evidence=std::cell::RefCell::new(None::<crate::factor_credit::FactorEvidence>);
        // Same frozen actual plans and references for every pass. A tile
        // holds independent states only; each row's event order is unchanged.
        let schedule_for=|rows:&[Session],start:usize,end:usize|->R<Arc<ReplaySchedule>>{
            if let Some(s)=tile_schedules.borrow().get(&(start,end)){return Ok(s.clone())}
            let rr=active_indices[start..end].iter().map(|&i|&rows[i]).collect::<Vec<_>>();let s=Arc::new(ReplaySchedule::compile(&rr,Some(&plans[start..end]))?);tile_schedules.borrow_mut().insert((start,end),s.clone());Ok(s)
        };
        let fact_common=if host_staged{let(mut a,mut b)=(grad_tile,replay_tile);while b!=0{let c=a%b;a=b;b=c;}a.max(1)}else{1};let fact_cache_limit=std::env::var("UNDEFINED_HOST_FACT_CACHE_MIB").ok().and_then(|s|s.parse::<usize>().ok()).unwrap_or(512).saturating_mul(1024*1024);let fact_pipeline=std::cell::RefCell::new(fact_storage::ReplayFactPipeline::new(fact_cache_limit));
        let materialize_host=|rows:&[Session],start:usize,end:usize|->R<Vec<Session>>{let mut pipe=fact_pipeline.borrow_mut();let mut own=Vec::with_capacity(end-start);let refs=|a:usize,b:usize|active_indices[a..b].iter().map(|&i|&rows[i]).collect::<Vec<_>>();for a in (start..end).step_by(fact_common){let b=(a+fact_common).min(end);own.extend(pipe.materialize((a,b),&refs(a,b),device)?);if b==end&&b<active_indices.len(){let q=(b+fact_common).min(active_indices.len());pipe.prefetch((b,q),&refs(b,q))?;}}Ok(own)};
        let tile_replay=|rows:&[Session],model:&Model,start:usize,end:usize|->R<Vec<FixedReplay>>{
            let schedule=schedule_for(rows,start,end)?;
            // One GPU microbatch contains the immutable actual replay facts,
            // never any newly executed or predicted external result.
            let materialized=if host_staged{materialize_host(rows,start,end)?}else{Vec::new()};
            let rr=if host_staged{materialized.iter().collect::<Vec<_>>()}else{active_indices[start..end].iter().map(|&i|&rows[i]).collect::<Vec<_>>()};
            replay_batch_scheduled(model,&rr,true,Some(&plans[start..end]),None,None,start,&schedule).map(|v|v.0)
        };
        let tile_groups=|rows:&[Session],model:&Model,start:usize,replayed:&[FixedReplay],capture_score:bool,local_motor_chart:bool|->R<Vec<PooledLossGroup>>{
            let mut terms=Vec::new();let mut scores=SignedScoreArena::default();
            for (j,replay) in replayed.iter().enumerate(){let i=active_indices[start+j];let row=&rows[i];let outcomes=row.select_shared_receipts(&indices[i])?;
                if capture_score{if let Some(d)=listener_anchor_diagnostic(replay){listener_anchor_stats.borrow_mut().push(d);}let mut r=ScoreReference::from_replay(replay);r.cv=cv_by_row.get(&i).cloned().unwrap_or_default();score_references.borrow_mut().insert(i,r);}
                let references=score_references.borrow();let global=references.get(&i).ok_or("missing frozen tile score reference")?;let local=if local_motor_chart{Some(global.local_motor_chart(replay)?)}else{None};let reference=local.as_ref().unwrap_or(global);
                match loss_groups_pooled_arena(replay,&outcomes,&row.credits,&row.measurements,row.epoch,independent[i].map(|v|v.map(|(b,_)|b)),reference,&mut scores,joint_opportunity_share){Ok(mut g)=>terms.append(&mut g),Err(e) if e=="no matching real current-epoch prediction/decision/measurement objectives"=>{},Err(e)=>return Err(e)}
            }
            let (g,mass,parts,cv)=scores.finish_with_cv(Some(model),capture_score||local_motor_chart,cv_active,if start==0{fixed_opportunities as f64}else{0.},probe_signed&&(capture_score||local_motor_chart))?;if capture_score{add_signed_mass(&mut *signed_mass.borrow_mut(),mass);}*signed_terms.borrow_mut()=parts;*cv_terms.borrow_mut()=cv;terms.extend(g);
            // Multiple rows may provide the same name. Sum numerators and
            // actual denominators before passing a tile to the joint plan.
            let mut grouped:BTreeMap<String,(Vec<Tensor>,f64)>=BTreeMap::new();
            for g in terms{let v=grouped.entry(g.name).or_insert((Vec::new(),0.));v.0.push(g.numerator);v.1+=g.denominator;}
            Ok(grouped.into_iter().map(|(name,(terms,denominator))|PooledLossGroup{name,numerator:Tensor::stack(&terms,0).sum(terms[0].kind()),denominator}).collect())
        };
        let all_tiled=|rows:&[Session],model:&Model,width:usize,collect_motor:bool|->R<(Vec<LossGroup>,BTreeMap<String,f64>,RelativeReference)>{
            tch::no_grad(||->R<_>{
                let mut groups=Vec::new();let mut collector=RelativeCollector::new();let mut motor=MotorMomentCollector::default();let mut risk=RiskConditionCollector::default();
                if collect_motor{signed_mass.borrow_mut().clear();}
                for start in (0..active_indices.len()).step_by(width){let end=(start+width).min(active_indices.len());let replayed=if collect_motor{let materialized=if host_staged{materialize_host(rows,start,end)?}else{Vec::new()};let rr=if host_staged{materialized.iter().collect::<Vec<_>>()}else{active_indices[start..end].iter().map(|&i|&rows[i]).collect::<Vec<_>>()};let schedule=schedule_for(rows,start,end)?;replay_batch_scheduled(model,&rr,true,Some(&plans[start..end]),None,Some(&mut motor),start,&schedule)?.0}else{tile_replay(rows,model,start,end)?};
                    groups.push(tile_groups(rows,model,start,&replayed,collect_motor,false)?);if !collect_motor&&end<active_indices.len(){if let Some((plan,old))=early_baseline.borrow().as_ref(){if let Some(lb)=candidate_partial_lower_bound(plan,&global_support.borrow(),&signed_mass.borrow(),&groups,active_indices.len())?{if lb>*old{*early_rejection.borrow_mut()=Some(crate::learn::CandidateLowerBound{objective:None,lower_bound:lb,processed_rows:end,total_rows:active_indices.len(),reason:"strict same factual tiled objective lower bound".into()});return Ok((Vec::new(),BTreeMap::new(),RelativeReference::new()));}}}}
                    let risk_start=risk.features.len();for (j,replay) in replayed.iter().enumerate(){let i=active_indices[start+j];collect_relative(&mut collector,i,replay,rows[i].epoch);if collect_motor{risk.observe(i,replay,&rows[i].select_shared_receipts(&indices[i])?)?;}}if collect_motor&&host_staged{risk.host_stage_from(risk_start)?;}
                }
                let (means,relative)=relative_reference(collector,&mut *replay_diagnostic.borrow_mut());if let Some(g)=relative{groups.push(vec![g]);}
                let mut denominators=BTreeMap::new();for tile in &groups{for g in tile{*denominators.entry(g.name.clone()).or_insert(0.)+=g.denominator;}}
                let result=pool_loss_groups(&groups)?;if collect_motor{*global_support.borrow_mut()=denominators.clone();let plan=JointEvidencePlan::new(result.iter().map(|g|g.name.clone()))?;*initial_risk_evidence.borrow_mut()=risk.finish(&denominators,&plan.weights,fixed_opportunities)?;*initial_motor_evidence.borrow_mut()=match std::panic::catch_unwind(std::panic::AssertUnwindSafe(||motor.finish(&denominators,&plan.weights))){Ok(Ok(v))=>v,Ok(Err(e))=>{eprintln!("optional actual motor curvature unavailable: {e}");None},Err(_)=>{eprintln!("optional actual motor curvature finalization panic");None}};}Ok((result,denominators,means))
            })
        };
        // Exact single-graph path: actual supports and global centered
        // relative residual are computed on the same differentiable history
        // as its one scalar covector. No separate initial replay needed.
        // Candidate verification still performs actual full fresh history.
        static MAX_SAFE_WHOLE_ROWS:std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(usize::MAX);
        let graph_setting=std::env::var("UNDEFINED_GRAPH_MODE").unwrap_or_else(|_|"auto".into());
        if !matches!(graph_setting.as_str(),"auto"|"whole"|"tiled"){return Err("unknown UNDEFINED_GRAPH_MODE".into())}
        let mut graph_mode=String::from(if host_staged{"host_staged_tiled"}else{"tiled"});let mut graph_fallback=None;let mut graph_peak=None;
        let mut graph_budget=None;let mut attempt_seconds=0.;
        let mut whole=None;let same_graph_errors=std::cell::RefCell::new(None::<(f64,f64,Vec<(f64,f64,f64)>)>);
        let initial_start=std::time::Instant::now();
        if joint&&!host_staged&&graph_setting!="tiled"&&device.is_cuda()&&active_indices.len()<=MAX_SAFE_WHOLE_ROWS.load(std::sync::atomic::Ordering::Relaxed){
            if let Some(m)=crate::device::cuda_allocator_memory(device,1){
                let reserve=(m.total/8).max(1024*1024*1024);
                // Reusable inactive cache is already included in reserved.
                // This is an allocator planning bound, not a guarantee of
                // contiguous space: the memory error path remains mandatory.
                let available=m.free.saturating_add(m.reserved.saturating_sub(m.allocated));
                let budget=m.allocated.saturating_add(available.saturating_sub(reserve));graph_budget=Some(budget);
                if available>reserve+512*1024*1024{
                    let start=std::time::Instant::now();
                    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->R<(Vec<LossGroup>,Tensor,Option<SignedMetricEvidence>,VjpReport,f64,f64)>{
                        let t=std::time::Instant::now();
                        if factor_plan.is_some(){crate::factor_credit::begin_capture()?;}let groups=calculate_budgeted(rows,&rows[0].model,Some(budget),true,true)?;
                        check_graph_budget(device,Some(budget))?;
                        let plan=JointEvidencePlan::new(groups.iter().map(|g|g.name.clone()))?;
                        let score=plan.score(&groups)?;let mass=if probe_signed{metric_mass(&plan)?}else{[0.;3]};let signed=if probe_signed{metric_parts(&plan)?}else{Vec::new()};let factor_capture=if factor_plan.is_some(){Some(crate::factor_credit::take_capture()?)}else{None};let forward=t.elapsed().as_secs_f64();
                        let t=std::time::Instant::now();let mut acc=JointGradientAccumulator::new(&rows[0].model.parameters)?;
                        let local_oracle=if std::env::var("UNDEFINED_VERIFY_SYSTEM_GRAPH").ok().as_deref()==Some("1"){
                            let mut oracle=JointGradientAccumulator::new(&rows[0].model.parameters)?;
                            oracle.add_retained_oracle_with_signed_parts(&rows[0].model.parameters,&score,&signed)?;
                            let (g,s,v)=oracle.finish_with_signed_parts()?;Some((g,signed_evidence(s,mass,&v)?))
                        }else{None};
                        let (gradient,ev,vjp)=if let (Some(plan),Some(capture))=(factor_plan.as_ref(),factor_capture){acc.add_tile_with_signed_and_factor(&rows[0].model.parameters,&score,&signed,capture,plan)?;let(g,s,v,f)=acc.finish_with_factor_evidence()?;*factor_evidence.borrow_mut()=Some(f);let ev=if probe_signed{signed_evidence(s,mass,&v)?}else{None};(g,ev,v)}else if probe_signed{acc.add_tile_with_signed_parts(&rows[0].model.parameters,&score,&signed)?;let (g,s,v)=acc.finish_with_signed_parts()?;let ev=signed_evidence(s,mass,&v)?;(g,ev,v)}else{
                            acc.add_tile(&rows[0].model.parameters,&score)?;(acc.finish()?,None,VjpReport{requested_width:1,batched_calls:0,serial_calls:usize::from(score.requires_grad()),fallback:None})
                        };if let Some((oracle_g,oracle_s))=local_oracle{let (e,domains)=signed_oracle_errors(&ev,&oracle_s)?;let ge=(&gradient-&oracle_g).norm().double_value(&[])/(1.+oracle_g.norm().double_value(&[]));*same_graph_errors.borrow_mut()=Some((ge,e,domains));}
                        let detached=groups.into_iter().map(|g|LossGroup{name:g.name,loss:g.loss.detach()}).collect::<Vec<_>>();
                        Ok((detached,gradient,ev,vjp,forward,t.elapsed().as_secs_f64()))
                    }));
                    crate::factor_credit::discard_capture();attempt_seconds=start.elapsed().as_secs_f64();graph_peak=crate::device::cuda_allocator_memory(device,0);
                    match result{
                        Ok(Ok(v))=>{graph_mode="whole_shared_graph".into();whole=Some(v);},
                        inner=>{
                            let reason=match inner{Ok(Err(e))=>e,Err(payload)=>payload.downcast_ref::<String>().cloned().or_else(||payload.downcast_ref::<&str>().map(|s|s.to_string())).unwrap_or_else(||"unknown whole-window tensor panic".into()),_=>unreachable!()};
                            let lower=reason.to_ascii_lowercase();
                            if !(reason==FULL_GRAPH_BUDGET_ERROR||lower.contains("out of memory")||lower.contains("cuda allocator telemetry unavailable")||lower.contains("allocate memory")||lower.contains("cuda error: memory allocation")){return Err(reason);}
                            if active_indices.len()==1{return Err(reason)}
                            let half=(active_indices.len()/2).max(1);actual_grad_tile=actual_grad_tile.min(half);actual_replay_tile=actual_replay_tile.min(half);graph_fallback=Some(reason);MAX_SAFE_WHOLE_ROWS.fetch_min(active_indices.len().saturating_sub(1),std::sync::atomic::Ordering::Relaxed);
                            // The failed disposable graph has already unwound;
                            // release only inactive allocator blocks, no actual
                            // state or parameter, before exact tile fallback.
                            score_references.borrow_mut().clear();listener_anchor_stats.borrow_mut().clear();signed_mass.borrow_mut().clear();signed_terms.borrow_mut().clear();*initial_motor_evidence.borrow_mut()=None;*initial_risk_evidence.borrow_mut()=None;let _=crate::device::cuda_allocator_memory(device,2);
                        }
                    }
                }else{graph_fallback=Some("insufficient real CUDA allocator headroom".into());}
            }else{graph_fallback=Some("CUDA allocator telemetry unavailable".into());}
        }else if joint&&!host_staged&&graph_setting!="tiled"&&device.is_cuda(){graph_fallback=Some("previous actual whole-window memory limit; preserve exact tiles".into());}
        // One disposable verify-system uses exactly the same actual fixed
        // history as a serial numerical oracle. Never re-execute a task or
        // update parameters during this comparison; not part of training.
        if !host_staged&&std::env::var("UNDEFINED_VERIFY_SYSTEM_GRAPH").ok().as_deref()==Some("1"){
            if active_indices.len()>16{
                // Expanded disposable verification: the full production-score
                // graph and all candidate evaluations still use ALL actual rows.
                // Only the independent forward-topology oracle is restricted
                // to at most 16 *same-history* rows to bound retained graph
                // memory. Both paths use identical fixed facts, globally
                // learned leave-context-out CV coefficients and local objective
                // pooling; never compare a subset score to a whole-window score.
                let (_,_,_,_,_,_)=whole.as_ref().ok_or("whole-window graph path not exercised on actual CUDA verification")?;
                let (same_joint,same_signed,same_domains)=same_graph_errors.borrow_mut().take().ok_or("same production graph scalar VJP oracle missing")?;
                println!("same full production graph scalar vs batched VJP: rows={}, joint={same_joint:e}, signed={same_signed:e}, domains {same_domains:?}",active_indices.len());
                if !same_joint.is_finite()||!same_signed.is_finite()||same_joint>5e-4||same_signed>5e-4{return Err(format!("same graph VJP oracle discrepancy joint={same_joint:e} signed={same_signed:e}"))}
                // Deterministic bounded verification coverage: include the
                // first factual terminal pair if present, otherwise start at
                // the first active row. Diagnostic selection never affects J.
                let pair_row=active_indices.iter().position(|&i|indices[i].iter().any(|&j|!rows[i].outcomes[j].terminal_preference_receipts.is_empty()));
                let start=pair_row.map(|i|i.min(active_indices.len()-16)).unwrap_or(0);
                let end=start+16;
                let subset=&active_indices[start..end];
                let subset_cv=cv_active&&subset.iter().any(|i|cv_by_row.get(i).is_some_and(|m|!m.is_empty()));
                let oracle_subset=|replayed:&[FixedReplay]|->R<(Vec<VerifiedLoss>,Tensor,Option<SignedMetricEvidence>)>{
                    if replayed.len()!=subset.len(){return Err("independent oracle subset history count differs".into())}
                    let mut terms=Vec::new();let mut scores=SignedScoreArena::default();
                    let refs=score_references.borrow();
                    for (&i,replay) in subset.iter().zip(replayed){let row=&rows[i];let outcomes=row.select_shared_receipts(&indices[i])?;
                        let global=refs.get(&i).ok_or("missing same actual subset score reference")?;let local=global.local_motor_chart(replay)?;
                        match loss_groups_pooled_arena(replay,&outcomes,&row.credits,&row.measurements,row.epoch,independent[i].map(|v|v.map(|(b,_)|b)),&local,&mut scores,joint_opportunity_share){Ok(g)=>terms.push(g),Err(e) if e=="no matching real current-epoch prediction/decision/measurement objectives"=>{},Err(e)=>return Err(e)}
                    }
                    drop(refs);
                    // The original whole-window K is fixed before sampling
                    // and identical on both independent diagnostic paths.
                    let (g,mass,parts,cv)=scores.finish_with_cv(Some(&rows[0].model),true,subset_cv,fixed_opportunities as f64,true)?;
                    terms.push(g);if let Some(r)=relative_group(subset.iter().zip(replayed).enumerate().map(|(i,(&row,rep))|(i,rep,rows[row].epoch))){terms.push(vec![r]);}
                    let reference=pool_loss_groups(&terms)?;let plan=JointEvidencePlan::new(reference.iter().map(|g|g.name.clone()))?;
                    let mut factors=weighted_signed_mass(&plan,&mass)?;let mut signed=signed_part_scores(&plan,parts,&mass)?;
                    if subset_cv{
                        let den=mass.get("actual_task_credit").map(|x|x.1).unwrap_or(0.);
                        let w=plan.weights.get("actual_task_credit").copied().unwrap_or(0.);
                        let w0=plan.weights.get("actual_task_credit_cv").copied().ok_or("subset missing fixed motor CV weight")?;
                        if den<=0.||fixed_opportunities==0||w0!=0.05{return Err("invalid subset factual CV normalization".into())}
                        let (a,k)=(w/den,w0/fixed_opportunities as f64);
                        let mut groups:[Vec<Tensor>;2]=[vec![],vec![]];
                        for v in cv{let q=a*v.c-k*v.b;if q!=0.{let p=usize::from(q<0.);factors[p]+=q.abs();groups[p].push(v.phi*q);}}
                        for (p,values) in groups.into_iter().enumerate(){if !values.is_empty(){let t=Tensor::stack(&values,0).sum(Kind::Double);if let Some((_,old))=signed.iter_mut().find(|(j,_)|*j==p){*old=&*old+t;}else{signed.push((p,t));}}}signed.sort_by_key(|(p,_)|*p);
                    }
                    let vals=reference.iter().map(|g|Ok(VerifiedLoss{name:g.name.clone(),value:scalar(&g.loss.reshape([]))?})).collect::<R<Vec<_>>>()?;
                    let mut acc=JointGradientAccumulator::new(&rows[0].model.parameters)?;
                    acc.add_oracle_with_signed_parts(&rows[0].model.parameters,&plan.score(&reference)?,&signed)?;
                    let (gradient,s,vjp)=acc.finish_with_signed_parts()?;Ok((vals,gradient,signed_evidence(s,factors,&vjp)?))
                };
                let (batch_groups,batch_grad,batch_signed)={let replayed=tile_replay(rows,&rows[0].model,start,end)?;oracle_subset(&replayed)?};
                let (serial_groups,serial_grad,serial_signed)={let mut replayed=Vec::new();for (i,&row) in subset.iter().enumerate(){let r=&rows[row];replayed.push(replay_history_planned(&rows[0].model,&r.replay_initial_working,&r.replay_initial_persistent,&r.replay_ops,true,Some(&plans[start+i]))?);}oracle_subset(&replayed)?};
                let (signed_variation,domains)=signed_oracle_errors(&batch_signed,&serial_signed)?;
                let mut objective=0f64;
                for a in &batch_groups{let b=serial_groups.iter().find(|g|g.name==a.name).ok_or("subset objective support changed")?;objective=objective.max((a.value-b.value).abs()/(1.+b.value.abs()));}
                if batch_groups.len()!=serial_groups.len(){return Err("same subset objective count changed".into())}
                let variation=(&batch_grad-&serial_grad).norm().double_value(&[])/(1.+serial_grad.norm().double_value(&[]));
                println!("actual frozen CUDA same-history bounded cross-forward oracle: subset positions {start}..{end}, pair_row={pair_row:?}, {} objective groups, normalized objective={objective:e}, covector={variation:e}, signed={signed_variation:e}, domains={domains:?}; full actual candidate rows={}",serial_groups.len(),active_indices.len());
                if !signed_variation.is_finite()||signed_variation>5e-4||!objective.is_finite()||objective>5e-4||!variation.is_finite()||variation>5e-4{return Err(format!("actual same-subset cross-forward discrepancy objective={objective:e} covector={variation:e} signed={signed_variation:e}"))}
            }else{
            let (actual_groups,actual_grad,actual_signed,_,_,_)=whole.as_ref().ok_or("whole-window graph path not exercised on actual CUDA verification")?;
            let mut replayed=Vec::new();for (i,&row) in active_indices.iter().enumerate(){
                let r=&rows[row];replayed.push(replay_history_planned(&rows[0].model,&r.replay_initial_working,&r.replay_initial_persistent,&r.replay_ops,true,Some(&plans[i]))?);
            }
            let mut groups=vec![tile_groups(rows,&rows[0].model,0,&replayed,false,true)?];
            if let Some(r)=relative_group(active_indices.iter().zip(&replayed).enumerate().map(|(i,(&row,rep))|(i,rep,rows[row].epoch))){groups.push(vec![r]);}
            let reference=pool_loss_groups(&groups)?;
            let plan=JointEvidencePlan::new(reference.iter().map(|g|g.name.clone()))?;let mut acc=JointGradientAccumulator::new(&rows[0].model.parameters)?;
            let signed=metric_parts(&plan)?;
            acc.add_oracle_with_signed_parts(&rows[0].model.parameters,&plan.score(&reference)?,&signed)?;let (gradient,s,vjp)=acc.finish_with_signed_parts()?;
            let oracle_signed=signed_evidence(s,metric_mass(&plan)?,&vjp)?;
            let (same_joint,same_signed,same_domains)=same_graph_errors.borrow_mut().take().ok_or("same production graph scalar VJP oracle missing")?;
            let (signed_variation,signed_domain_errors)=signed_oracle_errors(actual_signed,&oracle_signed)?;
            println!("same production graph scalar vs batched VJP: joint={same_joint:e}, signed={same_signed:e}, domains absolute/norm/normalized {same_domains:?}");
            // Compare initial serial likelihoods to the SAME actual frozen
            // shared reference; no re-centering, threshold change, or
            // independent task re-execution. Record the scale of physical
            // numerical disagreement before enforcing the original guard.
            let mut density_drift=Vec::new();let mut batch_fact_mu=Vec::new();let mut serial_fact_mu=Vec::new();let mut batch_serial_mu=Vec::new();let mut sigma_delta=Vec::new();let mut discrete_delta=Vec::new();
            let mut actual_h=Vec::new();let mut batch_h=Vec::new();let mut serial_h=Vec::new();let refs=score_references.borrow();
            for (&row,r) in active_indices.iter().zip(&replayed){let f=refs.get(&row).ok_or("missing oracle actual reference")?;
                for (id,m) in &r.motor_scores{let b=f.motor.get(id).ok_or("missing oracle factual motor sample")?;let actual=rows[row].predictions.get(id).ok_or("missing actual motor intention fact for oracle")?;
                    if !m.raw_fact.equal(&b.raw_fact)||!m.mean_fact.equal(&b.mean_fact)||!m.scale_fact.equal(&b.scale_fact){return Err("actual motor fact differs across fixed history graphs".into())}
                    batch_fact_mu.push(&b.mean_ref-&b.mean_fact);serial_fact_mu.push(&m.mean-&b.mean_fact);batch_serial_mu.push(&m.mean-&b.mean_ref);sigma_delta.push(&m.scale-&b.scale_fact);discrete_delta.push(&m.conditional-&b.conditional_ref);
                    actual_h.push(actual.motor_intent.shallow_clone());batch_h.push(b.intent_audit.as_ref().ok_or("missing frozen production motor state")?.shallow_clone());serial_h.push(m.intent_audit.as_ref().ok_or("missing frozen serial motor state")?.shallow_clone());
                }
                for (map,base) in [(&r.credits,&f.full),(&r.geometry_credits,&f.geometry)]{
                    for (id,x) in map{let p=base.get(id).ok_or("actual oracle density support changed")?;density_drift.push((x.to_kind(Kind::Double)-p).abs().reshape([]));}
                }
            }
            drop(refs);
            let (h_b,h_s,h_bs,view_b,view_s,view_bs)=if actual_h.is_empty(){((0.,0.),(0.,0.),(0.,0.),(0.,0.),(0.,0.),(0.,0.))}else{tch::no_grad(||->R<_>{
                let a=Tensor::cat(&actual_h,0);let b=Tensor::cat(&batch_h,0);let c=Tensor::cat(&serial_h,0);
                let av=rows[0].model.native_read_basis(&a)?.view;let bv=rows[0].model.native_read_basis(&b)?.view;let cv=rows[0].model.native_read_basis(&c)?.view;
                Ok((actual_replay_error_stats(&[&b-&a]),actual_replay_error_stats(&[&c-&a]),actual_replay_error_stats(&[&b-&c]),actual_replay_error_stats(&[&bv-&av]),actual_replay_error_stats(&[&cv-&av]),actual_replay_error_stats(&[&bv-&cv])))
            })?};
            println!("factual motor layer oracle (max,RMS), n={}: H batch-fact {:?}, serial-fact {:?}, batch-serial {:?}; read-view {:?}/{:?}/{:?}; mu batch-fact {:?}, serial-fact {:?}, batch-serial {:?}; scale-fact {:?}; discrete batch-serial {:?}",actual_h.len(),h_b,h_s,h_bs,view_b,view_s,view_bs,actual_replay_error_stats(&batch_fact_mu),actual_replay_error_stats(&serial_fact_mu),actual_replay_error_stats(&batch_serial_mu),actual_replay_error_stats(&sigma_delta),actual_replay_error_stats(&discrete_delta));
            let density=if density_drift.is_empty(){(0.,0.)}else{let x=Tensor::stack(&density_drift,0);(x.max().double_value(&[]),x.square().mean(Kind::Double).sqrt().double_value(&[]))};
            let mut max_loss_error=0f64;
            for a in actual_groups{let b=reference.iter().find(|g|g.name==a.name).ok_or("actual graph reference objective support changed")?;
                let av=scalar(&a.loss.reshape([]))?;let bv=scalar(&b.loss.reshape([]))?;max_loss_error=max_loss_error.max((av-bv).abs()/(1.+bv.abs()));}
            if actual_groups.len()!=reference.len(){return Err("actual graph reference objective count changed".into())}
            let variation=(actual_grad-&gradient).norm().double_value(&[])/(1.+gradient.norm().double_value(&[]));
            println!("actual same-reference oracle diagnostic: signed domains (absolute difference, serial norm, normalized difference) {:?}; actual log-density drift max {:.9e}, rms {:.9e}; whole raw covector absolute {:.9e}, serial norm {:.9e}; joint objective normalized {:.9e}",signed_domain_errors,density.0,density.1,(actual_grad-&gradient).norm().double_value(&[]),gradient.norm().double_value(&[]),max_loss_error);
            if !same_joint.is_finite()||!same_signed.is_finite()||same_joint>5e-4||same_signed>5e-4{return Err(format!("same graph VJP oracle discrepancy joint={same_joint:e} signed={same_signed:e}"))}if !signed_variation.is_finite()||signed_variation>5e-4{return Err(format!("actual signed covector oracle discrepancy {signed_variation:e}"))}
            if !max_loss_error.is_finite()||!variation.is_finite()||max_loss_error>5e-4||variation>5e-4{return Err(format!("actual whole graph/serial fixed-history discrepancy: objective={max_loss_error:e} covector={variation:e}"))}
            println!("actual frozen CUDA history one-graph versus serial oracle: {} objective groups, relative normalized objective error {max_loss_error:e}, actual effective covector error {variation:e}, signed covector error {signed_variation:e}, no separate task or update",reference.len());
        }
            }
        let tiled=joint&&(host_staged||active_indices.len()>actual_grad_tile.min(actual_replay_tile));if host_staged&&!joint{return Err("host factual storage requires the actual joint learner".into())}
        let (groups,precomputed,signed_metric,actual_vjp,initial_seconds,backward_seconds,tile_count)=if let Some((g,d,ev,vjp,front,back))=whole{
            (g,Some(d),ev,Some(vjp),front,back,1)
        }else if tiled{
            let (groups,denominators,means)=all_tiled(rows,&rows[0].model,actual_replay_tile,true)?;let initial_seconds=initial_start.elapsed().as_secs_f64();
            let plan=JointEvidencePlan::new(groups.iter().map(|g|g.name.clone()))?;let mass=if probe_signed{metric_mass(&plan)?}else{[0.;3]};let mut acc=JointGradientAccumulator::new(&rows[0].model.parameters)?;
            let start_clock=std::time::Instant::now();let mut count=0;let mut traversals=0;
            for start in (0..active_indices.len()).step_by(actual_grad_tile){let end=(start+actual_grad_tile).min(active_indices.len());
                if factor_plan.is_some(){crate::factor_credit::begin_capture()?;}let replayed=tile_replay(rows,&rows[0].model,start,end)?;let mut g=tile_groups(rows,&rows[0].model,start,&replayed,false,true)?;
                if let Some(&d)=denominators.get("actual_relative_expression"){let refs=active_indices[start..end].iter().zip(&replayed).map(|(&i,r)|(&rows[i],r)).collect::<Vec<_>>();if let Some(q)=relative_tile(&refs,&means,d){g.push(q);}}
                if !g.is_empty(){let score=plan.tile_score(&g,&denominators)?;if let Some(fp)=factor_plan.as_ref(){let signed=if probe_signed{metric_parts(&plan)?}else{Vec::new()};let capture=crate::factor_credit::take_capture()?;acc.add_tile_with_signed_and_factor(&rows[0].model.parameters,&score,&signed,capture,fp)?;}else if probe_signed{let signed=metric_parts(&plan)?;acc.add_tile_with_signed_parts(&rows[0].model.parameters,&score,&signed)?;}else{traversals+=usize::from(score.requires_grad());acc.add_tile(&rows[0].model.parameters,&score)?;}count+=1;}else{crate::factor_credit::discard_capture();}
            }
            let (gradient,ev,vjp)=if factor_plan.is_some(){let(g,s,v,f)=acc.finish_with_factor_evidence()?;*factor_evidence.borrow_mut()=Some(f);let ev=if probe_signed{signed_evidence(s,mass,&v)?}else{None};(g,ev,v)}else if probe_signed{let(g,s,v)=acc.finish_with_signed_parts()?;let ev=signed_evidence(s,mass,&v)?;(g,ev,v)}else{(acc.finish()?,None,VjpReport{requested_width:1,batched_calls:0,serial_calls:traversals,fallback:None})};(groups,Some(gradient),ev,Some(vjp),initial_seconds,start_clock.elapsed().as_secs_f64(),count)
        }else if joint{
            if factor_plan.is_some(){crate::factor_credit::begin_capture()?;}let groups=calculate_budgeted(rows,&rows[0].model,None,true,true)?;let front=initial_start.elapsed().as_secs_f64();
            let plan=JointEvidencePlan::new(groups.iter().map(|g|g.name.clone()))?;let mass=if probe_signed{metric_mass(&plan)?}else{[0.;3]};let signed=if probe_signed{metric_parts(&plan)?}else{Vec::new()};let score=plan.score(&groups)?;
            let clock=std::time::Instant::now();let mut acc=JointGradientAccumulator::new(&rows[0].model.parameters)?;let (gradient,ev,vjp)=if let Some(fp)=factor_plan.as_ref(){let capture=crate::factor_credit::take_capture()?;acc.add_tile_with_signed_and_factor(&rows[0].model.parameters,&score,&signed,capture,fp)?;let(g,s,v,f)=acc.finish_with_factor_evidence()?;*factor_evidence.borrow_mut()=Some(f);let ev=if probe_signed{signed_evidence(s,mass,&v)?}else{None};(g,ev,v)}else if probe_signed{acc.add_tile_with_signed_parts(&rows[0].model.parameters,&score,&signed)?;let(g,s,v)=acc.finish_with_signed_parts()?;let ev=signed_evidence(s,mass,&v)?;(g,ev,v)}else{acc.add_tile(&rows[0].model.parameters,&score)?;(acc.finish()?,None,VjpReport{requested_width:1,batched_calls:0,serial_calls:usize::from(score.requires_grad()),fallback:None})};
            let groups=groups.into_iter().map(|g|LossGroup{name:g.name,loss:g.loss.detach()}).collect();
            (groups,Some(gradient),ev,Some(vjp),front,clock.elapsed().as_secs_f64(),1)
        }else{let groups=calculate_budgeted(rows,&rows[0].model,None,false,true)?;(groups,None,None,None,initial_start.elapsed().as_secs_f64(),0.,0)};
        if host_staged&&std::env::var("UNDEFINED_VERIFY_SYSTEM_GRAPH").ok().as_deref()==Some("1"){
            // Disposable independent oracle: the original exact real histories
            // are replayed serially on CUDA, no new actual sampling. Only the
            // ordinary sixteen-row verifier uses the whole serial reference.
            if active_indices.len()>16{return Err("host-staged serial oracle requires its bounded 16-context factual verification window".into())}
            let materialized=Session::materialize_actual_replay_tile(&active_indices.iter().map(|&i|&rows[i]).collect::<Vec<_>>(),device)?;
            let mut scalar_replays=Vec::new();for (i,r) in materialized.iter().enumerate(){scalar_replays.push(replay_history_planned(&rows[0].model,&r.replay_initial_working,&r.replay_initial_persistent,&r.replay_ops,true,Some(&plans[i]))?);}
            let mut terms=vec![tile_groups(rows,&rows[0].model,0,&scalar_replays,false,true)?];
            if let Some(g)=relative_group(active_indices.iter().zip(&scalar_replays).map(|(&i,r)|(i,r,rows[i].epoch))){terms.push(vec![g]);}
            let reference=pool_loss_groups(&terms)?;let p=JointEvidencePlan::new(reference.iter().map(|g|g.name.clone()))?;
            let score=p.score(&reference)?;let mass=metric_mass(&p)?;let parts=metric_parts(&p)?;
            let mut scalar_acc=JointGradientAccumulator::new(&rows[0].model.parameters)?;scalar_acc.add_retained_oracle_with_signed_parts(&rows[0].model.parameters,&score,&parts)?;
            let (oracle_g,oracle_parts,oracle_v)=scalar_acc.finish_with_signed_parts()?;let scalar_s=signed_evidence(oracle_parts,mass,&oracle_v)?;
            let mut multi=JointGradientAccumulator::new(&rows[0].model.parameters)?;multi.add_tile_with_signed_parts(&rows[0].model.parameters,&score,&parts)?;
            let (multi_g,multi_parts,multi_v)=multi.finish_with_signed_parts()?;let multi_s=signed_evidence(multi_parts,mass,&multi_v)?;
            let same_error=(&multi_g-&oracle_g).norm().double_value(&[])/(1.+oracle_g.norm().double_value(&[]));
            let (same_signed,_)=signed_oracle_errors(&multi_s,&scalar_s)?;
            let actual=precomputed.as_ref().ok_or("host actual tile gradient absent")?;
            let gradient_error=(actual-&oracle_g).norm().double_value(&[])/(1.+oracle_g.norm().double_value(&[]));
            let (signed_error,_)=signed_oracle_errors(&signed_metric,&scalar_s)?;
            let mut objective_error=0f64;
            if groups.len()!=reference.len(){return Err("host actual objective support differs from serial oracle".into())}
            for a in &groups{let b=reference.iter().find(|b|b.name==a.name).ok_or("host actual objective group missing from serial oracle")?;let av=scalar(&a.loss.reshape([]))?;let bv=scalar(&b.loss.reshape([]))?;objective_error=objective_error.max((av-bv).abs()/(1.+bv.abs()));}
            let errors=[same_error,same_signed,gradient_error,signed_error,objective_error];
            if errors.iter().any(|e|!e.is_finite()||*e>5e-4){return Err(format!("actual host-staged same-history CUDA oracle discrepancy {errors:?}"))}
            println!("actual host-staged fixed-history oracle: same graph J/signed {same_error:e}/{same_signed:e}, GPU tiles vs independent scalar J/signed {gradient_error:e}/{signed_error:e}, objective {objective_error:e}, only same actual facts");
        }
        report_listener_anchors(&listener_anchor_stats.borrow())?;let relative_before=replay_diagnostic.borrow().clone();
        let mut params=std::mem::take(&mut rows[0].model.parameters);
        if joint&&!cv_active&&graph_mode!="whole_shared_graph"{let plan=JointEvidencePlan::new(groups.iter().map(|g|g.name.clone()))?;let old=plan.value(&verified_loss_vector(groups.iter().map(|g|LossGroup{name:g.name.clone(),loss:g.loss.shallow_clone()}).collect())?)?;*early_baseline.borrow_mut()=Some((plan,old));}
        let candidate_relatives=std::cell::RefCell::new(Vec::<(f64,Option<RelativeDiagnostics>)>::new());let candidate_plan=if joint{Some(JointEvidencePlan::new(groups.iter().map(|g|g.name.clone()))?)}else{None};let mut candidate_replay=|p:&BTreeMap<String,Tensor>|->R<crate::learn::CandidateReplayOutcome>{
            let candidate=Model::new_at(p.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),residual,geometry)?;
            let losses=if graph_mode=="whole_shared_graph"{calculate(rows,&candidate)?}else if joint{all_tiled(rows,&candidate,actual_replay_tile,false)?.0}else{calculate(rows,&candidate)?};
            if let Some(proof)=early_rejection.borrow_mut().take(){return Ok(crate::learn::CandidateReplayOutcome::ProvenReject(proof))}let values=verified_loss_vector(losses)?;if let Some(plan)=&candidate_plan{let score=plan.value(&values)?;candidate_relatives.borrow_mut().push((score,replay_diagnostic.borrow().clone()));}Ok(crate::learn::CandidateReplayOutcome::Complete(values))
        };
        let mut screen=|p:&BTreeMap<String,Tensor>,baseline:f64|->R<bool>{
            let candidate=Model::new_at(p.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),residual,geometry)?;
            let active_rows=rows.iter().zip(&active).filter_map(|(r,&has)|has.then_some(r)).collect::<Vec<_>>();
            Ok((if graph_mode=="whole_shared_graph"{actual_port_prefix_value(&active_rows,&candidate)?}else if joint{actual_port_prefix_tiled_value(&active_rows,&candidate,actual_replay_tile)?}else{actual_port_prefix_value(&active_rows,&candidate)?}).is_none_or(|value|value<=baseline+1e-8))
        };
        let result=if let Some(gradient)=precomputed{if let Some(factor)=factor_evidence.borrow_mut().take(){crate::learn::verified_step_joint_precomputed_factor_screen_bounded(&mut params,optimizer,&groups,gradient,initial_motor_evidence.borrow_mut().take(),signed_metric,initial_risk_evidence.borrow_mut().take(),factor,&mut candidate_replay,&mut screen)}else{crate::learn::verified_step_joint_precomputed_evidence_screen_bounded(&mut params,optimizer,&groups,gradient,initial_motor_evidence.borrow_mut().take(),signed_metric,initial_risk_evidence.borrow_mut().take(),&mut candidate_replay,&mut screen)}}
            else{verified_step_same_replay_screen(&mut params,optimizer,&groups,|p|match candidate_replay(p)?{crate::learn::CandidateReplayOutcome::Complete(v)=>Ok(v),_=>Err("unexpected early reject outside joint factual candidate".into())},&mut screen)};
        rows[0].model.parameters=params;
        let mut report=result?;report.relative_before=relative_before;if report.accepted{report.relative_after=if joint{candidate_relatives.borrow().iter().rev().find(|(s,_)|Some(*s)==report.joint_score_after).and_then(|(_,d)|d.clone())}else{replay_diagnostic.borrow().clone()};}report.initial_replay_seconds=initial_seconds;report.pruned_proposals=pruned_proposals;report.pruned_origin_seeds=pruned_seeds;report.replay_graph_mode=graph_mode;report.replay_graph_fallback=graph_fallback;report.replay_graph_attempt_seconds=attempt_seconds;report.replay_graph_budget_bytes=graph_budget;report.replay_graph_peak_allocated_bytes=graph_peak.map(|m|m.peak_allocated);report.replay_graph_peak_reserved_bytes=graph_peak.map(|m|m.peak_reserved);
        if tile_count>0{report.backward_seconds=backward_seconds;if let Some(vjp)=actual_vjp{report.vjp=vjp;}else{report.vjp.serial_calls=tile_count;}}
        fact_pipeline.borrow_mut().flush()?;Self::audit_shared(rows)?;
        let codec_version=if report.accepted{Some(rows[0].model.codec()?.version)}else{None};for (row,ids) in rows.iter_mut().zip(indices){row.learning_committed_inner(report.accepted,ids,true,codec_version)?;row.motor_cv_registered.clear();}
        Ok(report)
    }
    /// The actual external environment may report one final outcome for a
    /// whole sequence of real physical actions. Earlier blocks then share
    /// that trajectory's real causal receipt; never fabricate a distinct
    /// per-block result. Pending transmissions must have really ended or have
    /// been explicitly interrupted before checkpointing the task boundary.
    pub fn finish_task(&mut self,final_outcome_index:usize,actual_ids:&[Id],time:f64)->R<()> {
        self.time(time)?;
        let final_outcome=self.outcomes.get(final_outcome_index).ok_or("final genuine external outcome required")?;
        let final_action=final_outcome.action;let outcome_seq=final_outcome.event_seq;
        let unique:BTreeSet<_>=actual_ids.iter().copied().collect();
        if unique.len()!=actual_ids.len()||!unique.contains(&final_action)||unique.iter().any(|id|self.actuals.get(id).is_none_or(|a|a.last_seq>=outcome_seq)){return Err("task closure may only resolve actual causal actions preceding the final result".into());}
        if self.committed.is_some()||self.flight.is_some()||self.proposal.is_some()||self.port_open{return Err("task still has pending real output or unfinished physical stream".into());}
        self.closed_actual_ids.extend(unique.iter().copied());self.terminal=None;self.trial_start=None;self.terminal_preference_anchors.clear();self.trial_correction=false;self.task_input=None;self.task_input_received=false;self.correction_feedback_source=None;self.correction_feedback_received=false;self.motor_cv_scope=None;self.record(EventKind::TaskResolved{final_action,actual_ids:unique.into_iter().collect()});Ok(())
    }
    /// Explicit external boundary for an unscored resource interruption.
    /// No actual outcome or autonomous terminal is invented.
    pub fn finish_unscored_task(&mut self,actual_ids:&[Id],time:f64)->R<()> {
        self.time(time)?;
        if self.wire_open()||self.proposal.is_some(){return Err("unscored task has pending real output".into());}
        if actual_ids.iter().any(|id|!self.actuals.contains_key(id)){return Err("unscored task contains unexecuted action".into());}
        for id in actual_ids { self.closed_actual_ids.insert(*id); }
        self.record(EventKind::Interrupted{action:None,reason:"external task boundary without scored outcome".into()});
        self.terminal=None;self.trial_start=None;self.terminal_preference_anchors.clear();self.trial_correction=false;self.task_input=None;self.task_input_received=false;self.correction_feedback_source=None;self.correction_feedback_received=false;self.motor_cv_scope=None;Ok(())
    }
    /// External resource/transport interruption is not an autonomous stop or a
    /// successful task. Use when there is no complete actuation, or an open
    /// stream was actually cut off; preserves all already sent fragments.
    pub fn interrupt_stream(&mut self,time:f64,reason:impl Into<String>)->R<()> {
        self.time(time)?;let reason=reason.into();
        if self.committed.is_some(){self.interrupt_output(time,reason)?;return Ok(());}
        if let Some(p)=self.proposal.take(){self.record(EventKind::Revision{discarded:p.action});}
        self.record(EventKind::Interrupted{action:None,reason});self.port=Utf8Port::new();self.port_open=false;Ok(())
    }
    pub fn actual_action_ids(&self)->Vec<Id>{self.actuals.keys().copied().collect()}
    pub fn open_actual_action_ids(&self)->Vec<Id>{self.actuals.keys().copied().filter(|id|!self.closed_actual_ids.contains(id)).collect()}
    pub fn wire_open(&self)->bool{self.port_open||self.committed.is_some()||self.flight.is_some()}
    /// Only save a continuous runtime at an actual quiescent boundary: source
    /// withdrawal is explicit, no physical effect is pending, and every actual
    /// action is resolved or interrupted. Never discard a pending optical or
    /// wire operation merely to manufacture a restorable checkpoint.
    fn validate_quiescent_export(&self)->R<()>{
        if !self.deferred.is_empty()||!self.pending_expression_credit.is_empty()||!self.pending_information_credit.is_empty(){return Err("actual event tape and expression credits must be settled before checkpoint".into());}
        if self.looking.is_some()||self.proposal.is_some()||self.committed.is_some()||self.flight.is_some()||self.port_open||self.port.finish().is_err()||!self.sources.is_empty(){return Err("runtime is not at a real quiescent physical boundary".into());}
        if self.actuals.iter().any(|(&id,a)|!self.closed_actual_ids.contains(&id)&&!a.interrupted){return Err("actual external outcome is still unresolved".into());}
        Ok(())
    }
    pub fn export_quiescent(&self)->R<RuntimeState>{
        self.validate_quiescent_export()?;
        let archive=self.sent.iter().map(|s|SentState{action:s.action,offset:s.offset,version:s.version,carrier:snapshot(&s.carrier)}).collect();
        Ok(self.export_quiescent_archive(archive))
    }
    /// The runner has closed this actual session permanently for the window.
    /// Move its private immutable ACK snapshots, never clone old GPU values.
    /// Public export remains snapshot-isolated.
    pub(crate) fn export_quiescent_moving_history(&mut self)->R<RuntimeState>{
        self.validate_quiescent_export()?;
        let archive=std::mem::take(&mut self.sent).into_iter().map(|s|SentState{action:s.action,offset:s.offset,version:s.version,carrier:s.carrier}).collect();
        Ok(self.export_quiescent_archive(archive))
    }
    /// Explicit closed-window retirement. Only the returned external audit
    /// contains raw new ACKs. No old physical signal remains in model state.
    /// Each dtype is gathered once; retain exact IEEE bits, action/offset and
    /// codec version so external truth remains inspectable. The runner writes
    /// and syncs these receipts before saving any compact child checkpoint.
    pub(crate) fn retire_closed_ack_history(rows:&mut [Session])->R<Vec<serde_json::Value>>{
        struct Group{device:Device,kind:Kind,parts:Vec<Tensor>,loc:Vec<(usize,usize,usize)>}
        let mut groups=Vec::<Group>::new();let mut records=rows.iter().map(|r|(0..r.sent.len()).map(|_|None::<serde_json::Value>).collect::<Vec<_>>()).collect::<Vec<_>>();
        for (i,row) in rows.iter().enumerate(){
            row.validate_quiescent_export()?;
            let mut offset=row.sent_base;
            for (j,sent) in row.sent.iter().enumerate(){let t=&sent.carrier;
                let shape=t.size();if sent.offset!=offset||shape.len()!=2||shape[0]<=0||shape[1]!=2||t.requires_grad()||!matches!(t.kind(),Kind::Float|Kind::Double){return Err("invalid actual retirement physical archive".into());}
                offset=offset.checked_add(shape[0] as u64).ok_or("retired physical extent overflow")?;
                let d=t.device();let k=t.kind();let gi=groups.iter().position(|g|g.device==d&&g.kind==k).unwrap_or_else(||{groups.push(Group{device:d,kind:k,parts:vec![],loc:vec![]});groups.len()-1});
                groups[gi].parts.push(t.detach().reshape([-1]));groups[gi].loc.push((i,j,t.numel()));
            }
            if offset!=row.clocks.output_pairs{return Err("closed physical archive does not reach actual cursor".into());}
        }
        fn hex(bytes:&[u8])->String{const TABLE:&[u8;16]=b"0123456789abcdef";let mut x=String::with_capacity(2*bytes.len());for &b in bytes{x.push(TABLE[(b>>4) as usize] as char);x.push(TABLE[(b&15) as usize] as char);}x}
        for g in groups{
            let flat=Tensor::cat(&g.parts,0).to_device(Device::Cpu);let mut at=0usize;
            macro_rules! write_records{($ty:ty,$dtype:expr)=>{{
                let v=Vec::<$ty>::try_from(flat).map_err(|e|e.to_string())?;
                for (i,j,n) in g.loc{let end=at+n;let values=&v[at..end];if values.iter().any(|x|!x.is_finite()){return Err("nonfinite actual closed ACK".into());}
                    let bytes=values.iter().flat_map(|x|x.to_le_bytes()).collect::<Vec<_>>();let s=&rows[i].sent[j];let sha=format!("{:x}",Sha256::digest(&bytes));
                    records[i][j]=Some(serde_json::json!({"action":s.action,"offset":s.offset,"version":s.version,"pairs":n/2,"dtype":$dtype,"carrier_sha256":sha,"raw_little_endian_hex":hex(&bytes)}));at=end;
                }
                if at!=v.len(){return Err("closed physical archive byte count mismatch".into());}
            }}}
            match g.kind{Kind::Float=>write_records!(f32,"f32"),Kind::Double=>write_records!(f64,"f64"),_=>return Err("invalid closed ACK dtype".into())}
        }
        let mut external=Vec::with_capacity(rows.len());
        for (row,records) in rows.iter_mut().zip(records){
            let records=records.into_iter().map(|r|r.ok_or("missing exact closed ACK audit")).collect::<Result<Vec<_>,_>>()?;
            let before=row.sent_base;let prior=row.retired_ack_sha256.clone();let mut chain=prior.clone();
            for r in &records{
                let dtype=match r["dtype"].as_str(){Some("f32")=>crate::checkpoint::DType::F32,Some("f64")=>crate::checkpoint::DType::F64,_=>return Err("unknown closed ACK audit dtype".into())};
                chain=Some(crate::checkpoint::append_retired_ack_sha(chain.as_deref(),r["action"].as_u64().unwrap(),r["offset"].as_u64().unwrap(),r["version"].as_u64().unwrap(),dtype,r["pairs"].as_u64().unwrap(),r["carrier_sha256"].as_str().unwrap()));
            }
            row.sent.clear();row.sent_base=row.clocks.output_pairs;row.retired_ack_sha256=chain.clone();
            external.push(serde_json::json!({"previous_retired_through":before,"retired_through":row.sent_base,"previous_ack_sha256":prior,"retired_ack_sha256":chain,"actual_closed_ack_records":records}));
        }Ok(external)
    }
    fn export_quiescent_archive(&self,archive:Vec<SentState>)->RuntimeState{
        let ids:BTreeSet<_>=self.closed_actual_ids.iter().copied().chain(self.actuals.keys().copied()).collect();
        RuntimeState{working:snapshot(&self.working),persistent:snapshot(&self.persistent),clocks:RuntimeClocks{external:self.clocks.external,internal:self.clocks.internal,eye:self.clocks.eye,output_pairs:self.clocks.output_pairs,output_time:self.clocks.output_time},next_id:self.next_id,epoch:self.epoch,next_input_pair:self.next_input_pair,next_event_seq:self.event_base+self.events.len() as u64,history_sha256:self.history_sha256.clone(),sent_base:self.sent_base,retired_ack_sha256:self.retired_ack_sha256.clone(),sent:archive,closed_actual_ids:ids.into_iter().collect(),actual_loss_sum:self.actual_loss_history().0,actual_loss_count:self.actual_loss_history().1,actual_physical_policy_loss_sum:self.physical_policy_loss_history().0,actual_physical_policy_loss_count:self.physical_policy_loss_history().1,device_service_sha:self.device_service_sha.clone()}
    }
    pub fn restore(model:Model,state:RuntimeState)->R<Self>{
        Self::restore_shared(model,state,None,false)
    }
    /// Only the closed learning stream may set owned_verified_history=true:
    /// its input came directly from load_checkpoint (CPU finite validated
    /// exact bytes), or its own previous moving export followed by the
    /// successful full save_checkpoint finite/prefix/SHA validation. No
    /// external caller-supplied state is certified by shape or pointer alone.
    /// Public restore still performs per-carrier finite checks and copies.
    pub(crate) fn restore_shared(model:Model,state:RuntimeState,shared_codec_version:Option<u64>,owned_verified_history:bool)->R<Self>{
        let mut s=Self::new_independent_shared(model,state.working,Some(state.persistent),0,shared_codec_version)?;
        let c=state.clocks;
        if !finite_time(c.external)||!finite_time(c.internal)||!finite_time(c.eye)||!finite_time(c.output_time)||state.next_id==0||state.next_event_seq==0||state.history_sha256.len()!=64{return Err("invalid quiescent event clock/history".into());}
        if state.sent_base>c.output_pairs||state.sent_base>0&&state.retired_ack_sha256.as_ref().is_none_or(|v|v.len()!=64||!v.bytes().all(|b|b.is_ascii_hexdigit())){return Err("invalid restored retired ACK cursor".into());}
        let mut offset=state.sent_base;let closed:BTreeSet<_>=state.closed_actual_ids.into_iter().collect();
        for v in state.sent {
            let shape=v.carrier.size();
            if v.offset!=offset||!closed.contains(&v.action)||shape.len()!=2||shape[1]!=2||(!owned_verified_history&&v.carrier.isfinite().all().int64_value(&[])==0){return Err("invalid actual sent history in restore".into());}
            if owned_verified_history&&(shape[0]<=0||v.carrier.requires_grad()||!matches!(v.carrier.kind(),Kind::Float|Kind::Double)){return Err("invalid certified immutable physical archive".into());}
            offset=offset.checked_add(shape[0] as u64).ok_or("actual sent extent overflow")?;
            let carrier=if owned_verified_history{v.carrier}else{snapshot(&v.carrier)};
            s.sent.push(Sent{action:v.action,offset:v.offset,version:v.version,carrier});
        }
        if offset!=c.output_pairs||closed.iter().any(|i|*i==0||*i>=state.next_id){return Err("invalid restored physical causal boundary".into());}
        s.clocks=Clocks{external:c.external,internal:c.internal,eye:c.eye,output_pairs:c.output_pairs,output_time:c.output_time};s.next_id=state.next_id;s.epoch=state.epoch;s.next_input_pair=state.next_input_pair;s.event_base=state.next_event_seq;s.events.clear();s.hashed_events=0;s.history_sha256=state.history_sha256;s.closed_actual_ids=closed;s.historical_loss_sum=state.actual_loss_sum;s.historical_loss_count=state.actual_loss_count;s.historical_physical_policy_loss_sum=state.actual_physical_policy_loss_sum;s.historical_physical_policy_loss_count=state.actual_physical_policy_loss_count;s.device_service_sha=state.device_service_sha;s.sent_base=state.sent_base;s.retired_ack_sha256=state.retired_ack_sha256;Ok(s)
    }
    /// Autonomous task continuation is independent of silence or a mouth
    /// physical end boundary. Credit is a distinct actual brain decision.
    fn choose_terminal(&mut self,action:Id,sample:bool)->R<()> {
        if self.committed.is_some()||self.flight.is_some(){return Ok(());}
        let (done,lp)=self.model.terminal_control(&self.working,sample);
        self.finish_terminal(action,sample,done,lp)
    }
    fn finish_terminal(&mut self,action:Id,sample:bool,done:bool,lp:Tensor)->R<()>{
        let decision=self.id()?;
        let seq=if done{self.record(EventKind::AutonomousTerminal{action,decision})}else{self.record(EventKind::Wait{decision,source:None})};
        self.credit(decision,seq,lp);self.replay_ops.push(ReplayOp::Terminal{decision,sampled:sample,done});
        let a=self.actuals.get_mut(&action).ok_or("terminal must refer to genuinely local action")?;
        a.last_seq=seq;a.credit_end=self.credits.len();
        if self.model.operator_version>=19&&sample&&!done&&self.clocks.output_pairs==self.trial_output_origin{
            if let (Some(scope),Some(slots),Some((trial_start,_)))=(self.motor_cv_scope,self.risk_slot_bound,self.trial_start){
                let baseline=if scope.phase==0{Some(1.)}else{scope.base};
                if let Some(b)=baseline.filter(|v|(0. ..=1.).contains(v)){
                    self.terminal_preference_anchors.push(TerminalPreferenceAnchor{decision,decision_seq:seq,baseline:b,slots,phase:scope.phase,trial_start});
                    self.record(EventKind::TerminalPreferencePrepared{decision,action,decision_seq:seq,baseline:b,slots,phase:scope.phase,trial_start,output_origin:self.trial_output_origin});
                }
            }
        }
        if done{
            self.terminal=Some(action);
            if self.model.operator_version>=19&&self.looking.is_some()&&!self.causal_event_frontier{self.cancel_observation(self.clocks.external,"actual autonomous terminal")?;}
            if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
            if self.port_open{let valid=self.port.finish().is_ok();self.record(EventKind::PortClosed{valid});self.port=Utf8Port::new();self.port_open=false;}
        }
        Ok(())
    }

    /// Nonblocking resource dispatch. It can complete a due sensor request,
    /// or start one, perform independent native thinking if available, and form
    /// a physical proposal without awaiting global thought/observation finish.
    /// A device caller separately polls and acknowledges actual output.
    pub fn tick_batch(rows:&mut [Session],times:&[f64],compute_budget:f64,proposal_slots:usize,forecast_elapsed:f64,sample:bool)->R<(usize,usize)>{let active=vec![true;rows.len()];Self::tick_batch_active(rows,times,&active,compute_budget,proposal_slots,forecast_elapsed,sample)}
    /// Actual independent sensor completions at their own due times. No
    /// artificial read is scheduled; callers supply already pending IDs.
    pub fn complete_observations_batch(rows:&mut [Session],due:&[(usize,u64,f64)],sample:bool)->R<()>{
        Self::complete_observations_batch_inner(rows,due,sample).map(|_|())
    }
    fn complete_observations_batch_inner(rows:&mut [Session],due:&[(usize,u64,f64)],sample:bool)->R<Vec<bool>>{
        Self::audit_shared(rows)?;
        let mut failed=vec![false;rows.len()];
        let mut seen=BTreeSet::new();
        for &(i,id,t) in due {if i>=rows.len()||!seen.insert(i)||!finite_time(t)||t<rows[i].clocks.external||rows[i].looking.as_ref().is_none_or(|l|l.id!=id||l.ready>t){return Err("invalid or duplicate actual due observation".into());}}
        let mut prepared=Vec::new();let mut read_ids=Vec::new();
        let mut physical=PhysicalPacket::acquire_batch(&due.iter().map(|(i,_,_)|{let row=&rows[*i];let l=row.looking.as_ref().unwrap();(&row.sources[&l.source].packet,l.control.center,l.control.radius,l.control.precision,Some(&l.control.phase),l.control.duration)}).collect::<Vec<_>>()).ok().map(|v|v.into_iter());
        for &(i,id,t) in due {match rows[i].prepare_observation(id,t,physical.as_mut().and_then(Iterator::next),true,false){Ok(p)=>{prepared.push(p);read_ids.push(i);},Err(reason)=>{rows[i].record(EventKind::Fault{context:"actual observation preparation".into(),reason});failed[i]=true;}}}
        if !read_ids.is_empty(){
            Self::finish_sensor_commands_batch(rows,&read_ids)?;
            Self::actual_constraint_novelty(rows,&read_ids,&mut prepared)?;
            let working=Tensor::cat(&read_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
            let persistent=Tensor::cat(&read_ids.iter().map(|&i|rows[i].persistent.shallow_clone()).collect::<Vec<_>>(),0);
            let measured=prepared.iter().map(|p|&p.measurement).collect::<Vec<_>>();let lengths=prepared.iter().map(|p|p.len).collect::<Vec<_>>();
            let width=read_ids.len();
            match rows[0].model.observation_batch(&working,&persistent,&measured,&lengths,sample){
                Ok(updates)=>{let valid=finite_rows(&Tensor::cat(&updates.iter().map(|u|Tensor::cat(&[u.working.reshape([1,-1]),u.persistent.reshape([1,-1])],1)).collect::<Vec<_>>(),0))?;
                    let mut post=rows[0].model.predict_measurement_pairs_batch(&Tensor::cat(&updates.iter().map(|u|u.working.shallow_clone()).collect::<Vec<_>>(),0),&prepared.iter().map(|p|&p.look.control).collect::<Vec<_>>(),&lengths,&prepared.iter().map(|p|p.pair_offset).collect::<Vec<_>>()).ok().map(|v|v.into_iter());
                    for (j,((i,p),u)) in read_ids.into_iter().zip(prepared.into_iter()).zip(updates.into_iter()).enumerate(){
                    rows[i].record(EventKind::NativeBatch{operation:"actual_observation".into(),width});if let Err(e)=rows[i].finish_observation(p,if valid[j]{Ok(u)}else{Err("nonfinite actual observation batch row".into())},sample,valid[j],post.as_mut().and_then(Iterator::next)){rows[i].record(EventKind::Fault{context:"actual observation row".into(),reason:e});failed[i]=true;}
                }},
                Err(reason)=>{for (i,p) in read_ids.into_iter().zip(prepared.into_iter()){let row=&mut rows[i];row.record(EventKind::Fault{context:"native observation batch".into(),reason:reason.clone()});let u=row.model.observation(&row.working,&row.persistent,&p.measurement,p.len,sample);if let Err(e)=row.finish_observation(p,u,sample,false,None){row.record(EventKind::Fault{context:"actual observation row".into(),reason:e});failed[i]=true;}}}
            }
        }
        Ok(failed)
    }
    /// Bind the immutable experimentally calibrated device protocol, not a
    /// learned choice or historical time conversion.
    /// Actual event protocol has no device identity, calibration or timing
    /// configuration. The retained old SHA is historical provenance only.
    pub fn bind_event_frontier(&mut self)->R<()>{
        self.causal_event_frontier=true;Ok(())
    }
    fn poll_ready_output(&mut self)->R<()>{
        if self.flight.is_none()&&self.committed.is_some(){let _actual=self.poll_output(DEVICE_PAIRS,self.clocks.external)?;}
        Ok(())
    }
    /// Execute genuinely ready memory I/O and enqueue actual receipts;
    /// no physical delay is invented and no H is mutated here.
    fn advance_ready(rows:&mut [Session],targets:&[(usize,f64)],queues:&mut [std::collections::VecDeque<ReadyReceipt>])->R<()>{
        for &(i,t) in targets{if !finite_time(t)||t<rows[i].clocks.external{return Err("invalid actual external event time".into())}rows[i].time(t)?;rows[i].poll_ready_output()?;}
        loop{
            let mut eyes=Vec::new();let mut mouths=Vec::new();
            for &(i,end) in targets{
                let row=&rows[i];
                let eye=row.looking.as_ref().map(|l|(l.ready,l.id));
                let mouth=row.flight.as_ref().map(|f|(f.issued,f.ticket,f.count));
                let choose_eye=match (eye,mouth){(Some((a,id)),Some((b,ticket,_)))=>a<b||(a==b&&id<ticket),(Some(_),None)=>true,_=>false};
                if choose_eye{let (t,id)=eye.unwrap();if t<=end{eyes.push((i,id,row.clocks.external));}}
                else if let Some((t,id,count))=mouth{if t<=end{mouths.push((i,id,count,row.clocks.external));}}
            }
            if eyes.is_empty()&&mouths.is_empty(){break}
            if !eyes.is_empty(){
                let requests=eyes.iter().map(|&(i,_,_)|{let row=&rows[i];let l=row.looking.as_ref().unwrap();(&row.sources[&l.source].packet,l.control.center,l.control.radius,l.control.precision,Some(&l.control.phase),l.control.duration,l.request_len,l.request_boundary)}).collect::<Vec<_>>();
                let measured=PhysicalPacket::acquire_batch_clipped(&requests)?;
                if measured.len()!=eyes.len(){return Err("actual device capture count mismatch".into())}
                for ((i,id,t),m) in eyes.into_iter().zip(measured){let p=rows[i].prepare_observation(id,t,Some(m),false,true)?;queues[i].push_back(ReadyReceipt::Eye(p));}
            }
            // Capture exactly the same ready independent ACKs first.
            // The physical inverse has no H writes or random draws. Complete
            // blocks of different rows share one device frontier; each row
            // polls its next fragment only after its own prior port result.
            let mut captured=Vec::with_capacity(mouths.len());
            for (i,ticket,count,t) in mouths{
                let row=&mut rows[i];let p=match row.prepare_ack(ticket,count,None,t)?{Ok(p)=>p,Err(_)=>return Err("scheduled positive physical device ACK was empty".into())};
                row.record(EventKind::AckPhysicalCaptured{ticket,action:p.action,pairs:count,physical_ready:t});
                captured.push((i,p));
            }
            let delivered=Self::finalize_ack_frontier(rows,&captured)?;
            for ((i,p),delivery) in captured.into_iter().zip(delivered){queues[i].push_back(ReadyReceipt::Mouth(p,delivery));rows[i].poll_ready_output()?;}
        }
        for &(i,t) in targets{rows[i].time(t)?;}Ok(())
    }
    fn begin_native_event(rows:&mut [Session],ids:&[usize],operation:&str)->R<Vec<(usize,u64,f64)>>{
        let mut work=Vec::with_capacity(ids.len());
        for &i in ids{let t=rows[i].clocks.external;let seq=rows[i].record(EventKind::NativeEventStarted{operation:operation.to_owned()});work.push((i,seq,t));}Ok(work)
    }
    fn complete_native_event(rows:&mut [Session],work:&[(usize,u64,f64)],operation:&str,queues:&mut [std::collections::VecDeque<ReadyReceipt>])->R<()>{
        // Actual memory operation finished. No fake elapsed time: harvest
        // the genuinely available physical facts, before committing this
        // actual already-started H atom and then consuming the receipts.
        for &(i,started_seq,_) in work{rows[i].record(EventKind::NativeEventCompleted{operation:operation.to_owned(),started_seq});}
        Self::advance_ready(rows,&work.iter().map(|&(i,_,t)|(i,t)).collect::<Vec<_>>(),queues)?;
        Ok(())
    }
    /// Apply the ordered, actually captured receipts when H is free. New
    /// physical facts arriving during receipt service remain queued.
    fn drain_ready(rows:&mut [Session],queues:&mut [std::collections::VecDeque<ReadyReceipt>],terminals:&mut [Option<Id>],deliveries:&mut Vec<(usize,PortDelivery)>,sample:bool)->R<()>{
        loop{
            let mut eye_ids=Vec::new();let mut eyes=Vec::new();let mut mouth_ids=Vec::new();let mut mouths=Vec::new();
            for (i,q) in queues.iter_mut().enumerate(){if let Some(r)=q.pop_front(){match r{ReadyReceipt::Eye(p)=>{eye_ids.push(i);eyes.push(p);},ReadyReceipt::Mouth(p,d)=>{mouth_ids.push(i);mouths.push((p,d));}}}}
            if eye_ids.is_empty()&&mouth_ids.is_empty(){break}
            if !eye_ids.is_empty(){
                // Close actual self-command as one finite native atom; the
                // physical measurement is already captured but not in H.
                let work=Self::begin_native_event(rows,&eye_ids,"sensor_command")?;
                let hs=Tensor::cat(&eye_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
                let coords=eyes.iter().map(|p|p.look.command.as_ref().map(|c|-c).ok_or("actual captured sensor lacks open command".to_string())).collect::<R<Vec<_>>>()?;
                let next=rows[0].model.sensor_command_batch(&hs,&Tensor::cat(&coords,0))?;let valid=finite_rows(&next)?;
                if valid.iter().any(|v|!*v){return Err("nonfinite actual sensor receipt close".into())}
                Self::complete_native_event(rows,&work,"sensor_command",queues)?;
                for (j,(&i,p)) in eye_ids.iter().zip(&eyes).enumerate(){let row=&mut rows[i];let h=next.narrow(0,j as i64,1);
                    row.record_sensor_command(p.look.id,p.look.source,false,"completed",coords[j].shallow_clone(),true)?;
                    row.persistent=row.model.query_commit(&h,&row.persistent).0;row.working=h;
                }
                let work=Self::begin_native_event(rows,&eye_ids,"observation_receipt")?;
                let working=Tensor::cat(&eye_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
                let persistent=Tensor::cat(&eye_ids.iter().map(|&i|rows[i].persistent.shallow_clone()).collect::<Vec<_>>(),0);
                let measured=eyes.iter().map(|p|&p.measurement).collect::<Vec<_>>();let lengths=eyes.iter().map(|p|p.len).collect::<Vec<_>>();
                let updates=rows[0].model.observation_batch(&working,&persistent,&measured,&lengths,sample)?;
                if updates.len()!=eyes.len(){return Err("actual physical receipt native row count".into())}
                let valid=finite_rows(&Tensor::cat(&updates.iter().map(|u|Tensor::cat(&[u.working.reshape([1,-1]),u.persistent.reshape([1,-1])],1)).collect::<Vec<_>>(),0))?;
                let mut post=rows[0].model.predict_measurement_pairs_batch(&Tensor::cat(&updates.iter().map(|u|u.working.shallow_clone()).collect::<Vec<_>>(),0),&eyes.iter().map(|p|&p.look.control).collect::<Vec<_>>(),&lengths,&eyes.iter().map(|p|p.pair_offset).collect::<Vec<_>>()).ok().map(|v|v.into_iter());
                Self::complete_native_event(rows,&work,"observation_receipt",queues)?;
                // The device fact becomes available to native policy only at
                // this actual receipt completion, not at physical capture.
                for (&i,p) in eye_ids.iter().zip(&eyes){let row=&mut rows[i];let src=row.sources.get_mut(&p.look.source).ok_or("captured actual source withdrawn before receipt")?;
                    for q in &p.measurement.region{src.visited.insert(*q);}src.evidence=Some(snapshot(&p.measurement.mean));
                }
                Self::actual_constraint_novelty(rows,&eye_ids,&mut eyes)?;
                let width=eye_ids.len();for (j,((&i,p),u)) in eye_ids.iter().zip(eyes).zip(updates).enumerate(){let row=&mut rows[i];row.record(EventKind::NativeBatch{operation:"actual_observation".into(),width});
                    let decision=p.look.id;let source=p.look.source;let pairs=p.measurement.pairs.global_pairs.clone();let physical_ready=p.look.ready;
                    let result=row.finish_observation(p,if valid[j]{Ok(u)}else{Err("nonfinite actual observation receipt".into())},sample,valid[j],post.as_mut().and_then(Iterator::next));
                    row.record(EventKind::SensorBrainReceived{decision,source,pairs,physical_ready,state_fault:result.as_ref().err().cloned()});result?;
                }
            }
            if !mouth_ids.is_empty(){
                let work=Self::begin_native_event(rows,&mouth_ids,"ack_receipt")?;
                let states=Tensor::cat(&mouth_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
                let persistent=Tensor::cat(&mouth_ids.iter().map(|&i|rows[i].persistent.shallow_clone()).collect::<Vec<_>>(),0);
                let frames=Tensor::cat(&mouths.iter().map(|(p,_)|p.frame.shallow_clone()).collect::<Vec<_>>(),0);
                let next=rows[0].model.actuate_batch(&states,&frames)?;
                let mut commits=rows[0].model.commit_batch(&next,&persistent,&frames,sample)?.into_iter().map(Some).collect::<Vec<_>>();
                let nv=finite_rows(&next)?;let cv=finite_rows(&Tensor::cat(&commits.iter().map(|v|v.as_ref().unwrap().0.shallow_clone()).collect::<Vec<_>>(),0))?;
                Self::complete_native_event(rows,&work,"ack_receipt",queues)?;
                let width=mouth_ids.len();for (j,(&i,(p,mut d))) in mouth_ids.iter().zip(mouths).enumerate(){let row=&mut rows[i];row.record(EventKind::NativeBatch{operation:"actual_ack".into(),width});
                    let fault=row.apply_ack_state(&p,if nv[j]{Ok(next.narrow(0,j as i64,1))}else{Err("nonfinite actual ACK receipt".into())},commits[j].take(),sample,nv[j],cv[j])?;
                    row.record(EventKind::AckBrainReceived{ticket:p.ticket,action:p.action,accepted:p.accepted,physical_ready:p.captured_at,state_fault:fault.clone()});d.state_fault=fault;
                    if d.stream_end{terminals[i]=Some(terminals[i].map_or(d.action,|a|a.max(d.action)));}deliveries.push((i,d));
                }
            }
        }Ok(())
    }
    fn settle_ready(rows:&mut [Session],queues:&mut [std::collections::VecDeque<ReadyReceipt>],terminals:&mut [Option<Id>],deliveries:&mut Vec<(usize,PortDelivery)>,sample:bool)->R<()>{
        loop{
            Self::drain_ready(rows,queues,terminals,deliveries,sample)?;
            let ids=terminals.iter().enumerate().filter_map(|(i,a)|(a.is_some()&&rows[i].terminal.is_none()&&rows[i].committed.is_none()&&rows[i].flight.is_none()).then_some(i)).collect::<Vec<_>>();
            if ids.is_empty(){break}
            let work=Self::begin_native_event(rows,&ids,"terminal")?;
            let states=Tensor::cat(&ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);let choices=rows[0].model.terminal_control_batch(&states,sample)?;
            Self::complete_native_event(rows,&work,"terminal",queues)?;
            let mut cancelled=Vec::new();for (&i,(done,lp)) in ids.iter().zip(choices){let action=terminals[i].take().unwrap();let row=&mut rows[i];row.finish_terminal(action,sample,done,lp)?;
                if done{if let Some(l)=row.looking.take(){let t=row.clocks.external;if l.ready<=t{return Err("cannot cancel an already physically due sensor".into())}row.clocks.eye+=(t-l.start).min(l.control.duration);row.charge_sensor_work(&l,t,false,0,None)?;
                    row.record(EventKind::Interrupted{action:None,reason:"actual autonomous terminal".into()});
                    let c=-l.command.as_ref().ok_or("missing actual pending sensor command")?;cancelled.push((i,l.id,l.source,c));}}
            }
            if !cancelled.is_empty(){let idx=cancelled.iter().map(|r|r.0).collect::<Vec<_>>();let work=Self::begin_native_event(rows,&idx,"sensor_command")?;
                let hs=Tensor::cat(&idx.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
                let coords=Tensor::cat(&cancelled.iter().map(|c|c.3.shallow_clone()).collect::<Vec<_>>(),0);let next=rows[0].model.sensor_command_batch(&hs,&coords)?;let valid=finite_rows(&next)?;
                Self::complete_native_event(rows,&work,"sensor_command",queues)?;
                for (j,(i,decision,source,c)) in cancelled.into_iter().enumerate(){if !valid[j]{return Err("nonfinite actual terminal cancellation receipt".into())}let row=&mut rows[i];row.record_sensor_command(decision,source,false,"actual autonomous terminal",c,true)?;let h=next.narrow(0,j as i64,1);row.persistent=row.model.query_commit(&h,&row.persistent).0;row.working=h;}
            }
            // Already captured eye/ACK facts are applied even if terminal was
            // selected from the previous actual state. No cancellation can
            // erase a device fact whose physical completion preceded it.
        }Ok(())
    }
    /// Explicit real external opportunity closure. No additional policy
    /// draw; cancel only devices not yet physically due at the actual cutoff.
    /// A finite native closure receipt is accounted independently, after any
    /// already captured physical facts have been consumed.
    pub fn close_event_frontier(&mut self,time:f64,reason:&str,sample:bool)->R<Vec<PortDelivery>>{
        self.bind_event_frontier()?;
        let rows=std::slice::from_mut(self);let mut queues=vec![std::collections::VecDeque::<ReadyReceipt>::new()];
        let mut terminals=vec![None];let mut deliveries=Vec::new();
        Self::advance_ready(rows,&[(0,time)],&mut queues)?;
        let pending=rows[0].looking.take();
        if let Some(l)=pending.as_ref(){if l.ready<=time{return Err("external cutoff cannot cancel an already captured sensor".into())}rows[0].clocks.eye+=(time-l.start).min(l.control.duration);rows[0].charge_sensor_work(l,time,false,0,None)?;rows[0].record(EventKind::Interrupted{action:None,reason:reason.to_owned()});}
        if rows[0].wire_open()||rows[0].proposal.is_some(){rows[0].interrupt_stream(time,reason)?;}
        Self::drain_ready(rows,&mut queues,&mut terminals,&mut deliveries,sample)?;
        if let Some(l)=pending{let c=-l.command.as_ref().ok_or("missing actual cutoff sensor command")?;let w=Self::begin_native_event(rows,&[0],"sensor_command")?;
            let next=rows[0].model.sensor_command_batch(&rows[0].working,&c)?;
            Self::complete_native_event(rows,&w,"sensor_command",&mut queues)?;
            rows[0].record_sensor_command(l.id,l.source,false,reason,c,true)?;
            if !matching_state(&next,&rows[0].working){return Err("nonfinite actual cutoff sensor closure".into())}
            rows[0].persistent=rows[0].model.query_commit(&next,&rows[0].persistent).0;rows[0].working=next;
        }
        Self::drain_ready(rows,&mut queues,&mut terminals,&mut deliveries,sample)?;
        Ok(deliveries.into_iter().map(|(_,d)|d).collect())
    }
    /// One production dispatch of the actual ready-event frontier. Each
    /// native atom uses its actual start H; already completed receipts are
    /// applied in order, never overwriting or interrupting that F.
    pub fn event_tick_batch(rows:&mut [Session],times:&mut [f64],active:&[bool],compute_budget:f64,proposal_slots:usize,forecast_elapsed:f64,sample:bool)->R<(usize,usize,Vec<(usize,PortDelivery)>)>{
        if rows.is_empty()||rows.len()!=times.len()||rows.len()!=active.len()||!finite_time(compute_budget){return Err("invalid actual service dispatch".into())}Self::audit_shared(rows)?;
        for row in rows.iter_mut(){row.bind_event_frontier()?;}
        let mut queues=(0..rows.len()).map(|_|std::collections::VecDeque::<ReadyReceipt>::new()).collect::<Vec<_>>();
        let mut terminals=vec![None;rows.len()];let mut deliveries=Vec::new();
        let targets=times.iter().enumerate().filter_map(|(i,&t)|active[i].then_some((i,t))).collect::<Vec<_>>();
        Self::advance_ready(rows,&targets,&mut queues)?;Self::settle_ready(rows,&mut queues,&mut terminals,&mut deliveries,sample)?;
        let starts=rows.iter().map(|r|r.clocks.internal).collect::<Vec<_>>();
        let mut eye_wait=vec![false;rows.len()];let mut thought_wait=vec![false;rows.len()];
        let obs_ids=rows.iter().enumerate().filter_map(|(i,row)|(active[i]&&row.terminal.is_none()&&row.looking.is_none()&&row.available().iter().any(|s|s.pairs>0)).then_some(i)).collect::<Vec<_>>();
        if !obs_ids.is_empty(){
            let work=Self::begin_native_event(rows,&obs_ids,"observation_choice")?;
            let hs=Tensor::cat(&obs_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
            let available=obs_ids.iter().map(|&i|rows[i].available()).collect::<Vec<_>>();
            let metadata=available.iter().map(|a|a.iter().filter(|s|s.pairs>0).map(|s|(s.pairs,s.information_rate,s.cost,s.age,s.relation,s.evidence.as_ref())).collect::<Vec<_>>()).collect::<Vec<_>>();
            let basis=rows[0].model.source_choice_basis(&rows[0].model.native_read_basis(&hs)?,&metadata)?;let scores=basis.scores();
            let max=scores.iter().map(|v|v.numel()).max().unwrap_or(0);let padded=Tensor::stack(&scores.iter().map(|v|Tensor::cat(&[v.flatten(0,-1),Tensor::full([(max-v.numel()) as i64],f64::NEG_INFINITY,(v.kind(),v.device()))],0)).collect::<Vec<_>>(),0);
            let logp=padded.log_softmax(1,Kind::Float);
            let chosen=if sample{logp.exp().multinomial(1,false).squeeze_dim(1)}else{padded.argmax(1,false)};
            let selected=Vec::<i64>::try_from(chosen.to_device(Device::Cpu)).map_err(|e|e.to_string())?;
            let chosen=selected.iter().map(|&j|j as usize).collect::<Vec<_>>();
            let mut controls=rows[0].model.observation_control_from_basis(&basis,&chosen,sample)?;
            let mut pred_map=Vec::new();let mut pred_states=Vec::new();let mut pred_controls=Vec::new();let mut pred_lengths=Vec::new();let mut pred_offsets=Vec::new();
            for (j,&i) in obs_ids.iter().enumerate(){let c=&controls[j];if c.mode!=0{continue}let source=available[j].iter().filter(|s|s.pairs>0).nth(chosen[j]).unwrap().id;let row=&rows[i];let src=&row.sources[&source];let k=pred_states.len();
                pred_states.push(row.working.shallow_clone());pred_controls.push(c);pred_lengths.push(src.packet.pair_count());pred_offsets.push(src.pair_offset);
                let prior=src.forecast_cause.and_then(|a|row.predictions.get(&a).map(|p|(a,p))).map(|(a,p)|{let l=pred_states.len();pred_states.push(p.forecast_state.shallow_clone());pred_controls.push(c);pred_lengths.push(src.packet.pair_count());pred_offsets.push(src.pair_offset);(a,p.seq,l)});pred_map.push((j,k,prior));
            }
            let mut predictions=BTreeMap::new();if !pred_states.is_empty(){let v=rows[0].model.predict_measurement_pairs_batch(&Tensor::cat(&pred_states,0),&pred_controls,&pred_lengths,&pred_offsets)?;for (j,k,p) in pred_map{predictions.insert(j,(v[k].shallow_clone(),p.map(|(a,q,l)|(a,q,v[l].shallow_clone()))));}}
            Self::complete_native_event(rows,&work,"observation_choice",&mut queues)?;
            let mut command_ids=Vec::new();let mut eye_work=Vec::new();
            for (j,((&i,a),mut c)) in obs_ids.iter().zip(available).zip(controls.drain(..)).enumerate(){
                let source=a.iter().filter(|s|s.pairs>0).nth(chosen[j]).unwrap().id;eye_wait[i]=c.mode==2;c.logp=&c.logp+if sample{logp.get(j as i64).get(selected[j])}else{padded.get(j as i64).get(selected[j])*0.};
                let t=rows[i].clocks.external;let (id,thought)=rows[i].finish_observation_choice(source,a,c,t,sample,compute_budget,predictions.remove(&j),true)?;
                if id.is_some(){command_ids.push(i);}if let Some((d,lp,origin))=thought{eye_work.push((i,d,lp,origin));}
            }
            // These two chosen continuations use the actual unchanged start
            // H and complete before queued external receipts are applied.
            if !command_ids.is_empty(){let w=Self::begin_native_event(rows,&command_ids,"sensor_command")?;
                let hs=Tensor::cat(&command_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
                let cmds=command_ids.iter().map(|&i|rows[i].looking.as_ref().and_then(|l|l.command.as_ref().map(|c|(l.id,l.source,c.shallow_clone()))).ok_or("missing actual open sensor command".to_string())).collect::<R<Vec<_>>>()?;
                let next=rows[0].model.sensor_command_batch(&hs,&Tensor::cat(&cmds.iter().map(|c|c.2.shallow_clone()).collect::<Vec<_>>(),0))?;let valid=finite_rows(&next)?;
                Self::complete_native_event(rows,&w,"sensor_command",&mut queues)?;for (j,(&i,(decision,source,c))) in command_ids.iter().zip(cmds).enumerate(){if !valid[j]{return Err("nonfinite actual open sensor command".into())}let h=next.narrow(0,j as i64,1);rows[i].record_sensor_command(decision,source,true,"actual_request",c,true)?;rows[i].persistent=rows[i].model.query_commit(&h,&rows[i].persistent).0;rows[i].working=h;}
            }
            if !eye_work.is_empty(){let ids=eye_work.iter().map(|v|v.0).collect::<Vec<_>>();let spans=eye_work.iter().map(|v|v.1).collect::<Vec<_>>();
                let w=Self::begin_native_event(rows,&ids,"thought")?;let h=Tensor::cat(&ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);let next=rows[0].model.think_batch(&h,&spans)?;let valid=finite_rows(&next)?;
                Self::complete_native_event(rows,&w,"thought",&mut queues)?;for (j,(i,d,lp,origin)) in eye_work.into_iter().enumerate(){if !valid[j]{return Err("invalid actual observation work row".into())}rows[i].finish_thought(d,lp,sample,origin,next.narrow(0,j as i64,1),true)?;}
            }
            Self::settle_ready(rows,&mut queues,&mut terminals,&mut deliveries,sample)?;
        }
        let ready=rows.iter().enumerate().filter_map(|(i,row)|(active[i]&&row.terminal.is_none()).then_some(i)).collect::<Vec<_>>();
        let mut thought_width=0;
        if !ready.is_empty(){
            let w=Self::begin_native_event(rows,&ready,"thought_control")?;
            let states=Tensor::cat(&ready.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);let choices=rows[0].model.thought_control_batch(&states,sample)?;
            Self::complete_native_event(rows,&w,"thought_control",&mut queues)?;
            let mut go=Vec::new();for (&i,(yes,d,lp)) in ready.iter().zip(choices){let row=&mut rows[i];let remaining=(compute_budget-(row.clocks.internal-starts[i])).max(0.);
                if yes&&d>0.&&d<=remaining{go.push((i,d,lp));}else if !yes{thought_wait[i]=true;let id=row.id()?;let seq=row.record(EventKind::Wait{decision:id,source:None});row.credit(id,seq,lp);row.replay_ops.push(ReplayOp::ThoughtWait{decision:id,duration:d,sampled:sample});}else{row.record(EventKind::Interrupted{action:None,reason:"internal work resource unavailable".into()});}}
            thought_width=go.len();if !go.is_empty(){let ids=go.iter().map(|v|v.0).collect::<Vec<_>>();let spans=go.iter().map(|v|v.1).collect::<Vec<_>>();let w=Self::begin_native_event(rows,&ids,"thought")?;
                let h=Tensor::cat(&ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);let next=rows[0].model.think_batch(&h,&spans)?;let valid=finite_rows(&next)?;
                Self::complete_native_event(rows,&w,"thought",&mut queues)?;
                for (j,(i,d,lp)) in go.into_iter().enumerate(){if !valid[j]{return Err("invalid actual thought row".into())}rows[i].finish_thought(d,lp,sample,WorkPolicy::NativeThought{sampled:sample},next.narrow(0,j as i64,1),true)?;}
            }
            Self::settle_ready(rows,&mut queues,&mut terminals,&mut deliveries,sample)?;
        }
        let mut intent_width=0;
        let ready=rows.iter().enumerate().filter_map(|(i,row)|(proposal_slots>0&&active[i]&&row.terminal.is_none()).then_some(i)).collect::<Vec<_>>();
        if !ready.is_empty(){
            let states=Tensor::cat(&ready.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);let basis=rows[0].model.intent_read_basis(&rows[0].model.native_read_basis(&states)?)?;let spans=rows[0].model.intent_durations_from_basis(&basis)?;
            let mut ids=Vec::new();let mut ds=Vec::new();let mut ix=Vec::new();for (j,(&i,d)) in ready.iter().zip(spans).enumerate(){if finite_time(d)&&d<=(compute_budget-(rows[i].clocks.internal-starts[i])).max(0.){ids.push(i);ds.push(d);ix.push(j as i64);}else{rows[i].record(EventKind::Interrupted{action:None,reason:"prelinguistic native work resource unavailable".into()});}}
            intent_width=ids.len();
            if intent_width>0{
                let w=Self::begin_native_event(rows,&ids,"intent_proposal")?;
                let intents=rows[0].model.intent_at_from_basis(&basis.select(&Tensor::from_slice(&ix).to_device(states.device())),&ds)?;
                let before=ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>();let offsets=ids.iter().map(|&i|rows[i].future_pair_offset().map(|v|v as usize)).collect::<R<Vec<_>>>()?;
                let mut drives=rows[0].model.drive_batch(&intents.iter().map(|i|&i.state).collect::<Vec<_>>(),&vec![proposal_slots;intent_width],&offsets,sample)?;let eligible=ids.iter().map(|&i|rows[i].pending_initial_task_evidence().is_none()).collect::<Vec<_>>();let selected=rows[0].model.refine_drive_batch(&Tensor::cat(&before,0),&intents.iter().collect::<Vec<_>>(),&mut drives,&vec![forecast_elapsed;intent_width],sample,&eligible)?;
                let forecasts=rows[0].model.forecast_missing_batch(&Tensor::cat(&before,0),&intents.iter().collect::<Vec<_>>(),&drives.iter().collect::<Vec<_>>(),&vec![forecast_elapsed;intent_width],selected,None)?;
                let logits=rows[0].model.intervention_logits_batch(&forecasts.iter().collect::<Vec<_>>()).flatten(0,-1);
                let eligible=drives.iter().enumerate().filter_map(|(j,d)|(d.length>0&&rows[ids[j]].pending_initial_task_evidence().is_none()).then_some(j as i64)).collect::<Vec<_>>();let mut wanted=vec![false;intent_width];
                if !eligible.is_empty(){let z=logits.index_select(0,&Tensor::from_slice(&eligible).to_device(logits.device()));let actual=if sample{z.sigmoid().bernoulli().to_kind(Kind::Int64)}else{z.gt(0.).to_kind(Kind::Int64)};for (&j,v) in eligible.iter().zip(Vec::<i64>::try_from(actual.to_device(Device::Cpu)).map_err(|e|e.to_string())?){wanted[j as usize]=v!=0;}}
                let risks=Vec::<f64>::try_from(Tensor::stack(&forecasts.iter().flat_map(|f|[f.natural_risk.reshape([]),f.action_risk.reshape([])]).collect::<Vec<_>>(),0).detach().to_device(Device::Cpu).to_kind(Kind::Double)).map_err(|e|e.to_string())?;
                // The original per-row finite guard on the intent and its
                // query_commit result uses only finite H and old P slices.
                // Check all independent H/P pairs before committing any row.
                let intent_valid=finite_rows(&Tensor::cat(&ids.iter().zip(&intents).map(|(&i,t)|Tensor::cat(&[t.state.reshape([1,-1]),rows[i].persistent.reshape([1,-1])],1)).collect::<Vec<_>>(),0))?;
                Self::complete_native_event(rows,&w,"intent_proposal",&mut queues)?;
                let shared_codec=rows[0].model.codec()?.snapshot();
                for (j,((((&i,h),intent),drive),forecast)) in ids.iter().zip(before).zip(intents).zip(drives).zip(forecasts).enumerate(){
                    let row=&mut rows[i];if row.future_pair_offset()? as usize!=offsets[j]{return Err("actual pending physical offset changed during native proposal atom".into())}row.record_actual_intent(&intent,sample,intent_valid[j])?;let z=logits.get(j as i64);let lp=if sample&&eligible.binary_search(&(j as i64)).is_ok(){if wanted[j]{z.log_sigmoid()}else{(-&z).log_sigmoid()}}else{&z*0.};
                    let proposal=row.finish_proposal_shared(h,intent,drive,forecast,forecast_elapsed,sample,wanted[j],lp,z,risks[2*j],risks[2*j+1],Some(&shared_codec))?;
                    if proposal.is_none()&&row.committed.is_none()&&row.flight.is_none(){let a=row.actuals.keys().next_back().copied().ok_or("missing actual no-intervention")?;terminals[i]=Some(terminals[i].map_or(a,|b|a.max(b)));}
                }
                Self::settle_ready(rows,&mut queues,&mut terminals,&mut deliveries,sample)?;
            }
        }
        for (i,row) in rows.iter_mut().enumerate(){if active[i]&&row.terminal.is_none(){if row.committed.is_none()&&row.proposal.is_some(){row.commit_next(row.clocks.external)?;}row.poll_ready_output()?;
            if proposal_slots==0&&eye_wait[i]&&thought_wait[i]&&row.looking.is_none(){row.record(EventKind::AutonomousFeedbackYield);}}
        }
        // A newly committed memory-port operation is now genuinely ready.
        // Run the actual inverse and return its receipts, rather than
        // inventing an additional time step solely for its delivery.
        let ready=rows.iter().enumerate().filter_map(|(i,row)|active[i].then_some((i,row.clocks.external))).collect::<Vec<_>>();
        Self::advance_ready(rows,&ready,&mut queues)?;
        Self::settle_ready(rows,&mut queues,&mut terminals,&mut deliveries,sample)?;
        for (i,row) in rows.iter().enumerate(){times[i]=row.clocks.external;}
        if queues.iter().any(|q|!q.is_empty()){return Err("actual native frontier left unapplied captured receipt".into())}
        Ok((thought_width,intent_width,deliveries))
    }
    pub fn tick_batch_active(rows:&mut [Session],times:&[f64],active:&[bool],compute_budget:f64,proposal_slots:usize,forecast_elapsed:f64,sample:bool)->R<(usize,usize)>{
        if rows.len()!=times.len()||rows.len()!=active.len()||rows.is_empty()||!finite_time(compute_budget){return Err("invalid independent runtime batch".into());}
        Self::audit_shared(rows)?;
        let mut observation_wait=vec![false;rows.len()];let mut thought_wait=vec![false;rows.len()];let mut starts=vec![0.;rows.len()];let mut failed=vec![false;rows.len()];let mut thought_ids=Vec::new();let mut durations=Vec::new();let mut lps=Vec::new();
        let due=rows.iter().enumerate().filter_map(|(i,row)|if active[i]&&row.terminal.is_none(){row.looking.as_ref().filter(|l|l.ready<=times[i]).map(|l|(i,l.id,times[i]))}else{None}).collect::<Vec<_>>();
        failed=Self::complete_observations_batch_inner(rows,&due,sample)?;

        let mut observation_ids=Vec::new();let mut available_rows=Vec::new();
        for (i,row) in rows.iter_mut().enumerate(){
            if !active[i]||failed[i]||row.terminal.is_some(){continue;}row.time(times[i])?;starts[i]=row.clocks.internal;
            if row.looking.is_none(){let available=row.available();if available.iter().any(|s|s.pairs>0){observation_ids.push(i);available_rows.push(available);}}
        }
        let initial_ids=rows.iter().enumerate().filter_map(|(i,row)|(active[i]&&!failed[i]&&row.terminal.is_none()).then_some(i)).collect::<Vec<_>>();
        let initial_basis=if initial_ids.is_empty(){None}else{Some(rows[0].model.native_read_basis(&Tensor::cat(&initial_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0))?)};
        let mut changed=vec![false;rows.len()];
        if !observation_ids.is_empty(){
            let states=Tensor::cat(&observation_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
            let metadata=available_rows.iter().map(|a|a.iter().filter(|s|s.pairs>0).map(|s|(s.pairs,s.information_rate,s.cost,s.age,s.relation,s.evidence.as_ref())).collect::<Vec<_>>()).collect::<Vec<_>>();
            let ix=Tensor::from_slice(&observation_ids.iter().map(|i|initial_ids.iter().position(|j|j==i).unwrap() as i64).collect::<Vec<_>>()).to_device(states.device());let read_basis=initial_basis.as_ref().unwrap().select(&ix);let source_basis=rows[0].model.source_choice_basis(&read_basis,&metadata)?;let scores=source_basis.scores();
            let max_sources=scores.iter().map(|s|s.numel()).max().ok_or("missing actual source scores")?;
            let padded=Tensor::stack(&scores.iter().map(|s|{let x=s.flatten(0,-1);let pad=Tensor::full([(max_sources-x.numel()) as i64],f64::NEG_INFINITY,(x.kind(),x.device()));Tensor::cat(&[x,pad],0)}).collect::<Vec<_>>(),0);
            let dist=padded.log_softmax(1,Kind::Float);
            let chosen=if sample{dist.exp().multinomial(1,false).squeeze_dim(1)}else{padded.argmax(1,false)};
            let ids=Vec::<i64>::try_from(chosen.to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
            let controls=rows[0].model.observation_control_from_basis(&source_basis,&ids.iter().map(|&i|i as usize).collect::<Vec<_>>(),sample)?;
            let mut prediction_rows=Vec::new();let mut prediction_controls=Vec::new();let mut prediction_lengths=Vec::new();let mut prediction_offsets=Vec::new();let mut request_map=Vec::new();
            for (j,(&i,control)) in observation_ids.iter().zip(&controls).enumerate(){if control.mode!=0{continue}
                let row=&rows[i];let source=available_rows[j].iter().filter(|x|x.pairs>0).nth(ids[j] as usize).ok_or("selected look source disappeared")?.id;let src=&row.sources[&source];
                let k=prediction_rows.len();prediction_rows.push(read_basis.view.narrow(0,j as i64,1));prediction_controls.push(control);prediction_lengths.push(src.packet.pair_count());prediction_offsets.push(src.pair_offset);
                let cause=src.forecast_cause.and_then(|action|row.predictions.get(&action).map(|p|(action,p)));
                let earlier=if let Some((action,p))=cause{let e=prediction_rows.len();prediction_rows.push(rows[0].model.native_read_basis(&p.forecast_state)?.view);prediction_controls.push(control);prediction_lengths.push(src.packet.pair_count());prediction_offsets.push(src.pair_offset);Some((action,p.seq,e))}else{None};
                request_map.push((j,k,earlier));
            }
            let mut predictions=(0..controls.len()).map(|_|None).collect::<Vec<_>>();
            if !prediction_rows.is_empty(){if let Ok(v)=rows[0].model.predict_measurement_pairs_from_view(&Tensor::cat(&prediction_rows,0),&prediction_controls,&prediction_lengths,&prediction_offsets){for (j,k,earlier) in request_map{predictions[j]=Some((v[k].shallow_clone(),earlier.map(|(a,q,e)|(a,q,v[e].shallow_clone()))));}}}
            let mut command_ids=Vec::new();let mut work_ids=Vec::new();let mut work_spans=Vec::new();let mut work_lp=Vec::new();let mut work_origin=Vec::new();
            for (j,((&i,available),mut control)) in observation_ids.iter().zip(available_rows.into_iter()).zip(controls).enumerate(){
                let source=available.iter().filter(|s|s.pairs>0).nth(ids[j] as usize).ok_or("missing actual selected source")?.id;
                observation_wait[i]=control.mode==2;control.logp=&control.logp+if sample{dist.get(j as i64).get(ids[j])}else{padded.get(j as i64).get(ids[j])*0.};
                rows[i].record(EventKind::NativeBatch{operation:"actual_observation_control".into(),width:observation_ids.len()});
                let (id,work)=rows[i].finish_observation_choice(source,available,control,times[i],sample,compute_budget,predictions[j].take(),true)?;if id.is_some()&&rows[i].model.operator_version>=19{command_ids.push(i);changed[i]=true;}
                if let Some((span,lp,origin))=work{changed[i]=true;work_ids.push(i);work_spans.push(span);work_lp.push(lp);work_origin.push(origin);}
            }
            Self::finish_sensor_commands_batch(rows,&command_ids)?;
            if !work_ids.is_empty(){
                let work_states=Tensor::cat(&work_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
                match rows[0].model.think_batch(&work_states,&work_spans){
                    Ok(next)=>{let valid=finite_rows(&next)?;for (j,((&i,lp),origin)) in work_ids.iter().zip(work_lp).zip(work_origin).enumerate(){if valid[j]{rows[i].finish_thought(work_spans[j],lp,sample,origin,next.narrow(0,j as i64,1),true)?;}else{rows[i].record(EventKind::Fault{context:"native observation thought row".into(),reason:"nonfinite batch state".into()});failed[i]=true;}}},
                    Err(reason)=>{for (j,((&i,lp),origin)) in work_ids.iter().zip(work_lp).zip(work_origin).enumerate(){let row=&mut rows[i];row.record(EventKind::Fault{context:"native observation thought batch".into(),reason:reason.clone()});if let Err(e)=row.think_inner(work_spans[j],lp,times[i],sample,origin){row.record(EventKind::Fault{context:"actual observation thought row".into(),reason:e});failed[i]=true;}}}
                }
            }
        }
        let ready=rows.iter().enumerate().filter_map(|(i,row)|if active[i]&&!failed[i]&&row.terminal.is_none(){Some(i)}else{None}).collect::<Vec<_>>();
        let mut thought_basis=None;
        if !ready.is_empty(){
            let states=Tensor::cat(&ready.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
            let new_ids=ready.iter().copied().filter(|&i|changed[i]).collect::<Vec<_>>();
            let fresh=if new_ids.is_empty(){None}else{Some(rows[0].model.native_read_basis(&Tensor::cat(&new_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0))?)};
            let old=initial_basis.as_ref().unwrap();let packed=if let Some(f)=fresh{concatenate_read_bases(&[old.snapshot(),f])}else{old.snapshot()};
            let index=Tensor::from_slice(&ready.iter().map(|i|if changed[*i]{(initial_ids.len()+new_ids.iter().position(|r|r==i).unwrap()) as i64}else{initial_ids.iter().position(|r|r==i).unwrap() as i64}).collect::<Vec<_>>()).to_device(states.device());
            let basis=packed.select(&index);let controls=rows[0].model.thought_control_from_basis(&basis,sample)?;thought_basis=Some(basis);
            for (&i,(go,d,lp)) in ready.iter().zip(controls){
                let row=&mut rows[i];let remaining=(compute_budget-(row.clocks.internal-starts[i])).max(0.);
                if go&&d>0.&&d<=remaining{thought_ids.push(i);durations.push(d);lps.push(lp);}
                else if !go{thought_wait[i]=true;let id=row.id()?;let seq=row.record(EventKind::Wait{decision:id,source:None});row.credit(id,seq,lp);row.replay_ops.push(ReplayOp::ThoughtWait{decision:id,duration:d,sampled:sample});}
                else{row.record(EventKind::Interrupted{action:None,reason:"internal work resource unavailable".into()});}
            }
        }
        let mut thought_width=thought_ids.len();
        if thought_width>0{
            let states=Tensor::cat(&thought_ids.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
            match rows[0].model.think_batch(&states,&durations){
                Ok(result)=>{let valid=finite_rows(&result)?;for (j,(&i,lp)) in thought_ids.iter().zip(lps.into_iter()).enumerate(){rows[i].record(EventKind::NativeBatch{operation:"actual_think".into(),width:thought_width});if valid[j]{rows[i].finish_thought(durations[j],lp,sample,WorkPolicy::NativeThought{sampled:sample},result.narrow(0,j as i64,1),true)?;}else{rows[i].record(EventKind::Fault{context:"native thought row".into(),reason:"nonfinite batch state".into()});failed[i]=true;}}},
                Err(reason)=>{thought_width=0;for (j,(&i,lp)) in thought_ids.iter().zip(lps.into_iter()).enumerate(){let row=&mut rows[i];row.record(EventKind::Fault{context:"native thought batch".into(),reason:reason.clone()});if let Err(e)=row.think_inner(durations[j],lp,times[i],sample,WorkPolicy::NativeThought{sampled:sample}){row.record(EventKind::Fault{context:"actual thought row".into(),reason:e});failed[i]=true;}}}
            }
        }
        let mut intentions=Vec::new();let mut spans=Vec::new();let mut intent_basis=None;
        if proposal_slots>0&&!ready.is_empty(){
            let states=Tensor::cat(&ready.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
            let altered=ready.iter().copied().filter(|i|thought_ids.contains(i)).collect::<Vec<_>>();
            let fresh=if altered.is_empty(){None}else{Some(rows[0].model.native_read_basis(&Tensor::cat(&altered.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0))?)};
            let old=thought_basis.as_ref().unwrap();let packed=if let Some(f)=fresh{concatenate_read_bases(&[old.snapshot(),f])}else{old.snapshot()};
            let index=Tensor::from_slice(&ready.iter().enumerate().map(|(j,i)|altered.iter().position(|r|r==i).map_or(j,|k|ready.len()+k) as i64).collect::<Vec<_>>()).to_device(states.device());
            let basis=rows[0].model.intent_read_basis(&packed.select(&index))?;let durations=rows[0].model.intent_durations_from_basis(&basis)?;
            for (&i,need) in ready.iter().zip(durations){let row=&mut rows[i];if failed[i]||row.terminal.is_some(){continue;}let remaining=(compute_budget-(row.clocks.internal-starts[i])).max(0.);
                if finite_time(need)&&need<=remaining{intentions.push(i);spans.push(need);}else{row.record(EventKind::Interrupted{action:None,reason:"prelinguistic native work resource unavailable".into()});}}
            let ix=Tensor::from_slice(&intentions.iter().map(|i|ready.iter().position(|r|r==i).unwrap() as i64).collect::<Vec<_>>()).to_device(states.device());intent_basis=Some(basis.select(&ix));
        }
        let mut intent_width=intentions.len();
        if intent_width>0{
            let states=Tensor::cat(&intentions.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
            let outputs=match rows[0].model.intent_at_from_basis(intent_basis.as_ref().ok_or("actual intent basis missing")?,&spans){Ok(outputs)=>{let valid=finite_rows(&Tensor::cat(&outputs.iter().map(|o|o.state.shallow_clone()).collect::<Vec<_>>(),0))?;for &i in &intentions{rows[i].record(EventKind::NativeBatch{operation:"actual_intent".into(),width:intent_width});}outputs.into_iter().zip(valid).zip(intentions.iter()).map(|((o,v),&i)|if v{Some(o)}else{failed[i]=true;rows[i].record(EventKind::Fault{context:"native intent row".into(),reason:"nonfinite batch state".into()});None}).collect::<Vec<_>>()},Err(reason)=>{intent_width=0;let mut outputs=Vec::new();for (j,&i) in intentions.iter().enumerate(){let row=&mut rows[i];row.record(EventKind::Fault{context:"native intention batch".into(),reason:reason.clone()});match row.model.intent_at(&row.working,spans[j]){Ok(x)=>outputs.push(Some(x)),Err(e)=>{row.record(EventKind::Fault{context:"actual intention row".into(),reason:e});failed[i]=true;outputs.push(None);}}}outputs}};
            let mut proposal_ids=Vec::new();let mut before=Vec::new();let mut native_intents=Vec::new();let mut offsets=Vec::new();
            for (&i,intent) in intentions.iter().zip(outputs.into_iter()){
                let Some(intent)=intent else{continue};let row=&mut rows[i];let prior=row.working.shallow_clone();
                match row.record_actual_intent(&intent,sample,intent_width>0){Ok(())=>{proposal_ids.push(i);before.push(prior);offsets.push(row.future_pair_offset()? as usize);native_intents.push(intent);},Err(e)=>{row.record(EventKind::Fault{context:"actual intention row commit".into(),reason:e});failed[i]=true;}}
            }
            if !proposal_ids.is_empty(){
                let refs=native_intents.iter().map(|i|&i.state).collect::<Vec<_>>();
                let slots=vec![proposal_slots;proposal_ids.len()];
                let mut drives=rows[0].model.drive_batch(&refs,&slots,&offsets,sample)?;
                let priors=Tensor::cat(&before.iter().map(Tensor::shallow_clone).collect::<Vec<_>>(),0);
                let irefs=native_intents.iter().collect::<Vec<_>>();let eligible=proposal_ids.iter().map(|&i|rows[i].pending_initial_task_evidence().is_none()).collect::<Vec<_>>();let selected=rows[0].model.refine_drive_batch(&priors,&irefs,&mut drives,&vec![forecast_elapsed;proposal_ids.len()],sample,&eligible)?;let drefs=drives.iter().collect::<Vec<_>>();
                let forecasts=rows[0].model.forecast_missing_batch(&priors,&irefs,&drefs,&vec![forecast_elapsed;proposal_ids.len()],selected,None)?;
                let frefs=forecasts.iter().collect::<Vec<_>>();
                let scores=rows[0].model.intervention_logits_batch(&frefs).flatten(0,-1);
                let eligible=proposal_ids.iter().enumerate().filter_map(|(j,&i)|if drives[j].length>0&&rows[i].pending_initial_task_evidence().is_none(){Some(j as i64)}else{None}).collect::<Vec<_>>();
                let mut wanted=vec![false;proposal_ids.len()];
                if !eligible.is_empty(){
                    let ix=Tensor::from_slice(&eligible).to_device(scores.device());let z=scores.index_select(0,&ix);
                    let decisions=if sample{z.sigmoid().bernoulli().to_kind(Kind::Int64)}else{z.gt(0.).to_kind(Kind::Int64)};
                    let values=Vec::<i64>::try_from(decisions.to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
                    for (&j,&v) in eligible.iter().zip(&values){wanted[j as usize]=v!=0;}
                }
                let risks=Tensor::stack(&forecasts.iter().flat_map(|f|[f.natural_risk.reshape([]),f.action_risk.reshape([])]).collect::<Vec<_>>(),0);
                let risk_values=Vec::<f64>::try_from(risks.detach().to_device(tch::Device::Cpu).to_kind(Kind::Double)).map_err(|e|e.to_string())?;
                let mut terminal_candidates=Vec::new();let width=proposal_ids.len();
                for (j,((((&i,prior),intent),drive),forecast)) in proposal_ids.iter().zip(before).zip(native_intents).zip(drives).zip(forecasts).enumerate(){
                    let row=&mut rows[i];let score=scores.get(j as i64);let active_choice=eligible.binary_search(&(j as i64)).is_ok();
                    let lp=if sample&&active_choice{if wanted[j]{score.log_sigmoid()}else{(-&score).log_sigmoid()}}else{&score*0.};
                    row.record(EventKind::NativeBatch{operation:"actual_drive_forecast".into(),width});
                    let next=match row.finish_proposal(prior,intent,drive,forecast,forecast_elapsed,sample,wanted[j],lp,score,risk_values[2*j],risk_values[2*j+1]){Ok(x)=>x,Err(e)=>{row.record(EventKind::Fault{context:"actual proposal row".into(),reason:e});failed[i]=true;continue;}};
                    if next.is_none()&&row.pending_initial_task_evidence().is_none()&&row.committed.is_none()&&row.flight.is_none(){let action=row.actuals.keys().next_back().copied().ok_or("missing actual silence")?;terminal_candidates.push((i,action));}
                }
                if !terminal_candidates.is_empty(){
                    let states=Tensor::cat(&terminal_candidates.iter().map(|(i,_)|rows[*i].working.shallow_clone()).collect::<Vec<_>>(),0);
                    let choices=rows[0].model.terminal_control_batch(&states,sample)?;
                    for ((i,action),(done,lp)) in terminal_candidates.into_iter().zip(choices){rows[i].finish_terminal(action,sample,done,lp)?;}
                }
            }

        }
        for (i,row) in rows.iter_mut().enumerate(){if active[i]&&!failed[i]&&row.terminal.is_none()&&row.committed.is_none()&&row.proposal.is_some(){row.commit_next(row.clocks.external)?;}}
        if proposal_slots==0{for (i,row) in rows.iter_mut().enumerate(){if active[i]&&!failed[i]&&observation_wait[i]&&thought_wait[i]&&row.looking.is_none(){row.record(EventKind::AutonomousFeedbackYield);}}}
        Ok((thought_width,intent_width))
    }
    /// In a frozen feedback interval with no asynchronous publications or
    /// external output, process the genuine independent wait prefix and first
    /// nonwait event of each row. Suffix draws are unused, never actual events.
    /// The caller owns remaining opportunity count, not the model policy.
    pub fn feedback_tick_prefix(rows:&mut [Session],times:&mut [f64],remaining:&[usize],lookahead:usize,compute_budget:f64,sample:bool)->R<Vec<usize>>{
        if rows.is_empty()||rows.len()!=times.len()||rows.len()!=remaining.len()||lookahead==0||!finite_time(compute_budget){return Err("invalid actual frozen feedback prefix".into())}Self::audit_shared(rows)?;
        let mut used=vec![0usize;rows.len()];
        let mut fallback=vec![false;rows.len()];let mut ready=Vec::new();let mut bases=Vec::new();
        for (i,row) in rows.iter().enumerate(){if remaining[i]==0{continue}if !finite_time(times[i])||times[i]<row.clocks.external{return Err("nonmonotone actual feedback prefix clock".into())}
            if row.looking.is_some()||row.terminal.is_some()||row.proposal.is_some()||row.committed.is_some()||row.flight.is_some()||row.port_open||row.sources.values().any(|s|s.arrival>times[i])||row.sources.values().all(|s|s.packet.pair_count()==0)||lookahead==1{
                fallback[i]=true;continue
            }
            ready.push(i);bases.push(row.available());
        }
        // Existing actual path handles pending asynchronous sensor completion,
        // absent source or no-action terminal without invented wait events.
        if fallback.iter().any(|v|*v){Self::tick_batch_active(rows,times,&fallback,compute_budget,0,0.1,sample)?;for (i,&v) in fallback.iter().enumerate(){if v{used[i]=1;times[i]=rows[i].look_ready_at().unwrap_or(rows[i].clocks.external+0.05).max(rows[i].clocks.external);}}}
        if ready.is_empty(){return Ok(used)}
        let model=&rows[0].model;let hs=Tensor::cat(&ready.iter().map(|&i|rows[i].working.shallow_clone()).collect::<Vec<_>>(),0);
        let basis=model.native_read_basis(&hs)?;
        // Only public source arrival/extent/evidence is repeated. Every
        // hypothetical time is the unchanged-state ordinary next wait clock.
        let mut jobs=Vec::<(usize,f64,Vec<Available>)>::new();let mut basis_ix=Vec::new();let mut ranges=Vec::new();
        for (j,&i) in ready.iter().enumerate(){let start=jobs.len();let mut time=times[i];for _ in 0..remaining[i].min(lookahead){
            let available=bases[j].iter().map(|a|Available{id:a.id,pairs:a.pairs,arrival:a.arrival,cause:a.cause,covered:a.covered,information_rate:a.information_rate,cost:a.cost,age:(time-a.arrival).max(0.),relation:a.relation,evidence:a.evidence.as_ref().map(Tensor::shallow_clone)}).collect::<Vec<_>>();
            jobs.push((i,time,available));basis_ix.push(j as i64);time+=0.05;
        }ranges.push(start..jobs.len());}
        let ix=Tensor::from_slice(&basis_ix).to_device(hs.device());let expanded=basis.select(&ix);
        let metadata=jobs.iter().map(|(_,_,a)|a.iter().filter(|s|s.pairs>0).map(|s|(s.pairs,s.information_rate,s.cost,s.age,s.relation,s.evidence.as_ref())).collect::<Vec<_>>()).collect::<Vec<_>>();
        let source_basis=model.source_choice_basis(&expanded,&metadata)?;let scores=source_basis.scores();let width=scores.iter().map(Tensor::numel).max().ok_or("missing public feedback source support")?;
        let padded=Tensor::stack(&scores.iter().map(|s|{let x=s.flatten(0,-1);let pad=Tensor::full([(width-x.numel()) as i64],f64::NEG_INFINITY,(x.kind(),x.device()));Tensor::cat(&[x,pad],0)}).collect::<Vec<_>>(),0);
        let dist=padded.log_softmax(1,Kind::Float);let chosen=if sample{dist.exp().multinomial(1,false).squeeze_dim(1)}else{padded.argmax(1,false)};
        let chosen=Vec::<i64>::try_from(chosen.to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
        let mut controls=model.observation_control_from_basis(&source_basis,&chosen.iter().map(|&j|j as usize).collect::<Vec<_>>(),sample)?.into_iter().map(Some).collect::<Vec<_>>();
        let mut thoughts=model.thought_control_from_basis(&expanded,sample)?.into_iter().map(Some).collect::<Vec<_>>();
        // Select only the genuine first-changing event; unchanged pure wait
        // choices precede it and are recorded with their original density.
        let mut breaks=Vec::new();let mut job_rows=jobs.into_iter().map(Some).collect::<Vec<_>>();
        for range in ranges{for j in range{
            let pure=controls[j].as_ref().unwrap().mode==2&&!thoughts[j].as_ref().unwrap().0;
            if !pure{breaks.push(j);break}
            let (i,time,available)=job_rows[j].take().unwrap();let row=&mut rows[i];row.time(time)?;
            let mut c=controls[j].take().unwrap();let source=available.iter().filter(|s|s.pairs>0).nth(chosen[j] as usize).ok_or("missing actual retained wait source")?.id;
            c.logp=&c.logp+if sample{dist.get(j as i64).get(chosen[j])}else{padded.get(j as i64).get(chosen[j])*0.};
            row.record(EventKind::NativeBatch{operation:"actual_observation_control".into(),width:ready.len()});
            row.finish_observation_choice(source,available,c,time,sample,compute_budget,None,false)?;
            let (_,duration,lp)=thoughts[j].take().unwrap();let id=row.id()?;let seq=row.record(EventKind::Wait{decision:id,source:None});row.credit(id,seq,lp);row.replay_ops.push(ReplayOp::ThoughtWait{decision:id,duration,sampled:sample});row.record(EventKind::AutonomousFeedbackYield);
            used[i]+=1;times[i]=(row.clocks.external+0.05).max(row.clocks.external);
        }}
        // Real first nonwait optical requests only: batch their genuine
        // selected projections from unchanged H/causal pre-action forecast.
        let mut predict_h=Vec::new();let mut predict_c=Vec::new();let mut predict_n=Vec::new();let mut predict_o=Vec::new();let mut request_map=Vec::new();
        for &j in &breaks{let c=controls[j].as_ref().unwrap();if c.mode!=0{continue}let (i,_,a)=job_rows[j].as_ref().unwrap();let row=&rows[*i];let srcid=a.iter().filter(|s|s.pairs>0).nth(chosen[j] as usize).unwrap().id;let src=&row.sources[&srcid];
            let k=predict_h.len();predict_h.push(row.working.shallow_clone());predict_c.push(c);predict_n.push(src.packet.pair_count());predict_o.push(src.pair_offset);
            let prior=src.forecast_cause.and_then(|id|row.predictions.get(&id).map(|p|(id,p))).map(|(id,p)|{let l=predict_h.len();predict_h.push(p.forecast_state.shallow_clone());predict_c.push(c);predict_n.push(src.packet.pair_count());predict_o.push(src.pair_offset);(id,p.seq,l)});request_map.push((j,k,prior));
        }
        let mut predictions=BTreeMap::new();if !predict_h.is_empty(){let v=rows[0].model.predict_measurement_pairs_batch(&Tensor::cat(&predict_h,0),&predict_c,&predict_n,&predict_o)?;for (j,k,p) in request_map{predictions.insert(j,(v[k].shallow_clone(),p.map(|(a,s,l)|(a,s,v[l].shallow_clone()))));}}
        let mut command_ids=Vec::new();let mut state_change=Vec::new();let mut actual_breaks=Vec::new();let mut starts=vec![0.;rows.len()];
        for j in breaks{let (i,time,available)=job_rows[j].take().unwrap();let row=&mut rows[i];row.time(time)?;starts[i]=row.clocks.internal;
            let mut c=controls[j].take().unwrap();let mode=c.mode;let source=available.iter().filter(|s|s.pairs>0).nth(chosen[j] as usize).unwrap().id;
            c.logp=&c.logp+if sample{dist.get(j as i64).get(chosen[j])}else{padded.get(j as i64).get(chosen[j])*0.};
            row.record(EventKind::NativeBatch{operation:"actual_observation_control".into(),width:ready.len()});
            let (id,work)=row.finish_observation_choice(source,available,c,time,sample,compute_budget,predictions.remove(&j),true)?;if id.is_some()&&row.model.operator_version>=19{command_ids.push(i);}
            if let Some((duration,lp,origin))=work{state_change.push((i,duration,lp,origin));}
            actual_breaks.push((i,j,mode));used[i]+=1;
        }
        Self::finish_sensor_commands_batch(rows,&command_ids)?;
        if !state_change.is_empty(){let hs=Tensor::cat(&state_change.iter().map(|(i,_,_,_)|rows[*i].working.shallow_clone()).collect::<Vec<_>>(),0);let spans=state_change.iter().map(|(_,d,_,_)|*d).collect::<Vec<_>>();
            let next=rows[0].model.think_batch(&hs,&spans)?;let valid=finite_rows(&next)?;
            for (k,(i,d,lp,origin)) in state_change.into_iter().enumerate(){if !valid[k]{return Err("nonfinite actual feedback prefix optical work".into())}rows[i].finish_thought(d,lp,sample,origin,next.narrow(0,k as i64,1),true)?;}
        }
        // Native work or v19 self-sensor command changes H; discard only the
        // speculative old-H following thought sample and draw on actual state.
        let fresh=actual_breaks.iter().filter_map(|(i,j,m)|(*m==1||(*m==0&&rows[*i].model.operator_version>=19)).then_some((*i,*j))).collect::<Vec<_>>();
        if !fresh.is_empty(){let hs=Tensor::cat(&fresh.iter().map(|(i,_)|rows[*i].working.shallow_clone()).collect::<Vec<_>>(),0);let fresh_basis=rows[0].model.native_read_basis(&hs)?;
            for ((_,j),v) in fresh.into_iter().zip(rows[0].model.thought_control_from_basis(&fresh_basis,sample)?){thoughts[j]=Some(v);}
        }
        let mut brain_work=Vec::new();for &(i,j,_mode) in &actual_breaks{let row=&mut rows[i];let (go,d,lp)=thoughts[j].take().unwrap();let budget=(compute_budget-(row.clocks.internal-starts[i])).max(0.);
            if go&&d>0.&&d<=budget{brain_work.push((i,d,lp));}
            else if !go{let id=row.id()?;let seq=row.record(EventKind::Wait{decision:id,source:None});row.credit(id,seq,lp);row.replay_ops.push(ReplayOp::ThoughtWait{decision:id,duration:d,sampled:sample});}
            else{row.record(EventKind::Interrupted{action:None,reason:"internal work resource unavailable".into()});}
        }
        if !brain_work.is_empty(){let hs=Tensor::cat(&brain_work.iter().map(|(i,_,_)|rows[*i].working.shallow_clone()).collect::<Vec<_>>(),0);let spans=brain_work.iter().map(|(_,d,_)|*d).collect::<Vec<_>>();let next=rows[0].model.think_batch(&hs,&spans)?;let valid=finite_rows(&next)?;let width=brain_work.len();
            for (k,(i,d,lp)) in brain_work.into_iter().enumerate(){if !valid[k]{return Err("nonfinite actual feedback prefix brain work".into())}rows[i].record(EventKind::NativeBatch{operation:"actual_think".into(),width});rows[i].finish_thought(d,lp,sample,WorkPolicy::NativeThought{sampled:sample},next.narrow(0,k as i64,1),true)?;}
        }
        for (i,_,_) in actual_breaks{times[i]=rows[i].look_ready_at().unwrap_or(rows[i].clocks.external+0.05).max(rows[i].clocks.external);}
        Ok(used)
    }
    // Every constructor and actual state-changing event already validates
    // finite numerical fields; shared-storage audit only needs invariants
    // of storage, epoch and layout, not 2N duplicate device barriers.
    fn audit_shared(rows:&[Session])->R<()>{
        let first=rows.first().ok_or("empty shared runtime")?;
        for row in rows.iter().skip(1){
            if row.epoch!=first.epoch||row.model.operator_version!=first.model.operator_version||!same_state_layout(&row.working,&first.working)||!same_state_layout(&row.persistent,&first.persistent)||row.model.parameters.len()!=first.model.parameters.len()||first.model.parameters.iter().any(|(k,t)|row.model.parameters.get(k).is_none_or(|other|other.data_ptr()!=t.data_ptr())){return Err("independent runtime contexts must share exact one parameter storage and epoch".into());}
        }Ok(())
    }
    pub fn tick(&mut self,time:f64,compute_budget:f64,proposal_slots:usize,forecast_elapsed:f64,sample:bool)->R<()> {
        Self::tick_batch(std::slice::from_mut(self),&[time],compute_budget,proposal_slots,forecast_elapsed,sample).map(|_|())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tch::{Device,no_grad};
    use crate::checkpoint::load_checkpoint;
    fn prepare_test_backend()->R<()>{
        if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1")&&!crate::device::cuda_available()?{return Err("requested actual CUDA runtime not available".into())}
        Ok(())
    }
    fn real_session()->R<Session>{
        let p=std::env::var_os("UNDEFINED_29_IMPORT").map(PathBuf::from).unwrap_or_else(||PathBuf::from("private/native29_import"));
        let gpu=std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1");
        let device=if gpu{if !crate::device::cuda_available()?{return Err("requested actual CUDA runtime not available".into());}Device::Cuda(0)}else{Device::Cpu};
        let ck=load_checkpoint(&p,device).map_err(|e|e.to_string())?;
        let residual=ck.manifest.legacy_geometry.residual_transport_strength;
        Session::new(Model::new(ck.parameters,residual)?,ck.initial,None)
    }
    /// Controlled physical port mechanism fixture ONLY. This known external
    /// physical block checks framing, irreversible ACK and actual field updates.
    /// It does not teach language, choose an answer in deployment, or claim
    /// that the frozen model autonomously emits this known byte sequence.
    fn stage_fixture(s:&mut Session,raw:RawSource,ended:bool,time:f64)->R<Id>{
        s.time(time)?;let offset=s.future_pair_offset()?;let codec=s.model.codec()?;
        let block=codec.encode(&raw,offset)?;
        let before=s.working.shallow_clone();let intent=s.model.intent_at(&before,0.01)?;let duration=intent.duration;
        s.working=intent.state.shallow_clone();s.clocks.internal+=duration;
        let zero=Tensor::zeros([1,48],(s.working.kind(),s.working.device()));
        let (persist,write,lp)=if v11_state(&s.working){s.model.query_commit(&s.working,&s.persistent)}else{s.model.commit(&s.working,&s.persistent,&zero,false)};s.persistent=persist;
        let seq=s.record(EventKind::IntentComputed{duration});let id=s.id()?;s.credit(id,seq,lp);
        s.replay_ops.push(ReplayOp::Intent{decision:id,duration,write,sampled:false});
        let drive=Drive{wave:block.carrier.flatten(0,-1),length:block.pair_count()*2,ended,nbits:block.nbits,logp:zero_lp(&s.working),pair_offset:offset as usize,raw:None,noise:None,behavior_mean:None,behavior_scale:None,behavior_discrete:None,refinement:Vec::new(),slots:1};
        let forecast=s.model.forecast_action(&before,&intent,&drive,0.1)?;
        let action=s.id()?;let a=scalar(&forecast.natural_risk.reshape([]))?;let b=scalar(&forecast.action_risk.reshape([]))?;
        let seq=s.record(EventKind::Proposed{action,nbits:block.nbits,pairs:block.pair_count(),ended,natural_risk:a,action_risk:b});
        s.origins.insert(action,OriginSnapshot{before:snapshot(&before),prefix:None,prefix_len:s.replay_ops.len().saturating_sub(1),duration:intent.duration,drive:drive.snapshot(),elapsed:0.1,intervenes:true});
        s.remember_prediction(action,seq,intent,forecast,true,&drive);s.credit(action,seq,zero_lp(&s.working));
        s.replay_ops.push(ReplayOp::Proposal{action,drive:drive.snapshot(),elapsed:0.1,intervenes:true,sampled:false,behavior_intervention_logit:None});
        if let Some(old)=s.proposal.take(){s.record(EventKind::Revision{discarded:old.action});}
        s.proposal=Some(Proposed{action,block,codec:codec.snapshot(),ended});Ok(action)
    }
    #[test]
    #[ignore = "requires actual frozen private 09g migration, no training"]
    fn actual_model_interleaved_physical_commitment_and_replay()->R<()> {
        prepare_test_backend()?;
        if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){crate::device::cuda_available()?;}
        no_grad(||{
        tch::set_num_threads(1);
        let mut s=real_session()?;
        let start=snapshot(s.working());let start_persistent=snapshot(s.persistent());
        let source=s.publish_available(&RawSource::text("真实物理信息"),0.,None)?;
        assert!(s.working().equal(&start)&&s.persistent().equal(&start_persistent));
        let len=s.available()[0].pairs;
        let mut control=s.model.observation_control(s.working(),len,0.,0.,false)?;
        control.mode=0;control.center=1;control.radius=2;control.duration=0.2;control.precision=0.;control.latent=None;control.logp=zero_lp(s.working());
        let look=s.start_observation(source,control,0.,false)?;
        let first=stage_fixture(&mut s,RawSource::utf8_chunk(vec![0xe4]),false,0.01)?;
        assert!(s.arrive_feedback(first,&RawSource::text("尚未发生"),0.01).is_err());
        assert!(s.record_outcome(first,0.,0.01).is_err());
        s.commit_next(0.01)?;
        let packet=s.poll_output(1,0.02)?.ok_or("missing real first physical fragment")?;
        let before_ack=snapshot(s.working());let internal=s.clocks.internal;let requested=snapshot(&packet.carrier);
        assert!(s.working().equal(&before_ack));assert_eq!(s.clocks.output_pairs,0);
        let delivery=s.ack_output(packet.ticket,1,0.03,false)?;
        assert!(!delivery.complete&&delivery.valid.is_none()&&delivery.state_fault.is_none());
        assert_eq!(s.clocks.internal,internal);assert_eq!(s.clocks.output_pairs,1);
        assert!(s.sent()[0].carrier.equal(&requested));
        let prefeedback=snapshot(s.working());
        let feedback=s.arrive_feedback(first,&RawSource::text("真实反馈"),0.04)?;
        assert!(s.working().equal(&prefeedback));
        s.think_chosen(0.02,zero_lp(s.working()),0.05,false)?;
        assert!(s.clocks.internal>internal);assert_eq!(s.clocks.output_pairs,1);
        let measurement=s.complete_observation(look,0.21,false)?;
        assert_eq!(measurement.region,vec![0,1,2,3]);assert!((s.clocks.eye-0.2).abs()<1e-10);
        let n=s.available().iter().find(|x|x.id==feedback).unwrap().pairs;
        let mut control=s.model.observation_control(s.working(),n,0.,0.,false)?;control.mode=0;control.center=0;control.radius=1;control.duration=0.005;control.precision=0.;control.latent=None;control.logp=zero_lp(s.working());
        let future_look=s.start_observation(feedback,control,0.211,false)?;
        let _=s.complete_observation(future_look,0.217,false)?;
        assert!(s.measurements().last().unwrap().originating_forecast.is_none(),"a partial wire ACK cannot be scored by a complete-block forecast");
        let old=stage_fixture(&mut s,RawSource::utf8_chunk(vec![b'x']),false,0.22)?;
        let final_action=stage_fixture(&mut s,RawSource::utf8_chunk(vec![0xbd,0xa0]),true,0.23)?;
        assert!(s.record_outcome(old,0.,0.23).is_err());
        assert_eq!(s.committed_action(),Some(first));assert_eq!(s.pending_action(),Some(final_action));
        assert!(s.sent()[0].carrier.equal(&requested));
        let packet=s.poll_output(24,0.24)?.ok_or("missing actual first block suffix")?;
        let n=packet.carrier.size()[0] as usize;
        let delivery=s.ack_output(packet.ticket,n,0.25,false)?;
        assert!(delivery.complete&&delivery.valid==Some(true)&&delivery.text.is_empty()&&delivery.state_fault.is_none());
        // The first committed block is now complete, but the expression is
        // not complete: a new actual response can be acquired while the next
        // commitment is being sent. Its prior full-block prediction was made
        // before the originating ACK, not reconstructed from the response.
        let matched_feedback=s.arrive_feedback(first,&RawSource::text("实际回应"),0.251)?;
        let n=s.available().iter().find(|x|x.id==matched_feedback).unwrap().pairs;
        let mut control=s.model.observation_control(s.working(),n,0.,0.,false)?;control.mode=0;control.center=0;control.radius=1;control.duration=0.004;control.precision=0.;control.latent=None;control.logp=zero_lp(s.working());
        let future_look=s.start_observation(matched_feedback,control,0.252,false)?;
        assert_eq!(s.commit_next(0.253)?,final_action);
        let _=s.complete_observation(future_look,0.257,false)?;
        let origin=s.measurements().last().and_then(|m|m.originating_forecast.as_ref()).ok_or("missing actual prior causal forecast of complete-block feedback")?;assert_eq!(origin.0,first);
        let mut text=String::new();let mut time=0.26;
        while let Some(packet)=s.poll_output(24,time)?{
            time+=0.01;
            let delivery=s.ack_measured_output(packet.ticket,&packet.carrier,time,false)?;
            assert!(delivery.state_fault.is_none());text.push_str(&delivery.text);
            if delivery.complete {assert!(delivery.valid==Some(true)&&delivery.stream_end);break;}
        }
        assert_eq!(text,"你");assert!(s.sent()[0].carrier.equal(&requested));
        let outcome=s.record_outcome(final_action,0.,time+0.01)?;
        let demo=s.publish_demonstration(final_action,source,&RawSource::utf8_chunk(vec![0xbd,0xa0]),time+0.011)?;
        assert!(!s.actual_objectives(&[outcome])?.iter().any(|g|g.name=="actual_demonstrated_physical_drive"),"unread demonstration became hidden output target");
        let n=s.available().iter().find(|x|x.id==demo).unwrap().pairs;
        let mut control=s.model.observation_control(s.working(),n,0.,0.,false)?;control.mode=0;control.center=0;control.radius=0;control.duration=0.002;control.precision=0.05;control.latent=None;control.logp=zero_lp(s.working());
        let demo_look=s.start_observation(demo,control,time+0.012,false)?;
        let measured_demo=s.complete_observation(demo_look,time+0.015,false)?;assert_eq!(measured_demo.region,vec![0]);
        let replay=s.fixed_replay()?;
        let wd=(replay.working-s.working()).abs().max().double_value(&[]);
        let pd=(replay.persistent-s.persistent()).abs().max().double_value(&[]);
        assert!(wd<1e-5&&pd<1e-5,"frozen actual replay ({wd}, {pd})");
        let groups=s.actual_objectives(&[outcome])?;
        assert!(groups.iter().any(|g|g.name=="actual_prior_measurement"));
        assert!(groups.iter().any(|g|g.name=="actual_action_risk"));
        assert!(groups.iter().any(|g|g.name=="actual_future_physical_feedback"));
        assert!(groups.iter().any(|g|g.name=="actual_demonstrated_physical_drive"));
        assert!(groups.iter().all(|g|g.loss.isfinite().all().int64_value(&[])!=0));
        s.finish_task(outcome,&[first,final_action],time+0.02)?;
        assert!(s.export_quiescent().is_err());
        s.retire_source(source,time+0.03)?;s.retire_source(feedback,time+0.03)?;s.retire_source(matched_feedback,time+0.03)?;s.retire_source(demo,time+0.03)?;
        let q=s.export_quiescent()?;
        let seq=q.next_event_seq;let c=s.clocks;let w=snapshot(s.working());let p=snapshot(s.persistent());
        let model=Model::new(s.model.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),s.model.residual_strength)?;
        let mut restored=Session::restore(model,q)?;
        assert_eq!(restored.clocks,c);assert!(restored.working().equal(&w)&&restored.persistent().equal(&p));
        assert!(restored.sent()[0].carrier.equal(&requested));
        restored.arrive_feedback(final_action,&RawSource::text("新到达的真实信息"),time+0.04)?;
        assert_eq!(restored.events()[0].seq,seq);assert!(restored.working().equal(&w));
        println!("actual 09g runtime {:?}: physical output={text}, pairs={}, internal={}, eye={}, replay working={}, durable={}, genuine objectives={}, restored causal next={seq}",w.device(),c.output_pairs,c.internal,c.eye,wd,pd,groups.len());
        Ok(())
    })}
    #[test]
    #[ignore = "requires actual frozen private 09g migration, no parameter update"]
    fn actual_sampled_control_density_and_conditional_gradient()->R<()> {
        prepare_test_backend()?;
        if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){crate::device::cuda_available()?;tch::Cuda::manual_seed(29057);}
        tch::set_num_threads(1);tch::manual_seed(29057);
        let mut s=real_session()?;
        let source=s.publish_available(&RawSource::text("真实新条件abc"),0.,None)?;
        let mut time=0.;let mut attempts=0usize;
        // Every draw is an actual native policy occurrence, including wait or
        // internal work. No resampling until a known location or target.
        while s.measurements().is_empty()&&attempts<16 {
            s.choose_observation(time,true)?;attempts+=1;
            if let Some(id)=s.look_pending(){time=s.look_ready_at().unwrap();s.complete_observation(id,time,true)?;}else{time+=0.01;}
        }
        if s.measurements().is_empty(){return Err("frozen actual sampled policy never acquired information in finite fixture".into());}
        // Check same actual random latents/durable choices (not another sample).
        let replay=s.fixed_replay()?;let mut max_lp=0f64;
        for c in s.current_credits(){if let Some(lp)=replay.credits.get(&c.decision_id){max_lp=max_lp.max((lp-&c.log_prob).abs().double_value(&[]));}}
        let error=(&replay.working-s.working()).abs().max().double_value(&[]);
        assert!(max_lp<2e-3&&error<1e-5,"actual latent log-density replay {max_lp}, field replay {error}");
        // One actual acquired condition, no optimizer or synthetic target.
        // Gradient measures only sensitivity of its true physical fit and
        // actual sampled control, not learned language or a course result.
        let m=s.measurements().last().unwrap();let post=physical_error(&m.post_prediction,&m.actual,&m.valid)?;
        let credit=s.current_credits().find(|c|c.decision_id==m.decision).ok_or("real acquired control log-density missing")?;
        let pre=physical_error(&m.predicted,&m.actual,&m.valid)?;
        let objective=post.shallow_clone()+credit.log_prob.shallow_clone()*(post.detach()-pre.detach());
        let gradients=Tensor::f_run_backward(&[objective],&[&s.model.parameters["observation_action.weight"],&s.model.parameters["tensor_eye_input"]],false,false).map_err(|e|e.to_string())?;
        let gn=gradients.iter().map(|g|if g.defined(){g.norm().double_value(&[])}else{0.}).collect::<Vec<_>>();
        assert!(gn.iter().all(|v|v.is_finite()));
        println!("actual sampled 09g fixture {:?}: attempts={attempts}, source={source}, actual region={:?}, latent replay error={max_lp}, field replay error={error}, real conditional gradient norms={:?}",s.working().device(),s.measurements().last().unwrap().valid.sum(Kind::Int64).int64_value(&[]),gn);
        Ok(())
    }

    #[test]
    #[ignore = "requires actual frozen private 09g migration, no training"]
    fn actual_silence_and_delayed_epoch_evidence()->R<()> {
        prepare_test_backend()?;
        no_grad(||{
            tch::set_num_threads(1);tch::manual_seed(30107);
            let mut s=real_session()?;
            let source=s.publish_available(&RawSource::text("real request"),0.,None)?;
            let n=s.available()[0].pairs;
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
            c.mode=0;c.center=0;c.radius=1;c.duration=0.2;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
            let look=s.start_observation(source,c,0.,false)?;
            let mut silence=None;
            for _ in 0..32 {
                if let Some(_)=s.stage_expression(0.01,1,0.1,true)?{s.discard_proposal(0.01)?;}
                else{silence=s.actual_action_ids().last().copied();break;}
            }
            let silence=silence.ok_or("fixture obtained no autonomous sampled silence")?;
            assert_eq!(s.terminal_action(),None);
            assert_eq!(s.look_pending(),Some(look));
            assert!(!s.actuals[&silence].ended);
            s.complete_observation(look,0.21,false)?;
            // Controlled physical fixture, not a claim of learned expression.
            let action=stage_fixture(&mut s,RawSource::text("A"),true,0.22)?;
            s.commit_next(0.22)?;
            let packet=s.poll_output(24,0.23)?.unwrap();
            let d=s.ack_output(packet.ticket,packet.carrier.size()[0] as usize,0.24,false)?;
            assert!(d.complete&&d.valid==Some(true));
            let first=s.record_outcome(action,0.4,0.25)?;
            let demo=s.publish_demonstration(action,source,&RawSource::text("abcdefghijklmnop"),0.26)?;
            assert!(!s.actual_objectives(&[first])?.iter().any(|g|g.name=="actual_demonstrated_boundary"));
            // Explicitly exercise the lifecycle transition without updating
            // any parameter or moment. No optimizer/training in this fixture.
            s.learning_committed(true,&[first])?;
            assert_eq!(s.epoch(),1);
            let n=s.available().iter().find(|x|x.id==demo).unwrap().pairs;
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
            c.mode=0;c.center=n-1;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
            let l=s.start_observation(demo,c,0.27,false)?;
            let acquired=s.complete_observation(l,0.30,false)?;
            assert!(acquired.terminal_boundary.is_some());
            assert!(acquired.region[0]>=DEVICE_PAIRS,"actual acquired long demo must reach beyond original one-slot drive");
            let feedback=s.arrive_feedback(action,&RawSource::text("real reply"),0.31)?;
            let n=s.available().iter().find(|x|x.id==feedback).unwrap().pairs;
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
            c.mode=0;c.center=0;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
            let l=s.start_observation(feedback,c,0.32,false)?;
            s.complete_observation(l,0.35,false)?;
            assert_eq!(s.measurements().last().unwrap().originating_forecast.as_ref().map(|x|x.0),Some(action));
            let second=stage_fixture(&mut s,RawSource::text("B"),true,0.36)?;
            s.commit_next(0.36)?;
            let d=s.poll_output(24,0.37)?.unwrap();
            s.ack_output(d.ticket,d.carrier.size()[0] as usize,0.38,false)?;
            let result=s.record_outcome(second,0.2,0.39)?;
            let groups=s.actual_objectives(&[result])?;
            let names=groups.iter().map(|g|g.name.as_str()).collect::<Vec<_>>();
            assert!(names.contains(&"actual_demonstrated_boundary")&&names.contains(&"actual_demonstrated_physical_drive")&&names.contains(&"actual_future_physical_feedback"));
            println!("actual 30 causal fixture: silence {silence} did not cancel sensor; delayed source {demo} after epoch 1; actual boundary {:?}; fresh objectives {:?}",acquired.terminal_boundary,names);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires actual frozen private 09g migration, no training"]
    fn actual_port_end_can_continue()->R<()> {
        prepare_test_backend()?;
        no_grad(||{
            tch::set_num_threads(1);tch::manual_seed(30115);
            let mut s=real_session()?;
            let mut time=0.;
            let source=s.publish_available(&RawSource::text("new available observation"),time,None)?;
            for _ in 0..32{
                time+=0.01;let action=stage_fixture(&mut s,RawSource::text("A"),true,time)?;
                s.commit_next(time)?;
                time+=0.01;let p=s.poll_output(24,time)?.unwrap();
                time+=0.01;let delivery=s.ack_output(p.ticket,p.carrier.size()[0] as usize,time,true)?;
                assert!(delivery.stream_end&&delivery.valid==Some(true));
                if s.terminal_action().is_none(){
                    assert!(!s.wire_open());
                    let n=s.available().iter().find(|x|x.id==source).unwrap().pairs;
                    let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
                    c.mode=0;c.center=0;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
                    let l=s.start_observation(source,c,time,false)?;
                    s.complete_observation(l,time+0.03,false)?;
                    assert_eq!(s.terminal_action(),None);
                    let replay=s.fixed_replay()?;
                    assert!((&replay.working-s.working()).abs().max().double_value(&[])<1e-5);
                    println!("actual port end of action {action} retained native continuation and later physical observation");
                    return Ok(());
                }
                time+=0.01;let index=s.record_outcome(action,1.,time)?;
                s.finish_task(index,&[action],time)?;
            }
            Err("actual frozen native terminal control did not sample continuation in finite fixture".into())
        })
    }

    #[test]
    #[ignore = "requires actual frozen private 09g migration, no training"]
    fn actual_all_failure_history_uses_past_baseline()->R<()>{
        prepare_test_backend()?;
        no_grad(||{
            tch::set_num_threads(1);tch::manual_seed(30126);
            let mut s=real_session()?;
            let mut time=0.;
            for i in 0..2{
                s.begin_task(time)?;
                s.publish_available(&RawSource::text(if i==0{"actual task one"}else{"different physical task two"}),time,None)?;
                time+=0.01;let a=stage_fixture(&mut s,RawSource::text("bad"),true,time)?;
                s.commit_next(time)?;
                time+=0.01;let p=s.poll_output(24,time)?.unwrap();
                time+=0.01;s.ack_output(p.ticket,p.carrier.size()[0] as usize,time,true)?;
                time+=0.01;let o=s.record_outcome(a,1.,time)?;
                assert_eq!(s.outcomes()[o].baseline,if i==0{None}else{Some(1.)});
                let groups=s.actual_objectives(&[o])?;
                let score=groups.iter().find(|g|g.name=="actual_task_credit").ok_or("actual score density missing")?;if i==1{assert_eq!(score.loss.double_value(&[]),0.);}
                assert!(groups.iter().any(|g|g.name=="actual_action_risk"));
                s.finish_task(o,&[a],time)?;
            }
            println!("actual task history baseline first None, second 1; two actual losses 1, first score unbiased high variance; second zero advantage; prediction remains learnable");
            Ok(())
        })
    }

    #[test]
    #[ignore = "actual frozen 09h parent, in-memory mechanism diagnostic only"]
    fn real_evidence_update_then_late_feedback_has_gradient()->R<()>{
        prepare_test_backend()?;
        tch::set_num_threads(1);tch::manual_seed(30901);
        let gpu=std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1");
        let dev=if gpu {if !crate::device::cuda_available()?{return Err("actual CUDA unavailable".into())}Device::Cuda(0)}else{Device::Cpu};
        let path=PathBuf::from("private/native29_course_09h");
        let before_manifest=std::fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?;
        let before_payload=std::fs::read(path.join("tensors.bin")).map_err(|e|e.to_string())?;
        let mut cp=load_checkpoint(&path,dev).map_err(|e|e.to_string())?;
        crate::learn::migrate_native_v9(&mut cp.parameters,&mut cp.optimizer)?;
        let before_steps=cp.optimizer.steps;
        let model=Model::new(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength)?;
        let mut s=match cp.runtime.take(){Some(q)=>Session::restore(model,q)?,None=>Session::new(model,cp.initial,None)?};
        let t=s.clocks.external;
        assert!(!s.has_unlearned_measurements());
        assert!(s.actual_objectives(&[]).is_err());
        let source=s.publish_available(&RawSource::text("actual optical calibration sample"),t,None)?;
        let n=s.available().iter().find(|a|a.id==source).unwrap().pairs;
        let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
        c.mode=0;c.center=1;c.radius=1;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
        let l=s.start_observation(source,c,t,false)?;
        s.complete_observation(l,t+0.03,false)?;
        let action=stage_fixture(&mut s,RawSource::text("A"),true,t+0.04)?;
        s.commit_next(t+0.04)?;
        let p=s.poll_output(24,t+0.05)?.unwrap();
        s.ack_output(p.ticket,p.carrier.size()[0] as usize,t+0.06,false)?;
        // The exterior sends no score at this point. The actually acquired
        // optical evidence alone must support a finite parameter transaction.
        assert!(s.outcomes().is_empty()&&s.has_unlearned_measurements());
        let report=s.learn_actual(&mut cp.optimizer,&[])?;
        assert!(report.accepted,"real evidence-only finite transaction rejected: {}",report.reason);
        assert_eq!(cp.optimizer.steps,before_steps+1);
        assert!(report.accepted_update_norm>0.);
        assert!(!s.has_unlearned_measurements());
        assert!(s.actual_objectives(&[]).is_err());
        // An actual new exterior reply arrives only after the optimizer commit.
        let reply=s.arrive_feedback(action,&RawSource::text("measured reply after update"),t+0.07)?;
        let n=s.available().iter().find(|a|a.id==reply).unwrap().pairs;
        let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
        c.mode=0;c.center=0;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
        let l=s.start_observation(reply,c,t+0.08,false)?;
        s.complete_observation(l,t+0.11,false)?;
        let groups=s.actual_objectives(&[])?;
        let future=groups.iter().find(|g|g.name=="actual_future_physical_feedback").ok_or("delayed causal forecast objective missing")?;
        let g=Tensor::f_run_backward(&[&future.loss],&[&s.model.parameters["future_readout.weight"]],false,false).map_err(|e|e.to_string())?;
        let norm=g[0].norm().double_value(&[]);
        assert!(norm.is_finite()&&norm>0.);
        assert_eq!(before_manifest,std::fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?);
        assert_eq!(before_payload,std::fs::read(path.join("tensors.bin")).map_err(|e|e.to_string())?);
        println!("actual {:?} 09h evidence-only update, steps {}→{}, net norm {}, delayed real target gradient {}, no external task score, disk bytes unchanged",dev,before_steps,cp.optimizer.steps,report.accepted_update_norm,norm);
        Ok(())
    }

    #[test]
    #[ignore = "actual frozen native mechanism only, no training"]
    fn independent_contexts_actual_batched_dispatch()->R<()>{
        no_grad(||{
            tch::set_num_threads(1);
            let a=real_session()?;
            let b=Session::new(Model::new(a.model.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),a.model.residual_strength)?,snapshot(a.working()),Some(snapshot(a.persistent())))?;
            let mut rows=vec![a,b];
            let sources=[rows[0].publish_available(&RawSource::text("independent A"),0.,None)?,rows[1].publish_available(&RawSource::text("different independent B"),0.1,None)?];
            for i in 0..2{let row=&mut rows[i];let n=row.available()[0].pairs;let mut c=row.model.observation_control(row.working(),n,0.,0.,false)?;c.mode=0;c.center=i;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(row.working());row.start_observation(sources[i],c,i as f64*0.1,false)?;}
            let (thought,intent)=Session::tick_batch(&mut rows,&[0.03,0.13],10.,2,0.1,false)?;
            assert_eq!(intent,2);
            assert_eq!(rows[0].clocks.external,0.03);assert_eq!(rows[1].clocks.external,0.13);
            for row in &rows{assert!(row.events().iter().any(|e|matches!(&e.kind,EventKind::NativeBatch{operation,width} if operation=="actual_observation"&&*width==2)));}
            for row in &rows{let replay=row.fixed_replay()?;let error=(&replay.working-row.working()).abs().max().double_value(&[]);assert!(error<1e-4,"actual independent batch replay mismatch {error}");}
            println!("real independently dispatched shared model: actual native thought batch={thought}, intent batch={intent}, separate clocks and histories");
            Ok(())
        })
    }

    #[test]
    #[ignore = "actual frozen 09h parent, shared in-memory mechanism only"]
    fn shared_context_actual_pooled_update()->R<()>{
        tch::set_num_threads(1);
        let gpu=std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1");
        let dev=if gpu{prepare_test_backend()?;Device::Cuda(0)}else{Device::Cpu};
        let path=PathBuf::from("private/native29_course_09h");
        let mut cp=load_checkpoint(&path,dev).map_err(|e|e.to_string())?;
        crate::learn::migrate_native_v9(&mut cp.parameters,&mut cp.optimizer)?;
        let start=cp.optimizer.steps;let a=Session::new(Model::new(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength)?,cp.initial,None)?;
        let b=Session::new(Model::new(a.model.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),a.model.residual_strength)?,snapshot(a.working()),Some(snapshot(a.persistent())))?;
        let mut rows=vec![a,b];
        for i in 0..2{let row=&mut rows[i];let id=row.publish_available(&RawSource::text(if i==0{"actual distinct source one"}else{"independent other signal"}),0.,None)?;
            let n=row.available()[0].pairs;let mut c=row.model.observation_control(row.working(),n,0.,0.,false)?;
            c.mode=0;c.center=2;c.radius=i;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(row.working());
            let l=row.start_observation(id,c,0.,false)?;row.complete_observation(l,0.03,false)?;}
        let fields=rows.iter().map(|r|snapshot(r.working())).collect::<Vec<_>>();
        let report=Session::learn_contexts(&mut rows,&mut cp.optimizer,&[vec![],vec![]])?;
        assert!(report.accepted,"actual shared evidence-only update rejected: {}",report.reason);
        assert_eq!(cp.optimizer.steps,start+1);
        assert_eq!(rows[0].epoch(),1);assert_eq!(rows[1].epoch(),1);
        for (r,h) in rows.iter().zip(fields){assert!(r.working().equal(&h)&&!r.has_unlearned_measurements());}
        println!("real {:?} shared actual pooled independent context update: count 1+3 real physical pairs, step {}→{}, norm {}, unchanged separate states",dev,start,cp.optimizer.steps,report.accepted_update_norm);
        Ok(())
    }

    #[test]
    fn native10_actual_gpu_shared_update_from_frozen_217()->R<()>{
        tch::set_num_threads(1);prepare_test_backend()?;
        let dev=if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){Device::Cuda(0)}else{Device::Cpu};
        let path=PathBuf::from("private/native30_course_09i");let old=std::fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?;
        let mut cp=load_checkpoint(&path,dev).map_err(|e|e.to_string())?;crate::learn::migrate_native_v10(&mut cp.parameters,&mut cp.optimizer)?;
        let start=cp.optimizer.steps;let state=cp.runtime.as_ref().ok_or("missing real frozen state")?;let h=snapshot(&state.working);let p=snapshot(&state.persistent);
        let a=Session::new(Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,10)?,snapshot(&h),Some(snapshot(&p)))?;
        let b=Session::new(Model::new_at(a.model.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),a.model.residual_strength,10)?,snapshot(&h),Some(snapshot(&p)))?;
        let mut rows=vec![a,b];
        // Compare independent mixed GPU rows before the real acquired pairs.
        let hh=Tensor::cat(&[&h,&h],0).detach().set_requires_grad(true);let out=rows[0].model.think_batch(&hh,&[0.09,0.21])?;
        let a=rows[0].model.think(&h,0.09)?;let b=rows[0].model.think(&h,0.21)?;
        let error=(&out-Tensor::cat(&[a,b],0)).abs().max().double_value(&[]);assert!(error<1e-5);
        let grad=Tensor::run_backward(&[out.narrow(0,0,1).square().sum(hh.kind())],&[&hh],false,false).remove(0);assert_eq!(grad.narrow(0,1,1).abs().max().double_value(&[]),0.);
        for i in 0..2{let row=&mut rows[i];let id=row.publish_available(&RawSource::text(if i==0{"actual independent new calibration"}else{"another physical observation"}),0.,None)?;
            let n=row.available()[0].pairs;let mut c=row.model.observation_control(row.working(),n,0.,0.,false)?;
            c.mode=0;c.center=2;c.radius=i;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(row.working());let l=row.start_observation(id,c,0.,false)?;row.complete_observation(l,0.03,false)?;}
        let fields=rows.iter().map(|r|snapshot(r.working())).collect::<Vec<_>>();let report=Session::learn_contexts(&mut rows,&mut cp.optimizer,&[vec![],vec![]])?;
        assert!(report.accepted,"real v10 shared condition-only update rejected: {}",report.reason);assert_eq!(cp.optimizer.steps,start+1);
        for (r,h) in rows.iter().zip(fields){assert!(r.working().equal(&h)&&!r.has_unlearned_measurements());}
        assert_eq!(std::fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?,old);
        println!("v10 real {dev:?} shared native per-row error {error:e}, cross-row gradient 0, 1+3 actual measured pairs one real in-memory update {start}→{} norm {}, no checkpoint write",cp.optimizer.steps,report.accepted_update_norm);Ok(())
    }
    #[test]
    #[ignore = "actual frozen 09j parent; v11 query lifecycle, no training"]
    fn v11_query_clock_and_h_without_x_write()->R<()>{
        no_grad(||{
            tch::set_num_threads(1);prepare_test_backend()?;
            let dev=if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){Device::Cuda(0)}else{Device::Cpu};
            let mut cp=load_checkpoint(&PathBuf::from("private/native31_course_09j"),dev).map_err(|e|e.to_string())?;
            crate::learn::migrate_native_v11(&mut cp.parameters,&mut cp.optimizer)?;
            let q=cp.runtime.take().ok_or("missing actual parent query state")?;
            let augment=|x:&Tensor|Tensor::cat(&[x.shallow_clone(),Tensor::zeros([1,6,2,2,2],(x.kind(),x.device()))],1);
            let mut s=Session::new_independent(Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,11)?,augment(&q.working),Some(augment(&q.persistent)),q.epoch)?;
            let x=snapshot(&s.working().narrow(1,0,480));let px=snapshot(&s.persistent().narrow(1,120,360));let h=snapshot(&s.working().narrow(1,480,6));
            s.think_chosen(0.05,zero_lp(s.working()),0.,false)?;
            assert!(s.working().narrow(1,0,480).equal(&x));assert!(s.persistent().narrow(1,120,360).equal(&px));
            assert!(s.persistent().narrow(1,480,6).equal(&s.working().narrow(1,480,6)));
            let dh=(&s.working().narrow(1,480,6)-h).abs().max().double_value(&[]);
            let _=s.stage_expression(0.01,1,0.1,false)?;
            assert!(s.working().narrow(1,0,480).equal(&x));assert!(s.persistent().narrow(1,120,360).equal(&px));
            assert!(s.persistent().narrow(1,480,6).equal(&s.working().narrow(1,480,6)));
            let r=s.fixed_replay()?;let ew=(&r.working-s.working()).abs().max().double_value(&[]);let ep=(&r.persistent-s.persistent()).abs().max().double_value(&[]);
            assert!(ew<1e-5&&ep<1e-5);
            println!("v11 {:?} query state audit: X unchanged, durable X unchanged, h delta {}, replay errors {ew}/{ep}",dev,dh);
            Ok(())
        })
    }

    #[test]
    fn v11_actual_gpu_shared_objective_from_217()->R<()>{
        prepare_test_backend()?;tch::set_num_threads(1);let dev=if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){Device::Cuda(0)}else{Device::Cpu};
        let path=PathBuf::from("private/native30_course_09i");let old=std::fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?;
        let mut cp=load_checkpoint(&path,dev).map_err(|e|e.to_string())?;crate::migrate_query_history(&mut cp)?;
        let q=cp.runtime.as_ref().ok_or("missing actual frozen runtime")?;let h=snapshot(&q.working);let p=snapshot(&q.persistent);let start=cp.optimizer.steps;
        let a=Session::new(Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,11)?,snapshot(&h),Some(snapshot(&p)))?;
        let b=Session::new(Model::new_at(a.model.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),a.model.residual_strength,11)?,snapshot(&h),Some(snapshot(&p)))?;
        let mut rows=vec![a,b];let hh=Tensor::cat(&[&h,&h],0).detach().set_requires_grad(true);let result=rows[0].model.think_batch(&hh,&[0.2,0.4])?;assert!(result.narrow(1,0,480).equal(&hh.narrow(1,0,480)));let grad=Tensor::run_backward(&[result.narrow(0,0,1).narrow(1,480,6).square().sum(hh.kind())],&[&hh],false,false).remove(0);assert_eq!(grad.narrow(0,1,1).abs().max().double_value(&[]),0.);
        for i in 0..2{let row=&mut rows[i];let id=row.publish_available(&RawSource::text(if i==0{"new physical calibration a"}else{"independent physical calibration b"}),0.,None)?;let n=row.available()[0].pairs;let mut c=row.model.observation_control(row.working(),n,0.,0.,false)?;c.mode=0;c.center=2;c.radius=i;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(row.working());let l=row.start_observation(id,c,0.,false)?;row.complete_observation(l,0.03,false)?;}
        let fields=rows.iter().map(|r|snapshot(r.working())).collect::<Vec<_>>();let report=Session::learn_contexts(&mut rows,&mut cp.optimizer,&[vec![],vec![]])?;
        println!("1336 actual shared {dev:?} equal independent query no cross-row gradient; actual measurement pairs 1+3, candidate accepted {}, steps {}→{}, update norm {}, groups {:?}, slopes {:?}",report.accepted,start,cp.optimizer.steps,report.accepted_update_norm,report.objective_names,report.slopes);
        assert!(report.gradient_norms.iter().all(|x|x.is_finite()&&*x>0.));for (r,h) in rows.iter().zip(fields){assert!(r.working().equal(&h));}assert_eq!(std::fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?,old);Ok(())
    }
    #[test]
    #[ignore = "actual migrated frozen parent; independent information fixture, no training"]
    fn independent_later_pair_information_credit_actual()->R<()>{
        prepare_test_backend()?;tch::set_num_threads(1);tch::manual_seed(33121);
        let dev=if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){tch::Cuda::manual_seed(33121);Device::Cuda(0)}else{Device::Cpu};
        let path=PathBuf::from("private/native33_v11_09l");
        let mut cp=load_checkpoint(&path,dev).map_err(|e|e.to_string())?;
        crate::learn::migrate_native_v12(&mut cp.parameters,&mut cp.optimizer)?;
        if cp.optimizer.native_geometry_version<12{return Err("independent-information test requires actual geometry12+".into());}
        let q=cp.runtime.take().ok_or("missing actual frozen runtime")?;
        let mut s=Session::restore(Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,cp.optimizer.native_geometry_version)?,q)?;
        let t=s.clocks.external;let mut when=t;
        let source=s.publish_available(&RawSource::text("real independent physical evidence ".repeat(24).as_str()),t,None)?;
        let n=s.available().iter().find(|x|x.id==source).unwrap().pairs;
        let mut first=None;
        for _ in 0..32 {
            s.choose_observation(when,true)?;
            if let Some(id)=s.look_pending(){when=s.look_ready_at().unwrap();s.complete_observation(id,when,true)?;first=Some(id);break;}
            when+=0.001;
        }
        let first=first.ok_or("actual sampled eye did not acquire in finite fixture")?;
        let m=s.measurements().iter().find(|m|m.decision==first).ok_or("missing actual first evidence")?;
        let base=s.sources[&source].pair_offset;
        let target=(0..n).find(|&j|!m.info_seen.contains(&(base+j as u64))).ok_or("actual first sampled acquisition covered entire fixture; no independent target")?;
        assert!(!s.actual_objectives(&[])?.iter().any(|g|g.name=="actual_information_credit"));
        let first_rate=s.available().iter().find(|a|a.id==source).unwrap().information_rate;
        assert!(first_rate.is_finite()&&(0. ..=1.).contains(&first_rate));
        let actual_acq=s.measurements().iter().find(|m|m.decision==first).unwrap().acquisition_coefficient;
        if let Some(coefficient)=actual_acq{
            assert!(coefficient>=0.&&coefficient<=2.+1e-6,"first real sampled acquisition has no prior baseline");
            let plan=ReplayPlan::from_actual(&s,&[],None)?;
            let scalar=replay_history_planned(&s.model,&s.replay_initial_working,&s.replay_initial_persistent,&s.replay_ops,true,Some(&plan))?;
            let batched=replay_batch_planned(&s.model,&[&s],true,Some(std::slice::from_ref(&plan)))?.0.remove(0);
            if coefficient!=0.{let a=scalar.geometry_credits.get(&first).ok_or("missing actual conditional geometry scalar")?;let b=batched.geometry_credits.get(&first).ok_or("missing actual conditional geometry batch")?;assert!((a-b).abs().double_value(&[])<1e-4);}
            assert!(s.actual_objectives(&[])?.iter().any(|g|g.name=="actual_observation_acquisition_credit"));
        }

        // A controlled external measurement fixture of a genuinely new
        // coordinate. The credited earlier control was ACTUALLY sampled.
        // This selected later reading is not an oracle/hidden label.
        for repeat in 0..2{
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
            c.mode=0;c.center=target;c.radius=0;c.duration=0.02;c.precision=0.;c.phase=Tensor::zeros_like(&c.phase);c.latent=None;c.logp=zero_lp(s.working());
            let l=s.start_observation(source,c,when,false)?;when+=0.03;s.complete_observation(l,when,false)?;
            let old=s.measurements().iter().find(|m|m.decision==first).unwrap();
            assert_eq!(old.info_count,1,"repeated physical pair must not duplicate information credit");
            let rate=s.available().iter().find(|a|a.id==source).unwrap().information_rate;assert!(rate+1e-12>=first_rate);
            if repeat==0{let count=s.events().iter().filter(|e|matches!(e.kind,EventKind::IndependentInformationCredit{prior_decision,..} if prior_decision==first)).count();assert_eq!(count,1);}
        }
        let groups=s.actual_objectives(&[])?;
        let group=groups.iter().find(|g|g.name=="actual_information_credit").ok_or("missing actual sampled earlier decision information objective")?;
        let old=s.measurements().iter().find(|m|m.decision==first).unwrap();
        let value=group.loss.double_value(&[]);assert!(value.is_finite());
        let gradients=Tensor::f_run_backward(&[&group.loss],&[&s.model.parameters["observation_action.weight"]],false,false).map_err(|e|e.to_string())?;let gnorm=gradients[0].norm().double_value(&[]);assert!(gnorm.is_finite()&&gnorm>0.);
        let replay=s.fixed_replay()?;let max=(&replay.working-s.working()).abs().max().double_value(&[]);assert!(max<1e-4);
        println!("actual {:?} independent later pair information credit: earlier sampled {first}, novel count {}, detached gain {}, objective {}, actual observation parameter gradient norm {gnorm}, exact field replay error {max}",dev,old.info_count,old.info_gain_sum,value);
        Ok(())
    }

    #[test]
    #[ignore = "actual CUDA shared replay comparison; no training"]
    fn actual_replay_frontier_cuda_equivalence()->R<()>{
        prepare_test_backend()?;
        if !crate::device::cuda_available()?{return Err("explicit actual CUDA backend required".into());}
        tch::set_num_threads(1);
        let mut cp=load_checkpoint(&PathBuf::from("private/native33_v11_09l"),Device::Cuda(0)).map_err(|e|e.to_string())?;
        crate::learn::migrate_native_v12(&mut cp.parameters,&mut cp.optimizer)?;
        let model=Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,12)?;
        let q=cp.runtime.take().ok_or("missing actual frozen state")?;
        let mut rows=Vec::new();
        for i in 0..8{
            let m=Model::new_at(model.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),model.residual_strength,12)?;
            let mut row=Session::new(m,snapshot(&q.working),Some(snapshot(&q.persistent)))?;
            let src=row.publish_available(&RawSource::text(&format!("independent real physical source {i}: observation test")),0.,None)?;
            let n=row.available()[0].pairs;let mut t=0.;
            for j in 0..2{
                let mut c=row.model.observation_control(row.working(),n,0.,0.,false)?;c.mode=0;c.center=i+j*4;c.radius=i%3;c.duration=0.02;c.precision=0.01;c.latent=None;c.logp=zero_lp(row.working());
                let l=row.start_observation(src,c,t,false)?;t+=0.03;row.complete_observation(l,t,false)?;
                row.think_chosen(0.01+(i+j) as f64*0.001,zero_lp(row.working()),t,false)?;
                t+=0.01;
            }
            let _=stage_fixture(&mut row,RawSource::text("A"),true,t)?;
            row.commit_next(t)?;let out=row.poll_output(24,t)?.unwrap();t+=0.02;row.ack_output(out.ticket,out.carrier.size()[0] as usize,t,false)?;
            rows.push(row);
        }
        let refs=rows.iter().collect::<Vec<_>>();
        let serial=||->R<Vec<FixedReplay>>{rows.iter().map(|r|replay_history(&model,&r.replay_initial_working,&r.replay_initial_persistent,&r.replay_ops,true)).collect()};
        let (single,s_time,batch,b_time,widths)=no_grad(||->R<_>{
            let _=serial()?;let _=replay_batch(&model,&refs,true)?;tch::Cuda::synchronize(0);
            let t=std::time::Instant::now();let single=serial()?;tch::Cuda::synchronize(0);let st=t.elapsed().as_secs_f64();
            let t=std::time::Instant::now();let (batch,w)=replay_batch(&model,&refs,true)?;tch::Cuda::synchronize(0);let bt=t.elapsed().as_secs_f64();
            Ok((single,st,batch,bt,w))
        })?;
        let mut max=0f64;let mut objerr=0f64;
        for (i,(a,b)) in single.iter().zip(&batch).enumerate(){
            max=max.max((&a.working-&b.working).abs().max().double_value(&[])).max((&a.persistent-&b.persistent).abs().max().double_value(&[]));
            let r=&rows[i];let ga=loss_groups(a,&[],&r.credits,&r.measurements,r.epoch)?;let gb=loss_groups(b,&[],&r.credits,&r.measurements,r.epoch)?;
            for (x,y) in ga.iter().zip(gb){assert_eq!(x.name,y.name);objerr=objerr.max((x.loss.double_value(&[])-y.loss.double_value(&[])).abs());}
        }
        assert!(max<1e-4&&objerr<1e-4,"actual independent replay mismatch {max}/{objerr}");
        assert_eq!(widths,[8,8,8,8]);
        let gradient=|replays:Vec<FixedReplay>|->R<Tensor>{
            let mut pooled=Vec::new();for (r,replay) in rows.iter().zip(replays){pooled.push(loss_groups_pooled(&replay,&[],&r.credits,&r.measurements,r.epoch)?);}
            let groups=pool_loss_groups(&pooled)?;let loss=groups.iter().find(|g|g.name=="actual_prior_measurement").ok_or("missing actual predictive gradient objective")?;
            let g=Tensor::f_run_backward(&[&loss.loss],&[&model.parameters["future_readout.weight"]],false,false).map_err(|e|e.to_string())?;
            Ok(g[0].detach())
        };
        let gs=gradient(serial()?)?;let gb=gradient(replay_batch(&model,&refs,true)?.0)?;
        let graderr=(&gs-&gb).abs().max().double_value(&[]);
        assert!(gs.norm().double_value(&[])>0.&&graderr<1e-4,"actual pooled gradient mismatch {graderr}");
        println!("actual pooled predictive gradient max error {graderr}");
        println!("actual CUDA replay 8 independent trajectories: widths {widths:?}, state max error {max}, objective max error {objerr}, serial {s_time:.6}s, frontier {b_time:.6}s, ratio {:.3}",s_time/b_time);
        Ok(())
    }

    #[test]
    #[ignore = "actual frozen mechanism; delayed external teacher, no training"]
    fn acquired_teacher_only_after_original_observation()->R<()>{
        prepare_test_backend()?;
        let device=if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){Device::Cuda(0)}else{return Err("requires actual CUDA for this frozen geometry13 fixture".into());};
        let mut ck=load_checkpoint(&PathBuf::from("private/native35_local_5m_09m"),device).map_err(|e|e.to_string())?;
        let old=ck.runtime.take().ok_or("missing actual frozen geometry13 runtime")?;
        let mut s=Session::new(Model::new_at(ck.parameters,ck.manifest.legacy_geometry.residual_transport_strength,13)?,snapshot(&old.working),Some(snapshot(&old.persistent)))?;
        let src=s.publish_available(&RawSource::text("real task presentation"),0.,None)?;
        let action=stage_fixture(&mut s,RawSource::text("A"),true,0.01)?;
        s.commit_next(0.01)?;let out=s.poll_output(24,0.02)?.unwrap();
        s.ack_output(out.ticket,out.carrier.size()[0] as usize,0.03,false)?;
        let receipt=s.record_outcome(action,1.,0.04)?;
        let demo=s.publish_demonstration(action,src,&RawSource::text("ABCD"),0.05)?;
        // Same actual two physical source conditions, before any new read.
        // Compare the optimized batched public score to the old full-control
        // deterministic score, without sampling/altering either source.
        let avail=s.available();assert!(avail.len()>=2);
        let metadata=avail.iter().filter(|a|a.pairs>0).map(|a|(a.pairs,a.information_rate,a.cost,a.age,a.relation,a.evidence.as_ref())).collect::<Vec<_>>();
        let optimized=s.model.observation_source_scores(s.working(),&metadata)?;
        let old=metadata.iter().map(|&(n,covered,cost,age,relation,evidence)|{
            let c=s.model.observation_control_with_evidence(s.working(),n,covered,cost,age,relation,evidence,false)?;
            Ok(c.mode_logits.flatten(0,-1).get(0)-c.mode_logits.flatten(0,-1).get(2))
        }).collect::<R<Vec<_>>>()?;
        let score_error=(&optimized-Tensor::stack(&old,0)).abs().max().double_value(&[]);
        assert!(score_error<1e-4,"actual source score mismatch {score_error}");
        let baseline=leave_context_baselines(&[Some(1.),Some(1.),Some(1.)]);
        assert!(baseline.iter().all(|v|v.is_some_and(|(b,n)|1.-b==0.&&n==2)));
        println!("actual source batch score maximum error {score_error}; independent all-1 fallback advantage exactly zero");

        let read=|s:&mut Session,source:Id,pair:usize,time:f64|->R<()>{
            let n=s.available().iter().find(|x|x.id==source).ok_or("missing actual source")?.pairs;
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;c.mode=0;c.center=pair;c.radius=0;c.duration=0.01;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
            let l=s.start_observation(source,c,time,false)?;s.complete_observation(l,time+0.02,false)?;Ok(())
        };
        read(&mut s,demo,0,0.06)?;
        assert!(!s.actual_objectives(&[receipt])?.iter().any(|g|g.name.starts_with("actual_acquired_teacher")));
        read(&mut s,src,0,0.09)?;
        let n=s.available().iter().find(|x|x.id==demo).unwrap().pairs;
        read(&mut s,demo,n-1,0.12)?;
        let groups=s.actual_objectives(&[receipt])?;
        assert!(groups.iter().any(|g|g.name=="actual_acquired_teacher_physical_drive"));
        assert!(groups.iter().any(|g|g.name=="actual_acquired_teacher_boundary"));
        assert!(!groups.iter().any(|g|g.name=="actual_demonstrated_physical_drive"));
        assert!(s.events().iter().any(|e|matches!(e.kind,EventKind::AcquiredTeacherMeasured{source,novel_pairs:1,..} if source==demo)));
        Ok(())
    }

    #[test]
    #[ignore = "frozen actual geometry13 CUDA causal transaction fixture, no learning update"]
    fn cuda_actual_229_task_evidence_and_complete_outcome_alignment()->R<()>{
        prepare_test_backend()?;if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()!=Some("1"){return Err("actual CUDA required".into());}
        let path=PathBuf::from("private/native37_fast_09o_remaining");let mut ck=load_checkpoint(&path,Device::Cuda(0)).map_err(|e|e.to_string())?;assert_eq!(ck.optimizer.steps,229);
        let old=ck.runtime.take().ok_or("missing actual native runtime")?;
        let mut s=Session::new(Model::new_at(ck.parameters,ck.manifest.legacy_geometry.residual_transport_strength,13)?,snapshot(&old.working),Some(snapshot(&old.persistent)))?;
        s.begin_task(0.)?;let src=s.publish_task_input(&RawSource::text("actual fresh causal task presentation"),0.)?;
        let n=s.available()[0].pairs;let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;c.mode=0;c.center=n/2;c.radius=0;c.duration=0.2;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
        let look=s.start_observation(src,c,0.,false)?;
        let prior=s.actual_action_ids();let _=s.stage_expression(0.05,2,0.1,true)?;
        assert_eq!(s.actual_action_ids(),prior);assert!(s.pending_action().is_none());assert!(s.terminal_action().is_none());
        assert!(s.events().iter().any(|e|matches!(e.kind,EventKind::InternalProposal{pending_source,dependency_decision,..} if pending_source==src&&dependency_decision==look)));
        s.complete_observation(look,0.2,false)?;assert!(s.task_input_received);assert_eq!(s.available()[0].covered,1);assert!(s.pending_initial_task_evidence().is_none());
        let before=s.working().shallow_clone();let intent=s.model.intent_at(&before,0.05)?;let drive=s.model.drive(&intent.state,2,0,true)?;let f=s.model.forecast_action(&before,&intent,&drive,0.1)?;
        let diff=scalar(&(&f.natural_risk_logit-&f.action_risk_logit).reshape([]))?;let score=scalar(&s.model.intervention_logit(&intent,&f).reshape([]))?;
        assert!((diff==0.&&score==0.)||(score.signum()==diff.signum()&&(score/diff)>=1.&&(score/diff)<=2.000001));
        // Controlled physical port fixture checks actual exact complete action
        // association, not autonomous production of this known text.
        let action=stage_fixture(&mut s,RawSource::text("A"),true,0.21)?;s.commit_next(0.21)?;let packet=s.poll_output(24,0.22)?.unwrap();s.ack_output(packet.ticket,packet.carrier.size()[0] as usize,0.23,false)?;
        let index=s.record_task_outcome(action,1.,0.24)?;let o=&s.outcomes()[index];assert!(o.matched_complete_prediction);assert_eq!(o.prediction_receipt.decision_id,action);
        assert!(s.events().iter().any(|e|matches!(e.kind,EventKind::TaskPredictionAligned{predicted_action,natural:false,..} if predicted_action==action)));
        let groups=s.actual_objectives(&[index])?;let risk=groups.iter().find(|g|g.name=="actual_action_risk").ok_or("actual aligned risk objective absent")?;
        let grad=Tensor::f_run_backward(&[&risk.loss],&[s.model.parameters.get("brain_risk_bias").unwrap()],false,false).map_err(|e|e.to_string())?;let calibration_gradient=scalar(&grad[0].abs())?;assert!(calibration_gradient>0.);
        let ids=s.actual_action_ids();s.finish_task(index,&ids,0.24)?;s.arrive_feedback(action,&RawSource::text("actual observed completion was incorrect"),0.24)?;
        let prior=s.actual_action_ids();s.tick(0.24,5.,0,0.1,true)?;let due=s.look_ready_at().unwrap_or(0.29);s.tick(due,5.,0,0.1,true)?;assert_eq!(s.actual_action_ids(),prior);
        println!("frozen 229 CUDA: first actual pair precedes external proposal, coverage=1/{n}; net-risk logit diff {diff} decision {score}; exact actual risk objective gradient {calibration_gradient}; feedback-only dispatch retained external action count and independent clocks");Ok(())
    }
    #[test]
    #[ignore = "frozen 237 actual CUDA physical echo error mechanism, no optimization update"]
    fn cuda_actual_237_signed_wire_teacher_dense_gradient()->R<()>{
        prepare_test_backend()?;if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()!=Some("1"){return Err("actual CUDA required".into());}
        let mut ck=load_checkpoint(&PathBuf::from("private/native39_echo_09q"),Device::Cuda(0)).map_err(|e|e.to_string())?;assert_eq!(ck.optimizer.steps,237);
        let old=ck.runtime.take().ok_or("missing actual 237 runtime")?;let mut s=Session::new(Model::new_at(ck.parameters,ck.manifest.legacy_geometry.residual_transport_strength,13)?,snapshot(&old.working),Some(snapshot(&old.persistent)))?;
        tch::manual_seed(20261231);tch::Cuda::manual_seed(20261231);
        s.begin_task(0.)?;let src=s.publish_task_input(&RawSource::text("ABCDE"),0.)?;
        let n=s.available()[0].pairs;let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;c.mode=0;c.center=0;c.radius=n;c.duration=0.01;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());let id=s.start_observation(src,c,0.,false)?;s.complete_observation(id,0.02,false)?;
        let mut t=0.03;let mut action=None;for _ in 0..16{if let Some(a)=s.stage_expression(t,2,0.1,true)?{action=Some(a);break;}t+=0.01;}
        let action=action.ok_or("actual sampled physical expression unavailable in fixture")?;
        let p=&s.predictions[&action];let drive=&s.origins[&action].drive;
        let fixed=s.model.fixed_noise_drive(&p.motor_intent,drive)?.ok_or("real sampled latent missing")?;
        let reconstruction=(&fixed.reshape([-1])-&drive.wave.reshape([-1])).abs().max().double_value(&[]);assert!(reconstruction<1e-5);
        s.commit_next(t)?;let mut text=String::new();let mut valid=true;
        while let Some(packet)=s.poll_output(24,t)?{let k=packet.carrier.size()[0] as usize;t+=k as f64/24.;let ack=s.ack_output(packet.ticket,k,t,false)?;text.push_str(&ack.text);if ack.valid==Some(false){valid=false}if ack.complete{break;}}
        let loss=if valid&&text=="ABCDE"{0.}else{1.};let receipt=s.record_outcome(action,loss,t+0.01)?;
        let teacher=s.publish_demonstration(action,src,&RawSource::text("ABCDE"),t+0.02)?;
        let size=s.available().iter().find(|x|x.id==teacher).unwrap().pairs;let codec=s.model.codec()?;let one=(8+2*codec.m-1)/(2*codec.m);assert!(size>2*one);
        let mut c=s.model.observation_control(s.working(),size,0.,0.,false)?;c.mode=0;c.center=one;c.radius=one;c.duration=0.01;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());let id=s.start_observation(teacher,c,t+0.03,false)?;let measurement=s.complete_observation(id,t+0.05,false)?;
        assert!(measurement.terminal_boundary.is_none());let slots=acquired_slots(1,&measurement,s.sources[&teacher].pair_offset).unwrap();let bounds=visible_boundaries(&s.model,&measurement,s.sources[&teacher].pair_offset,slots)?;assert!(bounds.contains(&(1,true)));assert!(!bounds.iter().any(|(_,go)|!*go));
        let signed=s.events().iter().find_map(|e|match &e.kind{EventKind::ActualWireDifference{source,action:a,signed_residual,trainable:true,..} if *source==teacher&&*a==action=>Some(signed_residual.clone()),_=>None}).ok_or("missing actual signed error")?;
        let replay=s.fixed_replay()?;let m=replay.measurements.iter().find(|m|m.decision==id).ok_or("missing actual acquired demonstration")?;
        let (wire,count)=m.wire_correction.as_ref().ok_or("missing actual sampled motor correction")?;let factual=signed.iter().map(|x|x*x).sum::<f64>();assert!((wire.double_value(&[])-factual).abs()<1e-4*(1.+factual));
        let grads=Tensor::f_run_backward(&[wire],&[s.model.parameters.get("brain_motor").unwrap(),s.model.parameters.get("motor_logscale").unwrap(),s.model.parameters.get("query_A").unwrap()],true,false).map_err(|e|e.to_string())?;
        let norms=grads.iter().map(|g|g.norm().double_value(&[])).collect::<Vec<_>>();assert!(norms.iter().all(|n|n.is_finite()&&*n>0.));
        let groups=s.actual_objectives(&[receipt])?;assert!(groups.iter().any(|g|g.name=="actual_acquired_teacher_physical_drive"));assert!(groups.iter().any(|g|g.name=="actual_demonstrated_boundary"));assert!(groups.iter().any(|g|g.name=="actual_signed_wire_correction"));
        println!("frozen 237 CUDA actual sampled output {:?}, transport {}, actual loss {}; original sampled noise reconstruction error {}; observed signed squared discrepancy {}, {} acquired matching scalar coordinates; brain_motor/scale/query_A actual gradients {:?}; real early continuation facts {:?}, no terminal fabricated",text,valid,loss,reconstruction,factual,count,norms,bounds);
        Ok(())
    }
    #[test]
    #[ignore = "frozen 245 CUDA already acquired echo supervision and cache equivalence; no update"]
    fn cuda_actual_245_acquired_echo_rebase_and_zero_action_rehearsal()->R<()>{
        prepare_test_backend()?;if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()!=Some("1"){return Err("actual CUDA required".into());}
        let mut ck=load_checkpoint(&PathBuf::from("private/native41_echo_practice_09s"),Device::Cuda(0)).map_err(|e|e.to_string())?;assert_eq!(ck.optimizer.steps,245);
        let old=ck.runtime.take().ok_or("missing actual 245 runtime")?;let base=snapshot(&old.working);let persist=snapshot(&old.persistent);
        let shared=||Model::new_at(ck.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),ck.manifest.legacy_geometry.residual_transport_strength,13);
        tch::manual_seed(20261231);tch::Cuda::manual_seed(20261231);
        let mut s=Session::new(shared()?,snapshot(&base),Some(snapshot(&persist)))?;
        s.publish_available(&RawSource::text("physical offset fixture only"),0.,None)?;
        s.begin_task(0.)?;let src=s.publish_task_input(&RawSource::text("ABCDE"),0.)?;
        let n=s.available().iter().find(|a|a.id==src).unwrap().pairs;let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;c.mode=0;c.center=0;c.radius=1;c.duration=0.01;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());let id=s.start_observation(src,c,0.,false)?;let measurement=s.complete_observation(id,0.02,false)?;
        let mut t=0.03;let mut action=None;for _ in 0..24{if let Some(a)=s.stage_expression(t,2,0.1,true)?{action=Some(a);break;}t+=0.01;}
        let action=action.ok_or("actual sampled physical expression unavailable in fixture")?;s.commit_next(t)?;let mut text=String::new();let mut valid=true;
        while let Some(packet)=s.poll_output(24,t)?{let k=packet.carrier.size()[0] as usize;t+=k as f64/24.;let a=s.ack_output(packet.ticket,k,t,false)?;text.push_str(&a.text);if a.valid==Some(false){valid=false}if a.complete{break;}}
        if s.wire_open(){s.interrupt_stream(t,"actual fixture scoring boundary")?;}let score=if valid&&text=="ABCDE"{0.}else{1.};let receipt=s.record_task_outcome(action,score,t+0.01)?;let ids=s.actual_action_ids();s.finish_task(receipt,&ids,t+0.01)?;
        let actual_count=s.events().iter().filter(|v|matches!(v.kind,EventKind::Measured{source,..} if source==src)).count();assert_eq!(actual_count,1);
        assert!(s.bind_acquired_echo_teacher(src,Some(action),0,t+0.02)?);let e=s.sources[&src].echo_teacher.as_ref().unwrap();assert_ne!(e.input_offset,e.output_offset);
        let codec=s.model.codec()?;let output=codec.encode(&RawSource::text("ABCDE"),e.output_offset)?;let ix=Tensor::from_slice(&measurement.pairs.local_pairs.iter().map(|x|*x as i64).collect::<Vec<_>>()).to_device(base.device());let rows=(0..measurement.region.len() as i64).collect::<Vec<_>>();let rebased=echo_projection(&output.carrier.index_select(0,&ix),e,&measurement,&rows);let error=(&rebased-&measurement.pairs.values).abs().max().double_value(&[]);assert!(error<1e-5);
        let replay=s.fixed_replay()?;let m=replay.measurements.iter().find(|m|m.decision==id).unwrap();assert!(m.teacher_rehearsal.is_some()&&m.wire_correction.is_some());
        let (loss,count)=m.wire_correction.as_ref().unwrap();let grad=Tensor::f_run_backward(&[loss],&[s.model.parameters.get("brain_motor").unwrap(),s.model.parameters.get("motor_logscale").unwrap()],false,false).map_err(|e|e.to_string())?;assert!(grad.iter().all(|g|g.norm().double_value(&[])>0.));
        let g=s.actual_objectives(&[receipt])?;let ng=tch::no_grad(||s.actual_objectives(&[receipt]))?;let baseline_error=g.iter().zip(&ng).map(|(a,b)|{assert_eq!(a.name,b.name);(a.loss.double_value(&[])-b.loss.double_value(&[])).abs()}).fold(0.,f64::max);assert!(baseline_error<1e-7);
        // A second real independent context receives an actual stimulus and
        // chooses no actual wire action. Its post-read training target still
        // exists, with no counterfeit wire correction.
        let mut z=Session::new(shared()?,snapshot(&base),Some(snapshot(&persist)))?;z.begin_task(0.)?;let zs=z.publish_task_input(&RawSource::text("a"),0.)?;
        let len=z.available()[0].pairs;let mut c=z.model.observation_control(z.working(),len,0.,0.,false)?;c.mode=0;c.center=0;c.radius=len;c.duration=0.01;c.precision=0.;c.latent=None;c.logp=zero_lp(z.working());let zid=z.start_observation(zs,c,0.,false)?;z.complete_observation(zid,0.02,false)?;
        let mut now=0.03;let mut silence=None;for _ in 0..24{if z.stage_expression(now,2,0.1,true)?.is_none(){silence=z.actual_action_ids().last().copied();break;}if z.pending_action().is_some(){z.discard_proposal(now)?;}now+=0.01;}
        let silence=silence.ok_or("actual sampled no-act unavailable")?;let sr=z.record_outcome(silence,1.,now+0.01)?;let ids=z.actual_action_ids();z.finish_task(sr,&ids,now+0.01)?;assert!(z.bind_acquired_echo_teacher(zs,Some(silence),0,now+0.02)?);
        let r=z.fixed_replay()?;let m=r.measurements.iter().find(|m|m.decision==zid).unwrap();assert!(m.teacher_rehearsal.is_some()&&m.wire_correction.is_none());assert_eq!(z.clocks.output_pairs,0);
        // Exact same-candidate causal prefix reuse only from endpoints <= request.
        let tape=Arc::new(PrefixTape{initial:snapshot(&base),persistent:snapshot(&persist),ops:vec![Some(PrefixOp::Think{duration:0.01,write:false}),Some(PrefixOp::Think{duration:0.02,write:false})]});let mut cache=RepresentationCache::new();let _=cache.prefix(&tape,&z.model,1)?;let h=cache.prefix(&tape,&z.model,2)?;let full=tape.replay_span(&z.model,0,2,snapshot(&base),snapshot(&persist))?.0;let cache_error=(&h-&full).abs().max().double_value(&[]);assert!(cache_error<1e-7);
        println!("245 CUDA echo exact phase rebase error {error}, actual selected {} pairs, actual matched scalar count {count}, sampled physical risk gradients {:?}, graph/no-grad baseline difference {baseline_error}, same-candidate cached prefix error {cache_error}; silent actual output zero, post-acquisition target present",measurement.samples,grad.iter().map(|x|x.norm().double_value(&[])).collect::<Vec<_>>());Ok(())
    }
    #[test]
    #[ignore = "actual CUDA dependency closure equivalence; no parameter update"]
    fn cuda_actual_echo_replay_dependency_pruning_equivalence()->R<()>{
        prepare_test_backend()?;if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()!=Some("1"){return Err("actual CUDA required".into());}
        let path=std::env::var_os("UNDEFINED_PRUNE_PARENT").map(PathBuf::from).unwrap_or_else(||PathBuf::from("private/native41_echo_practice_09s"));
        let mut ck=load_checkpoint(&path,Device::Cuda(0)).map_err(|e|e.to_string())?;let steps=ck.optimizer.steps;
        let old=ck.runtime.take().ok_or("missing actual parent runtime")?;let mut s=Session::new(Model::new_at(ck.parameters,ck.manifest.legacy_geometry.residual_transport_strength,13)?,snapshot(&old.working),Some(snapshot(&old.persistent)))?;
        tch::manual_seed(53123);tch::Cuda::manual_seed(53123);s.begin_task(0.)?;let src=s.publish_task_input(&RawSource::text("真实"),0.)?;let n=s.available()[0].pairs;
        let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;c.mode=0;c.center=0;c.radius=n;c.duration=0.01;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());let l=s.start_observation(src,c,0.,false)?;s.complete_observation(l,0.02,false)?;
        let mut t=0.03;for _ in 0..4{let _=s.stage_expression(t,2,0.1,true)?;if s.pending_action().is_some(){s.discard_proposal(t)?;}t+=0.01;}
        let mut action=None;for _ in 0..24{if let Some(a)=s.stage_expression(t,2,0.1,true)?{action=Some(a);break}t+=0.01;}
        let action=action.ok_or("actual sampled output unavailable")?;s.commit_next(t)?;let mut text=String::new();let mut valid=true;
        while let Some(pkt)=s.poll_output(24,t)?{let n=pkt.carrier.size()[0] as usize;t+=n as f64/24.;let ack=s.ack_output(pkt.ticket,n,t,false)?;text.push_str(&ack.text);if ack.valid==Some(false){valid=false}if ack.complete{break;}}
        if s.wire_open(){s.interrupt_stream(t,"actual external scoring fixture boundary")?;}
        let outcome=if valid&&text=="真实"{0.}else{1.};let receipt=s.record_task_outcome(action,outcome,t+0.01)?;let ids=s.actual_action_ids();s.finish_task(receipt,&ids,t+0.01)?;assert!(s.bind_acquired_echo_teacher(src,Some(action),0,t+0.02)?);
        // Earlier independent real dictionary tasks provided failure loss 1;
        // this controlled actual output also failed. Compare exact zero credit.
        let independent_reference=1.;assert_eq!(outcome,independent_reference,"fixture actual output must independently fail for the zero-advantage comparison");let plan=ReplayPlan::from_actual(&s,&[receipt],Some(independent_reference))?;let pruned=s.replay_ops.iter().filter(|op|matches!(op,ReplayOp::Proposal{action,sampled,..} if !plan.need_prediction(*action)&&!plan.need_port_motor(*action)&&!(*sampled&&plan.need_credit(*action)))).count();assert!(pruned>=4);
        let full_replay=||replay_history(&s.model,&s.replay_initial_working,&s.replay_initial_persistent,&s.replay_ops,true);
        let planned_replay=||replay_history_planned(&s.model,&s.replay_initial_working,&s.replay_initial_persistent,&s.replay_ops,true,Some(&plan));
        let groups=|r:&FixedReplay|pool_loss_groups(&[loss_groups_pooled_with_baseline(r,&[&s.outcomes[receipt]],&s.credits,&s.measurements,s.epoch,Some(independent_reference))?]);
        let f=full_replay()?;let p=planned_replay()?;let state_error=(&f.working-&p.working).abs().max().double_value(&[]);assert!(state_error==0.);
        let fg=groups(&f)?;let pg=groups(&p)?;assert_eq!(fg.len(),pg.len());let mut value_error: f64=0.;let mut gradient_error: f64=0.;
        let params=[s.model.parameters.get("brain_motor").unwrap(),s.model.parameters.get("query_A").unwrap(),s.model.parameters.get("motor_logscale").unwrap(),s.model.parameters.get("brain_risk_bias").unwrap()];
        let gradient=|loss:&Tensor|->R<Vec<Tensor>>{if !loss.requires_grad(){return Ok(params.iter().map(|p|Tensor::zeros_like(p)).collect())}let gs=Tensor::f_run_backward(&[loss],&params,true,false).map_err(|e|e.to_string())?;Ok(gs.into_iter().zip(params.iter()).map(|(g,p)|if g.defined(){g}else{Tensor::zeros_like(p)}).collect())};
        for(a,b)in fg.iter().zip(&pg){assert_eq!(a.name,b.name);value_error=value_error.max((a.loss.double_value(&[])-b.loss.double_value(&[])).abs());let ga=gradient(&a.loss)?;let gb=gradient(&b.loss)?;for(x,y)in ga.iter().zip(gb){gradient_error=gradient_error.max((x-y).abs().max().double_value(&[])/(1.+x.abs().max().double_value(&[])));}}
        assert!(value_error<1e-6&&gradient_error<1e-6,"actual objective mismatch {value_error} {gradient_error}");
        // Actual planned replay now batches the echo rehearsal at its real
        // sensor frontier. Its learned duration remains differentiable.
        let batch=replay_batch_planned(&s.model,&[&s],true,Some(std::slice::from_ref(&plan)))?.0.remove(0);let bg=groups(&batch)?;
        let mut bv:f64=0.;let mut bd:f64=0.;for(a,b)in pg.iter().zip(&bg){assert_eq!(a.name,b.name);bv=bv.max((a.loss.double_value(&[])-b.loss.double_value(&[])).abs());let ga=gradient(&a.loss)?;let gb=gradient(&b.loss)?;for(x,y)in ga.iter().zip(gb){bd=bd.max((x-y).abs().max().double_value(&[])/(1.+x.abs().max().double_value(&[])));}}
        assert!(bv<1e-5&&bd<1e-5,"actual batched repertoire mismatch {bv} {bd}");
        let states=Tensor::cat(&[s.replay_initial_working.shallow_clone(),s.working().shallow_clone()],0);
        let intents=s.model.rehearsal_intent_batch(&states)?;
        let i0=s.model.intent(&states.narrow(0,0,1))?.state;let i1=s.model.intent(&states.narrow(0,1,1))?.state;
        let a=s.model.motor_signal_at_pairs_batch(&intents,2,&[0,73])?;let b=Tensor::cat(&[s.model.motor_signal_at_pair(&i0,2,0)?,s.model.motor_signal_at_pair(&i1,2,73)?],0);
        let motor_error=(&a-&b).abs().max().double_value(&[]);assert!(motor_error<1e-5,"independent motor contraction mismatch {motor_error}");
        let weight=Tensor::arange(a.numel() as i64,(a.kind(),a.device())).reshape(a.size())/a.numel() as f64;
        let params2=[s.model.parameters.get("brain_duration.weight").unwrap(),s.model.parameters.get("brain_motor").unwrap()];
        let ga=Tensor::f_run_backward(&[(&a*&weight).sum(a.kind())],&params2,false,false).map_err(|e|e.to_string())?;
        let gb=Tensor::f_run_backward(&[(&b*&weight).sum(b.kind())],&params2,false,false).map_err(|e|e.to_string())?;
        let ta=if ga[0].defined(){ga[0].shallow_clone()}else{Tensor::zeros_like(params2[0])};let tb=if gb[0].defined(){gb[0].shallow_clone()}else{Tensor::zeros_like(params2[0])};let duration_error=(&ta-&tb).abs().max().double_value(&[])/(1.+tb.abs().max().double_value(&[]));assert!(duration_error<1e-5,"rehearsal duration gradient mismatch {duration_error}");let duration_norm=ta.norm().double_value(&[]);
        let pred=p.predictions.get(&action).ok_or("actual motor prediction not retained")?;let z=pred.signal(&s.model,pred.drive_slots)?;let z2=pred.signal(&s.model,pred.drive_slots)?;let direct=s.model.motor_signal_at_pair(&pred.motor_intent,pred.drive_slots,pred.drive_pair_offset as usize)?;assert!(z.equal(&z2)&&z.equal(&direct));
        tch::Cuda::synchronize(0);let t=std::time::Instant::now();let _=tch::no_grad(||full_replay())?;tch::Cuda::synchronize(0);let wall_full=t.elapsed().as_secs_f64();let t=std::time::Instant::now();let _=tch::no_grad(||planned_replay())?;tch::Cuda::synchronize(0);let wall_plan=t.elapsed().as_secs_f64();
        println!("actual CUDA parent {steps}; pruned {pruned} unreachable proposals; all {} actual groups, state difference {state_error}, scalar difference {value_error}, selected covector relative difference {gradient_error}, motor cache equality exact, actual batched scalar/gradient errors {bv}/{bd}, two independent motor rows error {motor_error}, learned duration gradient error {duration_error} (actual norm {duration_norm}), actual local replay {wall_full:.6}s -> {wall_plan:.6}s",fg.len());Ok(())
    }
    #[test]
    fn independent_context_baseline_excludes_own_and_missing_receipts(){
        assert_eq!(leave_context_baselines(&[Some(1.),Some(1.),None]),vec![Some((1.,1)),Some((1.,1)),Some((1.,2))]);
        assert_eq!(leave_context_baselines(&[Some(0.),Some(1.),Some(0.5)]),vec![Some((0.75,2)),Some((0.25,2)),Some((0.5,2))]);
        assert_eq!(leave_context_baselines(&[Some(1.)]),vec![None]);
    }

    #[test]
    #[ignore = "frozen actual CUDA relative physical evidence, no weight update"]
    fn cuda_actual_certified_port_success()->R<()>{
        prepare_test_backend()?;if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()!=Some("1"){return Err("actual CUDA required".into());}
        let path=std::env::var_os("UNDEFINED_RELATIVE_PARENT").map(PathBuf::from).unwrap_or_else(||PathBuf::from("private/native42_dictionary_echo_09t"));
        let mut ck=load_checkpoint(&path,Device::Cuda(0)).map_err(|e|e.to_string())?;let steps=ck.optimizer.steps;
        let old=ck.runtime.take().ok_or("missing frozen actual parent runtime")?;
        tch::manual_seed(612931);tch::Cuda::manual_seed(612931);
        let mut rows=Vec::new();
        for text in ["A","z"]{
            let model=Model::new_at(ck.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),ck.manifest.legacy_geometry.residual_transport_strength,13)?;
            let mut s=Session::new(model,snapshot(&old.working),Some(snapshot(&old.persistent)))?;
            s.begin_task(0.)?;let src=s.publish_task_input(&RawSource::text(text),0.)?;let n=s.available()[0].pairs;
            let offset=s.sources[&src].pair_offset;let angles=Vec::<f64>::try_from(s.model.codec()?.angles(n,offset)?.to_kind(Kind::Double).to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;let full=text=="z";
            let mut actual_reads=Vec::new();
            for j in 0..2{
                let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;c.mode=0;c.center=0;c.radius=if full{n-1}else{0};c.duration=0.01;c.precision=0.01;c.latent=None;c.logp=zero_lp(s.working());
                let mut phase=vec![0f64;24];for (k,&a) in angles.iter().enumerate(){phase[(offset as usize+k)%24]=a+j as f64*std::f64::consts::FRAC_PI_2;}c.phase=Tensor::from_slice(&phase).to_kind(s.working.kind()).to_device(s.working.device()).reshape([1,24]);
                let t=j as f64*0.03;let id=s.start_observation(src,c,t,false)?;s.complete_observation(id,t+0.02,false)?;actual_reads.push(id);
            }
            assert!(s.events().iter().all(|e|!matches!(e.kind,EventKind::RelativeTeacherEvidence{..})));
            let mut time=0.07;let mut emitted=String::new();let mut valid=true;
            let action=if let Some(action)=s.stage_expression(time,2,0.1,true)?{
                s.commit_next(time)?;
                while let Some(pkt)=s.poll_output(24,time)?{let k=pkt.carrier.size()[0] as usize;time+=k as f64/24.;let ack=s.ack_output(pkt.ticket,k,time,false)?;emitted.push_str(&ack.text);if ack.valid==Some(false){valid=false}if ack.complete{break;}}
                if s.wire_open(){s.interrupt_stream(time,"actual physical fixture boundary")?;}action
            }else{*s.actual_action_ids().last().ok_or("missing actual nonintervention")?};
            let score=if valid&&emitted==text{0.}else{1.};let receipt=s.record_task_outcome(action,score,time+0.01)?;let ids=s.actual_action_ids();s.finish_task(receipt,&ids,time+0.01)?;
            assert!(s.bind_acquired_echo_teacher(src,Some(action),0,time+0.02)?);
            let events=s.events().iter().filter_map(|ev|if let EventKind::RelativeTeacherEvidence{decision,local_pairs,canonical_values,contradictions,..}=&ev.kind{Some((*decision,local_pairs.clone(),canonical_values.clone(),*contradictions))}else{None}).collect::<Vec<_>>();
            assert_eq!(events.len(),1);assert_eq!(events[0].0,actual_reads[1]);assert_eq!(events[0].1,if full{(0..n).collect::<Vec<_>>()}else{vec![0]});assert_eq!(events[0].3,0);let completed=s.events().iter().filter_map(|ev|if let EventKind::VerifiedExternalEcho{decision,pairs,actual_external_success,..}=&ev.kind{Some((*decision,*pairs,*actual_external_success))}else{None}).collect::<Vec<_>>();if full{assert_eq!(completed,vec![(actual_reads[1],n,true)]);}else{assert!(completed.is_empty());}assert_eq!(s.outcomes.len(),1);assert_eq!(s.outcomes[receipt].loss,score);
            rows.push(s);
        }
        let replays=rows.iter().map(Session::fixed_replay).collect::<R<Vec<_>>>()?;
        let group=relative_group(replays.iter().enumerate().map(|(i,r)|(i,r,rows[i].epoch))).ok_or("no genuinely distinct acquired physical target")?;
        assert_eq!(group.denominator,2.);
        let a=&replays[0].measurements.iter().find(|x|!x.relative_teacher.is_empty()).unwrap().relative_teacher[0];
        let b=&replays[1].measurements.iter().find(|x|!x.relative_teacher.is_empty()).unwrap().relative_teacher[0];assert_ne!(a.target,b.target);
        let v=Tensor::from_slice(&[a.target[0]-b.target[0],a.target[1]-b.target[1]]).to_device(a.prediction.device()).to_kind(a.prediction.kind());
        let delta=&a.prediction-&b.prediction-&v;let actual=&group.numerator/group.denominator;let expected=delta.square().sum(delta.kind())/4.;
        let error=(&actual-&expected).abs().double_value(&[]);assert!(error<1e-6);
        let bias=Tensor::from_slice(&[0.13f64,-0.07]).to_device(a.prediction.device()).to_kind(a.prediction.kind());let shifted=((&a.prediction+&bias)-(&b.prediction+&bias)-v).square().sum(delta.kind())/4.;
        assert!((&actual-&shifted).abs().double_value(&[])<1e-6);
        let params=[ck.parameters.get("brain_motor").unwrap(),ck.parameters.get("query_A").unwrap()];
        let grads=Tensor::f_run_backward(&[&actual],&params,true,false).map_err(|x|x.to_string())?;
        let norms=grads.iter().map(|g|g.norm().double_value(&[])).collect::<Vec<_>>();assert!(norms.iter().all(|&v|v.is_finite()&&v>0.));
                let partial=&replays[0].measurements.iter().find(|m|m.certified_likelihood.is_some()).unwrap();assert!(partial.verified_decision.is_none());
        let complete=&replays[1].measurements.iter().find(|m|m.verified_decision.is_some()).unwrap();
        let (mass,count)=complete.complete_expression.as_ref().unwrap();assert!(*count>4.);
        let (decision,decision_count)=complete.verified_decision.as_ref().unwrap();assert_eq!(*decision_count,2.);
        let motor_params=[ck.parameters.get("brain_motor").unwrap(),ck.parameters.get("motor_logscale").unwrap(),ck.parameters.get("query_A").unwrap()];
        let wire_grads=Tensor::f_run_backward(&[mass],&motor_params,true,false).map_err(|e|e.to_string())?;
        let wire_norms=wire_grads.iter().map(|g|g.norm().double_value(&[])).collect::<Vec<_>>();assert!(wire_norms.iter().all(|&v|v.is_finite()&&v>0.));
        let decision_params=[ck.parameters.get("brain_risk_bias").unwrap(),ck.parameters.get("expression_effect_bias").unwrap()];
        let decision_grads=Tensor::f_run_backward(&[decision],&decision_params,false,false).map_err(|e|e.to_string())?;
        let decision_norms=decision_grads.iter().map(|g|g.norm().double_value(&[])).collect::<Vec<_>>();assert!(decision_norms.iter().all(|&v|v.is_finite()&&v>0.));
        println!("actual frozen parent {steps}: partial first projection ambiguous, second physically certifies exactly one pair and no full action; independently verified full external original transport succeeds only after all pairs+EOF, actual model outcome unchanged. Relative MSE {}, pair formula error {error}, gradients {:?}; certified physical negative log probability mass {} across {count} scalars, brain_motor/noise/query_A gradients {:?}; verified external decision joint NLL {}, conditional risk/terminal gradients {:?}; no weights updated",actual.double_value(&[]),norms,mass.double_value(&[]),wire_norms,decision.double_value(&[]),decision_norms);
        Ok(())
    }

    #[test]
    #[ignore = "actual CUDA ACK physical legality, no model weights updated"]
    fn cuda_actual_ack_port_geometry()->R<()>{
        prepare_test_backend()?;if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()!=Some("1"){return Err("actual CUDA required".into());}
        let path=std::env::var_os("UNDEFINED_ACK_PARENT").map(PathBuf::from).unwrap_or_else(||PathBuf::from("private/native44_dictionary_relative_09v"));
        let mut ck=load_checkpoint(&path,Device::Cuda(0)).map_err(|e|e.to_string())?;let steps=ck.optimizer.steps;let old=ck.runtime.take().ok_or("missing frozen parent runtime")?;
        let model=Model::new_at(ck.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),ck.manifest.legacy_geometry.residual_transport_strength,13)?;
        let mut s=Session::new(model,snapshot(&old.working),Some(snapshot(&old.persistent)))?;
        tch::manual_seed(20261239);tch::Cuda::manual_seed(20261239);s.begin_task(0.)?;let src=s.publish_task_input(&RawSource::text("真实"),0.)?;let n=s.available()[0].pairs;
        let mut control=s.model.observation_control(s.working(),n,0.,0.,false)?;control.mode=0;control.center=0;control.radius=n;control.duration=0.01;control.precision=0.01;control.latent=None;control.logp=zero_lp(s.working());let id=s.start_observation(src,control,0.,false)?;s.complete_observation(id,0.02,false)?;
        let mut time=0.03;let mut attempts=0;for _ in 0..32{
            if let Some(action)=s.stage_expression(time,2,0.1,true)?{s.commit_next(time)?;attempts+=1;
                while let Some(pkt)=s.poll_output(24,time)?{let k=pkt.carrier.size()[0] as usize;time+=k as f64/24.;let ack=s.ack_output(pkt.ticket,k,time,false)?;if ack.complete{break;}}
                if s.wire_open(){s.interrupt_stream(time,"actual geometry fixture transport boundary")?;}
                if s.events().iter().any(|e|matches!(e.kind,EventKind::ActualPortGeometry{action:a,invalid_pairs,..} if a==action&&invalid_pairs>0)){break;}
            }
            time+=0.01;
        }
        assert!(attempts>0);let ids=s.actual_action_ids();s.finish_unscored_task(&ids,time+0.01)?;assert!(s.outcomes.is_empty(),"no invented external task score");
        let real=s.events().iter().filter_map(|e|if let EventKind::ActualPortGeometry{action,pairs,invalid_pairs,actual_mean_distance_loss,trainable,..}=e.kind{if trainable{Some((action,pairs,invalid_pairs,actual_mean_distance_loss))}else{None}}else{None}).collect::<Vec<_>>();
        assert!(!real.is_empty()&&real.iter().any(|x|x.2>0));let target=real.iter().map(|x|x.1 as f64*x.3).sum::<f64>();
        let plan=ReplayPlan::from_actual(&s,&[],None)?;assert!(real.iter().all(|x|plan.need_port_motor(x.0)&&!plan.need_prediction(x.0)));
        let full=s.fixed_replay()?;let reduced=replay_history_planned(&s.model,&s.replay_initial_working,&s.replay_initial_persistent,&s.replay_ops,false,Some(&plan))?;
        let loss=|r:&FixedReplay|->Tensor{Tensor::stack(&r.port_geometry.iter().map(|p|p.distance.shallow_clone()).collect::<Vec<_>>(),0).sum(Kind::Float)};
        let a=loss(&full);let b=loss(&reduced);let actual_error=(a.double_value(&[])-target).abs();let closure_error=(&a-&b).abs().double_value(&[]);assert!(actual_error<1e-5*(1.+target)&&closure_error<1e-6);
        let preserve=reduced.port_geometry.iter().map(|p|p.lost_legal.double_value(&[])).sum::<f64>();assert_eq!(preserve,0.);
        let params=[ck.parameters.get("brain_motor").unwrap(),ck.parameters.get("motor_logscale").unwrap(),ck.parameters.get("query_A").unwrap()];
        let ga=Tensor::f_run_backward(&[&a],&params,false,false).map_err(|e|e.to_string())?;let gb=Tensor::f_run_backward(&[&b],&params,false,false).map_err(|e|e.to_string())?;
        let norms=gb.iter().map(|g|g.norm().double_value(&[])).collect::<Vec<_>>();assert!(norms.iter().all(|&v|v.is_finite()&&v>0.));
        let grad_error=ga.iter().zip(&gb).map(|(x,y)|(x-y).abs().max().double_value(&[])/(1.+x.abs().max().double_value(&[]))).fold(0f64,f64::max);assert!(grad_error<1e-6);
        // Real physical device contract: an actually supplied legal waveform
        // is not corrected by the geometry objective, and a double-axis
        // midpoint has positive strict-domain discrepancy without choosing
        // any symbol. Test uses transport interface only, not a model action.
        let codec=PhysicalCodec::identity(2,48,tch::Device::Cuda(0),Kind::Double)?;let block=codec.encode(&RawSource::text("A"),0)?;let mut port=Utf8Port::new();let (decoded,g)=port.accept_diagnostic(&codec,&block);assert_eq!(decoded?,"A");let g=g.ok_or("real lawful block missing physical feedback")?;
        let (legal,bad)=g.discrepancy(&block.carrier)?;assert_eq!(legal.sum(Kind::Double).double_value(&[]),0.);assert_eq!(bad.any().int64_value(&[]),0);
        let midpoint=Tensor::zeros_like(&block.carrier);let (outside,bad)=g.discrepancy(&midpoint)?;assert!(outside.sum(Kind::Double).double_value(&[])>0.&&bad.all().int64_value(&[])!=0);
        println!("actual frozen parent {steps}: {} physically ACKed sampled blocks, {} actual physical pairs, {} strict illegal pairs; actual port geometric summed error {target}, replay error {actual_error}, motor-only closure value/gradient errors {closure_error}/{grad_error}, actual gradients brain_motor/noise/query_A {:?}, no previously lawful pair lost at baseline; exact lawful and midpoint device tests; no invented task score or model weight update",real.len(),real.iter().map(|x|x.1).sum::<usize>(),real.iter().map(|x|x.2).sum::<usize>(),norms);
        Ok(())
    }

    #[test]
    #[ignore = "one frozen CUDA actual-boundary/evidence/port handover"]
    fn cuda_actual_certified_port_handover()->R<()>{
        prepare_test_backend()?;if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()!=Some("1"){return Err("actual CUDA required".into())}
        let path=PathBuf::from(std::env::var_os("UNDEFINED_A_HANDOVER_PARENT").ok_or("explicit frozen parent required")?);
        let mut ck=load_checkpoint(&path,Device::Cuda(0)).map_err(|e|e.to_string())?;
        let steps=ck.optimizer.steps;let old=ck.runtime.take().ok_or("missing latest frozen runtime")?;
        let model=Model::new_at(ck.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),ck.manifest.legacy_geometry.residual_transport_strength,13)?;
        let mut s=Session::new(model,snapshot(&old.working),Some(snapshot(&old.persistent)))?;
        tch::manual_seed(20261261);tch::Cuda::manual_seed(20261261);
        tch::no_grad(||->R<()>{
            s.begin_task(0.)?;let input=RawSource::text("甲");let src=s.publish_task_input(&input,0.)?;let n=s.available()[0].pairs;
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;c.mode=0;c.center=0;c.radius=n;c.duration=0.01;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
            // Fixture has exact measurements at a nonsymmetric angle so all
            // finite grid points are distinguishable. This is a sensor system
            // test, not an autonomous observation or training claim.
            c.phase=Tensor::full_like(&c.phase,0.371);
            let id=s.start_observation(src,c,0.,false)?;s.complete_observation(id,0.02,false)?;
            let mut time=0.03;let mut chosen=None;let mut previous=None;
            for _ in 0..32{
                if let Some(action)=s.stage_expression(time,2,0.1,true)?{
                    previous=Some(action);
                    let origin=s.origins.get(&action).unwrap();
                    if origin.drive.length==2*n&&origin.drive.ended{chosen=Some(action);break;}
                }
                time+=0.01;
            }
            if chosen.is_none(){if previous.is_some()&&s.proposal.is_some(){chosen=previous}else{return Err("fixture has no sampled complete proposal".into())}}
            let action=chosen.unwrap();s.commit_next(time)?;let mut text=String::new();let mut valid=true;
            while let Some(pkt)=s.poll_output(24,time)?{let k=pkt.carrier.size()[0] as usize;time+=k as f64/24.;let ack=s.ack_output(pkt.ticket,k,time,false)?;text.push_str(&ack.text);if ack.valid==Some(false){valid=false}if ack.complete{break;}}
            if s.wire_open(){s.interrupt_stream(time,"fixture scoring boundary")?;}
            let loss=if valid&&text=="甲"{0.}else{1.};let receipt=s.record_task_outcome(action,loss,time+0.01)?;
            let ids=s.actual_action_ids();s.finish_task(receipt,&ids,time+0.01)?;assert!(s.bind_acquired_echo_teacher(src,Some(action),0,time+0.02)?);
            let groups=s.actual_objectives(&[receipt])?;let names=groups.iter().map(|g|g.name.as_str()).collect::<Vec<_>>();
            assert!(names.contains(&"actual_preproposal_certified_intent_mass")&&!names.contains(&"actual_preproposal_boundary"),"missing real preproposal evidence {:?}",names);
            if s.origins[&action].drive.length==2*n&&s.origins[&action].drive.ended{assert!(names.contains(&"actual_certified_sampled_target_disc"));}
            if loss!=0.{assert!(!names.contains(&"actual_port_preserve_legal"),"failed task must not guard lawful wrong symbols");assert!(actual_port_prefix_value(&[&s],&s.model)?.is_none());}
            println!("frozen CUDA parent step {steps}; actual outcome {loss}, emitted {}, certified objective names {:?}, true guard {}",s.origins[&action].drive.length/2,names,names.contains(&"actual_port_preserve_legal"));
            Ok(())
        })
    }

    #[test]
    #[ignore = "actual CUDA fused native field, batched VJP, exact candidate prefix and stream baseline"]
    fn cuda_actual_fused_parallel_vjp_stream()->R<()>{
        prepare_test_backend()?;if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()!=Some("1"){return Err("actual CUDA required".into());}
        let path=std::env::var_os("UNDEFINED_FUSED_PARENT").map(PathBuf::from).unwrap_or_else(||PathBuf::from("private/native45_dictionary_port_09w"));
        let mut ck=load_checkpoint(&path,Device::Cuda(0)).map_err(|e|e.to_string())?;let steps=ck.optimizer.steps;let old=ck.runtime.take().ok_or("missing actual frozen runtime")?;
        let shared=||Model::new_at(ck.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),ck.manifest.legacy_geometry.residual_transport_strength,13);
        tch::manual_seed(202612301);tch::Cuda::manual_seed(202612301);
        let mut rows=Vec::new();let mut receipts=Vec::new();let mut current_states=Vec::new();let mut current_messages=Vec::new();
        for text in ["甲","乙","丙","丁","A","z","K","q"]{
            let mut s=Session::new(shared()?,snapshot(&old.working),Some(snapshot(&old.persistent)))?;s.begin_task(0.)?;let src=tch::no_grad(||s.publish_task_input(&RawSource::text(text),0.))?;
            let n=s.available()[0].pairs;let offset=s.sources[&src].pair_offset;let angles=Vec::<f64>::try_from(s.model.codec()?.angles(n,offset)?.to_kind(Kind::Double).to_device(Device::Cpu)).map_err(|e|e.to_string())?;
            for j in 0..2{let mut c=tch::no_grad(||s.model.observation_control(s.working(),n,0.,0.,false))?;c.mode=0;c.center=0;c.radius=n-1;c.duration=0.01;c.precision=0.01;c.latent=None;c.logp=zero_lp(s.working());let mut phase=vec![0f64;24];for(k,&a)in angles.iter().enumerate(){phase[(offset as usize+k)%24]=a+j as f64*std::f64::consts::FRAC_PI_2;}c.phase=Tensor::from_slice(&phase).to_kind(s.working.kind()).to_device(s.working.device()).reshape([1,24]);let time=j as f64*0.03;let id=tch::no_grad(||s.start_observation(src,c,time,false))?;tch::no_grad(||s.complete_observation(id,time+0.02,false))?;}
            current_states.push(snapshot(s.working()));current_messages.push(snapshot(&s.measurements().last().unwrap().received));
            let mut time=0.07;let mut emitted=String::new();let mut valid=true;
            let action=if let Some(action)=tch::no_grad(||s.stage_expression(time,2,0.1,true))?{s.commit_next(time)?;while let Some(pkt)=s.poll_output(24,time)?{let k=pkt.carrier.size()[0] as usize;time+=k as f64/24.;let ack=tch::no_grad(||s.ack_output(pkt.ticket,k,time,false))?;emitted.push_str(&ack.text);if ack.valid==Some(false){valid=false}if ack.complete{break;}}if s.wire_open(){s.interrupt_stream(time,"actual fixture external boundary")?;}action}else{*s.actual_action_ids().last().ok_or("no actual nonintervention")?};
            let score=if valid&&emitted==text{0.}else{1.};let receipt=s.record_task_outcome(action,score,time+0.01)?;let ids=s.actual_action_ids();s.finish_task(receipt,&ids,time+0.01)?;assert!(tch::no_grad(||s.bind_acquired_echo_teacher(src,Some(action),0,time+0.02))?);assert!(!s.working().requires_grad());rows.push(s);receipts.push(receipt);
        }
        let states=Tensor::cat(&current_states,0);let messages=Tensor::cat(&current_messages,0);
        let (view_error,write_error,motor_error,field_grad,motor_speed)=rows[0].model.audit_fused_native(&states,&messages)?;
        assert!(view_error<2e-5&&write_error<2e-5&&motor_error<2e-5&&field_grad<2e-5,"fused actual field mismatch {view_error}/{write_error}/{motor_error}/{field_grad}");
        let plans=rows.iter().zip(&receipts).map(|(r,&id)|ReplayPlan::from_actual(r,&[id],Some(1.))).collect::<R<Vec<_>>>()?;
        let refs=rows.iter().collect::<Vec<_>>();let model=&rows[0].model;
        let calc=|model:&Model|->R<Vec<LossGroup>>{let (replayed,_)=replay_batch_planned(model,&refs,true,Some(&plans))?;let mut batches=Vec::new();for (i,(r,replay)) in refs.iter().zip(&replayed).enumerate(){batches.push(loss_groups_pooled_with_baseline(replay,&[&r.outcomes[receipts[i]]],&r.credits,&r.measurements,r.epoch,Some(1.))?);}if let Some(g)=relative_group(refs.iter().zip(&replayed).enumerate().map(|(i,(r,rep))|(i,rep,r.epoch))){batches.push(vec![g]);}pool_loss_groups(&batches)};
        let groups=calc(model)?;assert!(groups.len()>=6);
        let (serial,batched,vjp_error,stats)=crate::learn::audit_actual_vjp(&ck.parameters,&groups,2)?;
        assert!(vjp_error<2e-5,"batched VJP real Jacobian mismatch {vjp_error}");assert!(stats.batched_calls>0&&stats.fallback.is_none(),"native batched VJP unavailable {:?}",stats);
        let get_keep=|g:&[LossGroup]|g.iter().find(|x|x.name=="actual_port_preserve_legal").map(|x|x.loss.double_value(&[]));
        let original=get_keep(&groups);let prefix=tch::no_grad(||actual_port_prefix_value(&refs,model))?;assert_eq!(original,prefix);
        // A scratch candidate at a distinct finite parameter coordinate tests
        // the exact rejection condition; actual parent and optimizer untouched.
        let mut candidate_params=ck.parameters.iter().map(|(k,v)|(k.clone(),v.detach().copy().set_requires_grad(v.requires_grad()))).collect::<BTreeMap<_,_>>();
        tch::no_grad(||{let b=candidate_params.get_mut("brain_motor_bias").unwrap();let shifted=Tensor::cat(&[b.narrow(0,0,48),b.narrow(0,48,48)+0.2],0);b.copy_(&shifted);});
        let candidate=Model::new_at(candidate_params,ck.manifest.legacy_geometry.residual_transport_strength,13)?;
        tch::Cuda::synchronize(0);let t=std::time::Instant::now();let full=tch::no_grad(||calc(&candidate))?;tch::Cuda::synchronize(0);let full_seconds=t.elapsed().as_secs_f64();
        let t=std::time::Instant::now();let pref=tch::no_grad(||actual_port_prefix_value(&refs,&candidate))?;tch::Cuda::synchronize(0);let prefix_seconds=t.elapsed().as_secs_f64();assert_eq!(get_keep(&full),pref);
        // Closed physical exercise windows preserve actual prior risk sum
        // and count across the same RuntimeState checkpoint view.
        let mut r=rows.pop().unwrap();let baseline=r.actual_baseline();let time=r.clocks.external;for a in r.available(){r.retire_source(a.id,time)?;}let state=r.export_quiescent()?;let restored=Session::restore(shared()?,state)?;assert_eq!(baseline,restored.actual_baseline());assert_eq!(baseline.1,1);
        if let Some(log)=std::env::var_os("UNDEFINED_FUSED_PARENT_LOG"){assert!(crate::runner::real_window_closed(&PathBuf::from(log),0,512)?);}
        println!("actual frozen parent {steps} 8 independently acquired contexts, {} genuine goals; query/view/write/motor/gradient errors {view_error}/{write_error}/{motor_error}/{field_grad}; local fused motor speedup {motor_speed:.3}x; serial VJP {serial:.4}s, native batch2 {batched:.4}s, all-row error {vjp_error}, stats {:?}; same candidate original legal guard {:?}, exact prefix {:?}, full {full_seconds:.4}s prefix {prefix_seconds:.4}s; actual baseline restored {:?}; no actual weights or optimizer updated",groups.len(),stats,original,pref,baseline);
        Ok(())
    }

}
