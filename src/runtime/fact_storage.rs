use super::*;
use crate::field::ControlLatents;
use crate::physical::PairMeasurements;

// Immutable factual tensor storage. No forward draw, observation, score,
// parameter migration or optimizer action occurs in these operations.
enum TensorPass {
    Direct,
    Collect(Vec<Tensor>),
    Restore { inputs: Vec<Tensor>, outputs: Vec<Option<Tensor>>, next: usize, mismatch: bool },
}
struct FactStorage {
    device: Device,
    pass: std::cell::RefCell<TensorPass>,
    prefixes: BTreeMap<usize, Arc<PrefixTape>>,
    teachers: BTreeMap<usize, Arc<EchoTeacher>>,
    owners: BTreeMap<usize, Arc<std::cell::RefCell<CertificateOwners>>>,
    verified: BTreeMap<usize, Arc<VerifiedEcho>>,
}
impl FactStorage {
    fn new(device:Device)->Self {
        Self{device,pass:std::cell::RefCell::new(TensorPass::Direct),prefixes:BTreeMap::new(),teachers:BTreeMap::new(),owners:BTreeMap::new(),verified:BTreeMap::new()}
    }
    fn t(&self,t:&Tensor)->Tensor{
        match &mut *self.pass.borrow_mut(){
            TensorPass::Direct=>t.detach().to_device(self.device),
            TensorPass::Collect(inputs)=>{let detached=t.detach(); inputs.push(detached.shallow_clone()); detached},
            TensorPass::Restore{inputs,outputs,next,mismatch}=>{
                let i=*next; *next+=1;
                if i>=inputs.len()||inputs[i].size()!=t.size()||inputs[i].kind()!=t.kind()||inputs[i].device()!=t.device(){
                    *mismatch=true;return t.detach();
                }
                match outputs[i].take(){
                    Some(v) if v.size()==t.size()&&v.kind()==t.kind()&&v.device()==self.device=>v,
                    _=>{*mismatch=true;t.detach()}
                }
            }
        }
    }
    // Collect original logical tensor values, partition by actual kind/device,
    // then transfer each independent packed chunk exactly once. Chunk slices
    // never overlap. No dtype conversion, byte reinterpretation or forward
    // computation; shapes are restored after transfer.
    fn transfer_packed(inputs:&[Tensor],device:Device)->R<Vec<Option<Tensor>>>{
        const LIMIT:usize=64*1024*1024;
        let mut outputs:Vec<Option<Tensor>>=(0..inputs.len()).map(|_|None).collect();
        let mut groups:Vec<(Device,Kind,Vec<usize>)>=Vec::new();
        for (i,t) in inputs.iter().enumerate(){
            if t.device()==device{outputs[i]=Some(t.shallow_clone());continue}
            if t.numel()==0{
                // No physical data to transfer; preserve exact empty shape/kind.
                outputs[i]=Some(Tensor::f_empty(t.size(),(t.kind(),device)).map_err(|e|e.to_string())?);continue
            }
            let j=groups.iter().position(|(d,k,_)|*d==t.device()&&*k==t.kind());
            if let Some(j)=j{groups[j].2.push(i)}else{groups.push((t.device(),t.kind(),vec![i]))}
        }
        for (_,kind,indices) in groups{
            let mut start=0;
            while start<indices.len(){
                let mut end=start;let mut bytes=0usize;
                while end<indices.len(){
                    let n=inputs[indices[end]].numel().checked_mul(kind.elt_size_in_bytes()).ok_or("packed factual byte overflow")?;
                    if end>start&&bytes.saturating_add(n)>LIMIT{break}
                    bytes=bytes.checked_add(n).ok_or("packed factual byte overflow")?;end+=1;
                }
                let ix=&indices[start..end];
                if ix.len()==1{
                    let i=ix[0];
                    outputs[i]=Some(inputs[i].f_to_device(device).map_err(|e|e.to_string())?);
                }else{
                    let flat=ix.iter().map(|&i|inputs[i].f_reshape([-1]).map_err(|e|e.to_string())).collect::<R<Vec<_>>>()?;
                    let packed=Tensor::f_cat(&flat,0).map_err(|e|e.to_string())?.f_to_device(device).map_err(|e|e.to_string())?;
                    let mut offset=0_i64;
                    for &i in ix{
                        let n=i64::try_from(inputs[i].numel()).map_err(|_|"packed factual tensor size overflow")?;
                        let value=packed.f_narrow(0,offset,n).map_err(|e|e.to_string())?.f_reshape(inputs[i].size()).map_err(|e|e.to_string())?;
                        outputs[i]=Some(value);
                        offset=offset.checked_add(n).ok_or("packed factual offset overflow")?;
                    }
                    if offset!=packed.numel() as i64{return Err("packed factual shape accounting mismatch".into())}
                }
                start=end;
            }
        }
        Ok(outputs)
    }
    fn packed_sessions(rows:&[&Session],device:Device,replay_only:bool)->R<Vec<Session>>{
        for row in rows{row.require_closed_fact_storage()?}
        // Collect with the identical traversal and Arc deduplication used for
        // reconstruction. Drop temporary metadata clones immediately.
        let mut collect=Self::new(device);
        *collect.pass.get_mut()=TensorPass::Collect(Vec::new());
        for row in rows{drop(collect.session(row,replay_only))}
        let inputs=match std::mem::replace(collect.pass.get_mut(),TensorPass::Direct){
            TensorPass::Collect(v)=>v,_=>return Err("missing factual collection pass".into())
        };
        drop(collect);
        let outputs=Self::transfer_packed(&inputs,device)?;
        let mut restore=Self::new(device);
        *restore.pass.get_mut()=TensorPass::Restore{inputs,outputs,next:0,mismatch:false};
        let rows=rows.iter().map(|row|restore.session(row,replay_only)).collect::<Vec<_>>();
        match restore.pass.get_mut(){
            TensorPass::Restore{inputs,outputs,next,mismatch}
                if !*mismatch&&*next==inputs.len()&&outputs.iter().all(Option::is_none)=>Ok(rows),
            _=>Err("packed factual traversal mismatch; unchanged original facts".into())
        }
    }
    fn opt(&self,t:&Option<Tensor>)->Option<Tensor>{t.as_ref().map(|x|self.t(x))}
    fn control(&self,c:&Control)->Control {
        Control{mode:c.mode,center:c.center,radius:c.radius,precision:c.precision,duration:c.duration,
            phase:self.t(&c.phase),logp:self.t(&c.logp),mode_logits:self.t(&c.mode_logits),
            latent:c.latent.as_ref().map(|l|ControlLatents{extent:self.t(&l.extent),resolution:self.t(&l.resolution),span:self.t(&l.span),phase:self.t(&l.phase)})}
    }
    fn drive(&self,d:&Drive)->Drive{
        Drive{wave:self.t(&d.wave),length:d.length,ended:d.ended,nbits:d.nbits,logp:self.t(&d.logp),pair_offset:d.pair_offset,
            raw:self.opt(&d.raw),noise:self.opt(&d.noise),slots:d.slots,
            behavior_mean:self.opt(&d.behavior_mean),behavior_scale:self.opt(&d.behavior_scale),behavior_discrete:self.opt(&d.behavior_discrete),refinement:d.refinement.iter().map(|r|crate::field::RefinementReceipt{before:self.t(&r.before),after:self.t(&r.after),dt:r.dt,behavior_mean:self.t(&r.behavior_mean),behavior_scale:self.t(&r.behavior_scale),noise:self.t(&r.noise),chosen:r.chosen,behavior_choice:self.t(&r.behavior_choice)}).collect()}
    }
    fn measurement(&self,m:&Measurement)->Measurement{
        let p=&m.pairs;
        Measurement{pairs:PairMeasurements{global_pairs:p.global_pairs.clone(),local_pairs:p.local_pairs.clone(),frames:p.frames.clone(),lanes:p.lanes.clone(),versions:p.versions.clone(),values:self.t(&p.values),phase:self.opt(&p.phase),valid:self.t(&p.valid),precision:p.precision},
            mean:self.t(&m.mean),ordered_moment:self.t(&m.ordered_moment),position:self.t(&m.position),region:m.region.clone(),channel_valid:self.t(&m.channel_valid),
            samples:m.samples,precision:m.precision,sample_cost:m.sample_cost,duration:m.duration,terminal_boundary:m.terminal_boundary,quantization_bound:m.quantization_bound,phase:self.opt(&m.phase)}
    }
    fn block(&self,b:&PhysicalBlock)->PhysicalBlock{
        PhysicalBlock{carrier:self.t(&b.carrier),format:b.format.clone(),nbits:b.nbits,pair_offset:b.pair_offset,version:b.version}
    }
    fn codec(&self,c:&PhysicalCodec)->PhysicalCodec{
        PhysicalCodec{m:c.m,n:c.n,version:c.version,eta_d:self.t(&c.eta_d),eta_cross:self.t(&c.eta_cross),eta_c:self.t(&c.eta_c),eta_amplitude:self.t(&c.eta_amplitude)}
    }
    fn geometry(&self,g:&PortGeometry)->PortGeometry{
        PortGeometry{angles:self.t(&g.angles),amplitude:self.t(&g.amplitude),grouping:g.grouping,actual_norm:self.t(&g.actual_norm)}
    }
    fn wire(&self,w:&WireTeacher)->WireTeacher{
        WireTeacher{action:w.action,offset:w.offset,version:w.version,carrier:self.t(&w.carrier),trainable:w.trainable}
    }
    fn owners(&mut self,o:&Arc<std::cell::RefCell<CertificateOwners>>)->Arc<std::cell::RefCell<CertificateOwners>>{
        let key=Arc::as_ptr(o) as usize;
        if let Some(v)=self.owners.get(&key){return v.clone()}
        let o=o.borrow();
        let v=Arc::new(std::cell::RefCell::new(CertificateOwners{pairs:o.pairs.clone(),boundary:o.boundary.clone(),boundary_first:o.boundary_first.clone(),withdrawn:o.withdrawn.clone()}));
        self.owners.insert(key,v.clone());v
    }
    fn teacher(&mut self,e:&Arc<EchoTeacher>)->Arc<EchoTeacher>{
        let key=Arc::as_ptr(e) as usize;
        if let Some(v)=self.teachers.get(&key){return v.clone()}
        let owners=self.owners(&e.owners);
        let v=Arc::new(EchoTeacher{owners,source:e.source,input_offset:e.input_offset,output_offset:e.output_offset,version:e.version,
            delta:self.t(&e.delta),input_angles:self.t(&e.input_angles),output_angles:self.t(&e.output_angles),amplitude:self.t(&e.amplitude),grouping:e.grouping,
            remaining:std::cell::RefCell::new(e.remaining.borrow().clone()),codec:self.codec(&e.codec),radius:e.radius,expected_digest:e.expected_digest.clone(),forecast_elapsed:e.forecast_elapsed,
            boundary:std::cell::Cell::new(e.boundary.get()),complete:std::cell::Cell::new(e.complete.get()),
            wire:e.wire.iter().map(|w|self.wire(w)).collect(),legacy:e.legacy,prior_measures:e.prior_measures.clone()});
        self.teachers.insert(key,v.clone());v
    }
    fn verified(&mut self,e:&Arc<VerifiedEcho>)->Arc<VerifiedEcho>{
        let key=Arc::as_ptr(e) as usize;
        if let Some(v)=self.verified.get(&key){return v.clone()}
        let v=Arc::new(VerifiedEcho{block:self.block(&e.block),elapsed:e.elapsed,pre_action_evidence:e.pre_action_evidence});
        self.verified.insert(key,v.clone());v
    }
    fn same_h(&self,p:&SameHProjection)->SameHProjection{
        SameHProjection{owners:p.owners.clone(),local:p.local.clone(),operator:self.t(&p.operator),values:self.t(&p.values),bound:self.t(&p.bound),weight:self.t(&p.weight),rank:p.rank,slots:p.slots}
    }
    fn joint(&mut self,j:&JointCertificateProof)->JointCertificateProof{
        JointCertificateProof{binding:self.teacher(&j.binding),subsets:j.subsets.clone(),certified:j.certified.clone(),boundaries:j.boundaries.clone(),external_boundaries:j.external_boundaries.clone(),direct:j.direct.as_ref().map(|p|self.same_h(p))}
    }
    fn prefix(&mut self,p:&Arc<PrefixTape>)->Arc<PrefixTape>{
        let key=Arc::as_ptr(p) as usize;
        if let Some(v)=self.prefixes.get(&key){return v.clone()}
        let ops=p.ops.iter().map(|op|op.as_ref().map(|op|match op{
            PrefixOp::SensorCommand{coordinates}=>PrefixOp::SensorCommand{coordinates:self.t(coordinates)},
            PrefixOp::Sensor{measurement,len,write}=>PrefixOp::Sensor{measurement:self.measurement(measurement),len:*len,write:*write},
            PrefixOp::Think{duration,write}=>PrefixOp::Think{duration:*duration,write:*write},
            PrefixOp::Intent{duration,write}=>PrefixOp::Intent{duration:*duration,write:*write},
            PrefixOp::Output{frame,elapsed,write}=>PrefixOp::Output{frame:self.t(frame),elapsed:*elapsed,write:*write},
        })).collect();
        let v=Arc::new(PrefixTape{initial:self.t(&p.initial),persistent:self.t(&p.persistent),ops});
        self.prefixes.insert(key,v.clone());v
    }
    fn origin(&mut self,o:&OriginSnapshot)->OriginSnapshot{
        OriginSnapshot{before:self.t(&o.before),prefix:o.prefix.as_ref().map(|p|self.prefix(p)),prefix_len:o.prefix_len,duration:o.duration,drive:self.drive(&o.drive),elapsed:o.elapsed,intervenes:o.intervenes}
    }
    fn available(&self,a:&Available)->Available{
        Available{id:a.id,pairs:a.pairs,arrival:a.arrival,cause:a.cause,covered:a.covered,information_rate:a.information_rate,cost:a.cost,age:a.age,relation:a.relation,evidence:self.opt(&a.evidence)}
    }
    fn policy(&self,p:&ObservationPolicy)->ObservationPolicy{
        ObservationPolicy{source:p.source,available:p.available.iter().map(|a|self.available(a)).collect(),control:self.control(&p.control),source_sampled:p.source_sampled}
    }
    fn source(&mut self,s:&Source)->Source{
        Source{evidence:self.opt(&s.evidence),packet:s.packet.map_fact_tensors(|t|self.t(t)),arrival:s.arrival,cause:s.cause,forecast_cause:s.forecast_cause,demonstration:s.demonstration,teacher_original:s.teacher_original,
            wire_teacher:s.wire_teacher.iter().map(|w|self.wire(w)).collect(),echo_teacher:s.echo_teacher.as_ref().map(|e|self.teacher(e)),
            visited:s.visited.clone(),constraints:s.constraints.clone(),information_sum:s.information_sum,information_version:s.information_version,acquisition_sum:s.acquisition_sum,acquisition_count:s.acquisition_count,
            cost:s.cost,raw:s.raw.clone(),dictionary_cached:s.dictionary_cached,pair_offset:s.pair_offset,epoch:s.epoch}
    }
    fn presentation(&self,p:&Presentation)->Presentation{
        Presentation{raw:p.raw.clone(),pair_offset:p.pair_offset,center:p.center,radius:p.radius,precision:p.precision,dictionary_cached:p.dictionary_cached,request_boundary:p.request_boundary}
    }
    fn port_teacher(&mut self,p:&PortTeacher)->PortTeacher{
        PortTeacher{binding:self.teacher(&p.binding),prior:p.prior.clone(),boundaries:p.boundaries.clone(),success:p.success}
    }
    fn replay(&mut self,op:&ReplayOp)->ReplayOp{
        match op{
            ReplayOp::EpochBoundary{working,persistent}=>ReplayOp::EpochBoundary{working:self.t(working),persistent:self.t(persistent)},
            ReplayOp::OriginSeed{action,origin}=>ReplayOp::OriginSeed{action:*action,origin:self.origin(origin)},
            ReplayOp::PendingSensor{decision,request_state,prefix,prefix_len,control,source_len,pair_offset,cause,teacher}=>ReplayOp::PendingSensor{decision:*decision,request_state:self.t(request_state),prefix:prefix.as_ref().map(|p|self.prefix(p)),prefix_len:*prefix_len,control:self.control(control),source_len:*source_len,pair_offset:*pair_offset,cause:*cause,teacher:teacher.clone()},
            ReplayOp::Terminal{decision,sampled,done}=>ReplayOp::Terminal{decision:*decision,sampled:*sampled,done:*done},
            ReplayOp::SensorCommand{coordinates}=>ReplayOp::SensorCommand{coordinates:self.t(coordinates)},
            ReplayOp::SensorRequest{decision,policy,control,source_len,pair_offset,cause,teacher}=>ReplayOp::SensorRequest{decision:*decision,policy:policy.as_ref().map(|p|self.policy(p)),control:self.control(control),source_len:*source_len,pair_offset:*pair_offset,cause:*cause,teacher:teacher.clone()},
            ReplayOp::SensorComplete{epoch,decision,write_id,measurement,source_len,control,pair_offset,write,sampled,presentation,demonstration,is_teacher,wire_teacher,echo_teacher,relative_teacher,acquired_subsets,verified_teacher,joint_scratch}=>ReplayOp::SensorComplete{
                epoch:*epoch,decision:*decision,write_id:*write_id,measurement:self.measurement(measurement),source_len:*source_len,control:self.control(control),pair_offset:*pair_offset,write:*write,sampled:*sampled,
                presentation:presentation.as_ref().map(|p|self.presentation(p)),demonstration:*demonstration,is_teacher:*is_teacher,wire_teacher:wire_teacher.iter().map(|w|self.wire(w)).collect(),
                echo_teacher:echo_teacher.as_ref().map(|(e,f)|(self.teacher(e),*f)),relative_teacher:relative_teacher.clone(),acquired_subsets:acquired_subsets.clone(),verified_teacher:verified_teacher.as_ref().map(|v|self.verified(v)),
                joint_scratch:joint_scratch.iter().map(|j|self.joint(j)).collect()},
            ReplayOp::EchoWireFeedback{decision,measurement,binding,append}=>ReplayOp::EchoWireFeedback{decision:*decision,measurement:self.measurement(measurement),binding:self.teacher(binding),append:*append},
            ReplayOp::ListenerWireFeedback{epoch,final_action,outcome_seq,action,offset,version,residual,actual}=>ReplayOp::ListenerWireFeedback{epoch:*epoch,final_action:*final_action,outcome_seq:*outcome_seq,action:*action,offset:*offset,version:*version,residual:self.t(residual),actual:self.t(actual)},
            ReplayOp::PortGeometryFeedback{epoch,action,geometry,original,teacher}=>ReplayOp::PortGeometryFeedback{epoch:*epoch,action:*action,geometry:self.geometry(geometry),original:self.t(original),teacher:teacher.as_ref().map(|p|self.port_teacher(p))},
            ReplayOp::ProposalCertificateFeedback{epoch,action,binding,certified,subsets,boundaries,external_boundaries,direct}=>ReplayOp::ProposalCertificateFeedback{epoch:*epoch,action:*action,binding:self.teacher(binding),certified:certified.clone(),subsets:subsets.clone(),boundaries:boundaries.clone(),external_boundaries:external_boundaries.clone(),direct:direct.as_ref().map(|p|self.same_h(p))},
            ReplayOp::Think{decision,duration,origin,write,sampled}=>ReplayOp::Think{decision:*decision,duration:*duration,origin:match origin{WorkPolicy::Explicit=>WorkPolicy::Explicit,WorkPolicy::NativeThought{sampled}=>WorkPolicy::NativeThought{sampled:*sampled},WorkPolicy::Observation(p)=>WorkPolicy::Observation(self.policy(p))},write:*write,sampled:*sampled},
            ReplayOp::ObservationWait{decision,policy}=>ReplayOp::ObservationWait{decision:*decision,policy:self.policy(policy)},
            ReplayOp::ThoughtWait{decision,duration,sampled}=>ReplayOp::ThoughtWait{decision:*decision,duration:*duration,sampled:*sampled},
            ReplayOp::Intent{decision,duration,write,sampled}=>ReplayOp::Intent{decision:*decision,duration:*duration,write:*write,sampled:*sampled},
            ReplayOp::Proposal{action,drive,elapsed,intervenes,sampled,behavior_intervention_logit}=>ReplayOp::Proposal{action:*action,drive:self.drive(drive),elapsed:*elapsed,intervenes:*intervenes,sampled:*sampled,behavior_intervention_logit:self.opt(behavior_intervention_logit)},
            ReplayOp::ActualOutput{decision,frame,elapsed,write,sampled}=>ReplayOp::ActualOutput{decision:*decision,frame:self.t(frame),elapsed:*elapsed,write:*write,sampled:*sampled},
        }
    }
    fn prediction(&self,p:&Prediction)->Prediction{
        Prediction{action:p.action,seq:p.seq,epoch:p.epoch,world:self.t(&p.world),goal:self.t(&p.goal),participant:self.t(&p.participant),natural_risk:self.t(&p.natural_risk),action_risk:self.t(&p.action_risk),
            external:self.t(&p.external),selected_external:self.t(&p.selected_external),intervenes:p.intervenes,forecast_state:self.t(&p.forecast_state),motor_intent:self.t(&p.motor_intent),drive_slots:p.drive_slots,drive_pair_offset:p.drive_pair_offset}
    }
    fn receipt(r:&OutcomeReceipt)->OutcomeReceipt{OutcomeReceipt{decision_id:r.decision_id,event_seq:r.event_seq,actual_loss:r.actual_loss}}
    fn outcome(&self,o:&ActualOutcome)->ActualOutcome{
        ActualOutcome{extent:o.extent.clone(),echo_cv_protocol:o.echo_cv_protocol,action:o.action,event_seq:o.event_seq,loss:o.loss,physical_policy_loss:o.physical_policy_loss,correction:o.correction,task_source:o.task_source,
            credit_receipts:o.credit_receipts.iter().map(Self::receipt).collect(),prediction_receipt:Self::receipt(&o.prediction_receipt),epoch:o.epoch,baseline:o.baseline,baseline_count:o.baseline_count,
            observed:self.opt(&o.observed),matched_complete_prediction:o.matched_complete_prediction,natural_retention_fact:o.natural_retention_fact,
            continuation_risk_receipts:o.continuation_risk_receipts.iter().map(Self::receipt).collect(),risk_slot_bound:o.risk_slot_bound,sequential_risk:o.sequential_risk,terminal_preference_receipts:o.terminal_preference_receipts.clone()}
    }
    fn trace(&self,m:&ObservationTrace)->ObservationTrace{
        ObservationTrace{info_before:self.opt(&m.info_before),info_after:self.opt(&m.info_after),info_seen:m.info_seen.clone(),info_gain_sum:m.info_gain_sum,info_count:m.info_count,info_weight:m.info_weight,
            acquisition_coefficient:m.acquisition_coefficient,acquisition_service:m.acquisition_service,expression_gain:m.expression_gain,decision:m.decision,source:m.source,prediction_seq:m.prediction_seq,measured_seq:m.measured_seq,
            epoch:m.epoch,prediction_epoch:m.prediction_epoch,predicted:self.t(&m.predicted),actual:self.t(&m.actual),valid:self.t(&m.valid),received:self.t(&m.received),post_prediction:self.t(&m.post_prediction),
            originating_forecast:m.originating_forecast.as_ref().map(|(id,seq,p)|(*id,*seq,self.t(p)))}
    }
    fn session(&mut self,s:&Session,replay_only:bool)->Session{
        // Model parameter handles remain the same shared actual storage.
        let model=Model{parameters:s.model.parameters.iter().map(|(n,t)|(n.clone(),t.shallow_clone())).collect(),residual_strength:s.model.residual_strength,operator_version:s.model.operator_version};
        // Replay-only excludes the live device carrier/archive and scratch
        // proposal predictions; actual selected representations, origin
        // seeds, masks, teacher proof, receipts and score facts remain in
        // the immutable actual replay tape and outcome records.
        let sources=if replay_only{BTreeMap::new()}else{s.sources.iter().map(|(&id,v)|(id,self.source(v))).collect()};
        Session{model,working:self.t(&s.working),persistent:self.t(&s.persistent),clocks:s.clocks,sources,looking:None,proposal:None,committed:None,flight:None,
            sent:if replay_only{Vec::new()}else{s.sent.iter().map(|x|Sent{action:x.action,offset:x.offset,version:x.version,carrier:self.t(&x.carrier)}).collect()},port:s.port.snapshot(),
            actuals:s.actuals.iter().map(|(&id,a)|(id,Actual{first_seq:a.first_seq,last_seq:a.last_seq,credit_end:a.credit_end,nonintervention:a.nonintervention,complete:a.complete,ended:a.ended,interrupted:a.interrupted})).collect(),
            predictions:if replay_only{BTreeMap::new()}else{s.predictions.iter().map(|(&id,p)|(id,self.prediction(p))).collect()},
            origins:if replay_only{BTreeMap::new()}else{s.origins.iter().map(|(&id,o)|(id,self.origin(o))).collect()},
            credits:s.credits.iter().map(|c|DecisionCredit{decision_id:c.decision_id,event_seq:c.event_seq,log_prob:self.t(&c.log_prob)}).collect(),credit_epoch:s.credit_epoch.clone(),
            outcomes:s.outcomes.iter().map(|o|self.outcome(o)).collect(),historical_loss_sum:s.historical_loss_sum,historical_loss_count:s.historical_loss_count,historical_physical_policy_loss_sum:s.historical_physical_policy_loss_sum,historical_physical_policy_loss_count:s.historical_physical_policy_loss_count,
            measurements:s.measurements.iter().map(|m|self.trace(m)).collect(),pending_information_credit:Vec::new(),pending_expression_credit:Vec::new(),learned_outcomes:s.learned_outcomes.clone(),
            events:if replay_only{Vec::new()}else{s.events.clone()},deferred_enabled:s.deferred_enabled,deferred:Vec::new(),hashed_events:if replay_only{0}else{s.hashed_events},
            next_id:s.next_id,epoch:s.epoch,next_input_pair:s.next_input_pair,information_codec_version:s.information_codec_version,event_base:s.event_base,history_sha256:s.history_sha256.clone(),closed_actual_ids:s.closed_actual_ids.clone(),port_open:false,
            sent_base:s.sent_base,retired_ack_sha256:s.retired_ack_sha256.clone(),device_service_sha:s.device_service_sha.clone(),causal_event_frontier:s.causal_event_frontier,
            terminal:None,trial_start:None,trial_correction:s.trial_correction,risk_slot_bound:s.risk_slot_bound,trial_output_origin:s.trial_output_origin,terminal_preference_anchors:s.terminal_preference_anchors.clone(),
            task_input:s.task_input,task_input_received:s.task_input_received,correction_feedback_source:s.correction_feedback_source,correction_feedback_received:s.correction_feedback_received,
            motor_cv_scope:s.motor_cv_scope,motor_cv_registered:s.motor_cv_registered.clone(),
            replay_initial_working:self.t(&s.replay_initial_working),replay_initial_persistent:self.t(&s.replay_initial_persistent),replay_ops:s.replay_ops.iter().map(|op|self.replay(op)).collect()}
    }
}
impl Session {
    pub(super) fn require_closed_fact_storage(&self)->R<()>{
        if self.looking.is_some()||self.proposal.is_some()||self.committed.is_some()||self.flight.is_some()||self.port_open||self.port.finish().is_err()||self.terminal.is_some()||self.trial_start.is_some()||
            !self.pending_information_credit.is_empty()||!self.pending_expression_credit.is_empty()||!self.deferred.is_empty()||self.hashed_events!=self.events.len()||
            self.actuals.keys().any(|id|!self.closed_actual_ids.contains(id)){
            return Err("actual factual staging requires genuinely closed, settled and materialized history".into())
        }Ok(())
    }
    /// Retain the complete actual closed history in host storage. Shared
    /// parameter tensors remain in their sole original model allocation.
    pub fn stage_actual_facts_host(&mut self)->R<()>{self.stage_actual_facts_device(Device::Cpu)}
    pub fn activate_actual_facts_device(&mut self)->R<()>{let device=self.model.parameters.values().next().ok_or("shared model allocation missing")?.device();self.stage_actual_facts_device(device)}
    pub fn stage_actual_facts_device(&mut self,device:Device)->R<()>{
        self.require_closed_fact_storage()?;
        if self.working.device()==device&&self.persistent.device()==device{return Ok(())}
        let replacement=FactStorage::new(device).session(self,false);
        *self=replacement;Ok(())
    }
    /// Reversible full real-tile storage. Commit only after all immutable
    /// original rows have been transferred and reconstructed successfully.
    pub fn stage_actual_facts_tile(rows:&mut[Session],device:Device)->R<()>{
        let replacement={let old=rows.iter().collect::<Vec<_>>();FactStorage::packed_sessions(&old,device,false)?};
        for (row,new) in rows.iter_mut().zip(replacement){*row=new}
        Ok(())
    }
    /// Materialize independent replay-only row views using packed factual storage.
    pub fn materialize_actual_replay_tile(rows:&[&Session],device:Device)->R<Vec<Session>>{
        FactStorage::packed_sessions(rows,device,true)
    }
    /// Independently materialize the same factual replay tape as GPU operands
    /// for one tile. Never run real native actions on this scratch view.
    pub fn materialize_actual_replay(&self,device:Device)->R<Session>{
        self.require_closed_fact_storage()?;
        Ok(FactStorage::new(device).session(self,true))
    }
}

// Shadow candidate: host-only packing can run on one worker while the
// main CUDA thread replays the preceding immutable factual tile.
// This does not issue CUDA work from the worker (tch 0.26 stream/event
// ownership has not been established), and never moves model parameters.
type FactSlabKey=(usize,u64,usize,String);
fn fact_row_keys(rows:&[&Session])->Vec<FactSlabKey>{
    rows.iter().map(|r|(*r as *const Session as usize,r.epoch,r.replay_ops.len(),r.history_sha256.clone())).collect()
}
struct HostFactSlab { values:Tensor, spans:Vec<(usize,i64,i64)> }
struct HostReplayPacking {
    keys:Vec<FactSlabKey>,
    source:Vec<Tensor>,
    slabs:Vec<HostFactSlab>,
    bytes:usize,
}
impl HostReplayPacking {
    fn collect(rows:&[&Session])->R<(Vec<FactSlabKey>,Vec<Tensor>,usize)>{
        let mut collect=FactStorage::new(Device::Cpu);
        *collect.pass.get_mut()=TensorPass::Collect(Vec::new());
        for row in rows{
            row.require_closed_fact_storage()?;
            drop(collect.session(row,true));
        }
        let source=match std::mem::replace(collect.pass.get_mut(),TensorPass::Direct){
            TensorPass::Collect(v)=>v,_=>return Err("missing replay-only host collection pass".into())
        };
        let mut bytes=0usize;
        for t in &source{
            if t.device()!=Device::Cpu{return Err("CPU pack worker requires closed facts already on host".into())}
            bytes=bytes.checked_add(t.numel().checked_mul(t.kind().elt_size_in_bytes()).ok_or("host fact bytes overflow")?).ok_or("host fact bytes overflow")?;
        }
        Ok((fact_row_keys(rows),source,bytes))
    }
    fn pack(keys:Vec<FactSlabKey>,source:Vec<Tensor>,bytes:usize)->R<Self>{
        const LIMIT:usize=64*1024*1024;
        // Real detached CPU Tensor handles only. Session, Model, Arc<RefCell>,
        // optimizer, event tape mutation and CUDA are never passed to worker.
        tch::no_grad(||->R<Self>{
            let mut groups:Vec<(Kind,Vec<usize>)>=Vec::new();
            for (i,t) in source.iter().enumerate(){
                if t.numel()==0{continue}
                if let Some(j)=groups.iter().position(|(k,_)|*k==t.kind()){groups[j].1.push(i)}else{groups.push((t.kind(),vec![i]))}
            }
            let mut slabs=Vec::new();
            for (kind,indices) in groups{
                let mut start=0;
                while start<indices.len(){
                    let mut end=start;let mut total=0usize;
                    while end<indices.len(){
                        let b=source[indices[end]].numel().checked_mul(kind.elt_size_in_bytes()).ok_or("host fact bytes overflow")?;
                        if end>start&&total.saturating_add(b)>LIMIT{break}
                        total=total.checked_add(b).ok_or("host fact bytes overflow")?;end+=1;
                    }
                    let ix=&indices[start..end];let mut spans=Vec::with_capacity(ix.len());let mut offset=0_i64;
                    let flat=ix.iter().map(|&i|source[i].f_reshape([-1]).map_err(|e|e.to_string())).collect::<R<Vec<_>>>()?;
                    for &i in ix{
                        let n=i64::try_from(source[i].numel()).map_err(|_|"host fact span overflow")?;
                        spans.push((i,offset,n));offset=offset.checked_add(n).ok_or("host fact span overflow")?;
                    }
                    let values=if flat.len()==1{flat[0].shallow_clone()}else{Tensor::f_cat(&flat,0).map_err(|e|e.to_string())?};
                    if values.numel() as i64!=offset{return Err("host fact span accounting mismatch".into())}
                    slabs.push(HostFactSlab{values,spans});start=end;
                }
            }
            Ok(Self{keys,source,slabs,bytes})
        })
    }
    fn materialize(&self,rows:&[&Session],device:Device)->R<Vec<Session>>{
        if self.keys!=fact_row_keys(rows){return Err("host replay cache is from a different actual closed history".into())}
        for r in rows{r.require_closed_fact_storage()?}
        let mut outputs:Vec<Option<Tensor>>=(0..self.source.len()).map(|_|None).collect();
        for (i,t) in self.source.iter().enumerate(){
            if t.numel()==0{outputs[i]=Some(Tensor::f_empty(t.size(),(t.kind(),device)).map_err(|e|e.to_string())?)}
        }
        // Synchronous materialization on caller's CUDA stream, once per slab.
        // CUDA tensor slices are disjoint exact logical views of immutable facts.
        for slab in &self.slabs{
            let dst=slab.values.f_to_device(device).map_err(|e|e.to_string())?;
            for &(i,offset,n) in &slab.spans{
                if outputs[i].is_some(){return Err("host replay duplicate tensor span".into())}
                outputs[i]=Some(dst.f_narrow(0,offset,n).map_err(|e|e.to_string())?.f_reshape(self.source[i].size()).map_err(|e|e.to_string())?);
            }
        }
        let mut restore=FactStorage::new(device);
        *restore.pass.get_mut()=TensorPass::Restore{inputs:self.source.iter().map(Tensor::shallow_clone).collect(),outputs,next:0,mismatch:false};
        let result=rows.iter().map(|r|restore.session(r,true)).collect::<Vec<_>>();
        match restore.pass.get_mut(){
            TensorPass::Restore{inputs,outputs,next,mismatch} if !*mismatch&&*next==inputs.len()&&outputs.iter().all(Option::is_none)=>Ok(result),
            _=>Err("host replay cache traversal mismatch; original facts unchanged".into())
        }
    }
}
struct PendingHostReplay { key:(usize,usize),bytes:usize,worker: std::thread::JoinHandle<R<HostReplayPacking>> }
/// One immutable actual learning-window cache; caller explicitly drops it
/// before the next external behavior/optimizer epoch. Cache keys are active
/// row index intervals, not task IDs, predictions, or source content guesses.
pub(super) struct ReplayFactPipeline {
    cache:BTreeMap<(usize,usize),HostReplayPacking>,
    lru:std::collections::VecDeque<(usize,usize)>,
    pending:Option<PendingHostReplay>,
    limit:usize, bytes:usize,
    pub cached_hits:usize,pub worker_builds:usize,pub synchronous_builds:usize,
}
impl ReplayFactPipeline {
    pub(super) fn new(limit:usize)->Self{Self{cache:BTreeMap::new(),lru:std::collections::VecDeque::new(),pending:None,limit,bytes:0,cached_hits:0,worker_builds:0,synchronous_builds:0}}
    fn evict_for(&mut self,n:usize){
        while self.bytes.saturating_add(n)>self.limit&&!self.lru.is_empty(){
            if let Some(old)=self.lru.pop_front(){if let Some(x)=self.cache.remove(&old){self.bytes=self.bytes.saturating_sub(x.bytes);}}
        }
    }
    fn touch(&mut self,k:(usize,usize)){self.lru.retain(|old|*old!=k);self.lru.push_back(k);}
    fn finish_pending(&mut self)->R<Option<((usize,usize),HostReplayPacking)>>{
        let Some(p)=self.pending.take()else{return Ok(None)};
        let packed=p.worker.join().map_err(|_|"host factual pack worker panicked")??;
        if packed.bytes!=p.bytes{return Err("host factual pack worker byte accounting mismatch".into())}
        Ok(Some((p.key,packed)))
    }
    fn retain(&mut self,k:(usize,usize),packed:HostReplayPacking){
        if packed.bytes>self.limit{return}
        self.evict_for(packed.bytes);
        if let Some(old)=self.cache.insert(k,packed){self.bytes=self.bytes.saturating_sub(old.bytes)}
        self.bytes+=self.cache[&k].bytes;self.touch(k);
    }
    /// Start one CPU packing operation ahead of native work. Rows are
    /// already actual closed factual storage; no model forward runs here.
    pub(super) fn prefetch(&mut self,key:(usize,usize),rows:&[&Session])->R<()>{
        if self.cache.contains_key(&key)||self.pending.as_ref().is_some_and(|p|p.key==key){return Ok(())}
        if self.pending.is_some(){return Err("host fact double buffer already has pending tile".into())}
        let (keys,source,bytes)=HostReplayPacking::collect(rows)?;
        self.evict_for(bytes);
        let worker=std::thread::spawn(move||HostReplayPacking::pack(keys,source,bytes));
        self.pending=Some(PendingHostReplay{key,bytes,worker});self.worker_builds+=1;Ok(())
    }
    pub(super) fn materialize(&mut self,key:(usize,usize),rows:&[&Session],device:Device)->R<Vec<Session>>{
        if let Some(c)=self.cache.get(&key){
            let r=c.materialize(rows,device)?;self.cached_hits+=1;self.touch(key);return Ok(r)
        }
        if let Some((k,p))=self.finish_pending()?{
            if k==key{let r=p.materialize(rows,device)?;self.retain(k,p);return Ok(r)}
            self.retain(k,p);
        }
        let (keys,source,bytes)=HostReplayPacking::collect(rows)?;
        self.evict_for(bytes);self.synchronous_builds+=1;
        let packed=HostReplayPacking::pack(keys,source,bytes)?;
        let r=packed.materialize(rows,device)?;self.retain(key,packed);Ok(r)
    }
    /// Explicit phase closure: there must be no unused worker referring
    /// to an actual window after the caller replaces its history.
    pub(super) fn flush(&mut self)->R<()> {
        if let Some((k,p))=self.finish_pending()?{self.retain(k,p)}
        Ok(())
    }
    pub(super) fn cached_bytes(&self)->usize{self.bytes}
}
impl Drop for ReplayFactPipeline {
    fn drop(&mut self){if let Some(p)=self.pending.take(){let _=p.worker.join();}}
}
