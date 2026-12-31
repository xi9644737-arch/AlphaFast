"""Single unified post-25 mathematical/physical check on frozen actual 09e.
No training or checkpoint mutation. Forced physical choices CHECK feasibility
only, never count as learned capacity. Actual stochastic acquisition checked
separately. The whole rewrite precedes this single validation pass."""
import argparse,hashlib,json,math,time
from pathlib import Path
import torch
import physical_prefix_codec as wire
from alpha import rank_one_j_flow,j_matrix_flow,matrix_ball_margin
from developmental_curriculum import restore_course
from native_runtime import PRIVATE,respond,autonomous_episode
from evidence_relation import PhysicalObservationPacket
from action_coordinate_correction import MultimodeGradientOptimizer
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main(a):
    torch.manual_seed(214825);torch.set_num_threads(1);start=time.perf_counter()
    original=[PRIVATE/'model.pt',PRIVATE/'optimizer.pt',*[a.resume/n for n in ('curriculum_state.pt','curriculum_initial.pt','curriculum_optimizer.pt')]]
    previous=[sha(p) for p in original];m,h,opt=restore_course(a)
    res=dict(seed=214825,shape=list(h.shape),parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),codec_version=wire.VERSION,codec_sha=wire.TABLE_SHA,migration=m.physical_migration)
    # Exhaustive scalar-index inverse; check every literal and complete escaped code.
    res['all_scalar_indices_inverse']=all(wire.expand_index(wire.scalar_index(cp))==cp for cp in range(0x110000) if not 0xD800<=cp<=0xDFFF)
    # Complete end-to-end codec on all scalars in independently delimited chunks.
    total=0
    for first in range(0,0x110000,4096):
        raw=''.join(chr(i) for i in range(first,min(0x110000,first+4096)) if not 0xD800<=i<=0xDFFF)
        if wire.decode_bits(wire.encode_bits(raw))!=raw:raise AssertionError('codec inverse')
        total+=len(raw)
    res['all_legal_scalar_roundtrip_count']=total
    for text in ('','你好','𠀀🌙\0Rust fn main() { println!("ok"); }','白纸和黑板'):
        bits=wire.drive_packet(text,h);out,end,valid,_=wire.transduce(bits)
        assert out==text and end and valid
    res['wire_roundtrip']=True
    packet=wire.drive_packet('你好',h);bad=packet.clone();bad[-2,25:]=True
    res['invalid_tail_flagged']=not wire.transduce(bad)[2]
    res['capacity_truncation_flagged']=not wire.transduce(packet[:-1])[1]
    values,lengths,mask=wire.packet(['你','你好','𠀀'],h);res['tail_mask']=bool((values[~mask]==0).all()) and bool((~mask).any())
    u=torch.ones((1,24),device=h.device,dtype=h.dtype)*.387
    a1=m.with_observation_phase(h,u);a2=m.with_observation_phase(h,u+2*math.pi)
    res['periodic_state_error']=float((a1-a2).abs().max())
    res['periodic_feature_error']=float((m.tensor_features(a1)-m.tensor_features(a2)).abs().max())
    h0=m.with_observation_phase(h,u)
    values,lengths,mask=wire.packet(['你好𠀀'],h)
    source=PhysicalObservationPacket(values,lengths,mask)
    center=torch.zeros(1,device=h.device,dtype=torch.long);active=torch.ones(1,device=h.device,dtype=torch.bool)
    # With tail mask, each physically complete frame has two-phase linear recovery.
    full=wire.packet(['𠀀𠀁'],h)[0][:,:1];src=PhysicalObservationPacket(full,torch.ones_like(center))
    f1=src.acquire(center,center,center+2,active,u).mean
    f2=src.acquire(center,center,center+2,active,u+math.pi/2).mean
    res['two_phase_recovery_error']=float((f1+f2-full[:,0]).abs().max())
    # Full domain and independent exponential equality, including noncommuting fields.
    X=torch.randn(1,5,4,device=h.device,dtype=torch.float64)*.08;g=torch.randn(1,5,device=h.device,dtype=torch.float64)*.2
    bb=torch.nn.functional.normalize(torch.randn(1,4,device=h.device,dtype=torch.float64),dim=-1)
    Y=rank_one_j_flow(X,g,bb);Yref=j_matrix_flow(X,g[:,:,None]*bb[:,None,:],1.)
    res['rank_one_J_error']=float((Y-Yref).abs().max())
    res['matrix_ball_margin']=float(matrix_ball_margin(Y).min())
    g2=torch.randn_like(g)*.24;b2=torch.nn.functional.normalize(torch.randn_like(bb),dim=-1)
    res['ordered_noncommutation']=float((rank_one_j_flow(Y,g2,b2)-rank_one_j_flow(rank_one_j_flow(X,g2,b2),g,bb)).norm())
    res['zero_internal_time_error']=float((m.think(h,0.)-h).abs().max())
    # Actual independent brain receipt, no durable write required.
    o1=src.acquire(center,center,center+2,active,u).mean
    o2=-o1
    s1,g1,e1=m.observation_write(h,o1,replay_write=False);s2,g2,e2=m.observation_write(h,o2,replay_write=False)
    res['durable_zero_write_error']=float((s1[:,120:]-h[:,120:]).abs().max())
    res['transient_measurement_distinction']=float((e1['evaluated_state'][:,120:]-e2['evaluated_state'][:,120:]).norm())
    hp=h.clone();hp[:,:120]=hp[:,:120]+.1
    p1=m.couple_brain(h,0.,time_scale=.25)[0];p2=m.couple_brain(hp,0.,time_scale=.25)[0]
    res['zero_gate_private_eye_error']=float((p1[:,120:]-p2[:,120:]).abs().max())
    # One measured proof path (not autonomous ability), permitting read/revisit/stop.
    demo=[dict(mode=0,center=0,width=0,precision=2,stay=0),dict(mode=0,center=0,width=0,precision=2,stay=0),dict(mode=2)]
    ep=m.adaptive_observe(h,source,lengths,demonstration=demo,budget=3)
    res['explicit_revisit_possible']=bool(ep['finished'][0]) and int(ep['visits'][0,0])==2
    acq=m.verified_acquisition_loss(h,ep,values,lengths)
    res['actual_observed_measurements']=int(acq['observed'])
    ez=m.adaptive_observe(h,source,lengths,demonstration=[dict(mode=2)],budget=1)
    z=m.verified_acquisition_loss(h,ez,values,lengths)
    res['zero_read_conditional_loss']=float(z['loss'].detach())
    res['zero_read_evidence_count']=int(z['observed'])
    res['zero_read_no_hidden_values']=bool(torch.equal(ez['state'],h))
    # Predicting next feedback and language motor use can reach shared native parameters.
    intent=m.form_expression_intent(ep['state'])[0]
    motor=m.motor_signal(intent,5);motor2=m.motor_signal(intent,9)
    res['same_intent_capacity_prefix_error']=float((motor-motor2[:,:5]).abs().max())
    demo_loss=m.expression_demonstration_loss(ep['state'],'你好',intent=intent)
    loss=demo_loss+acq['loss']
    grad=torch.autograd.grad(loss,(m.tensor_target,m.tensor_eye_input,m.brain_motor),allow_unused=True)
    res['joint_gradients']=[float(v.norm()) if v is not None else 0. for v in grad]
    res['joint_gradient_finite']=all(v is not None and bool(v.isfinite().all()) for v in grad)
    c=m.expression_candidate(ep['state'],4)
    res['risk_difference_bound']=float(c['natural_risk']-c['action_risk'])<=float(c['natural_risk'])+1e-6
    plan=m.plan_expression(ep['state'],max_actions=4,compute_limit=2)
    if not plan['interrupted']:
        fb=m.receive_actual_feedback(plan,'我听到了。',budget=4)
        res['feedback_in_actual_state_path']=bool(torch.isfinite(fb['state']).all())
    else:res['feedback_in_actual_state_path']='not attempted: interrupted'
    try:m.intent_potential_loss(h,intent,verified_demonstration_loss=0.);res['teacher_intention_label_disabled']=False
    except RuntimeError:res['teacher_intention_label_disabled']=True
    with torch.no_grad():
        # Actual new autonomous opportunities, not labeled as mechanism demonstrations.
        test=['竹林','桥下','桃花','你好，朋友','我不需要帮忙。','请念江。','今天下雨','我去休息','书在桌上','圆形','小溪','白云']
        results=[];episodes=[]
        for t in test:
            e=m.observe_text(h,[t],sample=False,budget=6);episodes.append(e)
            p=m.plan_expression(e['state'],max_actions=4,compute_limit=2) if bool(e['finished'][0]) else None
            results.append(dict(input=t,observed=int((e['visits']>0).sum()),finished=bool(e['finished'][0]),actual=p['text'] if p else None))
        res['autonomous_new_results']=results
        res['autonomous_received_sources']=m.evidence_support(episodes)
    res['checkpoint_bytes_unchanged']=[sha(p) for p in original]==previous
    res['seconds']=time.perf_counter()-start
    res['mechanism_pass']=all([res['all_scalar_indices_inverse'],res['all_legal_scalar_roundtrip_count']==0x110000-0x800,res['wire_roundtrip'],res['invalid_tail_flagged'],res['capacity_truncation_flagged'],res['tail_mask'],res['periodic_state_error']<1e-5,res['periodic_feature_error']<1e-5,res['two_phase_recovery_error']<1e-5,res['rank_one_J_error']<1e-9,res['matrix_ball_margin']>0,res['ordered_noncommutation']>1e-6,res['zero_internal_time_error']==0,res['durable_zero_write_error']==0,res['transient_measurement_distinction']>1e-8,res['zero_gate_private_eye_error']<1e-6,res['explicit_revisit_possible'],res['actual_observed_measurements']>0,res['zero_read_conditional_loss']==0,res['zero_read_no_hidden_values'],res['joint_gradient_finite'],res['same_intent_capacity_prefix_error']<1e-5,res['teacher_intention_label_disabled'],res['checkpoint_bytes_unchanged']])
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'mechanism.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(res,ensure_ascii=False,indent=2),flush=True)
    if not res['mechanism_pass']:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',required=True,type=Path);p.add_argument('--out',required=True,type=Path);main(p.parse_args())
