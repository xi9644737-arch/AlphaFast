"""One unified mechanism check for actual 26/27 implementation, frozen 09f.
It verifies physical source reversibility, true control dependencies and actual
conditional replay, NEVER counts mechanism demonstrations as learned ability."""
import argparse,hashlib,json,math,time
from pathlib import Path
import torch
import physical_relation_codec as physical
from alpha import rank_one_j_endpoint,rational_open_flow,endpoint_boost_coordinate,bounded_relation_endpoint,matrix_ball_margin,mv,innovation_residual
from developmental_curriculum import restore_course
from native_runtime import PRIVATE
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main(a):
    torch.manual_seed(214827);torch.set_num_threads(1);start=time.perf_counter()
    files=[PRIVATE/'model.pt',PRIVATE/'optimizer.pt',*[a.resume/n for n in ('curriculum_state.pt','curriculum_initial.pt','curriculum_optimizer.pt')]]
    hashes=[digest(f) for f in files];m,h,opt=restore_course(a);codec=m.physical_codec
    out=dict(seed=214827,model_shape=list(h.shape),parameters=sum(x.numel() for x in m.parameters()),trainable=sum(x.numel() for x in m.parameters() if x.requires_grad),codec=physical.VERSION,migration=m.physical_migration)
    with torch.no_grad():
        old_d=codec.eta_d.clone();old_c=codec.eta_c.clone()
        # Identity and nontrivial shared reversible parameters, all raw byte
        # values and actual diverse finite source formats.
        sources=['Alpha 你好𠀀🌙\0 Rust fn main() {}',bytes(range(256)),torch.tensor([1.5,-2.25,0.],dtype=torch.float32),torch.arange(18,dtype=torch.uint8).reshape(3,3,2),torch.tensor([0,-32768,32767],dtype=torch.int16)]
        maxamp=0.;verified=0
        for epoch in range(2):
            if epoch:codec.eta_d.copy_(torch.randn_like(old_d)*2);codec.eta_c.copy_(torch.tensor([.3,-.4,.8,.2],device=h.device))
            for s in sources:
                wave=codec.packet(s);rest=codec.decode(wave['values'],wave['length'],wave['meta'])
                assert torch.equal(s,rest) if torch.is_tensor(s) else s==rest
                verified+=1;maxamp=max(maxamp,float(wave['values'].abs().max()))
        out['cross_source_roundtrips']=verified;out['hardware_amplitude_max']=maxamp
        z,_=physical.source_pack(bytes(range(256)),h.device);out['lift_bijective']=bool(torch.equal(codec.lift(codec.lift(z),inverse=True),z))
        # A whole source is physically restored under actual bounded noise.
        wave=codec.packet('文字🙂');noise=torch.randn_like(wave['values']).reshape(-1,2)
        noise=noise/noise.norm(dim=1,keepdim=True).clamp_min(1e-8)*.18
        noisy=wave['values']+noise.flatten()
        # Physical quantizer saturation cannot count as bounded-error test.
        # Scale injected noise to the real available device margin.
        available=(1-wave['values'].abs()).clamp_min(0)
        factor=torch.minimum(torch.ones_like(available),available/noise.flatten().abs().clamp_min(1e-12)).min()
        noisy=wave['values']+noise.flatten()*factor*.99
        out['bounded_noise_inverse']=codec.decode(noisy,wave['length'],wave['meta'])=='文字🙂'
        out['actual_test_noise_norm_max']=float((noisy-wave['values']).reshape(-1,2).norm(dim=-1).max())
        codec.eta_d.copy_(old_d);codec.eta_c.copy_(old_c)
    # Actual reversible scalar source via UTF8, use all legal scalar bytes
    # in chunks independent of training. Decode is a mechanical operation.
    count=0
    with torch.no_grad():
        for first in range(0,0x110000,65536):
            s=''.join(chr(i) for i in range(first,min(0x110000,first+65536)) if not 0xD800<=i<=0xDFFF)
            w=codec.packet(s);assert codec.decode(w['values'],w['length'],w['meta'])==s;count+=len(s)
    out['all_legal_scalars_roundtrip']=count
    empty_wave=dict(values=h.new_zeros(0),length=0,ended=True,meta={'format':'utf8'},version=int(codec.version_counter))
    out['format_empty_decode']=codec.transduce(empty_wave)[0]==''
    wave=codec.packet('你好');bad=dict(wave,length=wave['length']-1);out['partial_boundary_invalid']=not codec.transduce(bad)[2]
    out['resource_truncation_invalid']=not codec.transduce(dict(wave,ended=False))[2]
    vals,lens,mask=codec.field(['a','大'],h);out['physical_pair_count']=[int(x) for x in lens];out['unused_lanes_masked']=bool((vals[~mask]==0).all())
    # Actual prefix position and pair count are independent from the device
    # packing width. Phase is the eye's coordinate, not fixed by encoding.
    src=m.physical_source_packet(['猫'],h);n=int(src.lengths[0]);i=torch.zeros(1,device=h.device,dtype=torch.long)
    a1=h.new_full((1,24),.381);one=src.acquire(i,i,i+2,torch.ones_like(i,dtype=torch.bool),a1).mean
    b1=src.acquire(i,i,i+2,torch.ones_like(i,dtype=torch.bool),a1+math.pi/2).mean
    out['two_phase_recovery_error']=float((one+b1-src._values[:,0]).abs().max())
    # Old mathematical endpoint construction (valid domain).
    X=torch.randn(1,5,4,device=h.device,dtype=torch.float64)*.08
    d=torch.randn(1,4,device=h.device,dtype=torch.float64);d=d/d.norm(dim=-1,keepdim=True)
    t=torch.randn(1,5,device=h.device,dtype=torch.float64)*.25;rate=X.new_tensor([[.3]])
    q=mv(X,d);r=innovation_residual(q,t-q,.5);y=bounded_relation_endpoint(q,-torch.expm1(-rate.abs())*r)
    new=rank_one_j_endpoint(X,t,d,rate,.5);ref=rational_open_flow(X,endpoint_boost_coordinate(q,y),d)
    out['old_endpoint_equivalence_error']=float((new-ref).abs().max());out['endpoint_error']=float((mv(new,d)-y).abs().max());out['matrix_margin']=float(matrix_ball_margin(new).min())
    out['zero_internal_time_error']=float((m.think(h,0.)-h).abs().max())
    # Two real selected observations, no forced write; condition and replay
    # from same true beginning (actual physical actions only for audit).
    e=m.adaptive_observe(h,src,src.lengths,budget=3,demonstration=[dict(mode=0,center=0,width=0,precision=2,stay=0),dict(mode=0,center=min(1,n-1),width=0,precision=2,stay=0),dict(mode=2)])
    replay=m.replay_actual_episode(e)
    out['working_replay_error']=float((replay['state']-e['state']).abs().max())
    out['persistent_replay_error']=float((replay['persistent_state']-e['persistent_state']).abs().max())
    x1,g1,r1=m.observation_write(h,one,transfer=.8,replay_write=False,duration=.25)
    x2,g2,r2=m.observation_write(h,-one,transfer=.8,replay_write=False,duration=.25)
    out['zero_write_error']=float((x1[:,120:]-h[:,120:]).abs().max())
    out['temporary_difference']=float((r1['evaluated_state'][:,120:]-r2['evaluated_state'][:,120:]).norm())
    hp=h.clone();hp[:,:120]+=.05
    out['zero_transfer_no_eye_bypass']=float((m.couple_brain(h,0.,time_scale=.3)[0][:,120:]-m.couple_brain(hp,0.,time_scale=.3)[0][:,120:]).abs().max())
    zd=m.adaptive_observe(h,src,src.lengths,budget=1,demonstration=[dict(mode=2)])
    acq0=m.verified_acquisition_loss(h,zd,src._values,src.lengths)
    out['zero_read_loss']=float(acq0['loss'].detach())
    out['zero_read_counts']=int(acq0['observed'])
    # Actual mode outcome calibrates directly, and continuous carrier has
    # gradient from attained physical condition (not a fake eta_d VJP).
    acquisition=m.verified_acquisition_loss(h,e,src._values,src.lengths)
    qloss=m.observation_value_loss(e,task_loss=.8,physical_loss=.5)
    qgrad=torch.autograd.grad(qloss,m.observation_action.weight,retain_graph=True)[0]
    out['real_mode_value_gradient']=float(qgrad[:3].norm())
    loss=acquisition['loss']+m.expression_demonstration_loss(e['state'],'猫')
    grads=torch.autograd.grad(loss,(m.tensor_target,m.physical_codec.eta_c,m.brain_motor),allow_unused=True)
    out['joint_gradient_norms']=[float(g.norm()) if g is not None else 0 for g in grads]
    out['discrete_eta_d_not_fake_differentiated']=not m.physical_codec.eta_d.requires_grad
    candidate=m.expression_candidate(e['state'],2)
    gain=candidate['natural_risk']-candidate['action_risk']
    rg=torch.autograd.grad(gain.sum(),m.brain_motor,allow_unused=True)[0]
    out['actual_risk_waveform_gradient']=float(rg.norm()) if rg is not None else 0.
    # Manipulate learned risk readout in-memory solely to verify action
    # dependency and restore it immediately; never claim learned behavior.
    with torch.no_grad():
        old=m.brain_risk.clone();bias=m.brain_risk_bias.clone()
        action1=m.plan_expression(e['state'],max_actions=2,compute_limit=0)
        m.brain_risk.neg_();m.brain_risk_bias.neg_()
        action2=m.plan_expression(e['state'],max_actions=2,compute_limit=0)
        m.brain_risk.copy_(old);m.brain_risk_bias.copy_(bias)
    out['risk_changes_actual_decision']=(action1.get('score') is not None and action2.get('score') is not None and action1['intervened']!=action2['intervened'])
    out['risk_and_action_examples']=[{k:row.get(k) for k in ('score','intervened','transport_valid','stopped','interrupted')} for row in (action1,action2)]
    out['intent_independent_of_capacity']=float((m.motor_signal(candidate['intent'],2)-m.motor_signal(candidate['intent'],4)[:,:2]).abs().max())<1e-6
    # Real fresh autonomous evidence, not a pass-by-demonstration.
    actual=[]
    with torch.no_grad():
        for text in ('芒果','青山','矿石','我想喝水。','今天不必回复。','说声谢谢。','湖上有船','红花香','山里有树','猫在窗边','你好吗','下次再见'):
            ep=m.observe_text(h,[text],budget=6);plan=m.plan_expression(ep['state'],persistent=ep['persistent_state'],max_actions=3,compute_limit=3) if bool(ep['finished'][0]) else None
            actual.append(dict(question=text,observed=int((ep['visits']>0).sum()),answered=plan['text'] if plan is not None else '',valid=plan['transport_valid'] if plan is not None else False,finished=bool(ep['finished'][0])))
    out['autonomous_actual']=actual
    out['checkpoint_unchanged']=[digest(f) for f in files]==hashes
    out['seconds']=time.perf_counter()-start
    out['mechanism_pass']=all([verified==10,out['hardware_amplitude_max']<=1.00001,out['lift_bijective'],out['bounded_noise_inverse'],count==0x110000-0x800,out['format_empty_decode'],out['partial_boundary_invalid'],out['resource_truncation_invalid'],out['unused_lanes_masked'],out['two_phase_recovery_error']<2e-6,out['old_endpoint_equivalence_error']<1e-8,out['endpoint_error']<1e-8,out['matrix_margin']>0,out['zero_internal_time_error']==0,out['working_replay_error']<1e-5,out['persistent_replay_error']<1e-5,out['zero_write_error']==0,out['temporary_difference']>0,out['zero_transfer_no_eye_bypass']<1e-6,out['zero_read_loss']==0,out['zero_read_counts']==0,out['real_mode_value_gradient']>0,min(out['joint_gradient_norms'])>0,out['discrete_eta_d_not_fake_differentiated'],out['actual_risk_waveform_gradient']>0,out['risk_changes_actual_decision'],out['intent_independent_of_capacity'],out['checkpoint_unchanged']])
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'mechanism.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)
    if not out['mechanism_pass']:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
