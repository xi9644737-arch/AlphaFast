"""Offline structural contract, never a language lesson. Does not save/change weights."""
import argparse,json,hashlib,types,math
from pathlib import Path
import torch
from native_runtime import PRIVATE,express_from_state,respond
from developmental_curriculum import restore_course
from evidence_relation import PhysicalObservationPacket
from alpha import bounded_relation_endpoint
from intent_interaction_lesson import bounded_ridge

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(a):
    torch.manual_seed(a.seed);torch.set_num_threads(1)
    watch=[a.parent.parent/'model.pt',a.parent.parent/'optimizer.pt',a.resume/'curriculum_state.pt',a.resume/'curriculum_initial.pt',a.resume/'curriculum_optimizer.pt']
    before=[sha(p) for p in watch];m,h,opt=restore_course(a)
    # Contract checks use CPU to make differentiability/numerics reproducible.
    m=m.cpu();h=h.detach().cpu();res={'seed':a.seed,'state':list(h.shape),'checkpoint_hashes':before,
                                     'trainable':sum(p.numel() for p in m.parameters() if p.requires_grad)}
    def check(name,ok,value=None):
        if not bool(ok):raise AssertionError((name,value))
        res[name]=True if value is None else value
    check('tensor_shape',tuple(h.shape)==(1,480,2,2,2))
    def retired(*args,**kw):raise AssertionError('retired language search used')
    m.read=retired;m.choose_expression=retired;m.choose_expression_batch=retired
    original=h.clone()
    with torch.no_grad():
        delta=(m.think(h,0)-h).abs().max().item();check('zero_internal_time_error',delta<1e-6,delta)
        q=torch.zeros(2,3,requires_grad=True)
        initial=list(m.parameters())[0]
        signal=m.motor_target('A'+chr(0xd7ff)+chr(0xe000)+chr(0x10ffff),h)
        fixture=torch.cat((torch.ones(len(signal),1),signal),1)*2-1
        fixture=torch.cat((fixture,-torch.ones(1,22)),0)
        txt,stop,ok,_=m.transduce_motor(m.choose_motor_bits(fixture))
        check('codec_roundtrip',txt=='A'+chr(0xd7ff)+chr(0xe000)+chr(0x10ffff) and stop and ok)
        check('capacity_not_voluntary_stop',not m.transduce_motor(m.choose_motor_bits(fixture[:-1]))[1])
        bad=torch.ones(2,22);bad[-1,0]=-1
        check('invalid_wire_is_flagged',not m.transduce_motor(m.choose_motor_bits(bad))[2])
        # One physical measurement can change perspective, without a second input route.
        src=PhysicalObservationPacket(torch.randn(1,3,48),torch.tensor([3]))
        L=torch.tensor([1]);A=torch.tensor([True])
        p=src.acquire(L,L*0,L+1,A,torch.zeros(1,24));q=src.acquire(L,L*0,L+1,A,torch.full((1,24),torch.pi/2))
        check('phase_changes_actual_read',float((p.mean-q.mean).abs().max())>.001)
        e=m.receive_eye(h,p.mean);check('eye_only_brain_change',torch.equal(e[:,120:],h[:,120:]),float((e[:,120:]-h[:,120:]).abs().max()))
        st,g,ev=m.observation_write(h,p.mean)
        check('separate_received_error_surprise_exposure',ev['received'].shape==(1,48) and ev['exposure'].shape==(1,) and torch.isfinite(ev['surprise']).all())
        B=m.brain_write.bias.detach().clone();m.brain_write.bias.fill_(-100)
        z,_,msg=m.observation_write(h,p.mean);m.brain_write.bias.copy_(B)
        check('received_without_write',torch.equal(z[:,120:],h[:,120:]) and float(msg['received'].norm())>0)
        # At FIXED gate/brain even an arbitrary different eye is invisible
        # when nothing is transmitted. Movement due to internal dynamics is
        # not counted as information transfer.
        altered=e.clone();altered[:,:120]+=torch.randn_like(altered[:,:120])
        gate0=torch.zeros(1,48);a0=m.couple_brain(e,gate0)[0];b0=m.couple_brain(altered,gate0)[0]
        check('no_raw_eye_bypass',torch.equal(a0[:,120:],b0[:,120:]))
        # More discriminating: undo a change in transmitted channel space
        # exactly in the eye readout's nullspace while some gates stay open.
        vec=(altered[:,:120]-e[:,:120]).flatten(1).double()
        W=m.tensor_eye_output.reshape(48,-1).double()
        vec=vec-(vec@W.T)@torch.linalg.pinv(W@W.T)@W
        e2=e.clone();e2[:,:120]+=vec.reshape_as(e2[:,:120]).to(e2)
        gate1=gate0.clone();gate1[:,::2]=1
        aa=m.couple_brain(e,gate1)[0];bb=m.couple_brain(e2,gate1)[0]
        diff=float((aa[:,120:]-bb[:,120:]).abs().max());check('partial_gate_kernel_error',diff<1e-5,diff)
        lens=torch.tensor([3]);ep=m.adaptive_observe(h,src,lens,budget=3,demonstration=[dict(mode=0,center=1,width=0,precision=2,stay=0),dict(mode=0,center=1,width=0,precision=2,stay=0),dict(mode=2)])
        check('can_revisit_skip_and_stop',ep['visits'].tolist()==[[0,2,0]] and bool(ep['finished'][0]))
        # This probe forces only clock hardware for validation, never a training rule.
        bias=m.brain_continue.bias.clone();m.brain_continue.bias.fill_(40.)
        old=m.motor_signal;m.motor_signal=retired
        plan=m.plan_expression(h,max_actions=4,compute_limit=2)
        m.motor_signal=old;m.brain_continue.bias.copy_(bias)
        check('silent_computation_without_articulation',plan['thoughts']==2 and plan['interrupted'] and not plan['stopped'])
        c1=m.expression_candidate(h,5);c2=m.expression_candidate(h,11)
        check('intent_independent_of_mouth_capacity',torch.equal(c1['intent'],c2['intent']))
        check('prefix_independent_of_buffer_size',(c1['signal']-c2['signal'][:5]).abs().max()<1e-5)
        check('causal_gain_bounded_by_natural_risk',0<=float(c1['action_risk'])<=1 and float(c1['natural_risk']-c1['action_risk'])<=float(c1['natural_risk']))
        plan=m.plan_expression(h,max_actions=4,compute_limit=4)
        check('commit_only_actual_branch',torch.equal(m.execute_plan_state(h,plan),plan['_state']))
        fed=m.receive_actual_feedback(plan,'收到',budget=1)
        check('terminal_reply_reaches_same_actual_state',fed['state'].shape==h.shape and m.receive_actual_feedback(plan,'')['state'] is plan['_state'])
        out,att=express_from_state(m,h,[True],limit=4,return_state=True)
        check('native_runtime_no_character_policy',len(out)==1 and att.shape==h.shape and 'answer' in out[0])
        out=respond(m,h,['新输入'],limit=3);check('runtime_external_input_no_character_policy','answer' in out[0])
        check('source_state_unchanged',torch.equal(h,original))
    # No optimizer.step: gradients on frozen weights, without writing a checkpoint.
    v=torch.zeros(2,4,requires_grad=True);w=torch.zeros_like(v,requires_grad=True)
    gv=torch.autograd.grad(bounded_relation_endpoint(v,w).sum(),(v,w))
    check('zero_displacement_finite_gradient',all(g.isfinite().all() for g in gv))
    intent,world,goal,other=m.form_expression_intent(h)
    c=m.expression_candidate(h,3)
    fixture=(m.motor_signal(intent,3).square().mean()+m.whole_risk(h,c['acted']).sum()
             +m.measured_compute_loss(h,immediate_loss=.8,continued_loss=.2))
    pairs=list(m.named_parameters())
    gradients=torch.autograd.grad(fixture,[p for _,p in pairs],allow_unused=True)
    nonfinite=[n for (n,_),g in zip(pairs,gradients) if g is not None and not g.isfinite().all()]
    check('full_native_vjp_finite',not nonfinite,nonfinite or True)
    def norm(name):return next(float(g.norm()) if g is not None else 0 for (n,_),g in zip(pairs,gradients) if n==name)
    ns={n:norm(n) for n in ('tensor_target','tensor_phase','brain_motor','brain_risk','intent_drive.weight','brain_continue.weight','motor_return.weight')}
    check('gradients_reach_native_and_motor',all(ns[n]>0 for n in ('tensor_target','tensor_phase','brain_motor','brain_risk','intent_drive.weight')),ns)
    # Native extent likelihood has a useful derivative even if the
    # deterministic physical packet is still empty on inherited weights.
    intent=m.form_expression_intent(h)[0]
    sig=m.motor_signal(intent,3)[0]
    rate,_,_=m.utterance_rate(h,intent,sig)
    length_loss=rate-(rate.detach().ceil()+1)*rate.log()
    dz=torch.autograd.grad(length_loss,sig,retain_graph=True)[0]
    check('extent_gradient_before_correct_speech',dz[0,0]<0,float(dz[0,0]))
    check('extent_ignores_wire_capacity',torch.allclose(rate,m.utterance_rate(h,intent,m.motor_signal(intent,9)[0])[0],atol=1e-6))
    p,l=m.physical_text_packet(['A'+chr(0x6c34)+chr(0x10ffff)],h)
    src=PhysicalObservationPacket(p,l)
    ix=torch.tensor([1]);z=torch.tensor([0]);full=torch.tensor([2]);active=torch.tensor([True])
    a0=src.acquire(ix,z,full,active,torch.zeros(1,24))
    a1=src.acquire(ix,z,full,active,torch.full((1,24),torch.pi/2))
    check('physical_input_two_phase_recovery',(a0.mean+a1.mean-p[:,1]).abs().max()<1e-6,float((a0.mean+a1.mean-p[:,1]).abs().max()))
    from alpha import local_reorganize
    torch.manual_seed(881)
    X=torch.randn(1,2,10,8,dtype=torch.float64)
    X=X/X.norm()
    slopes=[]
    for scale in (1e-1,1e-2,1e-3):
        tiny=(X*scale).requires_grad_()
        ys,R,*_=local_reorganize(tiny,details=True,reference_scale=1.)
        v=torch.autograd.grad(R.square().sum()+R[0,0,0,1],tiny)[0]
        slopes.append(float(v.norm()))
    check('closure_small_state_derivative_decays',slopes[1]<slopes[0] and slopes[2]<slopes[1],slopes)
    # Actual frozen 09b gradient including full imitation objective, not a
    # training step. This probe uses one original demonstration solely as
    # a numerical derivative fixture, never as a success claim.
    original_demo=m.expression_demonstration_loss(h,'水')
    g=torch.autograd.grad(original_demo,m.tensor_target,allow_unused=False)[0]
    check('whole_imitation_native_gradient_finite',g.isfinite().all(),float(g.norm()))
    # The actual sampled policy can acquire novel information; masks remain
    # purely physical. No forced reads in autonomous inference.
    prior=torch.tensor([[-2.262895,-1.12478,3.242648]],requires_grad=True)
    corrected=m.exploratory_observation_logits(prior);p0=prior.softmax(-1);p1=corrected.softmax(-1)
    check('acquisition_exploration_no_argmax_change',prior.argmax()==corrected.argmax())
    check('acquisition_exploration_probability',p1[0,0]>p0[0,0],[float(p0[0,0].detach()),float(p1[0,0].detach())])
    mask=torch.tensor([[0.,-torch.inf,2.]])
    check('physical_mask_preserved',m.exploratory_observation_logits(mask)[0,1]==-torch.inf)
    check('acquisition_policy_gradient_finite',torch.autograd.grad(p1[0,0],prior)[0].isfinite().all())
    # Opposite known data lines on a common shared physical coordinate.
    # Pairwise loss removes common bias exactly and supplies opposing gradients.
    A=torch.tensor([[.25,.4]],requires_grad=True);B=torch.tensor([[.25,.4]],requires_grad=True)
    q=A.new_tensor(1.);X=[dict(data=A,target=A.new_tensor([[1.,0.]]),rate=q,length=1),
                           dict(data=B,target=B.new_tensor([[0.,1.]]),rate=q,length=1)]
    contrast,credits=m.joint_distinction_loss(X);ga,gb=torch.autograd.grad(contrast,(A,B))
    check('distinction_cancels_common_bias',torch.equal(ga+gb,torch.zeros_like(ga)))
    check('distinction_directions',ga[0,0]<0 and ga[0,1]>0 and gb[0,0]>0 and gb[0,1]<0,[ga.tolist(),gb.tolist()])
    check('distinction_group_loss',abs(float(contrast.detach())-math.log(2))<1e-6)
    # A zero-look branch cannot claim physical information. An actual
    # acquired region supplies an independent dense prediction target.
    # Demonstrated trajectories here are numerical contract probes ONLY.
    grad=[];rec=[]
    for text in ('请读“水”。','请读“火”。'):
        packet,lens=m.physical_text_packet([text],h)
        stop=m.adaptive_observe(h,packet,lens,budget=1,demonstration=[dict(mode=2)])
        z=m.verified_acquisition_loss(h,stop,packet,lens)
        check('zero_look_no_information_gain_'+str(len(rec)),torch.equal(z['prior'],z['terminal']) and float(z['credit'].detach())==0.)
        seen=m.adaptive_observe(h,packet,lens,budget=2,demonstration=[dict(mode=0,center=3,width=0,precision=2,stay=0),dict(mode=2)])
        d=m.verified_acquisition_loss(h,seen,packet,lens)
        rec.append(d)
        gs=torch.autograd.grad(d['loss'],(m.future_readout.weight,m.tensor_target,m.tensor_eye_input),retain_graph=True)
        grad.append(gs)
        check('real_acquisition_direct_gradient_'+str(len(rec)),all(g.isfinite().all() and g.norm()>0 for g in gs),[float(g.norm()) for g in gs])
    contrast=m.physical_distinction_loss(rec)
    gc=torch.autograd.grad(contrast,m.future_readout.weight)[0]
    check('physical_difference_vjp_finite',gc.isfinite().all() and gc.norm()>0,float(gc.norm()))
    delta=[float((a-b).norm()) for a,b in zip(*grad)]
    check('two_real_acquisitions_distinct_gradients',all(x>0 for x in delta),delta)
    check('position_zero_preserves_original_forecast',torch.allclose(m.forecast_physical_field(h,h.new_zeros(1))[:,0],m.predict_observation(h),atol=1e-6))
    from action_coordinate_correction import MultimodeGradientOptimizer
    rows=torch.tensor([[100.,0.,0.],[0.,.001,0.],[0.,0.,1.]])
    d,n=MultimodeGradientOptimizer.common_direction(rows)
    check('joint_descent_all_channels',d is not None and bool((rows@d<0).all()),(rows@d).tolist())
    conflict=torch.tensor([[1.,0.],[-1.,0.]])
    d,_=MultimodeGradientOptimizer.common_direction(conflict)
    check('joint_descent_conflict_not_fabricated',d is None or float(d.norm())<1e-6)
    # Eq.35d differentiates through the actual stated virtual correction. A
    # scalar algebra fixture isolates the second-order term, not Alpha skill.
    from action_coordinate_correction import cross_experience_loss
    v=torch.nn.Linear(1,1,bias=False).double()
    with torch.no_grad():v.weight.fill_(1.25)
    t=4.;test=-.3;lr=.125
    loss=cross_experience_loss(v,lambda m:.5*(m.weight-t).square().sum(),
                               lambda m:m.weight.clone(),lambda result:.5*(result-test).square().sum(),
                               lambda param,grad:{k:w-lr*grad[k] for k,w in param.items()})
    derivative=float(torch.autograd.grad(loss,v.weight)[0])
    check('meta_update_vjp',abs(derivative-(1-lr)*((1-lr)*1.25+lr*t-test))<1e-11)
    check('virtual_update_did_not_commit',float(v.weight.detach())==1.25)
    sample=m.plan_expression(h,max_actions=3,compute_limit=4,sample=True)
    est=m.learn_actual_expression(sample,.75,prior_loss=.5)
    check('actual_event_policy_loss_finite',est.isfinite().all())
    fb=m.receive_actual_feedback(sample,'收到',budget=2)
    communication=m.real_listener_loss(sample,fb,understood=False,complete=False)
    check('measured_communication_loss_finite',communication.isfinite().all())
    with torch.no_grad():
        X=torch.randn(7,3,dtype=torch.float64);Y=torch.randn(7,2,dtype=torch.float64)
        w,b,score,lam=bounded_ridge(X,Y);err=[]
        for i in range(len(X)):
            keep=torch.arange(len(X))!=i;xx=X[keep];yy=Y[keep];xm=xx.mean(0);ym=yy.mean(0);xt=xx-xm
            W=torch.linalg.solve(xt.T@xt+lam*torch.eye(3,dtype=xt.dtype),xt.T@(yy-ym))
            err.append(((X[i]-xm)@W+ym-Y[i]).square())
        diff=abs(torch.stack(err).mean().item()-score);check('free_intercept_loo_error',diff<1e-8,diff)
    check('all_checkpoint_bytes_unchanged',before==[sha(p) for p in watch])
    return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--seed',type=int,default=214801)
    print(json.dumps(run(p.parse_args()),ensure_ascii=True,indent=2))
