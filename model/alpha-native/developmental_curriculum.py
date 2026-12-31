"""Developmental lessons, one native eye-brain field and a passive codec.

First lesson: acquire an actual signal, distinguish its value and stop when
enough evidence exists. A teacher demonstrates a real measurable action,
not a second inference route. The later imitation and semantic lessons are
gated by independent actual outcomes, never by a fixed number of updates.
"""
import argparse,json,time,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE,load_historical as load,respond,NativeSession
from evidence_relation import migrate_multimode
from action_coordinate_correction import MultimodeGradientOptimizer

SEED=2026123106
DEMO=[dict(mode=0,center=0,width=0,precision=2,stay=0),dict(mode=2)]

def lesson(seed,n,widths,device,dtype):
    g=torch.Generator().manual_seed(seed)
    lengths=torch.tensor([widths[i%len(widths)] for i in range(n)],device=device)
    # Independent externally generated real numerical signals. In this first
    # nursery exercise repeated samples carry the same value: one look can
    # suffice. No rule, future value or target index is leaked into control.
    values=(torch.rand(n,2,generator=g)*1.6-.8).to(device=device,dtype=dtype)
    packet=torch.zeros(n,max(widths),48,device=device,dtype=dtype)
    packet[:,:,0]=values[:,0,None];packet[:,:,2]=values[:,1,None]
    return packet,lengths,values
def run(m,h,lesson,teacher=False):
    packet,lengths,truth=lesson
    initial=h.expand(len(truth),*h.shape[1:])
    # Common hardware ceiling for both student and demonstration.
    session=NativeSession(m,initial)
    session.offer_packet(packet,lengths)
    ep=session.observe(budget=max(packet.shape[1]*2+2,4),demonstration=DEMO if teacher else None)
    pred=m.predict_observation(ep['state'])[:,[0,2]]
    return ep,pred,truth
@torch.no_grad()
def assess(m,h,lesson):
    ep,p,y=run(m,h,lesson)
    per=((p-y).abs()<.12).all(1)
    complete=ep['finished']&per
    sign=((p>0)==(y>0)).all(1)
    visits=ep['visits'];lens=lesson[1]
    return dict(n=len(y),done=int(ep['finished'].sum()),accurate=int(per.sum()),complete=int(complete.sum()),sign_both=int(sign.sum()),mae=float((p-y).abs().mean()),cost=float(ep['cost'].mean()),skipped_redundancy=int(((visits>0).sum(1)<lens).sum()),read_exactly_one=int(((visits>0).sum(1)==1).sum()),actual=[dict(length=int(n),truth=t.tolist(),prediction=q.tolist(),finished=bool(f),visits=v.tolist(),cost=float(c)) for n,q,t,f,v,c in zip(lens,p,y,ep['finished'],visits,ep['cost'])])
def solve_ridge(X,Y,prior,ridge):
    # Exact finite least-squares teaching on actual attained feature rows.
    # Bias is included in X, and the published learner is still the same
    # trainable brain/eye field, not a hand-coded decision rule.
    x=X.double();y=Y.double();p=prior.double()
    eye=torch.eye(x.shape[0],device=x.device,dtype=x.dtype)
    return (p+x.T@torch.linalg.solve(x@x.T+ridge*eye,y-x@p)).to(X)
@torch.no_grad()
def teacher_readout_correction(m,h,data):
    ep,p,y=run(m,h,data,True)
    # Train a single shared physical action controller in actual state
    # coordinates. Look and stopped contexts are distinguished by real
    # demonstration, never by an if/else in inference.
    rows=ep['actions'];feat=torch.cat([row['features'] for row in rows],0)
    x=torch.cat((feat,torch.ones_like(feat[:,:1])),1)
    prior=torch.cat((m.observation_action.weight.T,m.observation_action.bias[None]),0)
    targets=x@prior
    for i,row in enumerate(rows):
        offset=i*len(y);sl=slice(offset,offset+len(y))
        mode=row['mode'];targets[sl,:3]=-1;targets[sl,:3].scatter_(1,mode[:,None],2)
        if i==0:
            targets[sl,3:6]=-1;targets[sl,3]=2
            targets[sl,6:9]=-1;targets[sl,8]=2
            targets[sl,9:12]=-1;targets[sl,9]=2
    new=solve_ridge(x,targets,prior,.003)
    m.observation_action.weight.copy_(new[:-1].T);m.observation_action.bias.copy_(new[-1])
    # Observed numerical outcome trains the shared brain future readout using
    # the attained state, not an external type or source address.
    brain=m.brain_projection(ep['state'])[:,120:]
    z=torch.cat((brain,torch.ones_like(brain[:,:1])),1)
    old=torch.cat((m.future_readout.weight.T,m.future_readout.bias[None]),0)
    desired=z@old;desired[:,[0,2]]=y
    fit=solve_ridge(z,desired,old,.0005)
    m.future_readout.weight.copy_(fit[:-1].T);m.future_readout.bias.copy_(fit[-1])

def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,s=load(a.parent,device=device);model,h=migrate_multimode(parent,s)
    train=lesson(SEED,48,(1,2,3),device,h.dtype)
    new=lesson(SEED+1,20,(1,2,4,5),device,h.dtype)
    before=assess(model,h,new);hist=[];start=time.perf_counter()
    opt=MultimodeGradientOptimizer(lr=.001)
    for i in range(0,48,8):
        data=tuple(x[i:i+8] for x in train)
        attempted=assess(model,h,data);capture={}
        def objective():
            # Teacher acts only after the student's own attempt. Use the
            # actual observed transition and its verified numerical outcome.
            ep,p,y=run(model,h,data,True)
            imitate=-torch.stack(ep['logp']).sum(0).mean()
            future=(p-y).square().mean()
            capture.update(imitation=float(imitate.detach()),future=float(future.detach()))
            return imitate+future
        step=opt.step(model,objective);step.update(capture);step['student_before_teacher']=attempted;hist.append(step)
        print('lesson',i,'actual',attempted['complete'],attempted['done'],'feedback',capture,flush=True)
    teacher_readout_correction(model,h,train)
    after=assess(model,h,new)
    # Course transition requires actual successful independently acquired
    # signal, completion, and efficient observation. No teacher forcing.
    passed=after['complete']>=18 and after['read_exactly_one']>=18 and after['cost']<=1.2
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(stage='01 observation and voluntary stop',seed=SEED,independent_teaching=48,independent_new=20,before=before,after=after,passed=passed,next_stage='imitation' if passed else 'observation',records=hist,seconds=time.perf_counter()-start,parent_sha=hashlib.sha256((a.parent/'model.pt').read_bytes()).hexdigest())
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('developmental_curriculum.py','evidence_relation.py','native_runtime.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    # The course is an experimental continuing learning record, not a new
    # formal runtime. Only a passed course allows subsequent lessons.
    if passed:
        torch.save(model.state_dict(),a.out/'curriculum_state.pt')
        torch.save(h,a.out/'curriculum_initial.pt')
        torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'},'passed',passed,flush=True)
def restore_course(a):
    previous=json.loads((a.resume/'result.json').read_text(encoding='utf8'))
    if previous['stage']=='01 observation and voluntary stop' and previous['passed']:
        pass
    elif previous['stage']=='02a imitate one sign' and not previous['passed']:
        pass
    elif previous['stage'].startswith(('03a contextual expression','03b contextual direction','04a composite direction','04b partial consequence','04c modest sample growth','05a world goals and whole actions','05b causal action difference','05c counterfactual concept and frame','06a natural and intervened future','06b continuous outcome choice','06c nonverbal graduation trial','06d goal maintenance after feedback','07a participant intention and own goal','07b multiscale feedback and actual intervention gain','07c contingent long horizon','07d autonomous contingent returns','07e structured causal return','07f matched causal evolution','07g native internal time and compression','07h cross-context intention dialogue','07i diverse intent and information feedback','08a direct language interaction' ,'09 native intent language')):
        pass
    else:raise ValueError('course transition is not appropriate')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    # Stable physical-coordinate birth ONLY during migration; restore does
    # not consume the caller's learning/intervention sampling RNG.
    cuda_devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(281106)
        parent,s=load(a.parent,device=device);m,h=migrate_multimode(parent,s)
    state=torch.load(a.resume/'curriculum_state.pt',map_location=device,weights_only=True)
    # Extend the existing mixed external prediction with an independently
    # supervised participant-intention role; preserve all learned roles.
    expanded=False
    for key in ('tensor_world_intent','world_intent_bias'):
        if key in state and state[key].shape[0]<m.state_dict()[key].shape[0]:
            fresh=torch.zeros_like(m.state_dict()[key]);n=state[key].shape[0]
            fresh[:n].copy_(state[key]);state[key]=fresh;expanded=True
    # One-time explicit migration of new brain-native operators. Never
    # tolerate missing existing weights or partial new-format checkpoints.
    added={k for k in m.state_dict() if k.startswith(('brain_write.','view_uncertainty.','intent_drive.','brain_motor','brain_risk','brain_continue.','brain_duration.','motor_return.'))}
    present=added.intersection(state)
    if present and present!=added:raise ValueError('incomplete native intent operator checkpoint')
    target=m.state_dict()
    geometry_version=torch.load(a.resume/'curriculum_optimizer.pt',map_location='cpu',weights_only=True).get('native_geometry_version',1)
    if geometry_version<5:
        for key in ('brain_motor','brain_motor_bias'):
            if key in state and state[key].shape!=target[key].shape:
                # New continuous physical carrier is not compatible with
                # old Huffman motor coordinates. Preserve the old checkpoint,
                # explicitly initialize the new actuator in the current one.
                state[key]=target[key].clone()
        for key in target:
            if key in ('eye_decay.weight','eye_decay.bias','motor_logscale') or key.startswith('physical_codec.'):
                if key not in state:state[key]=target[key].clone()
    if geometry_version<6:
        for key in ('physical_codec.geometry','physical_codec.eta_amplitude','physical_codec.eta_cross'):
            if key not in state:state[key]=target[key].clone()
        # New grouping, compact coordinates and legal boundary semantics.
        if 'physical_codec.version_counter' in state:state['physical_codec.version_counter']=state['physical_codec.version_counter']+1
    incompat=m.load_state_dict(state,strict=False)
    if set(incompat.missing_keys)!=(added-present) or incompat.unexpected_keys:
        raise ValueError(f'unexpected migration mismatch: {incompat}')
    h=torch.load(a.resume/'curriculum_initial.pt',map_location=device,weights_only=True)
    d=torch.load(a.resume/'curriculum_optimizer.pt',map_location=device,weights_only=True)
    if geometry_version<4:
        old_angle=h[:,:24,1,1,1].clone()
        displaced=h[:,:24,1,1,0].detach().norm().item()
        h=m.with_observation_phase(h,old_angle)
        m.physical_migration=dict(version=6,displaced_eye_amplitude_norm=displaced,codec='alpha-binary-cross-lattice-v2',motor_new_rows=m.brain_motor.shape[0])
    if geometry_version>=4:m.physical_migration=dict(version=6,previous_version=geometry_version,codec='alpha-binary-cross-lattice-v2',motor_new_rows=m.brain_motor.shape[0],displaced_eye_amplitude_norm=0.)
    for start,end,rows in ((120,280,20),(280,440,20),(440,480,5)):
        X=m.unfold_tensor(h[:,start:end],rows)
        if not bool((torch.linalg.matrix_norm(X,ord=2)<1).all()):raise ValueError('initial brain matrix outside J domain; no silent projection')
    opt=MultimodeGradientOptimizer(d['lr'],d['beta1'],d['beta2'])
    opt.steps=d['steps'];opt.moments=d['moments']
    if d.get('native_geometry_version',1)<2:
        reset=('tensor_', 'brain_', 'intent_drive.', 'motor_return.', 'feedback_gate.',
               'gaze_', 'observation_', 'view_uncertainty.', 'future_readout.',
               'rec.', 'input_O','readout_W','extra_transfer.')
        for k in list(opt.moments):
            if k.startswith(reset):opt.moments.pop(k,None)
    if expanded:
        for k in ('tensor_world_intent','world_intent_bias'):opt.moments.pop(k,None)
    # Analytic readout overwrites belonged to historical pre-09 courses.
    # The 09 continuous gradient courses do not do those overwrites; do not
    # erase their actually learned policy/forecast moments on every reload.
    if not previous['stage'].startswith('09 native intent language'):
        for key in list(opt.moments):
            if key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    if d.get('native_geometry_version',1)<3:
        # New conditional-evidence geometry: no zero-view mean fitting,
        # transient native calculation before durable decision. Old moments
        # measured a different objective, so reset affected blocks ONCE.
        for key in list(opt.moments):
            if key.startswith(('tensor_','brain_write.','future_readout.','observation_action.',
                               'feedback_gate.','gaze_','view_uncertainty.','position_effect.',
                               'observation_moment.','observation_phase_')):opt.moments.pop(key)
    if geometry_version<5:
        affected=('brain_motor','brain_risk','motor_return.','motor_logscale','physical_codec.','eye_decay.','tensor_','observation_','gaze_','feedback_gate.','future_readout.','brain_write.','brain_duration.','brain_continue.','intent_drive.','view_uncertainty.','rec.','input_O','readout_W','extra_transfer.')
        for key in list(opt.moments):
            if key.startswith(affected):opt.moments.pop(key)
    if geometry_version<6:
        # Preserve all compatible tensors. Moment coordinates for altered
        # physical sensing, output boundary and feedback are no longer the
        # same objective. Internal target, exposure and intrinsic recurrent
        # coordinates are retained where the previous geometry permits.
        affected=('physical_codec.','brain_motor','motor_logscale','motor_return.',
                  'tensor_eye_input','tensor_eye_output','tensor_eye_feedback',
                  'observation_','gaze_','position_effect.','future_readout.',
                  'brain_risk','tensor_expression_effect','expression_effect_bias')
        removed=[k for k in opt.moments if k.startswith(affected)]
        for k in removed:opt.moments.pop(k)
        m.physical_migration['v6_reset_moments']=removed
    return m,h,opt

@torch.no_grad()
def backgrounds(m,h,seed,n):
    lesson_data=lesson(seed,n,(1,2,3),h.device,h.dtype)
    ep,_,_=run(m,h,lesson_data)
    return ep['state'].detach()

def acquire_word(m,state,words,teacher=False):
    # The whole presented utterance is the physical input, not an output
    # address. First imitation lesson uses one already supported symbol.
    ids=torch.tensor([m.encode(w) for w in words],device=state.device)
    if ids.shape[1]!=1:raise ValueError('start with a single audible/visible sign')
    lengths=torch.ones(len(words),device=state.device,dtype=torch.long)
    return m.adaptive_observe(state,m.direction(ids),lengths,demonstration=DEMO if teacher else None)

@torch.no_grad()
def imitate_assess(m,states,words):
    ans=[]
    for state,word in zip(states,words):
        actual=respond(m,state[None],[word],limit=3)[0]
        ans.append(dict(teacher=word,actual=actual,correct=actual['answer']==word and actual['stopped']))
    return dict(n=len(ans),correct=sum(x['correct'] for x in ans),ready=sum(x['actual'].get('acquisition_finished',False) for x in ans),actual=ans)

@torch.no_grad()
def expressive_readout_correction(m,states,words):
    ep=acquire_word(m,states,words,teacher=True)
    initial=ep['state'];ids=torch.tensor([m.encode(w)[0] for w in words],device=states.device)
    expressive_state_decision_correction(m,initial,ids)

@torch.no_grad()
def expressive_state_decision_correction(m,initial,ids):
    """Finite brain action correction on actual attained independently labelled states."""
    return expressive_sequence_decision_correction(m,initial,[[int(i)] for i in ids])

@torch.no_grad()
def expressive_sequence_decision_correction(m,initial,utterances):
    """Actual attained brain states along teacher-demonstrated full paths.
    All tokens including deliberate end are learned on common coordinates;
    omit no continuation or completion decision. No raw output shortcut.
    """
    current=initial;states=[];decisions=[]
    for step in range(max(map(len,utterances))+1):
        active=torch.tensor([step<=len(seq) for seq in utterances],device=initial.device)
        target=torch.tensor([seq[step] if step<len(seq) else 0 for seq in utterances],device=initial.device)
        states.append(current[active]);decisions.append(target[active])
        # A completed sequence has no further physical self-action.
        follow=active&(target!=0)
        if bool(follow.any()):
            nxt=m.observe_single(current,m.direction(target)+m.action_delta)
            current=torch.where(follow.reshape(-1,*([1]*(current.ndim-1))),nxt,current)
    hidden=torch.cat(states,0);targets=torch.cat(decisions,0)
    projection=m.brain_projection(hidden);base=projection[:,120:440];extra=projection[:,440:]
    W=m.code[:,:m.d].clone();R=m.code[:,m.d:].clone()
    old_input=W@m.rec.weight.T+R
    scale=m.d**.5*W[:256].square().mean().sqrt().clamp_min(1e-6)
    x=torch.cat((m.read_norm(base*m.state_scale)/scale,extra),1)
    prior=torch.cat((W,m.extra_language.weight),1).T
    old=x@prior
    desired=old.clone()
    # The actual demonstrated decisions must beat the competing actions.
    # Only the decision requiring correction is changed, not every score.
    best=old.masked_fill(F.one_hot(targets,m.vocab_size).bool(),-torch.inf).max(1).values
    desired.scatter_(1,targets[:,None],torch.maximum(old.gather(1,targets[:,None]).squeeze(1),best+3)[:,None])
    updated=solve_ridge(x,desired,prior,.00002).T
    delta=updated[:,:m.d]-W
    m.code[:,:m.d].add_(delta)
    m.code[:,m.d:].copy_(old_input-m.code[:,:m.d]@m.rec.weight.T)
    m.extra_language.weight.copy_(updated[:,m.d:])

def imitation_main(a):
    torch.manual_seed(SEED+2);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter()
    taught=['你','我','好','来','走','人']
    words=taught*3
    train_states=backgrounds(m,h,SEED+3,len(words))
    tested=taught*2;test_states=backgrounds(m,h,SEED+4,len(tested))
    novel=['水','火'];novel_states=backgrounds(m,h,SEED+5,len(novel))
    before=imitate_assess(m,test_states,tested);history=[]
    for i in range(0,len(words),3):
        ws=words[i:i+3];bs=train_states[i:i+3];actual=imitate_assess(m,bs,ws);capture={}
        def objective():
            ep=acquire_word(m,bs,ws,teacher=True)
            losses=[];details=[]
            for j,(word,record) in enumerate(zip(ws,actual['actual'])):
                actual_out=record['actual'];value,detail=m.learn_expression_loss(ep['state'][j:j+1],m.encode(word),actual_out['ids'],semantic_success=actual_out['answer']==word,actual_stopped=actual_out['stopped'])
                losses.append(value);details.append(detail)
            # Teacher demonstrates how to listen first, then reply. The
            # demonstrated action trajectory uses exactly the physical path.
            imitate=-torch.stack(ep['logp']).sum(0).mean()
            capture.update(feedback=details,listen=float(imitate.detach()))
            return torch.stack(losses).mean()+.25*imitate
        d=opt.step(m,objective);d.update(capture);d['attempts']=actual;history.append(d);print('imitation',i,'correct',actual['correct'],'loss',d['loss'],flush=True)
    expressive_readout_correction(m,train_states,words)
    for key in ('readout_W','extra_language.weight'):opt.moments.pop(key,None)
    after=imitate_assess(m,test_states,tested)
    transfer=imitate_assess(m,novel_states,novel)
    retained=assess(m,h,lesson(SEED+6,20,(1,2,4,5),h.device,h.dtype))
    passed=after['correct']>=11 and retained['complete']>=18
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(stage='02a imitate one sign',seed=SEED+2,prior_course=str(a.resume.name),distinct_taught_signs=len(taught),experiences=len(words),before=before,after=after,untaught_signs=transfer,observation_retained=retained,passed=passed,next_stage='imitation sequence' if passed else 'single sign imitation',records=history,seconds=time.perf_counter()-start)
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('developmental_curriculum.py','evidence_relation.py','native_runtime.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    # Save this lesson's learning progress in the course ledger. No separate
    # production runtime and no promotion based on trained examples alone.
    torch.save(m.state_dict(),a.out/'curriculum_state.pt')
    torch.save(h,a.out/'curriculum_initial.pt')
    torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before,'after',after,'untaught',transfer,'observation', {k:v for k,v in retained.items() if k!='actual'},'passed',passed,flush=True)

def mixed_revision_main(a):
    torch.manual_seed(SEED+11);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter()
    taught=['你','我','好','来','走','人'];words=taught*5
    train_physical=lesson(SEED+12,48,(1,2,3,4),h.device,h.dtype)
    train_states=backgrounds(m,h,SEED+13,len(words))
    test_words=taught*2;test_states=backgrounds(m,h,SEED+14,len(test_words))
    new_physical=lesson(SEED+15,20,(1,2,4,5),h.device,h.dtype)
    before=imitate_assess(m,test_states,test_words);prior_physical=assess(m,h,new_physical);history=[]
    for i in range(0,len(words),5):
        bs=train_states[i:i+5];ws=words[i:i+5];actual=imitate_assess(m,bs,ws)
        j=(i//5)*8;physical=tuple(x[j:j+8] for x in train_physical);physical_before=assess(m,h,physical)
        capture={}
        def objective():
            ep=acquire_word(m,bs,ws,teacher=True)
            values=[]
            for k,(word,record) in enumerate(zip(ws,actual['actual'])):
                out=record['actual'];v,_=m.learn_expression_loss(ep['state'][k:k+1],m.encode(word),out['ids'],semantic_success=out['answer']==word,actual_stopped=out['stopped']);values.append(v)
            pe,pred,truth=run(m,h,physical,teacher=True)
            actual_physical=(pred-truth).square().mean()
            observe_feedback=-torch.stack(pe['logp']).sum(0).mean()
            listen=-torch.stack(ep['logp']).sum(0).mean()
            capture.update(expression=float(torch.stack(values).mean().detach()),physical=float(actual_physical.detach()),observation=float(observe_feedback.detach()))
            return torch.stack(values).mean()+actual_physical+observe_feedback*.4+listen*.25
        d=opt.step(m,objective);d.update(capture);d['imitation_attempts']=actual;d['physical_attempts']=physical_before;history.append(d);print('joint',i,capture,flush=True)
    # Both finite corrections use actual teacher trajectories at the latest
    # shared parameters. Recompute the backgrounds after restoring the
    # physical lesson, not the stale representations from prior experiences.
    teacher_readout_correction(m,h,train_physical)
    train_states=backgrounds(m,h,SEED+13,len(words))
    expressive_readout_correction(m,train_states,words)
    for key in list(opt.moments):
        if key in ('readout_W','extra_language.weight') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    # Actual independent new backgrounds acquired AFTER learning, with no
    # teacher control. Existing taught signs are not counted as new words.
    test_states=backgrounds(m,h,SEED+14,len(test_words))
    after=imitate_assess(m,test_states,test_words)
    retained=assess(m,h,new_physical)
    novel=imitate_assess(m,backgrounds(m,h,SEED+16,2),['水','火'])
    passed=after['correct']>=11 and retained['complete']>=18
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(stage='02a imitate one sign',seed=SEED+11,prior_course=str(a.resume.name),distinct_taught_signs=len(taught),new_prior_contexts=len(words),new_physical_teaching=48,before=before,after=after,observation_before=prior_physical,observation_retained=retained,untaught_signs=novel,passed=passed,next_stage='imitation sequence' if passed else 'single sign imitation',records=history,seconds=time.perf_counter()-start)
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('developmental_curriculum.py','evidence_relation.py','native_runtime.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before['correct'],'after',after,'physical',{k:v for k,v in retained.items() if k!='actual'},'novel',novel,'passed',passed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',type=Path);p.add_argument('--joint-revision',action='store_true');a=p.parse_args();mixed_revision_main(a) if a.joint_revision else imitation_main(a) if a.resume else main(a)
