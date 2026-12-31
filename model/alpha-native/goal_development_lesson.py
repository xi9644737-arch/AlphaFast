"""Goal-first whole-action curriculum, not next-token modelling.

The virtual object's next physical position is hidden until the student's
attempt. Present position and measured velocity are available as physical
observations. The brain must infer its own intended listener movement,
then plan a complete utterance whose predicted real movement reaches it.
The actual listener executes the complete output. No teacher word or
desired action enters autonomous planning.
"""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE,express_from_state
from developmental_curriculum import (SEED,DEMO,restore_course,lesson,run,assess,teacher_readout_correction,solve_ridge)
from compositional_expression_lesson import intent,movement
from contextual_expression_lesson import scenes as rail_scenes,labels as rail_labels,observe as rail_observe

def dynamics(seed,n,device,dtype,teach):
    g=torch.Generator().manual_seed(seed)
    quadrants=[(-1,-1),(-1,1),(1,-1)] if teach else [(-1,-1),(-1,1),(1,-1),(1,1)]
    signs=torch.tensor([quadrants[i%len(quadrants)] for i in range(n)])
    signs=signs[torch.randperm(n,generator=g)]
    # Sample a genuinely changing scene: actual current position and
    # measured velocity precede one independently executed future tick.
    future=signs*(.15+.7*torch.rand(n,2,generator=g))
    velocity=torch.rand(n,2,generator=g)*1.6-.8
    current=future-velocity
    lens=torch.tensor([1+i%3 for i in range(n)],device=device)
    packet=torch.zeros(n,3,48,device=device,dtype=dtype)
    for channel,value in ((0,current[:,0]),(2,current[:,1]),(8,velocity[:,0]),(10,velocity[:,1])):
        packet[:,:,channel]=value.to(device)[:,None]
    packet[:,:,4]=1;packet[:,:,6]=1
    # The simulator executes x'=x+v, not a target token in the packet.
    return packet,lens,current.to(device,dtype),velocity.to(device,dtype)
def actual_future(data):
    return data[2]+data[3]
def target_goal(data):
    return actual_future(data).sign()
def observe(m,h,data,teacher=False):
    return m.adaptive_observe(h.expand(len(data[1]),*h.shape[1:]),data[0],data[1],demonstration=DEMO if teacher else None)

@torch.no_grad()
def attempt(m,h,data):
    ep=observe(m,h,data);rows=express_from_state(m,ep['state'],ep['finished'].tolist(),limit=3)
    future=actual_future(data);goal=target_goal(data);records=[]
    for i,out in enumerate(rows):
        move=movement(out['answer'],out['stopped'])
        g=tuple(goal[i].tolist());prediction=out.get('forecast')
        records.append(dict(current=data[2][i].tolist(),velocity=data[3][i].tolist(),actual_future=future[i].tolist(),goal=g,forecast_world=out.get('world'),forecast_goal=out.get('goal'),forecast_action=prediction,actual=out,movement=move,success=move==g,crossing=bool((data[2][i].sign()!=goal[i]).any())))
    complete=sum(r['success'] for r in records)
    goal_correct=sum(r['forecast_goal'] is not None and all((p>0)==(q>0) for p,q in zip(r['forecast_goal'],r['goal'])) for r in records)
    world_mae=sum(sum(abs(p-q) for p,q in zip(r['forecast_world'],r['actual_future']))/2 for r in records if r['forecast_world'] is not None)/max(1,sum(r['forecast_world'] is not None for r in records))
    action_mae=sum(sum(abs(p-q) for p,q in zip(r['forecast_action'],r['movement']))/2 for r in records if r['forecast_action'] is not None)/max(1,sum(r['forecast_action'] is not None for r in records))
    return dict(n=len(records),success=complete,goal_correct=goal_correct,world_mae=world_mae,action_mae=action_mae,crossing=sum(r['crossing'] for r in records),crossing_success=sum(r['crossing'] and r['success'] for r in records),heldout=sum(r['success'] for r in records if r['goal']==(1.,1.)),stopped=sum(r['actual']['stopped'] for r in records),thoughts=[r['actual'].get('thoughts') for r in records],actual=records)
def utterances(m,states,goals,actual=None,single=False):
    # Actual alternative whole utterances with their real externally executed
    # effects. A teacher supplies complete demonstrations only after attempt.
    rows=[]
    for i,g in enumerate(goals.tolist()):
        x,y=g;word=(('左' if x<0 else '右') if x else '')+(('下' if y<0 else '上') if y else '')
        flip={'左':'右','右':'左','上':'下','下':'上'}
        if len(word)==2:
            xs,ys=word;choices=[word,word[::-1],xs,ys,flip[xs]+ys,xs+flip[ys],flip[xs],xs+xs,'']
        else:choices=[word,flip[word],word+word,'']
        observed=actual[i]['actual'] if actual is not None else None
        candidates=[(text,0,True,m.encode(text)) for text in dict.fromkeys(choices)]
        if observed is not None:
            candidates.append((observed['answer'],observed.get('thoughts',0),observed['stopped'],observed['ids']))
            for alt in observed.get('alternatives',[]):
                text=m.decode_bytes(alt['ids']).decode('utf8','replace')
                candidates.append((text,alt.get('thoughts',0),True,alt['ids']))
        used=set()
        for text,ticks,stopped,base_ids in candidates:
            key=(tuple(base_ids),ticks,stopped)
            if key in used:continue
            used.add(key)
            ids=list(base_ids)+([0] if stopped else [])
            move=movement(text,stopped)
            rows.append(dict(i=i,text=text,ids=ids,stop=stopped,ticks=ticks,move=move,goal=g,success=move==tuple(g)))
    return rows

def replay_states(m,h,rows):
    group={}
    for r in rows:group.setdefault((len(r['ids']),r['ticks']),[]).append(r)
    states=[];baselines=[];moves=[];complete=[];qualities=[];ordered=[]
    for (length,ticks),items in group.items():
        ix=torch.tensor([r['i'] for r in items],device=h.device)
        root=h.index_select(0,ix)
        for _ in range(ticks):root=m.think(root)
        ids=torch.tensor([r['ids'] for r in items],dtype=torch.long,device=h.device).reshape(len(items),length)
        after=m.prospective_expression_state(root,ids)
        states.append(after);baselines.append(root);moves.append(h.new_tensor([r['move'] for r in items]))
        complete.append(h.new_tensor([float(r['success'] and r['stop']) for r in items]))
        qualities.append(h.new_tensor([float(any(a and a==b for a,b in zip(r['move'],r['goal'])) and all(a==0 or a==b for a,b in zip(r['move'],r['goal']))) for r in items]))
        ordered.extend(items)
    return torch.cat(states),torch.cat(baselines),torch.cat(moves),torch.cat(complete),torch.cat(qualities),ordered

def loss_for_experience(m,state,future,goals,rows):
    world,goal=m.world_intent_prediction(state)
    prospective,baseline,actual,complete,quality,ordered=replay_states(m,state,rows)
    outcome=m.predict_actual_action_outcome(prospective,baseline)
    effect=torch.einsum('bixyz,kixyz->bk',prospective[:,120:],m.tensor_expression_effect)+m.expression_effect_bias
    world_loss=(world-future).square().mean();goal_loss=(goal-goals).square().mean()
    outcome_loss=(outcome-actual).square().mean();effect_loss=F.binary_cross_entropy_with_logits(effect,torch.stack((quality,complete),1))
    # A sequence-level goal-mismatch contrast. No next-token cross entropy,
    # no teacher word-choice/margin correction in this lesson.
    ix=torch.tensor([r['i'] for r in ordered],device=state.device)
    distance=(outcome-goal.index_select(0,ix)).square().sum(1)
    comparisons=[]
    for i in range(len(state)):
        own=ix==i;good=own&(complete>0);bad=own&(complete==0)
        if good.any() and bad.any():comparisons.append(F.softplus(.25+distance[good].mean()-distance[bad].mean()))
    sequence=torch.stack(comparisons).mean() if comparisons else world_loss.new_zeros(())
    return world_loss+goal_loss+outcome_loss+.2*effect_loss+.2*sequence,dict(world=float(world_loss.detach()),goal=float(goal_loss.detach()),actual_outcome=float(outcome_loss.detach()),sequence=float(sequence.detach()))

@torch.no_grad()
def fit_world_goal_outcome(m,state,future,goals,rows):
    prospective,baseline,actual,complete,quality,_=replay_states(m,state,rows)
    def features(h):
        x=h[:,120:].flatten(1);return torch.cat((x,torch.ones_like(x[:,:1])),1)
    h=features(state);z=features(prospective)
    delta=prospective[:,120:].flatten(1)-baseline[:,120:].flatten(1)
    difference=torch.cat((delta,torch.ones_like(delta[:,:1])),1)
    target=[future,goals*.95,actual*.95]
    cs=[]
    for i,(x,y) in enumerate(zip((h,h,difference),target)):
        p=torch.cat((m.tensor_world_intent[i].flatten(1).T,m.world_intent_bias[i][None]),0)
        if i==1:y=torch.atanh(y)
        elif i==2:y=2*torch.atanh(y/2)
        # Measurement-scaled regularisation of the actual attained-state
        # Gram system; no protected hidden addresses.
        sv=torch.linalg.svdvals(x.double());used=sv[sv>sv[0]*1e-7]
        ridge=max(float(used.square().median())*.02,1e-5)
        updated=solve_ridge(x,y,p,ridge)
        m.tensor_world_intent[i].copy_(updated[:-1].T.reshape_as(m.tensor_world_intent[i]));m.world_intent_bias[i].copy_(updated[-1])
        cs.append(dict(role=i,rank=len(used),ridge=ridge,delta=float((updated-p).norm())))
    # A bounded correction learns when a complete meaning is conveyed; the
    # whole-action numerical consequence remains the planner's primary goal.
    prior=torch.cat((m.tensor_expression_effect.flatten(1).T,m.expression_effect_bias[None]),0)
    update=solve_ridge(z,torch.stack((quality,complete),1)*4-2,prior,.001)
    m.tensor_expression_effect.copy_(update[:-1].T.reshape_as(m.tensor_expression_effect));m.expression_effect_bias.copy_(update[-1])
    return cs

def main(a):
    torch.manual_seed(SEED+91);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter();device=h.device
    training=dynamics(SEED+92,24,device,h.dtype,True);test=dynamics(SEED+93,16,device,h.dtype,False)
    physical=lesson(SEED+94,24,(1,2,4),device,h.dtype);phys_test=lesson(SEED+95,20,(1,2,4,5),device,h.dtype)
    # Mechanism check: no belief update or utterance during contemplation.
    initial=h.clone()
    with torch.no_grad():
        internal=m.think(h);assert (h-initial).abs().max()==0
    before=attempt(m,h,test);history=[]
    for i in range(0,len(training[1]),4):
        data=tuple(x[i:i+4] for x in training);phys=tuple(x[i:i+4] for x in physical)
        actual=attempt(m,h,data);verified_future=actual_future(data);verified_goal=target_goal(data);capture={}
        def objective():
            ep=observe(m,h,data,True)
            rows=utterances(m,ep['state'],verified_goal,actual['actual'])
            loss,detail=loss_for_experience(m,ep['state'],verified_future,verified_goal,rows)
            pe,p,t=run(m,h,phys,True);physical_loss=(p-t).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            capture.update(detail,physical=float(physical_loss.detach()))
            return loss+physical_loss+.25*ob
        d=opt.step(m,objective);d.update(capture);d['actual']=actual;history.append(d);print('goal lesson',i,'actual',actual['success'],'loss',capture,flush=True)
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        ep=observe(m,h,training,True)
        verified_future=actual_future(training);verified_goal=target_goal(training)
        actual_records=[rec for row in history for rec in row['actual']['actual']]
        rows=utterances(m,ep['state'],verified_goal,actual_records)
        fitted=fit_world_goal_outcome(m,ep['state'],verified_future,verified_goal,rows)
        # Consequence prediction unified with intent, no word-score fitting.
        for key in list(opt.moments):
            if key in ('tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    after=attempt(m,h,test);phys=assess(m,h,phys_test)
    result=dict(stage='05a world goals and whole actions',seed=SEED+91,prior_course=a.resume.name,independent_teaching=24,independent_new=16,teacher_rightup_correctly_demonstrated=False,before=before,after=after,observation_retained=phys,whole_outcome_fit=fitted,mechanism=dict(no_actual_emission_during_previews=True,initial_unchanged=True,internal_state_change=float((internal-h).norm()),next_token_loss=False),records=history,seconds=time.perf_counter()-start,passed=after['success']>=14 and after['goal_correct']>=14 and phys['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('goal_development_lesson.py','evidence_relation.py','native_runtime.py','developmental_curriculum.py','action_coordinate_correction.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before', {k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'}, 'physical',phys['complete'],'passed',result['passed'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
