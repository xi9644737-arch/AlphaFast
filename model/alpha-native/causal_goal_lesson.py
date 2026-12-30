"""A goal-driven brain should forecast external CHANGE attributable to an
entire contemplated action, relative to its pre-action state. Teach observed
listener consequences of its own complete competing proposals as well as
teacher demonstrations. No next-token supervision.
"""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE,express_from_state
from developmental_curriculum import (SEED,restore_course,lesson,run,assess,teacher_readout_correction)
from goal_development_lesson import dynamics,actual_future,target_goal,observe,attempt,utterances,loss_for_experience,fit_world_goal_outcome,movement
from contextual_expression_lesson import scenes as rail_scenes,labels as rail_labels,observe as rail_observe,interact as rail_interact

def prior_targets(data):
    future=torch.stack((data[2],data[3]),1)
    goals=future.new_tensor([movement(w,True) for w in rail_labels(data)])
    return future,goals

def main(a):
    torch.manual_seed(SEED+101);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    # The readout coordinates changed from absolute to differential. Do not
    # retain the incompatible gradient history for that parameter block.
    for key in ('tensor_world_intent','world_intent_bias'):opt.moments.pop(key,None)
    with torch.no_grad():m.world_intent_bias[2].zero_()
    train=dynamics(SEED+102,24,dev,dt,True);test=dynamics(SEED+103,16,dev,dt,False)
    prior=rail_scenes(SEED+104,9,dev,dt);prior_new=rail_scenes(SEED+105,8,dev,dt)
    phys=lesson(SEED+106,24,(1,2,4),dev,dt);phys_new=lesson(SEED+107,20,(1,2,4,5),dev,dt)
    before=attempt(m,h,test);history=[]
    for i in range(0,24,4):
        current=tuple(x[i:i+4] for x in train);offset=(i//4)*3;old=tuple(x[offset:offset+3] for x in prior);physical=tuple(x[i:i+4] for x in phys)
        actual=attempt(m,h,current);previous=rail_interact(m,h,old);future=actual_future(current);goals=target_goal(current);prior_future,prior_goal=prior_targets(old);capture={}
        def objective():
            e=observe(m,h,current,True);r=rail_observe(m,h,old,True)
            candidates=utterances(m,e['state'],goals,actual['actual'])
            prior_candidates=utterances(m,r['state'],prior_goal,previous['actual'],True)
            # Prediction for all actual proposed outcomes uses native
            # prospective transitions relative to the independent thought root.
            l,metrics=loss_for_experience(m,e['state'],future,goals,candidates)
            old_l,old_metrics=loss_for_experience(m,r['state'],prior_future,prior_goal,prior_candidates)
            pe,p,t=run(m,h,physical,True);p_loss=(p-t).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            capture.update(metrics,old=old_metrics,physical=float(p_loss.detach()),actual_or_proposed_replays=len(candidates)+len(prior_candidates))
            return l+.6*old_l+p_loss+.25*ob
        d=opt.step(m,objective);d.update(capture);d['actual']=actual;d['prior']=previous;history.append(d);print('causal teaching',i,'actual',actual['success'],'feedback',capture,flush=True)
    teacher_readout_correction(m,h,phys)
    with torch.no_grad():
        e=observe(m,h,train,True);r=rail_observe(m,h,prior,True)
        goals=target_goal(train);future=actual_future(train);old_future,old_goal=prior_targets(prior)
        actuals=[rec for step in history for rec in step['actual']['actual']]
        previous=[rec for step in history for rec in step['prior']['actual']]
        rows=utterances(m,e['state'],goals,actuals)
        old_rows=utterances(m,r['state'],old_goal,previous,True)
        for row in old_rows:row['i']+=len(e['state'])
        correction=fit_world_goal_outcome(m,torch.cat((e['state'],r['state'])),torch.cat((future,old_future)),torch.cat((goals,old_goal)),rows+old_rows)
        for key in list(opt.moments):
            if key in ('tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    after=attempt(m,h,test);previous=rail_interact(m,h,prior_new);retained=assess(m,h,phys_new)
    # Forecasts of the actual independent candidate utterances provide
    # diagnosis without substituting teacher candidates into free planning.
    result=dict(stage='05b causal action difference',seed=SEED+101,prior_course=a.resume.name,teaching=24,old_physical_contexts=18,physical_review=24,actual_counterfactual_replays=len(rows)+len(old_rows),before=before,after=after,prior_after=previous,observation_retained=retained,correction=correction,records=history,seconds=time.perf_counter()-start,passed=after['success']>=14 and after['goal_correct']>=14 and previous['correct']>=14 and retained['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('causal_goal_lesson.py','goal_development_lesson.py','evidence_relation.py','native_runtime.py','developmental_curriculum.py','action_coordinate_correction.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'},'prior',previous['correct'],'physical',retained['complete'],'passed',result['passed'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
