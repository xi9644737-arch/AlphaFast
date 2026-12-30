"""Maintain an achieved physical goal after REAL response, without a fixed
intervention cost. New contexts are rolled out from the newly competent
first-action learner so that actually reached states enter teaching.
Same destination across the two real observations constrains output goals,
never the internal geometry.
"""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE
from developmental_curriculum import SEED,restore_course,lesson,run,assess,teacher_readout_correction
from physical_graduation_lesson import framed,actual_attempt,attained,assessment,objective,finite

def main(a):
    torch.manual_seed(SEED+151);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    train=framed(SEED+152,12,dev,dt);test=framed(SEED+153,10,dev,dt)
    physical=lesson(SEED+154,24,(1,2,4),dev,dt);physical_new=lesson(SEED+155,20,(1,2,4,5),dev,dt)
    before=assessment(m,h,test);history=[]
    for i in range(0,24,4):
        data=tuple(x[i:i+4] for x in train);phys=tuple(x[i:i+4] for x in physical);actual=actual_attempt(m,h,data);capture={}
        def loss():
            s1,s2,feedback=attained(m,h,data,actual);a1,d1=objective(m,s1,data);a2,d2=objective(m,s2,feedback)
            w1,g1=m.world_intent_prediction(s1);w2,g2=m.world_intent_prediction(s2)
            # Same externally observed desired destination across action and
            # response, so the predicted objective should be consistent. This
            # constrains a true observable consequence, not hidden similarity.
            same=(data[4]-feedback[4]).abs().amax(1)<1e-6
            consistency=((g1-g2).square().mean(1)*same).mean()
            pe,p,t=run(m,h,phys,True);pl=(p-t).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            capture.update(first=d1,feedback=d2,goal_consistency=float(consistency.detach()),physical=float(pl.detach()))
            return a1+a2+.5*consistency+pl+.25*ob
        d=opt.step(m,loss);d.update(capture);d['actual']=actual;history.append(d);print('goal maintenance',i,'first',sum(r['success'] for r in actual['first']),'second',sum(r['success'] for r in actual['second']),flush=True)
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        states=[];sets=[]
        for i,step in enumerate(history):
            data=tuple(x[i*4:i*4+4] for x in train);s1,s2,feedback=attained(m,h,data,step['actual'])
            states.extend((s1,s2));sets.extend((data,feedback))
        state=torch.cat(states);data=tuple(torch.cat([d[j] for d in sets],0) for j in range(6))
        correction,replays=finite(m,state,data)
        for k in list(opt.moments):
            if k in ('tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias') or k.startswith(('observation_action.','future_readout.')):opt.moments.pop(k)
    after=assessment(m,h,test);retained=assess(m,h,physical_new)
    result=dict(stage='06d goal maintenance after feedback',seed=SEED+151,prior_course=a.resume.name,arbitrary_intervention_penalty=0,paired_independent_training=12,paired_independent_test=10,real_replays=replays,before=before,after=after,observation_retained=retained,correction=correction,records=history,seconds=time.perf_counter()-start,graduation_candidate_pass=after['final_success']>=18 and after['needed_final']>=.9*after['needed'] and after['correctly_no_intervention']>=.9*after['unnecessary'] and retained['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('goal_maintenance_lesson.py','physical_graduation_lesson.py','continuous_goal_lesson.py','evidence_relation.py','native_runtime.py','developmental_curriculum.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k not in ('actual','second','trace_first','trace_second')},'after',{k:v for k,v in after.items() if k not in ('actual','second','trace_first','trace_second')},'physical',retained['complete'],'passed',result['graduation_candidate_pass'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
