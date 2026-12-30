"""A modest progressive sample-growth test on one continuing brain.
Fixed mechanics, new independent teacher scenes, a retained evaluation set
never used as feedback, and a correct composition withheld from teaching.
This records a learning trajectory, not proof of a phase transition.
"""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE
from developmental_curriculum import (SEED,restore_course,lesson,run,assess,backgrounds,acquire_word,imitate_assess,teacher_readout_correction,expressive_sequence_decision_correction)
from compositional_expression_lesson import scenes,observe,interact,intent
from compositional_feedback_lesson import contribution,examples,effect_loss,teach_effect_readout,forecast
from contextual_expression_lesson import scenes as rail_scenes,labels as rail_labels,observe as rail_observe,interact as rail_interact

def cat(old,new):
    return new if old is None else tuple(torch.cat((x,y),0) for x,y in zip(old,new))

def main(a):
    torch.manual_seed(SEED+61);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    # All evaluation scenes remain outside the teacher interactions, and
    # repeated checks of this fixed set are not counted as new data.
    validation=scenes(SEED+62,6,dev,dt,False)
    prior_validation=rail_scenes(SEED+63,8,dev,dt)
    observation_validation=lesson(SEED+64,20,(1,2,4,5),dev,dt)
    symbols=['你','我','好','来','走','人']*2
    imitation_validation=backgrounds(m,h,SEED+65,len(symbols))
    known=None;known_prior=None;known_phys=None;word_history=[];word_states=[]
    trajectory=[];total=0;records=[];checkpoints=[12,12,24]

    def evaluate(label,training):
        out=interact(m,h,validation)
        effect=forecast(m,h,validation)
        previous=rail_interact(m,h,prior_validation)
        retained=assess(m,h,observation_validation)
        # New physical prior state per phase is not an extra training sample.
        im=imitate_assess(m,backgrounds(m,h,SEED+65,len(symbols)),symbols)
        trained=interact(m,h,training) if training is not None else None
        d=dict(stage=label,additional_independent=total,optimization_steps=opt.steps,training=trained,heldout=out,effect=effect,prior=previous,observation=retained,imitation=im)
        trajectory.append(d)
        print('checkpoint',label,'trained',None if trained is None else (trained['correct'],trained['n']),'retained set',out['correct'],'unseen composition',out['held_out'],'prior',previous['correct'],'obs',retained['complete'],'imit',im['correct'],'effect',effect['quality_ranked'],effect['completion_ranked'],flush=True)

    evaluate('start',None)
    for stage,increment in enumerate(checkpoints):
        # Increment size changes, not the architecture or optimization rule.
        gen=SEED+100+stage*10
        data=scenes(gen,increment//3,dev,dt,True)
        old=rail_scenes(gen+1,increment//2,dev,dt)
        physical=lesson(gen+2,increment//3*4,(1,2,4),dev,dt)
        ws=(['你','我','好','来','走','人']*((increment//3*2+5)//6))[:increment//3*2]
        bs=backgrounds(m,h,gen+3,len(ws))
        known=cat(known,data);known_prior=cat(known_prior,old);known_phys=cat(known_phys,physical)
        word_history.extend(ws);word_states.append(bs)
        for i in range(0,increment,3):
            current=tuple(t[i:i+3] for t in data);review=tuple(t[i:i+3] for t in old)
            own=interact(m,h,current);past=rail_interact(m,h,review);j=i//3*2;words=ws[j:j+2];states=bs[j:j+2];im=imitate_assess(m,states,words);phys=tuple(t[i//3*4:i//3*4+4] for t in physical)
            def objective():
                e=observe(m,h,current,True);r=rail_observe(m,h,review,True);meaning=[];previous=[]
                for k,rec in enumerate(own['actual']):
                    out=rec['actual'];word=rec['intent'];word=word[::-1] if (i+k)%2 else word
                    v,_=m.learn_expression_loss(e['state'][k:k+1],m.encode(word),out['ids'],semantic_success=rec['success'],actual_stopped=out['stopped'],actual_effect_quality=contribution(rec['listener'],rec['goal']));meaning.append(v)
                for k,(word,rec) in enumerate(zip(rail_labels(review),past['actual'])):
                    out=rec['actual'];v,_=m.learn_expression_loss(r['state'][k:k+1],m.encode(word),out['ids'],semantic_success=rec['success'],actual_stopped=out['stopped']);previous.append(v)
                replays=effect_loss(m,e['state'],examples(current));oldreplay=effect_loss(m,r['state'],examples(review,True))
                pe,pred,truth=run(m,h,phys,True);p=(pred-truth).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
                ie=acquire_word(m,states,words,teacher=True);il=[]
                for k,(word,rec) in enumerate(zip(words,im['actual'])):
                    out=rec['actual'];v,_=m.learn_expression_loss(ie['state'][k:k+1],m.encode(word),out['ids'],semantic_success=out['answer']==word,actual_stopped=out['stopped']);il.append(v)
                return torch.stack(meaning).mean()+replays+.6*oldreplay+.6*torch.stack(previous).mean()+.4*torch.stack(il).mean()+p+.4*ob
            d=opt.step(m,objective);d.update(actual=own,prior=past,imitation=im);records.append(d)
        total+=increment
        # Re-use accumulated actual teacher trajectories only for finite
        # correction; replays do not count as independent environments.
        teacher_readout_correction(m,h,known_phys)
        with torch.no_grad():
            e=observe(m,h,known,True);r=rail_observe(m,h,known_prior,True);w=acquire_word(m,torch.cat(word_states),word_history,True)
            taught=[intent(float(x),float(y)) for x,y in zip(known[2],known[3])]
            commands=[v if j%2==0 else v[::-1] for j,v in enumerate(taught)]+rail_labels(known_prior)+word_history
            expressive_sequence_decision_correction(m,torch.cat((e['state'],r['state'],w['state']),0),[m.encode(v) for v in commands])
            effect_fit=teach_effect_readout(m,e['state'],examples(known),r['state'],examples(known_prior,True))
            for key in list(opt.moments):
                if key in ('readout_W','extra_language.weight','tensor_expression_effect','expression_effect_bias') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
        evaluate(f'{total} new',known)
        trajectory[-1]['finite_effect_fit']=effect_fit
    final_new=scenes(SEED+66,4,dev,dt,False)
    extra=interact(m,h,final_new)
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(stage='04c modest sample growth',seed=SEED+61,prior_course=a.resume.name,additional_independent_composition=total,prior_positive_composition=36,correct_composition_held_out='右上',fixed_holdout_size=24,curve=trajectory,final_independent=extra,records=records,seconds=time.perf_counter()-start)
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('sample_growth_course.py','compositional_feedback_lesson.py','compositional_expression_lesson.py','developmental_curriculum.py','native_runtime.py','evidence_relation.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('final independent',extra,'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
