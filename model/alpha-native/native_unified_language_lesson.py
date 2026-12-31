"""Course after unified native 25: actual independent acquired evidence
before shared updates; no forced gaze, no hidden state/answer shortcuts.
One ongoing model, each lesson scene scored before actual feedback."""
import argparse,json,time,math
from pathlib import Path
import torch
import physical_relation_codec as physical
from native_runtime import PRIVATE,NativeSession
from developmental_curriculum import restore_course,lesson,assess
from native_joint_language_lesson import measured,public
SEED=214826
# Real new classroom demonstrations and open conversational intentions.
# Direct imitation prompts vary position, length, syntax. The type is only
# an external scoring context, never passed to the eye/brain.
I=[('石头','石头'),('马车','马车'),('苹果树','苹果树'),('稻田','稻田'),('海浪','海浪'),('青草地','青草地'),
('请念“松树”。','松树'),('请念“柳枝”。','柳枝'),('跟读：窗。','窗'),('跟读：椅。','椅'),
('扇子，照着说。','扇子'),('桌子，照着说。','桌子'),('云，学我说。','云'),('雾，学我说。','雾'),
('一起念：清晨。','清晨'),('一起念：黄昏。','黄昏'),('复述：彩虹。','彩虹'),('复述：雨伞。','雨伞'),
('我说“雪”，你也说。','雪'),('我说“雷”，你也说。','雷'),('蓝天。','蓝天'),('绿草。','绿草'),
('照读一个字：东。','东'),('照读一个字：西。','西'),('小河，请重复。','小河'),('大海，请重复。','大海'),
('复述“眼睛”。','眼睛'),('复述“耳朵”。','耳朵'),('学我讲：鼻子。','鼻子'),('学我讲：嘴巴。','嘴巴'),
('念出：天。','天'),('念出：地。','地'),('“白毛衣”，原样说。','白毛衣'),('“蓝外套”，原样说。','蓝外套'),
('河流','河流'),('水滴','水滴'),('请你模仿：铃声。','铃声'),('请你模仿：掌声。','掌声'),
('跟我学说：花朵。','花朵'),('跟我学说：叶子。','叶子'),('这次请读“石桥”。','石桥'),('这次请读“木船”。','木船'),
('我念青草，请跟读。','青草'),('我念大树，请跟读。','大树'),('请说出：竹林。','竹林'),('请说出：荷花。','荷花'),
('照着念：回家。','回家'),('照着念：上学。','上学')]
S=[
('我想喝一杯温水。想喝什么？','温水',('水','温水')),
('我要喝茶，不要水。想喝什么？','茶',('茶','喝茶')),
('我看见两只鸟，鸟是什么？','鸟',('鸟','小鸟')),
('我路边看到一朵红花。是什么？','红花',('红花','花')),
('不必回复，我在安静思考。','',('',)),
('早晨我们见面了。','早安',('早安','你好','早上好')),
('感谢你替我打开门。','不客气',('不客气','不用谢','没关系')),
('由我自己处理，请你别开口。','',('',)),
('我想买蓝外套，刚才的白毛衣不要了。要什么？','蓝外套',('蓝外套','蓝色外套')),
('先想去学校，改回家了。我要去哪？','家',('家','回家')),
('桌上有一杯奶。桌上是什么？','奶',('奶','牛奶','一杯奶')),
('桌上空了，还有奶吗？','没有',('没有','无','没奶')),
('你能礼貌问候我吗？','你好',('你好','您好','嗨')),
('我困了，先睡。','晚安',('晚安','好梦')),
('伞是黑色的。我想要的伞什么颜色？','黑色',('黑','黑色')),
('我不买红花了，想要白花。要什么？','白花',('白花','白色的花')),
('我去图书馆，想干什么？读书。','读书',('读书','看书')),
('我去操场，想做什么？跑步。','跑步',('跑步','跑')),
('请保持安静，不要回应。','',('',)),
('我想听歌而不是看书。想做什么？','听歌',('听歌','听音乐')),
('朋友给我道谢，我礼貌回应什么？','不客气',('不客气','不用谢','没关系')),
('我要一只小猫，不是小狗。','小猫',('猫','小猫')),
('门开了，现在门开着吗？','开着',('开','开着','是')),
('门关上了，现在开着吗？','没有',('没有','没开','不','关着')),
('篮子里有苹果，篮子里有什么？','苹果',('苹果','有苹果')),
('我想吃面条。我要吃什么？','面条',('面条','面')),
('我记下这件事就可以了，不需要答复。','',('',)),
('我想去北边。去哪里？','北边',('北','北边')),
('我刚说北边，现在改南边。去哪里？','南边',('南','南边')),
('现在想找爸爸，我要找谁？','爸爸',('爸爸','父亲')),
('我想找妈妈。我要找谁？','妈妈',('妈妈','母亲')),
('考试结束了。明天再见。','再见',('再见','拜拜')),
('我喜欢甜苹果。喜欢什么味道？','甜',('甜','甜的')),
('我喜欢酸柠檬，喜欢什么味道？','酸',('酸','酸的')),
('我想买书。不是买玩具。你听懂了吗？','懂',('懂','懂了','明白','听懂了')),
('刚才我说错了，现在要绿色。要什么颜色？','绿色',('绿','绿色')),
('只告诉你一件事，不必回答。','',('',)),
('冰箱里没果汁，还有果汁吗？','没有',('没有','无','没果汁')),
('冰箱里有果汁。里面有什么呀？','果汁',('果汁','有果汁')),
('想看月亮，而不是太阳。要看什么？','月亮',('月亮','月')),
('我想坐船过河。怎么过河？','坐船',('坐船','船')),
('今天想学写字，学什么？','写字',('写字','写')),
('小明拿来一件蓝衣，告诉我衣服颜色。','蓝色',('蓝','蓝色')),
('我改变想法，要一件绿衣。','绿衣',('绿衣','绿色衣服','绿')),
('这条记下来，不要出声。','',('',)),
('天亮了。新一天问候。','早安',('早安','早上好','你好')),
('我晚上休息去啦。','晚安',('晚安','好梦')),
('这次聊天到这里，你礼貌道别。','再见',('再见','拜拜'))]
IT=[('请读“露珠”。','露珠'),('照说：蝴蝶。','蝴蝶'),('青蛙，模仿我。','青蛙'),('请跟念：蒲公英。','蒲公英'),
('复述“蜂蜜”。','蜂蜜'),('请说一遍“松鼠”。','松鼠'),('灯笼','灯笼'),('田野','田野'),
('照念：“山间”。','山间'),('跟我读：小船。','小船'),('学我念“云海”。','云海'),('请原样说：石门。','石门')]
ST=[('我渴了，想喝开水。想喝什么？','开水',('开水','水')),('这次不聊天，别回复。','',('',)),
('原来买花，后来改买树。想买什么？','树',('树','买树')),('午餐我想吃饺子。想吃什么？','饺子',('饺子','吃饺子')),
('纸盒空了，里面还有笔吗？','没有',('没有','无','没笔')),('纸盒内放了一支笔，里面有什么？','笔',('笔','一支笔','有笔')),
('现在我只想静静地看书，不需要答。','',('',)),('有人对你说了多谢。','不客气',('不客气','不用谢','没关系')),
('我想找奶奶，找谁？','奶奶',('奶奶','祖母')),('先去西边。改成东边。现在去哪？','东边',('东','东边')),
('我准备睡觉了。','晚安',('晚安','好梦')),('我下次再来。','再见',('再见','拜拜'))]
def pairs(i,s):return [v for x,y in zip(i,s) for v in [('imit',(x[0],x[1],(x[1],))),('intent',y)]]
TRAIN=pairs(I,S);TEST=pairs(IT,ST)
def trial(m,h,row,sample,learn):
    kind,item=row;question,teacher,_=item
    session=NativeSession(m,h,learning=learn)
    session.offer(question)
    ep=session.observe(sample=sample,budget=8,explore_once=sample)
    session.propose(max_actions=6,compute_limit=3,sample=False)
    plan,(ok,reply,loss)=session.execute_actual(lambda actual:measured(item,actual,kind))
    fb=session.deliver_feedback(reply,sample=sample,budget=8,explore_once=sample)
    data=m.motor_target(teacher,h);n=data.numel();err=n
    intent=None
    if not plan['interrupted'] and n:
        try:
            intent=m.form_expression_intent(plan['_decision'])[0]
            sig=m.motor_signal(intent,(n+physical.HARDWARE-1)//physical.HARDWARE)[0,:,physical.HARDWARE:].flatten().tanh()[:n]
            # Physical coordinate errors, not language accuracy or raw sign.
            q=m.physical_codec.q;magnitude=m.physical_codec.amplitude(data)
            err=int(((sig-data).abs()>magnitude/(q-1)).sum())
        except FloatingPointError as exc:plan['numeric_fault']=str(exc)
    record=dict(kind=kind,question=question,teacher=teacher,actual=public(plan),success=ok,loss=loss,
                physical_errors=err,physical_count=n,bit_errors=err,bit_count=n,observed=int((ep['visits']>0).sum()),
                feedback_observed=int((fb['visits']>0).sum()),actual_feedback=reply,
                acquisition_finished=bool(ep['finished'][0]),numeric_fault=plan.get('numeric_fault'),observation_faults=ep.get('numeric_faults',[]),feedback_faults=fb.get('numeric_faults',[]))
    if not learn:return record,None
    vals,lens=m.physical_text_packet([question],h);aq=m.verified_acquisition_loss(h,ep,vals,lens)
    rv,rl=m.physical_text_packet([reply],h);received=m.verified_acquisition_loss(plan['_state'],fb,rv,rl)
    record.update(physical_prior=float(aq['prior'].detach().mean()),physical_after=float(aq['terminal'].detach().mean()),
                  physical_seen=int(aq['observed']),local_gain=float(aq['information'].detach()))
    available=bool(aq['observed']) and intent is not None
    actual=m.learn_actual_expression(plan,loss,prior_loss=None)
    listener=m.real_listener_loss(plan,fb,understood=ok,complete=ok)
    # Calibrate actual selected action mode with first exploratory decision
    # and deterministic continuation; never score an unexecuted alternative.
    qloss=m.observation_value_loss(ep,task_loss=loss,physical_loss=float(aq['terminal'].detach().mean()))
    actual=actual+qloss
    if available:
        demo=m.expression_demonstration_loss(plan['_decision'],teacher,intent=intent)
        coords=m.whole_demonstration_coordinates(plan['_decision'],teacher,intent=intent)
        # Actual external teacher demonstration follows student's action;
        # evaluate precisely the same physical port, not hidden intent labels.
        p=m.demonstration_packet(teacher,h);text,ended,valid,_=m.transduce_motor(p)
        _,_,d_loss=measured(item,dict(text=text,stopped=ended,transport_valid=valid,interrupted=False),kind)
        teacher_branch,natural=m.motor_branch(plan['_decision'],intent,p)
        actual=actual+m.measured_expression_loss(plan['_decision'],teacher_branch,observed_loss=d_loss)
        _,_,nloss=measured(item,dict(text='',stopped=True,transport_valid=True,interrupted=False),kind)
        actual=actual+m.measured_expression_loss(plan['_decision'],natural,observed_loss=nloss)
        record.update(demo_loss=float(demo.detach()),teacher_actual_reply=text,teacher_success=bool(d_loss==0.))
    else:demo=actual*0;coords=None
    return record,dict(session=session,ep=ep,fb=fb,aq=aq,receipt=received,language=actual+listener+demo,coords=coords,
                       state=plan['_decision'],action=plan['_state'],plan=plan,loss=loss,teacher=teacher,demo=demo,row=row)
@torch.no_grad()
def exam(m,h,rows):
    answers=[trial(m,h,x,False,False)[0] for x in rows];groups={}
    for k in ('all','imit','intent'):
        r=[a for a in answers if k=='all' or a['kind']==k]
        groups[k]=dict(n=len(r),correct=sum(a['success'] for a in r),spoken=sum(bool(a['actual']['text']) for a in r),
                       observed=sum(a['observed']>0 for a in r),valid=sum(a['actual']['transport_valid'] for a in r),
                       bits_wrong=sum(a['bit_errors'] for a in r),bits=sum(a['bit_count'] for a in r))
    return dict(groups=groups,actual=answers)
def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);m,h,opt=restore_course(a);now=time.perf_counter()
    before=exam(m,h,TEST);independent_numeric=lesson(SEED+1,20,(1,2,4,5),h.device,h.dtype);pb=assess(m,h,independent_numeric)
    history=[];waiting=[];observations=[];display=0;used=0;actual_total=0
    for row in TRAIN:
        rec,g=trial(m,h,row,True,True);display+=1;observations.append(rec);waiting.append(g)
        if g['aq']['observed']:actual_total+=1
        support=m.evidence_support([x['ep'] for x in waiting])
        if support['sources']<4 or support['distinct_rank']<2:
            # Resource boundary for retained graphs, not an observation mandate.
            # Log evidence but do not force or infer it; no partial condition update.
            if len(waiting)>=40:waiting=[];history.append(dict(accepted=False,reason='actual acquisition support insufficient',support=support,display=display))
            continue
        # Same native model. Learning only constructed from actually executed trials.
        records=list(waiting);waiting=[]
        aqrecords=[x['aq'] for x in records if x['aq']['observed']]
        coords=[x['coords'] for x in records if x['coords'] is not None]
        eps=[x['ep'] for x in records if x['aq']['observed']]
        def objective():
            acquisition=torch.stack([x['aq']['loss']+x['aq']['credit']+x['receipt']['loss']+x['receipt']['credit'] for x in records]).mean()
            acquisition=acquisition+m.physical_distinction_loss(aqrecords)
            language=torch.stack([x['language'] for x in records]).mean()
            if coords:
                difference,per=m.joint_distinction_loss(coords);language=language+difference
                acquired=[x for x in records if x['coords'] is not None]
                logps=[v.detach()*torch.stack(x['ep']['logp']).sum() if x['ep']['logp'] else v*0 for x,v in zip(acquired,per)]
                language=language+torch.stack(logps).mean()
            return {'acquisition':acquisition,'language':language}
        def verify():
            seen=m.verified_evidence_replay(eps)
            demonstrations=[];risks=[];observed_q=[]
            for x in records:
                replayed=m.replay_actual_episode(x['ep'],reencode_candidate=True);attained=replayed['state']
                for span in x['plan'].get('_thought_spans',[]):attained=m.think(attained,span)
                if x['coords'] is not None:demonstrations.append(m.expression_demonstration_loss(attained,x['teacher']))
                intent=m.form_expression_intent(attained)[0]
                wave=x['plan'].get('_proposal_wave')
                if wave is not None:
                    acted,natural=m.motor_branch(attained,intent,wave)
                    risks.append(m.measured_expression_loss(attained,acted if x['plan']['intervened'] else natural,observed_loss=x['loss']))
                observed_q.append(m.observation_value_loss(replayed,task_loss=x['loss']))
            zero=seen.sum()*0
            mean=lambda rows:torch.stack(rows).mean() if rows else zero
            return torch.cat((seen,mean(demonstrations).reshape(1),mean(risks).reshape(1),mean(observed_q).reshape(1)))
        step=NativeSession.learn_group([x['session'] for x in records],opt,objective,verify);step.update(support=support,display=display,batch=len(records))
        if step.get('accepted'):
            rep_session=records[0]['session'];rep_session.optimizer=opt
            group=[x['row'] for x in records]
            @torch.no_grad()
            def measure():
                outputs=[];support=0
                for row in group:
                    rec,_=trial(m,h,row,False,False);outputs.append(rec)
                    support+=int(rec['observed']>0)
                n=len(outputs)
                # Actual committed task loss and actual mechanical delivery
                # failure are separate. Zero-read candidates do not claim
                # conditional success; cost is not a fixed intervention fee.
                return [sum(r['loss'] for r in outputs)/n,
                        sum(not r['actual']['transport_valid'] for r in outputs)/n],support
            step['representation']=rep_session.learn_representation(measure,seed=SEED+display)
        history.append(step);used+=int(step.get('accepted',False))
        print('display',display,'actual independent sources',actual_total,'updates accepted',used,'last',step,flush=True)
        if used>=3:break
    after=exam(m,h,TEST);pa=assess(m,h,independent_numeric)
    result=dict(stage='09 native intent language 06 unified condition acquisition',seed=SEED,independent_train=display,actual_acquired=actual_total,actual_updates=used,independent_new=len(TEST),before=before,after=after,observation_before=pb,observation_after=pa,history=history,teaching=observations,seconds=time.perf_counter()-now,passed=after['groups']['all']['correct']>=22)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('native_unified_language_lesson.py','physical_relation_codec.py','evidence_relation.py','developmental_curriculum.py','action_coordinate_correction.py','alpha.py','native_runtime.py','check_unified_native_28.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('actual acquired',actual_total,'display',display,'updates',used,'before',before['groups'],'after',after['groups'],'numerical',pb['complete'],pa['complete'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
