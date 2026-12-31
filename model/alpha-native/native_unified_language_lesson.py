"""Course after unified native 28: actual independent acquired evidence
before shared updates; no forced gaze, no hidden state/answer shortcuts.
One ongoing model, each lesson scene scored before actual feedback."""
import argparse,json,time,math
from pathlib import Path
import torch
import physical_relation_codec as physical
from native_runtime import PRIVATE,NativeSession
from developmental_curriculum import restore_course,lesson,assess
from native_joint_language_lesson import measured,public
SEED=214828
# Real new classroom demonstrations and open conversational intentions.
# Direct imitation prompts vary position, length, syntax. The type is only
# an external scoring context, never passed to the eye/brain.
# New classroom, held-out questions independently composed; the brain receives
# only ordinary language and the same actual physical interface.
I=[
('梨','梨'),('灯','灯'),('书','书'),('杯','杯'),('鞋','鞋'),('手','手'),
('轻声念：铃。','铃'),('我念枣，你跟着念。','枣'),('照读：琴。','琴'),('把“帆”念一遍。','帆'),
('跟我说毛巾。','毛巾'),('请说牙刷。','牙刷'),('读一遍：橘子。','橘子'),('我说面包。请跟说。','面包'),
('复述蜻蜓。','蜻蜓'),('把蚂蚁说一遍。','蚂蚁'),('我说小鹿，你照说。','小鹿'),('请念海星。','海星'),
('这两个字念出来：火车。','火车'),('说一遍“轮船”。','轮船'),('听我念：下雨。','下雨'),('重复起风。','起风'),
('一起说洗手。','洗手'),('“刷牙”跟我说。','刷牙'),('跟着我念吃饭。','吃饭'),('把“喝奶”念出来。','喝奶'),
('跟读早起。','早起'),('照说：午睡。','午睡'),('学我说开窗。','开窗'),('我说关灯。你说。','关灯'),
('新词：石榴。请复述。','石榴'),('请照着念西瓜。','西瓜'),('说说：风铃。','风铃'),('学我念铜锣。','铜锣'),
('鹅','鹅'),('狼','狼'),('草莓','草莓'),('香蕉','香蕉'),('跑步','跑步'),('跳跃','跳跃'),
('请念：金鱼。','金鱼'),('我说海豚，跟我念。','海豚'),('读出“红豆”。','红豆'),('念出黄豆。','黄豆'),
('照说：灯塔。','灯塔'),('重复一遍“墙角”。','墙角'),('奶瓶，跟着念。','奶瓶'),('模仿我说：雨衣。','雨衣')]
S=[
('我饿了。面包和水，想吃哪个？','面包',('面包','吃面包')),
('我想洗脸。拿毛巾。拿什么？','毛巾',('毛巾','拿毛巾')),
('今天别打扰我，我需要安静。','',('',)),
('我要的是梨，不是桃。','梨',('梨','买梨')),
('我刚说想吃梨，其实想吃桃。','桃',('桃','吃桃')),
('灯已经关掉了，现在亮吗？','不亮',('不亮','没有','不')),
('灯亮着呢。现在看得见吗？','能',('能','看得见','是')),
('我得出门，外头正下雨。拿什么挡雨？','雨伞',('伞','雨伞')),
('老师说欢迎你。你怎么礼貌回应？','谢谢',('谢谢','您好','老师好')),
('小朋友把玩具借给我了。我该说什么？','谢谢',('谢谢','多谢')),
('我准备好了，不用你帮忙。','',('',)),
('我要去洗手，先做什么？','洗手',('洗手','去洗手')),
('要把鞋穿在脚上，不是手上。穿在哪？','脚',('脚','脚上')),
('我拿到一把勺子，准备吃汤。拿了什么？','勺子',('勺','勺子')),
('我不是问你，不必说话。','',('',)),
('从盒里取出了糖。拿出的是什么？','糖',('糖','糖果')),
('先要饼干，后来改成蛋糕。要吃什么？','蛋糕',('蛋糕','吃蛋糕')),
('我想开门，门锁了吗？门没锁。','没锁',('没锁','没有','不')),
('我问你名字之前，先向你打招呼。','你好',('你好','您好','嗨')),
('我想写画，应该找笔还是鞋？','笔',('笔','找笔')),
('别替我挑，我自己选衣服。','',('',)),
('我想喝热汤，不喝冰水。','热汤',('热汤','汤')),
('箱里放的是袜子，不是手套。箱里有什么？','袜子',('袜子','有袜子')),
('铃响了，我听见什么？','铃声',('铃','铃声')),
('我想把窗关掉，风太冷。要做什么？','关窗',('关窗','关窗户')),
('火车马上到站了，我要下去。准备做什么？','下车',('下车','下火车')),
('我说的只是日记，不要求你答。','',('',)),
('我今天过生日，别人祝我快乐。礼貌回应。','谢谢',('谢谢','多谢')),
('小鱼在水里游。它在哪里？','水里',('水','水里')),
('猫没有进屋，它还在门外。在哪？','门外',('外面','门外','外')),
('别开灯，我想睡觉。','',('',)),
('早上遇见熟人，礼貌问候。','早上好',('早安','早上好','你好')),
('这件东西是我丢掉的，我不想找回。','',('',)),
('我需要的是纸，不是盒子。','纸',('纸','一张纸')),
('红豆和黄豆，今天我改要黄豆。','黄豆',('黄豆','要黄豆')),
('我想看书，已经拿起书。拿的是什么？','书',('书','一本书')),
('小鸭饿了，我要给它吃的。它需要什么？','食物',('食物','吃的','饭')),
('门口有辆车，走过去看。门口有什么？','车',('车','一辆车')),
('我要休息了，明早再聊。','晚安',('晚安','好梦','再见')),
('没有需要你做的事情。','',('',)),
('不要把红杯给我，我要白杯。','白杯',('白杯','白色的杯')),
('猫叫了一声，我听到什么？','猫叫',('猫叫','喵')),
('我想把杯子里的水喝掉。要喝什么？','水',('水','喝水')),
('我不想喝奶了，要豆浆。','豆浆',('豆浆','喝豆浆')),
('小狗在床底下。它在哪？','床底',('床底','床下','床底下')),
('收好了，不需要再做。','',('',)),
('这回我先离开了。跟我道别。','再见',('再见','拜拜')),
('我要把信寄出去。做什么？','寄信',('寄信','寄'))]
IT=[('把“萤火”念给我听。','萤火'),('我先说鹦鹉，换你说。','鹦鹉'),('请重复这个新词：琥珀。','琥珀'),('跟读：桑葚。','桑葚'),
('听着念“纸鸢”。','纸鸢'),('这次照读贝壳。','贝壳'),('我读珊瑚，请你复述。','珊瑚'),('跟我念：蚕丝。','蚕丝'),
('把“火柴盒”照样说。','火柴盒'),('请跟我讲：薰衣草。','薰衣草'),('照念“蜗牛壳”。','蜗牛壳'),('念出：红围巾。','红围巾')]
ST=[('原先想坐椅子，眼下想躺床上。我要去哪躺？','床',('床','床上')),
('你先别答，我还没想好。','',('',)),
('我想吃葡萄，不要荔枝。','葡萄',('葡萄','吃葡萄')),
('抽屉里原有钥匙，已经取走。还有钥匙吗？','没有',('没有','无','没了')),
('外婆给了我礼物，我应该怎么回应？','谢谢',('谢谢','多谢')),
('我刚拿起帽子，拿的不是鞋。是什么？','帽子',('帽子','帽')),
('现在不需要帮忙，我已经完成。','',('',)),
('我的伞坏了，新买的伞是黄色。什么颜色？','黄色',('黄','黄色')),
('我想睡一会儿。你祝我什么？','好梦',('好梦','睡个好觉','晚安')),
('刚才我要铅笔，现在我要橡皮。拿什么？','橡皮',('橡皮','拿橡皮')),
('杯中不是豆浆，是果茶。喝的是什么？','果茶',('果茶','茶')),
('旅行结束啦，下次见。','再见',('再见','拜拜'))]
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
    result=dict(stage='09g native language 07 unified binary event acquisition',seed=SEED,independent_train=display,actual_acquired=actual_total,actual_updates=used,independent_new=len(TEST),before=before,after=after,observation_before=pb,observation_after=pa,history=history,teaching=observations,seconds=time.perf_counter()-now,passed=after['groups']['all']['correct']>=22)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('native_unified_language_lesson.py','physical_relation_codec.py','evidence_relation.py','developmental_curriculum.py','action_coordinate_correction.py','alpha.py','native_runtime.py','check_unified_native_28.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('actual acquired',actual_total,'display',display,'updates',used,'before',before['groups'],'after',after['groups'],'numerical',pb['complete'],pa['complete'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
