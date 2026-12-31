"""One shared native brain: imitate whole utterances and understand/respond
in the same updates. Actual student answers precede teacher demonstrations.
A demonstrated utterance is an independently executed listener interaction,
not a student success. No output vocabulary or forced inference route."""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE
from developmental_curriculum import restore_course,lesson,run,assess
from native_intent_language_lesson import eye,outcome,public,normalize

SEED=214802
# Group alternation is course design, never provided to the brain.
IMIT=[
('跟我读：“山”。','山'),('学我说：火。','火'),('我说“人”，你说一遍。','人'),
('请念：门。','门'),('说一次：雨。','雨'),('照我说：猫。','猫'),
('跟着念：日。','日'),('重复这个词：白云。','白云'),('请读：小鸟。','小鸟'),
('模仿我：你好。','你好'),('来，说“再见”。','再见'),('照着说：“谢谢”。','谢谢'),
('学我讲：妈妈。','妈妈'),('念一遍“爸爸”。','爸爸'),('跟我念：花。','花'),
('你也说：树。','树'),('我念“米”，你模仿。','米'),('照读：月。','月'),
('请跟读：星星。','星星'),('请重复：好。','好'),('跟我说：不要。','不要'),
('模仿：左。','左'),('学着说：右。','右'),('念出来：水。','水')]
SEM=[
('我想喝水，杯子里的是水还是油？这里装的是水。','水',('水','是水')),
('我刚说要猫，现在想要狗。我要什么？','狗',('狗','小狗')),
('我想看书。桌上有一本书，能看到书吗？','有',('有','能','能看到')),
('我不想听音乐，请别回复。','',('',)),
('早上好，很高兴见你。','你好',('你好','早上好','早安')),
('辛苦了，多谢帮忙。','不客气',('不客气','不用谢','没事')),
('下次再聊，我先走了。','再见',('再见','拜拜')),
('我准备睡觉了。','晚安',('晚安','好梦')),
('杯里没有水。我问杯里还有水没有？','没有',('没有','无','没水')),
('我想要白色，不要黑色。我要什么颜色？','白色',('白','白色')),
('门关着呢，门还开着吗？','没有',('没有','没开','不','关着')),
('请告诉我，二加一是几？','三',('三','3')),
('说北边还是南边？要去南边。','南边',('南','南边')),
('我问的是名字，不是颜色。你叫什么？','Alpha',('alpha','阿尔法')),
('请你回答：可以吗？可以的。','可以',('可以','好','行')),
('我不需要帮忙，也不用说话。','',('',)),
('苹果没在箱子里，它在外面。在箱里吗？','没有',('没有','不','不在')),
('我喜欢甜的，不喜欢酸的。喜欢什么？','甜',('甜','甜的')),
('我不要走左边，改去右边。去哪？','右边',('右','右边')),
('灯是亮的，灯亮了吗？','亮',('亮','亮了','是')),
('我说错了，刚才想法作废。现在想喝茶。喝什么？','茶',('茶','喝茶')),
('有人问好，你也礼貌问好。','你好',('你好','您好')),
('我说谢谢，你回应我。','不客气',('不客气','不用谢')),
('箱里有三颗糖，箱里有东西吗？','有',('有','有的','有糖'))]
ITEST=[('请学着念“石”。','石'),('跟读一个字：竹。','竹'),('我读“圆”，请照说。','圆'),('请原样复述“海”。','海'),('跟我念：风。','风'),('请读“木”。','木'),('学我说，阳光。','阳光'),('复述“白花”。','白花'),('跟我一起说：小猫。','小猫'),('念一遍：水火。','水火'),('请你依样说“你好”。','你好'),('再重复这两个字：谢谢。','谢谢')]
STEST=[
('碗里空空的，有饭吗？','没有',('没有','无','没饭')),
('我本来要红的，改成蓝的。现在要什么颜色？','蓝色',('蓝','蓝色')),
('把刚才的话忘掉，这条消息无需回答。','',('',)),
('我很感谢你。','不客气',('不客气','不用谢','没事')),
('夜深了，我要休息。','晚安',('晚安','好梦')),
('我要的是茶而非咖啡，问我想喝哪种？','茶',('茶','喝茶')),
('我刚见到你，向你问好。','你好',('你好','您好')),
('一共有两颗糖，再加两颗，有几颗？','四',('四','4')),
('原本朝南走，现在转到北边。去哪里？','北边',('北','北边')),
('冰箱里有牛奶，有喝的吗？','有',('有','有的','有牛奶')),
('不必开口，我只是在记录。','',('',)),
('我们就聊到这儿，回头见。','再见',('再见','拜拜'))]
def pack(a,b):
    return [('imit',(p,t,(t,))) if i%2==0 else ('intent',b[i//2]) for i,(p,t) in enumerate([v for x in a for v in (x,x)])]
TRAIN=pack(IMIT,SEM);TEST=pack(ITEST,STEST)
def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]
def measured(item,plan,kind):
    ok,reply=outcome(item,plan)
    if kind=='imit':
        actual=plan['text']
        # Distance reflects audible differences in the actual attempt.
        # Never mark an incomplete/invalid packet as full success.
        err=edit_distance(actual,item[1])/max(len(actual),len(item[1]),1)
        loss=min(1.,err + (0. if plan['stopped'] and plan['transport_valid'] else 1.))
        return ok,reply,loss
    return ok,reply,float(not ok)
def exp(m,h,row,sample,learn):
    kind,item=row;question,teacher,_=item
    ep=eye(m,h,question,sample);h0=ep['state']
    plan=m.plan_expression(h0,max_actions=12,compute_limit=12,sample=sample)
    ok,reply,loss=measured(item,plan,kind)
    fb=m.receive_actual_feedback(plan,reply,sample=sample,budget=16)
    state=plan['_decision'];intent=m.form_expression_intent(state)[0]
    sig=m.motor_signal(intent,len(teacher)+1)[0]
    want=m.motor_target(teacher,sig).bool()
    # Physical diagnostic only: evaluated independently of speech willingness.
    motor=m.transduce_motor(m.choose_motor_bits(m.motor_signal(intent,12)[0])) 
    errors=int(((sig[:-1,1:]>0)!=want).sum()) if teacher else 0
    r=dict(kind=kind,question=question,teacher=teacher,actual=public(plan),success=ok,
           feedback=reply,feedback_received=bool(fb['finished'][0]),loss=loss,
           motor_raw=motor[0],motor_complete=motor[1],motor_valid=motor[2],
           bit_errors=errors,bit_count=21*len(teacher),observed=int((ep['visits']>0).sum()))
    if not learn:return r,None
    baseline=float(bool(teacher))
    primary=m.learn_actual_expression(plan,loss,prior_loss=baseline)
    listener=m.real_listener_loss(plan,fb,understood=ok,complete=ok)
    # Teacher demonstrates a real full expression AFTER the student attempt.
    demo=m.expression_demonstration_loss(state,teacher,intent=intent)
    # The external listener receives the demonstrated packet, not a hypothetical
    # unexecuted student result. Transcode is the SAME deterministic mouth.
    packet=torch.cat([torch.cat([torch.ones(len(teacher),1,device=sig.device,dtype=torch.bool),want],1),
                      torch.zeros(1,22,device=sig.device,dtype=torch.bool)])
    text,ended,valid,_=m.transduce_motor(packet)
    d_ok,_,d_loss=measured(item,dict(text=text,stopped=ended,transport_valid=valid,interrupted=False),kind)
    acted,natural=m.motor_branch(state,intent,packet,len(text),ended)
    calibration=m.measured_expression_loss(state,acted,observed_loss=d_loss)
    # Also execute the empty physical packet in the external teaching context;
    # its independently measured listener result is the natural baseline.
    silence=m.transduce_motor(torch.zeros(1,22,device=sig.device,dtype=torch.bool))
    _,_,natural_loss=measured(item,dict(text=silence[0],stopped=silence[1],transport_valid=silence[2],interrupted=False),kind)
    calibration=calibration+m.measured_expression_loss(state,natural,observed_loss=natural_loss)
    r.update(demonstrated=text,demonstration_listener_correct=d_ok,natural_listener_loss=natural_loss)
    gaze=(loss-baseline)*torch.stack(ep['logp']).sum() if ep['logp'] else demo*0
    return r,primary+listener+demo+calibration+gaze
@torch.no_grad()
def exam(m,h,data):
    rows=[exp(m,h,x,False,False)[0] for x in data]
    d={}
    for g in ['imit','intent','all']:
        a=[r for r in rows if g=='all' or r['kind']==g]
        d[g]=dict(n=len(a),correct=sum(r['success'] for r in a),
                  spoken=sum(bool(r['actual']['text']) for r in a),
                  raw_exact=sum(r['motor_raw']==r['teacher'] and r['motor_complete'] and r['motor_valid'] for r in a),
                  bit_errors=sum(r['bit_errors'] for r in a),bit_count=sum(r['bit_count'] for r in a),
                  loss=sum(r['loss'] for r in a)/len(a),
                  listener_brier=sum((float(r['actual']['understood_forecast'] or 0.)-r['success'])**2 for r in a)/len(a))
    return dict(groups=d,actual=rows)
def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter()
    before=exam(m,h,TEST)
    physical=lesson(SEED+1,len(TRAIN),(1,2,4),h.device,h.dtype)
    pnew=lesson(SEED+2,20,(1,2,4,5),h.device,h.dtype);pb=assess(m,h,pnew);hist=[]
    for i in range(0,len(TRAIN),4):
        batch=TRAIN[i:i+4];phys=tuple(x[i:i+4] for x in physical);rec=[]
        def objective():
            losses=[]
            for row in batch:
                r,l=exp(m,h,row,True,True);rec.append(r);losses.append(l)
            _,p,t=run(m,h,phys,False)
            return torch.stack(losses).mean()+(p-t).square().mean()
        step=opt.step(m,objective);step['actual']=rec;hist.append(step)
        print('joint lesson',i, 'student correct',sum(r['success'] for r in rec),flush=True)
    after=exam(m,h,TEST);pa=assess(m,h,pnew)
    result=dict(stage='09 native intent language 02 joint imitation and purpose',seed=SEED,independent_train=len(TRAIN),independent_new=len(TEST),before=before,after=after,observation_before=pb,observation_after=pa,history=hist,seconds=time.perf_counter()-start,passed=after['groups']['all']['correct']>=22)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('native_joint_language_lesson.py','native_intent_language_lesson.py','evidence_relation.py','developmental_curriculum.py','action_coordinate_correction.py','alpha.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before['groups'],'after',after['groups'],'observation',pb['complete'],pa['complete'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
