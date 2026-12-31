"""Joint course after Astra's 22nd native-field correction.
The physical words are taught after free attempts, not inference constraints.
Every batch couples imitation and meaning with real listener consequences.
The new physical input and whole-utterance credit are used without altering
the native operator. No replacement of the formal checkpoint."""
import argparse,json,time,math
from pathlib import Path
import torch
from native_runtime import PRIVATE
from developmental_curriculum import restore_course,lesson,run,assess
from native_joint_language_lesson import measured,public

SEED=214803
# Real examples kept distinct from all previous curricula. New evaluation
# uses both unseen signs and intent paraphrases, not a repeated exam bank.
I=[
('我说大，你跟我说。','大'),('请照说：小。','小'),('读出“上”。','上'),('学我：下。','下'),
('跟我读“中”。','中'),('你也念“手”。','手'),('复述“口”。','口'),('照念：耳。','耳'),
('我说“眼”，你来说。','眼'),('请学我说“心”。','心'),('跟我讲：饭。','饭'),('请重复“茶”。','茶'),
('来学说：书。','书'),('原样念：家。','家'),('跟着读：车。','车'),('请读“鱼”。','鱼'),
('我说：鸟。你呢？','鸟'),('跟读“狗”。','狗'),('学我说：小手。','小手'),('请复述：大山。','大山'),
('试着说：白雪。','白雪'),('一起说：白天。','白天'),('跟我说：晚上。','晚上'),('再念：好好。','好好')]
S=[
('我渴了，想要茶。我要喝什么？','茶',('茶','喝茶')),
('我饿了，想吃饭。我要什么？','饭',('饭','吃饭')),
('我想读书，不想坐车。想做什么？','读书',('读书','看书')),
('我想回家。去哪里？','家',('家','回家')),
('没有要你回答，就记一下。','',('',)),
('我想看鱼，鱼在这里吗？鱼就在这儿。','有',('有','在','是','有鱼')),
('你愿意跟我打个招呼吗？','你好',('你好','您好','嗨')),
('我现在不想聊天。别回复。','',('',)),
('我刚刚还想喝茶，现在要水。喝什么？','水',('水','喝水')),
('我不要小的，要大的。我要哪个？','大',('大','大的')),
('请告诉我书在上还是下？书在下面。','下',('下','下面','在下面')),
('她感谢你送的书。请回应。','不客气',('不客气','不用谢','没关系')),
('我晚上要睡了，你怎么道别？','晚安',('晚安','好梦','再见')),
('我要坐车去学校。坐什么去？','车',('车','坐车')),
('现在只有空盘子，盘子有鱼吗？','没有',('没有','没鱼','无','不')),
('刚才说要中间，改到上面。去哪？','上',('上','上面')),
('我愿意学，你能说好么？','好',('好','可以')),
('早晨问候朋友，你也问个好。','早安',('早安','你好','早上好')),
('我只想告诉你这件事，不用回应。','',('',)),
('鱼游走了。还在这里吗？','没有',('没有','不在','不')),
('我想听鸟叫。想听什么？','鸟',('鸟','鸟叫')),
('想喝热茶，不要冷水。要什么？','茶',('茶','热茶')),
('别给我小车，我要大车。要什么？','大车',('大车','大的')),
('今天先到这里，以后见。','再见',('再见','拜拜'))]
IT=[
('请跟说“土”。','土'),('我念“江”，你念。','江'),('学我说：田。','田'),('请照念：河。','河'),
('我说“禾”，请复述。','禾'),('跟着说：云。','云'),('请念：草地。','草地'),('照说：月夜。','月夜'),
('一起念“水车”。','水车'),('请学我说“小鱼”。','小鱼'),('请读“书”。','书'),('把“家”字念一遍。','家')]
ST=[
('不喝牛奶了，想喝水。我要什么？','水',('水','喝水')),
('本来想找小猫，改成小鸟。想找什么？','小鸟',('鸟','小鸟')),
('只记录，无须回答。','',('',)),
('盘中没有米饭，有吃的吗？','没有',('没有','无','没饭')),
('我想去家里休息，该去哪？','家',('家','回家')),
('我需要找大的盒子，不是小的。选哪个？','大',('大','大的')),
('这边有书，我能读书吗？','能',('能','可以','好','能读')),
('跟朋友分别时，礼貌说什么？','再见',('再见','拜拜')),
('之前在下面，改到上面。现在去哪里？','上',('上','上面')),
('她对你说感谢，你怎么回应？','不客气',('不客气','不用谢','没关系')),
('我饿了，想吃饭，不想喝水。想干什么？','吃饭',('吃饭','饭')),
('我不需要你出声，保持安静。','',('',))]
def paired(i,s):
    return [x for a,b in zip(i,s) for x in [('imit',(a[0],a[1],(a[1],))),('intent',b)]]
TRAIN=paired(I,S);TEST=paired(IT,ST)
def exp(m,h,row,sample,learn,prior=0.,gprior=0.):
    kind,item=row;question,teacher,_=item
    ep=m.observe_text(h,[question],sample=sample,budget=16)
    plan=m.plan_expression(ep['state'],max_actions=12,compute_limit=12,sample=sample)
    ok,reply,loss=measured(item,plan,kind)
    fb=m.receive_actual_feedback(plan,reply,sample=sample,budget=16)
    state=plan['_decision'];c=m.expression_candidate(state,12)
    intent=c['intent'];sig=m.motor_signal(intent,len(teacher)+1)[0]
    want=m.motor_target(teacher,sig).bool()
    errors=int(((sig[:-1,1:]>0)!=want).sum()) if teacher else 0
    r=dict(kind=kind,question=question,teacher=teacher,actual=public(plan),success=ok,feedback=reply,
           feedback_received=bool(fb['finished'][0]),loss=loss,motor_raw=c['text'],motor_complete=c['ended'],
           motor_valid=c['valid'],motor_rate=float(c['rate'].detach()),intent_risk=float(c['intent_risk'].detach()),
           natural_intent_risk=float(c['intent_natural'].detach()),bit_errors=errors,bit_count=21*len(teacher),
           observed=int((ep['visits']>0).sum()))
    if not learn:return r,None
    actual=m.learn_actual_expression(plan,loss,prior_loss=prior)
    listener=m.real_listener_loss(plan,fb,understood=ok,complete=ok)
    demo=m.expression_demonstration_loss(state,teacher,intent=intent)
    packet=torch.cat([torch.cat([torch.ones(len(teacher),1,device=sig.device,dtype=torch.bool),want],1),
                      torch.zeros(1,22,device=sig.device,dtype=torch.bool)])
    text,ended,valid,_=m.transduce_motor(packet)
    d_ok,_,d_loss=measured(item,dict(text=text,stopped=ended,transport_valid=valid,interrupted=False),kind)
    acted,natural=m.motor_branch(state,intent,packet,len(text),ended)
    calib=m.measured_expression_loss(state,acted,observed_loss=d_loss)
    silent=m.transduce_motor(torch.zeros(1,22,device=sig.device,dtype=torch.bool))
    _,_,nloss=measured(item,dict(text=silent[0],stopped=silent[1],transport_valid=silent[2],interrupted=False),kind)
    calib=calib+m.measured_expression_loss(state,natural,observed_loss=nloss)
    potential=m.intent_potential_loss(state,intent,verified_demonstration_loss=d_loss)
    gaze=m.joint_observation_credit(ep,whole_imitation_loss=demo,actual_loss=loss,prior=gprior)
    r.update(demonstrated=text,demonstration_listener_correct=d_ok,natural_listener_loss=nloss,
             demo_loss=float(demo.detach()),shared_credit_prior=gprior,action_prior=prior)
    return r,actual+listener+demo+calib+potential+gaze
@torch.no_grad()
def exam(m,h,data):
    rows=[exp(m,h,x,False,False)[0] for x in data];d={}
    for g in ('imit','intent','all'):
        a=[r for r in rows if g=='all' or r['kind']==g]
        d[g]=dict(n=len(a),correct=sum(r['success'] for r in a),spoken=sum(bool(r['actual']['text']) for r in a),
                  valid=sum(r['actual']['transport_valid'] for r in a),stopped=sum(r['actual']['stopped'] for r in a),
                  raw_exact=sum(r['motor_raw']==r['teacher'] and r['motor_complete'] and r['motor_valid'] for r in a),
                  bit_errors=sum(r['bit_errors'] for r in a),bit_count=sum(r['bit_count'] for r in a),
                  loss=sum(r['loss'] for r in a)/len(a),
                  rate=sum(r['motor_rate'] for r in a)/len(a),
                  listener_brier=sum((float(r['actual']['understood_forecast'] or 0.)-r['success'])**2 for r in a)/len(a))
    return dict(groups=d,actual=rows)
def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter()
    before=exam(m,h,TEST);physical=lesson(SEED+1,len(TRAIN),(1,2,4),h.device,h.dtype)
    pnew=lesson(SEED+2,20,(1,2,4,5),h.device,h.dtype);pb=assess(m,h,pnew)
    hist=[];previous=[]
    for i in range(0,len(TRAIN),4):
        batch=TRAIN[i:i+4];phys=tuple(x[i:i+4] for x in physical);rec=[]
        # Action-independent empirical baselines from earlier actual lessons,
        # not the counterfactual cost of not speaking on this question.
        prior=sum(x['loss'] for x in previous)/len(previous) if previous else .5
        gprior=sum(x['loss']+x['demo_loss'] for x in previous)/len(previous) if previous else 0.
        def objective():
            losses=[]
            for row in batch:
                r,l=exp(m,h,row,True,True,prior,gprior);rec.append(r);losses.append(l)
            _,p,t=run(m,h,phys,False)
            return torch.stack(losses).mean()+(p-t).square().mean()
        step=opt.step(m,objective);step['actual']=rec;hist.append(step);previous.extend(rec)
        print('joint real feedback',i,'student correct',sum(r['success'] for r in rec),'spoken',sum(bool(r['actual']['text']) for r in rec),'avg demonstration',sum(r['demo_loss'] for r in rec)/len(rec),flush=True)
    after=exam(m,h,TEST);pa=assess(m,h,pnew)
    result=dict(stage='09 native intent language 03 corrected joint learning',seed=SEED,independent_train=len(TRAIN),independent_new=len(TEST),before=before,after=after,observation_before=pb,observation_after=pa,history=hist,seconds=time.perf_counter()-start,passed=after['groups']['all']['correct']>=22)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('native_joint_language_repaired_lesson.py','native_joint_language_lesson.py','native_intent_language_lesson.py','evidence_relation.py','developmental_curriculum.py','action_coordinate_correction.py','alpha.py','native_runtime.py','check_intent_native.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before['groups'],'after',after['groups'],'observation',pb['complete'],pa['complete'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
