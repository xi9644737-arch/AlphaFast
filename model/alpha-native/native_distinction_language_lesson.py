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

SEED=214804
I=[
('木','木'),('石','石'),('叶','叶'),('草','草'),('马','马'),('牛','牛'),('羊','羊'),('熊','熊'),
('太阳','太阳'),('月亮','月亮'),('读：金。','金'),('读：银。','银'),('念：春。','春'),('念：秋。','秋'),
('米饭，跟我说。','米饭'),('果汁，跟我说。','果汁'),('请读：海洋。','海洋'),('请读：山谷。','山谷'),
('微笑，复述一下。','微笑'),('加油，复述一下。','加油'),('请照着说“红花”。','红花'),('请照着说“白马”。','白马'),
('你说一遍“长”。','长'),('你说一遍“短”。','短')]
S=[
('我想吃米饭，给我什么？','米饭',('米饭','饭')),
('我想喝果汁，给我什么？','果汁',('果汁','果汁饮料')),
('我想吃面条。','面条',('面条','面','吃面条')),
('我想喝牛奶。','牛奶',('牛奶','奶','喝牛奶')),
('不要出声，我在听。','',('',)),
('请说一声问候。','你好',('你好','您好','嗨')),
('谢谢你陪我聊天。','不客气',('不客气','不用谢','没关系')),
('我在休息，无需回复。','',('',)),
('我刚才要长绳子，改成短绳子。要什么？','短绳',('短','短绳','短绳子')),
('我刚才要白马，现在要黑马。要什么？','黑马',('黑马','黑色的马')),
('盘子里有梨。盘子里有什么？','梨',('梨','有梨')),
('盘子里什么也没有。盘子里有梨吗？','没有',('没有','没梨','无','不')),
('请帮我说出早晨问候。','早安',('早安','早上好','你好')),
('我要休息睡觉了。','晚安',('晚安','好梦')),
('我想听雨声。想听什么？','雨声',('雨声','雨')),
('我想听风声。想听什么？','风声',('风声','风')),
('我打算去看海。去哪？','海',('海','海边','去看海')),
('我打算去爬山。去哪？','山',('山','爬山')),
('今天不用帮我，也不用回应。','',('',)),
('我想要黑色的书。什么颜色？','黑色',('黑','黑色')),
('我想要红色的书。什么颜色？','红色',('红','红色')),
('小狗跑进房间了，小狗在房间吗？','在',('在','在房间','是','有')),
('小狗走出房间了，小狗还在房间吗？','不在',('不在','没有','不')),
('我要先离开一会儿。','再见',('再见','拜拜'))]
IT=[
('湖','湖'),('树','树'),('青','青'),('紫','紫'),('云朵','云朵'),('沙滩','沙滩'),('读：春雨。','春雨'),('读：秋风。','秋风'),
('学着念“灯”。','灯'),('说一遍“星”。','星'),('冰雪，照说。','冰雪'),('青草，照说。','青草')]
ST=[
('我渴了，想喝奶。想喝什么？','奶',('奶','牛奶','喝奶')),
('我饿了，想吃饼。不想吃水果。','饼',('饼','吃饼')),
('请不用回答，只听我说。','',('',)),
('天黑了，我去睡觉。','晚安',('晚安','好梦')),
('我想找一只白羊，想找什么？','白羊',('白羊','羊')),
('我改主意了，先不要白羊，要黑羊。','黑羊',('黑羊','黑色的羊')),
('以前想要红灯，现在要绿灯。要什么？','绿灯',('绿灯','绿','绿色')),
('篮子里什么都没有，里面有花吗？','没有',('没有','无','没花')),
('有一束花在桌子上，桌上有什么？','花',('花','有花','一束花')),
('我现在只是安静地想事情，不用回复。','',('',)),
('今天谢谢你了，你怎么回应？','不客气',('不客气','不用谢','没关系')),
('明天再说，我就先走啦。','再见',('再见','拜拜'))]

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
    if not learn:return r,None,None,None,None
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
    coords=m.whole_demonstration_coordinates(state,teacher,intent=intent)
    return r,actual+listener+demo+calib+potential+gaze,ep,coords,demo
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
            losses=[];episodes=[];coordinates=[];pair_credit=[]
            for row in batch:
                a,la,ea,ca,da=exp(m,h,row,True,True,prior,gprior)
                b,lb,eb,cb,db=exp(m,h,row,True,True,prior,gprior)
                a['attempt']=1;b['attempt']=2
                rec.extend((a,b));losses.extend((la,lb));episodes.extend((ea,eb));coordinates.extend((ca,cb))
                pair_credit.append(m.paired_observation_credit(ea,eb,left_loss=da+a['loss'],right_loss=db+b['loss']))
            dl,credit=m.joint_distinction_loss(coordinates)
            score=[]
            for ep,v in zip(episodes,credit):
                score.append(v.detach()*torch.stack(ep['logp']).sum() if ep['logp'] else v*0)
            _,p,t=run(m,h,phys,False)
            return torch.stack(losses).mean()+dl+torch.stack(score).mean()+torch.stack(pair_credit).mean()+(p-t).square().mean()
        step=opt.step(m,objective);step['actual']=rec;hist.append(step);previous.extend(rec)
        print('joint real feedback',i,'student correct',sum(r['success'] for r in rec),'spoken',sum(bool(r['actual']['text']) for r in rec),'avg demonstration',sum(r['demo_loss'] for r in rec)/len(rec),flush=True)
    after=exam(m,h,TEST);pa=assess(m,h,pnew)
    result=dict(stage='09 native intent language 04 cross-experience observation and distinction',seed=SEED,independent_train=len(TRAIN),actual_teacher_interactions=2*len(TRAIN),independent_new=len(TEST),before=before,after=after,observation_before=pb,observation_after=pa,history=hist,seconds=time.perf_counter()-start,passed=after['groups']['all']['correct']>=22)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('native_distinction_language_lesson.py','native_joint_language_repaired_lesson.py','native_joint_language_lesson.py','native_intent_language_lesson.py','evidence_relation.py','developmental_curriculum.py','action_coordinate_correction.py','alpha.py','native_runtime.py','check_intent_native.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before['groups'],'after',after['groups'],'observation',pb['complete'],pa['complete'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
