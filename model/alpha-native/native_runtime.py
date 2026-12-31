"""One native event-session runtime for the current 480-position relation field.
Historical scalar/character replay is explicit via legacy_runtime, never an
automatic fallback. A session owns both working and persistent state.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,json
import torch
from evidence_relation import MultimodeCoupledAlpha,PhysicalObservationPacket,PackedPhysicalObservationPacket
from legacy_runtime import PRIVATE,MIX,read_json,digest,load as load_historical

@dataclass(frozen=True)
class NativeEvent:
    kind: str
    external_time: int
    internal_time: float
    codec_version: int
    working: torch.Tensor
    persistent: torch.Tensor
    data: dict

class NativeSession:
    """The sole active boundary for real source, thought, physical action,
    feedback and learning. Native mathematical operators remain on the model.
    Sessions do not fork weights or infer unselected external information.
    """
    def __init__(self,model,working,*,persistent=None,optimizer=None,learning=False):
        if not isinstance(model,MultimodeCoupledAlpha) or working.ndim!=5 or working.shape[1:]!=(480,2,2,2):
            raise TypeError('current runtime requires exactly one 480-position native tensor field')
        self.model=model;self.working=working
        self.persistent=working if persistent is None else persistent
        self.optimizer=optimizer;self.learning=bool(learning)
        self.external_time=0;self.internal_time=0.
        self.events=[];self.source=None;self.acquisition=None;self.pending=None;self.last_action=None
        self._record('SESSION_BEGIN')
    def _record(self,kind,**data):
        self.events.append(NativeEvent(kind,self.external_time,self.internal_time,
                           int(self.model.physical_codec.version_counter),self.working,self.persistent,data))
    def offer(self,source):
        # External source exists only behind the physical acquisition boundary.
        packet=self.model.physical_source_packet([source],self.working)
        return self.offer_packet(packet,packet.lengths,source_kind='raw')
    def offer_packet(self,packet,lengths,*,source_kind='physical'):
        if self.pending is not None:raise RuntimeError('execute or cancel pending action before new external information')
        if not isinstance(packet,PhysicalObservationPacket):packet=PhysicalObservationPacket(packet,lengths)
        if len(packet.lengths)!=len(self.working):raise ValueError('one external source per independent state')
        self.source=packet;self.acquisition=None;self.external_time+=1
        self._record('INPUT_AVAILABLE',lengths=packet.lengths.detach().clone(),source_kind=source_kind,
                     encoding_seconds=getattr(packet,'encoding_seconds',0.))
        return self
    def observe(self,*,sample=False,budget=None,explore_once=False,demonstration=None):
        if self.source is None:raise RuntimeError('no actual external input available')
        ep=self.model.adaptive_observe(self.working,self.source,self.source.lengths,
              sample=sample,budget=budget,explore_once=explore_once,persistent=self.persistent,demonstration=demonstration)
        self.working=ep['state'];self.persistent=ep['persistent_state'];self.acquisition=ep
        # Store actual event trajectory (including actual sampled choices and
        # physical measurement records); no independent inference simulation.
        for row in ep['actions']:
            for measurement in row.get('measurements',[]):
                self.internal_time+=float((measurement['actual_duration']*measurement['active']).sum().detach())
                self.events.append(NativeEvent('MEASURED',self.external_time,self.internal_time,int(self.model.physical_codec.version_counter),
                    measurement['evaluated_state'],measurement['post_state'],measurement))
            if bool(row['think_completed'].any()):
                self.internal_time+=float((row['dwell']*row['think_completed']).sum().detach())
                self.events.append(NativeEvent('THINK',self.external_time,self.internal_time,int(self.model.physical_codec.version_counter),row['working_state'],row['persistent_state'],dict(decision=row)))
            self.events.append(NativeEvent('OBSERVATION_DECISION',self.external_time,self.internal_time,int(self.model.physical_codec.version_counter),row['working_state'],row['persistent_state'],dict(decision=row)))
        self._record('ACQUISITION_COMPLETE' if bool(ep['finished'].all()) else 'RESOURCE_INTERRUPTED',episode=ep)
        return ep
    def propose(self,*,max_actions=40,compute_limit=16,sample=False):
        if self.pending is not None:raise RuntimeError('pending action exists')
        if self.acquisition is not None and not bool(self.acquisition['finished'].all()):
            h=self.working
            self.pending=dict(text='',stopped=False,intervened=False,transport_valid=True,interrupted=True,
                  thoughts=0,_state=h,_persistent=self.persistent,_decision=h,_policy=[],_trajectory=[h],_proposal_wave=None)
        else:
            self.pending=self.model.plan_expression(self.working,max_actions=max_actions,compute_limit=compute_limit,sample=sample,
                                                   persistent=self.persistent,defer_execution=True)
            self.internal_time+=sum(float(torch.as_tensor(x).detach().sum()) for x in self.pending.get('_thought_spans',[]))
        self._record('PROPOSE',plan=self.pending)
        return self.pending
    def execute_actual(self,environment=None):
        if self.pending is None:raise RuntimeError('no pending whole physical action')
        proposal=self.pending;self.pending=None
        actual=self.model.execute_expression(proposal)
        self.working=actual['_state'];self.persistent=actual['_persistent'];self.last_action=actual
        self.external_time+=int(actual['intervened'])
        self._record('EXECUTE' if actual['intervened'] else ('RESOURCE_INTERRUPTED' if actual['interrupted'] else 'NO_INTERVENTION'),
                     plan=actual,physical_wave=actual.get('_actual_wave'))
        result=None
        if environment is not None:
            result=environment(actual) # only now the real environment sees the action
            self._record('RESULT',result=result)
        self._record('COMMIT',written=actual.get('persistent_write',False))
        return actual,result
    def offer_own_action(self):
        """Optional real self-observation: the same packed physical signal,
        no reconstructed text. Only an actual emitted wave is available."""
        if self.last_action is None or self.last_action.get('_actual_wave') is None:
            raise RuntimeError('no actual physical output to observe')
        wave=self.last_action['_actual_wave']
        values,valid=self.model.physical_codec.pack_pairs(wave['values'][:wave['length']])
        lengths=torch.tensor([wave['length']//2],device=values.device,dtype=torch.long)
        packet=PackedPhysicalObservationPacket(values[None],lengths,valid[None])
        packet.codec_version=wave['version']
        return self.offer_packet(packet,lengths,source_kind='actual_self_wave')
    def deliver_feedback(self,source,*,sample=False,budget=None,explore_once=False):
        if self.last_action is None:raise RuntimeError('feedback requires the actual originating action')
        self._record('REPLY',source_available=source is not None)
        # Empty reply is still a genuine external event, not an imaginary loss.
        self.offer('' if source is None else source)
        return self.observe(sample=sample,budget=budget,explore_once=explore_once)
    def learn(self,objective,verify):
        if not self.learning or self.optimizer is None:raise RuntimeError('this session has no authorized learning transaction')
        if not any(e.kind=='RESULT' for e in self.events):raise RuntimeError('learning needs a real observed external outcome')
        result=self.optimizer.step(self.model,objective,verify=verify)
        self._record('LEARN',result=result)
        return result
    @staticmethod
    def learn_group(sessions,optimizer,objective,verify):
        if not sessions:raise ValueError('empty actual learning group')
        model=sessions[0].model
        if any(x.model is not model or not x.learning or not any(e.kind=='RESULT' for e in x.events) for x in sessions):
            raise ValueError('one native model and genuine actual outcomes required')
        result=optimizer.step(model,objective,verify=verify)
        for session in sessions:session._record('LEARN',result=result)
        return result
    def learn_representation(self,measure,*,sigma=.75,seed=214827):
        if not self.learning or self.optimizer is None or not any(e.kind=='RESULT' for e in self.events):
            raise RuntimeError('representation learning needs actual verified outcomes')
        result=self.optimizer.step_representation(self.model,measure,sigma=sigma,seed=seed)
        self._record('LEARN_REPRESENTATION',result=result)
        return result

    def learn_geometry(self,measure,proposals):
        if not self.learning or self.optimizer is None or not any(e.kind=='RESULT' for e in self.events):
            raise RuntimeError('geometry learning needs actual verified outcomes')
        result=self.optimizer.step_geometry(self.model,measure,proposals)
        self._record('LEARN_GEOMETRY',result=result)
        return result

def select_active(manifest,resume,historical_migration_parent):
    """Atomic, explicit publication of a single research checkpoint pointer.
    The formal historical model and all checkpoint bytes are preserved.
    Call only after actual checkpoint/migration verification.
    """
    path=Path(manifest);resume=Path(resume).resolve();parent=Path(historical_migration_parent).resolve()
    names=('curriculum_state.pt','curriculum_initial.pt','curriculum_optimizer.pt')
    cfg=dict(runtime='native-event-v28',selection='continuous_research',resume=str(resume),
             historical_migration_parent=str(parent),sha256={n:digest(resume/n) for n in names})
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)
    return cfg

def load_active(manifest,device=None):
    """Explicit unique active checkpoint. Never silently selects historical 435."""
    from developmental_curriculum import restore_course
    p=Path(manifest);cfg=read_json(p)
    if cfg.get('runtime')!='native-event-v28' or cfg.get('selection')!='continuous_research':
        raise ValueError('need current native event manifest')
    resume=Path(cfg['resume']);parent=Path(cfg['historical_migration_parent'])
    for name,expected in cfg['sha256'].items():
        if digest(resume/name)!=expected:raise ValueError('active checkpoint checksum mismatch: '+name)
    m,h,opt=restore_course(SimpleNamespace(parent=parent,resume=resume))
    if device is not None:m=m.to(device);h=h.to(device)
    m.eval()
    return m,h,opt

def load(root=PRIVATE,device=None,reference=None):
    if reference is not None:raise ValueError('use legacy_runtime for historical replay')
    manifest=Path(root)
    if manifest.is_dir():manifest=manifest/'runtime_current.json'
    m,h,_=load_active(manifest,device)
    return m,h

def autonomous_episode(model,state,packet,*,sample=False,offer_text=False,safety_limit=128):
    session=NativeSession(model,state)
    if isinstance(packet,str):session.offer(packet)
    elif isinstance(packet,PhysicalObservationPacket):session.offer_packet(packet,packet.lengths)
    else:session.offer_packet(packet,torch.full((len(packet),),packet.shape[1],device=state.device,dtype=torch.long))
    ep=session.observe(sample=sample,budget=safety_limit,explore_once=sample)
    plan=None
    if offer_text:
        session.propose(max_actions=safety_limit,compute_limit=safety_limit,sample=sample)
        plan,_=session.execute_actual()
    return dict(answer=plan['text'] if plan else '',finished=plan['stopped'] if plan else bool(ep['finished'].all()),
                ids=[],trace=ep['actions'],state=session.working,persistent_state=session.persistent,
                interrupted=plan['interrupted'] if plan else bool(ep['interrupted'].any()),_session=session,_plan=plan)

@torch.inference_mode()
def express_from_state(model,h,ready,*,limit=40,return_state=False,persistent=None):
    rows=[];states=[]
    for i,available in enumerate(ready):
        session=NativeSession(model,h[i:i+1],persistent=None if persistent is None else persistent[i:i+1])
        if available:
            session.propose(max_actions=limit);plan,_=session.execute_actual()
            rows.append(dict(answer=plan['text'],acquisition_finished=True,**{k:v for k,v in plan.items() if not k.startswith('_') and k!='text'},_session=session,_plan=plan))
        else:rows.append(dict(answer='',stopped=False,interrupted=True,acquisition_finished=False,_session=session))
        states.append(session.working)
    return (rows,torch.cat(states,0)) if return_state else rows

@torch.inference_mode()
def respond(model,state,questions,limit=40):
    if not questions or limit<1:raise ValueError('need actual independent questions and positive limit')
    result=[]
    for question in questions:
        session=NativeSession(model,state);session.offer(question);ep=session.observe(budget=limit*8)
        session.propose(max_actions=limit,compute_limit=limit);plan,_=session.execute_actual()
        result.append(dict(answer=plan['text'],acquisition_finished=bool(ep['finished'][0]),**{k:v for k,v in plan.items() if not k.startswith('_') and k!='text'},_session=session,_plan=plan))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('questions',nargs='+');p.add_argument('--manifest',type=Path,default=PRIVATE/'runtime_current.json')
    a=p.parse_args();torch.set_num_threads(1)
    m,h,_=load_active(a.manifest)
    for row in respond(m,h,a.questions):print(json.dumps({k:v for k,v in row.items() if not k.startswith('_')},ensure_ascii=False))
