"""Exact per-event masked batch for the current native action, no model additions."""
import torch
import torch.nn.functional as F

def batch_objective(model,examples,observation_weight=0.):
 device=examples[0][0].device
 h=torch.cat([x[0] for x in examples])
 def pack(seqs):
  lengths=torch.tensor([len(s) for s in seqs],device=device)
  return torch.nn.utils.rnn.pad_sequence([torch.tensor(s,device=device,dtype=torch.long) for s in seqs],batch_first=True,padding_value=0),lengths
 q,ql=pack([model.encode(x[1]) for x in examples])
 t,tl=pack([model.encode(x[2])+[0] for x in examples])
 observed_logits,h,_=model.advance_batch(q,ql,h)
 g,_,_=model.advance_batch(t[:,:-1],tl-1,h,generated=True)
 l=torch.cat((model.read(h)[:,None,:],g),1)
 valid=torch.arange(t.shape[1],device=device)[None,:]<tl[:,None]
 ce=F.cross_entropy(l.transpose(1,2),t,reduction='none')
 gen=(ce*valid).sum(-1);n=tl
 if t.shape[1]>2:
  z,_,_=model.advance_batch(t[:,:-2],(tl-2).clamp_min(0),h)
  observed=t[:,1:-1];mask=torch.arange(z.shape[1],device=device)[None,:]<(tl-2)[:,None]
  gen=gen+(F.cross_entropy(z.transpose(1,2),observed,reduction='none')*mask).sum(-1)
  n=n+(tl-2).clamp_min(0)
 stop=l[:,:,0]-torch.logsumexp(l[:,:,1:],-1)
 stop_loss=(F.binary_cross_entropy_with_logits(stop,(t==0).float(),reduction='none')*valid).sum(-1)/tl
 correct=l.gather(-1,t.unsqueeze(-1)).squeeze(-1)
 wrong=l.masked_fill(F.one_hot(t,model.vocab_size).bool(),float('-inf')).amax(-1)
 margin=(F.softplus(.5+wrong-correct)*valid).sum(-1)/tl
 result=(gen/n+stop_loss+margin).mean()
 # The actual next observed event supplies causal evidence before any answer.
 # No targets from a previously unseen question or future generation leak into state.
 if observation_weight and q.shape[1]>1:
  mask=torch.arange(q.shape[1]-1,device=device)[None,:]<(ql-1)[:,None]
  obs=F.cross_entropy(observed_logits[:,:-1].transpose(1,2),q[:,1:],reduction='none')
  result=result+observation_weight*(obs*mask).sum()/mask.sum().clamp_min(1)
 return result

def reusable_feedback_objective(model,examples,observation_weight=.15,contrasts=(),groups=(),checkpoint_groups=(),reference_nll=None,conditional_weight=0.,first_failure=None,first_failure_weight=0.,paired_outcomes=(),paired_weight=0.):
    """A single shared native trajectory objective preserving the hard decisions.
    Evidence is a verified question/answer, not an assigned latent feature.
    Each real answer contributes its worst unresolved legal decision plus
    full sequence likelihood and observed-event prediction.
    """
    from actual_decision import actual_decision_margins
    device=examples[0][0].device
    def pack(seqs):
        size=torch.tensor([len(v) for v in seqs],device=device)
        return torch.nn.utils.rnn.pad_sequence([torch.tensor(v,device=device,dtype=torch.long) for v in seqs],batch_first=True),size
    q,ql=pack([model.encode(x[1]) for x in examples])
    targets=[model.encode(x[2])+[0] for x in examples]
    t,tl=pack(targets)
    obs,h,_=model.advance_batch(q,ql,torch.cat([x[0] for x in examples]))
    if t.shape[1]>1:
        g,_,_=model.advance_batch(t[:,:-1],tl-1,h,generated=True)
        logits=torch.cat((model.read(h)[:,None,:],g),1)
    else: logits=model.read(h)[:,None,:]
    valid=torch.arange(t.shape[1],device=device)[None,:]<tl[:,None]
    ce=F.cross_entropy(logits.transpose(1,2),t,reduction='none')
    complete=(ce*valid).sum(-1)/tl
    # Each verified utterance is a constraint, even if most positions are correct.
    risks=complete+batched_decision_cost(model,logits,targets,first_failure,first_failure_weight)
    if conditional_weight:
        if reference_nll is None or reference_nll.shape!=complete.shape:
            raise ValueError('conditional evidence needs one fixed reference per answer')
        risks=risks+conditional_weight*F.relu(.1+complete-reference_nll.detach().to(complete))
    result=torch.stack([risks[list(group)].mean() for group in checkpoint_groups]).mean() if checkpoint_groups else risks.mean()
    if paired_weight and paired_outcomes:
        # The caller has checked that these are mutually distinguishable real
        # outcomes of the SAME request under two different observations.
        # Compare each reported outcome under both contexts; source-independent
        # output preferences cancel within each comparison.
        pairs=sorted(set(tuple(sorted(x)) for x in paired_outcomes))
        pairs=[(a,b) for a,b in pairs if a!=b and targets[a]!=targets[b]]
        if pairs:
            own,other=zip(*[(i,j) for a,b in pairs for i,j in ((a,b),(b,a))])
            own=torch.tensor(own,device=device);other=torch.tensor(other,device=device)
            wrong=outcome_nll_from_state(model,h[other],t[own],tl[own])
            result=result+paired_weight*F.relu(.15+complete[own]-wrong).mean()
    # Equal raw action in verified different histories supplies a shared
    # learning target. The most unresolved context must also improve,
    # without requiring the hidden states or even the answers to coincide.
    if groups:
        result=result+.5*torch.stack([risks[list(group)].max() for group in groups]).mean()
    # Real matched histories can disagree at the same next decision. Until
    # the first differing answer token, both candidate continuations share
    # the exact same prefix, so the log-softmax normalizer cancels.
    # No need to execute an entire wrong continuation.
    if contrasts:
        differences={}
        for a,b in set(tuple(sorted(pair)) for pair in contrasts):
            if targets[a]==targets[b]:continue
            j=next(k for k,(x,y) in enumerate(zip(targets[a],targets[b])) if x!=y)
            xa,xb=targets[a][j],targets[b][j]
            # EOS is decided by the native independent stop probability.
            if xa==0 or xb==0:
                for i,tok in ((a,xa),(b,xb)):
                    z=logits[i,j];stop=z[0]-torch.logsumexp(z[1:],0)
                    differences[i,j,0 if tok!=0 else -1]=stop if tok==0 else -stop
            else:
                differences[a,j,xb]=logits[a,j,xa]-logits[a,j,xb]
                differences[b,j,xa]=logits[b,j,xb]-logits[b,j,xa]
        if differences:result=result+F.relu(.5-torch.stack(list(differences.values()))).mean()
    if q.shape[1]>1 and observation_weight:
        mask=torch.arange(q.shape[1]-1,device=device)[None,:]<(ql-1)[:,None]
        pred=F.cross_entropy(obs[:,:-1].transpose(1,2),q[:,1:],reduction='none')
        result=result+observation_weight*(pred*mask).sum()/mask.sum().clamp_min(1)
    return result

def effective_feedback_step(model,optimizer,loss,protect_visual=True):
    """Update W, effective O, and recursive A jointly with exact reconstruction.
    Existing Adam state is carried forward; its previous raw-coordinate
    moments are an initialization, not an exact coordinate transformation.
    No additional persistent model parameters or inference branch.
    """
    from action_coordinate_correction import ActionCoordinates
    c=ActionCoordinates(model)
    optimizer.zero_grad(set_to_none=True)
    g=c.row(loss,retain_graph=False)
    off=0
    for p in c.params:
        n=p.numel();p.grad=g[off:off+n].view_as(p).clone();off+=n
    if protect_visual:
        c.params[c.s].grad.zero_();c.params[c.v].grad.zero_()
    norm=torch.nn.utils.clip_grad_norm_(c.params,5.)
    if not torch.isfinite(norm):raise ValueError('nonfinite effective feedback')
    optimizer.step()
    with torch.no_grad():
        # The optimizer's increments are interpreted in effective coordinates.
        # Old raw moments are retained as transitional preconditioning.
        parts=[p.detach()-b for p,b in zip(c.params,c.base)]
        if protect_visual:
            parts[c.s].zero_();parts[c.v].zero_()
        c.write(torch.cat([v.flatten() for v in parts]))
    return float(norm)


def trajectory_consequence_objective(model,trajectories,share_outcomes=False,event_information_weight=0.,compare_repeated_queries=True,paired_outcomes=(),paired_weight=0.,first_failure=None,first_failure_weight=0.):
    """One native continuous trace per real observation stream.
    A teacher may explicitly ask at several checkpoints. The query is a
    temporary continuation from that real prefix; the observed stream
    itself is not replaced by an answer or a hidden target. All decisions
    are differentiated back through the same native action sequence.
    """
    examples=[];checkpoints=[];by_question={};by_action={};by_verified={}
    # Legacy (event, question, answer) or (event, [(question,answer),...]).
    # A checkpoint's separate verified consequences share its actual trace.
    starts=torch.cat([start for start,_ in trajectories])
    steps_all=[[model.encode(item[0]) for item in events] for _,events in trajectories]
    sequences=[torch.tensor(sum(steps,[]),device=starts.device) for steps in steps_all]
    lengths=torch.tensor([len(seq) for seq in sequences],device=starts.device)
    ids=torch.nn.utils.rnn.pad_sequence(sequences,batch_first=True)
    _,_,trace=model.advance_directions(model.direction(ids),lengths,starts,read=False)
    for k,(_,events) in enumerate(trajectories):
        offset=0
        for j,item in enumerate(events):
            event=item[0]; checks=[(item[1],item[2])] if len(item)==3 else item[1]
            offset+=len(steps_all[k][j]); group=[]
            # Repeated identical checks do not increase independent evidence.
            for question,truth in dict.fromkeys(tuple(c) for c in checks):
                i=len(examples);group.append(i)
                examples.append((trace[k:k+1,offset-1,:],question,truth))
                by_question.setdefault(question,{}).setdefault(truth,[]).append(i)
                by_action.setdefault((event,question),[]).append(i)
                by_verified.setdefault((question,truth),[]).append(i)
            if group:checkpoints.append(tuple(group))
    contrasts=[]
    # Contrast each checkpoint against each distinct verified alternative,
    # not the number of times a competing answer happened to be observed.
    for alternatives in by_question.values() if compare_repeated_queries else ():
        items=list(alternatives.values())
        for i,indices in enumerate(items):
            for other in items[i+1:]:
                contrasts.extend((a,other[0]) for a in indices)
                contrasts.extend((indices[0],b) for b in other)
    groups=[]
    if share_outcomes:
        groups=[tuple(g) for g in list(by_action.values())+list(by_verified.values())+checkpoints if len(g)>1]
    result=reusable_feedback_objective(model,examples,observation_weight=0.,contrasts=contrasts,groups=groups,checkpoint_groups=checkpoints,paired_outcomes=paired_outcomes,paired_weight=paired_weight,first_failure=first_failure,first_failure_weight=first_failure_weight)
    if event_information_weight:
        # All observed symbol transitions within a real event provide additional
        # causal evidence from the SAME trace, not guessed future commands.
        # Only unresolved transitions contribute margin deficiency; each actual
        # event contributes at most one mean, regardless of its encoded length.
        event_risks=[]; event_logits=model.read(trace)
        for k,steps in enumerate(steps_all):
            offset=0
            for ids in steps:
                if len(ids)>1:
                    z=event_logits[k,offset:offset+len(ids)-1]
                    y=torch.tensor(ids[1:],device=starts.device)
                    correct=z.gather(-1,y[:,None]).squeeze(-1)
                    wrong=z.masked_fill(F.one_hot(y,model.vocab_size).bool(),float('-inf')).amax(-1)
                    event_risks.append(F.relu(.3+wrong-correct).mean())
                offset+=len(ids)
        if event_risks:result=result+event_information_weight*torch.stack(event_risks).mean()
    return result


def verified_behavior_margins(model,examples):
    """Lowest actual legal decision margin for each previously verified reply.
    Positive margins at every true prefix imply that native greedy decoding
    on that same path chooses the verified answer and terminates.
    """
    from actual_decision import actual_decision_margins
    device=examples[0][0].device
    def pack(seqs):
        lengths=torch.tensor([len(x) for x in seqs],device=device)
        return torch.nn.utils.rnn.pad_sequence([torch.tensor(x,device=device,dtype=torch.long) for x in seqs],batch_first=True),lengths
    q,ql=pack([model.encode(x[1]) for x in examples])
    tt=[model.encode(x[2])+[0] for x in examples];t,tl=pack(tt)
    _,h,_=model.advance_directions(model.direction(q),ql,torch.cat([x[0] for x in examples]),read=False)
    if t.shape[1]>1:
        g,_,_=model.advance_batch(t[:,:-1],tl-1,h,generated=True)
        l=torch.cat((model.read(h)[:,None,:],g),1)
    else:l=model.read(h)[:,None,:]
    return torch.stack([actual_decision_margins(model,l[i,:len(y)],t[i,:len(y)])[0].min() for i,y in enumerate(tt)])


def batched_decision_cost(model, logits, targets, first_failure=None, first_failure_weight=0.):
    """Exact mean/worst legal decision risk per verified answer, in a ragged batch.

    The legal masks depend on the real answer prefixes, not on predicted
    hidden states. Construct them on CPU; one device transfer and batched
    reductions replace per-position GPU launches. No new model parameters.
    """
    from actual_decision import prefix_legal
    n, width, v = logits.shape
    if len(targets) != n or any(not t or len(t)>width for t in targets):
        raise ValueError('invalid target lengths')
    rivals = torch.zeros(n,width,v,dtype=torch.bool)
    content = torch.zeros(n,width,dtype=torch.bool)
    signed_stop = torch.zeros(n,width,dtype=torch.int8)
    ids = torch.zeros(n,width,dtype=torch.long)
    for i,target in enumerate(targets):
        prefix=[]
        for j,t in enumerate(target):
            legal,complete=prefix_legal(model,prefix)
            ids[i,j]=t
            if t==0:
                if not complete or j!=len(target)-1:raise ValueError('illegal terminal')
                signed_stop[i,j]=1
                continue
            if t not in legal or j==len(target)-1:raise ValueError('illegal content target')
            other=[k for k in legal if k!=t]
            if other:
                rivals[i,j,other]=True;content[i,j]=True
            if complete:signed_stop[i,j]=-1
            prefix.append(t)
    device=logits.device
    rivals,content,signed_stop,ids=(x.to(device) for x in (rivals,content,signed_stop,ids))
    selected=logits.gather(-1,ids.unsqueeze(-1)).squeeze(-1)
    # Non-content positions may have no rival. Set their margin to zero
    # before softplus to avoid an all-negative-infinity reduction gradient.
    other=logits.masked_fill(~rivals,torch.finfo(logits.dtype).min).amax(-1)
    margin=torch.where(content,selected-other,torch.zeros_like(selected))
    stop=logits[:,:,0]-torch.logsumexp(logits[:,:,1:],-1)
    mask_stop=signed_stop!=0
    gc=F.softplus(.3-margin)*content
    gs=F.softplus(.3-stop*signed_stop)*mask_stop
    count=content.sum(-1)+mask_stop.sum(-1)
    risk=.5*(gc.sum(-1)+gs.sum(-1))/count+.5*torch.cat((gc,gs),-1).amax(-1)
    if first_failure_weight:
        if first_failure is None or len(first_failure)!=n:
            raise ValueError('one observed failure or None per answer')
        # The recorded, actually reached first failure stays fixed throughout
        # a finite update, even if a trial corrects it. No counterfactual
        # teacher-prefix decision can take its credit away during the trial.
        take=torch.tensor([0 if x is None else x[0]+width*x[1] for x in first_failure],device=device)
        has=torch.tensor([x is not None for x in first_failure],device=device)
        risk=risk+first_failure_weight*torch.cat((gc,gs),-1).gather(-1,take[:,None]).squeeze(-1)*has
    return risk


def first_actual_divergence(emitted, stopped, target):
    """First observed wrong decision against a canonical verified answer.

    Returns (position, kind), kind 0 content / 1 stop-or-continue.
    A capped, still matching prefix has not demonstrated a wrong decision.
    """
    actual=list(emitted)+([0] if stopped else [])
    for j,(a,b) in enumerate(zip(actual,target)):
        if a!=b:return j,int(a==0 or b==0)
    return None

@torch.no_grad()
def answer_context_reference(model,examples):
    """Teacher-forced answer risk from a reference context without the observation.

    Compute once at the parent parameters and keep fixed during finite
    acceptance. An unresolved conditional improvement gets extra weight,
    without optimizing away the reference or imposing a latent alignment.
    The caller supplies the actual neutral context (never the true answer).
    This heuristic is not a mutual information estimator or a proof of reuse.
    """
    device=examples[0][0].device
    def pack(seqs):
        t=[torch.tensor(x,device=device,dtype=torch.long) for x in seqs]
        return torch.nn.utils.rnn.pad_sequence(t,batch_first=True),torch.tensor([len(x) for x in t],device=device)
    q,ql=pack([model.encode(e[1]) for e in examples]);t,tl=pack([model.encode(e[2])+[0] for e in examples])
    _,h,_=model.advance_batch(q,ql,torch.cat([e[0] for e in examples]))
    if t.shape[1]>1:
        g,_,_=model.advance_batch(t[:,:-1],tl-1,h,generated=True)
        z=torch.cat((model.read(h)[:,None,:],g),1)
    else:z=model.read(h)[:,None,:]
    mask=torch.arange(t.shape[1],device=device)[None,:]<tl[:,None]
    return (F.cross_entropy(z.transpose(1,2),t,reduction='none')*mask).sum(-1)/tl


def outcome_nll_from_state(model,h,t,tl):
    """Exact native conditional answer risk, reusing already observed states."""
    if t.shape[1]>1:
        g,_,_=model.advance_batch(t[:,:-1],tl-1,h,generated=True)
        z=torch.cat((model.read(h)[:,None,:],g),1)
    else:z=model.read(h)[:,None,:]
    mask=torch.arange(t.shape[1],device=h.device)[None,:]<tl[:,None]
    return (F.cross_entropy(z.transpose(1,2),t,reduction='none')*mask).sum(-1)/tl