"""Reusable ordered action input programs and communication-boundary invariance.

An action program is not a compressed semantic equivalence class. Computing the
same native sequence from cached effective directions preserves action order;
reusing a program across different starting states does not cache its result.
"""
import codecs
import torch

def encode_utf8_fragments(model,fragments):
    """Incrementally decode arbitrary transport cuts without creating model events
    for an unfinished codepoint. Reject invalid UTF-8 exactly as whole decoding."""
    d=codecs.getincrementaldecoder('utf-8')('strict')
    ids=[]
    for raw in fragments:ids.extend(model.encode(d.decode(raw,final=False)))
    ids.extend(model.encode(d.decode(b'',final=True)))
    return ids

def compile_action(model,ids):
    """Compute effective directions once for use with the same parameters.
    A changed parameter state invalidates a cached program; callers own lifetime.
    During training retain the graph, do not use stale detached directions.
    """
    t=torch.tensor(ids,device=model.code.device,dtype=torch.long)
    return model.direction(t)

def apply_action(model,program,h,read=False):
    if program.ndim!=2 or program.shape[-1]!=model.m+model.k:
        raise ValueError('invalid effective action program')
    o=program.unsqueeze(0).expand(h.shape[0],-1,-1)
    lengths=torch.full((h.shape[0],),len(program),device=h.device,dtype=torch.long)
    return model.advance_directions(o,lengths,h,read=read)[1]
